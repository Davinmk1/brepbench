"""Real online verifier-rewarded RL (GRPO) for parametric CAD synthesis on a single RTX 5070 Ti.

Protocol (strictly zero leakage to the 20 hand-crafted OOD Tier 1-4 benchmark tasks):
1. Materializes disjoint splits:
   - sft_warmstart: 40 parametric parts (seeds 100..107) for a light 15-step syntax warmstart.
   - grpo_train:    160 unseen parametric parts (seeds 200..231) for online RLVR exploration.
   - eval_heldout:  20 unseen parametric parts (seeds 9000..9003, in-distribution parametric).
   - eval_ood:      20 hand-crafted Tier 1-4 benchmark assemblies (brepbench.tasks.TASKS, true OOD).
2. Evaluates BASE model on both eval_ood (n=20) and eval_heldout (n=20).
3. Runs a light 15-step SFT warmstart so the 3B model emits valid build123d syntax, then re-evaluates
   both eval_ood and eval_heldout (baseline to measure true RL gain over SFT!).
4. Runs online GRPO (TRL GRPOTrainer + Unsloth 4-bit BF16) using brepbench's live OpenCASCADE B-Rep +
   clearance + DFM + volumetric IoU verifier as the online reward oracle, logging every rollout and
   every anti-cheat / hard-gate block.
5. Re-evaluates the GRPO policy on both eval_ood and eval_heldout, saves the LoRA adapter, writes
   full telemetry JSON, and generates benchmarks/figures/grpo_rlvr_results.png.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

BREP_PY = Path(os.environ.get("BREPBENCH_VERIFIER_PYTHON", sys.executable))

SYSTEM_PROMPT = """You are a mechanical CAD engineer writing parametric build123d Python code.
Rules:
1. Return ONLY a single ```python ... ``` code block with no extra prose.
2. Import only `build123d as b3d` (and `math` if needed). Do not access files, OS, or network.
3. All units are millimeters. Center the part in X and Y around (0, 0) with the bottom resting on Z = 0.
4. Assign the final valid single solid to a variable named `result`.
5. build123d API reminders:
   - `b3d.Box(length, width, height, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))`
   - `b3d.Cylinder(radius, height, align=...)` takes RADIUS (diameter / 2), NOT diameter.
   - Rotate with `.rotate(b3d.Axis.X, 90)` or `.rotate(b3d.Axis.Y, 90)` before `.moved(b3d.Location((x, y, z)))`.
   - Combine solids directly with `+` (union) and `-` (cut)."""


def _extract_code(text: str) -> str:
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return m[-1].strip() if m else text.strip()


class VerifierBridge:
    """Persistent subprocess bridge to brepbench's OpenCASCADE verifier environment."""

    def __init__(self, script_path: Path) -> None:
        self.proc = subprocess.Popen(
            [str(BREP_PY), "-u", str(script_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def evaluate_batch(self, items: list[dict]) -> list[dict]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps({"items": items}) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Verifier bridge died unexpectedly: {err[-1000:]}")
        return json.loads(line)["results"]

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def _materialize_splits(out_dir: Path) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    split_code = """
import json, sys
from pathlib import Path
from brepbench.tasks import TASKS
from brepbench.variants import generate_parametric_variants

out = Path(sys.argv[1])
sft = []
for s in range(100, 108):
    sft.extend(t.model_dump() for t in generate_parametric_variants(seed=s, count_per_family=1))
grpo = []
for s in range(200, 232):
    grpo.extend(t.model_dump() for t in generate_parametric_variants(seed=s, count_per_family=1))
heldout = []
for s in range(9000, 9004):
    heldout.extend(t.model_dump() for t in generate_parametric_variants(seed=s, count_per_family=1))
ood = [t.model_dump() for t in TASKS]

for name, data in [('sft_warm.json', sft), ('grpo_train.json', grpo), ('eval_heldout.json', heldout), ('eval_ood.json', ood)]:
    (out / name).write_text(json.dumps(data), encoding='utf-8')
print(json.dumps({'sft_warm': len(sft), 'grpo_train': len(grpo), 'eval_heldout': len(heldout), 'eval_ood': len(ood)}))
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([str(BREP_PY), "-c", split_code, str(out_dir)], capture_output=True, text=True, check=True)
    print("Splits:", proc.stdout.strip(), flush=True)
    return (
        json.loads((out_dir / "sft_warm.json").read_text(encoding="utf-8")),
        json.loads((out_dir / "grpo_train.json").read_text(encoding="utf-8")),
        json.loads((out_dir / "eval_heldout.json").read_text(encoding="utf-8")),
        json.loads((out_dir / "eval_ood.json").read_text(encoding="utf-8")),
    )


def _format_user_msg(spec: dict) -> str:
    return (
        f"Task: {spec['title']}\n\nSpecification:\n{spec['prompt']}\n\n"
        "Write the build123d Python script now."
    )


def _evaluate_checkpoint(
    model,
    tokenizer,
    specs: list[dict],
    bridge: VerifierBridge,
    tag: str,
    max_new_tokens: int = 512,
    batch_size: int = 4,
) -> dict:
    import torch
    from unsloth import FastLanguageModel

    FastLanguageModel.for_inference(model)
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts: list[str] = []
    for sp in specs:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": _format_user_msg(sp)},
        ]
        try:
            p_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            p_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts.append(p_str)

    codes: list[str] = []
    for i in range(0, len(prompts), batch_size):
        chunk = prompts[i : i + batch_size]
        enc = tokenizer(chunk, return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            out_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        prompt_len = enc["input_ids"].shape[1]
        for row in out_ids:
            reply = tokenizer.decode(row[prompt_len:], skip_special_tokens=True)
            codes.append(_extract_code(reply))

    tokenizer.padding_side = prev_side
    results = bridge.evaluate_batch([{"code": c, "spec": sp} for c, sp in zip(codes, specs, strict=True)])
    n = len(results)
    valid = sum(1 for r in results if r["hard_valid"])
    passed = sum(1 for r in results if r["functional_passed"])
    ious = [r["brep_iou"] for r in results if r["brep_iou"] is not None]
    chamfers = [r["chamfer_mm"] for r in results if r.get("chamfer_mm") is not None]
    summary = {
        "tag": tag,
        "tasks": n,
        "hard_valid_pct": round(100.0 * valid / n, 1),
        "pass_at_1_pct": round(100.0 * passed / n, 1),
        "mean_verifier_reward": round(sum(r["raw_verifier_reward"] for r in results) / n, 3),
        "mean_shaped_reward": round(sum(r["reward"] for r in results) / n, 3),
        "mean_brep_iou_valid": round(sum(ious) / len(ious), 3) if ious else None,
        "mean_chamfer_mm_valid": round(sum(chamfers) / len(chamfers), 3) if chamfers else None,
        "failure_buckets": dict(Counter(r["failure_bucket"] for r in results)),
        "rows": [
            {
                "task_id": sp["task_id"],
                "tier": sp.get("tier"),
                **r,
            }
            for sp, r in zip(specs, results, strict=True)
        ],
    }
    print(
        f"Eval [{tag:18s}]: valid={summary['hard_valid_pct']:5.1f}% | "
        f"pass@1={summary['pass_at_1_pct']:5.1f}% | reward={summary['mean_verifier_reward']:.3f} | "
        f"iou={summary['mean_brep_iou_valid']}",
        flush=True,
    )
    return summary


def _plot_results(report: dict, rollout_log: list[dict], fig_path: Path) -> None:
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2), facecolor="#ffffff")

    # (a) Online GRPO step reward + hard-valid rolling curve
    ax = axes[0]
    by_step: dict[int, list[dict]] = {}
    for row in rollout_log:
        by_step.setdefault(int(row["step"]), []).append(row)
    steps = sorted(by_step)
    step_rew = [float(np.mean([r["reward"] for r in by_step[s]])) for s in steps]
    step_val = [100.0 * float(np.mean([r["hard_valid"] for r in by_step[s]])) for s in steps]
    w = min(7, max(1, len(steps) // 6))
    kernel = np.ones(w) / w
    rew_smooth = np.convolve(step_rew, kernel, mode="same") if len(steps) >= w else step_rew
    val_smooth = np.convolve(step_val, kernel, mode="same") if len(steps) >= w else step_val
    ax.plot(steps, step_rew, color="#94a3b8", alpha=0.45, linewidth=1.0)
    ax.plot(steps, rew_smooth, color="#1e3a5f", linewidth=2.2, label="Shaped reward (MA)")
    ax.set_xlabel("Online GRPO Step", fontsize=8.5)
    ax.set_ylabel("Mean Verifier Reward", fontsize=8.5, fontweight="bold", color="#1e3a5f")
    ax.set_ylim(0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35, color="#94a3b8")
    ax.spines["top"].set_visible(False)

    axb = ax.twinx()
    axb.plot(steps, val_smooth, color="#0f766e", linewidth=1.8, linestyle="--", label="Hard Valid% (MA)")
    axb.set_ylabel("Online Hard Valid (%)", fontsize=8.3, color="#0f766e")
    axb.set_ylim(0, 105)
    axb.spines["top"].set_visible(False)
    ax.set_title(f"(a) Online GRPO Training ({len(rollout_log)} OCCT Rollouts)", fontsize=9.4, fontweight="bold", pad=8)

    # (b) 3-way checkpoint comparison on OOD Tier 1-4 (n=20) & Held-Out Parametric (n=20)
    ax = axes[1]
    stages = ["Base\n(3B 4-bit)", "SFT Warm\n(15 steps)", "SFT + GRPO\n(50 steps)"]
    ood_v = [report["eval_ood"][k]["hard_valid_pct"] for k in ("base", "sft_warm", "grpo")]
    ho_v = [report["eval_heldout"][k]["hard_valid_pct"] for k in ("base", "sft_warm", "grpo")]
    ood_p = [report["eval_ood"][k]["pass_at_1_pct"] for k in ("base", "sft_warm", "grpo")]
    x = np.arange(len(stages))
    bw = 0.25
    b1 = ax.bar(x - bw, ood_v, bw, label="OOD Tier 1–4 Valid%", color="#1e3a5f", edgecolor="#0f172a", lw=0.5)
    b2 = ax.bar(x, ho_v, bw, label="Held-Out Param Valid%", color="#0f766e", edgecolor="#0f172a", lw=0.5)
    b3 = ax.bar(x + bw, ood_p, bw, label="OOD Tier 1–4 Pass@1%", color="#b45309", edgecolor="#0f172a", lw=0.5)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(stages, fontsize=8.2)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Score (%)", fontsize=8.5, fontweight="bold")
    ax.set_title("(b) OOD (n=20) & Held-Out (n=20) Progression", fontsize=9.4, fontweight="bold", pad=8)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # (c) Failure & anti-cheat buckets across online GRPO rollouts
    ax = axes[2]
    b_cnt = Counter(r["failure_bucket"] for r in rollout_log)
    top_b = b_cnt.most_common(6)
    pretty = {
        "bbox_or_alignment_error": "BBox / alignment",
        "kernel_runtime_error": "Kernel runtime",
        "disconnected_solids": "Disconnected solids",
        "syntax_or_import_error": "Syntax / import",
        "clearance_blocked": "Clearance blocked",
        "keepout_violation": "Keepout violation",
        "non_manifold_or_open_mesh": "Non-manifold mesh",
        "none": "Full pass",
    }
    lbls = [pretty.get(k, k.replace("_", " ")) for k, _ in top_b]
    vals = [v for _, v in top_b]
    cols = ["#0f766e" if k == "none" else "#b45309" if "clearance" in k or "keepout" in k else "#64748b" for k, _ in top_b]
    y = np.arange(len(top_b))
    bars = ax.barh(y, vals, color=cols, edgecolor="#0f172a", lw=0.5)
    ax.invert_yaxis()
    for bar, v in zip(bars, vals, strict=True):
        ax.text(bar.get_width() + max(vals) * 0.02, bar.get_y() + bar.get_height() / 2, f"{v}", va="center", fontsize=8.0)
    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=8.0)
    ax.set_xlim(0, max(vals) * 1.22)
    ax.set_xlabel("Online RL Rollouts", fontsize=8.5)
    ax.set_title("(c) Verifier Gates & Blocked Defects in RL", fontsize=9.4, fontweight="bold", pad=8)
    ax.grid(axis="x", linestyle="--", alpha=0.35, color="#94a3b8")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Online Verifier-Rewarded GRPO (RLVR) on OpenCASCADE CAD Synthesis (Qwen2.5-Coder-3B 4-bit, RTX 5070 Ti)",
        fontsize=10.3,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="unsloth/Qwen2.5-Coder-3B-Instruct-bnb-4bit")
    parser.add_argument("--sft-steps", type=int, default=15)
    parser.add_argument("--grpo-steps", type=int, default=65)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--out-dir", default="benchmarks/grpo_experiment")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    sft_specs, grpo_specs, heldout_specs, ood_specs = _materialize_splits(out_dir)

    import unsloth  # noqa: F401, I001
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer, SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    t0 = time.perf_counter()
    bridge = VerifierBridge(Path(__file__).resolve().parent / "grpo_reward_server.py")
    rollout_log_path = out_dir / "grpo_rollouts.jsonl"
    rollout_log: list[dict] = []

    try:
        print(f"Loading {args.base_model} on {torch.cuda.get_device_name(0)} ...", flush=True)
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.base_model,
            max_seq_length=1536,
            load_in_4bit=True,
            dtype=torch.bfloat16,
        )
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.max_length = None

        # 1. Evaluate BASE model on true OOD Tier 1-4 tasks & held-out parametric split
        base_ood = _evaluate_checkpoint(model, tokenizer, ood_specs, bridge, "base_ood")
        base_ho = _evaluate_checkpoint(model, tokenizer, heldout_specs, bridge, "base_heldout")

        # 2. Attach LoRA adapter + light SFT syntax warmstart (15 steps on 40 disjoint parametric parts)
        model = FastLanguageModel.get_peft_model(
            model,
            r=16,
            lora_alpha=16,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            use_gradient_checkpointing="unsloth",
            random_state=42,
        )

        sft_texts = []
        for sp in sft_specs:
            msgs = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _format_user_msg(sp)},
                {"role": "assistant", "content": f"```python\n{sp['reference_code']}\n```"},
            ]
            try:
                txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
            except TypeError:
                txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
            sft_texts.append(txt)

        t_sft = time.perf_counter()
        sft_trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=Dataset.from_dict({"text": sft_texts}),
            args=SFTConfig(
                output_dir=str(out_dir / "sft_ckpt"),
                per_device_train_batch_size=2,
                gradient_accumulation_steps=4,
                max_steps=args.sft_steps,
                learning_rate=2e-4,
                warmup_steps=3,
                lr_scheduler_type="cosine",
                bf16=True,
                logging_steps=5,
                save_strategy="no",
                report_to="none",
                dataset_text_field="text",
                max_length=1536,
                seed=42,
            ),
        )
        sft_trainer.train()
        sft_time_s = round(time.perf_counter() - t_sft, 2)

        # Evaluate SFT warmstart BEFORE online GRPO
        sft_ood = _evaluate_checkpoint(model, tokenizer, ood_specs, bridge, "sft_warm_ood")
        sft_ho = _evaluate_checkpoint(model, tokenizer, heldout_specs, bridge, "sft_warm_heldout")

        # 3. Online Verifier-Rewarded GRPO on 160 unseen parametric prompts
        FastLanguageModel.for_training(model)
        spec_by_id = {sp["task_id"]: sp for sp in grpo_specs}
        grpo_rows = []
        for sp in grpo_specs:
            grpo_rows.append(
                {
                    "prompt": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": _format_user_msg(sp)},
                    ],
                    "task_id": sp["task_id"],
                }
            )
        grpo_ds = Dataset.from_list(grpo_rows)

        step_counter = {"call": 0}
        rollout_f = rollout_log_path.open("w", encoding="utf-8")

        def cad_verifier_reward(completions, task_id, **kwargs) -> list[float]:
            step_counter["call"] += 1
            step_idx = step_counter["call"]
            items = []
            for comp, tid in zip(completions, task_id, strict=True):
                if isinstance(comp, list):
                    text = comp[-1].get("content", "") if comp else ""
                else:
                    text = str(comp)
                items.append({"code": _extract_code(text), "spec": spec_by_id[tid]})

            res_list = bridge.evaluate_batch(items)
            rewards = [float(r["reward"]) for r in res_list]
            for tid, r in zip(task_id, res_list, strict=True):
                rec = {"step": step_idx, "task_id": tid, **r}
                rollout_log.append(rec)
                rollout_f.write(json.dumps(rec) + "\n")
            rollout_f.flush()

            valid_n = sum(1 for r in res_list if r["hard_valid"])
            pass_n = sum(1 for r in res_list if r["functional_passed"])
            cheat_n = sum(1 for r in res_list if r["anti_cheat_triggered"])
            print(
                f"[GRPO call {step_idx:03d}] mean_rew={sum(rewards)/len(rewards):.3f} | "
                f"valid={valid_n}/{len(rewards)} | pass={pass_n}/{len(rewards)} | "
                f"blocked_cheats={cheat_n}",
                flush=True,
            )
            return rewards

        torch.cuda.reset_peak_memory_stats()
        t_grpo = time.perf_counter()
        grpo_trainer = GRPOTrainer(
            model=model,
            processing_class=tokenizer,
            reward_funcs=[cad_verifier_reward],
            train_dataset=grpo_ds,
            args=GRPOConfig(
                output_dir=str(out_dir / "grpo_ckpt"),
                per_device_train_batch_size=args.num_generations,
                gradient_accumulation_steps=1,
                num_generations=args.num_generations,
                max_completion_length=512,
                max_steps=args.grpo_steps,
                learning_rate=5e-5,
                warmup_steps=5,
                lr_scheduler_type="cosine",
                beta=0.04,
                temperature=0.8,
                bf16=True,
                logging_steps=5,
                save_strategy="no",
                report_to="none",
                seed=42,
            ),
        )
        grpo_trainer.train()
        grpo_time_s = round(time.perf_counter() - t_grpo, 2)
        peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
        rollout_f.close()

        # Save LoRA adapter
        adapter_dir = out_dir / "lora_adapter"
        model.save_pretrained(str(adapter_dir))
        tokenizer.save_pretrained(str(adapter_dir))

        # 4. Final OOD & Held-Out evaluation AFTER online GRPO
        grpo_ood = _evaluate_checkpoint(model, tokenizer, ood_specs, bridge, "grpo_ood")
        grpo_ho = _evaluate_checkpoint(model, tokenizer, heldout_specs, bridge, "grpo_heldout")

        def _strip(d: dict) -> dict:
            return {k: v for k, v in d.items() if k != "rows"}

        anti_cheat_total = sum(1 for r in rollout_log if r["anti_cheat_triggered"])
        report = {
            "base_model": args.base_model,
            "gpu": torch.cuda.get_device_name(0),
            "sft_warmstart_examples": len(sft_specs),
            "sft_steps": args.sft_steps,
            "sft_time_s": sft_time_s,
            "grpo_prompt_pool": len(grpo_specs),
            "grpo_steps": args.grpo_steps,
            "num_generations": args.num_generations,
            "total_online_rollouts": len(rollout_log),
            "online_anti_cheat_blocks": anti_cheat_total,
            "online_rollout_buckets": dict(Counter(r["failure_bucket"] for r in rollout_log)),
            "grpo_time_s": grpo_time_s,
            "peak_vram_gb": peak_vram_gb,
            "eval_ood": {
                "base": _strip(base_ood),
                "sft_warm": _strip(sft_ood),
                "grpo": _strip(grpo_ood),
            },
            "eval_heldout": {
                "base": _strip(base_ho),
                "sft_warm": _strip(sft_ho),
                "grpo": _strip(grpo_ho),
            },
            "total_wall_s": round(time.perf_counter() - t0, 1),
        }
        (out_dir / "grpo_rlvr_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out_dir / "eval_ood_detailed.json").write_text(
            json.dumps({"base": base_ood, "sft_warm": sft_ood, "grpo": grpo_ood}, indent=2),
            encoding="utf-8",
        )
        _plot_results(report, rollout_log, Path("benchmarks/figures/grpo_rlvr_results.png"))
        print("=== FINAL ONLINE GRPO RLVR REPORT ===")
        print(json.dumps(report, indent=2))
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
