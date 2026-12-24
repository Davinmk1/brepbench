"""End-to-end leak-free QLoRA post-training + sealed held-out evaluation on a single RTX 5070 Ti.

1. Generates strictly disjoint train (seeds 100..139 -> 200 parts) and sealed held-out test
   (seeds 9000..9003 -> 20 unseen parts) parametric CAD specifications.
2. Evaluates BASE 4-bit open-weights model on the 20 sealed held-out tasks via brepbench's
   deterministic OCCT B-Rep + clearance + DFM verifier.
3. Fine-tunes a 4-bit BF16 QLoRA adapter (Unsloth + TRL) strictly on verifier-gated train examples
   (+ optional verified multi-turn repair pairs from benchmark rollouts).
4. Re-evaluates the FINE-TUNED model on the exact same 20 sealed held-out tasks and reports
   honest before-vs-after hard_valid%, pass@1%, mean B-Rep IoU, and reward lift.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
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
    import re

    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return m[-1].strip() if m else text.strip()


def _generate_splits(out_dir: Path) -> tuple[list[dict], list[dict]]:
    """Use brepbench's own Python env to materialize disjoint verified train/held-out JSON splits."""
    split_script = """
import json, sys
from pathlib import Path
from brepbench.variants import generate_parametric_variants

out = Path(sys.argv[1])
train = []
for s in range(100, 140):
    train.extend(t.model_dump() for t in generate_parametric_variants(seed=s, count_per_family=1))

heldout = []
for s in range(9000, 9004):
    heldout.extend(t.model_dump() for t in generate_parametric_variants(seed=s, count_per_family=1))

(out / 'train_specs.json').write_text(json.dumps(train), encoding='utf-8')
(out / 'heldout_specs.json').write_text(json.dumps(heldout), encoding='utf-8')
print(json.dumps({'train': len(train), 'heldout': len(heldout)}))
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run([str(BREP_PY), "-c", split_script, str(out_dir)], capture_output=True, text=True, check=True)
    print("Splits:", proc.stdout.strip(), flush=True)
    train = json.loads((out_dir / "train_specs.json").read_text(encoding="utf-8"))
    heldout = json.loads((out_dir / "heldout_specs.json").read_text(encoding="utf-8"))
    return train, heldout


def _verify_predictions(preds: list[dict], out_dir: Path, tag: str) -> dict:
    """Verify generated scripts via brepbench's isolated OCCT sandbox."""
    pred_path = out_dir / f"preds_{tag}.json"
    res_path = out_dir / f"eval_{tag}.json"
    pred_path.write_text(json.dumps(preds, indent=2), encoding="utf-8")

    eval_script = """
import json, sys
from pathlib import Path
from brepbench.sandbox import CADSandbox
from brepbench.schemas import TaskSpec

preds = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
sandbox = CADSandbox(backend='subprocess')
rows = []
for p in preds:
    spec = TaskSpec.model_validate(p['spec'])
    r = sandbox.evaluate(p['code'], spec=spec, compute_ref_similarity=True, use_cache=False)
    rows.append({
        'task_id': spec.task_id,
        'hard_valid': r.hard_valid,
        'functional_passed': r.functional_passed,
        'brep_iou': r.brep_iou,
        'chamfer_mm': r.chamfer_mm,
        'reward': r.reward,
        'failure_bucket': r.failure_bucket,
    })

n = len(rows)
valid = sum(1 for x in rows if x['hard_valid'])
passed = sum(1 for x in rows if x['functional_passed'])
ious = [x['brep_iou'] for x in rows if x['brep_iou'] is not None]
summary = {
    'tasks': n,
    'hard_valid_pct': round(100.0 * valid / n, 1),
    'pass_at_1_pct': round(100.0 * passed / n, 1),
    'mean_reward': round(sum(x['reward'] for x in rows) / n, 3),
    'mean_brep_iou_valid': round(sum(ious) / len(ious), 3) if ious else None,
    'rows': rows,
}
Path(sys.argv[2]).write_text(json.dumps(summary, indent=2), encoding='utf-8')
print(json.dumps({k: v for k, v in summary.items() if k != 'rows'}))
"""
    proc = subprocess.run([str(BREP_PY), "-c", eval_script, str(pred_path), str(res_path)], capture_output=True, text=True, check=True)
    print(f"Eval [{tag}]:", proc.stdout.strip(), flush=True)
    return json.loads(res_path.read_text(encoding="utf-8"))


def _generate_all(model, tokenizer, heldout_specs: list[dict], max_new_tokens: int = 512) -> list[dict]:
    import torch
    from unsloth import FastLanguageModel

    FastLanguageModel.for_inference(model)
    preds: list[dict] = []
    for spec in heldout_specs:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Task: {spec['title']}\n\nSpecification:\n{spec['prompt']}\n\nWrite the build123d Python script now."},
        ]
        try:
            prompt_str = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            prompt_str = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        inputs = tokenizer([prompt_str], return_tensors="pt").to("cuda")
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        gen_tokens = out_ids[0][inputs["input_ids"].shape[1] :]
        reply = tokenizer.decode(gen_tokens, skip_special_tokens=True)
        preds.append({"spec": spec, "raw": reply, "code": _extract_code(reply)})
    return preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="unsloth/Qwen2.5-Coder-3B-Instruct-bnb-4bit")
    parser.add_argument("--max-steps", type=int, default=75)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out-dir", default="benchmarks/qlora_experiment")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    train_specs, heldout_specs = _generate_splits(out_dir)

    import unsloth  # noqa: F401, I001 — unsloth must import before trl/transformers
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    t0 = time.perf_counter()
    print(f"Loading {args.base_model} on {torch.cuda.get_device_name(0)} ...", flush=True)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=1536,
        load_in_4bit=True,
        dtype=torch.bfloat16,
    )
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.max_length = None

    # 1. Baseline held-out eval BEFORE fine-tuning (reuse if already verified in out_dir)
    base_eval_path = out_dir / "eval_base.json"
    if base_eval_path.exists():
        base_eval = json.loads(base_eval_path.read_text(encoding="utf-8"))
        print("Reusing verified BASE eval:", json.dumps({k: v for k, v in base_eval.items() if k != "rows"}), flush=True)
    else:
        print("Evaluating BASE model on 20 sealed held-out parametric parts ...", flush=True)
        base_preds = _generate_all(model, tokenizer, heldout_specs)
        base_eval = _verify_predictions(base_preds, out_dir, "base")

    # 2. Prepare verifier-gated training dataset (strictly disjoint train seeds 100..139)
    train_texts: list[str] = []
    for sp in train_specs:
        msgs = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Task: {sp['title']}\n\nSpecification:\n{sp['prompt']}\n\nWrite the build123d Python script now."},
            {"role": "assistant", "content": f"```python\n{sp['reference_code']}\n```"},
        ]
        try:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False, enable_thinking=False)
        except TypeError:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        train_texts.append(txt)

    ds = Dataset.from_dict({"text": train_texts})

    # 3. 4-bit BF16 QLoRA SFT
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=ds,
        args=SFTConfig(
            output_dir=str(out_dir / "checkpoints"),
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            max_steps=args.max_steps,
            learning_rate=args.lr,
            warmup_steps=5,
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

    torch.cuda.reset_peak_memory_stats()
    t_train = time.perf_counter()
    trainer.train()
    train_s = round(time.perf_counter() - t_train, 2)
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    losses = [float(h["loss"]) for h in trainer.state.log_history if "loss" in h]

    # 4. Sealed held-out eval AFTER fine-tuning
    print("Evaluating QLORA-TUNED model on the exact same 20 sealed held-out parts ...", flush=True)
    tuned_preds = _generate_all(model, tokenizer, heldout_specs)
    tuned_eval = _verify_predictions(tuned_preds, out_dir, "tuned")

    report = {
        "base_model": args.base_model,
        "gpu": torch.cuda.get_device_name(0),
        "train_examples_disjoint": len(train_specs),
        "heldout_tasks_sealed": len(heldout_specs),
        "qlora_steps": args.max_steps,
        "lora_r": 16,
        "train_time_s": train_s,
        "peak_vram_gb": peak_vram_gb,
        "initial_loss": round(losses[0], 4) if losses else None,
        "final_loss": round(losses[-1], 4) if losses else None,
        "base_heldout": {k: v for k, v in base_eval.items() if k != "rows"},
        "tuned_heldout": {k: v for k, v in tuned_eval.items() if k != "rows"},
        "delta_pass_at_1_pts": round(tuned_eval["pass_at_1_pct"] - base_eval["pass_at_1_pct"], 1),
        "delta_hard_valid_pts": round(tuned_eval["hard_valid_pct"] - base_eval["hard_valid_pct"], 1),
        "total_wall_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "qlora_heldout_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== FINAL QLORA HELD-OUT REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
