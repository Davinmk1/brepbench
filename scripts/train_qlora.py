"""Verifier-gated rejection-sampling QLoRA SFT trainer over brepbench Parquet trajectories.

Reads one or more exported RLVR Parquet files, keeps strictly verified passing trajectories
(both direct spec -> code and multi-turn diagnostic -> repaired code pairs), and fine-tunes
a 4-bit BF16 QLoRA adapter on a single consumer GPU via Unsloth + TRL.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import duckdb

from brepbench.agent import SYSTEM_PROMPT


def build_verified_sft_dataset(parquet_paths: list[Path], out_jsonl: Path) -> dict[str, int]:
    """Filter Parquet rollout logs down to strictly verified passing CAD examples."""
    con = duckdb.connect()
    glob_list = [str(p) for p in parquet_paths]
    rows = con.execute(
        """
        SELECT
            task_id,
            prompt,
            turn,
            prev_code,
            prev_verifier_feedback,
            code,
            reward,
            brep_iou
        FROM read_parquet(?)
        WHERE hard_valid = TRUE AND functional_passed = TRUE
        """,
        [glob_list],
    ).fetchall()
    con.close()

    examples: list[dict[str, object]] = []
    seen_pairs: set[tuple[str, str]] = set()
    direct_count = 0
    repair_count = 0

    for task_id, prompt, turn, prev_code, prev_fb, code, reward, _iou in rows:
        key = (str(task_id), str(code).strip())
        if key in seen_pairs:
            continue
        seen_pairs.add(key)

        if int(turn) > 1 and prev_code and prev_fb:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Specification:\n{prompt}\n\nWrite the build123d Python script."},
                {"role": "assistant", "content": f"```python\n{prev_code}\n```"},
                {"role": "user", "content": f"{prev_fb}\nReturn the full corrected build123d Python script."},
                {"role": "assistant", "content": f"```python\n{code}\n```"},
            ]
            repair_count += 1
        else:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Specification:\n{prompt}\n\nWrite the build123d Python script."},
                {"role": "assistant", "content": f"```python\n{code}\n```"},
            ]
            direct_count += 1

        examples.append({"task_id": task_id, "reward": float(reward), "messages": messages})

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with out_jsonl.open("w", encoding="utf-8") as fh:
        for ex in examples:
            fh.write(json.dumps(ex) + "\n")

    return {
        "total_verified_examples": len(examples),
        "direct_examples": direct_count,
        "repair_examples": repair_count,
    }


def train_qlora(
    *,
    dataset_jsonl: Path,
    base_model: str,
    out_dir: Path,
    max_steps: int = 30,
    lr: float = 2e-4,
    lora_r: int = 16,
) -> dict[str, object]:
    """Run bounded 4-bit BF16 QLoRA SFT with Unsloth + TRL on local CUDA GPU."""
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastLanguageModel

    rows = [json.loads(line) for line in dataset_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise RuntimeError(f"No verified training rows found in {dataset_jsonl}")

    t0 = time.perf_counter()
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=base_model,
        max_seq_length=2048,
        load_in_4bit=True,
        dtype=torch.bfloat16,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_r,
        lora_alpha=lora_r,
        lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=42,
    )

    texts = [
        tokenizer.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=False)
        for r in rows
    ]
    ds = Dataset.from_dict({"text": texts})

    out_dir.mkdir(parents=True, exist_ok=True)
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds,
        args=SFTConfig(
            output_dir=str(out_dir / "checkpoints"),
            per_device_train_batch_size=2,
            gradient_accumulation_steps=2,
            max_steps=max_steps,
            learning_rate=lr,
            bf16=True,
            logging_steps=1,
            save_strategy="no",
            report_to="none",
            dataset_text_field="text",
            max_length=2048,
            seed=42,
        ),
    )

    torch.cuda.reset_peak_memory_stats()
    trainer.train()
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    losses = [float(h["loss"]) for h in trainer.state.log_history if "loss" in h]

    adapter_dir = out_dir / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    report = {
        "base_model": base_model,
        "gpu": torch.cuda.get_device_name(0),
        "examples": len(rows),
        "steps": max_steps,
        "lora_r": lora_r,
        "initial_loss": round(losses[0], 4) if losses else None,
        "final_loss": round(losses[-1], 4) if losses else None,
        "loss_drop_pct": round(100.0 * (losses[0] - losses[-1]) / losses[0], 1) if len(losses) >= 2 else None,
        "peak_vram_gb": peak_vram_gb,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "adapter_dir": str(adapter_dir),
    }
    (out_dir / "qlora_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verifier-gated QLoRA training over brepbench Parquet trajectories.")
    parser.add_argument("--parquet", nargs="+", required=True)
    parser.add_argument("--out-dir", default="benchmarks/qlora")
    parser.add_argument("--base-model", default="unsloth/Qwen3-0.6B-bnb-4bit")
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    stats = build_verified_sft_dataset([Path(p) for p in args.parquet], out_dir / "verified_sft.jsonl")
    print("Dataset stats:", json.dumps(stats))
    if not args.export_only:
        train_qlora(
            dataset_jsonl=out_dir / "verified_sft.jsonl",
            base_model=args.base_model,
            out_dir=out_dir,
            max_steps=args.max_steps,
        )


if __name__ == "__main__":
    main()
