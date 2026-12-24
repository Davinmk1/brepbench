"""Publish audited BRepGround STEP+DFM Parquet dataset and GRPO CAD LoRA adapter to Hugging Face."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi


def publish_dataset(api: HfApi, repo_id: str, pq_path: Path, summary_path: Path, fig_path: Path) -> str:
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=False)

    buckets_md = "\n".join(
        f"| `{k}` | {v:,} | {100.0 * v / s['audited_parts']:.2f}% |"
        for k, v in s["failure_buckets"].items()
    )
    readme = f"""---
license: cc-by-4.0
task_categories:
  - other
tags:
  - cad
  - b-rep
  - step
  - opencascade
  - dfm
  - geometry
  - 3d
pretty_name: BRepGround Deterministic OpenCASCADE Validity & DFM Audit
---

# BRepGround Deterministic OpenCASCADE Validity & DFM Audit

Deterministic topological, geometric, and manufacturability (DFM) audit of **{s['audited_parts']:,} real industrial STEP files** across {s['shards_audited']} shards of [`jhlee11/BRepGround`](https://huggingface.co/datasets/jhlee11/BRepGround) (CC BY 4.0), computed with [`brepbench`](https://github.com/Davinmk1/brepbench) (`build123d` / OpenCASCADE + `trimesh` ray-casting).

![BRepGround 10k STEP validity and DFM audit](brepground_10k_audit.png)

## Why This Dataset Exists

Training or evaluating geometry/CAD models directly on raw industrial STEP dumps without deterministic filtering leaks broken topology, multi-solid assemblies, non-manifold shells, and unmachinable thin walls into training data. Across **{s['audited_parts']:,} parts** audited in {s['total_wall_s']:.0f} s ({s['throughput_parts_per_hour']:,.0f} parts/hr on {s['workers']} CPU workers), **{s['defect_rate_pct']:.2f}%** fail single-solid watertight B-Rep validity gates.

## Summary Statistics

| Metric | Value |
|---|---:|
| Audited real STEP parts | {s['audited_parts']:,} |
| STEP import succeeded | {s['step_import_ok_pct']:.2f}% |
| OpenCASCADE `BRepCheck` valid | {s['brep_valid_pct']:.2f}% |
| Single-solid parts / Multi-solid assemblies | {s['single_solid_pct']:.2f}% / {s['multi_solid_assembly_pct']:.2f}% |
| STEP export/re-import round-trip OK | {s['step_roundtrip_ok_pct']:.2f}% |
| Watertight & 2-manifold mesh | {s['watertight_manifold_mesh_pct']:.2f}% |
| **Clean single-solid watertight (`hard_valid`)** | **{s['hard_valid_single_solid_pct']:.2f}%** |
| Thin walls (`p05 < 1.0 mm`) | {s['thin_wall_lt_1mm_pct']:.2f}% |
| Median p05 ray-cast wall thickness | {s['median_wall_p05_mm']} mm |
| Mean 45° overhang surface area | {s['mean_45deg_overhang_pct']}% |
| Mean 3-axis CNC accessibility (single `+Z` / dual `±Z`) | {s['mean_cnc_top_accessible_pct']}% / {s['mean_cnc_dual_setup_accessible_pct']}% |
| Median / max topological genus | {s['median_genus']} / {s['max_genus']} |

### Failure & Filtering Taxonomy

| `failure_bucket` | Count | Share |
|---|---:|---:|
{buckets_md}

## Schema (`data/train-00000-of-00001.parquet`)

Per-part columns: `shard`, `split`, `part_id`, `file`, `size_kb`, `exec_ok`, `brep_valid`, `num_solids`, `step_roundtrip_ok`, `mesh_watertight`, `mesh_manifold`, `mesh_nonmanifold_edges`, `mesh_winding_consistent`, `hard_valid`, `volume_mm3`, `surface_area_mm2`, `bbox_x_mm`, `bbox_y_mm`, `bbox_z_mm`, `euler_characteristic`, `genus`, `degenerate_triangles`, `wall_thickness_p05_mm`, `overhang_area_pct`, `cnc_top_accessible_pct`, `cnc_dual_setup_accessible_pct`, `failure_bucket`, `audit_time_s`.

## Usage

```python
import duckdb
df = duckdb.sql("SELECT * FROM 'hf://datasets/{repo_id}/data/train-00000-of-00001.parquet' WHERE hard_valid").df()
```

## Attribution & License

Derived metadata computed from [`jhlee11/BRepGround`](https://huggingface.co/datasets/jhlee11/BRepGround) (Copyright 2026 Jiahao Li, Qingwang Zhang, Qiuyu Chen, Guozhan Qiu, Yunzhong Lou, Xiangdong Zhou), distributed under **CC BY 4.0**. Audit pipeline: [Davinmk1/brepbench](https://github.com/Davinmk1/brepbench).
"""
    readme_tmp = summary_path.parent / "HF_DATASET_README.md"
    readme_tmp.write_text(readme, encoding="utf-8")

    api.upload_file(path_or_fileobj=str(pq_path), path_in_repo="data/train-00000-of-00001.parquet", repo_id=repo_id, repo_type="dataset")
    api.upload_file(path_or_fileobj=str(summary_path), path_in_repo="summary.json", repo_id=repo_id, repo_type="dataset")
    api.upload_file(path_or_fileobj=str(fig_path), path_in_repo="brepground_10k_audit.png", repo_id=repo_id, repo_type="dataset")
    api.upload_file(path_or_fileobj=str(readme_tmp), path_in_repo="README.md", repo_id=repo_id, repo_type="dataset")
    url = f"https://huggingface.co/datasets/{repo_id}"
    print("PUBLISHED DATASET:", url, flush=True)
    return url


def publish_model(api: HfApi, repo_id: str, adapter_dir: Path, report_path: Path, fig_path: Path) -> str:
    r = json.loads(report_path.read_text(encoding="utf-8"))
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)

    ood = r["eval_ood"]
    ho = r["eval_heldout"]
    readme = f"""---
base_model: {r['base_model']}
library_name: peft
license: apache-2.0
tags:
  - cad
  - build123d
  - opencascade
  - grpo
  - rlvr
  - qlora
---

# Qwen2.5-Coder-3B CAD GRPO (Verifier-Rewarded RLVR Adapter)

4-bit BF16 LoRA adapter (`r=16`) trained via **online verifier-rewarded GRPO (RLVR)** on a single RTX 5070 Ti (`{r['peak_vram_gb']} GB` peak VRAM) using [`brepbench`](https://github.com/Davinmk1/brepbench)'s live OpenCASCADE B-Rep, boolean clearance, and DFM verifier as the reward oracle.

![Online GRPO RLVR training and OOD evaluation](grpo_rlvr_results.png)

## Training Protocol (Zero Leakage to OOD Benchmark)

1. **Light SFT Warmstart:** {r['sft_steps']} steps on {r['sft_warmstart_examples']} disjoint parametric parts (`{r['sft_time_s']} s`) to establish `build123d` syntax.
2. **Online Verifier-Rewarded GRPO:** {r['grpo_steps']} steps × {r['num_generations']} rollouts/prompt ({r['total_online_rollouts']} live OpenCASCADE-verified RL completions in `{r['grpo_time_s']} s`) on {r['grpo_prompt_pool']} unseen parametric prompts. Hard topological/validity failures receive zero shaped B-Rep reward; the verifier blocked `{r['online_anti_cheat_blocks']}` anti-cheat / geometric-constraint violations during RL exploration.
3. **Evaluation:** Evaluated strictly out-of-distribution on all **20 unseen hand-crafted Tier 1–4 mechanical assemblies** (`brepbench.tasks.TASKS`, never seen during SFT or GRPO) as well as 20 sealed held-out unseen-parameter parts.

## Honest Results (OOD Tier 1–4 vs. Held-Out Parametric)

| Checkpoint | OOD Tier 1–4 Valid (%) | OOD Tier 1–4 Pass@1 (%) | OOD Mean Reward | Held-Out Param Valid (%) | Held-Out Param Pass@1 (%) |
|---|---:|---:|---:|---:|---:|
| Base (`Qwen2.5-Coder-3B` 4-bit) | {ood['base']['hard_valid_pct']:.1f}% | {ood['base']['pass_at_1_pct']:.1f}% | {ood['base']['mean_verifier_reward']:.3f} | {ho['base']['hard_valid_pct']:.1f}% | {ho['base']['pass_at_1_pct']:.1f}% |
| After SFT warmstart ({r['sft_steps']} steps) | {ood['sft_warm']['hard_valid_pct']:.1f}% | {ood['sft_warm']['pass_at_1_pct']:.1f}% | {ood['sft_warm']['mean_verifier_reward']:.3f} | {ho['sft_warm']['hard_valid_pct']:.1f}% | {ho['sft_warm']['pass_at_1_pct']:.1f}% |
| **After Online GRPO ({r['total_online_rollouts']} rollouts)** | **{ood['grpo']['hard_valid_pct']:.1f}%** | **{ood['grpo']['pass_at_1_pct']:.1f}%** | **{ood['grpo']['mean_verifier_reward']:.3f}** | **{ho['grpo']['hard_valid_pct']:.1f}%** | **{ho['grpo']['pass_at_1_pct']:.1f}%** |

Code, verifier harness, and interactive 3D viewer: [Davinmk1/brepbench](https://github.com/Davinmk1/brepbench) · [3D Explorer](https://davinmk1.github.io/brepbench/).
"""
    readme_tmp = report_path.parent / "HF_MODEL_README.md"
    readme_tmp.write_text(readme, encoding="utf-8")

    api.upload_folder(folder_path=str(adapter_dir), repo_id=repo_id, repo_type="model")
    api.upload_file(path_or_fileobj=str(report_path), path_in_repo="grpo_rlvr_report.json", repo_id=repo_id, repo_type="model")
    api.upload_file(path_or_fileobj=str(fig_path), path_in_repo="grpo_rlvr_results.png", repo_id=repo_id, repo_type="model")
    api.upload_file(path_or_fileobj=str(readme_tmp), path_in_repo="README.md", repo_id=repo_id, repo_type="model")
    url = f"https://huggingface.co/{repo_id}"
    print("PUBLISHED MODEL:", url, flush=True)
    return url


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-repo", default="Davinmk/brepground-dfm-audit")
    parser.add_argument("--model-repo", default="Davinmk/qwen25-coder-3b-cad-grpo")
    parser.add_argument("--only", choices=["all", "dataset", "model"], default="all")
    args = parser.parse_args()

    api = HfApi()
    if args.only in ("all", "dataset"):
        publish_dataset(
            api,
            args.dataset_repo,
            Path("benchmarks/results/brepground_10k_audit.parquet"),
            Path("benchmarks/results/brepground_10k_summary.json"),
            Path("benchmarks/figures/brepground_10k_audit.png"),
        )
    if args.only in ("all", "model"):
        publish_model(
            api,
            args.model_repo,
            Path("benchmarks/grpo_experiment/lora_adapter"),
            Path("benchmarks/grpo_experiment/grpo_rlvr_report.json"),
            Path("benchmarks/figures/grpo_rlvr_results.png"),
        )


if __name__ == "__main__":
    main()
