# brepbench

Deterministic B-Rep CAD verification harness, quadratic tetrahedral (`C3D10`) structural FEA gate, isolated execution sandbox, multi-turn repair agent benchmark, and RLVR/QLoRA trajectory pipeline for programmatic hardware synthesis (`build123d` / OpenCASCADE).

Interactive 3D WebGL explorer (FEA stress & elastic deformation, 3D SIMP topology optimization, DDG geodesics/curvature, SLIM/ARAP, differentiable CSG):
**https://davinmk1.github.io/brepbench/**

![Closed-loop CAD agent ablation across Qwen3.5-35B-A3B and Qwen3.5-9B](benchmarks/figures/ablation_results.png)

## Why Hard Validity Gates Matter

Surface-distance metrics alone reward broken CAD: thin open shells, disconnected floating bodies, or oversized cutouts that violate assembly clearance can still score low Chamfer distance. `brepbench` enforces a strict lexicographic verifier:

1. **Isolated Execution (`brepbench.sandbox`)** — AST static guard + hardened Docker container (`--network none --read-only --cap-drop ALL --pids-limit 64`, with subprocess fallback) + SQLite content-addressed verification cache.
2. **Hard Geometric & Topological Gate (`brepbench.verifier`)** — OpenCASCADE `BRepCheck` validity, single-solid check, STEP export/re-import round-trip volume consistency, `trimesh` watertightness, 2-manifold edge check, winding, and Euler characteristic. Any failure forces reward `0.0` before similarity metrics run.
3. **Functional Engineering & Anti-Cheat Checks** — Exact OpenCASCADE boolean `&` clearance cylinders (with surrounding material support rings to catch trivial empty-box cheats), keep-in / keep-out envelopes, ray-cast p05 wall thickness, 45-degree overhang fraction, and 3-axis CNC `+Z` / dual-setup `±Z` tool accessibility (`brepbench.dfm`).
4. **First-Principles Quadratic `C3D10` Tetrahedral FEA (`brepbench.fea`)** — Imports candidate `.step` files into Gmsh, meshes 2nd-order 10-node tetrahedra, assembles vectorized 4-point Hammer-Gauss stiffness matrices, solves via SciPy SuperLU, and gates yield safety factor and maximum elastic deflection (validated to `<5%` against analytical Euler-Bernoulli/Timoshenko cantilever bending).
5. **Exact Reference Similarity & RLVR Export (`brepbench.harness`, `brepbench.mcp_server`)** — Exact point-to-triangle Chamfer / Hausdorff95, volumetric B-Rep IoU, zstd-compressed Parquet trajectory export for SFT/RLVR, and a JSON-RPC 2.0 stdio MCP server.

## 1. Closed-Loop Agent Ablation (120 Episodes, Local Open-Weights)

Evaluated across all 20 built-in Tier 1–4 hardware synthesis tasks (`20/20` reference scripts verified PASS) on a single RTX 5070 Ti (`16 GB`) running quantized `Qwen3.5-9B` (+ vision projector) and `Qwen3.5-35B-A3B` via `llama.cpp`:

| Model | Condition | Hard Valid (%) | Full Pass (%) | Tier 3–4 Solved | Mean B-Rep IoU (valid) | Mean Chamfer (mm) | Mean Reward |
|---|---|---:|---:|---:|---:|---:|---:|
| `qwen3.5-9b` | `one_shot` | 60.0% | 5.0% (1/20) | 0/10 | 0.722 | 1.06 | 0.358 |
| `qwen3.5-9b` | `kernel_loop` (4 turns) | **100.0%** | 20.0% (4/20) | 1/10 | 0.744 | 1.43 | 0.658 |
| `qwen3.5-9b` | `diagnostic_loop` (4 turns) | 85.0% | 15.0% (3/20) | 0/10 | 0.758 | 1.39 | 0.548 |
| `qwen3.5-9b` | `vision_loop` (4-view + diag) | 95.0% | **25.0% (5/20)** | 2/10 | **0.834** | **0.90** | **0.672** |
| `qwen3.5-35b-a3b` | `one_shot` | 60.0% | 20.0% (4/20) | 0/10 | 0.911 | 0.29 | 0.444 |
| `qwen3.5-35b-a3b` | `diagnostic_loop` (4 turns) | 70.0% | **45.0% (9/20)** | **4/10** | **0.910** | **0.25** | **0.602** |

At 9B, adding 4-view rendered feedback (`vision_loop`) lifts full engineering pass rate **5x** over one-shot (`5% -> 25%`) and improves mean B-Rep IoU from `0.722` to `0.834`. Scaling to 35B-A3B with deterministic verifier diagnostics lifts pass rate from `20%` to **`45%`** (`0/10 -> 4/10` on Tier 3–4 multi-feature assemblies, cutting blocked-clearance failures from `8` to `3`).

## 2. Structural `C3D10` FEA Gate Verification

![C3D10 tetrahedral FEA stress comparison: un-gusseted FAIL vs gusseted PASS](benchmarks/figures/fea_redesign_comparison.png)

Under a 400 N cantilevered load on an Al 6061-T6 L-bracket (`t3_gusseted_l_bracket`), the `C3D10` solver rejects an un-gusseted bracket (`p99 von Mises 143.6 MPa`, `0.901 mm` tip deflection, `SF 1.92`) and passes the gusseted redesign (`49.5 MPa` (`-65.5%`), `0.135 mm` deflection (`-85.1%`), `SF 5.57`).

## 3. Industrial STEP Corpus Audit (10,857 Real Parts — Public Hugging Face Dataset)

Published Parquet audit dataset: **[`Davinmk/brepground-dfm-audit`](https://huggingface.co/datasets/Davinmk/brepground-dfm-audit)** (CC BY 4.0)

![Audit of 10,857 industrial STEP files from jhlee11/BRepGround](benchmarks/figures/brepground_10k_audit.png)

Running `scripts/audit_brepground_scale.py` over **`10,857` real industrial STEP files** across 6 shards of `jhlee11/BRepGround` (8 OS processes):

- **Throughput:** `449.4 s` total (**`86,974 parts/hour`**, `0.298 s/part` mean CPU, `0` crashes/timeouts).
- **Validity breakdown:** `100.0%` STEP import, `99.73%` OpenCASCADE `BRepCheck` valid, **`82.56%` (`8,964`)** clean single-solid watertight, **`17.44%` (`1,893`)** failing single-solid watertight validity (`941` multi-solid/disconnected, `918` non-manifold/open mesh, `29` invalid B-Rep topology, `5` STEP round-trip drift errors).
- **DFM profile:** `4.48%` thin-walled (`p05 < 1.0 mm`), median p05 wall thickness `3.99 mm`, mean 45-degree overhang `6.4%`, mean 3-axis CNC accessibility `68.3%` single-setup (`+Z`) / `93.0%` dual-setup (`±Z`), max topological genus `42`.

## 4. Online Verifier-Rewarded GRPO (RLVR) & 4-Bit QLoRA (RTX 5070 Ti)

Published LoRA adapter: **[`Davinmk/qwen25-coder-3b-cad-grpo`](https://huggingface.co/Davinmk/qwen25-coder-3b-cad-grpo)**

![Online Verifier-Rewarded GRPO on OpenCASCADE CAD synthesis](benchmarks/figures/grpo_rlvr_results.png)

Using `scripts/run_grpo_rlvr.py` + persistent sandbox verifier bridge `scripts/grpo_reward_server.py` (`Qwen2.5-Coder-3B-Instruct` 4-bit BF16, `r=16`, `8.13 GB` peak VRAM): 15-step SFT syntax warmstart on 40 disjoint parametric parts followed by **50 online GRPO steps (`200` live OpenCASCADE-verified rollouts in `608 s`, blocking `76` anti-cheat/constraint violations)**, evaluated strictly out-of-distribution on all **20 unseen hand-crafted Tier 1–4 assemblies** plus 20 held-out parametric parts:

| Checkpoint (`Qwen2.5-Coder-3B` 4-bit) | OOD Tier 1–4 Valid (%) | OOD Tier 1–4 Pass@1 (%) | OOD Mean Reward | Held-Out Param Valid (%) | Held-Out Param Pass@1 (%) |
|---|---:|---:|---:|---:|---:|
| Base model | 35.0% | 0.0% | 0.193 | 30.0% | 0.0% |
| After SFT warmstart (15 steps) | 45.0% | 0.0% | 0.244 | 65.0% | 15.0% |
| **After Online GRPO (50 steps / 200 rollouts)** | **60.0%** | **5.0%** | **0.333** | **75.0%** | 0.0% |

**Honest finding:** Online GRPO rapidly improves topological/B-Rep validity (`35% -> 60%` OOD, `30% -> 75%` held-out) and lifts OOD verifier reward `+72.5%` (`0.193 -> 0.333`), while revealing a classic RLVR reward-shaping tradeoff: awarding partial credit for valid solids pushes the 3B policy toward compiling safe valid solids at the expense of exact sub-millimeter assembly coordinates (`bbox_or_alignment_error` accounts for 91/200 rollouts). This directly motivates hybrid neuro-symbolic synthesis ([`Davinmk1/neurocad`](https://github.com/Davinmk1/neurocad)), where the LLM proposes topology and an analytical SDF solver resolves continuous dimensions.

For in-distribution unseen-parameter memorization/generalization comparison, a separate 75-step 4-bit QLoRA run (`scripts/run_qlora_experiment.py`, `200` train variants vs `20` unseen-parameter variants across the same 5 families) lifts held-out pass@1 from `0%` (`30%` valid) to `100%` (`6.28 GB` VRAM, `110.1 s`).

## Usage

```bash
pip install -e ".[dev]"
pytest -v
brepbench verify-refs --backend subprocess
brepbench validate-step path/to/step_dir --workers 6
brepbench mcp
```

To run the hardened Docker sandbox locally:

```bash
docker build -t brepbench-sandbox:latest .
brepbench verify-refs --backend docker --tasks t1_mounting_plate t2_nema17_mount
```

## License

MIT — Davin Kaufmann.
