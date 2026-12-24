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

## 3. Industrial STEP Corpus Audit (857 Real Parts)

![Audit of 857 industrial STEP files from jhlee11/BRepGround](benchmarks/figures/brepground_audit.png)

Running `scripts/audit_hf_brepground.py` over `857` real industrial STEP files from `jhlee11/BRepGround` (`test-00001-of-00002.zip`, 6 CPU workers):

- **Throughput:** `199.7 s` total (`4.29 parts/s` / **`15,451 parts/hour`**).
- **Validity breakdown:** `100.0%` STEP import, `99.6%` BRepCheck valid, **`82.4%` (`706/857`)** clean single-solid watertight, `9.2%` (`79`) non-manifold/open mesh, `8.1%` (`69`) multi-solid/disconnected, `0.4%` (`3`) invalid B-Rep topology.
- **DFM profile:** median p05 wall thickness `3.81 mm`, mean 45-degree overhang `6.1%`, mean 3-axis CNC accessibility `68.8%` single-setup / `93.5%` dual-setup, max topological genus `25`.
- On a separate 204-part controlled synthetic defect stress suite (`26,092 parts/hour`, 4 workers), the verifier caught `100.0%` of planted defects across all 4 defect categories with `0` false positives.

## 4. Verifier-Gated 4-Bit BF16 QLoRA Experiment (RTX 5070 Ti)

![4-bit BF16 QLoRA held-out parametric generalization lift](benchmarks/figures/qlora_heldout_lift.png)

Using `scripts/run_qlora_experiment.py` on strictly disjoint parametric variant splits (`200` train examples from seeds `100..139` vs `20` sealed held-out parts from seeds `9000..9003` across 5 mechanical families — testing in-distribution unseen-parameter generalization, not unconstrained OOD synthesis):

| Checkpoint (`Qwen2.5-Coder-3B-Instruct` 4-bit) | Hard Valid (%) | Pass@1 (%) | Mean B-Rep IoU (valid) | Mean Reward |
|---|---:|---:|---:|---:|
| Base model (before tuning) | 30.0% (6/20) | 0.0% (0/20) | 0.902 | 0.172 |
| QLoRA-tuned (`r=16`, 75 steps, `110.1 s`, `6.28 GB` peak VRAM) | **100.0% (20/20)** | **100.0% (20/20)** | **1.000** | **1.000** |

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
