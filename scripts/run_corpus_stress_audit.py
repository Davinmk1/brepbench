"""Run a 200-part mixed valid + systematically corrupted STEP/B-Rep corpus stress audit."""

from __future__ import annotations

import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import build123d as b3d

from brepbench.schemas import TaskSpec
from brepbench.variants import generate_parametric_variants
from brepbench.verifier import verify_shape


def _build_corrupted_variant(spec: TaskSpec, defect: str) -> tuple[b3d.Shape, str]:
    """Deterministically inject a known mechanical/topological defect into a valid parametric part."""
    ns: dict[str, object] = {"b3d": b3d}
    exec(spec.reference_code, ns, ns)  # noqa: S102
    ref = ns["result"]
    assert isinstance(ref, b3d.Shape)
    bb = ref.bounding_box()

    if defect == "disconnected_solids":
        island = b3d.Box(4, 4, 4).moved(b3d.Location((bb.max.X + 8.0, 0, 2.0)))
        return b3d.Compound(children=[ref, island]), "disconnected_solids"

    if defect == "blocked_hole" and spec.clearance_cylinders:
        c = spec.clearance_cylinders[0]
        h_in = max(2.0, min(bb.size.Z * 0.75, c.length_mm * 0.5))
        plug = b3d.Cylinder(c.diameter_mm * 0.56, h_in).moved(b3d.Location(c.center))
        return ref + plug, "clearance_blocked"

    if defect == "origin_shift":
        return ref.moved(b3d.Location((6.0, 0.0, 0.0))), "bbox_or_alignment_error"

    if defect == "keepout_block" and spec.keep_out_boxes:
        k = spec.keep_out_boxes[0]
        cx = 0.5 * (k.min_corner[0] + k.max_corner[0])
        cy = 0.5 * (k.min_corner[1] + k.max_corner[1])
        cz = 0.5 * (k.min_corner[2] + k.max_corner[2])
        bar = b3d.Box(
            (k.max_corner[0] - k.min_corner[0]) + 3.0,
            max(2.0, (k.max_corner[1] - k.min_corner[1]) * 0.4),
            max(2.0, (k.max_corner[2] - k.min_corner[2]) * 0.4),
        ).moved(b3d.Location((cx, cy, cz)))
        return ref + bar, "keepout_violation"

    # Default fallback: scale X by 1.25 to violate bbox/keep-in
    stretched = ref.scale(1.22)
    return stretched, "bbox_or_alignment_error"


def run_stress_audit(n_seeds: int = 34, workers: int = 4) -> dict[str, object]:
    """Generate ~200 valid + corrupted parts and measure catch rate, false positives, and throughput."""
    specs: list[TaskSpec] = []
    for s in range(n_seeds):
        specs.extend(generate_parametric_variants(seed=1000 + s, count_per_family=1))
    # 34 seeds * 3 families = 102 valid parts + 102 corrupted parts = 204 total parts
    jobs: list[tuple[str, bool, str, b3d.Shape, TaskSpec]] = []

    for idx, spec in enumerate(specs):
        ns: dict[str, object] = {"b3d": b3d}
        exec(spec.reference_code, ns, ns)  # noqa: S102
        valid_shape = ns["result"]
        assert isinstance(valid_shape, b3d.Shape)
        jobs.append((f"{spec.task_id}_valid", True, "none", valid_shape, spec))

        if spec.keep_out_boxes and idx % 2 == 1:
            defect_type = "keepout_block"
        elif spec.clearance_cylinders and idx % 3 == 0:
            defect_type = "blocked_hole"
        elif idx % 2 == 0:
            defect_type = "disconnected_solids"
        else:
            defect_type = "origin_shift"
        bad_shape, expected_bucket = _build_corrupted_variant(spec, defect_type)
        jobs.append((f"{spec.task_id}_bad_{defect_type}", False, expected_bucket, bad_shape, spec))

    t0 = time.perf_counter()

    def _eval(item: tuple[str, bool, str, b3d.Shape, TaskSpec]) -> dict[str, object]:
        name, expect_pass, exp_bucket, shp, sp = item
        res = verify_shape(shp, code_sha256=name, spec=sp)
        return {
            "name": name,
            "expect_pass": expect_pass,
            "actual_pass": res.functional_passed,
            "hard_valid": res.hard_valid,
            "expected_bucket": exp_bucket,
            "actual_bucket": res.failure_bucket,
            "reward": res.reward,
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_eval, jobs))

    elapsed = time.perf_counter() - t0
    valid_rows = [r for r in rows if r["expect_pass"]]
    bad_rows = [r for r in rows if not r["expect_pass"]]

    tp = sum(1 for r in bad_rows if not r["actual_pass"])
    fn = sum(1 for r in bad_rows if r["actual_pass"])
    tn = sum(1 for r in valid_rows if r["actual_pass"])
    fp = sum(1 for r in valid_rows if not r["actual_pass"])
    hard_gate_ok = all(
        r["reward"] == 0.0 for r in bad_rows if r["actual_bucket"] == "disconnected_solids"
    )

    summary = {
        "total_parts": len(rows),
        "valid_parts": len(valid_rows),
        "corrupted_parts": len(bad_rows),
        "workers": workers,
        "elapsed_s": round(elapsed, 2),
        "throughput_parts_per_sec": round(len(rows) / max(elapsed, 1e-6), 2),
        "throughput_parts_per_hour": round(len(rows) / max(elapsed, 1e-6) * 3600.0, 0),
        "defect_catch_recall_pct": round(100.0 * tp / len(bad_rows), 2),
        "valid_pass_specificity_pct": round(100.0 * tn / len(valid_rows), 2),
        "false_positives": fp,
        "false_negatives": fn,
        "hard_gate_zero_reward_on_disconnected": hard_gate_ok,
        "detected_failure_buckets": dict(Counter(r["actual_bucket"] for r in bad_rows)),
    }
    out = Path("benchmarks/results/corpus_stress_audit.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_stress_audit()
