"""Tests for DFM manufacturability analysis and seeded held-out parametric task generation."""

from __future__ import annotations

import build123d as b3d

from brepbench.sandbox import CADSandbox
from brepbench.tasks import TASKS_BY_ID
from brepbench.variants import generate_parametric_variants
from brepbench.verifier import verify_shape


def test_dfm_distinguishes_cnc_accessible_plate_from_overhanging_bracket() -> None:
    plate = b3d.Box(60, 40, 6, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
    res_plate = verify_shape(plate, code_sha256="plate")
    assert res_plate.genus == 0
    assert res_plate.overhang_area_pct is not None and res_plate.overhang_area_pct < 1.0
    assert res_plate.cnc_dual_setup_accessible_pct is not None and res_plate.cnc_dual_setup_accessible_pct > 95.0

    # Part with a large elevated horizontal overhang lip (L-shape upside-down T)
    stem = b3d.Box(12, 30, 20, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
    cap = b3d.Box(60, 30, 6, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((0, 0, 20)))
    t_part = stem + cap
    res_t = verify_shape(t_part, code_sha256="t_overhang")
    assert res_t.overhang_area_pct is not None and res_t.overhang_area_pct > 15.0
    assert res_t.cnc_top_accessible_pct is not None and res_t.cnc_top_accessible_pct < 85.0


def test_parametric_variants_all_pass_deterministically() -> None:
    variants = generate_parametric_variants(seed=2026, count_per_family=2)
    assert len(variants) == 10
    sandbox = CADSandbox(backend="subprocess")
    for spec in variants:
        res = sandbox.evaluate(spec.reference_code, spec=spec, compute_ref_similarity=False, use_cache=False)
        assert res.functional_passed, f"{spec.task_id} failed: {[f.detail for f in res.findings if not f.passed]}"


def test_gimbal_yoke_genus_and_dfm() -> None:
    spec = TASKS_BY_ID["t4_gimbal_yoke"]
    sandbox = CADSandbox(backend="subprocess")
    res = sandbox.evaluate(spec.reference_code, spec=spec, compute_ref_similarity=False, use_cache=False)
    assert res.functional_passed is True
    assert res.genus == 6  # 4 base holes + 2 horizontal pivot bores
    assert res.degenerate_triangles == 0
