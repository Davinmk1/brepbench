"""Adversarial verification tests proving broken or gamed geometry is reliably caught."""

from __future__ import annotations

import build123d as b3d

from brepbench.tasks import TASKS_BY_ID
from brepbench.verifier import format_diagnostics, verify_shape


def test_valid_reference_passes_all_gates() -> None:
    spec = TASKS_BY_ID["t1_mounting_plate"]
    plate = b3d.Box(60, 40, 6, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
    for sx in (-1, 1):
        for sy in (-1, 1):
            plate = plate - b3d.Cylinder(2.2, 20).moved(b3d.Location((sx * 24, sy * 14, 3)))

    res = verify_shape(plate, code_sha256="ref", spec=spec, reference_shape=plate)
    assert res.hard_valid is True
    assert res.functional_passed is True
    assert res.step_roundtrip_ok is True
    assert res.mesh_watertight is True
    assert res.mesh_nonmanifold_edges == 0
    assert res.brep_iou is not None and res.brep_iou > 0.99
    assert res.chamfer_mm is not None and res.chamfer_mm < 0.25
    assert res.reward >= 0.99
    assert res.failure_bucket == "none"


def test_blocked_bolt_hole_caught_despite_high_iou() -> None:
    """A plate missing one M4 hole has >0.98 IoU but must fail clearance verification."""
    spec = TASKS_BY_ID["t1_mounting_plate"]
    ref = b3d.Box(60, 40, 6, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
    for sx in (-1, 1):
        for sy in (-1, 1):
            ref = ref - b3d.Cylinder(2.2, 20).moved(b3d.Location((sx * 24, sy * 14, 3)))

    # Omit the (-24, 14) hole
    bad = b3d.Box(60, 40, 6, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
    for sx, sy in [(-1, -1), (1, -1), (1, 1)]:
        bad = bad - b3d.Cylinder(2.2, 20).moved(b3d.Location((sx * 24, sy * 14, 3)))

    res = verify_shape(bad, code_sha256="missing_hole", spec=spec, reference_shape=ref)
    assert res.hard_valid is True
    assert res.brep_iou is not None and res.brep_iou > 0.98
    assert res.functional_passed is False
    assert res.failure_bucket == "clearance_blocked"
    assert "clearance:m4_4" in format_diagnostics(res, mode="full")


def test_clearance_anti_cheat_requires_surrounding_material() -> None:
    """Shrinking the plate so bolt cylinders sit in empty air must fail support-ring checks."""
    spec = TASKS_BY_ID["t1_mounting_plate"]
    tiny = b3d.Box(20, 15, 6, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))

    res = verify_shape(tiny, code_sha256="tiny", spec=spec)
    assert res.hard_valid is True
    assert res.functional_passed is False
    ring_fails = [f for f in res.findings if f.name.startswith("support_ring:") and not f.passed]
    assert len(ring_fails) == 4


def test_disconnected_solids_zero_reward_and_gate_similarity() -> None:
    """Floating disconnected solids must fail hard_valid and suppress downstream IoU/Chamfer."""
    spec = TASKS_BY_ID["t1_mounting_plate"]
    a = b3d.Box(20, 40, 6, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((-20, 0, 0)))
    b = b3d.Box(20, 40, 6, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((20, 0, 0)))
    compound = b3d.Compound(children=[a, b])

    res = verify_shape(compound, code_sha256="disconnected", spec=spec, reference_shape=a)
    assert res.num_solids == 2
    assert res.hard_valid is False
    assert res.reward == 0.0
    assert res.brep_iou is None
    assert res.chamfer_mm is None
    assert res.failure_bucket == "disconnected_solids"


def test_keep_out_intrusion_caught() -> None:
    """Solid rib blocking an enclosure's internal PCB keep-out cavity must fail."""
    spec = TASKS_BY_ID["t3_electronics_enclosure"]
    outer = b3d.Box(90, 60, 30, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
    cavity = b3d.Box(84, 54, 28, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((0, 0, 3)))
    port = b3d.Box(8, 14, 10, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((43.5, 0, 8)))
    bar = b3d.Box(86, 6, 12, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((0, 0, 10)))
    bad = (outer - cavity - port) + bar

    res = verify_shape(bad, code_sha256="blocked_cavity", spec=spec)
    assert res.hard_valid is True
    assert res.functional_passed is False
    assert any(f.name == "keep_out:pcb_cavity" and not f.passed for f in res.findings)


def test_thin_wall_caught() -> None:
    """Paper-thin 0.7 mm walls must be flagged by the ray-cast wall thickness probe."""
    spec = TASKS_BY_ID["t3_electronics_enclosure"]
    outer = b3d.Box(90, 60, 30, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
    cavity = b3d.Box(88.6, 58.6, 29.3, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((0, 0, 0.7)))
    thin = outer - cavity

    res = verify_shape(thin, code_sha256="thin_walls", spec=spec)
    assert res.hard_valid is True
    assert res.wall_thickness_p05_mm is not None and res.wall_thickness_p05_mm < 1.2
    assert any(f.name == "min_wall_thickness" and not f.passed for f in res.findings)


def test_origin_misalignment_caught() -> None:
    """Shifting a valid part off the X=0, Y=0, Z=0 datum must fail alignment checks."""
    spec = TASKS_BY_ID["t1_flanged_spacer"]
    flange = b3d.Cylinder(14.0, 5.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
    barrel = b3d.Cylinder(8.0, 13.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((0, 0, 5)))
    bore = b3d.Cylinder(4.1, 24.0).moved(b3d.Location((0, 0, 9)))
    shifted = ((flange + barrel) - bore).moved(b3d.Location((10, 0, 0)))

    res = verify_shape(shifted, code_sha256="shifted", spec=spec)
    assert res.hard_valid is True
    assert res.functional_passed is False
    assert any(f.name == "origin_alignment" and not f.passed for f in res.findings)
