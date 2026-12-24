"""Deterministic OpenCASCADE B-Rep, mesh, and functional engineering geometry verifier."""

from __future__ import annotations

import hashlib
import math
import tempfile
from pathlib import Path

import build123d as b3d
import numpy as np
import trimesh

from brepbench.dfm import analyze_dfm
from brepbench.fea import FEAResult, solve_fea_step
from brepbench.schemas import (
    CheckFinding,
    ClearanceCylinder,
    KeepInBox,
    KeepOutBox,
    TaskSpec,
    VerifyResult,
)

VERIFIER_VERSION = "0.1.0"


def _normalize_shape(obj: object) -> b3d.Shape:
    """Coerce a build123d BuildPart, Solid, Part, or Compound into a b3d.Shape."""
    if isinstance(obj, b3d.BuildPart):
        obj = obj.part
    if not isinstance(obj, b3d.Shape):
        raise TypeError(f"Expected build123d Shape or BuildPart, got {type(obj).__name__}")
    return obj


def _shape_to_trimesh(shape: b3d.Shape, tolerance: float = 0.08) -> trimesh.Trimesh:
    """Tessellate an OCCT B-Rep shape into a merged Trimesh for topological inspection."""
    verts, tris = shape.tessellate(tolerance)
    if not verts or not tris:
        return trimesh.Trimesh()
    v_arr = np.array([[v.X, v.Y, v.Z] for v in verts], dtype=np.float64)
    f_arr = np.array(tris, dtype=np.int64)
    mesh = trimesh.Trimesh(vertices=v_arr, faces=f_arr, process=True)
    return mesh


def _count_nonmanifold_edges(mesh: trimesh.Trimesh) -> int:
    """Count unique mesh edges whose incident face count != 2 (open boundaries or >2 faces)."""
    if len(mesh.faces) == 0:
        return -1
    edges = np.sort(mesh.edges, axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int(np.sum(counts != 2))


def _make_oriented_cylinder(
    center: tuple[float, float, float],
    axis: tuple[float, float, float],
    radius: float,
    length: float,
) -> b3d.Solid:
    """Construct an exact OCCT cylinder centered at `center` aligned along `axis`."""
    ax = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(ax))
    if norm < 1e-9:
        raise ValueError("Cylinder axis vector cannot be zero")
    ax = ax / norm
    plane = b3d.Plane(origin=b3d.Vector(*center), z_dir=b3d.Vector(*ax))
    cyl = b3d.Cylinder(
        radius=radius,
        height=length,
        align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.CENTER),
    )
    return cyl.moved(b3d.Location(plane))


def _make_box_from_corners(
    min_corner: tuple[float, float, float],
    max_corner: tuple[float, float, float],
) -> b3d.Solid:
    """Construct an axis-aligned OCCT box from min/max corners."""
    dx = max_corner[0] - min_corner[0]
    dy = max_corner[1] - min_corner[1]
    dz = max_corner[2] - min_corner[2]
    if dx <= 0 or dy <= 0 or dz <= 0:
        raise ValueError(f"Degenerate box corners: {min_corner} -> {max_corner}")
    cx = 0.5 * (min_corner[0] + max_corner[0])
    cy = 0.5 * (min_corner[1] + max_corner[1])
    cz = 0.5 * (min_corner[2] + max_corner[2])
    return b3d.Box(dx, dy, dz).moved(b3d.Location((cx, cy, cz)))


def _safe_volume(shape: object | None) -> float:
    """Return non-negative finite B-Rep volume across Part, Solid, Compound, or ShapeList."""
    if shape is None:
        return 0.0
    try:
        solids = shape.solids() if hasattr(shape, "solids") else []
        if not solids:
            return 0.0
        vol = sum(float(s.volume) for s in solids if math.isfinite(float(s.volume)) and float(s.volume) > 0.0)
        return vol if math.isfinite(vol) and vol > 0.0 else 0.0
    except Exception:
        return 0.0


def _probe_wall_thickness(
    mesh: trimesh.Trimesh,
    n_samples: int = 450,
    seed: int = 42,
) -> tuple[float | None, float | None]:
    """Estimate local wall thickness via inward normal ray-casting on a watertight mesh."""
    if len(mesh.faces) < 4 or not mesh.is_watertight:
        return None, None
    rng = np.random.default_rng(seed)
    areas = mesh.area_faces
    total_area = float(np.sum(areas))
    if total_area <= 0:
        return None, None
    probs = areas / total_area
    face_idx = rng.choice(len(mesh.faces), size=n_samples, replace=True, p=probs)
    tris = mesh.triangles[face_idx]
    u = rng.random(n_samples)
    v = rng.random(n_samples)
    mask = u + v > 1.0
    u[mask] = 1.0 - u[mask]
    v[mask] = 1.0 - v[mask]
    w = 1.0 - u - v
    points = (
        tris[:, 0, :] * w[:, None]
        + tris[:, 1, :] * u[:, None]
        + tris[:, 2, :] * v[:, None]
    )
    normals = mesh.face_normals[face_idx]
    eps = 0.05
    origins = points - eps * normals
    directions = -normals

    locs, idx_ray, idx_tri = mesh.ray.intersects_location(
        ray_origins=origins,
        ray_directions=directions,
        multiple_hits=False,
    )
    if len(locs) < 20:
        return None, None

    dists = np.linalg.norm(locs - origins[idx_ray], axis=1) + eps
    # Filter grazing/coplanar corner rays where hit normal is not opposing launch normal
    hit_normals = mesh.face_normals[idx_tri]
    launch_normals = normals[idx_ray]
    opposing = np.sum(hit_normals * launch_normals, axis=1) < -0.55
    valid_dists = dists[opposing & (dists > 0.2)]
    if len(valid_dists) < 15:
        valid_dists = dists[dists > 0.2]
    if len(valid_dists) == 0:
        return None, None
    return float(np.percentile(valid_dists, 5)), float(np.min(valid_dists))


def _compute_reference_similarity(
    candidate: b3d.Shape,
    cand_mesh: trimesh.Trimesh,
    reference: b3d.Shape,
    ref_mesh: trimesh.Trimesh,
    n_points: int = 2048,
    seed: int = 42,
) -> tuple[float | None, float | None, float | None]:
    """Compute exact OCCT B-Rep volumetric IoU + bidirectional Chamfer & Hausdorff95 (mm)."""
    brep_iou: float | None = None
    try:
        inter = candidate & reference
        inter_vol = _safe_volume(inter)
        cand_vol = _safe_volume(candidate)
        ref_vol = _safe_volume(reference)
        union_vol = cand_vol + ref_vol - inter_vol
        if union_vol > 1e-6:
            brep_iou = max(0.0, min(1.0, inter_vol / union_vol))
    except Exception:
        brep_iou = None

    chamfer: float | None = None
    h95: float | None = None
    try:
        np.random.seed(seed)
        pts_c, _ = trimesh.sample.sample_surface(cand_mesh, n_points)
        pts_r, _ = trimesh.sample.sample_surface(ref_mesh, n_points)
        _, d_cr, _ = trimesh.proximity.closest_point(ref_mesh, pts_c)
        _, d_rc, _ = trimesh.proximity.closest_point(cand_mesh, pts_r)
        chamfer = float(0.5 * (np.mean(d_cr) + np.mean(d_rc)))
        h95 = float(max(np.percentile(d_cr, 95), np.percentile(d_rc, 95)))
    except Exception:
        chamfer = None
        h95 = None

    return brep_iou, chamfer, h95


def _check_clearance_cylinder(part: b3d.Shape, cyl: ClearanceCylinder) -> list[CheckFinding]:
    """Verify unobstructed fastener clearance and surrounding support ring via OCCT booleans."""
    findings: list[CheckFinding] = []
    probe_r = max(0.1, 0.5 * cyl.diameter_mm - cyl.clearance_tol_mm)
    bolt_solid = _make_oriented_cylinder(cyl.center, cyl.axis, probe_r, cyl.length_mm)
    intrusion = _safe_volume(part & bolt_solid)
    bolt_ok = intrusion <= 0.15
    findings.append(
        CheckFinding(
            category="clearance",
            name=f"clearance:{cyl.name}",
            passed=bolt_ok,
            detail=(
                f"unobstructed bore d={cyl.diameter_mm:.2f}mm at {cyl.center} (intrusion={intrusion:.3f} mm^3)"
                if bolt_ok
                else f"bore blocked at center={cyl.center}, axis={cyl.axis}, d={cyl.diameter_mm:.2f}mm "
                f"(solid intrudes by {intrusion:.2f} mm^3)"
            ),
            measured=round(intrusion, 4),
            expected=0.0,
        )
    )

    if cyl.require_support_ring:
        inner_r = 0.5 * cyl.diameter_mm + 0.15
        outer_r = 0.5 * cyl.diameter_mm + cyl.support_ring_outer_offset_mm
        outer_cyl = _make_oriented_cylinder(cyl.center, cyl.axis, outer_r, cyl.length_mm)
        inner_cyl = _make_oriented_cylinder(cyl.center, cyl.axis, inner_r, cyl.length_mm + 2.0)
        ring = outer_cyl - inner_cyl
        ring_vol = _safe_volume(ring)
        support_vol = _safe_volume(part & ring)
        frac = support_vol / ring_vol if ring_vol > 1e-6 else 0.0
        ring_ok = frac >= cyl.min_support_fraction
        findings.append(
            CheckFinding(
                category="clearance",
                name=f"support_ring:{cyl.name}",
                passed=ring_ok,
                detail=(
                    f"material around bore {cyl.name} present (fill={frac:.2f} >= {cyl.min_support_fraction:.2f})"
                    if ring_ok
                    else f"missing solid material surrounding bore {cyl.name} at {cyl.center} "
                    f"(hole oversized or plate missing around bore; ring fill={frac:.2f} < {cyl.min_support_fraction:.2f})"
                ),
                measured=round(frac, 4),
                expected=cyl.min_support_fraction,
            )
        )
    return findings


def _check_keep_out(part: b3d.Shape, box: KeepOutBox) -> CheckFinding:
    """Verify keep-out cavity is unobstructed via exact OCCT boolean intersection."""
    solid = _make_box_from_corners(box.min_corner, box.max_corner)
    intrusion = _safe_volume(part & solid)
    ok = intrusion <= box.max_intrusion_mm3
    return CheckFinding(
        category="keep_out",
        name=f"keep_out:{box.name}",
        passed=ok,
        detail=(
            f"keep-out '{box.name}' clear (intrusion={intrusion:.2f} mm^3)"
            if ok
            else f"keep-out '{box.name}' [{box.min_corner}..{box.max_corner}] violated by {intrusion:.2f} mm^3"
        ),
        measured=round(intrusion, 3),
        expected=box.max_intrusion_mm3,
    )


def _check_keep_in(part: b3d.Shape, box: KeepInBox) -> CheckFinding:
    """Verify part stays inside keep-in spatial envelope via OCCT boolean subtraction."""
    solid = _make_box_from_corners(box.min_corner, box.max_corner)
    protrusion = _safe_volume(part - solid)
    ok = protrusion <= box.max_protrusion_mm3
    return CheckFinding(
        category="keep_in",
        name="keep_in_envelope",
        passed=ok,
        detail=(
            f"within keep-in envelope (protrusion={protrusion:.2f} mm^3)"
            if ok
            else f"part protrudes outside keep-in box [{box.min_corner}..{box.max_corner}] by {protrusion:.2f} mm^3"
        ),
        measured=round(protrusion, 3),
        expected=box.max_protrusion_mm3,
    )


def _classify_failure_bucket(res: VerifyResult) -> str:
    """Assign primary deterministic failure category for benchmark taxonomy."""
    if not res.exec_ok:
        err = (res.exec_error or "").lower()
        if any(k in err for k in ("syntaxerror", "indentationerror", "importerror", "blocked import", "blocked builtin")):
            return "syntax_or_import_error"
        return "kernel_runtime_error"
    if not res.brep_valid:
        return "invalid_brep_topology"
    if res.num_solids != 1 and any(f.name == "connected_solids" and not f.passed for f in res.findings):
        return "disconnected_solids"
    if not res.step_roundtrip_ok:
        return "step_roundtrip_error"
    if not (res.mesh_watertight and res.mesh_manifold and res.mesh_winding_consistent):
        return "non_manifold_or_open_mesh"
    for cat, bucket in (
        ("bbox", "bbox_or_alignment_error"),
        ("clearance", "clearance_blocked"),
        ("keep_out", "keepout_violation"),
        ("keep_in", "keepout_violation"),
        ("wall_thickness", "wall_thickness_violation"),
        ("volume", "volume_out_of_range"),
        ("fea_stress", "fea_structural_failure"),
        ("fea_deflection", "fea_structural_failure"),
    ):
        if any(f.category == cat and not f.passed for f in res.findings):
            return bucket
    return "none"


def verify_shape(
    shape_obj: object,
    *,
    code_sha256: str,
    spec: TaskSpec | None = None,
    reference_shape: b3d.Shape | None = None,
    step_out_path: Path | None = None,
    fea_render_path: Path | None = None,
    exec_time_s: float = 0.0,
) -> VerifyResult:
    """Run hard B-Rep/mesh validity gate, functional engineering checks, and reference similarity."""
    shape = _normalize_shape(shape_obj)
    findings: list[CheckFinding] = []

    # 1. OpenCASCADE B-Rep topological validity & connected solids
    brep_valid = bool(shape.is_valid)
    solids = list(shape.solids())
    num_solids = len(solids)
    expected_solids = spec.expected_solids if spec else 1
    solids_ok = num_solids == expected_solids

    vol = _safe_volume(shape)
    try:
        area = float(shape.area) if math.isfinite(shape.area) else 0.0
    except Exception:
        area = 0.0

    findings.append(
        CheckFinding(
            category="topology",
            name="brep_valid",
            passed=brep_valid and vol > 0.0 and area > 0.0,
            detail=(
                f"OCCT BRepCheck valid (vol={vol:.1f} mm^3, area={area:.1f} mm^2)"
                if brep_valid and vol > 0.0
                else f"OCCT BRepCheck FAILED (is_valid={brep_valid}, vol={vol:.2f})"
            ),
        )
    )
    findings.append(
        CheckFinding(
            category="topology",
            name="connected_solids",
            passed=solids_ok,
            detail=(
                f"solid count={num_solids} (expected {expected_solids})"
                if solids_ok
                else f"disconnected/missing solids: found {num_solids}, expected {expected_solids}"
            ),
            measured=float(num_solids),
            expected=float(expected_solids),
        )
    )

    # 2. STEP export + round-trip re-import integrity
    step_roundtrip_ok = False
    step_sha256: str | None = None
    tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    try:
        if step_out_path is None:
            tmp_dir = tempfile.TemporaryDirectory()
            step_path = Path(tmp_dir.name) / "part.step"
        else:
            step_out_path.parent.mkdir(parents=True, exist_ok=True)
            step_path = step_out_path
        b3d.export_step(shape, str(step_path))
        raw_bytes = step_path.read_bytes()
        step_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        reloaded = b3d.import_step(str(step_path))
        reloaded_vol = _safe_volume(reloaded)
        rel_err = abs(reloaded_vol - vol) / max(vol, 1e-6)
        step_roundtrip_ok = bool(reloaded.is_valid) and rel_err < 0.005 and len(reloaded.solids()) == num_solids
        findings.append(
            CheckFinding(
                category="step_roundtrip",
                name="step_export_reimport",
                passed=step_roundtrip_ok,
                detail=(
                    f"STEP round-trip valid (vol drift={rel_err * 100:.3f}%)"
                    if step_roundtrip_ok
                    else f"STEP round-trip failed (valid={reloaded.is_valid}, vol drift={rel_err * 100:.2f}%)"
                ),
            )
        )
    except Exception as exc:
        findings.append(
            CheckFinding(
                category="step_roundtrip",
                name="step_export_reimport",
                passed=False,
                detail=f"STEP export/re-import raised {type(exc).__name__}: {exc}",
            )
        )
        step_path = None

    # 3. Tessellated mesh checks (watertight, manifold edges, winding, Euler characteristic)
    mesh = _shape_to_trimesh(shape, tolerance=0.08)
    nonmanifold = _count_nonmanifold_edges(mesh)
    mesh_watertight = bool(len(mesh.faces) > 0 and mesh.is_watertight)
    mesh_manifold = bool(nonmanifold == 0)
    mesh_winding = bool(len(mesh.faces) > 0 and mesh.is_winding_consistent)
    euler = int(mesh.euler_number) if len(mesh.faces) > 0 else None

    findings.append(
        CheckFinding(
            category="mesh",
            name="watertight_and_manifold",
            passed=mesh_watertight and mesh_manifold and mesh_winding,
            detail=(
                f"watertight, 0 non-manifold edges, consistent winding (Euler={euler})"
                if (mesh_watertight and mesh_manifold and mesh_winding)
                else f"mesh defect: watertight={mesh_watertight}, non_manifold_edges={nonmanifold}, winding={mesh_winding}"
            ),
            measured=float(nonmanifold),
            expected=0.0,
        )
    )

    hard_valid = bool(
        brep_valid
        and vol > 0.0
        and area > 0.0
        and solids_ok
        and step_roundtrip_ok
        and mesh_watertight
        and mesh_manifold
        and mesh_winding
    )

    # Bounding box & mass
    bb = shape.bounding_box()
    bb_min = (round(float(bb.min.X), 3), round(float(bb.min.Y), 3), round(float(bb.min.Z), 3))
    bb_max = (round(float(bb.max.X), 3), round(float(bb.max.Y), 3), round(float(bb.max.Z), 3))
    bb_size = (round(float(bb.size.X), 3), round(float(bb.size.Y), 3), round(float(bb.size.Z), 3))
    density = spec.material_density_g_cm3 if spec else 2.70
    mass_g = round((vol / 1000.0) * density, 2)

    wall_p05, wall_min = _probe_wall_thickness(mesh) if mesh_watertight else (None, None)
    dfm = analyze_dfm(mesh)

    # 4. Task-specific functional engineering checks
    if spec is not None:
        exp_x, exp_y, exp_z = spec.bbox_size_mm
        tol = spec.bbox_tol_mm
        bbox_ok = (
            abs(bb_size[0] - exp_x) <= tol
            and abs(bb_size[1] - exp_y) <= tol
            and abs(bb_size[2] - exp_z) <= tol
        )
        findings.append(
            CheckFinding(
                category="bbox",
                name="bounding_box_dimensions",
                passed=bbox_ok,
                detail=(
                    f"bbox={bb_size} mm matches ({exp_x}, {exp_y}, {exp_z}) ±{tol} mm"
                    if bbox_ok
                    else f"bbox={bb_size} mm outside expected ({exp_x}, {exp_y}, {exp_z}) ±{tol} mm"
                ),
            )
        )

        if spec.align_origin_centered_xy_z0:
            cx = 0.5 * (bb_min[0] + bb_max[0])
            cy = 0.5 * (bb_min[1] + bb_max[1])
            z0 = bb_min[2]
            align_ok = abs(cx) <= tol and abs(cy) <= tol and abs(z0) <= tol
            findings.append(
                CheckFinding(
                    category="bbox",
                    name="origin_alignment",
                    passed=align_ok,
                    detail=(
                        f"aligned at XY center=({cx:.2f}, {cy:.2f}), z_min={z0:.2f} mm"
                        if align_ok
                        else f"misaligned: XY center=({cx:.2f}, {cy:.2f}), z_min={z0:.2f} mm "
                        f"(must be centered at X=0, Y=0 with bottom face on Z=0 ±{tol} mm)"
                    ),
                )
            )

        vol_ok = spec.min_volume_mm3 <= vol <= spec.max_volume_mm3
        findings.append(
            CheckFinding(
                category="volume",
                name="volume_and_mass_budget",
                passed=vol_ok,
                detail=(
                    f"vol={vol:.1f} mm^3 ({mass_g:.1f} g) within [{spec.min_volume_mm3:.0f}, {spec.max_volume_mm3:.0f}] mm^3"
                    if vol_ok
                    else f"vol={vol:.1f} mm^3 ({mass_g:.1f} g) outside [{spec.min_volume_mm3:.0f}, {spec.max_volume_mm3:.0f}] mm^3"
                ),
                measured=round(vol, 2),
                expected=round(0.5 * (spec.min_volume_mm3 + spec.max_volume_mm3), 2),
            )
        )

        if spec.min_wall_mm is not None:
            # Allow 15% tolerance on p05 ray thickness for chamfers/corners
            wall_ok = wall_p05 is not None and wall_p05 >= spec.min_wall_mm * 0.85
            findings.append(
                CheckFinding(
                    category="wall_thickness",
                    name="min_wall_thickness",
                    passed=wall_ok,
                    detail=(
                        f"wall p05={wall_p05:.2f} mm >= {spec.min_wall_mm * 0.85:.2f} mm (spec {spec.min_wall_mm:.2f} mm)"
                        if wall_ok and wall_p05 is not None
                        else f"thin wall detected: p05={wall_p05} mm < required {spec.min_wall_mm * 0.85:.2f} mm"
                    ),
                    measured=round(wall_p05, 3) if wall_p05 is not None else None,
                    expected=spec.min_wall_mm,
                )
            )

        for cyl in spec.clearance_cylinders:
            findings.extend(_check_clearance_cylinder(shape, cyl))

        for kbox in spec.keep_out_boxes:
            findings.append(_check_keep_out(shape, kbox))

        if spec.keep_in_box is not None:
            findings.append(_check_keep_in(shape, spec.keep_in_box))

    # 4b. 3D C3D10 Linear Elasticity FEA check (runs on hard_valid solids when load case is specified)
    fea_res: FEAResult | None = None
    if spec is not None and spec.fea_load_case is not None:
        if hard_valid and step_path is not None and step_path.exists():
            fea_res = solve_fea_step(step_path, spec.fea_load_case, render_out=fea_render_path)
            lc = spec.fea_load_case
            findings.append(
                CheckFinding(
                    category="fea_stress",
                    name="fea_safety_factor",
                    passed=fea_res.ok and fea_res.passed_stress,
                    detail=(
                        f"3D C3D10 FEA p99 von Mises={fea_res.p99_von_mises_mpa:.1f} MPa, SF={fea_res.safety_factor:.2f} >= {lc.min_safety_factor:.1f}"
                        if fea_res.ok and fea_res.passed_stress
                        else (
                            f"3D C3D10 FEA solve failed: {fea_res.error}"
                            if not fea_res.ok
                            else f"structural overstress: p99 von Mises={fea_res.p99_von_mises_mpa:.1f} MPa (SF={fea_res.safety_factor:.2f} < {lc.min_safety_factor:.1f}) "
                            f"at stress hotspot={fea_res.hotspot_xyz_mm} mm"
                        )
                    ),
                    measured=fea_res.safety_factor if fea_res.ok else None,
                    expected=lc.min_safety_factor,
                )
            )
            findings.append(
                CheckFinding(
                    category="fea_deflection",
                    name="fea_max_deflection",
                    passed=fea_res.ok and fea_res.passed_deflection,
                    detail=(
                        f"3D C3D10 FEA max deflection={fea_res.max_displacement_mm:.4f} mm <= {lc.max_displacement_mm:.2f} mm"
                        if fea_res.ok and fea_res.passed_deflection
                        else (
                            f"3D C3D10 FEA solve failed: {fea_res.error}"
                            if not fea_res.ok
                            else f"excessive deflection: max δ={fea_res.max_displacement_mm:.4f} mm > {lc.max_displacement_mm:.2f} mm "
                            f"(stress hotspot={fea_res.hotspot_xyz_mm} mm)"
                        )
                    ),
                    measured=fea_res.max_displacement_mm if fea_res.ok else None,
                    expected=lc.max_displacement_mm,
                )
            )
        else:
            findings.append(
                CheckFinding(
                    category="fea_stress",
                    name="fea_safety_factor",
                    passed=False,
                    detail="FEA skipped because geometry failed hard B-Rep/mesh validity gate",
                )
            )

    if tmp_dir is not None:
        tmp_dir.cleanup()

    passed_checks = sum(1 for f in findings if f.passed)
    total_checks = len(findings)
    functional_passed = bool(hard_valid and total_checks > 0 and passed_checks == total_checks)

    # 5. Graded similarity strictly gated on hard_valid == True
    brep_iou: float | None = None
    chamfer: float | None = None
    h95: float | None = None
    if hard_valid and reference_shape is not None:
        ref_mesh = _shape_to_trimesh(reference_shape, tolerance=0.08)
        brep_iou, chamfer, h95 = _compute_reference_similarity(shape, mesh, reference_shape, ref_mesh)

    # Composite deterministic RLVR reward: STRICTLY 0.0 if hard_valid fails!
    if not hard_valid:
        reward = 0.0
    elif functional_passed:
        iou_bonus = 0.20 * brep_iou if brep_iou is not None else 0.20
        reward = round(0.80 + iou_bonus, 4)
    else:
        func_findings = [f for f in findings if f.category not in ("topology", "step_roundtrip", "mesh")]
        func_ratio = (
            sum(1 for f in func_findings if f.passed) / len(func_findings)
            if func_findings
            else 0.0
        )
        reward = round(0.25 + 0.50 * func_ratio, 4)

    result = VerifyResult(
        task_id=spec.task_id if spec else None,
        code_sha256=code_sha256,
        exec_ok=True,
        exec_time_s=round(exec_time_s, 3),
        brep_valid=brep_valid,
        num_solids=num_solids,
        step_roundtrip_ok=step_roundtrip_ok,
        step_sha256=step_sha256,
        mesh_watertight=mesh_watertight,
        mesh_manifold=mesh_manifold,
        mesh_nonmanifold_edges=nonmanifold,
        mesh_winding_consistent=mesh_winding,
        euler_characteristic=euler,
        hard_valid=hard_valid,
        bbox_min_mm=bb_min,
        bbox_max_mm=bb_max,
        bbox_size_mm=bb_size,
        volume_mm3=round(vol, 2),
        surface_area_mm2=round(area, 2),
        mass_g=mass_g,
        wall_thickness_p05_mm=round(wall_p05, 3) if wall_p05 is not None else None,
        wall_thickness_min_mm=round(wall_min, 3) if wall_min is not None else None,
        genus=dfm.genus,
        degenerate_triangles=dfm.degenerate_triangles,
        overhang_area_pct=dfm.overhang_area_pct,
        cnc_top_accessible_pct=dfm.cnc_top_accessible_pct,
        cnc_dual_setup_accessible_pct=dfm.cnc_dual_setup_accessible_pct,
        fea=fea_res,
        functional_passed=functional_passed,
        passed_checks=passed_checks,
        total_checks=total_checks,
        findings=findings,
        brep_iou=round(brep_iou, 4) if brep_iou is not None else None,
        chamfer_mm=round(chamfer, 3) if chamfer is not None else None,
        hausdorff95_mm=round(h95, 3) if h95 is not None else None,
        reward=reward,
    )
    result.failure_bucket = _classify_failure_bucket(result)
    return result


def verify_step_file(step_path: Path, spec: TaskSpec | None = None) -> VerifyResult:
    """Validate an existing STEP file on disk with the full B-Rep/mesh/functional verifier."""
    raw = step_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        shape = b3d.import_step(str(step_path))
    except Exception as exc:
        res = VerifyResult(
            task_id=spec.task_id if spec else None,
            code_sha256=digest,
            exec_ok=False,
            exec_error=f"STEP import failed: {type(exc).__name__}: {exc}",
            findings=[
                CheckFinding(
                    category="execution",
                    name="step_import",
                    passed=False,
                    detail=f"STEP import failed: {exc}",
                )
            ],
        )
        res.failure_bucket = "kernel_runtime_error"
        return res
    return verify_shape(shape, code_sha256=digest, spec=spec)


def format_diagnostics(res: VerifyResult, mode: str = "full") -> str:
    """Format deterministic verifier feedback for closed-loop agent repair."""
    if not res.exec_ok:
        return f"EXECUTION FAILED:\n{res.exec_error}\nFix the build123d script so it executes cleanly and assigns the final solid to `result`."
    if mode == "kernel_only":
        if res.hard_valid:
            return (
                f"Execution succeeded and STEP exported (bbox={res.bbox_size_mm} mm, "
                f"vol={res.volume_mm3:.1f} mm^3, solids={res.num_solids}). "
                "Verify every dimensional and feature requirement from the specification carefully."
            )
        bad_topo = [f for f in res.findings if f.category in ("topology", "step_roundtrip", "mesh") and not f.passed]
        lines = ["KERNEL / TOPOLOGY VALIDATION FAILED:"] + [f"- {f.name}: {f.detail}" for f in bad_topo]
        return "\n".join(lines)

    if res.functional_passed:
        return "ALL DETERMINISTIC B-REP, MESH, AND ENGINEERING CHECKS PASSED."

    failed = [f for f in res.findings if not f.passed]
    lines = [
        f"VERIFICATION FAILED ({res.passed_checks}/{res.total_checks} checks passed | "
        f"hard_valid={res.hard_valid} | bbox={res.bbox_size_mm} mm | vol={res.volume_mm3:.1f} mm^3):",
    ]
    for f in failed:
        lines.append(f"- FAIL [{f.category}/{f.name}]: {f.detail}")
    lines.append(
        "Repair ONLY the failing geometry/dimensions/alignment while keeping a single watertight, valid B-Rep solid assigned to `result`."
    )
    return "\n".join(lines)
