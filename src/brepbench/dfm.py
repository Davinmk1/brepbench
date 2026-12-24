"""Design-for-Manufacturing (DFM) geometric analyzers: CNC 3-axis accessibility and additive overhangs."""

from __future__ import annotations

import numpy as np
import trimesh
from pydantic import BaseModel


class DFMReport(BaseModel):
    """Deterministic manufacturability metrics derived directly from mesh normals and ray-casting."""

    genus: int | None = None
    degenerate_triangles: int = 0
    overhang_area_pct: float | None = None
    cnc_top_accessible_pct: float | None = None
    cnc_dual_setup_accessible_pct: float | None = None


def analyze_dfm(
    mesh: trimesh.Trimesh,
    *,
    overhang_angle_deg: float = 45.0,
    n_rays: int = 500,
    seed: int = 42,
) -> DFMReport:
    """Compute topological genus, 45-deg additive overhang ratio, and +/-Z 3-axis CNC ray accessibility."""
    if len(mesh.faces) == 0:
        return DFMReport()

    areas = mesh.area_faces
    total_area = float(np.sum(areas))
    degen = int(np.sum(areas < 1e-8))
    genus = int(round(1.0 - 0.5 * mesh.euler_number)) if mesh.is_watertight else None

    if total_area <= 1e-9:
        return DFMReport(genus=genus, degenerate_triangles=degen)

    # 1. Additive manufacturing overhang area (> overhang_angle_deg from vertical, off the build plate)
    z_min = float(mesh.bounds[0, 2])
    face_z = mesh.triangles_center[:, 2]
    normals = mesh.face_normals
    # Downward-facing beyond 45 deg from vertical means nz < -sin(45 deg) == -cos(45 deg)
    thresh = -float(np.cos(np.radians(overhang_angle_deg)))
    overhang_mask = (normals[:, 2] < thresh) & (face_z > z_min + 0.25)
    overhang_pct = round(100.0 * float(np.sum(areas[overhang_mask])) / total_area, 2)

    # 2. 3-axis CNC vertical tool accessibility via +Z (top setup) and +/-Z (flip setup) ray-casting
    if not mesh.is_watertight or len(mesh.faces) < 4:
        return DFMReport(
            genus=genus,
            degenerate_triangles=degen,
            overhang_area_pct=overhang_pct,
        )

    rng = np.random.default_rng(seed)
    probs = areas / total_area
    face_idx = rng.choice(len(mesh.faces), size=n_rays, replace=True, p=probs)
    tris = mesh.triangles[face_idx]
    u = rng.random(n_rays)
    v = rng.random(n_rays)
    swap = u + v > 1.0
    u[swap] = 1.0 - u[swap]
    v[swap] = 1.0 - v[swap]
    w = 1.0 - u - v
    pts = tris[:, 0, :] * w[:, None] + tris[:, 1, :] * u[:, None] + tris[:, 2, :] * v[:, None]
    pt_normals = normals[face_idx]

    eps = 0.08
    origins = pts + eps * pt_normals

    # Ray cast straight up (+Z) and straight down (-Z): a point is accessible from +Z if its normal
    # has non-negative Z (or is vertical wall, nz >= -0.05) AND a +Z ray clears the mesh cleanly.
    up_dirs = np.tile(np.array([[0.0, 0.0, 1.0]]), (n_rays, 1))
    down_dirs = np.tile(np.array([[0.0, 0.0, -1.0]]), (n_rays, 1))

    hit_up = mesh.ray.intersects_any(ray_origins=origins, ray_directions=up_dirs)
    hit_down = mesh.ray.intersects_any(ray_origins=origins, ray_directions=down_dirs)

    # Accessible from top (+Z setup) if upward/vertical face not shadowed above
    top_ok = (pt_normals[:, 2] >= -0.05) & (~hit_up)
    # Accessible from bottom (-Z flip setup) if downward/vertical face not shadowed below
    bot_ok = (pt_normals[:, 2] <= 0.05) & (~hit_down)
    dual_ok = top_ok | bot_ok

    return DFMReport(
        genus=genus,
        degenerate_triangles=degen,
        overhang_area_pct=overhang_pct,
        cnc_top_accessible_pct=round(100.0 * float(np.mean(top_ok)), 1),
        cnc_dual_setup_accessible_pct=round(100.0 * float(np.mean(dual_ok)), 1),
    )
