"""Headless 4-view orthographic + isometric CAD renderer for multimodal evals and visual reports."""

from __future__ import annotations

from pathlib import Path

import build123d as b3d
import matplotlib
import numpy as np
import trimesh

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402


def _render_panel(
    ax: plt.Axes,
    mesh: trimesh.Trimesh,
    elev: float,
    azim: float,
    title: str,
    face_color: tuple[float, float, float] = (0.34, 0.54, 0.76),
) -> None:
    """Render one shaded 3D view of a tessellated CAD mesh onto a matplotlib 3D axis."""
    tris = mesh.triangles
    normals = mesh.face_normals

    # Directional key + fill lighting for crisp mechanical surface shading
    light1 = np.array([0.55, 0.45, 0.70])
    light1 /= np.linalg.norm(light1)
    light2 = np.array([-0.60, -0.35, 0.40])
    light2 /= np.linalg.norm(light2)

    nd1 = np.clip(normals @ light1, 0.0, 1.0)
    nd2 = np.clip(normals @ light2, 0.0, 1.0)
    intensity = np.clip(0.28 + 0.58 * nd1 + 0.22 * nd2, 0.18, 1.0)

    base = np.asarray(face_color, dtype=np.float64)
    colors = np.clip(intensity[:, None] * base[None, :], 0.0, 1.0)
    rgba = np.concatenate([colors, np.ones((len(colors), 1))], axis=1)

    poly = Poly3DCollection(tris, facecolors=rgba, edgecolors=(0.12, 0.16, 0.22, 0.16), linewidths=0.2)
    ax.add_collection3d(poly)

    bounds = mesh.bounds
    center = 0.5 * (bounds[0] + bounds[1])
    span = float(np.max(bounds[1] - bounds[0])) * 0.58
    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(center[2] - span, center[2] + span)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_title(title, fontsize=9, fontweight="bold", color="#111827", pad=2)
    ax.set_axis_off()


def render_multiview(
    shape_or_step: b3d.Shape | Path | str,
    out_path: Path,
    *,
    header: str = "",
    status_badge: str = "",
    passed: bool | None = None,
    dpi: int = 150,
) -> Path:
    """Render a 2x2 sheet (Isometric, Top XY, Front XZ, Right YZ) to PNG."""
    if isinstance(shape_or_step, (str, Path)):
        shape = b3d.import_step(str(shape_or_step))
    elif isinstance(shape_or_step, b3d.BuildPart):
        shape = shape_or_step.part
    else:
        shape = shape_or_step

    verts, tris = shape.tessellate(0.12)
    mesh = trimesh.Trimesh(
        vertices=np.array([[v.X, v.Y, v.Z] for v in verts], dtype=np.float64),
        faces=np.array(tris, dtype=np.int64),
        process=True,
    )
    if len(mesh.faces) == 0:
        raise ValueError("Cannot render empty CAD mesh")

    # Keep render crisp and fast on complex fillets
    if len(mesh.faces) > 6500:
        verts, tris = shape.tessellate(0.30)
        mesh = trimesh.Trimesh(
            vertices=np.array([[v.X, v.Y, v.Z] for v in verts], dtype=np.float64),
            faces=np.array(tris, dtype=np.int64),
            process=True,
        )

    face_color = (0.28, 0.56, 0.44) if passed is True else (0.76, 0.34, 0.32) if passed is False else (0.34, 0.54, 0.76)

    fig = plt.figure(figsize=(7.2, 7.4), facecolor="#ffffff")
    views = [
        (28, -52, "Isometric"),
        (90, -90, "Top (XY)"),
        (0, -90, "Front (XZ)"),
        (0, 0, "Right (YZ)"),
    ]
    for idx, (elev, azim, label) in enumerate(views, start=1):
        ax = fig.add_subplot(2, 2, idx, projection="3d", facecolor="#f8fafc")
        _render_panel(ax, mesh, elev, azim, label, face_color=face_color)

    if header:
        fig.suptitle(header, fontsize=11, fontweight="bold", color="#0f172a", y=0.98)
    if status_badge:
        badge_color = "#166534" if passed is True else "#991b1b" if passed is False else "#334155"
        fig.text(0.5, 0.015, status_badge, ha="center", fontsize=8.5, color=badge_color, family="monospace")

    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.05, wspace=0.04, hspace=0.08)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return out_path
