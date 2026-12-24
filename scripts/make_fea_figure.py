"""Render side-by-side 3D C3D10 FEA von Mises stress comparison (un-gusseted FAIL vs gusseted PASS)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import build123d as b3d
from PIL import Image

from brepbench.fea import solve_fea_step
from brepbench.tasks import TASKS_BY_ID


def main() -> None:
    spec = TASKS_BY_ID["t3_gusseted_l_bracket"]
    assert spec.fea_load_case is not None

    base = b3d.Box(60, 50, 6, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
    wall = b3d.Box(60, 6, 55, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((0, 22, 0)))
    plain = base + wall
    for sx in (-1, 1):
        plain = plain - b3d.Cylinder(2.7, 14.0).moved(b3d.Location((sx * 12, -8, 3)))
        plain = plain - b3d.Cylinder(2.7, 14.0).rotate(b3d.Axis.X, 90).moved(b3d.Location((sx * 12, 22, 34)))

    ns: dict[str, object] = {"b3d": b3d}
    exec(spec.reference_code, ns, ns)  # noqa: S102
    gusseted = ns["result"]
    assert isinstance(gusseted, b3d.Shape)

    out_dir = Path("benchmarks/figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        p1 = Path(tmp) / "plain.step"
        p2 = Path(tmp) / "gusseted.step"
        b3d.export_step(plain, str(p1))
        b3d.export_step(gusseted, str(p2))

        f1 = out_dir / "fea_bracket_plain_fail.png"
        f2 = out_dir / "fea_bracket_gusseted_pass.png"
        r1 = solve_fea_step(p1, spec.fea_load_case, mesh_size_mm=5.0, render_out=f1, render_vmax_mpa=155.0)
        r2 = solve_fea_step(p2, spec.fea_load_case, mesh_size_mm=5.0, render_out=f2, render_vmax_mpa=155.0)
        print("PLAIN:   ", r1.model_dump())
        print("GUSSETED:", r2.model_dump())

        im1 = Image.open(f1).convert("RGB")
        im2 = Image.open(f2).convert("RGB")
        pad = 20
        canvas = Image.new("RGB", (max(im1.width, im2.width), im1.height + im2.height + pad), (255, 255, 255))
        canvas.paste(im1, (0, 0))
        canvas.paste(im2, (0, im1.height + pad))
        canvas.save(out_dir / "fea_redesign_comparison.png")


if __name__ == "__main__":
    main()
