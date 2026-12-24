"""Seeded parametric task generator for zero-contamination held-out generalization and corpus stress audits."""

from __future__ import annotations

import math
import random

from brepbench.schemas import ClearanceCylinder, KeepInBox, KeepOutBox, TaskSpec


def _keepin(dx: float, dy: float, dz: float, margin: float = 0.75) -> KeepInBox:
    return KeepInBox(
        min_corner=(-dx / 2 - margin, -dy / 2 - margin, -margin),
        max_corner=(dx / 2 + margin, dy / 2 + margin, dz + margin),
        max_protrusion_mm3=2.0,
    )


def generate_parametric_variants(seed: int = 2026, count_per_family: int = 2) -> list[TaskSpec]:
    """Generate fresh unseen parametric mechanical tasks from deterministic seeded dimensions."""
    rng = random.Random(seed)
    variants: list[TaskSpec] = []

    for i in range(count_per_family):
        # Family 1: Parametric 4-hole mounting plate
        lx = float(rng.choice([54, 64, 72, 84]))
        ly = float(rng.choice([36, 44, 52]))
        lz = float(rng.choice([5, 6, 8]))
        px = round(lx / 2 - rng.choice([7.0, 8.0, 9.0]), 1)
        py = round(ly / 2 - rng.choice([6.0, 7.0]), 1)
        hd = float(rng.choice([3.4, 4.4, 5.4]))
        vol_est = lx * ly * lz - 4 * math.pi * (hd / 2) ** 2 * lz
        variants.append(
            TaskSpec(
                task_id=f"ho_plate_{seed}_{i}",
                tier=1,
                title=f"Held-Out Mounting Plate ({lx:.0f}x{ly:.0f}x{lz:.0f})",
                prompt=(
                    f"Design a rectangular plate measuring {lx:.0f} mm (X) by {ly:.0f} mm (Y) by {lz:.0f} mm (Z), "
                    f"centered in X/Y with bottom face on Z = 0. "
                    f"Cut four vertical through-holes of diameter {hd:.1f} mm at (±{px:.1f}, ±{py:.1f}) mm."
                ),
                bbox_size_mm=(lx, ly, lz),
                min_volume_mm3=round(vol_est * 0.96, 1),
                max_volume_mm3=round(vol_est * 1.04, 1),
                min_wall_mm=2.5,
                keep_in_box=_keepin(lx, ly, lz),
                clearance_cylinders=[
                    ClearanceCylinder(
                        name=f"hole_{k}",
                        center=(sx * px, sy * py, lz / 2),
                        axis=(0, 0, 1),
                        diameter_mm=hd,
                        length_mm=lz + 4.0,
                    )
                    for k, (sx, sy) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1)], 1)
                ],
                reference_code=f"""
import build123d as b3d

plate = b3d.Box({lx}, {ly}, {lz}, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
for sx in (-1, 1):
    for sy in (-1, 1):
        plate = plate - b3d.Cylinder({hd / 2}, {lz + 10}).moved(b3d.Location((sx * {px}, sy * {py}, {lz / 2})))
result = plate
""".strip(),
            )
        )

        # Family 2: Parametric flanged hub with N-bolt circle
        od = float(rng.choice([40, 48, 56]))
        fh = float(rng.choice([5, 6, 7]))
        bd = float(rng.choice([20, 24]))
        bh = float(rng.choice([8, 10, 12]))
        bore = float(rng.choice([8.2, 10.2, 12.2]))
        n_bolts = int(rng.choice([4, 6]))
        bcd_r = round(0.5 * (od / 2 + bd / 2), 1)
        m_d = 3.4
        tot_h = fh + bh
        vol_est = (
            math.pi * (od / 2) ** 2 * fh
            + math.pi * (bd / 2) ** 2 * bh
            - math.pi * (bore / 2) ** 2 * tot_h
            - n_bolts * math.pi * (m_d / 2) ** 2 * fh
        )
        variants.append(
            TaskSpec(
                task_id=f"ho_hub_{seed}_{i}",
                tier=2,
                title=f"Held-Out {n_bolts}-Bolt Hub (OD {od:.0f})",
                prompt=(
                    f"Design a circular hub adapter centered on the Z-axis with bottom on Z = 0. "
                    f"Base flange: outer diameter {od:.0f} mm from Z = 0 to Z = {fh:.0f} mm. "
                    f"Stepped boss: outer diameter {bd:.0f} mm from Z = {fh:.0f} to Z = {tot_h:.0f} mm. "
                    f"Cut a central axial bore of diameter {bore:.1f} mm through the full height, and "
                    f"{n_bolts} equally spaced through-holes of diameter {m_d:.1f} mm on radius {bcd_r:.1f} mm "
                    f"(starting at 0° every {360 // n_bolts}°)."
                ),
                bbox_size_mm=(od, od, tot_h),
                min_volume_mm3=round(vol_est * 0.94, 1),
                max_volume_mm3=round(vol_est * 1.06, 1),
                min_wall_mm=2.5,
                keep_in_box=_keepin(od, od, tot_h),
                clearance_cylinders=[
                    ClearanceCylinder(name="axial_bore", center=(0.0, 0.0, tot_h / 2), axis=(0, 0, 1), diameter_mm=bore, length_mm=tot_h + 4.0),
                    *[
                        ClearanceCylinder(
                            name=f"bcd_{k}",
                            center=(bcd_r * math.cos(math.radians(360 / n_bolts * k)), bcd_r * math.sin(math.radians(360 / n_bolts * k)), fh / 2),
                            axis=(0, 0, 1),
                            diameter_mm=m_d,
                            length_mm=fh + 4.0,
                        )
                        for k in range(n_bolts)
                    ],
                ],
                reference_code=f"""
import math
import build123d as b3d

flange = b3d.Cylinder({od / 2}, {fh}, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
boss = b3d.Cylinder({bd / 2}, {bh}, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((0, 0, {fh})))
part = (flange + boss) - b3d.Cylinder({bore / 2}, {tot_h + 8}).moved(b3d.Location((0, 0, {tot_h / 2})))
for k in range({n_bolts}):
    ang = math.radians({360 / n_bolts} * k)
    part = part - b3d.Cylinder({m_d / 2}, {fh + 8}).moved(b3d.Location(({bcd_r} * math.cos(ang), {bcd_r} * math.sin(ang), {fh / 2})))
result = part
""".strip(),
            )
        )

        # Family 3: Parametric heatsink with N fins
        hx = float(rng.choice([54, 66, 72]))
        hy = float(rng.choice([36, 44]))
        base_z = float(rng.choice([4, 5]))
        fin_h = float(rng.choice([16, 20]))
        hz = base_z + fin_h
        n_fins = int(rng.choice([5, 6, 7]))
        fin_t = 2.4
        pitch = (hx - fin_t) / (n_fins - 1)
        vol_est = hx * hy * base_z + n_fins * fin_t * hy * fin_h
        centers = [round(-hx / 2 + fin_t / 2 + k * pitch, 2) for k in range(n_fins)]
        keepouts = [
            KeepOutBox(
                name=f"channel_{k}",
                min_corner=(centers[k] + fin_t / 2 + 0.6, -hy / 2 + 1.0, base_z + 1.0),
                max_corner=(centers[k + 1] - fin_t / 2 - 0.6, hy / 2 - 1.0, hz - 0.5),
            )
            for k in range(n_fins - 1)
        ]
        variants.append(
            TaskSpec(
                task_id=f"ho_heatsink_{seed}_{i}",
                tier=3,
                title=f"Held-Out {n_fins}-Fin Heatsink ({hx:.0f}x{hy:.0f}x{hz:.0f})",
                prompt=(
                    f"Design an aluminum heatsink measuring {hx:.0f} mm (X) by {hy:.0f} mm (Y) by {hz:.0f} mm (Z), "
                    f"centered in X/Y on Z = 0. Base plate: {hx:.0f} × {hy:.0f} × {base_z:.0f} mm (Z = 0..{base_z:.0f}). "
                    f"Add {n_fins} parallel fins running full Y ({hy:.0f} mm), rising from Z = {base_z:.0f} to Z = {hz:.0f} mm, "
                    f"each {fin_t:.1f} mm thick in X, centered at X = {', '.join(f'{c:.2f}' for c in centers)} mm."
                ),
                bbox_size_mm=(hx, hy, hz),
                min_volume_mm3=round(vol_est * 0.94, 1),
                max_volume_mm3=round(vol_est * 1.06, 1),
                min_wall_mm=2.0,
                keep_in_box=_keepin(hx, hy, hz),
                keep_out_boxes=keepouts,
                reference_code=f"""
import build123d as b3d

part = b3d.Box({hx}, {hy}, {base_z}, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
for cx in {centers}:
    part = part + b3d.Box({fin_t}, {hy}, {fin_h}, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((cx, 0, {base_z})))
result = part
""".strip(),
            )
        )

        # Family 4: Parametric 90-degree L-bracket
        bx = float(rng.choice([46, 52, 60]))
        by = float(rng.choice([36, 42, 48]))
        bz = float(rng.choice([36, 44, 50]))
        wt = float(rng.choice([5.0, 6.0]))
        bx_hole = round(bx * 0.28, 1)
        by_hole = round(-by * 0.16, 1)
        wz_hole = round(wt + (bz - wt) * 0.55, 1)
        hd_b = float(rng.choice([4.4, 5.4]))
        wall_yc = round(by / 2 - wt / 2, 2)
        vol_est = bx * by * wt + bx * wt * (bz - wt) - 4 * math.pi * (hd_b / 2) ** 2 * wt
        variants.append(
            TaskSpec(
                task_id=f"ho_lbracket_{seed}_{i}",
                tier=2,
                title=f"Held-Out L-Bracket ({bx:.0f}x{by:.0f}x{bz:.0f})",
                prompt=(
                    f"Design a 90-degree L-bracket spanning {bx:.0f} mm (X), {by:.0f} mm (Y), and {bz:.0f} mm (Z), "
                    f"centered in X/Y on Z = 0. Base leg: {bx:.0f} × {by:.0f} × {wt:.0f} mm (Z = 0..{wt:.0f}). "
                    f"Back vertical wall of thickness {wt:.0f} mm centered at Y = +{wall_yc:.2f} mm rising Z = 0..{bz:.0f} mm. "
                    f"Cut two vertical {hd_b:.1f} mm holes in the base at (±{bx_hole:.1f}, {by_hole:.1f}) and "
                    f"two horizontal {hd_b:.1f} mm holes (axis Y) in the vertical wall at (±{bx_hole:.1f}, {wall_yc:.2f}, {wz_hole:.1f})."
                ),
                bbox_size_mm=(bx, by, bz),
                min_volume_mm3=round(vol_est * 0.94, 1),
                max_volume_mm3=round(vol_est * 1.06, 1),
                min_wall_mm=wt * 0.75,
                keep_in_box=_keepin(bx, by, bz),
                keep_out_boxes=[
                    KeepOutBox(
                        name="open_interior",
                        min_corner=(-bx / 2 + 1.0, -by / 2 + 1.0, wt + 1.0),
                        max_corner=(bx / 2 - 1.0, by / 2 - wt - 1.0, bz - 1.0),
                    )
                ],
                clearance_cylinders=[
                    ClearanceCylinder(name="base_neg", center=(-bx_hole, by_hole, wt / 2), axis=(0, 0, 1), diameter_mm=hd_b, length_mm=wt + 4.0),
                    ClearanceCylinder(name="base_pos", center=(bx_hole, by_hole, wt / 2), axis=(0, 0, 1), diameter_mm=hd_b, length_mm=wt + 4.0),
                    ClearanceCylinder(name="wall_neg", center=(-bx_hole, wall_yc, wz_hole), axis=(0, 1, 0), diameter_mm=hd_b, length_mm=wt + 4.0),
                    ClearanceCylinder(name="wall_pos", center=(bx_hole, wall_yc, wz_hole), axis=(0, 1, 0), diameter_mm=hd_b, length_mm=wt + 4.0),
                ],
                reference_code=f"""
import build123d as b3d

base = b3d.Box({bx}, {by}, {wt}, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
wall = b3d.Box({bx}, {wt}, {bz}, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((0, {wall_yc}, 0)))
part = base + wall
for sx in (-1, 1):
    part = part - b3d.Cylinder({hd_b / 2}, {wt + 10}).moved(b3d.Location((sx * {bx_hole}, {by_hole}, {wt / 2})))
    part = part - b3d.Cylinder({hd_b / 2}, {wt + 10}).rotate(b3d.Axis.X, 90).moved(b3d.Location((sx * {bx_hole}, {wall_yc}, {wz_hole})))
result = part
""".strip(),
            )
        )

        # Family 5: Parametric split clamping collar
        c_od = float(rng.choice([34, 40, 46]))
        c_id = float(rng.choice([14.2, 16.2, 20.2]))
        c_h = float(rng.choice([12, 14, 16]))
        slit_w = 2.4
        clamp_x = round(0.5 * (c_od / 2 + c_id / 2), 1)
        clamp_d = 4.4
        vol_est = (
            (math.pi * ((c_od / 2) ** 2 - (c_id / 2) ** 2) - slit_w * (c_od / 2 - c_id / 2)) * c_h
            - math.pi * (clamp_d / 2) ** 2 * 18.0
        )
        variants.append(
            TaskSpec(
                task_id=f"ho_collar_{seed}_{i}",
                tier=2,
                title=f"Held-Out Split Collar (OD {c_od:.0f}, ID {c_id:.1f})",
                prompt=(
                    f"Design a split clamping shaft collar centered on the Z-axis with bottom on Z = 0. "
                    f"Outer diameter {c_od:.0f} mm, height {c_h:.0f} mm, central axial bore diameter {c_id:.1f} mm. "
                    f"Cut a {slit_w:.1f} mm wide radial pinch slit along the +X side (Y = -{slit_w / 2:.1f}..+{slit_w / 2:.1f}, X >= 0, full height). "
                    f"Cut a transverse {clamp_d:.1f} mm clamping bolt bore along the Y-axis centered at (X = +{clamp_x:.1f}, Z = {c_h / 2:.1f})."
                ),
                bbox_size_mm=(c_od, c_od, c_h),
                min_volume_mm3=round(vol_est * 0.90, 1),
                max_volume_mm3=round(vol_est * 1.12, 1),
                min_wall_mm=3.0,
                keep_in_box=_keepin(c_od, c_od, c_h),
                keep_out_boxes=[
                    KeepOutBox(
                        name="pinch_slit",
                        min_corner=(c_id / 2 + 0.5, -slit_w / 2 + 0.3, -0.5),
                        max_corner=(c_od / 2 + 1.0, slit_w / 2 - 0.3, c_h + 0.5),
                    )
                ],
                clearance_cylinders=[
                    ClearanceCylinder(name="shaft_bore", center=(0.0, 0.0, c_h / 2), axis=(0, 0, 1), diameter_mm=c_id, length_mm=c_h + 4.0),
                    ClearanceCylinder(name="clamp_bolt", center=(clamp_x, 0.0, c_h / 2), axis=(0, 1, 0), diameter_mm=clamp_d, length_mm=c_od - 4.0),
                ],
                reference_code=f"""
import build123d as b3d

collar = b3d.Cylinder({c_od / 2}, {c_h}, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
collar = collar - b3d.Cylinder({c_id / 2}, {c_h + 8}).moved(b3d.Location((0, 0, {c_h / 2})))
slit = b3d.Box({c_od / 2 + 4}, {slit_w}, {c_h + 8}, align=(b3d.Align.MIN, b3d.Align.CENTER, b3d.Align.CENTER)).moved(b3d.Location((0, 0, {c_h / 2})))
collar = collar - slit
clamp = b3d.Cylinder({clamp_d / 2}, {c_od + 6}).rotate(b3d.Axis.X, 90).moved(b3d.Location(({clamp_x}, 0, {c_h / 2})))
result = collar - clamp
""".strip(),
            )
        )

    return variants
