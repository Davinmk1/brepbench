"""20 parametric robotics and mechanical hardware CAD tasks with verified build123d references."""

from __future__ import annotations

import math

from brepbench.fea import FEALoadCase
from brepbench.schemas import ClearanceCylinder, KeepInBox, KeepOutBox, TaskSpec


def _box_keepin(dx: float, dy: float, dz: float, margin: float = 0.75) -> KeepInBox:
    return KeepInBox(
        min_corner=(-dx / 2 - margin, -dy / 2 - margin, -margin),
        max_corner=(dx / 2 + margin, dy / 2 + margin, dz + margin),
        max_protrusion_mm3=2.0,
    )


def build_tasks() -> list[TaskSpec]:
    """Return the full 20-task benchmark suite ordered across tiers 1..4."""
    tasks: list[TaskSpec] = []

    # ------------------------------------------------------------------
    # TIER 1: Foundational prismatic parts, mounting patterns, collars
    # ------------------------------------------------------------------
    tasks.append(
        TaskSpec(
            task_id="t1_mounting_plate",
            tier=1,
            title="Four-Hole Mounting Plate",
            prompt=(
                "Design a rectangular aluminum mounting plate measuring 60 mm (X) by 40 mm (Y) by 6 mm (Z). "
                "Center it in X and Y with the bottom face on Z = 0. "
                "Cut four vertical M4 clearance through-holes (diameter 4.4 mm) at (±24, ±14) mm."
            ),
            bbox_size_mm=(60.0, 40.0, 6.0),
            min_volume_mm3=13600.0,
            max_volume_mm3=14350.0,
            min_wall_mm=3.5,
            keep_in_box=_box_keepin(60.0, 40.0, 6.0),
            clearance_cylinders=[
                ClearanceCylinder(name=f"m4_{i}", center=(sx * 24.0, sy * 14.0, 3.0), axis=(0, 0, 1), diameter_mm=4.4, length_mm=10.0)
                for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1)], 1)
            ],
            reference_code="""
import build123d as b3d

plate = b3d.Box(60, 40, 6, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
for sx in (-1, 1):
    for sy in (-1, 1):
        hole = b3d.Cylinder(2.2, 20).moved(b3d.Location((sx * 24, sy * 14, 3)))
        plate = plate - hole
result = plate
""".strip(),
        )
    )

    tasks.append(
        TaskSpec(
            task_id="t1_flanged_spacer",
            tier=1,
            title="Flanged Cylindrical Spacer",
            prompt=(
                "Design a stepped cylindrical flanged spacer centered on the Z-axis with its bottom face on Z = 0. "
                "Lower flange: outer diameter 28 mm from Z = 0 to Z = 5 mm. "
                "Upper barrel: outer diameter 16 mm from Z = 5 to Z = 18 mm (total height 18 mm). "
                "Cut a central axial through-bore of diameter 8.2 mm through the full height."
            ),
            bbox_size_mm=(28.0, 28.0, 18.0),
            min_volume_mm3=4400.0,
            max_volume_mm3=5150.0,
            min_wall_mm=3.0,
            keep_in_box=_box_keepin(28.0, 28.0, 18.0),
            clearance_cylinders=[
                ClearanceCylinder(name="axial_bore", center=(0.0, 0.0, 9.0), axis=(0, 0, 1), diameter_mm=8.2, length_mm=22.0),
            ],
            reference_code="""
import build123d as b3d

flange = b3d.Cylinder(14.0, 5.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
barrel = b3d.Cylinder(8.0, 13.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((0, 0, 5)))
bore = b3d.Cylinder(4.1, 24.0).moved(b3d.Location((0, 0, 9)))
result = (flange + barrel) - bore
""".strip(),
        )
    )

    tasks.append(
        TaskSpec(
            task_id="t1_slotted_rail_plate",
            tier=1,
            title="Slotted Adjustment Rail Plate",
            prompt=(
                "Design an 80 mm (X) by 30 mm (Y) by 5 mm (Z) rail mounting plate centered in X/Y on Z = 0. "
                "Cut two horizontal adjustment slots centered along Y = 0, each 16 mm overall length and 6 mm wide: "
                "one centered at X = -18 mm and one centered at X = +18 mm. "
                "Cut two M4 through-holes (diameter 4.4 mm) at (-34, 0) and (+34, 0)."
            ),
            bbox_size_mm=(80.0, 30.0, 5.0),
            min_volume_mm3=10400.0,
            max_volume_mm3=11450.0,
            min_wall_mm=3.0,
            keep_in_box=_box_keepin(80.0, 30.0, 5.0),
            clearance_cylinders=[
                ClearanceCylinder(name="end_hole_neg", center=(-34.0, 0.0, 2.5), axis=(0, 0, 1), diameter_mm=4.4, length_mm=10.0),
                ClearanceCylinder(name="end_hole_pos", center=(34.0, 0.0, 2.5), axis=(0, 0, 1), diameter_mm=4.4, length_mm=10.0),
            ],
            keep_out_boxes=[
                KeepOutBox(name="slot_neg", min_corner=(-23.0, -2.6, -1.0), max_corner=(-13.0, 2.6, 6.0)),
                KeepOutBox(name="slot_pos", min_corner=(13.0, -2.6, -1.0), max_corner=(23.0, 2.6, 6.0)),
            ],
            reference_code="""
import build123d as b3d

plate = b3d.Box(80, 30, 5, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
for cx in (-18.0, 18.0):
    rect = b3d.Box(10.0, 6.0, 12.0).moved(b3d.Location((cx, 0, 2.5)))
    c1 = b3d.Cylinder(3.0, 12.0).moved(b3d.Location((cx - 5.0, 0, 2.5)))
    c2 = b3d.Cylinder(3.0, 12.0).moved(b3d.Location((cx + 5.0, 0, 2.5)))
    plate = plate - (rect + c1 + c2)
for cx in (-34.0, 34.0):
    plate = plate - b3d.Cylinder(2.2, 12.0).moved(b3d.Location((cx, 0, 2.5)))
result = plate
""".strip(),
        )
    )

    tasks.append(
        TaskSpec(
            task_id="t1_counterbored_block",
            tier=1,
            title="Counterbored Sensor Block",
            prompt=(
                "Design a 40 mm (X) by 40 mm (Y) by 12 mm (Z) sensor block centered in X/Y on Z = 0. "
                "Cut a central vertical alignment bore of diameter 10.2 mm through the full height. "
                "Cut two counterbored M4 holes at (-14, 0) and (+14, 0): through-bore diameter 4.4 mm, "
                "plus top counterbore diameter 8.2 mm from Z = 7.5 to Z = 12 mm."
            ),
            bbox_size_mm=(40.0, 40.0, 12.0),
            min_volume_mm3=17200.0,
            max_volume_mm3=18400.0,
            min_wall_mm=3.0,
            keep_in_box=_box_keepin(40.0, 40.0, 12.0),
            clearance_cylinders=[
                ClearanceCylinder(name="center_bore", center=(0.0, 0.0, 6.0), axis=(0, 0, 1), diameter_mm=10.2, length_mm=16.0),
                ClearanceCylinder(name="m4_neg", center=(-14.0, 0.0, 6.0), axis=(0, 0, 1), diameter_mm=4.4, length_mm=16.0),
                ClearanceCylinder(name="m4_pos", center=(14.0, 0.0, 6.0), axis=(0, 0, 1), diameter_mm=4.4, length_mm=16.0),
                ClearanceCylinder(name="cbore_neg", center=(-14.0, 0.0, 9.75), axis=(0, 0, 1), diameter_mm=8.2, length_mm=4.2),
                ClearanceCylinder(name="cbore_pos", center=(14.0, 0.0, 9.75), axis=(0, 0, 1), diameter_mm=8.2, length_mm=4.2),
            ],
            reference_code="""
import build123d as b3d

blk = b3d.Box(40, 40, 12, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
blk = blk - b3d.Cylinder(5.1, 18.0).moved(b3d.Location((0, 0, 6)))
for sx in (-1, 1):
    blk = blk - b3d.Cylinder(2.2, 18.0).moved(b3d.Location((sx * 14, 0, 6)))
    blk = blk - b3d.Cylinder(4.1, 5.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((sx * 14, 0, 7.5)))
result = blk
""".strip(),
        )
    )

    tasks.append(
        TaskSpec(
            task_id="t1_stepped_l_bracket",
            tier=1,
            title="90-Degree L-Bracket",
            prompt=(
                "Design a 90-degree L-bracket spanning 50 mm (X), 40 mm (Y), and 40 mm (Z), centered in X/Y with bottom face on Z = 0. "
                "Horizontal base leg: 50 mm (X) × 40 mm (Y) × 5 mm (Z) from Z = 0 to Z = 5. "
                "Vertical wall along the back edge Y = +15 to Y = +20 (thickness 5 mm), rising from Z = 0 to Z = 40. "
                "Cut two vertical M5 through-holes (diameter 5.4 mm) through the base at (-15, -5) and (+15, -5). "
                "Cut two horizontal M4 through-holes (diameter 4.4 mm, axis along Y) through the vertical wall at (-15, 17.5, 25) and (+15, 17.5, 25)."
            ),
            bbox_size_mm=(50.0, 40.0, 40.0),
            min_volume_mm3=17800.0,
            max_volume_mm3=19200.0,
            min_wall_mm=4.0,
            keep_in_box=_box_keepin(50.0, 40.0, 40.0),
            keep_out_boxes=[
                KeepOutBox(name="open_front_space", min_corner=(-24.0, -19.0, 6.0), max_corner=(24.0, 14.0, 39.0)),
            ],
            clearance_cylinders=[
                ClearanceCylinder(name="base_m5_neg", center=(-15.0, -5.0, 2.5), axis=(0, 0, 1), diameter_mm=5.4, length_mm=10.0),
                ClearanceCylinder(name="base_m5_pos", center=(15.0, -5.0, 2.5), axis=(0, 0, 1), diameter_mm=5.4, length_mm=10.0),
                ClearanceCylinder(name="wall_m4_neg", center=(-15.0, 17.5, 25.0), axis=(0, 1, 0), diameter_mm=4.4, length_mm=10.0),
                ClearanceCylinder(name="wall_m4_pos", center=(15.0, 17.5, 25.0), axis=(0, 1, 0), diameter_mm=4.4, length_mm=10.0),
            ],
            reference_code="""
import build123d as b3d

base = b3d.Box(50, 40, 5, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
wall = b3d.Box(50, 5, 40, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((0, 17.5, 0)))
part = base + wall
for sx in (-1, 1):
    part = part - b3d.Cylinder(2.7, 12.0).moved(b3d.Location((sx * 15, -5, 2.5)))
    hole_y = b3d.Cylinder(2.2, 12.0).rotate(b3d.Axis.X, 90).moved(b3d.Location((sx * 15, 17.5, 25)))
    part = part - hole_y
result = part
""".strip(),
        )
    )

    # ------------------------------------------------------------------
    # TIER 2: Robotics actuators, mounts, collars, bearing blocks
    # ------------------------------------------------------------------
    tasks.append(
        TaskSpec(
            task_id="t2_nema17_mount",
            tier=2,
            title="NEMA-17 Stepper L-Mount",
            prompt=(
                "Design a NEMA-17 stepper motor L-bracket spanning 46 mm (X), 50 mm (Y), and 48 mm (Z), centered in X/Y with bottom on Z = 0. "
                "Base leg: 46 mm (X) × 50 mm (Y) × 5 mm (Z) from Z = 0 to Z = 5. "
                "Vertical motor plate at the back (Y = +20 to Y = +25, thickness 5 mm) rising from Z = 0 to Z = 48. "
                "Centered on the motor face at (X = 0, Z = 26) along the Y-axis: cut a 22.5 mm diameter central pilot bore "
                "and four M3 clearance holes (diameter 3.4 mm) on a 31.0 mm square (±15.5 in X, 26 ± 15.5 in Z). "
                "Cut two M4 base mounting holes (diameter 4.4 mm) at (-14, -8) and (+14, -8)."
            ),
            bbox_size_mm=(46.0, 50.0, 48.0),
            min_volume_mm3=18500.0,
            max_volume_mm3=20800.0,
            min_wall_mm=3.5,
            keep_in_box=_box_keepin(46.0, 50.0, 48.0),
            keep_out_boxes=[
                KeepOutBox(name="motor_body_space", min_corner=(-22.0, -24.0, 6.0), max_corner=(22.0, 19.0, 47.0)),
            ],
            clearance_cylinders=[
                ClearanceCylinder(name="pilot_bore", center=(0.0, 22.5, 26.0), axis=(0, 1, 0), diameter_mm=22.5, length_mm=10.0),
                *[
                    ClearanceCylinder(
                        name=f"nema17_m3_{i}",
                        center=(sx * 15.5, 22.5, 26.0 + sz * 15.5),
                        axis=(0, 1, 0),
                        diameter_mm=3.4,
                        length_mm=10.0,
                    )
                    for i, (sx, sz) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1)], 1)
                ],
                ClearanceCylinder(name="base_m4_neg", center=(-14.0, -8.0, 2.5), axis=(0, 0, 1), diameter_mm=4.4, length_mm=10.0),
                ClearanceCylinder(name="base_m4_pos", center=(14.0, -8.0, 2.5), axis=(0, 0, 1), diameter_mm=4.4, length_mm=10.0),
            ],
            reference_code="""
import build123d as b3d

base = b3d.Box(46, 50, 5, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
wall = b3d.Box(46, 5, 48, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((0, 22.5, 0)))
part = base + wall
part = part - b3d.Cylinder(11.25, 14.0).rotate(b3d.Axis.X, 90).moved(b3d.Location((0, 22.5, 26)))
for sx in (-1, 1):
    for sz in (-1, 1):
        part = part - b3d.Cylinder(1.7, 14.0).rotate(b3d.Axis.X, 90).moved(b3d.Location((sx * 15.5, 22.5, 26 + sz * 15.5)))
for sx in (-1, 1):
    part = part - b3d.Cylinder(2.2, 12.0).moved(b3d.Location((sx * 14.0, -8.0, 2.5)))
result = part
""".strip(),
        )
    )

    tasks.append(
        TaskSpec(
            task_id="t2_nema23_plate",
            tier=2,
            title="NEMA-23 Adapter Plate",
            prompt=(
                "Design a 60 mm (X) by 60 mm (Y) by 8 mm (Z) NEMA-23 motor faceplate centered in X/Y on Z = 0. "
                "Cut a central vertical pilot bore of diameter 38.5 mm through the full thickness. "
                "Cut four vertical M5 clearance holes (diameter 5.4 mm) on a 47.14 mm square (±23.57, ±23.57) mm."
            ),
            bbox_size_mm=(60.0, 60.0, 8.0),
            min_volume_mm3=17800.0,
            max_volume_mm3=19600.0,
            min_wall_mm=3.5,
            keep_in_box=_box_keepin(60.0, 60.0, 8.0),
            clearance_cylinders=[
                ClearanceCylinder(name="pilot_bore", center=(0.0, 0.0, 4.0), axis=(0, 0, 1), diameter_mm=38.5, length_mm=14.0),
                *[
                    ClearanceCylinder(
                        name=f"m5_{i}",
                        center=(sx * 23.57, sy * 23.57, 4.0),
                        axis=(0, 0, 1),
                        diameter_mm=5.4,
                        length_mm=14.0,
                    )
                    for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1)], 1)
                ],
            ],
            reference_code="""
import build123d as b3d

plate = b3d.Box(60, 60, 8, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
plate = plate - b3d.Cylinder(19.25, 16.0).moved(b3d.Location((0, 0, 4)))
for sx in (-1, 1):
    for sy in (-1, 1):
        plate = plate - b3d.Cylinder(2.7, 16.0).moved(b3d.Location((sx * 23.57, sy * 23.57, 4)))
result = plate
""".strip(),
        )
    )

    tasks.append(
        TaskSpec(
            task_id="t2_split_shaft_collar",
            tier=2,
            title="Split Clamping Shaft Collar",
            prompt=(
                "Design a split clamping shaft collar centered on the Z-axis with bottom face on Z = 0. "
                "Outer diameter 36 mm, height 14 mm, central axial shaft bore diameter 16.2 mm. "
                "Cut a radial pinch slit 2.5 mm wide along the +X side (Y from -1.25 to +1.25, X from 0 to +20, full height). "
                "Cut a transverse M4 clamping bolt hole (diameter 4.4 mm, axis along Y) centered at (X = +13.0, Z = 7.0) "
                "passing through the split tabs."
            ),
            bbox_size_mm=(36.0, 36.0, 14.0),
            min_volume_mm3=10100.0,
            max_volume_mm3=11400.0,
            min_wall_mm=3.5,
            keep_in_box=_box_keepin(36.0, 36.0, 14.0),
            keep_out_boxes=[
                KeepOutBox(name="pinch_slit", min_corner=(8.5, -1.0, -0.5), max_corner=(19.0, 1.0, 14.5)),
            ],
            clearance_cylinders=[
                ClearanceCylinder(name="shaft_bore", center=(0.0, 0.0, 7.0), axis=(0, 0, 1), diameter_mm=16.2, length_mm=18.0),
                ClearanceCylinder(name="clamp_m4", center=(13.0, 0.0, 7.0), axis=(0, 1, 0), diameter_mm=4.4, length_mm=30.0),
            ],
            reference_code="""
import build123d as b3d

collar = b3d.Cylinder(18.0, 14.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
collar = collar - b3d.Cylinder(8.1, 20.0).moved(b3d.Location((0, 0, 7)))
slit = b3d.Box(20.0, 2.5, 20.0, align=(b3d.Align.MIN, b3d.Align.CENTER, b3d.Align.CENTER)).moved(b3d.Location((0, 0, 7)))
collar = collar - slit
clamp_hole = b3d.Cylinder(2.2, 40.0).rotate(b3d.Axis.X, 90).moved(b3d.Location((13.0, 0, 7.0)))
result = collar - clamp_hole
""".strip(),
        )
    )

    tasks.append(
        TaskSpec(
            task_id="t2_pillow_block",
            tier=2,
            title="Horizontal Bearing Pillow Block",
            prompt=(
                "Design a bearing pillow block spanning 70 mm (X), 24 mm (Y), and 38 mm (Z), centered in X/Y on Z = 0. "
                "Base flange: 70 mm (X) × 24 mm (Y) × 8 mm (Z) from Z = 0 to Z = 8. "
                "Central bearing housing: 36 mm (X) × 24 mm (Y) rising from Z = 0 to Z = 38 (rectangular or arched top). "
                "Cut a horizontal 22.2 mm diameter bearing bore along the Y-axis centered at (X = 0, Z = 20). "
                "Cut two vertical M5 base mounting holes (diameter 5.4 mm) at (-26, 0) and (+26, 0)."
            ),
            bbox_size_mm=(70.0, 24.0, 38.0),
            min_volume_mm3=24000.0,
            max_volume_mm3=31500.0,
            min_wall_mm=4.0,
            keep_in_box=_box_keepin(70.0, 24.0, 38.0),
            clearance_cylinders=[
                ClearanceCylinder(name="bearing_bore", center=(0.0, 0.0, 20.0), axis=(0, 1, 0), diameter_mm=22.2, length_mm=30.0),
                ClearanceCylinder(name="base_m5_neg", center=(-26.0, 0.0, 4.0), axis=(0, 0, 1), diameter_mm=5.4, length_mm=14.0),
                ClearanceCylinder(name="base_m5_pos", center=(26.0, 0.0, 4.0), axis=(0, 0, 1), diameter_mm=5.4, length_mm=14.0),
            ],
            reference_code="""
import build123d as b3d

base = b3d.Box(70, 24, 8, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
body = b3d.Box(36, 24, 20, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
arch = b3d.Cylinder(18.0, 24.0).rotate(b3d.Axis.X, 90).moved(b3d.Location((0, 0, 20)))
part = base + body + arch
part = part - b3d.Cylinder(11.1, 32.0).rotate(b3d.Axis.X, 90).moved(b3d.Location((0, 0, 20)))
for sx in (-1, 1):
    part = part - b3d.Cylinder(2.7, 16.0).moved(b3d.Location((sx * 26, 0, 4)))
result = part
""".strip(),
        )
    )

    tasks.append(
        TaskSpec(
            task_id="t2_servo_horn_adapter",
            tier=2,
            title="Six-Bolt Actuator Hub Adapter",
            prompt=(
                "Design a circular actuator hub adapter centered on the Z-axis with bottom on Z = 0. "
                "Base flange: outer diameter 44 mm from Z = 0 to Z = 6 mm. "
                "Central stepped boss: outer diameter 22 mm from Z = 6 to Z = 14 mm (total height 14 mm). "
                "Cut a central axial bore of diameter 10.2 mm through the full height. "
                "Cut six equally spaced M3 through-holes (diameter 3.4 mm) on a 32 mm bolt circle (radius 16 mm, starting at angle 0° every 60°)."
            ),
            bbox_size_mm=(44.0, 44.0, 14.0),
            min_volume_mm3=10100.0,
            max_volume_mm3=11400.0,
            min_wall_mm=3.5,
            keep_in_box=_box_keepin(44.0, 44.0, 14.0),
            clearance_cylinders=[
                ClearanceCylinder(name="center_bore", center=(0.0, 0.0, 7.0), axis=(0, 0, 1), diameter_mm=10.2, length_mm=20.0),
                *[
                    ClearanceCylinder(
                        name=f"bcd_m3_{k}",
                        center=(16.0 * math.cos(math.radians(60 * k)), 16.0 * math.sin(math.radians(60 * k)), 3.0),
                        axis=(0, 0, 1),
                        diameter_mm=3.4,
                        length_mm=10.0,
                    )
                    for k in range(6)
                ],
            ],
            reference_code="""
import math
import build123d as b3d

flange = b3d.Cylinder(22.0, 6.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
boss = b3d.Cylinder(11.0, 8.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((0, 0, 6)))
part = (flange + boss) - b3d.Cylinder(5.1, 20.0).moved(b3d.Location((0, 0, 7)))
for k in range(6):
    ang = math.radians(60 * k)
    part = part - b3d.Cylinder(1.7, 14.0).moved(b3d.Location((16.0 * math.cos(ang), 16.0 * math.sin(ang), 3.0)))
result = part
""".strip(),
        )
    )

    # ------------------------------------------------------------------
    # TIER 3: Structural ribs, heatsinks, enclosures, clamps, hoods
    # ------------------------------------------------------------------
    tasks.append(
        TaskSpec(
            task_id="t3_gusseted_l_bracket",
            tier=3,
            title="Gusseted Structural L-Bracket",
            prompt=(
                "Design a gusseted structural L-bracket spanning 60 mm (X), 50 mm (Y), and 55 mm (Z), centered in X/Y on Z = 0. "
                "Base leg: 60 × 50 × 6 mm (Z = 0..6). Back vertical wall: 60 × 6 × 55 mm at Y = +19 to +25 (Z = 0..55). "
                "Add two triangular side stiffening gussets (thickness 5 mm in X) flush with the outer left (X = -30..-25) "
                "and right (X = +25..+30) edges connecting the base (Y = -20, Z = 6) to the vertical wall (Y = +19, Z = 50). "
                "Keep central inner space (X = -20..+20, Y = -22..+18, Z = 8..53) clear for mounting clearance. "
                "Cut two vertical M5 holes (diameter 5.4 mm) in the base at (-12, -8) and (+12, -8), "
                "and two horizontal M5 holes (diameter 5.4 mm, axis Y) in the back wall at (-12, 22, 34) and (+12, 22, 34)."
            ),
            bbox_size_mm=(60.0, 50.0, 55.0),
            min_volume_mm3=40500.0,
            max_volume_mm3=47500.0,
            min_wall_mm=4.0,
            keep_in_box=_box_keepin(60.0, 50.0, 55.0),
            keep_out_boxes=[
                KeepOutBox(name="center_mounting_bay", min_corner=(-20.0, -22.0, 8.0), max_corner=(20.0, 18.0, 53.0)),
            ],
            fea_load_case=FEALoadCase(
                name="gusseted_bracket_1800N_bending",
                fixed_min=(-31.0, -26.0, -0.5),
                fixed_max=(31.0, 26.0, 0.5),
                load_min=(-31.0, 18.0, 44.0),
                load_max=(31.0, 26.0, 56.0),
                force_n=(0.0, -1800.0, 0.0),
                min_safety_factor=2.5,
                max_displacement_mm=0.25,
            ),
            clearance_cylinders=[
                ClearanceCylinder(name="base_m5_neg", center=(-12.0, -8.0, 3.0), axis=(0, 0, 1), diameter_mm=5.4, length_mm=12.0),
                ClearanceCylinder(name="base_m5_pos", center=(12.0, -8.0, 3.0), axis=(0, 0, 1), diameter_mm=5.4, length_mm=12.0),
                ClearanceCylinder(name="wall_m5_neg", center=(-12.0, 22.0, 34.0), axis=(0, 1, 0), diameter_mm=5.4, length_mm=12.0),
                ClearanceCylinder(name="wall_m5_pos", center=(12.0, 22.0, 34.0), axis=(0, 1, 0), diameter_mm=5.4, length_mm=12.0),
            ],
            reference_code="""
import build123d as b3d

base = b3d.Box(60, 50, 6, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
wall = b3d.Box(60, 6, 55, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((0, 22, 0)))
with b3d.BuildPart() as gp:
    with b3d.BuildSketch(b3d.Plane.YZ):
        with b3d.BuildLine():
            b3d.Polyline((-20, 6), (19, 6), (19, 50), (-20, 6))
        b3d.make_face()
    b3d.extrude(amount=5.0)
gusset_l = gp.part.moved(b3d.Location((-30, 0, 0)))
gusset_r = gp.part.moved(b3d.Location((25, 0, 0)))
part = base + wall + gusset_l + gusset_r
for sx in (-1, 1):
    part = part - b3d.Cylinder(2.7, 14.0).moved(b3d.Location((sx * 12, -8, 3)))
    part = part - b3d.Cylinder(2.7, 14.0).rotate(b3d.Axis.X, 90).moved(b3d.Location((sx * 12, 22, 34)))
result = part
""".strip(),
        )
    )

    tasks.append(
        TaskSpec(
            task_id="t3_finned_heatsink",
            tier=3,
            title="Extruded Finned Aluminum Heatsink",
            prompt=(
                "Design an extruded aluminum heatsink measuring 60 mm (X) by 40 mm (Y) by 24 mm (Z), centered in X/Y on Z = 0. "
                "Solid base plate: 60 × 40 × 5 mm (Z = 0..5). "
                "Add 7 parallel cooling fins running along the full 40 mm Y-length, rising from Z = 5 to Z = 24 mm. "
                "Each fin is 2.4 mm thick in X, evenly spaced across X from outer edge -30 to +30 mm "
                "(fin centers at X = -28.8, -19.2, -9.6, 0.0, +9.6, +19.2, +28.8 mm, leaving 7.2 mm air channels between fins)."
            ),
            bbox_size_mm=(60.0, 40.0, 24.0),
            min_volume_mm3=22500.0,
            max_volume_mm3=26500.0,
            min_wall_mm=2.0,
            keep_in_box=_box_keepin(60.0, 40.0, 24.0),
            keep_out_boxes=[
                KeepOutBox(
                    name=f"air_channel_{i}",
                    min_corner=(-27.0 + i * 9.6, -19.0, 6.0),
                    max_corner=(-21.0 + i * 9.6, 19.0, 23.5),
                )
                for i in range(6)
            ],
            reference_code="""
import build123d as b3d

base = b3d.Box(60, 40, 5, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
part = base
for i in range(7):
    cx = -28.8 + i * 9.6
    fin = b3d.Box(2.4, 40, 19, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((cx, 0, 5)))
    part = part + fin
result = part
""".strip(),
        )
    )

    tasks.append(
        TaskSpec(
            task_id="t3_electronics_enclosure",
            tier=3,
            title="PCB Electronics Enclosure with USB Cutout",
            prompt=(
                "Design an open-top electronics enclosure measuring 90 mm (X) by 60 mm (Y) by 30 mm (Z), centered in X/Y on Z = 0. "
                "Uniform 3 mm outer walls and 3 mm bottom floor, creating an open interior cavity (84 × 54 × 27 mm). "
                "Cut a rectangular USB-C / cable port opening through the +X wall (X = +42..+45): width 14 mm along Y (-7..+7) "
                "and height 10 mm along Z (Z = 8..18). "
                "Add four cylindrical PCB standoffs inside the corners at (±36, ±21), outer diameter 7 mm, height 6 mm above the floor (Z = 3..9), "
                "keeping the central PCB zone (X = -30..+30, Y = -16..+16, Z = 4..29) unobstructed."
            ),
            bbox_size_mm=(90.0, 60.0, 30.0),
            min_volume_mm3=37000.0,
            max_volume_mm3=44500.0,
            min_wall_mm=2.4,
            keep_in_box=_box_keepin(90.0, 60.0, 30.0),
            keep_out_boxes=[
                KeepOutBox(name="pcb_cavity", min_corner=(-30.0, -16.0, 4.0), max_corner=(30.0, 16.0, 29.5)),
                KeepOutBox(name="usb_port_cutout", min_corner=(41.0, -6.5, 8.5), max_corner=(46.0, 6.5, 17.5)),
            ],
            reference_code="""
import build123d as b3d

outer = b3d.Box(90, 60, 30, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
cavity = b3d.Box(84, 54, 28, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((0, 0, 3)))
box = outer - cavity
port = b3d.Box(8, 14, 10, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((43.5, 0, 8)))
box = box - port
for sx in (-1, 1):
    for sy in (-1, 1):
        standoff = b3d.Cylinder(3.5, 6.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((sx * 36, sy * 21, 3)))
        box = box + standoff
result = box
""".strip(),
        )
    )

    tasks.append(
        TaskSpec(
            task_id="t3_drone_arm_clamp",
            tier=3,
            title="Drone Carbon-Tube Arm Clamp",
            prompt=(
                "Design a split carbon-tube clamp block measuring 44 mm (X) by 28 mm (Y) by 26 mm (Z), centered in X/Y on Z = 0. "
                "Cut a horizontal 16.2 mm diameter tube bore running along the Y-axis centered at (X = 0, Z = 13). "
                "Cut a 2.5 mm wide vertical pinch slot from the top down into the bore (X = -1.25..+1.25, full Y, Z = 13..27). "
                "Cut two horizontal M3 clamping bolt bores (diameter 3.4 mm, axis along X) through the upper split ears "
                "at (Y = -8, Z = 22) and (Y = +8, Z = 22)."
            ),
            bbox_size_mm=(44.0, 28.0, 26.0),
            min_volume_mm3=24000.0,
            max_volume_mm3=26800.0,
            min_wall_mm=3.0,
            keep_in_box=_box_keepin(44.0, 28.0, 26.0),
            keep_out_boxes=[
                KeepOutBox(name="top_pinch_slot", min_corner=(-1.0, -14.5, 20.5), max_corner=(1.0, 14.5, 26.5)),
            ],
            clearance_cylinders=[
                ClearanceCylinder(name="tube_bore", center=(0.0, 0.0, 13.0), axis=(0, 1, 0), diameter_mm=16.2, length_mm=34.0),
                ClearanceCylinder(name="pinch_m3_neg", center=(0.0, -8.0, 22.0), axis=(1, 0, 0), diameter_mm=3.4, length_mm=48.0),
                ClearanceCylinder(name="pinch_m3_pos", center=(0.0, 8.0, 22.0), axis=(1, 0, 0), diameter_mm=3.4, length_mm=48.0),
            ],
            reference_code="""
import build123d as b3d

blk = b3d.Box(44, 28, 26, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
blk = blk - b3d.Cylinder(8.1, 34.0).rotate(b3d.Axis.X, 90).moved(b3d.Location((0, 0, 13)))
slot = b3d.Box(2.5, 34.0, 15.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((0, 0, 13)))
blk = blk - slot
for sy in (-1, 1):
    blk = blk - b3d.Cylinder(1.7, 50.0).rotate(b3d.Axis.Y, 90).moved(b3d.Location((0, sy * 8.0, 22.0)))
result = blk
""".strip(),
        )
    )

    tasks.append(
        TaskSpec(
            task_id="t3_sensor_hood_bracket",
            tier=3,
            title="Recessed Sensor Base with Cable Channel",
            prompt=(
                "Design a 56 mm (X) by 46 mm (Y) by 18 mm (Z) recessed sensor base centered in X/Y on Z = 0. "
                "Cut a top sensor pocket 36 mm (X) × 26 mm (Y) × 10 mm deep (from Z = 8 to Z = 18, centered in X/Y). "
                "Cut a rear cable routing channel exiting through the +Y wall: width 12 mm (X = -6..+6), Y = +12..+24, Z = 8..18. "
                "Cut four vertical M3 mounting holes (diameter 3.4 mm) through the outer flange corners at (±23, ±18)."
            ),
            bbox_size_mm=(56.0, 46.0, 18.0),
            min_volume_mm3=33500.0,
            max_volume_mm3=37000.0,
            min_wall_mm=4.0,
            keep_in_box=_box_keepin(56.0, 46.0, 18.0),
            keep_out_boxes=[
                KeepOutBox(name="sensor_pocket", min_corner=(-17.0, -12.0, 8.5), max_corner=(17.0, 12.0, 18.5)),
                KeepOutBox(name="cable_channel", min_corner=(-5.5, 12.0, 8.5), max_corner=(5.5, 24.0, 18.5)),
            ],
            clearance_cylinders=[
                ClearanceCylinder(name=f"flange_m3_{i}", center=(sx * 23.0, sy * 18.0, 9.0), axis=(0, 0, 1), diameter_mm=3.4, length_mm=22.0)
                for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1)], 1)
            ],
            reference_code="""
import build123d as b3d

blk = b3d.Box(56, 46, 18, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
pocket = b3d.Box(36, 26, 12, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((0, 0, 8)))
channel = b3d.Box(12, 14, 12, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((0, 18, 8)))
part = blk - pocket - channel
for sx in (-1, 1):
    for sy in (-1, 1):
        part = part - b3d.Cylinder(1.7, 24.0).moved(b3d.Location((sx * 23, sy * 18, 9)))
result = part
""".strip(),
        )
    )

    # ------------------------------------------------------------------
    # TIER 4: Multi-feature robotics assemblies & tight multi-axis geometry
    # ------------------------------------------------------------------
    tasks.append(
        TaskSpec(
            task_id="t4_planetary_carrier",
            tier=4,
            title="Three-Planet Gearbox Carrier Plate",
            prompt=(
                "Design a circular planetary gearbox carrier plate centered on the Z-axis with bottom on Z = 0. "
                "Outer diameter 72 mm, height 10 mm. "
                "Cut a central sun-shaft through-bore of diameter 12.2 mm. "
                "Cut three symmetric planet-pin through-bores of diameter 8.2 mm on a 44 mm pitch circle (radius 22 mm) at 0°, 120°, and 240°. "
                "Cut three weight-relief circular pockets of diameter 14.0 mm through the plate on the same 22 mm radius at 60°, 180°, and 300°."
            ),
            bbox_size_mm=(72.0, 72.0, 10.0),
            min_volume_mm3=31000.0,
            max_volume_mm3=34500.0,
            min_wall_mm=4.0,
            keep_in_box=_box_keepin(72.0, 72.0, 10.0),
            clearance_cylinders=[
                ClearanceCylinder(name="sun_bore", center=(0.0, 0.0, 5.0), axis=(0, 0, 1), diameter_mm=12.2, length_mm=16.0),
                *[
                    ClearanceCylinder(
                        name=f"planet_pin_{k}",
                        center=(22.0 * math.cos(math.radians(120 * k)), 22.0 * math.sin(math.radians(120 * k)), 5.0),
                        axis=(0, 0, 1),
                        diameter_mm=8.2,
                        length_mm=16.0,
                    )
                    for k in range(3)
                ],
                *[
                    ClearanceCylinder(
                        name=f"relief_hole_{k}",
                        center=(22.0 * math.cos(math.radians(60 + 120 * k)), 22.0 * math.sin(math.radians(60 + 120 * k)), 5.0),
                        axis=(0, 0, 1),
                        diameter_mm=14.0,
                        length_mm=16.0,
                    )
                    for k in range(3)
                ],
            ],
            reference_code="""
import math
import build123d as b3d

disc = b3d.Cylinder(36.0, 10.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
disc = disc - b3d.Cylinder(6.1, 16.0).moved(b3d.Location((0, 0, 5)))
for k in range(3):
    a_pin = math.radians(120 * k)
    a_rel = math.radians(60 + 120 * k)
    disc = disc - b3d.Cylinder(4.1, 16.0).moved(b3d.Location((22.0 * math.cos(a_pin), 22.0 * math.sin(a_pin), 5)))
    disc = disc - b3d.Cylinder(7.0, 16.0).moved(b3d.Location((22.0 * math.cos(a_rel), 22.0 * math.sin(a_rel), 5)))
result = disc
""".strip(),
        )
    )

    tasks.append(
        TaskSpec(
            task_id="t4_gimbal_yoke",
            tier=4,
            title="Camera / LiDAR Gimbal Yoke",
            prompt=(
                "Design a U-shaped gimbal yoke spanning 76 mm (X), 32 mm (Y), and 54 mm (Z), centered in X/Y on Z = 0. "
                "Base bridge: 76 × 32 × 8 mm (Z = 0..8). "
                "Two upright arms at the left (X = -38..-30) and right (X = +30..+38), thickness 8 mm, width 32 mm (Y), rising from Z = 0 to Z = 54. "
                "Keep the central camera payload cavity (X = -29..+29, Y = -15..+15, Z = 9..53) completely unobstructed. "
                "Cut coaxial horizontal pivot bores (diameter 10.2 mm, axis along X) centered at (Y = 0, Z = 40) through both arms. "
                "Cut four vertical M4 base mounting holes (diameter 4.4 mm) at (±16, ±9)."
            ),
            bbox_size_mm=(76.0, 32.0, 54.0),
            min_volume_mm3=40000.0,
            max_volume_mm3=44500.0,
            min_wall_mm=4.5,
            keep_in_box=_box_keepin(76.0, 32.0, 54.0),
            keep_out_boxes=[
                KeepOutBox(name="camera_bay", min_corner=(-29.0, -15.0, 9.0), max_corner=(29.0, 15.0, 53.0)),
            ],
            fea_load_case=FEALoadCase(
                name="gimbal_yoke_500N_lateral",
                fixed_min=(-39.0, -17.0, -0.5),
                fixed_max=(39.0, 17.0, 0.5),
                load_min=(-39.0, -17.0, 34.0),
                load_max=(39.0, 17.0, 48.0),
                force_n=(500.0, 0.0, 0.0),
                min_safety_factor=2.5,
                max_displacement_mm=0.25,
            ),
            clearance_cylinders=[
                ClearanceCylinder(name="pivot_left", center=(-34.0, 0.0, 40.0), axis=(1, 0, 0), diameter_mm=10.2, length_mm=14.0),
                ClearanceCylinder(name="pivot_right", center=(34.0, 0.0, 40.0), axis=(1, 0, 0), diameter_mm=10.2, length_mm=14.0),
                *[
                    ClearanceCylinder(name=f"base_m4_{i}", center=(sx * 16.0, sy * 9.0, 4.0), axis=(0, 0, 1), diameter_mm=4.4, length_mm=14.0)
                    for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1)], 1)
                ],
            ],
            reference_code="""
import build123d as b3d

base = b3d.Box(76, 32, 8, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
arm_l = b3d.Box(8, 32, 54, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((-34, 0, 0)))
arm_r = b3d.Box(8, 32, 54, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((34, 0, 0)))
part = base + arm_l + arm_r
part = part - b3d.Cylinder(5.1, 86.0).rotate(b3d.Axis.Y, 90).moved(b3d.Location((0, 0, 40)))
for sx in (-1, 1):
    for sy in (-1, 1):
        part = part - b3d.Cylinder(2.2, 14.0).moved(b3d.Location((sx * 16, sy * 9, 4)))
result = part
""".strip(),
        )
    )

    tasks.append(
        TaskSpec(
            task_id="t4_manifold_block",
            tier=4,
            title="Cross-Drilled Pneumatic Manifold Block",
            prompt=(
                "Design a cross-drilled fluid/pneumatic manifold block measuring 50 mm (X) by 36 mm (Y) by 30 mm (Z), centered in X/Y on Z = 0. "
                "Cut a primary horizontal flow bore (diameter 8.2 mm, axis along X) through the entire block centered at (Y = 0, Z = 15). "
                "Cut two perpendicular vertical top ports (diameter 8.2 mm, axis along Z) at (X = -12, Y = 0) and (X = +12, Y = 0) "
                "extending from the top face Z = 30 down to Z = 15 so they intersect the horizontal flow bore. "
                "Cut four vertical corner M4 mounting through-holes (diameter 4.4 mm) at (±19, ±12)."
            ),
            bbox_size_mm=(50.0, 36.0, 30.0),
            min_volume_mm3=47000.0,
            max_volume_mm3=50500.0,
            min_wall_mm=4.0,
            keep_in_box=_box_keepin(50.0, 36.0, 30.0),
            clearance_cylinders=[
                ClearanceCylinder(name="main_flow_x", center=(0.0, 0.0, 15.0), axis=(1, 0, 0), diameter_mm=8.2, length_mm=56.0),
                ClearanceCylinder(name="top_port_neg", center=(-12.0, 0.0, 23.0), axis=(0, 0, 1), diameter_mm=8.2, length_mm=16.0),
                ClearanceCylinder(name="top_port_pos", center=(12.0, 0.0, 23.0), axis=(0, 0, 1), diameter_mm=8.2, length_mm=16.0),
                *[
                    ClearanceCylinder(name=f"corner_m4_{i}", center=(sx * 19.0, sy * 12.0, 15.0), axis=(0, 0, 1), diameter_mm=4.4, length_mm=36.0)
                    for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1)], 1)
                ],
            ],
            reference_code="""
import build123d as b3d

blk = b3d.Box(50, 36, 30, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
blk = blk - b3d.Cylinder(4.1, 60.0).rotate(b3d.Axis.Y, 90).moved(b3d.Location((0, 0, 15)))
for sx in (-1, 1):
    blk = blk - b3d.Cylinder(4.1, 18.0, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((sx * 12, 0, 15)))
for sx in (-1, 1):
    for sy in (-1, 1):
        blk = blk - b3d.Cylinder(2.2, 36.0).moved(b3d.Location((sx * 19, sy * 12, 15)))
result = blk
""".strip(),
        )
    )

    tasks.append(
        TaskSpec(
            task_id="t4_optical_lens_mount",
            tier=4,
            title="Standing Optical Lens Mount",
            prompt=(
                "Design a standing optical lens mount spanning 58 mm (X), 24 mm (Y), and 60 mm (Z), centered in X/Y on Z = 0. "
                "Base foot: 58 × 24 × 8 mm (Z = 0..8) with two vertical M4 mounting holes (diameter 4.4 mm) at (-22, 0) and (+22, 0). "
                "Vertical circular lens housing centered at (X = 0, Z = 31) with outer diameter 58 mm and thickness 14 mm along Y (Y = -7..+7), "
                "joined cleanly to the base foot (total height Z = 0..60). "
                "Cut a central horizontal clear optical aperture (diameter 30.2 mm, axis along Y) centered at (X = 0, Z = 31), "
                "plus four M3 retaining holes (diameter 3.4 mm, axis along Y) on a 44 mm bolt circle (radius 22 mm) at 45°, 135°, 225°, 315° around (0, 31)."
            ),
            bbox_size_mm=(58.0, 24.0, 60.0),
            min_volume_mm3=33500.0,
            max_volume_mm3=42500.0,
            min_wall_mm=4.0,
            keep_in_box=_box_keepin(58.0, 24.0, 60.0),
            clearance_cylinders=[
                ClearanceCylinder(name="optical_aperture", center=(0.0, 0.0, 31.0), axis=(0, 1, 0), diameter_mm=30.2, length_mm=24.0),
                *[
                    ClearanceCylinder(
                        name=f"retainer_m3_{k}",
                        center=(22.0 * math.cos(math.radians(45 + 90 * k)), 0.0, 31.0 + 22.0 * math.sin(math.radians(45 + 90 * k))),
                        axis=(0, 1, 0),
                        diameter_mm=3.4,
                        length_mm=20.0,
                    )
                    for k in range(4)
                ],
                ClearanceCylinder(name="foot_m4_neg", center=(-22.0, 0.0, 4.0), axis=(0, 0, 1), diameter_mm=4.4, length_mm=14.0),
                ClearanceCylinder(name="foot_m4_pos", center=(22.0, 0.0, 4.0), axis=(0, 0, 1), diameter_mm=4.4, length_mm=14.0),
            ],
            reference_code="""
import math
import build123d as b3d

foot = b3d.Box(58, 24, 8, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
ring = b3d.Cylinder(29.0, 14.0).rotate(b3d.Axis.X, 90).moved(b3d.Location((0, 0, 31)))
stem = b3d.Box(34, 14, 24, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN)).moved(b3d.Location((0, 0, 6)))
part = foot + ring + stem
part = part - b3d.Cylinder(15.1, 24.0).rotate(b3d.Axis.X, 90).moved(b3d.Location((0, 0, 31)))
for k in range(4):
    ang = math.radians(45 + 90 * k)
    part = part - b3d.Cylinder(1.7, 24.0).rotate(b3d.Axis.X, 90).moved(b3d.Location((22.0 * math.cos(ang), 0, 31.0 + 22.0 * math.sin(ang))))
for sx in (-1, 1):
    part = part - b3d.Cylinder(2.2, 14.0).moved(b3d.Location((sx * 22, 0, 4)))
result = part
""".strip(),
        )
    )

    tasks.append(
        TaskSpec(
            task_id="t4_dual_axis_coupler",
            tier=4,
            title="Offset Orthogonal Cross-Axis Joint Block",
            prompt=(
                "Design a cross-axis robotics joint block measuring 48 mm (X) by 48 mm (Y) by 40 mm (Z), centered in X/Y on Z = 0. "
                "Cut two non-intersecting orthogonal shaft bores: "
                "(1) a 12.2 mm diameter bore along the X-axis centered at (Y = 0, Z = 11), and "
                "(2) a 12.2 mm diameter bore along the Y-axis centered at (X = 0, Z = 29). "
                "Cut four vertical M4 lightening/mounting through-holes (diameter 4.4 mm) at (±17, ±17)."
            ),
            bbox_size_mm=(48.0, 48.0, 40.0),
            min_volume_mm3=77500.0,
            max_volume_mm3=82500.0,
            min_wall_mm=4.0,
            keep_in_box=_box_keepin(48.0, 48.0, 40.0),
            clearance_cylinders=[
                ClearanceCylinder(name="bore_x", center=(0.0, 0.0, 11.0), axis=(1, 0, 0), diameter_mm=12.2, length_mm=54.0),
                ClearanceCylinder(name="bore_y", center=(0.0, 0.0, 29.0), axis=(0, 1, 0), diameter_mm=12.2, length_mm=54.0),
                *[
                    ClearanceCylinder(name=f"corner_m4_{i}", center=(sx * 17.0, sy * 17.0, 20.0), axis=(0, 0, 1), diameter_mm=4.4, length_mm=46.0)
                    for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (1, 1), (-1, 1)], 1)
                ],
            ],
            reference_code="""
import build123d as b3d

blk = b3d.Box(48, 48, 40, align=(b3d.Align.CENTER, b3d.Align.CENTER, b3d.Align.MIN))
blk = blk - b3d.Cylinder(6.1, 56.0).rotate(b3d.Axis.Y, 90).moved(b3d.Location((0, 0, 11)))
blk = blk - b3d.Cylinder(6.1, 56.0).rotate(b3d.Axis.X, 90).moved(b3d.Location((0, 0, 29)))
for sx in (-1, 1):
    for sy in (-1, 1):
        blk = blk - b3d.Cylinder(2.2, 48.0).moved(b3d.Location((sx * 17, sy * 17, 20)))
result = blk
""".strip(),
        )
    )

    return tasks


TASKS: list[TaskSpec] = build_tasks()
TASKS_BY_ID: dict[str, TaskSpec] = {t.task_id: t for t in TASKS}
