"""
Dual-Piezo 2-Way (Slide-Free, Rack-Free, Single-MG90S, Pre-2020 Friendly) CAD Generator.

6 ultra-compact, support-free parts (all <= 145 x 145 mm):
  00_base_plate.stl          : 142 x 142 x 7.5 mm 14x14 M3 grid breadboard (10 mm pitch + nut pockets)
  01_servo_stand.stl         : Fixed rigid MG90S stand with 45-deg self-supporting arches (50x40 grid)
  02_wide_striker_arm.stl    : Wide 20 mm ribbed arm + underside Ch2 piezo wire channel
  03_impact_piezo_hammer.stl : Ch2 impact-force Ø27 piezo cup hammer head
  04_piezo_stage_base.stl    : Standalone Ch1 vibration-isolated base (70x70 grid + 4 sponge shelves)
  05_piezo_sensing_plate.stl : Floating Ø74 sensing plate + Ch1 Ø27 piezo pocket & strike line

Outputs:
  - stl/dual_piezo/00..05_*.stl
  - step/dual_piezo/00_full_assembly.step & 00..05_*.step
  - preview/dual_piezo_report.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path

import manifold3d as m3d
import numpy as np
import trimesh
from build123d import (
    Axis,
    Box,
    BuildPart,
    BuildSketch,
    Circle,
    Compound,
    Cylinder,
    Location,
    Locations,
    Mode,
    Plane,
    Rectangle,
    RectangleRounded,
    RegularPolygon,
    export_step,
    export_stl,
    extrude,
    loft,
)

PARAMS: dict[str, float | int] = {
    # MG90S Servo
    "servo_body_w": 22.8,
    "servo_body_d": 12.2,
    "servo_ear_w": 32.5,
    "servo_ear_t": 2.5,
    "servo_ear_pitch": 27.5,
    "servo_pilot_d": 2.0,
    "servo_shaft_offset_x": 5.4,
    "servo_horn_hub_d": 7.0,
    "servo_horn_len": 15.5,
    "servo_horn_t": 2.0,

    # Base Plate & Fixed Servo Stand
    "base_t": 7.5,
    "stand_deck_z": 49.5,
    "striker_x": 0.0,
    "striker_y": 50.0,

    # Wide Striker Arm & Ch2 Hammer Piezo
    "arm_length": 75.0,            # 50.0 - 75.0 = -25.0 (target Y)
    "arm_width": 20.0,
    "arm_hub_bot_z": 58.0,
    "arm_bot_z": 60.0,
    "arm_top_z": 66.0,
    "hammer_piezo_z": 43.0,        # Cup OD 33 -> Z in [26.5, 59.5]
    "hammer_cup_face_x": 11.5,     # +1.0 mm silicone bumper -> +12.5 (beaker wall)

    # Ch1 Vibration-Isolated Bottom Piezo Stage
    "target_center_x": 45.0,
    "target_center_y": -25.0,
    "target_od": 65.0,
    "target_h": 95.0,
    "stage_outer_r": 41.0,
    "stage_base_h": 14.0,
    "plate_r": 37.0,
    "plate_z0": 21.5,
    "plate_z1": 23.9,
    "piezo_brass_od": 27.0,
    "piezo_ceramic_od": 20.0,

    # Fasteners (pre-2020 printer tolerances)
    "m3_hole_d": 3.6,
    "m3_cbore_d": 6.3,
    "m3_cbore_depth": 2.0,
    "m3_nut_w": 5.9,
    "m3_nut_h": 2.9,
    "pla_density_g_cm3": 1.24,
}

ROOT_DIR = Path(__file__).resolve().parent.parent
STL_DIR = ROOT_DIR / "stl" / "dual_piezo"
STEP_DIR = ROOT_DIR / "step" / "dual_piezo"
PREVIEW_DIR = ROOT_DIR / "preview"


def _safe_export_stl(solid: object, target_path: str | Path, tolerance: float = 0.05, angular_tolerance: float = 0.1):
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as ascii_tmp:
        tmp_file = os.path.join(ascii_tmp, "out.stl")
        ok = export_stl(solid, tmp_file, tolerance=tolerance, angular_tolerance=angular_tolerance)
        if not ok or not os.path.exists(tmp_file):
            raise RuntimeError(f"export_stl failed for {target}")
        shutil.copyfile(tmp_file, target)


def _safe_export_step(solid: object, target_path: str | Path):
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as ascii_tmp:
        tmp_file = os.path.join(ascii_tmp, "out.step")
        ok = export_step(solid, tmp_file)
        if not ok or not os.path.exists(tmp_file):
            raise RuntimeError(f"export_step failed for {target}")
        shutil.copyfile(tmp_file, target)


def _box_at(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float):
    cx, cy, cz = (x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5
    return Location((cx, cy, cz)) * Box(x1 - x0, y1 - y0, z1 - z0)


def _cyl_z(cx: float, cy: float, z0: float, z1: float, r: float):
    return Location((cx, cy, (z0 + z1) * 0.5)) * Cylinder(radius=r, height=z1 - z0)


def _cyl_x(x0: float, x1: float, cy: float, cz: float, r: float):
    return (
        Location(((x0 + x1) * 0.5, cy, cz))
        * Location((0, 0, 0), (0, 90, 0))
        * Cylinder(radius=r, height=x1 - x0)
    )


# ==============================================================================
# 6 Part Builders (Assembly Pose, theta = 0 deg = contact)
# ==============================================================================
def build_base_plate() -> object:
    """Optical-breadboard M3 grid base plate (142 x 142 x 7.5 mm, 14x14 holes @ 10 mm pitch)."""
    p = PARAMS
    bt = float(p["base_t"])        # 7.5
    m3_r = float(p["m3_hole_d"]) * 0.5
    nut_w = float(p["m3_nut_w"])

    grid_xs = [-40.0 + 10.0 * i for i in range(14)]   # -40 .. +90
    grid_ys = [-60.0 + 10.0 * j for j in range(14)]   # -60 .. +70
    grid_pts = [(x, y) for x in grid_xs for y in grid_ys]

    with BuildPart() as bp:
        # 1. Slab with all 196 M3 through-holes cut directly in 2D sketch
        with BuildSketch(Plane.XY):
            with Locations((25.0, 5.0)):
                RectangleRounded(142.0, 142.0, radius=4.0)
            with Locations(grid_pts):
                Circle(m3_r, mode=Mode.SUBTRACT)
        extrude(amount=bt)

        # 2. Underside M3 captive hex nut pockets (5.9 mm across-flats, Z = 0..3.0 mm)
        with BuildSketch(Plane.XY):
            with Locations(grid_pts):
                RegularPolygon(radius=nut_w / math.sqrt(3.0), side_count=6)
        extrude(amount=3.0, mode=Mode.SUBTRACT)

        # 3. Subtle top-surface 10 mm square grid grooves (0.5 mm wide x 0.35 mm deep)
        with BuildSketch(Plane.XY.offset(bt)):
            with Locations([(gx, 5.0) for gx in range(-35, 95, 10)]):
                Rectangle(0.5, 136.0)
            with Locations([(25.0, gy) for gy in range(-55, 75, 10)]):
                Rectangle(136.0, 0.5)
        extrude(amount=-0.35, mode=Mode.SUBTRACT)

    return bp.part


def build_servo_stand() -> object:
    """Compact fixed MG90S stand with 45-deg self-supporting arches & 50x40 mm grid M3 mounts."""
    p = PARAMS
    zb = float(p["base_t"])                     # 7.5
    sx, sy = float(p["striker_x"]), float(p["striker_y"])
    bx = sx - float(p["servo_shaft_offset_x"])  # -5.4
    z_deck = float(p["stand_deck_z"])           # 49.5
    deck_t = 5.0                                # Z = 44.5..49.5
    x_l0, x_l1 = -28.0, -21.0
    x_r0, x_r1 = 11.0, 18.0
    y0, y1 = 38.0, 62.0

    cut_w = float(p["servo_body_w"]) + 0.6
    cut_d = float(p["servo_body_d"]) + 0.6
    ear_pitch = float(p["servo_ear_pitch"])
    pilot_r = float(p["servo_pilot_d"]) * 0.5
    m3_r = float(p["m3_hole_d"]) * 0.5
    cb_r = float(p["m3_cbore_d"]) * 0.5
    cb_d = float(p["m3_cbore_depth"])

    # 1. Top deck
    part = _box_at(x_l0, x_r1, y0, y1, z_deck - deck_t, z_deck)

    # 2. 45-deg self-supporting arches along front/back rails
    for ry0, ry1 in ((y0, sy - cut_d * 0.5), (sy + cut_d * 0.5, y1)):
        for xl, xr, xc, d_dir in ((x_l1, -12.5, -16.5, 1.0), (x_r0, 2.5, 6.5, -1.0)):
            with BuildPart() as arch:
                with BuildSketch(Plane.XY.offset(z_deck - deck_t - 9.0)):
                    with Locations((xl - d_dir * 0.25, (ry0 + ry1) * 0.5)):
                        Rectangle(0.5, ry1 - ry0)
                with BuildSketch(Plane.XY.offset(z_deck - deck_t + 0.5)):
                    with Locations((xc, (ry0 + ry1) * 0.5)):
                        Rectangle(9.5, ry1 - ry0)
                loft()
            part += arch.part

    # 3. Two vertical legs with 45-deg wire pass-through arches
    for lx0, lx1 in ((x_l0, x_l1), (x_r0, x_r1)):
        part += _box_at(lx0, lx1, y0, y1, zb + 22.0, z_deck - deck_t + 0.5)
        part += _box_at(lx0, lx1, y0, y0 + 6.0, zb, zb + 22.5)
        part += _box_at(lx0, lx1, y1 - 6.0, y1, zb, zb + 22.5)
        for wy, d_dir in ((y0 + 5.75, 1.0), (y1 - 5.75, -1.0)):
            with BuildPart() as wa:
                with BuildSketch(Plane.XY.offset(zb + 16.0)):
                    with Locations(((lx0 + lx1) * 0.5, wy)):
                        Rectangle(lx1 - lx0, 0.5)
                with BuildSketch(Plane.XY.offset(zb + 22.5)):
                    with Locations(((lx0 + lx1) * 0.5, wy + d_dir * 3.0)):
                        Rectangle(lx1 - lx0, 6.5)
                loft()
            part += wa.part

    # Base M3 mounting flanges aligned to 50x40 mm grid: (-30, 30), (-30, 70), (+20, 30), (+20, 70)
    with BuildPart() as fl_l:
        with BuildSketch(Plane.XY.offset(zb)):
            with Locations((-28.0, sy)):
                RectangleRounded(14.0, 50.0, radius=3.0)
        extrude(amount=7.0)
    part += fl_l.part
    with BuildPart() as fl_r:
        with BuildSketch(Plane.XY.offset(zb)):
            with Locations((18.0, sy)):
                RectangleRounded(14.0, 50.0, radius=3.0)
        extrude(amount=7.0)
    part += fl_r.part

    for hx in (-30.0, 20.0):
        for hy in (30.0, 70.0):
            part -= _cyl_z(hx, hy, zb - 0.5, zb + 7.5, m3_r)
            part -= _cyl_z(hx, hy, zb + 7.0 - cb_d, zb + 7.5, cb_r)

    # 4. Subtract MG90S cutout & ear pilot holes
    part -= _box_at(bx - cut_w * 0.5, bx + cut_w * 0.5, sy - cut_d * 0.5, sy + cut_d * 0.5, zb + 25.0, z_deck + 0.5)
    for ex in (bx - ear_pitch * 0.5, bx + ear_pitch * 0.5):
        part -= _cyl_z(ex, sy, zb + 32.0, z_deck + 0.5, pilot_r)

    return part


def build_wide_striker_arm() -> object:
    """Wide 20 mm ribbed striker arm with underside Ch2 piezo wire channel."""
    p = PARAMS
    sx, sy = float(p["striker_x"]), float(p["striker_y"])
    r_arm = float(p["arm_length"])     # 74.0
    w_arm = float(p["arm_width"])      # 20.0
    z_hub = float(p["arm_hub_bot_z"])  # 50.5
    z_bot = float(p["arm_bot_z"])      # 52.5
    z_top = float(p["arm_top_z"])      # 58.5
    m3_r = float(p["m3_hole_d"]) * 0.5
    cb_r = float(p["m3_cbore_d"]) * 0.5
    cb_d = float(p["m3_cbore_depth"])

    part = _cyl_z(sx, sy, z_hub, z_top, 7.5)
    with BuildPart() as neck:
        with BuildSketch(Plane.XZ.offset(-sy)):
            with Locations((sx, (z_bot + z_top) * 0.5)):
                Rectangle(15.0, z_top - z_bot)
        with BuildSketch(Plane.XZ.offset(-(sy - 14.0))):
            with Locations((sx, (z_bot + z_top) * 0.5)):
                Rectangle(w_arm, z_top - z_bot)
        loft()
    part += neck.part
    part += _box_at(sx - w_arm * 0.5, sx + w_arm * 0.5, sy - r_arm - 8.0, sy - 13.5, z_bot, z_top)

    # Underside MG90S horn pocket along -Y
    horn_z1 = z_hub + float(p["servo_horn_t"]) + 0.2
    part -= _cyl_z(sx, sy, z_hub - 0.5, horn_z1, (float(p["servo_horn_hub_d"]) + 0.5) * 0.5)
    horn_len = float(p["servo_horn_len"]) + 0.4
    with BuildPart() as horn_slot:
        with BuildSketch(Plane.XZ.offset(-sy)):
            with Locations((sx, (z_hub - 0.5 + horn_z1) * 0.5)):
                Rectangle(6.0, horn_z1 - (z_hub - 0.5))
        with BuildSketch(Plane.XZ.offset(-(sy - horn_len))):
            with Locations((sx, (z_hub - 0.5 + horn_z1) * 0.5)):
                Rectangle(4.4, horn_z1 - (z_hub - 0.5))
        loft()
    part -= horn_slot.part
    part -= _cyl_z(sx, sy - horn_len, z_hub - 0.5, horn_z1, 2.2)

    part -= _cyl_z(sx, sy, z_hub - 0.5, z_top + 0.5, 2.6)
    for lr in (9.0, 13.0):
        part -= _cyl_z(sx, sy - lr, z_hub - 0.5, z_top + 0.5, 0.9)

    # Side weight-relief pockets
    for y0, y1 in ((sy - 36.0, sy - 20.0), (sy - 56.0, sy - 40.0)):
        part -= _box_at(sx - 7.0, sx - 3.6, y0, y1, z_bot - 0.5, z_top - 2.6)
        part -= _box_at(sx + 3.6, sx + 7.0, y0, y1, z_bot - 0.5, z_top - 2.6)

    # Underside Ch2 piezo wire groove + 2 zip-tie slots
    part -= _box_at(sx - 2.0, sx + 2.0, sy - r_arm, sy - 18.0, z_bot - 0.5, z_bot + 2.5)
    for zy in (sy - 28.0, sy - 50.0):
        part -= _box_at(sx - 4.0, sx + 4.0, zy - 1.5, zy + 1.5, z_bot + 3.2, z_top + 0.5)

    # Tip M3 mounting holes (Y = -19.0, -29.0) + counterbores
    for by in (sy - r_arm + 6.0, sy - r_arm - 4.0):
        part -= _cyl_z(sx, by, z_bot - 0.5, z_top + 0.5, m3_r)
        part -= _cyl_z(sx, by, z_top - cb_d, z_top + 0.5, cb_r)

    return part


def build_impact_piezo_hammer() -> object:
    """Ch2 Impact-Force Sensing Piezo Hammer Head (Ø33 cup for Ø27 piezo + top arm mount)."""
    p = PARAMS
    sx = float(p["striker_x"])             # -1.0
    ty = float(p["target_center_y"])       # -25.0
    cz = float(p["hammer_piezo_z"])        # 35.5
    z_arm_bot = float(p["arm_bot_z"])      # 52.5
    cup_r = 16.5                           # Ø33.0 mm
    brass_r = (float(p["piezo_brass_od"]) + 0.5) * 0.5
    cer_r = (float(p["piezo_ceramic_od"]) + 2.5) * 0.5
    x_rear = sx - 6.0                      # -7.0 (flat print bed face!)
    x_spine_end = sx + 2.5                 # +1.5
    x_flare_end = sx + 8.5                 # +7.5
    x_front = float(p["hammer_cup_face_x"])  # +9.5 (+1.0 mm silicone bumper -> +10.5)

    m3_r = float(p["m3_hole_d"]) * 0.5
    nut_w, nut_h = float(p["m3_nut_w"]), float(p["m3_nut_h"])

    z_bridge_bot = z_arm_bot - 7.5         # 53.0
    nut_z0 = z_arm_bot - 5.3               # 55.2

    with BuildPart() as top_blk:
        with BuildSketch(Plane.XY.offset(z_bridge_bot)):
            with Locations((sx, ty)):
                RectangleRounded(12.0, 18.0, radius=2.0)
        extrude(amount=z_arm_bot - z_bridge_bot)
    part = top_blk.part

    with BuildPart() as spine:
        with BuildSketch(Plane.YZ.offset(x_rear)):
            with Locations((ty, cz)):
                Circle(9.5)
        extrude(amount=x_spine_end - x_rear)
    part += spine.part
    part += _box_at(x_rear, x_spine_end, ty - 7.0, ty + 7.0, cz, z_bridge_bot + 1.0)

    with BuildPart() as flare:
        with BuildSketch(Plane.YZ.offset(x_spine_end - 1.0)):
            with Locations((ty, cz)):
                Circle(9.5)
        with BuildSketch(Plane.YZ.offset(x_flare_end)):
            with Locations((ty, cz)):
                Circle(cup_r)
        loft()
    part += flare.part

    part += _cyl_x(x_flare_end - 0.5, x_front, ty, cz, cup_r)

    # Stepped Ch2 piezo pocket
    part -= _cyl_x(x_front - 1.6, x_front + 0.5, ty, cz, brass_r)
    part -= _cyl_x(x_front - 3.2, x_front + 0.5, ty, cz, cer_r)

    # Top (+Z) wire strain-relief notch up into arm underside groove
    part -= _box_at(x_front - 3.8, x_front + 0.5, ty - 2.5, ty + 2.5, cz + cer_r - 1.5, cz + cup_r + 1.0)
    part -= _box_at(sx - 2.0, sx + 2.0, ty - 2.5, ty + 2.5, cz + cup_r - 2.0, z_arm_bot + 0.5)

    # Two vertical M3 holes (Y=-19, -29) + side-entry nut slots (+Y/-Y)
    for idx, by in enumerate((ty + 6.0, ty - 4.0)):
        part -= _cyl_z(sx, by, z_bridge_bot - 0.5, z_arm_bot + 0.5, m3_r)
        y_open = (by - 3.2, ty + 10.0) if idx == 0 else (ty - 10.0, by + 3.2)
        part -= _box_at(sx - nut_w * 0.5, sx + nut_w * 0.5, y_open[0], y_open[1], nut_z0, nut_z0 + nut_h)

    return part


def build_piezo_stage_base() -> object:
    """Ch1 Vibration-Isolated Bottom Piezo Stage Base (Ø82 x 14 mm + 70x70 mm grid M3 ears)."""
    p = PARAMS
    zb = float(p["base_t"])  # 7.5
    tx, ty = float(p["target_center_x"]), float(p["target_center_y"])
    r_out = float(p["stage_outer_r"])
    r_in = 38.2
    h = float(p["stage_base_h"])
    m3_r = float(p["m3_hole_d"]) * 0.5
    ear_coords = ((10.0, 10.0), (10.0, -60.0), (80.0, 10.0), (80.0, -60.0))

    part = _cyl_z(tx, ty, zb, zb + h, r_out)

    # 4 corner M3 mounting ears (Z = 7.5..12.5 mm) aligned to 70x70 mm grid around (45, -25)
    for ex, ey in ear_coords:
        part += _cyl_z(ex, ey, zb, zb + 5.0, 6.0)
        dx, dy = ex - tx, ey - ty
        ang = math.degrees(math.atan2(dy, dx))
        part += (
            Location((tx + 0.75 * dx, ty + 0.75 * dy, zb + 2.5))
            * Location((0, 0, 0), (0, 0, ang))
            * Box(25.0, 11.0, 5.0)
        )

    part -= _cyl_z(tx, ty, zb + 2.8, zb + h + 0.5, r_in)

    for ang_deg in (45.0, 135.0, 225.0, 315.0):
        ang = math.radians(ang_deg)
        cx, cy = tx + 30.0 * math.cos(ang), ty + 30.0 * math.sin(ang)
        part += _box_at(cx - 5.5, cx + 5.5, cy - 5.5, cy + 5.5, zb, zb + 8.0)

    # Cut 4x M3 mounting holes cleanly through the ears
    for ex, ey in ear_coords:
        part -= _cyl_z(ex, ey, zb - 0.5, zb + 6.0, m3_r)

    part -= _box_at(tx - 3.0, tx + 3.0, ty - r_out - 1.0, ty - r_in + 2.0, zb + 3.0, zb + h + 0.5)
    return part


def build_piezo_sensing_plate() -> object:
    """Ø74 mm sensing plate with Ch1 underside piezo pocket & top strike-line mark."""
    p = PARAMS
    zb = float(p["base_t"])  # 7.5
    tx, ty = float(p["target_center_x"]), float(p["target_center_y"])
    z0, z1 = float(p["plate_z0"]), float(p["plate_z1"])  # 21.5 .. 23.9
    r_plate = float(p["plate_r"])
    strike_x = tx - float(p["target_od"]) * 0.5

    part = _cyl_z(tx, ty, z0, z1, r_plate)
    part += _cyl_z(tx, ty, zb + 11.4, z0 + 0.2, 16.0)
    part -= _cyl_z(tx, ty, zb + 11.0, zb + 13.0, (float(p["piezo_brass_od"]) + 0.5) * 0.5)
    part -= _cyl_z(tx, ty, zb + 11.0, zb + 14.2, (float(p["piezo_ceramic_od"]) + 2.5) * 0.5)
    part -= _box_at(tx - 2.5, tx + 2.5, ty - 17.0, ty - 10.0, zb + 11.0, zb + 13.5)
    part -= _box_at(strike_x - 0.3, strike_x + 0.3, ty - 14.0, ty + 14.0, z1 - 0.4, z1 + 0.2)
    return part


def to_print_pose(part_id: str, solid: object) -> object:
    if part_id in ("02_wide_striker_arm", "05_piezo_sensing_plate"):
        moved = solid.rotate(Axis.X, 180.0)
    elif part_id == "03_impact_piezo_hammer":
        moved = solid.rotate(Axis.Y, -90.0)
    else:
        moved = solid
    bb = moved.bounding_box()
    return moved.translate((-(bb.min.X + bb.max.X) * 0.5, -(bb.min.Y + bb.max.Y) * 0.5, -bb.min.Z))


def build_virtual_parts() -> dict[str, object]:
    p = PARAMS
    zb = float(p["base_t"])
    sx, sy = float(p["striker_x"]), float(p["striker_y"])
    bx = sx - float(p["servo_shaft_offset_x"])
    z_deck = float(p["stand_deck_z"])
    bw, bd = float(p["servo_body_w"]), float(p["servo_body_d"])
    ew, et = float(p["servo_ear_w"]), float(p["servo_ear_t"])

    mg90s = _box_at(bx - bw * 0.5, bx + bw * 0.5, sy - bd * 0.5, sy + bd * 0.5, z_deck - 20.5, z_deck + 6.5)
    mg90s += _box_at(bx - ew * 0.5, bx + ew * 0.5, sy - bd * 0.5, sy + bd * 0.5, z_deck, z_deck + et)
    mg90s += _cyl_z(sx, sy, z_deck + 6.5, z_deck + 8.0, 5.8)
    mg90s += _cyl_z(sx, sy, z_deck + 8.0, z_deck + 11.5, 2.4)

    tx, ty = float(p["target_center_x"]), float(p["target_center_y"])
    sponges = None
    for ang_deg in (45.0, 135.0, 225.0, 315.0):
        ang = math.radians(ang_deg)
        cx, cy = tx + 30.0 * math.cos(ang), ty + 30.0 * math.sin(ang)
        pad = _box_at(cx - 4.5, cx + 4.5, cy - 4.5, cy + 4.5, zb + 8.0, zb + 13.95)
        sponges = pad if sponges is None else (sponges + pad)

    # Visual M3 button-head bolts (8x on grid base plate, 2x on arm tip)
    bolts_fixed = None
    for hx, hy in ((-30.0, 30.0), (-30.0, 70.0), (20.0, 30.0), (20.0, 70.0),
                   (10.0, 10.0), (10.0, -60.0), (80.0, 10.0), (80.0, -60.0)):
        shaft = _cyl_z(hx, hy, 1.5, zb + 5.5, 1.4)
        head = _cyl_z(hx, hy, zb + 5.0, zb + 6.8, 2.8)
        b = shaft + head
        bolts_fixed = b if bolts_fixed is None else (bolts_fixed + b)

    z_top = float(p["arm_top_z"])
    bolts_arm = None
    for by in (sy - float(p["arm_length"]) + 6.0, sy - float(p["arm_length"]) - 4.0):
        b = _cyl_z(sx, by, z_top - 10.0, z_top - 1.5, 1.4) + _cyl_z(sx, by, z_top - 2.0, z_top - 0.2, 2.8)
        bolts_arm = b if bolts_arm is None else (bolts_arm + b)

    x_face = float(p["hammer_cup_face_x"])
    return {
        "v_mg90s": mg90s,
        "v_beaker": _cyl_z(tx, ty, float(p["plate_z1"]), float(p["plate_z1"]) + float(p["target_h"]), float(p["target_od"]) * 0.5),
        "v_piezo_ch1": _cyl_z(tx, ty, zb + 11.4, zb + 12.6, float(p["piezo_brass_od"]) * 0.5),
        "v_piezo_ch2": _cyl_x(x_face - 1.5, x_face - 0.3, ty, float(p["hammer_piezo_z"]), float(p["piezo_brass_od"]) * 0.5),
        "v_bumper": _cyl_x(x_face - 0.3, x_face + 1.0, ty, float(p["hammer_piezo_z"]), 10.0),
        "v_sponges": sponges,
        "v_m3_bolts_fixed": bolts_fixed,
        "v_m3_bolts_arm": bolts_arm,
    }


def solid_to_trimesh(solid: object, tmp_dir: str, name: str, tol: float = 0.05) -> trimesh.Trimesh:
    path = os.path.join(tmp_dir, f"{name}.stl")
    export_stl(solid, path, tolerance=tol, angular_tolerance=0.1)
    return trimesh.load(path, force="mesh")


def to_manifold(mesh: trimesh.Trimesh) -> m3d.Manifold:
    return m3d.Manifold(
        m3d.Mesh(
            vert_properties=np.asarray(mesh.vertices, dtype=np.float32),
            tri_verts=np.asarray(mesh.faces, dtype=np.uint32),
        )
    )


def inter_vol(a: m3d.Manifold, b: m3d.Manifold) -> float:
    inter = a ^ b
    return 0.0 if inter.is_empty() else float(inter.volume())


def xform_mesh(mesh: trimesh.Trimesh, rot_deg: float = 0.0, pivot=(0.0, 0.0, 0.0)) -> trimesh.Trimesh:
    m = mesh.copy()
    if abs(rot_deg) > 1e-9:
        mat = trimesh.transformations.rotation_matrix(math.radians(rot_deg), [0, 0, 1], point=list(pivot))
        m.apply_transform(mat)
    return m


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-asm-dir", type=str, default=None)
    args = parser.parse_args()

    print("Building Dual-Piezo 2-Way CAD (6 parts w/ 14x14 M3 Grid Base Plate, Slide-Free, Pre-2020 Friendly)...")
    asm_solids = {
        "00_base_plate": build_base_plate(),
        "01_servo_stand": build_servo_stand(),
        "02_wide_striker_arm": build_wide_striker_arm(),
        "03_impact_piezo_hammer": build_impact_piezo_hammer(),
        "04_piezo_stage_base": build_piezo_stage_base(),
        "05_piezo_sensing_plate": build_piezo_sensing_plate(),
    }
    virt_solids = build_virtual_parts()

    if args.export_asm_dir:
        out = Path(args.export_asm_dir)
        out.mkdir(parents=True, exist_ok=True)
        for pid, s in asm_solids.items():
            _safe_export_stl(s, out / f"{pid}.stl", tolerance=0.05, angular_tolerance=0.1)
        for vid, s in virt_solids.items():
            _safe_export_stl(s, out / f"{vid}.stl", tolerance=0.06, angular_tolerance=0.1)
        print(f"Exported Dual-Piezo assembly STLs to {out}")
        return 0

    for d in (STL_DIR, STEP_DIR):
        if d.exists():
            for old in d.glob("*"):
                old.unlink()
        d.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    print_solids = {pid: to_print_pose(pid, s) for pid, s in asm_solids.items()}
    for pid, s in asm_solids.items():
        _safe_export_step(s, STEP_DIR / f"{pid}.step")
    _safe_export_step(Compound(children=list(asm_solids.values())), STEP_DIR / "00_full_assembly.step")

    print("\n=== 1. STL Export, Watertight & <=145mm Bed Check ===")
    asm_meshes: dict[str, trimesh.Trimesh] = {}
    asm_manifolds: dict[str, m3d.Manifold] = {}
    parts_summary = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        for pid, p_solid in print_solids.items():
            stl_path = STL_DIR / f"{pid}.stl"
            _safe_export_stl(p_solid, stl_path, tolerance=0.05, angular_tolerance=0.1)
            mesh_p = trimesh.load(str(stl_path), force="mesh")
            comps = mesh_p.split(only_watertight=False)
            z_min = float(mesh_p.bounds[0][2])
            ext = mesh_p.extents
            ok_wt = bool(mesh_p.is_watertight)
            ok_single = len(comps) == 1
            ok_bed = abs(z_min) < 1e-2 and ext[0] <= 145.0 and ext[1] <= 145.0
            vol_cm3 = float(mesh_p.volume) / 1000.0
            wt_g = vol_cm3 * float(PARAMS["pla_density_g_cm3"])
            print(
                f"  {pid:24s} | {ext[0]:5.1f} x {ext[1]:5.1f} x {ext[2]:4.1f} mm | "
                f"{vol_cm3:5.2f} cm3 | {wt_g:5.1f} g | wt={ok_wt} single={ok_single} bed145={ok_bed}"
            )
            if not (ok_wt and ok_single and ok_bed):
                raise RuntimeError(f"Quality gate failed for {pid}")

            asm_meshes[pid] = solid_to_trimesh(asm_solids[pid], tmp_dir, f"{pid}_asm", tol=0.05)
            asm_manifolds[pid] = to_manifold(asm_meshes[pid])
            parts_summary.append({
                "part_id": pid,
                "dimensions_mm": [round(float(ext[0]), 2), round(float(ext[1]), 2), round(float(ext[2]), 2)],
                "volume_cm3": round(vol_cm3, 3),
                "pla_weight_g": round(wt_g, 2),
            })

        virt_meshes = {vid: solid_to_trimesh(s, tmp_dir, vid, tol=0.06) for vid, s in virt_solids.items()}
        virt_manifolds = {vid: to_manifold(m) for vid, m in virt_meshes.items()}

    print("\n=== 2. Static Assembly Interference Check ===")
    static_objs = dict(asm_manifolds)
    static_objs["v_mg90s"] = virt_manifolds["v_mg90s"]
    skeys = list(static_objs.keys())
    max_static = 0.0
    for i in range(len(skeys)):
        for j in range(i + 1, len(skeys)):
            v = inter_vol(static_objs[skeys[i]], static_objs[skeys[j]])
            max_static = max(max_static, v)
            if v > 1e-3:
                raise RuntimeError(f"Static interference: {skeys[i]} <-> {skeys[j]} = {v:.4f} mm3")
    print(f"  All {len(skeys)*(len(skeys)-1)//2} pairs passed (max overlap = {max_static:.5f} mm3)")

    print("\n=== 3. Dynamic Striker Swing (-40..0 deg) Check ===")
    stk_pivot = (float(PARAMS["striker_x"]), float(PARAMS["striker_y"]), 0.0)
    fixed_env = {
        "00_base_plate": asm_manifolds["00_base_plate"],
        "01_servo_stand": asm_manifolds["01_servo_stand"],
        "04_piezo_stage_base": asm_manifolds["04_piezo_stage_base"],
        "05_piezo_sensing_plate": asm_manifolds["05_piezo_sensing_plate"],
        "v_mg90s": virt_manifolds["v_mg90s"],
        "v_beaker": virt_manifolds["v_beaker"],
    }

    max_dyn = 0.0
    for theta in (-40.0, -35.0, -20.0, -12.0, -2.0, 0.0):
        arm_m = to_manifold(xform_mesh(asm_meshes["02_wide_striker_arm"], rot_deg=theta, pivot=stk_pivot))
        ham_m = to_manifold(xform_mesh(asm_meshes["03_impact_piezo_hammer"], rot_deg=theta, pivot=stk_pivot))
        for fk, fm in fixed_env.items():
            va, vh = inter_vol(arm_m, fm), inter_vol(ham_m, fm)
            max_dyn = max(max_dyn, va, vh)
            if va > 1e-3 or vh > 1e-3:
                raise RuntimeError(f"Collision at theta={theta} with {fk}: {va:.4f}/{vh:.4f}")

    print(f"  Full swing (-40..0 deg) sweep passed (max overlap = {max_dyn:.5f} mm3)")

    total_wt = sum(p["pla_weight_g"] for p in parts_summary)
    print(f"\nDual-Piezo 6-Part Total PLA Weight: {total_wt:.1f} g")

    report = {
        "params": PARAMS,
        "parts": parts_summary,
        "total_weight_g": round(total_wt, 2),
        "max_static_interference_mm3": round(max_static, 5),
        "max_dynamic_interference_mm3": round(max_dyn, 5),
    }
    (PREVIEW_DIR / "dual_piezo_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
