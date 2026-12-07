"""
Dual-Piezo 2-Way Rev.2 (Slide-Free, Rack-Free, Single-MG90S, Pre-2020 Friendly) CAD Generator.

6 ultra-compact, support-free chassis parts + 1 print-first tolerance coupon (all <= 145 x 145 mm):
  00_base_plate.stl                 : 142 x 142 x 7.5 mm strategic 28-hole M3 grid (10 mm pitch) + rubber-foot rings + cable-tie holes
  01_servo_stand.stl                : Fixed rigid MG90S stand with extended 45-deg self-supporting arches (50x40 grid)
  02_wide_striker_arm.stl           : 14 mm rigid striker arm (+5.5 mm overshoot margin) + underside Ch2 wire channel & side zip notches
  03_impact_piezo_hammer.stl        : Ch2 Ø27 piezo solid-backed Ø31 cup hammer head w/ symmetric 10 mm M3 mount (>= 4.2 mm edge walls)
  04_piezo_stage_base.stl           : Standalone Ch1 vibration-isolated base (70x70 grid + 4 sponge shelves)
  05_piezo_sensing_plate.stl        : Floating Ø74 sensing plate + Ch1 Ø27 piezo pocket & Ø55/65/70 concentric centering grooves
  06_tolerance_test_coupon_PRINT_FIRST.stl : Fast print-first gauge for MG90S body/horn, 3-step M3+nut fit, and Ø27 piezo pocket

Outputs:
  - stl/dual_piezo/00..05_*.stl & 06_tolerance_test_coupon_PRINT_FIRST.stl
  - step/dual_piezo/00_full_assembly.step & 00..06_*.step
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

    # Striker Arm & Ch2 Hammer Piezo (Rev.2: +1.5 mm servo clearance, 14 mm arm, symmetric 10 mm M3 mount)
    "arm_length": 75.0,            # 50.0 - 75.0 = -25.0 (target_center_y)
    "arm_width": 14.0,             # X in [-7.0, +7.0] -> +5.5 mm clearance from X=+12.5 beaker wall
    "arm_hub_bot_z": 59.0,         # +1.5 mm gap above MG90S gear shoulder (Z=57.5)
    "arm_bot_z": 60.5,
    "arm_top_z": 66.5,             # 6.0 mm solid clamping thickness
    "hammer_piezo_z": 43.0,        # Ø31 cup -> Z in [27.5, 58.5]
    "hammer_cup_r": 15.5,          # Ø31.0 mm protective cup
    "hammer_cup_face_x": 11.0,     # +1.5 mm bumper/nose -> X=+12.5 (beaker wall)
    "hammer_bolt_pitch": 10.0,     # Symmetric bolts at ty +/- 5.0 = (-20.0, -30.0)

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


def strategic_grid_points() -> list[tuple[float, float]]:
    """Return deduplicated 28 strategic M3 mounting points (10 mm pitch)."""
    pts: set[tuple[float, float]] = set()
    # Servo stand: -10, 0, +10 mm X shifts (50 x 40 mm mount pattern)
    for dx in (-10.0, 0.0, 10.0):
        for bx in (-30.0, 20.0):
            for by in (30.0, 70.0):
                pts.add((bx + dx, by))
    # Piezo stage: -10, 0, +10 mm X shifts (70 x 70 mm mount pattern)
    for dx in (-10.0, 0.0, 10.0):
        for bx in (10.0, 80.0):
            for by in (-60.0, 10.0):
                pts.add((bx + dx, by))
    # Piezo stage: +10 mm Y shift at nominal X
    for bx in (10.0, 80.0):
        for by in (-50.0, 20.0):
            pts.add((bx, by))
    return sorted(pts)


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
# 6 Chassis Part Builders (Assembly Pose, theta = 0 deg = contact) + Test Coupon
# ==============================================================================
def build_base_plate() -> object:
    """Strategic 28-hole M3 grid base plate (142 x 142 x 7.5 mm, 10 mm pitch, foot rings, cable holes)."""
    p = PARAMS
    bt = float(p["base_t"])        # 7.5
    m3_r = float(p["m3_hole_d"]) * 0.5
    nut_w = float(p["m3_nut_w"])

    grid_pts = strategic_grid_points()
    cable_pts = [(55.0, 62.0), (65.0, 62.0), (75.0, 62.0)]
    foot_pts = [(-36.0, -56.0), (88.0, -35.0), (-38.0, 50.0), (86.0, 66.0)]

    with BuildPart() as bp:
        # 1. Slab with strategic 28 M3 through-holes + 3 rear cable-tie holes
        with BuildSketch(Plane.XY):
            with Locations((25.0, 5.0)):
                RectangleRounded(142.0, 142.0, radius=4.0)
            with Locations(grid_pts + cable_pts):
                Circle(m3_r, mode=Mode.SUBTRACT)
        extrude(amount=bt)

        # 2. Underside M3 captive hex nut pockets (5.9 mm across-flats, Z = 0..3.0 mm) at the 28 strategic holes
        with BuildSketch(Plane.XY):
            with Locations(grid_pts):
                RegularPolygon(radius=nut_w / math.sqrt(3.0), side_count=6)
        extrude(amount=3.0, mode=Mode.SUBTRACT)

        # 3. Underside anti-slip rubber-foot annular guide rings (Ø10.0..11.2 mm x 0.3 mm deep; preserves bed grip)
        with BuildSketch(Plane.XY):
            with Locations(foot_pts):
                Circle(5.6)
                Circle(5.0, mode=Mode.SUBTRACT)
        extrude(amount=0.3, mode=Mode.SUBTRACT)

        # 4. Subtle top-surface 10 mm square alignment grooves (0.5 mm wide x 0.35 mm deep)
        with BuildSketch(Plane.XY.offset(bt)):
            with Locations([(gx, 5.0) for gx in range(-35, 95, 10)]):
                Rectangle(0.5, 136.0)
            with Locations([(25.0, gy) for gy in range(-55, 75, 10)]):
                Rectangle(136.0, 0.5)
        extrude(amount=-0.35, mode=Mode.SUBTRACT)

    return bp.part


def build_servo_stand() -> object:
    """Compact fixed MG90S stand with extended 45-deg self-supporting arches & 50x40 mm grid M3 mounts."""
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

    # 2. Extended 45-deg self-supporting arches along front/back rails (outside MG90S cutout in Y)
    #    Leaves only a ~2 mm apex bridge under top deck instead of a wide 15 mm ceiling
    for ry0, ry1 in ((y0, sy - cut_d * 0.5), (sy + cut_d * 0.5, y1)):
        for xl, xr, xc, d_dir in ((x_l1, -6.0, -13.5, 1.0), (x_r0, -4.0, 3.5, -1.0)):
            arch_w = abs(xr - xl)
            with BuildPart() as arch:
                with BuildSketch(Plane.XY.offset(z_deck - deck_t - 15.0)):
                    with Locations((xl - d_dir * 0.25, (ry0 + ry1) * 0.5)):
                        Rectangle(0.5, ry1 - ry0)
                with BuildSketch(Plane.XY.offset(z_deck - deck_t + 0.5)):
                    with Locations((xc, (ry0 + ry1) * 0.5)):
                        Rectangle(arch_w, ry1 - ry0)
                loft()
            part += arch.part

    # 2b. 45-deg side gussets under MG90S mounting ears (Y in cutout span, outside servo body X)
    #     Eliminates flat underside deck overhang beside the servo body while strengthening the ear deck
    ear_span_y = cut_d + 0.4
    for leg_x, body_edge_x in ((x_l1, bx - cut_w * 0.5), (x_r0, bx + cut_w * 0.5)):
        span = abs(body_edge_x - leg_x)
        xc_side = 0.5 * (leg_x + body_edge_x)
        d_dir = 1.0 if body_edge_x > leg_x else -1.0
        with BuildPart() as side_gusset:
            with BuildSketch(Plane.XY.offset(z_deck - deck_t - span - 0.5)):
                with Locations((leg_x - d_dir * 0.25, sy)):
                    Rectangle(0.5, ear_span_y)
            with BuildSketch(Plane.XY.offset(z_deck - deck_t + 0.5)):
                with Locations((xc_side, sy)):
                    Rectangle(span, ear_span_y)
            loft()
        part += side_gusset.part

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
    part -= _box_at(bx - cut_w * 0.5, bx + cut_w * 0.5, sy - cut_d * 0.5, sy + cut_d * 0.5, zb + 22.0, z_deck + 0.5)
    for ex in (bx - ear_pitch * 0.5, bx + ear_pitch * 0.5):
        part -= _cyl_z(ex, sy, zb + 32.0, z_deck + 0.5, pilot_r)

    return part


def build_wide_striker_arm() -> object:
    """14 mm rigid striker arm (+5.5 mm beaker clearance) with underside Ch2 wire channel & side zip notches."""
    p = PARAMS
    sx, sy = float(p["striker_x"]), float(p["striker_y"])
    ty = float(p["target_center_y"])  # -25.0
    w_arm = float(p["arm_width"])      # 14.0
    z_hub = float(p["arm_hub_bot_z"])  # 59.0
    z_bot = float(p["arm_bot_z"])      # 60.5
    z_top = float(p["arm_top_z"])      # 66.5
    m3_r = float(p["m3_hole_d"]) * 0.5
    half_pitch = float(p["hammer_bolt_pitch"]) * 0.5  # 5.0

    # Hub + solid rectangular beam (extends cleanly to ty - 11.0 = -36.0)
    part = _cyl_z(sx, sy, z_hub, z_top, 7.5)
    part += _box_at(sx - w_arm * 0.5, sx + w_arm * 0.5, ty - 11.0, sy, z_bot, z_top)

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

    # Center spline shaft hole + horn screw pilot holes
    part -= _cyl_z(sx, sy, z_hub - 0.5, z_top + 0.5, 2.6)
    for lr in (9.0, 13.0):
        part -= _cyl_z(sx, sy - lr, z_hub - 0.5, z_top + 0.5, 0.9)

    # Underside Ch2 piezo wire channel (open toward bed when flipped -> 0 overhang!)
    part -= _box_at(sx - 1.8, sx + 1.8, ty, sy - 18.0, z_bot - 0.5, z_bot + 2.4)

    # Open side zip-tie notches (1.5 mm deep x 3.5 mm wide along +/-X edges -> 0 bridge overhang!)
    for zy in (20.0, -2.0):
        part -= _box_at(sx - w_arm * 0.5 - 0.5, sx - w_arm * 0.5 + 1.5, zy - 1.75, zy + 1.75, z_bot - 0.5, z_top + 0.5)
        part -= _box_at(sx + w_arm * 0.5 - 1.5, sx + w_arm * 0.5 + 0.5, zy - 1.75, zy + 1.75, z_bot - 0.5, z_top + 0.5)

    # Symmetric tip M3 through-holes at Y = -20.0, -30.0 (button heads sit on top surface; zero flip-print counterbore bridge)
    for by in (ty + half_pitch, ty - half_pitch):
        part -= _cyl_z(sx, by, z_bot - 0.5, z_top + 0.5, m3_r)

    return part


def build_impact_piezo_hammer() -> object:
    """Ch2 Impact-Force Sensing Piezo Hammer Head (solid-backed Ø31 cup + symmetric 10 mm M3 mount)."""
    p = PARAMS
    sx = float(p["striker_x"])             # 0.0
    ty = float(p["target_center_y"])       # -25.0
    cz = float(p["hammer_piezo_z"])        # 43.0
    z_arm_bot = float(p["arm_bot_z"])      # 60.5
    cup_r = float(p["hammer_cup_r"])       # 15.5 (Ø31.0 mm)
    brass_r = (float(p["piezo_brass_od"]) + 0.5) * 0.5
    x_rear = sx - 6.0                      # -6.0 (flat print bed face!)
    x_spine_end = sx + 1.5                 # +1.5
    x_flare_end = sx + 9.0                 # +9.0 -> dr=6.0 over dx=8.5 = 35.2 deg (< 45 deg!)
    x_front = float(p["hammer_cup_face_x"])  # +11.0 (+1.5 mm bumper -> +12.5)

    m3_r = float(p["m3_hole_d"]) * 0.5
    nut_w, nut_h = float(p["m3_nut_w"]), float(p["m3_nut_h"])
    half_pitch = float(p["hammer_bolt_pitch"]) * 0.5  # 5.0

    z_bridge_bot = z_arm_bot - 7.5         # 53.0
    nut_z0 = z_arm_bot - 5.3               # 55.2

    # 1. Symmetric top mounting block (22 mm long -> Y in [-36, -14], 4.2 mm end wall around both M3 holes)
    with BuildPart() as top_blk:
        with BuildSketch(Plane.XY.offset(z_bridge_bot)):
            with Locations((sx, ty)):
                RectangleRounded(12.0, 22.0, radius=2.0)
        extrude(amount=z_arm_bot - z_bridge_bot)
    part = top_blk.part

    # 2. Neck & spine from flat rear print bed face (x_rear = -6.0)
    with BuildPart() as spine:
        with BuildSketch(Plane.YZ.offset(x_rear)):
            with Locations((ty, cz)):
                Circle(9.5)
        extrude(amount=x_spine_end - x_rear)
    part += spine.part
    part += _box_at(x_rear, x_spine_end, ty - 7.0, ty + 7.0, cz, z_bridge_bot + 1.0)

    # 3. Gentle <= 36-deg flare to Ø31.0 mm protective cup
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

    # 4. Solid-backed Ch2 piezo pocket (1.4 mm flat wall support so ceramic cannot flex & crack)
    part -= _cyl_x(x_front - 1.4, x_front + 0.5, ty, cz, brass_r)

    # Narrow top (+Z) solder/wire relief notch open toward +X (no ceiling bridge!)
    part -= _box_at(x_front - 2.6, x_front + 0.5, ty - 2.5, ty + 2.5, cz + 4.0, cz + cup_r + 1.0)
    part -= _box_at(sx - 1.8, sx + 6.5, ty - 2.2, ty + 2.2, cz + cup_r - 2.0, z_arm_bot + 0.5)

    # 5. Two symmetric vertical M3 holes (Y = -20.0, -30.0) + side-entry nut slots (+Y / -Y)
    for idx, by in enumerate((ty + half_pitch, ty - half_pitch)):
        part -= _cyl_z(sx, by, z_bridge_bot - 0.5, z_arm_bot + 0.5, m3_r)
        y_open = (by - 3.2, ty + 11.5) if idx == 0 else (ty - 11.5, by + 3.2)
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
    """Ø74 mm sensing plate with Ch1 underside piezo pocket, strike-line mark & Ø55/65/70 alignment rings."""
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

    # Top strike-line mark
    part -= _box_at(strike_x - 0.3, strike_x + 0.3, ty - 14.0, ty + 14.0, z1 - 0.4, z1 + 0.2)

    # Top concentric alignment grooves for Ø55 / Ø65 / Ø70 mm targets (0.5 mm wide x 0.35 mm deep)
    with BuildPart() as rings:
        with BuildSketch(Plane.XY.offset(z1)):
            with Locations((tx, ty)):
                for diam in (55.0, 65.0, 70.0):
                    Circle(diam * 0.5 + 0.25)
                    Circle(diam * 0.5 - 0.25, mode=Mode.SUBTRACT)
        extrude(amount=-0.35)
    part -= rings.part

    return part


def build_tolerance_test_coupon() -> object:
    """Fast print-first calibration coupon (96 x 38 x 7.0 mm): MG90S body+horn, 3-step M3+nut, Ø27 piezo."""
    p = PARAMS
    cut_w = float(p["servo_body_w"]) + 0.6     # 23.4
    cut_d = float(p["servo_body_d"]) + 0.6     # 12.8
    ear_pitch = float(p["servo_ear_pitch"])    # 27.5
    pilot_r = float(p["servo_pilot_d"]) * 0.5  # 1.0
    t = 7.0

    with BuildPart() as cp:
        with BuildSketch(Plane.XY):
            RectangleRounded(96.0, 38.0, radius=3.0)
        extrude(amount=t)
    part = cp.part

    # 1. Left: MG90S through-cutout + 2 ear pilot holes (centered at X = -27.5, Y = 0)
    sx_c = -27.5
    part -= _box_at(sx_c - cut_w * 0.5, sx_c + cut_w * 0.5, -cut_d * 0.5, cut_d * 0.5, -0.5, t + 0.5)
    for ex in (sx_c - ear_pitch * 0.5, sx_c + ear_pitch * 0.5):
        part -= _cyl_z(ex, 0.0, -0.5, t + 0.5, pilot_r)

    # 2. Center-top: MG90S single-arm horn test pocket (hub at X = -1.0, Y = +9.0, arm toward +X)
    hx, hy = -1.0, 9.0
    horn_z0 = t - (float(p["servo_horn_t"]) + 0.2)
    horn_len = float(p["servo_horn_len"]) + 0.4
    part -= _cyl_z(hx, hy, horn_z0, t + 0.5, (float(p["servo_horn_hub_d"]) + 0.5) * 0.5)
    with BuildPart() as horn_slot:
        with BuildSketch(Plane.YZ.offset(hx)):
            with Locations((hy, (horn_z0 + t + 0.5) * 0.5)):
                Rectangle(6.0, t + 0.5 - horn_z0)
        with BuildSketch(Plane.YZ.offset(hx + horn_len)):
            with Locations((hy, (horn_z0 + t + 0.5) * 0.5)):
                Rectangle(4.4, t + 0.5 - horn_z0)
        loft()
    part -= horn_slot.part
    part -= _cyl_z(hx + horn_len, hy, horn_z0, t + 0.5, 2.2)
    part -= _cyl_z(hx, hy, -0.5, t + 0.5, 2.6)

    # 3. Center-bottom: 3-step M3 through-holes + underside hex nut pockets
    for mx, d_hole, w_nut in ((-8.0, 3.4, 5.75), (2.0, 3.5, 5.85), (12.0, 3.6, 5.95)):
        part -= _cyl_z(mx, -10.5, -0.5, t + 0.5, d_hole * 0.5)
        with BuildPart() as hex_p:
            with BuildSketch(Plane.XY):
                with Locations((mx, -10.5)):
                    RegularPolygon(radius=w_nut / math.sqrt(3.0), side_count=6)
            extrude(amount=3.0)
        part -= hex_p.part

    # 4. Right: Ø27 mm piezo disc fit pocket (centered at X = +30.0, Y = 0.0) + edge wire notch
    px = 30.0
    part -= _cyl_z(px, 0.0, t - 1.6, t + 0.5, (float(p["piezo_brass_od"]) + 0.5) * 0.5)
    part -= _box_at(px + 11.0, 48.5, -2.5, 2.5, t - 2.2, t + 0.5)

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
    ty = float(p["target_center_y"])
    bx = sx - float(p["servo_shaft_offset_x"])
    z_deck = float(p["stand_deck_z"])
    bw, bd = float(p["servo_body_w"]), float(p["servo_body_d"])
    ew, et = float(p["servo_ear_w"]), float(p["servo_ear_t"])

    mg90s = _box_at(bx - bw * 0.5, bx + bw * 0.5, sy - bd * 0.5, sy + bd * 0.5, z_deck - 20.5, z_deck + 6.5)
    mg90s += _box_at(bx - ew * 0.5, bx + ew * 0.5, sy - bd * 0.5, sy + bd * 0.5, z_deck, z_deck + et)
    mg90s += _cyl_z(sx, sy, z_deck + 6.5, z_deck + 8.0, 5.8)
    mg90s += _cyl_z(sx, sy, z_deck + 8.0, z_deck + 11.5, 2.4)

    tx = float(p["target_center_x"])
    sponges = None
    for ang_deg in (45.0, 135.0, 225.0, 315.0):
        ang = math.radians(ang_deg)
        cx, cy = tx + 30.0 * math.cos(ang), ty + 30.0 * math.sin(ang)
        pad = _box_at(cx - 4.5, cx + 4.5, cy - 4.5, cy + 4.5, zb + 8.0, zb + 13.95)
        sponges = pad if sponges is None else (sponges + pad)

    # Visual M3 button-head bolts (8x on grid base plate, 2x symmetric on arm tip)
    bolts_fixed = None
    for hx, hy in ((-30.0, 30.0), (-30.0, 70.0), (20.0, 30.0), (20.0, 70.0),
                   (10.0, 10.0), (10.0, -60.0), (80.0, 10.0), (80.0, -60.0)):
        shaft = _cyl_z(hx, hy, 1.5, zb + 5.5, 1.4)
        head = _cyl_z(hx, hy, zb + 5.0, zb + 6.8, 2.8)
        b = shaft + head
        bolts_fixed = b if bolts_fixed is None else (bolts_fixed + b)

    z_top = float(p["arm_top_z"])
    half_pitch = float(p["hammer_bolt_pitch"]) * 0.5
    bolts_arm = None
    for by in (ty + half_pitch, ty - half_pitch):
        shaft = _cyl_z(sx, by, z_top - 12.0, z_top, 1.4)
        head = _cyl_z(sx, by, z_top + 0.02, z_top + 1.8, 2.8)
        b = shaft + head
        bolts_arm = b if bolts_arm is None else (bolts_arm + b)

    x_face = float(p["hammer_cup_face_x"])
    return {
        "v_mg90s": mg90s,
        "v_beaker": _cyl_z(tx, ty, float(p["plate_z1"]), float(p["plate_z1"]) + float(p["target_h"]), float(p["target_od"]) * 0.5),
        "v_piezo_ch1": _cyl_z(tx, ty, zb + 11.4, zb + 12.6, float(p["piezo_brass_od"]) * 0.5),
        "v_piezo_ch2": _cyl_x(x_face - 1.3, x_face - 0.1, ty, float(p["hammer_piezo_z"]), float(p["piezo_brass_od"]) * 0.5),
        "v_bumper": _cyl_x(x_face - 0.05, x_face + 1.48, ty, float(p["hammer_piezo_z"]), 6.0),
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

    print("Building Dual-Piezo 2-Way Rev.2 CAD (6 parts + tolerance test coupon, Pre-2020 Friendly)...")
    asm_solids = {
        "00_base_plate": build_base_plate(),
        "01_servo_stand": build_servo_stand(),
        "02_wide_striker_arm": build_wide_striker_arm(),
        "03_impact_piezo_hammer": build_impact_piezo_hammer(),
        "04_piezo_stage_base": build_piezo_stage_base(),
        "05_piezo_sensing_plate": build_piezo_sensing_plate(),
    }
    coupon_solid = build_tolerance_test_coupon()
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

    all_export_solids = dict(asm_solids)
    all_export_solids["06_tolerance_test_coupon_PRINT_FIRST"] = coupon_solid

    print_solids = {pid: to_print_pose(pid, s) for pid, s in all_export_solids.items()}
    for pid, s in all_export_solids.items():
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
                f"  {pid:38s} | {ext[0]:5.1f} x {ext[1]:5.1f} x {ext[2]:4.1f} mm | "
                f"{vol_cm3:5.2f} cm3 | {wt_g:5.1f} g | wt={ok_wt} single={ok_single} bed145={ok_bed}"
            )
            if not (ok_wt and ok_single and ok_bed):
                raise RuntimeError(f"Quality gate failed for {pid}")

            if pid in asm_solids:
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

    print("\n=== 2. Unfiltered All-Pairs Static Assembly Interference Check ===")
    static_objs = dict(asm_manifolds)
    static_objs.update(virt_manifolds)
    skeys = list(static_objs.keys())
    max_static = 0.0
    for i in range(len(skeys)):
        for j in range(i + 1, len(skeys)):
            v = inter_vol(static_objs[skeys[i]], static_objs[skeys[j]])
            max_static = max(max_static, v)
            if v > 1e-3:
                raise RuntimeError(f"Static interference: {skeys[i]} <-> {skeys[j]} = {v:.4f} mm3")
    print(f"  All {len(skeys)*(len(skeys)-1)//2} pairs passed (max overlap = {max_static:.5f} mm3)")

    print("\n=== 3. Dynamic Striker Swing (-45..0 deg) Check ===")
    stk_pivot = (float(PARAMS["striker_x"]), float(PARAMS["striker_y"]), 0.0)
    moving = ("02_wide_striker_arm", "03_impact_piezo_hammer", "v_piezo_ch2", "v_bumper", "v_m3_bolts_arm")
    fixed_env = {k: v for k, v in static_objs.items() if k not in moving}

    max_dyn = 0.0
    for theta in np.linspace(-45.0, 0.0, 32):
        for mk in moving:
            src_m = asm_meshes[mk] if mk in asm_meshes else virt_meshes[mk]
            mm = to_manifold(xform_mesh(src_m, rot_deg=float(theta), pivot=stk_pivot))
            for fk, fm in fixed_env.items():
                v = inter_vol(mm, fm)
                max_dyn = max(max_dyn, v)
                if v > 1e-3:
                    raise RuntimeError(f"Collision at theta={theta:.2f} deg: {mk} <-> {fk} = {v:.4f} mm3")

    print(f"  Full swing (-45..0 deg) sweep passed (max overlap = {max_dyn:.5f} mm3)")

    chassis_wt = sum(p["pla_weight_g"] for p in parts_summary if not p["part_id"].startswith("06_"))
    coupon_wt = sum(p["pla_weight_g"] for p in parts_summary if p["part_id"].startswith("06_"))
    print(f"\nDual-Piezo 6-Part Chassis PLA Weight: {chassis_wt:.1f} g (+ Coupon {coupon_wt:.1f} g)")

    report = {
        "revision": "Rev.2",
        "params": PARAMS,
        "parts": parts_summary,
        "chassis_weight_g": round(chassis_wt, 2),
        "coupon_weight_g": round(coupon_wt, 2),
        "total_weight_g": round(chassis_wt, 2),
        "max_static_interference_mm3": round(max_static, 5),
        "max_dynamic_interference_mm3": round(max_dyn, 5),
    }
    (PREVIEW_DIR / "dual_piezo_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
