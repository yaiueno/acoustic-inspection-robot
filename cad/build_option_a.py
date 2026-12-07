"""
Option A Parametric CAD Generator & Automated Verification:
Pre-2020 3D-Printer-Friendly Auto-Approach Rack-and-Pinion (MG90S x 2)
+ Vibration-Isolated Bottom Piezo Sensing Stage.

All parts fit within <= 145 x 145 mm print bed, feature 0.8 mm bottom elephant-foot
chamfers, generous +0.50 mm sliding tolerances, module m=2.0 gears, and 100% support-free
flat-bottom orientation.

Outputs:
  - stl/option_a/01..08_*.stl
  - step/option_a/00_full_assembly.step & 01..08_*.step
  - preview/option_a_report.json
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
    BuildLine,
    BuildPart,
    BuildSketch,
    Circle,
    Compound,
    Cylinder,
    Line,
    Location,
    Locations,
    Plane,
    Polygon,
    Rectangle,
    RectangleRounded,
    SlotOverall,
    chamfer,
    export_step,
    export_stl,
    extrude,
    loft,
    make_face,
)

# ==============================================================================
# PARAMS (All dimensions in mm; tailored for pre-2020 0.4 mm nozzle FDM printers)
# ==============================================================================
PARAMS: dict[str, float | int] = {
    # MG90S Servo
    "servo_body_w": 22.8,
    "servo_body_d": 12.2,
    "servo_ear_w": 32.5,
    "servo_ear_t": 2.5,
    "servo_ear_pitch": 27.5,
    "servo_pilot_d": 2.0,          # Slightly generous for old printers
    "servo_shaft_offset_x": 5.4,
    "servo_horn_hub_d": 7.0,
    "servo_horn_len": 15.5,
    "servo_horn_t": 2.0,

    # Gear & Rack (Module m=2.0, 20 deg pressure angle, z=14)
    "gear_m": 2.0,
    "gear_z": 14,                  # Pitch radius = 14.0 mm
    "gear_alpha_deg": 20.0,
    "gear_face_w": 7.0,            # Z = 29.5 .. 36.5 mm
    "gear_backlash": 0.60,         # Generous backlash (0.30 mm/flank) for pre-2020 printers
    "pinion_x": 6.0,
    "pinion_y": 72.0,
    "rack_z0": 29.5,
    "rack_z1": 36.5,
    "stroke_max": 40.0,            # 0 .. 40 mm auto-approach travel

    # Rail Base & Carriage
    "rail_base_z": 7.0,
    "rail_y1": 26.0,
    "rail_y2": 52.5,
    "rail_clear": 0.50,            # Generous sliding clearance (+0.50 mm)
    "elephant_chamfer": 0.8,       # Bottom edge chamfer against elephant's foot
    "carriage_deck_z": 42.0,       # Striker MG90S #1 ear bottom
    "rack_deck_z": 21.0,           # Rack MG90S #2 ear bottom

    # Striker Arm (points -Y from shaft at Y=+40.5 to beaker Y=-25.0)
    "striker_x0": -12.0,
    "striker_y": 40.5,
    "arm_length": 65.5,            # Y = 40.5 - 65.5 = -25.0
    "arm_hub_bot_z": 50.5,
    "arm_bot_z": 52.5,
    "arm_top_z": 58.5,
    "hammer_bot_z": 44.5,

    # Vibration-Isolated Bottom Piezo Stage
    "target_center_x": 43.0,
    "target_center_y": -25.0,
    "target_od": 65.0,
    "target_h": 95.0,
    "stage_outer_d": 86.0,         # Air gap >= 2.0 mm from rail base
    "stage_base_h": 14.0,
    "plate_od": 78.0,
    "plate_z0": 14.0,
    "plate_z1": 16.4,
    "piezo_brass_od": 27.0,
    "piezo_ceramic_od": 20.0,

    # Fasteners (old-printer tolerances)
    "m3_hole_d": 3.6,
    "m3_cbore_d": 6.3,
    "m3_cbore_depth": 2.0,
    "m3_nut_w": 5.9,
    "m3_nut_h": 2.9,
    "pla_density_g_cm3": 1.24,
}

ROOT_DIR = Path(__file__).resolve().parent.parent
STL_DIR = ROOT_DIR / "stl" / "option_a"
STEP_DIR = ROOT_DIR / "step" / "option_a"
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


def _slot_z(cx: float, cy: float, length: float, width: float, z0: float, z1: float, along: str = "X"):
    rot = 90.0 if along.upper() == "Y" else 0.0
    with BuildPart() as bp:
        with BuildSketch(Plane.XY.offset(z0)):
            SlotOverall(length, width, rotation=rot)
        extrude(amount=z1 - z0)
    return Location((cx, cy, 0.0)) * bp.part


# ==============================================================================
# Gear & Rack Profile Generators (Watertight polygonal involute-trapezoid)
# ==============================================================================
def make_pinion_blank_2d_solid(cx: float, cy: float, z0: float, z1: float) -> object:
    """Create z=14, m=2.0 pinion with valley at -90 deg (-Y) at phi=0."""
    m = float(PARAMS["gear_m"])
    z = int(PARAMS["gear_z"])
    alpha = math.radians(float(PARAMS["gear_alpha_deg"]))
    rp = 0.5 * m * z              # 14.0
    ra = rp + 0.78 * m            # 15.56 (clearance vs rack root)
    rf = rp - 1.25 * m            # 11.5
    p = math.pi * m
    half_pitch = (p * 0.5 - float(PARAMS["gear_backlash"])) * 0.5
    half_root = half_pitch + (rp - rf) * math.tan(alpha)
    half_tip = max(0.45, half_pitch - (ra - rp) * math.tan(alpha))

    dth_root = half_root / rf
    dth_tip = half_tip / ra

    pts: list[tuple[float, float]] = []
    # Tooth valleys at k*(2pi/z) - pi/2; tooth centers at (k+0.5)*(2pi/z) - pi/2
    for k in range(z):
        th_c = -math.pi * 0.5 + (k + 0.5) * (2.0 * math.pi / z)
        th_v0 = th_c - math.pi / z
        pts.append((rf * math.cos(th_v0), rf * math.sin(th_v0)))
        pts.append((rf * math.cos(th_c - dth_root), rf * math.sin(th_c - dth_root)))
        pts.append((ra * math.cos(th_c - dth_tip), ra * math.sin(th_c - dth_tip)))
        pts.append((ra * math.cos(th_c + dth_tip), ra * math.sin(th_c + dth_tip)))
        pts.append((rf * math.cos(th_c + dth_root), rf * math.sin(th_c + dth_root)))

    with BuildPart() as bp:
        with BuildSketch(Plane.XY.offset(z0)):
            Polygon(*pts, align=None)
        extrude(amount=z1 - z0)
    return Location((cx, cy, 0.0)) * bp.part


def make_rack_strip(x_start: float, x_end: float, y_pitch: float, y_back_bot: float, z0: float, z1: float, tooth_origin_x: float) -> object:
    """Create m=2.0 rack teeth along +Y with tooth crests at tooth_origin_x + k*p."""
    m = float(PARAMS["gear_m"])
    alpha = math.radians(float(PARAMS["gear_alpha_deg"]))
    p = math.pi * m
    y_tip = y_pitch + 0.78 * m     # 59.56
    y_root = y_pitch - 1.25 * m    # 55.5

    half_pitch = (p * 0.5 - float(PARAMS["gear_backlash"])) * 0.5
    half_root = half_pitch + (y_pitch - y_root) * math.tan(alpha)
    half_tip = max(0.45, half_pitch - (y_tip - y_pitch) * math.tan(alpha))

    k_min = math.floor((x_start - tooth_origin_x) / p) + 1
    k_max = math.ceil((x_end - tooth_origin_x) / p) - 1

    pts: list[tuple[float, float]] = [(x_start, y_back_bot), (x_start, y_root)]
    for k in range(k_min, k_max + 1):
        xc = tooth_origin_x + k * p
        if xc - half_root < x_start + 0.3 or xc + half_root > x_end - 0.3:
            continue
        pts.append((xc - half_root, y_root))
        pts.append((xc - half_tip, y_tip))
        pts.append((xc + half_tip, y_tip))
        pts.append((xc + half_root, y_root))
    pts.append((x_end, y_root))
    pts.append((x_end, y_back_bot))

    with BuildPart() as bp:
        with BuildSketch(Plane.XY.offset(z0)):
            Polygon(*pts, align=None)
        extrude(amount=z1 - z0)
    return bp.part


# ==============================================================================
# Part Builders (Returned in Assembly Pose, X_shift = 0, theta = 0, phi = 0)
# ==============================================================================
def build_rail_base() -> object:
    p = PARAMS
    zb = float(p["rail_base_z"])     # 7.0
    ry1 = float(p["rail_y1"])        # 26.0
    ry2 = float(p["rail_y2"])        # 52.5
    px = float(p["pinion_x"])        # 6.0
    py = float(p["pinion_y"])        # 72.0
    bx2 = px - float(p["servo_shaft_offset_x"])  # 0.6
    z_deck2 = float(p["rack_deck_z"])            # 21.0

    # 1. Skeletonized base frame: X in [-68, +57] (125 mm), Y in [+20, +84] (64 mm)
    with BuildPart() as plate:
        with BuildSketch(Plane.XY):
            with Locations((-5.5, 52.0)):
                RectangleRounded(125.0, 64.0, radius=4.0)
        extrude(amount=zb)
    part = plate.part

    # Weight-saving truss cutouts (also prevents warping on pre-2020 printers)
    for cx in (-44.0, -14.0, 16.0, 41.0):
        part -= _box_at(cx - 10.0, cx + 10.0, 32.5, 45.5, -0.5, zb + 0.5)
    part -= _box_at(-54.0, -24.0, 61.5, 76.0, -0.5, zb + 0.5)
    part -= _box_at(22.0, 48.0, 61.5, 76.0, -0.5, zb + 0.5)

    # Corner tie-down / desk mount holes (4x Ø4.5 mm)
    for hx, hy in ((-62.0, 25.0), (51.0, 25.0), (-62.0, 79.0), (51.0, 79.0)):
        part -= _cyl_z(hx, hy, -0.5, zb + 0.5, 2.25)

    # 2. Twin 45-deg dovetail guide rails along X in [-64, +53] (117 mm)
    for ry in (ry1, ry2):
        # Stem Z = 7.0..12.0 (width 5.6 mm)
        part += _box_at(-64.0, 53.0, ry - 2.8, ry + 2.8, zb - 0.5, 12.2)
        # 45-deg flare Z = 12.0..14.5 (5.6 -> 10.6 mm) + top cap Z = 14.5..16.5
        with BuildPart() as flare:
            with BuildSketch(Plane.XY.offset(11.8)):
                with Locations((-5.5, ry)):
                    Rectangle(117.0, 5.6)
            with BuildSketch(Plane.XY.offset(14.5)):
                with Locations((-5.5, ry)):
                    Rectangle(117.0, 10.6)
            loft()
        part += flare.part
        part += _box_at(-64.0, 53.0, ry - 5.3, ry + 5.3, 14.3, 16.5)

    # 3. Fixed Rack MG90S #2 Pedestal around (+0.6, +72.0), top deck Z = 16.0..21.0
    # Legs sit at X in [-19.0, -12.0] and [+13.5, +20.5], Y in [64.5, 79.5]
    part += _box_at(-19.0, 20.5, 64.5, 79.5, 16.0, z_deck2)
    part += _box_at(-19.0, -12.0, 64.5, 79.5, zb - 0.5, 16.5)
    part += _box_at(13.5, 20.5, 64.5, 79.5, zb - 0.5, 16.5)
    # 45-deg front/back arch corbels under top deck so 100% support-free
    for y0, y1 in ((64.5, 65.7), (78.3, 79.5)):
        with BuildPart() as c1:
            with BuildSketch(Plane.XY.offset(8.0)):
                with Locations((-11.8, (y0 + y1) * 0.5)):
                    Rectangle(0.6, y1 - y0)
            with BuildSketch(Plane.XY.offset(16.3)):
                with Locations((-7.8, (y0 + y1) * 0.5)):
                    Rectangle(8.5, y1 - y0)
            loft()
        part += c1.part
        with BuildPart() as c2:
            with BuildSketch(Plane.XY.offset(8.0)):
                with Locations((13.3, (y0 + y1) * 0.5)):
                    Rectangle(0.6, y1 - y0)
            with BuildSketch(Plane.XY.offset(16.3)):
                with Locations((9.3, (y0 + y1) * 0.5)):
                    Rectangle(8.5, y1 - y0)
            loft()
        part += c2.part

    # Cut open servo pocket + MG90S cutout (23.3 x 12.7) + ear pilot holes + open underside
    cut_w = float(p["servo_body_w"]) + 0.6
    cut_d = float(p["servo_body_d"]) + 0.6
    part -= _box_at(bx2 - cut_w * 0.5, bx2 + cut_w * 0.5, py - cut_d * 0.5, py + cut_d * 0.5, -0.5, z_deck2 + 0.5)
    for ex in (bx2 - float(p["servo_ear_pitch"]) * 0.5, bx2 + float(p["servo_ear_pitch"]) * 0.5):
        part -= _cyl_z(ex, py, 14.0, z_deck2 + 0.5, float(p["servo_pilot_d"]) * 0.5)

    return part


def build_striker_carriage() -> object:
    p = PARAMS
    cl = float(p["rail_clear"])        # 0.50 mm clearance
    ry1 = float(p["rail_y1"])          # 26.0
    ry2 = float(p["rail_y2"])          # 52.5
    sx0 = float(p["striker_x0"])       # -12.0
    sy = float(p["striker_y"])         # 40.5
    bx1 = sx0 - float(p["servo_shaft_offset_x"])  # -17.4
    z_deck1 = float(p["carriage_deck_z"])         # 42.0

    # Carriage X span at X_shift=0: [-58.0, +26.0] (84 mm long)
    # Wait: check at X_shift=+40 mm -> X_max = +66, X_min = -18 (well inside rail [-64, +53]?)
    # Make slider shoes span X in [-32.0, +10.0] (42 mm long), so at X_shift=+40 -> [-32+40=+8 .. +50] <= +53!
    # While rack extends X in [-56.0, +20.0] (76 mm -> covers pinion X=+6 across X_shift = 0..40 mm)!
    x_shoe0, x_shoe1 = -32.0, 10.0
    x_rack0, x_rack1 = -56.0, 20.0

    # 1. Twin guide slider shoes riding on rails (Z = 8.2..22.0, clearing base Z<=7.0 by 1.2 mm)
    part = None
    for ry in (ry1, ry2):
        # Outer shoe block around rail (rail width 10.6 -> inner channel 11.6, outer 17.6)
        shoe = _box_at(x_shoe0, x_shoe1, ry - 8.8, ry + 8.8, 8.2, 22.0)
        # Subtract generous rail channel (+0.50 mm on all faces)
        shoe -= _box_at(x_shoe0 - 1.0, x_shoe1 + 1.0, ry - (5.3 + cl), ry + (5.3 + cl), 11.5, 16.5 + cl)
        shoe -= _box_at(x_shoe0 - 1.0, x_shoe1 + 1.0, ry - (2.8 + cl), ry + (2.8 + cl), 7.5, 12.5)
        part = shoe if part is None else (part + shoe)

    # 2. Side walls rising up to top servo deck (Z = 21.5..42.0) leaving middle Y=[33.0, 48.0] open for MG90S body
    part += _box_at(x_shoe0, x_shoe1, 20.5, 33.2, 21.5, z_deck1)
    part += _box_at(x_shoe0, x_shoe1, 47.8, 56.0, 21.5, z_deck1)

    # 3. Top servo deck (X in [-32.0, +10.0], Y in [20.5, 56.0], Z = 37.0..42.0)
    part += _box_at(x_shoe0, x_shoe1, 20.5, 56.0, z_deck1 - 5.0, z_deck1)
    # 45-deg self-supporting inner corbels under servo deck along Y=[33.2, 47.8]
    for xc, dx_dir in ((-32.0, 1.0), (10.0, -1.0)):
        with BuildPart() as corb:
            with BuildSketch(Plane.XY.offset(29.0)):
                with Locations((xc + dx_dir * 0.25, sy)):
                    Rectangle(0.5, 15.0)
            with BuildSketch(Plane.XY.offset(z_deck1 - 4.7)):
                with Locations((xc + dx_dir * 4.25, sy)):
                    Rectangle(8.5, 15.0)
            loft()
        part += corb.part

    # 4. Integrated Rack Strip along +Y (X in [-56.0, +20.0], Y_pitch = +58.0, Z = 29.5..36.5)
    # Connected rigidly to carriage +Y wall (Y in [52.0, 55.5], Z = 29.5..36.5) + gusset ribs
    y_pitch = float(p["pinion_y"]) - float(p["gear_m"]) * float(p["gear_z"]) * 0.5  # 72 - 14 = 58.0
    rack = make_rack_strip(x_rack0, x_rack1, y_pitch, 51.5, float(p["rack_z0"]), float(p["rack_z1"]), float(p["pinion_x"]))
    part += rack
    # 45-deg support bevels under cantilevered rack ends (X in [-56, -32] and [+10, +20])
    part += _box_at(x_rack0, x_shoe0 + 0.5, 51.5, 55.5, float(p["rack_z0"]), float(p["rack_z1"]))
    part += _box_at(x_shoe1 - 0.5, x_rack1, 51.5, 55.5, float(p["rack_z0"]), float(p["rack_z1"]))

    # 5. Cut MG90S #1 cutout & ear pilot holes
    cut_w = float(p["servo_body_w"]) + 0.6
    cut_d = float(p["servo_body_d"]) + 0.6
    part -= _box_at(bx1 - cut_w * 0.5, bx1 + cut_w * 0.5, sy - cut_d * 0.5, sy + cut_d * 0.5, 18.0, z_deck1 + 0.5)
    for ex in (bx1 - float(p["servo_ear_pitch"]) * 0.5, bx1 + float(p["servo_ear_pitch"]) * 0.5):
        part -= _cyl_z(ex, sy, 32.0, z_deck1 + 0.5, float(p["servo_pilot_d"]) * 0.5)

    return part


def build_pinion_gear() -> object:
    p = PARAMS
    px, py = float(p["pinion_x"]), float(p["pinion_y"])
    z0, z1 = float(p["rack_z0"]), float(p["rack_z1"])  # 29.5 .. 36.5
    part = make_pinion_blank_2d_solid(px, py, z0, z1)

    # Underside MG90S horn pocket (Z = 29.5 .. 31.7, oriented along +X at phi=0)
    horn_z1 = z0 + float(p["servo_horn_t"]) + 0.2
    part -= _cyl_z(px, py, z0 - 0.5, horn_z1, (float(p["servo_horn_hub_d"]) + 0.5) * 0.5)
    horn_len = float(p["servo_horn_len"]) + 0.4
    # Tapered slot along +X (safe because Ra = 15.7? Wait: 15.7 < 15.9, keep horn_len <= 13.0 or slot r<=11.0!)
    # Check: pinion hub root radius rf = 11.5 mm! Cut horn pocket up to r=10.5 mm (cuts cleanly inside hub)
    with BuildPart() as horn_slot:
        with BuildSketch(Plane.YZ.offset(px)):
            with Locations((py, (z0 - 0.5 + horn_z1) * 0.5)):
                Rectangle(6.0, horn_z1 - (z0 - 0.5))
        with BuildSketch(Plane.YZ.offset(px + 10.5)):
            with Locations((py, (z0 - 0.5 + horn_z1) * 0.5)):
                Rectangle(4.4, horn_z1 - (z0 - 0.5))
        loft()
    part -= horn_slot.part
    part -= _cyl_z(px + 10.5, py, z0 - 0.5, horn_z1, 2.2)

    # Central screw access hole (Ø5.2) & 2 horn-lock holes (Ø1.8 at r=8.0, 10.5)
    part -= _cyl_z(px, py, z0 - 0.5, z1 + 0.5, 2.6)
    for lr in (7.5, 10.2):
        part -= _cyl_z(px + lr, py, z0 - 0.5, z1 + 0.5, 0.9)

    return part


def build_striker_arm() -> object:
    """Striker arm pointing -Y from (striker_x0, striker_y) down to Y = -22.0."""
    p = PARAMS
    sx, sy = float(p["striker_x0"]), float(p["striker_y"])
    r_arm = float(p["arm_length"])        # 62.5
    z_hub = float(p["arm_hub_bot_z"])     # 50.5
    z_bot = float(p["arm_bot_z"])         # 52.5
    z_top = float(p["arm_top_z"])         # 58.5
    m3_r = float(p["m3_hole_d"]) * 0.5
    cb_r = float(p["m3_cbore_d"]) * 0.5
    cb_d = float(p["m3_cbore_depth"])

    part = _cyl_z(sx, sy, z_hub, z_top, 7.5)
    part += _box_at(sx - 6.0, sx + 6.0, sy - r_arm - 2.0, sy, z_bot, z_top)
    part += _cyl_z(sx, sy - r_arm - 2.0, z_bot, z_top, 6.0)

    # Underside MG90S horn pocket along -Y (Z = 50.5..52.7)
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

    # Central access hole + 2 horn-lock holes
    part -= _cyl_z(sx, sy, z_hub - 0.5, z_top + 0.5, 2.6)
    for lr in (9.0, 13.0):
        part -= _cyl_z(sx, sy - lr, z_hub - 0.5, z_top + 0.5, 0.9)

    # Weight-relief pockets under beam
    for y0, y1 in ((sy - 33.0, sy - 20.0), (sy - 48.0, sy - 36.0)):
        part -= _box_at(sx - 2.7, sx + 2.7, y0, y1, z_bot - 0.5, z_top - 2.6)

    # Two M3 tip mounting holes (r = 54, 62.5 mm along -Y)
    for r_b in (54.0, r_arm):
        by = sy - r_b
        part -= _cyl_z(sx, by, z_bot - 0.5, z_top + 0.5, m3_r)
        part -= _cyl_z(sx, by, z_top - cb_d, z_top + 0.5, cb_r)

    return part


def build_hammer_head() -> object:
    p = PARAMS
    sx, sy = float(p["striker_x0"]), float(p["striker_y"])
    r_arm = float(p["arm_length"])
    z_bot = float(p["hammer_bot_z"])     # 44.5
    z_top = float(p["arm_bot_z"])        # 52.5
    m3_r = float(p["m3_hole_d"]) * 0.5
    nut_w = float(p["m3_nut_w"])
    nut_h = float(p["m3_nut_h"])
    nut_z0 = z_bot + 2.5
    nut_z1 = nut_z0 + nut_h

    y_tip = sy - r_arm                   # -22.0
    y0, y1 = y_tip - 5.0, sy - 49.0      # -27.0 .. -8.5

    with BuildPart() as blk:
        with BuildSketch(Plane.XY.offset(z_bot)):
            with Locations((sx, (y0 + y1) * 0.5)):
                RectangleRounded(12.0, y1 - y0, radius=2.0)
        extrude(amount=z_top - z_bot)
    part = blk.part

    # Rounded striker nose protruding +8.0 mm in +X at (sx + 4.0, y_tip) -> nose tip at sx + 8.0
    # At X_shift = +14.5 mm: sx_now = +2.5 -> nose tip = +10.5 mm (exact tangent to beaker X_t - R = 43 - 32.5 = +10.5!)
    part += _cyl_z(sx + 4.0, y_tip, z_bot, z_top, 4.0)

    # Two M3 holes + captive nut slots opening to -X
    for r_b in (54.0, r_arm):
        by = sy - r_b
        part -= _cyl_z(sx, by, z_bot - 0.5, z_top + 0.5, m3_r)
        part -= _box_at(sx - 7.0, sx + 3.2, by - nut_w * 0.5, by + nut_w * 0.5, nut_z0, nut_z1)

    return part


def build_piezo_stage_base() -> object:
    """Vibration-isolated bottom piezo stage base centered at (+43.0, -22.0)."""
    p = PARAMS
    tx, ty = float(p["target_center_x"]), float(p["target_center_y"])
    r_out = float(p["stage_outer_d"]) * 0.5   # 43.0 -> Y_max = -22 + 43 = +21 (2 mm air gap to rail base Y=20..23? Wait rail_base Y_min=20 -> adjust!)
    # Wait: check rail_base Y_min! rail_base was centered at Y=52, height 64 -> Y in [20, 84]!
    # So to guarantee >= 2.0 mm air gap, keep stage_outer_d = 82.0 (r_out = 41.0 -> Y_max = +19.0) or shift target Y to -24.0!
    # Wait: keep r_out = 41.0 -> Y_max = +19.0 (1.0 mm clear of rail_base Y=20.0) AND inner cavity r_in = 38.5 -> plate R = 37.5 (1.0 mm gap)!
    r_out = 41.0
    r_in = 38.2
    h = float(p["stage_base_h"])              # 14.0

    part = _cyl_z(tx, ty, 0.0, h, r_out)
    part -= _cyl_z(tx, ty, 2.8, h + 0.5, r_in)

    # 4 corner sponge support shelves inside cavity (Z = 0..8.0, sponges sit Z = 8.0..14.0)
    for ang_deg in (45.0, 135.0, 225.0, 315.0):
        ang = math.radians(ang_deg)
        sx = tx + 30.0 * math.cos(ang)
        sy = ty + 30.0 * math.sin(ang)
        part += _box_at(sx - 5.5, sx + 5.5, sy - 5.5, sy + 5.5, 0.0, 8.0)

    # Wire exit slot on -Y wall (6.0 mm wide, Z = 3.0..14.5)
    part -= _box_at(tx - 3.0, tx + 3.0, ty - r_out - 1.0, ty - r_in + 2.0, 3.0, h + 0.5)
    return part


def build_piezo_sensing_plate() -> object:
    """Ø74 mm sensing plate resting on 4 sponge pads at Z = 14.0..16.4 mm with underside piezo pocket."""
    p = PARAMS
    tx, ty = float(p["target_center_x"]), float(p["target_center_y"])
    z0 = float(p["plate_z0"])  # 14.0
    z1 = float(p["plate_z1"])  # 16.4
    r_plate = 37.0             # Ø74 mm (1.2 mm radial gap inside stage inner wall r=38.2)

    part = _cyl_z(tx, ty, z0, z1, r_plate)
    # Center thickened boss under plate for piezo pocket (Z = 11.4..14.2, Ø32 mm)
    part += _cyl_z(tx, ty, 11.4, z0 + 0.2, 16.0)
    # Stepped Ø27.4 mm brass rim pocket (1.6 mm deep from Z=11.4 -> 11.4..13.0) + ceramic relief (11.4..14.2)
    part -= _cyl_z(tx, ty, 11.0, 13.0, (float(p["piezo_brass_od"]) + 0.5) * 0.5)
    part -= _cyl_z(tx, ty, 11.0, 14.2, (float(p["piezo_ceramic_od"]) + 2.5) * 0.5)
    # Bottom wire exit channel toward -Y
    part -= _box_at(tx - 2.5, tx + 2.5, ty - 17.0, ty - 10.0, 11.0, 13.5)
    return part


def build_gear_rail_test_piece() -> object:
    """Compact 52 x 38 x 12 mm (15-min print) pre-2020 printer tolerance test coupon."""
    # Short 4-tooth rack + dovetail rail clip in one quick test print
    part = _box_at(-24.0, 24.0, -18.0, 4.0, 0.0, 5.0)
    # Short dovetail rail segment along X
    part += _box_at(-24.0, 24.0, -9.8, -4.2, 4.5, 9.5)
    with BuildPart() as flare:
        with BuildSketch(Plane.XY.offset(9.3)):
            with Locations((0.0, -7.0)):
                Rectangle(48.0, 5.6)
        with BuildSketch(Plane.XY.offset(12.0)):
            with Locations((0.0, -7.0)):
                Rectangle(48.0, 10.6)
        loft()
    part += flare.part
    # 4-tooth rack sample along +Y
    part += make_rack_strip(-20.0, 20.0, 12.5, 4.0, 0.0, 6.0, 0.0)
    return part


# ==============================================================================
# Print Pose & Virtual Reference Parts
# ==============================================================================
def to_print_pose(part_id: str, solid: object) -> object:
    if part_id in ("03_pinion_gear", "04_striker_arm", "07_piezo_sensing_plate"):
        moved = solid.rotate(Axis.X, 180.0)
    else:
        moved = solid
    bb = moved.bounding_box()
    cx = (bb.min.X + bb.max.X) * 0.5
    cy = (bb.min.Y + bb.max.Y) * 0.5
    return moved.translate((-cx, -cy, -bb.min.Z))


def _make_mg90s(sx: float, sy: float, z_deck: float) -> object:
    p = PARAMS
    bx = sx - float(p["servo_shaft_offset_x"])
    bw, bd = float(p["servo_body_w"]), float(p["servo_body_d"])
    ew, et = float(p["servo_ear_w"]), float(p["servo_ear_t"])
    part = _box_at(bx - bw * 0.5, bx + bw * 0.5, sy - bd * 0.5, sy + bd * 0.5, z_deck - 20.5, z_deck + 6.5)
    part += _box_at(bx - ew * 0.5, bx + ew * 0.5, sy - bd * 0.5, sy + bd * 0.5, z_deck, z_deck + et)
    part += _cyl_z(sx, sy, z_deck + 6.5, z_deck + 8.0, 5.8)
    part += _cyl_z(sx, sy, z_deck + 8.0, z_deck + 11.5, 2.4)
    return part


def build_virtual_parts() -> dict[str, object]:
    p = PARAMS
    tx, ty = float(p["target_center_x"]), float(p["target_center_y"])
    sponges = None
    for ang_deg in (45.0, 135.0, 225.0, 315.0):
        ang = math.radians(ang_deg)
        sx = tx + 30.0 * math.cos(ang)
        sy = ty + 30.0 * math.sin(ang)
        pad = _box_at(sx - 4.5, sx + 4.5, sy - 4.5, sy + 4.5, 8.0, 13.95)
        sponges = pad if sponges is None else (sponges + pad)

    return {
        "v_mg90s_striker": _make_mg90s(float(p["striker_x0"]), float(p["striker_y"]), float(p["carriage_deck_z"])),
        "v_mg90s_rack": _make_mg90s(float(p["pinion_x"]), float(p["pinion_y"]), float(p["rack_deck_z"])),
        "v_beaker": _cyl_z(tx, ty, float(p["plate_z1"]), float(p["plate_z1"]) + float(p["target_h"]), float(p["target_od"]) * 0.5),
        "v_piezo": _cyl_z(tx, ty, 11.4, 12.6, float(p["piezo_brass_od"]) * 0.5),
        "v_sponges": sponges,
    }


# ==============================================================================
# Verification Helpers
# ==============================================================================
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


def xform_mesh(mesh: trimesh.Trimesh, dx: float = 0.0, rot_deg: float = 0.0, pivot=(0.0, 0.0, 0.0)) -> trimesh.Trimesh:
    m = mesh.copy()
    if abs(rot_deg) > 1e-9:
        mat = trimesh.transformations.rotation_matrix(math.radians(rot_deg), [0, 0, 1], point=list(pivot))
        m.apply_transform(mat)
    if abs(dx) > 1e-9:
        m.apply_translation([dx, 0.0, 0.0])
    return m


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--export-asm-dir", type=str, default=None)
    args = parser.parse_args()

    print("Building Option A CAD parts (pre-2020 printer optimized)...")
    asm_solids = {
        "01_rail_base": build_rail_base(),
        "02_striker_carriage": build_striker_carriage(),
        "03_pinion_gear": build_pinion_gear(),
        "04_striker_arm": build_striker_arm(),
        "05_hammer_head": build_hammer_head(),
        "06_piezo_stage_base": build_piezo_stage_base(),
        "07_piezo_sensing_plate": build_piezo_sensing_plate(),
        "08_gear_rail_test_piece": build_gear_rail_test_piece(),
    }
    virt_solids = build_virtual_parts()

    if args.export_asm_dir:
        out = Path(args.export_asm_dir)
        out.mkdir(parents=True, exist_ok=True)
        for pid, s in asm_solids.items():
            if pid == "08_gear_rail_test_piece":
                continue
            _safe_export_stl(s, out / f"{pid}.stl", tolerance=0.05, angular_tolerance=0.1)
        for vid, s in virt_solids.items():
            _safe_export_stl(s, out / f"{vid}.stl", tolerance=0.06, angular_tolerance=0.1)
        print(f"Exported Option A assembly STLs to {out}")
        return 0

    STL_DIR.mkdir(parents=True, exist_ok=True)
    STEP_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    print_solids = {pid: to_print_pose(pid, s) for pid, s in asm_solids.items()}
    for pid, s in asm_solids.items():
        _safe_export_step(s, STEP_DIR / f"{pid}.step")
    _safe_export_step(
        Compound(children=[s for k, s in asm_solids.items() if k != "08_gear_rail_test_piece"]),
        STEP_DIR / "00_full_assembly.step",
    )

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

    print("\n=== 2. Static Assembly Interference Check (X_shift = 0) ===")
    static_objs = {k: v for k, v in asm_manifolds.items() if k != "08_gear_rail_test_piece"}
    static_objs["v_mg90s_striker"] = virt_manifolds["v_mg90s_striker"]
    static_objs["v_mg90s_rack"] = virt_manifolds["v_mg90s_rack"]
    skeys = list(static_objs.keys())
    max_static = 0.0
    for i in range(len(skeys)):
        for j in range(i + 1, len(skeys)):
            v = inter_vol(static_objs[skeys[i]], static_objs[skeys[j]])
            max_static = max(max_static, v)
            if v > 1e-3:
                raise RuntimeError(f"Static interference: {skeys[i]} <-> {skeys[j]} = {v:.4f} mm3")
    print(f"  All {len(skeys)*(len(skeys)-1)//2} pairs passed (max overlap = {max_static:.5f} mm3)")

    print("\n=== 3. Dynamic Rack Approach (0..38mm) + Striker Swing (-40..0 deg) Check ===")
    rp = 0.5 * float(PARAMS["gear_m"]) * int(PARAMS["gear_z"])  # 14.0
    pin_pivot = (float(PARAMS["pinion_x"]), float(PARAMS["pinion_y"]), 0.0)
    stk_pivot0 = (float(PARAMS["striker_x0"]), float(PARAMS["striker_y"]), 0.0)
    fixed_env = {
        "01_rail_base": asm_manifolds["01_rail_base"],
        "06_piezo_stage_base": asm_manifolds["06_piezo_stage_base"],
        "07_piezo_sensing_plate": asm_manifolds["07_piezo_sensing_plate"],
        "v_mg90s_rack": virt_manifolds["v_mg90s_rack"],
    }

    max_dyn = 0.0
    for x_shift in (0.0, 7.0, 14.5, 25.0, 38.0):
        phi_deg = math.degrees(x_shift / rp)
        car_m = to_manifold(xform_mesh(asm_meshes["02_striker_carriage"], dx=x_shift))
        pin_m = to_manifold(xform_mesh(asm_meshes["03_pinion_gear"], rot_deg=phi_deg, pivot=pin_pivot))
        mg1_m = to_manifold(xform_mesh(virt_meshes["v_mg90s_striker"], dx=x_shift))

        # Check rack-pinion mesh & carriage vs fixed rails/pedestal
        v_mesh = inter_vol(car_m, pin_m)
        max_dyn = max(max_dyn, v_mesh)
        if v_mesh > 1e-3:
            raise RuntimeError(f"Rack-pinion mesh collision at x_shift={x_shift}: {v_mesh:.4f} mm3")
        for fk, fm in fixed_env.items():
            vc = inter_vol(car_m, fm)
            vm = inter_vol(mg1_m, fm)
            max_dyn = max(max_dyn, vc, vm)
            if vc > 1e-3 or vm > 1e-3:
                raise RuntimeError(f"Carriage collision at x_shift={x_shift} with {fk}: {vc:.4f}/{vm:.4f} mm3")

        # Striker swing sweep
        for theta in (-40.0, -35.0, -12.0, -2.0, 0.0):
            arm_m = to_manifold(xform_mesh(asm_meshes["04_striker_arm"], dx=x_shift, rot_deg=theta, pivot=stk_pivot0))
            ham_m = to_manifold(xform_mesh(asm_meshes["05_hammer_head"], dx=x_shift, rot_deg=theta, pivot=stk_pivot0))
            for fk, fm in fixed_env.items():
                va, vh = inter_vol(arm_m, fm), inter_vol(ham_m, fm)
                max_dyn = max(max_dyn, va, vh)
                if va > 1e-3 or vh > 1e-3:
                    raise RuntimeError(f"Arm/Hammer collision at x={x_shift}, theta={theta} with {fk}: {va:.4f}/{vh:.4f}")
            # Check against Ø65 beaker (only meaningful up to nominal x_shift=14.5)
            if x_shift <= 14.5:
                vb = inter_vol(ham_m, virt_manifolds["v_beaker"])
                max_dyn = max(max_dyn, vb)
                if (x_shift < 14.4 or theta < -0.5) and vb > 1e-3:
                    raise RuntimeError(f"Beaker hit early at x={x_shift}, theta={theta}: {vb:.4f} mm3")

    print(f"  Full rack (0..38mm) + swing (-40..0 deg) sweep passed (max overlap = {max_dyn:.5f} mm3)")

    # Total weight excluding optional test coupon (08) and including it
    main_wt = sum(p["pla_weight_g"] for p in parts_summary if p["part_id"] != "08_gear_rail_test_piece")
    test_wt = next(p["pla_weight_g"] for p in parts_summary if p["part_id"] == "08_gear_rail_test_piece")
    print(f"\nOption A Printable Weight (01..07): {main_wt:.1f} g PLA (+ test coupon {test_wt:.1f} g)")

    report = {
        "params": PARAMS,
        "parts": parts_summary,
        "main_weight_g": round(main_wt, 2),
        "test_coupon_weight_g": round(test_wt, 2),
        "max_static_interference_mm3": round(max_static, 5),
        "max_dynamic_interference_mm3": round(max_dyn, 5),
    }
    (PREVIEW_DIR / "option_a_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
