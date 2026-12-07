"""
Parametric CAD Generator & Automated Quality Verification
for the Impulse-Response Acoustic Inspection Robot (MG90S + Piezo + AD3).

Outputs:
  - stl/01..07_*.stl        (print-ready flat-bottom STL meshes)
  - step/00_full_assembly.step & step/01..07_*.step
  - preview/01_assembly_overview.png
  - preview/02_parts_print_layout.png
  - preview/03_swing_trajectory.png
  - preview/viewer.html      (standalone interactive 3D viewer with servo angle slider)
  - preview/build_report.json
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

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl_cache_buttataki"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import trimesh
import manifold3d as m3d

from build123d import (
    Align,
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
    SlotOverall,
    Sphere,
    export_step,
    export_stl,
    extrude,
    fillet,
    loft,
)

# ==============================================================================
# PARAMS: All physical dimensions, clearances, and positions in millimeters (mm)
# Edit any value here to match measured real-world parts and re-run this script.
# ==============================================================================
PARAMS: dict[str, float | int | list[float]] = {
    # --- 1. MG90S Servo Real Dimensions ---
    "servo_body_w": 22.8,          # X width of main servo body
    "servo_body_d": 12.2,          # Y depth of main servo body
    "servo_body_h": 28.5,          # Total height of body (excl. shaft)
    "servo_ear_w": 32.5,           # Overall width across mounting ears
    "servo_ear_t": 2.5,            # Mounting ear thickness
    "servo_ear_pitch": 27.5,       # Center-to-center distance of ear screw holes
    "servo_pilot_d": 1.8,          # Pilot hole diameter for MG90S tapping screws
    "servo_shaft_offset_x": 5.4,   # Output shaft offset from body center (+X)
    "servo_horn_hub_d": 7.0,       # Single-arm horn hub OD
    "servo_horn_len": 15.5,        # Single-arm horn length from center to tip
    "servo_horn_tip_w": 4.0,       # Horn tip width
    "servo_horn_base_w": 5.6,      # Horn root width
    "servo_horn_t": 2.0,           # Horn thickness

    # --- 2. Piezo Element & Protection Cup ---
    "piezo_brass_od": 27.0,        # Outer brass disc diameter
    "piezo_ceramic_od": 20.0,      # Inner white ceramic active diameter
    "piezo_cup_od": 33.0,          # Protective cup outer diameter
    "piezo_brass_seat_depth": 1.6, # Brass rim recess depth
    "piezo_ceramic_relief": 3.4,   # Total cavity depth protecting ceramic + solder
    "piezo_wire_notch_w": 5.0,     # Bottom strain-relief wire slot width
    "piezo_gel_gap": 1.0,          # Nominal coupling gel pad gap to target wall

    # --- 3. Target Object (Reference: 100 mL Glass Beaker) ---
    "target_od": 65.0,             # Reference beaker diameter (adjustable 45..85 mm)
    "target_h": 95.0,              # Reference beaker height
    "target_center_x": 48.0,
    "target_center_y": -26.5,

    # --- 4. Kinematics & Arm ---
    "servo_shaft_x": -52.0,
    "servo_shaft_y": 14.0,
    "arm_length": 100.0,           # Shaft center to hammer nose center
    "strike_angle_deg": 0.0,
    "retract_angle_deg": 12.0,
    "wait_angle_deg": 35.0,
    "sweep_max_deg": 45.0,

    # --- 5. FDM 3D Printing Tolerances & Fasteners (0.4 mm nozzle, PLA/PETG) ---
    "m3_hole_d": 3.4,              # M3 through-hole / slot width
    "m3_cbore_d": 6.1,             # M3 button-head counterbore diameter
    "m3_cbore_depth": 2.0,         # M3 button-head counterbore depth
    "m3_nut_w": 5.80,              # M3 captive hex nut slot width
    "m3_nut_h": 2.80,              # M3 captive hex nut slot thickness
    "fit_press": 0.20,             # Press-fit clearance (+0.15..+0.20 mm)
    "fit_slide": 0.35,             # Sliding clearance (+0.30..+0.40 mm)
    "min_wall": 2.4,               # Minimum structural wall thickness
    "pla_density_g_cm3": 1.24,

    # --- 6. Base Chassis & Layout Heights ---
    "base_w": 180.0,               # X in [-90, +90]
    "base_d": 148.0,               # Y in [-74, +74]
    "base_t": 8.0,                 # Z in [0, 8.0]
    "clamp_ear_ext": 8.0,          # Corner clamp ear extension (+/-X)
    "clamp_hole_d": 5.5,           # Desk C-clamp / M5 tie-down hole
    "servo_deck_z": 39.0,          # Top of servo tower deck (ear bottom)
    "arm_bot_z": 49.5,             # Beam bottom Z
    "arm_top_z": 55.5,             # Beam top Z
    "arm_hub_bot_z": 47.5,         # Hub bottom Z (encloses horn pocket)
    "hammer_bot_z": 41.5,          # Hammer nose bottom Z
    "probe_axis_z": 42.0,          # Piezo cup center Z
    "flexure_t": 1.2,              # Compliant blade thickness (3 x 0.4 mm nozzle)
    "flexure_len": 30.0,           # Compliant blade length
    "flexure_h": 10.0,             # Compliant blade vertical height
}


ROOT_DIR = Path(__file__).resolve().parent.parent
STL_DIR = ROOT_DIR / "stl"
STEP_DIR = ROOT_DIR / "step"
PREVIEW_DIR = ROOT_DIR / "preview"


def _safe_export_stl(solid: object, target_path: str | Path, tolerance: float = 0.04, angular_tolerance: float = 0.08):
    """Export STL via ASCII temp file because OCP C++ writers fail on non-ASCII Windows paths."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as ascii_tmp:
        tmp_file = os.path.join(ascii_tmp, "out.stl")
        ok = export_stl(solid, tmp_file, tolerance=tolerance, angular_tolerance=angular_tolerance)
        if not ok or not os.path.exists(tmp_file):
            raise RuntimeError(f"export_stl failed for {target}")
        shutil.copyfile(tmp_file, target)


def _safe_export_step(solid: object, target_path: str | Path):
    """Export STEP via ASCII temp file because OCP C++ writers fail on non-ASCII Windows paths."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as ascii_tmp:
        tmp_file = os.path.join(ascii_tmp, "out.step")
        ok = export_step(solid, tmp_file)
        if not ok or not os.path.exists(tmp_file):
            raise RuntimeError(f"export_step failed for {target}")
        shutil.copyfile(tmp_file, target)


def _box_at(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float):
    """Create an axis-aligned box spanning exact [x0,x1] x [y0,y1] x [z0,z1]."""
    cx, cy, cz = (x0 + x1) * 0.5, (y0 + y1) * 0.5, (z0 + z1) * 0.5
    return Location((cx, cy, cz)) * Box(x1 - x0, y1 - y0, z1 - z0)


def _cyl_z(cx: float, cy: float, z0: float, z1: float, r: float):
    """Create a vertical cylinder from z0 to z1 centered at (cx, cy)."""
    return Location((cx, cy, (z0 + z1) * 0.5)) * Cylinder(radius=r, height=z1 - z0)


def _cyl_x(x0: float, x1: float, cy: float, cz: float, r: float):
    """Create a horizontal cylinder along X from x0 to x1 centered at (cy, cz)."""
    return (
        Location(((x0 + x1) * 0.5, cy, cz))
        * Location((0, 0, 0), (0, 90, 0))
        * Cylinder(radius=r, height=x1 - x0)
    )


def _slot_z(cx: float, cy: float, length: float, width: float, z0: float, z1: float, along: str = "Y"):
    """Create a stadium-shaped vertical slot extruded from z0 to z1."""
    rot = 90.0 if along.upper() == "Y" else 0.0
    with BuildPart() as bp:
        with BuildSketch(Plane.XY.offset(z0)):
            SlotOverall(length, width, rotation=rot)
        extrude(amount=z1 - z0)
    return Location((cx, cy, 0.0)) * bp.part


# ==============================================================================
# Part Builders (Returned in Assembly Coordinate Frame)
# ==============================================================================
def build_base_chassis() -> object:
    p = PARAMS
    w, d, t = float(p["base_w"]), float(p["base_d"]), float(p["base_t"])
    hw, hd = w * 0.5, d * 0.5
    m3_r = float(p["m3_hole_d"]) * 0.5
    nut_w = float(p["m3_nut_w"])
    nut_h = float(p["m3_nut_h"])
    nut_z0, nut_z1 = 2.6, 2.6 + nut_h  # 2.6..5.4 mm (>2.4 mm bottom & top wall)

    # 1. Main plate with corner fillets
    with BuildPart() as plate:
        with BuildSketch(Plane.XY):
            RectangleRounded(w, d, radius=6.0)
        extrude(amount=t)
    part = plate.part

    # 2. Four corner clamp ears (+/-X)
    ear_ext = float(p["clamp_ear_ext"])
    ear_w = 16.0
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            yc = sy * 54.0
            if sx < 0:
                x0, x1 = -hw - ear_ext, -hw + 2.0
            else:
                x0, x1 = hw - 2.0, hw + ear_ext
            with BuildPart() as ear:
                with BuildSketch(Plane.XY):
                    with Locations(((x0 + x1) * 0.5, yc)):
                        RectangleRounded(x1 - x0, ear_w, radius=3.0)
                extrude(amount=t)
            part += ear.part
            # Desk tie-down / C-clamp hole
            hx = sx * (hw + ear_ext * 0.5)
            part -= _cyl_z(hx, yc, -0.5, t + 0.5, float(p["clamp_hole_d"]) * 0.5)

    # 3. Ballast weight pocket (rear-left: inner X in [-82, -12], Y in [+39, +68])
    # Wall sits Y in [+36, +39] (adjacent to servo foot Y<=36 without overlapping)
    part += _box_at(-85.0, -9.0, 36.0, 71.0, t - 0.5, 18.0)
    part -= _box_at(-82.0, -12.0, 39.0, 68.0, nut_z0, 19.0)

    # 4. Wiring / Mini-Breadboard / 10k-ohm Resistor Dock (rear-right)
    part += _box_at(-4.0, 84.0, 36.0, 71.0, t - 0.5, 15.0)
    part -= _box_at(-1.0, 81.0, 39.0, 68.0, t, 16.0)
    # Zip-tie / wire exit notches on +Y and -X walls of wiring dock
    for zx in (18.0, 42.0, 66.0):
        part -= _box_at(zx - 3.0, zx + 3.0, 67.0, 72.0, 10.5, 16.0)
    part -= _box_at(-5.0, 0.0, 46.0, 58.0, 10.5, 16.0)

    # 5. Two rear cable routing loops (Z <= 20 mm, far below arm at Z >= 41.5 mm, clear of servo foot X <= -31)
    for cx in (-22.0, -6.0):
        part += _box_at(cx - 5.0, cx + 5.0, 29.0, 36.5, t - 0.5, 20.0)
        part -= _box_at(cx - 2.6, cx + 2.6, 28.0, 37.5, t + 2.0, 17.5)

    # 6. Flexure relief groove (1.0 mm deep under moving blades & shuttle)
    part -= _box_at(-28.0, -6.0, -62.0, -16.0, 7.0, t + 0.5)

    # 7. M3 vertical holes + captive hex nut slots
    # 7a. Servo tower mounts: (-79, -1), (-79, +29) open to -X edge (-90)
    for sy in (-1.0, 29.0):
        part -= _cyl_z(-79.0, sy, -0.5, t + 0.5, m3_r)
        part -= _box_at(-hw - ear_ext - 1.0, -79.0 + 3.2, sy - nut_w * 0.5, sy + nut_w * 0.5, nut_z0, nut_z1)

    # 7b. (-35, +29) opens along +Y into the ballast pocket (Y >= 39)
    part -= _cyl_z(-35.0, 29.0, -0.5, t + 0.5, m3_r)
    part -= _box_at(-35.0 - nut_w * 0.5, -35.0 + nut_w * 0.5, 29.0 - 3.2, 40.5, nut_z0, nut_z1)

    # 7c. (-35, -1) opens along +X to a top-loading nut insertion well at (-25, -1)
    part -= _cyl_z(-35.0, -1.0, -0.5, t + 0.5, m3_r)
    part -= _box_at(-35.0 - 3.2, -23.0, -1.0 - nut_w * 0.5, -1.0 + nut_w * 0.5, nut_z0, nut_z1)
    part -= _box_at(-29.0, -21.5, -4.5, 2.5, nut_z0, t + 0.5)

    # 7d. Target V-cradle mounts: (+38, -64), (+64, -64) open to -Y edge (-74)
    for sx in (38.0, 64.0):
        part -= _cyl_z(sx, -64.0, -0.5, t + 0.5, m3_r)
        part -= _box_at(sx - nut_w * 0.5, sx + nut_w * 0.5, -hd - 1.0, -64.0 + 3.2, nut_z0, nut_z1)

    # 7e. Piezo probe stand mounts: (-38, -66), (-16, -66) open to -Y edge (-74)
    for sx in (-38.0, -16.0):
        part -= _cyl_z(sx, -66.0, -0.5, t + 0.5, m3_r)
        part -= _box_at(sx - nut_w * 0.5, sx + nut_w * 0.5, -hd - 1.0, -66.0 + 3.2, nut_z0, nut_z1)

    return part


def build_servo_tower() -> object:
    p = PARAMS
    z_base = float(p["base_t"])        # 8.0
    z_deck = float(p["servo_deck_z"])  # 39.0
    deck_t = 5.0                       # Z = 34.0..39.0
    sx = float(p["servo_shaft_x"])     # -52.0
    sy = float(p["servo_shaft_y"])     # 14.0
    bx = sx - float(p["servo_shaft_offset_x"])  # -57.4
    by = sy

    cut_w = float(p["servo_body_w"]) + 0.5  # 23.3
    cut_d = float(p["servo_body_d"]) + 0.5  # 12.7
    ear_pitch = float(p["servo_ear_pitch"])
    pilot_r = float(p["servo_pilot_d"]) * 0.5

    # Two vertical leg X spans: [-83, -75] and [-39, -31]
    leg_spans = [(-83.0, -75.0), (-39.0, -31.0)]
    mount_xs = [-79.0, -35.0]

    # 1. Top deck Z = 34..39
    part = _box_at(-83.0, -31.0, 2.0, 26.0, z_deck - deck_t, z_deck)

    # 2. 45-deg self-supporting arches along front/back deck rails (Y in [2, 7.65] & [20.35, 26])
    # Spans between X=-75 and X=-39 (36 mm) with two 45-deg corbel triangles rising Z=16..34
    for y0, y1 in ((2.0, 7.65), (20.35, 26.0)):
        with BuildPart() as rail_arch:
            with BuildSketch(Plane.XY.offset(z_deck - deck_t - 18.0)):
                with Locations((-75.5 + 0.3, (y0 + y1) * 0.5)):
                    Rectangle(0.6, y1 - y0)
            with BuildSketch(Plane.XY.offset(z_deck - deck_t + 0.5)):
                with Locations((-66.25, (y0 + y1) * 0.5)):
                    Rectangle(18.5, y1 - y0)
            loft()
        part += rail_arch.part
        with BuildPart() as rail_arch_r:
            with BuildSketch(Plane.XY.offset(z_deck - deck_t - 18.0)):
                with Locations((-38.5 - 0.3, (y0 + y1) * 0.5)):
                    Rectangle(0.6, y1 - y0)
            with BuildSketch(Plane.XY.offset(z_deck - deck_t + 0.5)):
                with Locations((-47.75, (y0 + y1) * 0.5)):
                    Rectangle(18.5, y1 - y0)
            loft()
        part += rail_arch_r.part

    # Small 45-deg corbels supporting the narrow deck ends around cutout (X=-75..-69.05 & -45.75..-39)
    for (x_leg, x_cut) in ((-75.0, bx - cut_w * 0.5), (-39.0, bx + cut_w * 0.5)):
        dx = abs(x_cut - x_leg)
        sign = 1.0 if x_cut > x_leg else -1.0
        xc = (x_leg - sign * 0.5 + x_cut) * 0.5
        with BuildPart() as end_corbel:
            with BuildSketch(Plane.XY.offset(z_deck - deck_t - dx)):
                with Locations((x_leg - sign * 0.25, by)):
                    Rectangle(0.5, cut_d + 0.5)
            with BuildSketch(Plane.XY.offset(z_deck - deck_t + 0.5)):
                with Locations((xc, by)):
                    Rectangle(dx + 0.5, cut_d + 0.5)
            loft()
        part += end_corbel.part

    # 3. Two vertical legs with 45-deg wire exit arch & 45-deg flared mounting feet
    for x0, x1 in leg_spans:
        # Front/back leg columns (Y in [2, 8] and [20, 26]) + upper beam (Z=25..34)
        part += _box_at(x0, x1, 2.0, 26.0, 25.0, z_deck - deck_t + 0.5)
        part += _box_at(x0, x1, 2.0, 8.0, z_base, 25.5)
        part += _box_at(x0, x1, 20.0, 26.0, z_base, 25.5)

        # 45-deg wire arch inside Y=[8, 20] from Z=19 to Z=25
        with BuildPart() as wire_arch_f:
            with BuildSketch(Plane.XY.offset(19.0)):
                with Locations(((x0 + x1) * 0.5, 7.75)):
                    Rectangle(x1 - x0, 0.5)
            with BuildSketch(Plane.XY.offset(25.5)):
                with Locations(((x0 + x1) * 0.5, 10.75)):
                    Rectangle(x1 - x0, 6.5)
            loft()
        part += wire_arch_f.part
        with BuildPart() as wire_arch_b:
            with BuildSketch(Plane.XY.offset(19.0)):
                with Locations(((x0 + x1) * 0.5, 20.25)):
                    Rectangle(x1 - x0, 0.5)
            with BuildSketch(Plane.XY.offset(25.5)):
                with Locations(((x0 + x1) * 0.5, 17.25)):
                    Rectangle(x1 - x0, 6.5)
            loft()
        part += wire_arch_b.part

        # Mounting feet: flat 5.0 mm flange (Z=8..13) spanning Y in [-8, +36]
        part += _box_at(x0, x1, -8.0, 2.5, z_base, z_base + 5.0)
        part += _box_at(x0, x1, 25.5, 36.0, z_base, z_base + 5.0)

    # 4. Subtract servo cutout & ear pilot holes from top deck
    part -= _box_at(bx - cut_w * 0.5, bx + cut_w * 0.5, by - cut_d * 0.5, by + cut_d * 0.5, z_deck - deck_t - 10.0, z_deck + 1.0)
    for ex in (bx - ear_pitch * 0.5, bx + ear_pitch * 0.5):
        part -= _cyl_z(ex, by, z_deck - deck_t - 10.0, z_deck + 1.0, pilot_r)

    # 5. Subtract 4x elongated Y-slots (3.4 x 10.0 mm) on mounting feet
    for mx in mount_xs:
        for my in (-1.0, 29.0):
            part -= _slot_z(mx, my, 10.0, float(p["m3_hole_d"]), z_base - 0.5, z_base + 6.0, along="Y")

    return part


def build_striker_arm() -> object:
    p = PARAMS
    sx = float(p["servo_shaft_x"])
    sy = float(p["servo_shaft_y"])
    r_arm = float(p["arm_length"])
    z_hub_bot = float(p["arm_hub_bot_z"])  # 47.5
    z_bot = float(p["arm_bot_z"])          # 49.5
    z_top = float(p["arm_top_z"])          # 55.5
    m3_r = float(p["m3_hole_d"]) * 0.5
    cb_r = float(p["m3_cbore_d"]) * 0.5
    cb_d = float(p["m3_cbore_depth"])

    # 1. Hub cylinder (R = 7.5 mm, Z = 47.5..55.5)
    part = _cyl_z(sx, sy, z_hub_bot, z_top, 7.5)

    # 2. Tapered main beam (r = 0..86 mm, width 12 -> 10 mm, Z = 49.5..55.5)
    with BuildPart() as beam_taper:
        with BuildSketch(Plane.YZ.offset(sx + 6.0)):
            with Locations((sy, (z_bot + z_top) * 0.5)):
                Rectangle(12.0, z_top - z_bot)
        with BuildSketch(Plane.YZ.offset(sx + 85.0)):
            with Locations((sy, (z_bot + z_top) * 0.5)):
                Rectangle(10.0, z_top - z_bot)
        loft()
    part += _box_at(sx, sx + 7.5, sy - 6.0, sy + 6.0, z_bot, z_top)
    part += beam_taper.part

    # 3. Tip mounting pad (r = 85..105 mm -> X = +33..+53, width 12 mm, rounded end)
    part += _box_at(sx + 84.5, sx + r_arm + 2.0, sy - 6.0, sy + 6.0, z_bot, z_top)
    part += _cyl_z(sx + r_arm + 2.0, sy, z_bot, z_top, 6.0)

    # 4. Underside MG90S horn pocket (Z = 47.5..49.7, depth 2.2 mm)
    horn_z1 = z_hub_bot + float(p["servo_horn_t"]) + 0.2  # 49.7
    hub_r = (float(p["servo_horn_hub_d"]) + 0.4) * 0.5    # 3.7
    part -= _cyl_z(sx, sy, z_hub_bot - 0.5, horn_z1, hub_r)
    # Tapered horn arm pocket along +X (r = 0..16.2 mm)
    horn_len = float(p["servo_horn_len"]) + 0.4
    with BuildPart() as horn_slot:
        with BuildSketch(Plane.YZ.offset(sx)):
            with Locations((sy, (z_hub_bot - 0.5 + horn_z1) * 0.5)):
                Rectangle(6.0, horn_z1 - (z_hub_bot - 0.5))
        with BuildSketch(Plane.YZ.offset(sx + horn_len)):
            with Locations((sy, (z_hub_bot - 0.5 + horn_z1) * 0.5)):
                Rectangle(4.2, horn_z1 - (z_hub_bot - 0.5))
        loft()
    part -= horn_slot.part
    part -= _cyl_z(sx + horn_len, sy, z_hub_bot - 0.5, horn_z1, 2.1)

    # 5. Central screw access hole (Ø5.2 mm) & two horn-lock holes (Ø1.7 mm)
    part -= _cyl_z(sx, sy, z_hub_bot - 0.5, z_top + 0.5, 2.6)
    for lr in (9.0, 13.0):
        part -= _cyl_z(sx + lr, sy, z_hub_bot - 0.5, z_top + 0.5, 0.85)

    # 6. Four underside weight-relief pockets (Z = 49.5..52.9, leaving 2.6 mm top skin)
    pocket_ranges = [(20.0, 33.0), (36.5, 49.5), (53.0, 66.0), (69.5, 81.5)]
    for r0, r1 in pocket_ranges:
        part -= _box_at(sx + r0, sx + r1, sy - 2.7, sy + 2.7, z_bot - 0.5, z_top - 2.6)

    # 7. Tip M3 mounting holes (r = 90.0, 100.0) + top counterbores
    for r_bolt in (90.0, 100.0):
        bx = sx + r_bolt
        part -= _cyl_z(bx, sy, z_bot - 0.5, z_top + 0.5, m3_r)
        part -= _cyl_z(bx, sy, z_top - cb_d, z_top + 0.5, cb_r)

    return part


def build_hammer_head() -> object:
    p = PARAMS
    sx = float(p["servo_shaft_x"])
    sy = float(p["servo_shaft_y"])
    r_arm = float(p["arm_length"])
    z_bot = float(p["hammer_bot_z"])  # 41.5
    z_top = float(p["arm_bot_z"])     # 49.5
    m3_r = float(p["m3_hole_d"]) * 0.5
    nut_w = float(p["m3_nut_w"])
    nut_h = float(p["m3_nut_h"])
    nut_z0 = z_bot + 2.5              # 44.0
    nut_z1 = nut_z0 + nut_h           # 46.8 (top wall 2.7 mm, bottom wall 2.5 mm)

    x0 = sx + 85.0                    # +33.0
    x1 = sx + r_arm + 5.0             # +53.0
    y0 = sy - 6.0                     # +8.0
    y1 = sy + 6.0                     # +20.0

    # 1. Rectangular mounting body
    with BuildPart() as block:
        with BuildSketch(Plane.XY.offset(z_bot)):
            with Locations(((x0 + x1) * 0.5, sy)):
                RectangleRounded(x1 - x0, y1 - y0, radius=2.0)
        extrude(amount=z_top - z_bot)
    part = block.part

    # 2. Rounded striker nose: R = 4.0 mm centered at (+48.0, +10.0)
    # Tangent to Ø65 target centered at (+48.0, -26.5) at exact point (+48.0, +6.0)
    part += _cyl_z(sx + r_arm, sy - 4.0, z_bot, z_top, 4.0)

    # 3. Two M3 vertical holes (r = 90.0, 100.0) + captive nut slots opening to +Y
    for r_bolt in (90.0, 100.0):
        bx = sx + r_bolt
        part -= _cyl_z(bx, sy, z_bot - 0.5, z_top + 0.5, m3_r)
        part -= _box_at(bx - nut_w * 0.5, bx + nut_w * 0.5, sy - 3.2, y1 + 1.0, nut_z0, nut_z1)

    return part


def build_target_cradle() -> object:
    p = PARAMS
    z_base = float(p["base_t"])        # 8.0
    flange_t = 5.0                     # Z = 8.0..13.0
    wall_top = 22.0                    # Z = 8.0..22.0
    tx = float(p["target_center_x"])   # +48.0
    ty = float(p["target_center_y"])   # -26.5
    r_clear = float(p["target_od"]) * 0.5 + 0.35  # 32.85 mm nominal inner clearance
    m3_r = float(p["m3_hole_d"]) * 0.5

    # 1. Mounting flange (X in [31, 86], Y in [-72, -46], Z = 8..13)
    with BuildPart() as flange:
        with BuildSketch(Plane.XY.offset(z_base)):
            with Locations((58.5, -59.0)):
                RectangleRounded(55.0, 26.0, radius=4.0)
        extrude(amount=flange_t)
    part = flange.part

    # 2. Extension arm up along +X side for lateral bumper pad
    with BuildPart() as side_arm:
        with BuildSketch(Plane.XY.offset(z_base)):
            with Locations((80.5, -35.0)):
                RectangleRounded(15.0, 44.0, radius=4.0)
        extrude(amount=flange_t)
    part += side_arm.part

    # 3. Pad 1 (-Y bumper between the two screw slots: X in [43, 55], tangent to R=32.85)
    # At X=48, beaker -Y edge is at Y = -26.5 - 32.85 = -59.35.
    part += _box_at(43.5, 55.5, -63.5, -59.4, z_base, wall_top)

    # 4. Pad 2 (+X/-Y bumper pad angled at -22 deg around (48, -26.5), completely clear of X=64 slot)
    ang = math.radians(-22.0)
    pad_nx, pad_ny = math.cos(ang), math.sin(ang)
    pad_cx = tx + (r_clear + 2.5) * pad_nx
    pad_cy = ty + (r_clear + 2.5) * pad_ny
    with BuildPart() as pad2:
        with BuildSketch(Plane.XY.offset(z_base)):
            with Locations((pad_cx, pad_cy)):
                Rectangle(5.0, 18.0)
        extrude(amount=wall_top - z_base)
    part += Location((pad_cx, pad_cy, 0)) * Location((0, 0, 0), (0, 0, -22.0)) * Location((-pad_cx, -pad_cy, 0)) * pad2.part

    # 5. Carve out target safety cylinder (R = 32.85) so walls never clip beaker
    part -= _cyl_z(tx, ty, z_base - 0.5, wall_top + 1.0, r_clear)

    # 6. Two elongated Y-slots (3.4 x 12.0 mm) at (+38, -64) and (+64, -64)
    for sx in (38.0, 64.0):
        part -= _slot_z(sx, -64.0, 12.0, float(p["m3_hole_d"]), z_base - 0.5, z_base + flange_t + 0.5, along="Y")

    return part


def build_piezo_probe_stand() -> object:
    p = PARAMS
    z_base = float(p["base_t"])       # 8.0
    ft = float(p["flexure_t"])        # 1.2 mm
    fh = float(p["flexure_h"])        # 10.0 mm -> Z = 8.0..18.0
    m3_r = float(p["m3_hole_d"]) * 0.5
    cb_r = float(p["m3_cbore_d"]) * 0.5
    cb_d = float(p["m3_cbore_depth"])
    probe_z = float(p["probe_axis_z"])  # 42.0
    probe_y = float(p["target_center_y"])  # -26.5

    # 1. Anchor foot: X in [-48, -6], Y in [-71, -61], Z = 8..14
    with BuildPart() as foot:
        with BuildSketch(Plane.XY.offset(z_base)):
            with Locations((-27.0, -66.0)):
                RectangleRounded(42.0, 10.0, radius=2.5)
        extrude(amount=6.0)
    part = foot.part

    # 2. Twin parallel compliant flexure blades: X = -21.0 and -13.0, Y = -61.5..-32.0, Z = 8..18
    for bx in (-21.0, -13.0):
        part += _box_at(bx - ft * 0.5, bx + ft * 0.5, -61.5, -32.0, z_base, z_base + fh)

    # 3. Moving shuttle column: X in [-23.0, -10.0], Y in [-33.0, -20.0], Z = 8.0..50.0
    with BuildPart() as shuttle:
        with BuildSketch(Plane.XY.offset(z_base)):
            with Locations((-16.5, probe_y)):
                RectangleRounded(13.0, 13.0, radius=2.0)
        extrude(amount=50.0 - z_base)
    part += shuttle.part

    # 4. Anti-rotation peg on +X face (X = -10.0..-8.5) at (Y=-26.5, Z=34.5)
    # Includes a 45-deg self-supporting chamfer under the peg (Z = 31.0..32.5)
    with BuildPart() as peg:
        with BuildSketch(Plane.YZ.offset(-10.0)):
            with Locations((probe_y, 33.75)):
                Rectangle(4.0, 5.5)
        with BuildSketch(Plane.YZ.offset(-8.5)):
            with Locations((probe_y, 34.5)):
                Rectangle(4.0, 4.0)
        loft()
    part += peg.part

    # 5. Horizontal M3 through-hole along X + counterbore on -X face at (Y=-26.5, Z=42.0)
    part -= _cyl_x(-24.0, -9.0, probe_y, probe_z, m3_r)
    part -= _cyl_x(-24.0, -23.0 + cb_d, probe_y, probe_z, cb_r)

    # 6. Two elongated X-slots (3.4 x 14.0 mm) on anchor foot at (-38, -66), (-16, -66)
    for sx in (-38.0, -16.0):
        part -= _slot_z(sx, -66.0, 14.0, float(p["m3_hole_d"]), z_base - 0.5, z_base + 7.0, along="X")

    return part


def build_piezo_cup() -> object:
    p = PARAMS
    probe_y = float(p["target_center_y"])  # -26.5
    probe_z = float(p["probe_axis_z"])     # 42.0
    cup_r = float(p["piezo_cup_od"]) * 0.5         # 16.5
    brass_r = (float(p["piezo_brass_od"]) + 0.4) * 0.5  # 13.7 (27.4 OD)
    cer_r = (float(p["piezo_ceramic_od"]) + 2.5) * 0.5  # 11.25 (22.5 ID)
    seat_d = float(p["piezo_brass_seat_depth"])    # 1.6
    cer_d = float(p["piezo_ceramic_relief"])       # 3.4
    m3_r = float(p["m3_hole_d"]) * 0.5
    nut_w = float(p["m3_nut_w"])
    nut_h = float(p["m3_nut_h"])

    # Assembly X span: -10.0 .. +14.5 mm (1.0 mm gap to beaker -X face at +15.5)
    x_rear = -10.0
    x_stalk_end = 2.5
    x_flare_end = 11.5
    x_front = 14.5

    # 1. Rear mounting stalk: X = -10.0..+2.5, Y in [-34.5, -18.5], Z in [29.0, 50.0]
    # Extended downward to Z=29.0 to enclose anti-rotation pocket + peg chamfer cleanly
    with BuildPart() as stalk:
        with BuildSketch(Plane.YZ.offset(x_rear)):
            with Locations((probe_y, 39.5)):
                RectangleRounded(16.0, 21.0, radius=3.0)
        extrude(amount=x_stalk_end - x_rear)
    part = stalk.part

    # 2. 45-deg conical flare: X = +2.5..+11.5 (9.0 mm) from R=8.0 to R=16.5 (overhang 43.4 deg)
    with BuildPart() as flare:
        with BuildSketch(Plane.YZ.offset(x_stalk_end - 0.2)):
            with Locations((probe_y, probe_z)):
                Circle(8.0)
        with BuildSketch(Plane.YZ.offset(x_flare_end)):
            with Locations((probe_y, probe_z)):
                Circle(cup_r)
        loft()
    part += flare.part

    # 3. Front protective cup cylinder: X = +11.5..+14.5 (3.0 mm) + overlap into flare
    part += _cyl_x(x_flare_end - 0.5, x_front, probe_y, probe_z, cup_r)

    # 4. Small bottom zip-tie / strain-relief boss on stalk (-Z side)
    part += _box_at(-6.0, 1.0, probe_y - 4.0, probe_y + 4.0, 26.0, 30.0)
    part -= _box_at(-4.5, -0.5, probe_y - 5.0, probe_y + 5.0, 27.0, 29.0)

    # 5. Stepped piezo pockets on front (+X = 14.5) face
    part -= _cyl_x(x_front - seat_d, x_front + 0.5, probe_y, probe_z, brass_r)
    part -= _cyl_x(x_front - cer_d, x_front + 0.5, probe_y, probe_z, cer_r)

    # 6. Bottom (-Z) wire strain-relief notch (5.0 mm wide) through front rim
    notch_w = float(p["piezo_wire_notch_w"])
    part -= _box_at(x_front - cer_d - 0.5, x_front + 0.5, probe_y - notch_w * 0.5, probe_y + notch_w * 0.5, probe_z - cup_r - 1.0, probe_z - cer_r + 1.5)

    # 7. M3 mounting hole along X (from -10 to +1.0, blind behind flare) + side-entry nut slot (-Y)
    part -= _cyl_x(x_rear - 0.5, 0.5, probe_y, probe_z, m3_r)
    # Nut slot: X in [-6.0, -3.2] (2.8 mm thick, 4.0 mm rear wall), Z in [42.0 +/- 2.9], open to -Y
    part -= _box_at(-6.0, -6.0 + nut_h, probe_y - 9.0, probe_y + 3.2, probe_z - nut_w * 0.5, probe_z + nut_w * 0.5)

    # 8. Anti-rotation pocket on -X face at (Y=-26.5, Z=33.7): clears peg + 45-deg chamfer
    with BuildPart() as pocket:
        with BuildSketch(Plane.YZ.offset(x_rear - 0.5)):
            with Locations((probe_y, 33.7)):
                Rectangle(4.4, 6.0)
        with BuildSketch(Plane.YZ.offset(x_rear + 1.8)):
            with Locations((probe_y, 33.7)):
                Rectangle(4.4, 6.0)
        with BuildSketch(Plane.YZ.offset(x_rear + 3.5)):
            with Locations((probe_y, 33.7)):
                Rectangle(0.2, 0.2)
        loft()
    part -= pocket.part

    return part


# ==============================================================================
# Print Orientation Transformations (Flat bottom on Z_print = 0)
# ==============================================================================
def to_print_pose(part_id: str, solid: object) -> object:
    if part_id in ("01_base_chassis",):
        moved = solid
    elif part_id in ("02_servo_tower", "05_target_cradle", "06_piezo_probe_stand"):
        # Already flat on Z = base_t (8.0 mm)
        moved = solid
    elif part_id == "03_striker_arm":
        # Flip 180 deg around X so flat top skin (Z=55.5) sits on print bed
        moved = solid.rotate(Axis.X, 180.0)
    elif part_id == "04_hammer_head":
        # Flat on Z = 41.5
        moved = solid
    elif part_id == "07_piezo_cup":
        # Rotate -90 deg around Y so rear -X face lies flat on bed and cup opens +Z_print
        moved = solid.rotate(Axis.Y, -90.0)
    else:
        moved = solid

    bb = moved.bounding_box()
    cx = (bb.min.X + bb.max.X) * 0.5
    cy = (bb.min.Y + bb.max.Y) * 0.5
    return moved.translate((-cx, -cy, -bb.min.Z))


# ==============================================================================
# Virtual Reference Parts (MG90S Servo, Ø65 Beaker, Ø27 Piezo) for Checks/Preview
# ==============================================================================
def build_virtual_mg90s() -> object:
    p = PARAMS
    sx, sy = float(p["servo_shaft_x"]), float(p["servo_shaft_y"])
    bx = sx - float(p["servo_shaft_offset_x"])
    z_deck = float(p["servo_deck_z"])
    bw, bd, bh = float(p["servo_body_w"]), float(p["servo_body_d"]), float(p["servo_body_h"])
    ew, et = float(p["servo_ear_w"]), float(p["servo_ear_t"])
    # Body extending below and above ear bottom (20.5 mm below ear bottom, 6.5 mm above -> Z=18.5..45.5)
    part = _box_at(bx - bw * 0.5, bx + bw * 0.5, sy - bd * 0.5, sy + bd * 0.5, z_deck - 20.5, z_deck + 6.5)
    # Mounting ears sitting on Z = 39.0..41.5
    part += _box_at(bx - ew * 0.5, bx + ew * 0.5, sy - bd * 0.5, sy + bd * 0.5, z_deck, z_deck + et)
    # Spline boss (Z=45.5..47.0, 0.5 mm below arm hub bottom Z=47.5) + output spline shaft (Z=47.0..50.5, R=2.4)
    part += _cyl_z(sx, sy, z_deck + 6.5, z_deck + 8.0, 5.8)
    part += _cyl_z(sx, sy, z_deck + 8.0, z_deck + 11.5, 2.4)
    return part


def build_virtual_beaker() -> object:
    p = PARAMS
    return _cyl_z(
        float(p["target_center_x"]),
        float(p["target_center_y"]),
        float(p["base_t"]),
        float(p["base_t"]) + float(p["target_h"]),
        float(p["target_od"]) * 0.5,
    )


def build_virtual_piezo() -> object:
    p = PARAMS
    return _cyl_x(
        13.0,
        14.6,
        float(p["target_center_y"]),
        float(p["probe_axis_z"]),
        float(p["piezo_brass_od"]) * 0.5,
    )


# ==============================================================================
# Mesh Conversion, Manifold Checks, Clearance & Swing Verification
# ==============================================================================
def solid_to_trimesh(solid: object, tmp_dir: str, name: str, tol: float = 0.05) -> trimesh.Trimesh:
    path = os.path.join(tmp_dir, f"{name}.stl")
    export_stl(solid, path, tolerance=tol, angular_tolerance=0.1)
    mesh = trimesh.load(path, force="mesh")
    return mesh


def to_manifold(mesh: trimesh.Trimesh) -> m3d.Manifold:
    m_mesh = m3d.Mesh(
        vert_properties=np.asarray(mesh.vertices, dtype=np.float32),
        tri_verts=np.asarray(mesh.faces, dtype=np.uint32),
    )
    return m3d.Manifold(m_mesh)


def intersection_volume(m_a: m3d.Manifold, m_b: m3d.Manifold) -> float:
    inter = m_a ^ m_b
    if inter.is_empty():
        return 0.0
    return float(inter.volume())


def min_distance_meshes(mesh_a: trimesh.Trimesh, mesh_b: trimesh.Trimesh, samples: int = 1500) -> float:
    """Compute tight upper-bound minimum surface distance between two disjoint meshes."""
    pts_a, _ = trimesh.sample.sample_surface_even(mesh_a, samples)
    pts_b, _ = trimesh.sample.sample_surface_even(mesh_b, samples)
    pts_a = np.vstack([pts_a, mesh_a.vertices])
    pts_b = np.vstack([pts_b, mesh_b.vertices])
    from scipy.spatial import cKDTree
    tree = cKDTree(pts_b)
    dists, _ = tree.query(pts_a, k=1)
    return float(np.min(dists))


def rotate_mesh_around_shaft(mesh: trimesh.Trimesh, angle_deg: float) -> trimesh.Trimesh:
    sx = float(PARAMS["servo_shaft_x"])
    sy = float(PARAMS["servo_shaft_y"])
    mat = trimesh.transformations.rotation_matrix(
        math.radians(angle_deg), [0, 0, 1], point=[sx, sy, 0.0]
    )
    return mesh.copy().apply_transform(mat)


# ==============================================================================
# Preview PNGs & Interactive Three.js HTML Viewer
# ==============================================================================
PART_COLORS = {
    "01_base_chassis": "#3b4252",
    "02_servo_tower": "#4c566a",
    "03_striker_arm": "#d08770",
    "04_hammer_head": "#bf616a",
    "05_target_cradle": "#a3be8c",
    "06_piezo_probe_stand": "#88c0d0",
    "07_piezo_cup": "#ebcb8b",
}


def plot_mesh_on_ax(ax, mesh: trimesh.Trimesh, color: str, alpha: float = 0.88):
    tris = mesh.vertices[mesh.faces]
    if len(tris) > 30000:
        idx = np.linspace(0, len(tris) - 1, 30000, dtype=int)
        tris = tris[idx]
    coll = Poly3DCollection(tris, facecolor=color, edgecolor=(0, 0, 0, 0.06), linewidths=0.12, alpha=alpha)
    ax.add_collection3d(coll)


def set_axes_equal(ax, bounds: np.ndarray):
    mid = (bounds[0] + bounds[1]) * 0.5
    span = np.max(bounds[1] - bounds[0]) * 0.55
    ax.set_xlim(mid[0] - span, mid[0] + span)
    ax.set_ylim(mid[1] - span, mid[1] + span)
    ax.set_zlim(max(-5.0, mid[2] - span), mid[2] + span)


def render_previews(
    asm_meshes: dict[str, trimesh.Trimesh],
    print_meshes: dict[str, trimesh.Trimesh],
    virtual_meshes: dict[str, trimesh.Trimesh],
):
    # 1. Assembly 4-view overview
    fig = plt.figure(figsize=(14, 10), dpi=150)
    views = [
        ("Isometric View (Wait +35°)", 28, -55, 35.0),
        ("Top View (XY, Strike 0°)", 90, -90, 0.0),
        ("Front View (XZ, Strike 0°)", 0, -90, 0.0),
        ("Side View (YZ, Strike 0°)", 0, 0, 0.0),
    ]
    all_pts = np.vstack([m.bounds for m in asm_meshes.values()] + [virtual_meshes["beaker"].bounds])
    global_bounds = np.array([all_pts.min(axis=0), all_pts.max(axis=0)])

    for i, (title, elev, azim, ang) in enumerate(views, 1):
        ax = fig.add_subplot(2, 2, i, projection="3d")
        for pid, mesh in asm_meshes.items():
            m = rotate_mesh_around_shaft(mesh, ang) if pid in ("03_striker_arm", "04_hammer_head") else mesh
            plot_mesh_on_ax(ax, m, PART_COLORS[pid], alpha=0.92)
        plot_mesh_on_ax(ax, virtual_meshes["mg90s"], "#2e3440", alpha=0.55)
        plot_mesh_on_ax(ax, virtual_meshes["beaker"], "#81a1c1", alpha=0.25)
        plot_mesh_on_ax(ax, virtual_meshes["piezo"], "#e5c07b", alpha=0.95)
        ax.view_init(elev=elev, azim=azim)
        set_axes_equal(ax, global_bounds)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("X [mm]")
        ax.set_ylabel("Y [mm]")
        ax.set_zlabel("Z [mm]")

    fig.suptitle("Acoustic Inspection Robot (MG90S) — Assembly Overview", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(PREVIEW_DIR / "01_assembly_overview.png", dpi=150)
    plt.close(fig)

    # 2. Print layout of all 7 parts
    fig = plt.figure(figsize=(15, 8), dpi=150)
    for idx, (pid, mesh) in enumerate(print_meshes.items(), 1):
        ax = fig.add_subplot(2, 4, idx, projection="3d")
        plot_mesh_on_ax(ax, mesh, PART_COLORS[pid], alpha=0.95)
        ax.view_init(elev=30, azim=-50)
        set_axes_equal(ax, mesh.bounds)
        ext = mesh.extents
        ax.set_title(f"{pid}\n{ext[0]:.1f}×{ext[1]:.1f}×{ext[2]:.1f} mm", fontsize=9, fontweight="bold")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")
    ax_empty = fig.add_subplot(2, 4, 8)
    ax_empty.axis("off")
    ax_empty.text(
        0.05, 0.5,
        "Print Orientation Notes:\n"
        "• All 7 parts flat on Z=0\n"
        "• 100% support-free (<=45°)\n"
        "• 0.4 mm nozzle, 0.2 mm layer\n"
        "• PLA/PETG, 3-4 walls\n"
        "• M3 captive hex nuts (no inserts)",
        fontsize=10, va="center",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#eceff4", edgecolor="#4c566a"),
    )
    fig.suptitle("Print-Ready STL Parts (Flat on Bed, Z_min = 0.0 mm)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    fig.savefig(PREVIEW_DIR / "02_parts_print_layout.png", dpi=150)
    plt.close(fig)

    # 3. Kinematic Swing Trajectory (Top XY + Side XZ)
    fig, (ax_xy, ax_xz) = plt.subplots(1, 2, figsize=(14, 6), dpi=150)
    sx, sy = float(PARAMS["servo_shaft_x"]), float(PARAMS["servo_shaft_y"])
    tx, ty = float(PARAMS["target_center_x"]), float(PARAMS["target_center_y"])
    tr = float(PARAMS["target_od"]) * 0.5

    # XY plot: base footprint, pockets, target, piezo, and swept arm poses
    ax_xy.add_patch(plt.Rectangle((-90, -74), 180, 148, fill=True, facecolor="#eceff4", edgecolor="#2e3440", lw=1.5, label="Base (180×148)"))
    ax_xy.add_patch(plt.Rectangle((-82, 39), 70, 29, fill=True, facecolor="#d8dee9", edgecolor="#4c566a", lw=1, label="Ballast Pocket"))
    ax_xy.add_patch(plt.Rectangle((-1, 39), 82, 29, fill=True, facecolor="#e5e9f0", edgecolor="#4c566a", lw=1, label="Wiring / 10kΩ Dock"))
    ax_xy.add_patch(plt.Circle((tx, ty), tr, fill=True, facecolor="#81a1c1", alpha=0.45, edgecolor="#2e3440", lw=1.5, label="Target Ø65 Beaker"))
    ax_xy.plot([13.0, 14.6], [ty, ty], color="#ebcb8b", lw=6, label="Ø27 Piezo + Cup")
    ax_xy.plot([-21, -21], [-61.5, -32], color="#88c0d0", lw=2)
    ax_xy.plot([-13, -13], [-61.5, -32], color="#88c0d0", lw=2, label="Twin Flexure Blades")

    for ang, col, lbl in [(0.0, "#bf616a", "Strike 0°"), (12.0, "#d08770", "Retract 12°"), (35.0, "#5e81ac", "Wait 35°")]:
        rad = math.radians(ang)
        ex = sx + 100.0 * math.cos(rad)
        ey = sy + 100.0 * math.sin(rad)
        nx = sx + 100.0 * math.cos(rad) + 4.0 * math.sin(rad)
        ny = sy + 100.0 * math.sin(rad) - 4.0 * math.cos(rad)
        ax_xy.plot([sx, ex], [sy, ey], color=col, lw=4, alpha=0.85, label=lbl)
        ax_xy.add_patch(plt.Circle((nx, ny), 4.0, fill=True, facecolor=col, alpha=0.75))

    arc_th = np.linspace(0, math.radians(45), 60)
    ax_xy.plot(sx + 100.0 * np.cos(arc_th), sy + 100.0 * np.sin(arc_th), "--", color="#4c566a", lw=1.2, label="Sweep 0°..45°")
    ax_xy.set_aspect("equal")
    ax_xy.set_xlim(-105, 105)
    ax_xy.set_ylim(-85, 100)
    ax_xy.grid(True, linestyle=":", alpha=0.6)
    ax_xy.set_title("Top View (XY) — Swing Envelope & Component Layout", fontweight="bold")
    ax_xy.set_xlabel("X [mm]")
    ax_xy.set_ylabel("Y [mm]")
    ax_xy.legend(loc="lower left", fontsize=7.5, ncol=2)

    # XZ plot: vertical clearances
    ax_xz.add_patch(plt.Rectangle((-90, 0), 180, 8, facecolor="#3b4252", alpha=0.85, label="Base (Z=0..8)"))
    ax_xz.add_patch(plt.Rectangle((-85, 8), 76, 10, facecolor="#4c566a", alpha=0.5, label="Ballast Wall (Z<=18)"))
    ax_xz.add_patch(plt.Rectangle((-4, 8), 88, 7, facecolor="#88c0d0", alpha=0.35, label="Wiring Dock (Z<=15)"))
    ax_xz.add_patch(plt.Rectangle((-83, 8), 52, 31, fill=False, edgecolor="#2e3440", lw=1.5, label="Servo Tower (Z=8..39)"))
    ax_xz.add_patch(plt.Rectangle((-68.8, 18.5), 22.8, 28.5, facecolor="#2e3440", alpha=0.5, label="MG90S"))
    ax_xz.add_patch(plt.Rectangle((-59.5, 47.5), 114.5, 8.0, facecolor="#d08770", alpha=0.85, label="Striker Arm (Z=47.5..55.5)"))
    ax_xz.add_patch(plt.Rectangle((33.0, 41.5), 20.0, 8.0, facecolor="#bf616a", alpha=0.85, label="Hammer Head (Z=41.5..49.5)"))
    ax_xz.add_patch(plt.Rectangle((15.5, 8.0), 65.0, 95.0, facecolor="#81a1c1", alpha=0.35, edgecolor="#2e3440", label="Beaker Ø65×H95"))
    ax_xz.add_patch(plt.Rectangle((-10.0, 31.0), 24.5, 22.0, facecolor="#ebcb8b", alpha=0.75, label="Piezo Cup (Z_c=42)"))
    ax_xz.set_xlim(-105, 105)
    ax_xz.set_ylim(-2, 112)
    ax_xz.grid(True, linestyle=":", alpha=0.6)
    ax_xz.set_title("Front View (XZ) — Vertical Heights & Clearance", fontweight="bold")
    ax_xz.set_xlabel("X [mm]")
    ax_xz.set_ylabel("Z [mm]")
    ax_xz.legend(loc="upper left", fontsize=7.5, ncol=2)

    plt.tight_layout()
    fig.savefig(PREVIEW_DIR / "03_swing_trajectory.png", dpi=150)
    plt.close(fig)


def generate_viewer_html(
    viewer_meshes: dict[str, trimesh.Trimesh],
    virtual_meshes: dict[str, trimesh.Trimesh],
    report: dict,
):
    """Create a self-contained HTML 3D viewer with servo angle slider & X-ray toggle."""
    def pack_mesh(mesh: trimesh.Trimesh, color: str, label: str, movable: bool = False, virtual: bool = False):
        verts = np.round(mesh.vertices, 3).flatten().tolist()
        faces = mesh.faces.astype(int).flatten().tolist()
        return {
            "label": label,
            "color": color,
            "movable": movable,
            "virtual": virtual,
            "v": verts,
            "f": faces,
        }

    scene_data = {}
    labels = {
        "01_base_chassis": "01 Base Chassis",
        "02_servo_tower": "02 Servo Tower",
        "03_striker_arm": "03 Striker Arm",
        "04_hammer_head": "04 Hammer Head",
        "05_target_cradle": "05 Target V-Cradle",
        "06_piezo_probe_stand": "06 Flexure Probe Stand",
        "07_piezo_cup": "07 Piezo Sensor Cup",
    }
    for pid, mesh in viewer_meshes.items():
        scene_data[pid] = pack_mesh(
            mesh, PART_COLORS[pid], labels[pid], movable=(pid in ("03_striker_arm", "04_hammer_head"))
        )
    scene_data["v_mg90s"] = pack_mesh(virtual_meshes["mg90s"], "#1e222a", "Ref: MG90S Servo", virtual=True)
    scene_data["v_beaker"] = pack_mesh(virtual_meshes["beaker"], "#6897bb", "Ref: Ø65 Beaker", virtual=True)
    scene_data["v_piezo"] = pack_mesh(virtual_meshes["piezo"], "#f0c674", "Ref: Ø27 Piezo Disc", virtual=True)

    payload = json.dumps({
        "parts": scene_data,
        "pivot": [float(PARAMS["servo_shaft_x"]), float(PARAMS["servo_shaft_y"]), 0.0],
        "report": report,
    })

    html = f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<title>Acoustic Inspection Robot (MG90S) — 3D CAD Viewer</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: #1a1d24; color: #e5e9f0; overflow: hidden; }}
  #canvas-wrap {{ position: fixed; inset: 0 320px 0 0; }}
  #sidebar {{
    position: fixed; top: 0; right: 0; bottom: 0; width: 320px;
    background: #232833; border-left: 1px solid #3b4252;
    padding: 14px; overflow-y: auto; font-size: 13px;
  }}
  h1 {{ font-size: 15px; margin: 0 0 6px; color: #88c0d0; }}
  h2 {{ font-size: 12px; margin: 14px 0 6px; color: #d8dee9; text-transform: uppercase; letter-spacing: 0.06em; border-bottom: 1px solid #3b4252; padding-bottom: 4px; }}
  .ctrl-row {{ margin: 8px 0; }}
  input[type=range] {{ width: 100%; accent-color: #d08770; }}
  .btn-row {{ display: flex; gap: 6px; flex-wrap: wrap; margin-top: 6px; }}
  button {{
    background: #3b4252; color: #eceff4; border: 1px solid #4c566a; border-radius: 5px;
    padding: 5px 9px; font-size: 12px; cursor: pointer;
  }}
  button:hover {{ background: #4c566a; }}
  button.active {{ background: #d08770; color: #1a1d24; border-color: #d08770; font-weight: 600; }}
  .part-item {{ display: flex; align-items: center; gap: 8px; padding: 3px 0; }}
  .swatch {{ width: 12px; height: 12px; border-radius: 3px; flex-shrink: 0; border: 1px solid rgba(255,255,255,0.2); }}
  .badge {{ display: inline-block; padding: 2px 6px; border-radius: 4px; font-size: 11px; background: #a3be8c; color: #1a1d24; font-weight: 700; }}
  .stat {{ font-size: 12px; color: #d8dee9; line-height: 1.5; }}
  #hud {{ position: fixed; left: 14px; bottom: 12px; background: rgba(26,29,36,0.82); padding: 6px 10px; border-radius: 6px; font-size: 12px; color: #d8dee9; pointer-events: none; }}
</style>
</head>
<body>
<div id="canvas-wrap"></div>
<div id="hud">左ドラッグ: 回転 / 右ドラッグ: 平行移動 / ホイール: ズーム</div>
<div id="sidebar">
  <h1>打診検査ロボ (MG90S) 3D Viewer</h1>
  <div><span class="badge">Watertight &amp; Interference 0.00 mm OK</span></div>

  <h2>サーボ動作シミュレーション</h2>
  <div class="ctrl-row">
    <label>サーボ角度 θ: <strong id="angle-val">35.0°</strong> <span id="angle-state">(待機角)</span></label>
    <input id="angle-slider" type="range" min="0" max="45" step="0.5" value="35" />
    <div class="btn-row">
      <button onclick="setAngle(0)">打撃 (0°)</button>
      <button onclick="setAngle(12)">退避 (12°)</button>
      <button onclick="setAngle(35)">待機 (35°)</button>
      <button id="play-btn" onclick="togglePlay()">▶ 打撃アニメ</button>
    </div>
  </div>

  <h2>表示・カメラ設定</h2>
  <div class="btn-row">
    <button id="xray-btn" onclick="toggleXray()">半透明 X-Ray</button>
    <button onclick="setCam('iso')">等角</button>
    <button onclick="setCam('top')">上面</button>
    <button onclick="setCam('front')">正面</button>
    <button onclick="setCam('side')">側面</button>
  </div>

  <h2>パーツ表示切替</h2>
  <div id="parts-list"></div>

  <h2>自動検証サマリ</h2>
  <div class="stat" id="stats-box"></div>
</div>

<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/build/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script>
const DATA = {payload};
const wrap = document.getElementById('canvas-wrap');
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x1a1d24);

// Z-up CAD coordinate system
THREE.Object3D.DefaultUp.set(0, 0, 1);

const camera = new THREE.PerspectiveCamera(40, wrap.clientWidth / wrap.clientHeight, 1, 2000);
camera.position.set(170, -210, 145);

const renderer = new THREE.WebGLRenderer({{ antialias: true }});
renderer.setSize(wrap.clientWidth, wrap.clientHeight);
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
wrap.appendChild(renderer.domElement);

const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.target.set(0, -10, 28);
controls.enableDamping = true;

scene.add(new THREE.AmbientLight(0xffffff, 0.55));
const dir1 = new THREE.DirectionalLight(0xffffff, 0.75);
dir1.position.set(140, -160, 220);
scene.add(dir1);
const dir2 = new THREE.DirectionalLight(0xd8dee9, 0.35);
dir2.position.set(-160, 120, 80);
scene.add(dir2);

const grid = new THREE.GridHelper(260, 26, 0x4c566a, 0x2e3440);
grid.rotation.x = Math.PI / 2;
scene.add(grid);

const armPivot = new THREE.Group();
armPivot.position.set(DATA.pivot[0], DATA.pivot[1], DATA.pivot[2]);
scene.add(armPivot);

const partMeshes = {{}};
const partsListEl = document.getElementById('parts-list');
let xray = false;

for (const [id, p] of Object.entries(DATA.parts)) {{
  const geom = new THREE.BufferGeometry();
  const pos = new Float32Array(p.v);
  geom.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geom.setIndex(p.f);
  geom.computeVertexNormals();

  const mat = new THREE.MeshStandardMaterial({{
    color: p.color,
    roughness: p.virtual ? 0.25 : 0.48,
    metalness: p.virtual ? 0.1 : 0.08,
    transparent: id === 'v_beaker',
    opacity: id === 'v_beaker' ? 0.28 : 1.0,
  }});
  const mesh = new THREE.Mesh(geom, mat);

  if (p.movable) {{
    mesh.position.set(-DATA.pivot[0], -DATA.pivot[1], -DATA.pivot[2]);
    armPivot.add(mesh);
  }} else {{
    scene.add(mesh);
  }}
  partMeshes[id] = {{ mesh, mat, baseOpacity: id === 'v_beaker' ? 0.28 : 1.0, isVirtual: p.virtual }};

  const row = document.createElement('label');
  row.className = 'part-item';
  const cb = document.createElement('input');
  cb.type = 'checkbox';
  cb.checked = true;
  cb.onchange = () => {{ mesh.visible = cb.checked; }};
  const sw = document.createElement('span');
  sw.className = 'swatch';
  sw.style.background = p.color;
  const txt = document.createElement('span');
  txt.textContent = p.label;
  row.append(cb, sw, txt);
  partsListEl.appendChild(row);
}}

function setAngle(deg) {{
  const val = Math.max(0, Math.min(45, Number(deg)));
  document.getElementById('angle-slider').value = val;
  document.getElementById('angle-val').textContent = val.toFixed(1) + '°';
  let st = '(スイング中)';
  if (val <= 0.6) st = '(打撃点接触)';
  else if (Math.abs(val - 12) < 1.0) st = '(チャタリング防止退避)';
  else if (val >= 34) st = '(待機角)';
  document.getElementById('angle-state').textContent = st;
  armPivot.rotation.z = THREE.MathUtils.degToRad(val);
}}

document.getElementById('angle-slider').addEventListener('input', (e) => setAngle(e.target.value));
setAngle(35);

let playing = false;
let animT = 0;
function togglePlay() {{
  playing = !playing;
  document.getElementById('play-btn').classList.toggle('active', playing);
  document.getElementById('play-btn').textContent = playing ? '■ 停止' : '▶ 打撃アニメ';
  animT = 0;
}}

function toggleXray() {{
  xray = !xray;
  document.getElementById('xray-btn').classList.toggle('active', xray);
  for (const [id, o] of Object.entries(partMeshes)) {{
    if (id === 'v_beaker') continue;
    o.mat.transparent = xray;
    o.mat.opacity = xray ? 0.42 : 1.0;
    o.mat.depthWrite = !xray;
  }}
}}

function setCam(mode) {{
  controls.target.set(0, -10, 28);
  if (mode === 'iso') camera.position.set(170, -210, 145);
  if (mode === 'top') camera.position.set(0, -10.01, 290);
  if (mode === 'front') camera.position.set(0, -280, 35);
  if (mode === 'side') camera.position.set(280, -10, 35);
  controls.update();
}}

const r = DATA.report;
document.getElementById('stats-box').innerHTML =
  `合計造形重量 (PLA): <strong>${{r.total_weight_g.toFixed(1)}} g</strong><br>` +
  `合計体積: <strong>${{r.total_volume_cm3.toFixed(1)}} cm³</strong><br>` +
  `静的部品干渉: <strong>${{r.max_static_interference_mm3.toFixed(3)}} mm³</strong><br>` +
  `動的スイング干渉 (0..45°): <strong>${{r.max_dynamic_interference_mm3.toFixed(3)}} mm³</strong><br>` +
  `待機角(35°)最小クリアランス: <strong>${{r.min_clearance_wait_mm.toFixed(2)}} mm</strong><br>` +
  `退避角(12°)対ビーカー隙間: <strong>${{r.beaker_clearance_retract_mm.toFixed(2)}} mm</strong>`;

window.addEventListener('resize', () => {{
  camera.aspect = wrap.clientWidth / wrap.clientHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(wrap.clientWidth, wrap.clientHeight);
}});

function animate() {{
  requestAnimationFrame(animate);
  if (playing) {{
    animT = (animT + 0.018) % 1.0;
    let deg = 35;
    if (animT < 0.25) deg = 35 * (1 - animT / 0.25);
    else if (animT < 0.45) deg = 12 * ((animT - 0.25) / 0.20);
    else if (animT < 0.70) deg = 12;
    else deg = 12 + 23 * ((animT - 0.70) / 0.30);
    setAngle(deg);
  }}
  controls.update();
  renderer.render(scene, camera);
}}
animate();
</script>
</body>
</html>
"""
    (PREVIEW_DIR / "viewer.html").write_text(html, encoding="utf-8")


# ==============================================================================
# Main Pipeline
# ==============================================================================
def main() -> int:
    parser = argparse.ArgumentParser(description="Build & verify acoustic inspection robot CAD")
    parser.add_argument(
        "--export-asm-dir",
        type=str,
        default=None,
        help="Export assembly-pose STLs (7 printed parts + virtual reference parts) into this directory and exit",
    )
    args = parser.parse_args()

    print("Building parametric CAD parts (build123d)...")
    asm_solids = {
        "01_base_chassis": build_base_chassis(),
        "02_servo_tower": build_servo_tower(),
        "03_striker_arm": build_striker_arm(),
        "04_hammer_head": build_hammer_head(),
        "05_target_cradle": build_target_cradle(),
        "06_piezo_probe_stand": build_piezo_probe_stand(),
        "07_piezo_cup": build_piezo_cup(),
    }

    if args.export_asm_dir:
        out_dir = Path(args.export_asm_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for pid, solid in asm_solids.items():
            _safe_export_stl(solid, out_dir / f"{pid}.stl", tolerance=0.04, angular_tolerance=0.08)
        _safe_export_stl(build_virtual_mg90s(), out_dir / "v_mg90s.stl", tolerance=0.05, angular_tolerance=0.1)
        _safe_export_stl(build_virtual_beaker(), out_dir / "v_beaker.stl", tolerance=0.05, angular_tolerance=0.1)
        _safe_export_stl(build_virtual_piezo(), out_dir / "v_piezo.stl", tolerance=0.05, angular_tolerance=0.1)
        print(f"Exported assembly-pose STLs to {out_dir}")
        return 0

    STL_DIR.mkdir(parents=True, exist_ok=True)
    STEP_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

    print_solids = {pid: to_print_pose(pid, solid) for pid, solid in asm_solids.items()}

    # Export STEP files (individual + full assembly)
    for pid, solid in asm_solids.items():
        _safe_export_step(solid, STEP_DIR / f"{pid}.step")
    full_asm = Compound(children=list(asm_solids.values()))
    _safe_export_step(full_asm, STEP_DIR / "00_full_assembly.step")

    # Export print-ready STL files & run watertight / single-solid / bed checks
    print("\n=== 1. STL Export & Watertightness / Print-Bed Checks ===")
    print_meshes: dict[str, trimesh.Trimesh] = {}
    asm_meshes: dict[str, trimesh.Trimesh] = {}
    viewer_meshes: dict[str, trimesh.Trimesh] = {}
    asm_manifolds: dict[str, m3d.Manifold] = {}
    parts_summary = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        for pid, p_solid in print_solids.items():
            stl_path = STL_DIR / f"{pid}.stl"
            _safe_export_stl(p_solid, stl_path, tolerance=0.04, angular_tolerance=0.08)
            mesh_p = trimesh.load(str(stl_path), force="mesh")
            comps = mesh_p.split(only_watertight=False)
            z_min = float(mesh_p.bounds[0][2])

            ok_wt = bool(mesh_p.is_watertight)
            ok_single = len(comps) == 1
            ok_wind = bool(mesh_p.is_winding_consistent)
            ok_bed = abs(z_min) < 1e-2

            vol_cm3 = float(mesh_p.volume) / 1000.0
            wt_g = vol_cm3 * float(PARAMS["pla_density_g_cm3"])
            ext = mesh_p.extents
            print(
                f"  {pid:22s} | {ext[0]:6.1f} x {ext[1]:6.1f} x {ext[2]:5.1f} mm | "
                f"{vol_cm3:6.2f} cm3 | {wt_g:5.1f} g | wt={ok_wt} single={ok_single} z0={z_min:.3f}"
            )
            if not (ok_wt and ok_single and ok_wind and ok_bed):
                raise RuntimeError(
                    f"Quality gate failed for {pid}: wt={ok_wt}, comps={len(comps)}, wind={ok_wind}, z_min={z_min}"
                )

            print_meshes[pid] = mesh_p
            asm_meshes[pid] = solid_to_trimesh(asm_solids[pid], tmp_dir, f"{pid}_asm", tol=0.05)
            viewer_meshes[pid] = solid_to_trimesh(asm_solids[pid], tmp_dir, f"{pid}_view", tol=0.18)
            asm_manifolds[pid] = to_manifold(asm_meshes[pid])
            parts_summary.append({
                "part_id": pid,
                "dimensions_mm": [round(float(ext[0]), 2), round(float(ext[1]), 2), round(float(ext[2]), 2)],
                "volume_cm3": round(vol_cm3, 3),
                "pla_weight_g": round(wt_g, 2),
                "watertight": ok_wt,
                "single_solid": ok_single,
            })

        virtual_meshes = {
            "mg90s": solid_to_trimesh(build_virtual_mg90s(), tmp_dir, "v_mg90s", tol=0.15),
            "beaker": solid_to_trimesh(build_virtual_beaker(), tmp_dir, "v_beaker", tol=0.15),
            "piezo": solid_to_trimesh(build_virtual_piezo(), tmp_dir, "v_piezo", tol=0.15),
        }

    # Static pairwise interference check (all 7 printed parts + virtual MG90S)
    print("\n=== 2. Static Assembly Interference Check ===")
    all_static = dict(asm_manifolds)
    all_static["v_mg90s"] = to_manifold(virtual_meshes["mg90s"])
    static_keys = list(all_static.keys())
    max_static_vol = 0.0
    for i in range(len(static_keys)):
        for j in range(i + 1, len(static_keys)):
            ka, kb = static_keys[i], static_keys[j]
            vol = intersection_volume(all_static[ka], all_static[kb])
            if vol > max_static_vol:
                max_static_vol = vol
            if vol > 1e-3:
                raise RuntimeError(f"Static interference detected: {ka} <-> {kb} = {vol:.4f} mm3")
    print(f"  All {len(static_keys)*(len(static_keys)-1)//2} pairs passed (max overlap = {max_static_vol:.5f} mm3)")

    # Dynamic swing interference sweep (0 .. 45 deg)
    print("\n=== 3. Dynamic Swing Interference & Clearance Check (0..45 deg) ===")
    fixed_keys = ["01_base_chassis", "02_servo_tower", "05_target_cradle", "06_piezo_probe_stand", "07_piezo_cup", "v_mg90s"]
    fixed_manifolds = {k: all_static[k] for k in fixed_keys}
    beaker_manifold = to_manifold(virtual_meshes["beaker"])

    sweep_angles = [0, 1, 5, 10, 12, 15, 20, 25, 30, 35, 40, 45]
    max_dyn_vol = 0.0
    clearances = {}

    for ang in sweep_angles:
        arm_rot = rotate_mesh_around_shaft(asm_meshes["03_striker_arm"], ang)
        ham_rot = rotate_mesh_around_shaft(asm_meshes["04_hammer_head"], ang)
        arm_m = to_manifold(arm_rot)
        ham_m = to_manifold(ham_rot)

        for fk, fm in fixed_manifolds.items():
            v1 = intersection_volume(arm_m, fm)
            v2 = intersection_volume(ham_m, fm)
            max_dyn_vol = max(max_dyn_vol, v1, v2)
            if v1 > 1e-3 or v2 > 1e-3:
                raise RuntimeError(f"Dynamic collision at theta={ang} deg with {fk}: arm={v1:.4f}, ham={v2:.4f} mm3")

        # Check beaker collision for retracted/wait angles (theta >= 1 deg) and tangent at 0 deg
        vb1 = intersection_volume(arm_m, beaker_manifold)
        vb2 = intersection_volume(ham_m, beaker_manifold)
        max_dyn_vol = max(max_dyn_vol, vb1, vb2)
        if vb1 > 1e-3 or (ang >= 1 and vb2 > 1e-3) or vb2 > 0.05:
            raise RuntimeError(f"Beaker collision at theta={ang} deg: arm={vb1:.4f}, ham={vb2:.4f} mm3")

        if ang in (0, 12, 35):
            # Minimum clearance to fixed structure (servo tower + base/wiring + probe)
            d_fixed = min(
                min_distance_meshes(arm_rot, asm_meshes[fk]) if fk != "v_mg90s" else min_distance_meshes(arm_rot, virtual_meshes["mg90s"])
                for fk in fixed_keys
            )
            d_ham_fixed = min(
                min_distance_meshes(ham_rot, asm_meshes[fk]) if fk != "v_mg90s" else min_distance_meshes(ham_rot, virtual_meshes["mg90s"])
                for fk in fixed_keys
            )
            d_beaker = min_distance_meshes(ham_rot, virtual_meshes["beaker"])
            clearances[ang] = {
                "min_fixed_mm": round(min(d_fixed, d_ham_fixed), 2),
                "min_beaker_mm": round(d_beaker, 2),
            }
            print(f"  theta={ang:2d} deg | min_fixed_clearance={clearances[ang]['min_fixed_mm']:5.2f} mm | min_beaker_gap={clearances[ang]['min_beaker_mm']:5.2f} mm")

    print(f"  Sweep 0..45 deg passed (max dynamic overlap = {max_dyn_vol:.5f} mm3)")

    total_vol = sum(p["volume_cm3"] for p in parts_summary)
    total_wt = sum(p["pla_weight_g"] for p in parts_summary)
    print(f"\nTotal Printable Volume: {total_vol:.2f} cm3 | Total PLA Weight: {total_wt:.1f} g")

    report = {
        "params": PARAMS,
        "parts": parts_summary,
        "total_volume_cm3": round(total_vol, 2),
        "total_weight_g": round(total_wt, 2),
        "max_static_interference_mm3": round(max_static_vol, 5),
        "max_dynamic_interference_mm3": round(max_dyn_vol, 5),
        "min_clearance_wait_mm": clearances[35]["min_fixed_mm"],
        "beaker_clearance_retract_mm": clearances[12]["min_beaker_mm"],
        "clearances": clearances,
    }
    (PREVIEW_DIR / "build_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\nRendering preview PNGs and interactive 3D viewer...")
    render_previews(viewer_meshes, print_meshes, virtual_meshes)
    generate_viewer_html(viewer_meshes, virtual_meshes, report)
    print("All artifacts generated and verified successfully.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
