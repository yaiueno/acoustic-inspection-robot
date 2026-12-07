"""
Blender Headless Studio Renderer for Acoustic Inspection Robot (MG90S).

Usage:
  blender.exe --background --python cad/render_blender_video.py
  (or `python cad/render_blender_video.py` if `bpy` is installed in Python)

Outputs:
  - preview/acoustic_robot.blend
  - preview/blender_hero.png
  - preview/demo_video.mp4
"""

from __future__ import annotations

import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import bpy
from mathutils import Vector

ROOT_DIR = Path(__file__).resolve().parent.parent
CAD_SCRIPT = ROOT_DIR / "cad" / "build_chassis.py"
PREVIEW_DIR = ROOT_DIR / "preview"
VENV_PYTHON = ROOT_DIR / ".venv" / "Scripts" / "python.exe"


# Assembly color palette & material presets
PART_STYLES = {
    "01_base_chassis":      ((0.18, 0.21, 0.27, 1.0), 0.45, 0.05, 1.0),
    "02_servo_tower":       ((0.25, 0.29, 0.36, 1.0), 0.40, 0.05, 1.0),
    "03_striker_arm":       ((0.82, 0.44, 0.28, 1.0), 0.32, 0.08, 1.0),
    "04_hammer_head":       ((0.76, 0.22, 0.26, 1.0), 0.30, 0.08, 1.0),
    "05_target_cradle":     ((0.46, 0.65, 0.40, 1.0), 0.42, 0.05, 1.0),
    "06_piezo_probe_stand": ((0.35, 0.62, 0.74, 1.0), 0.38, 0.05, 1.0),
    "07_piezo_cup":         ((0.85, 0.68, 0.28, 1.0), 0.35, 0.10, 1.0),
    "v_mg90s":              ((0.08, 0.09, 0.11, 1.0), 0.28, 0.25, 1.0),
    "v_piezo":              ((0.88, 0.72, 0.26, 1.0), 0.20, 0.85, 1.0),
    "v_beaker":             ((0.72, 0.88, 0.98, 1.0), 0.08, 0.00, 0.28),
}


def export_assembly_stls(ascii_dir: str) -> Path:
    """Export assembly-pose STLs into an ASCII directory."""
    out_dir = Path(ascii_dir) / "asm_stl"
    out_dir.mkdir(parents=True, exist_ok=True)
    py_exe = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable
    res = subprocess.run(
        [py_exe, str(CAD_SCRIPT), "--export-asm-dir", str(out_dir)],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"CAD export failed:\n{res.stdout}\n{res.stderr}")
    return out_dir


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_stl(filepath: Path, name: str) -> bpy.types.Object:
    before = set(bpy.data.objects)
    if hasattr(bpy.ops.wm, "stl_import"):
        bpy.ops.wm.stl_import(filepath=str(filepath))
    else:
        bpy.ops.import_mesh.stl(filepath=str(filepath))
    added = [obj for obj in bpy.data.objects if obj not in before]
    if not added:
        raise RuntimeError(f"Failed to import STL: {filepath}")
    obj = added[0]
    obj.name = name
    return obj


def set_bsdf_input(bsdf, names: tuple[str, ...], value):
    for n in names:
        if n in bsdf.inputs:
            bsdf.inputs[n].default_value = value
            return


def make_material(name: str, rgba: tuple[float, float, float, float], roughness: float, metallic: float, alpha: float = 1.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf:
        set_bsdf_input(bsdf, ("Base Color",), rgba)
        set_bsdf_input(bsdf, ("Roughness",), roughness)
        set_bsdf_input(bsdf, ("Metallic",), metallic)
        if alpha < 0.99:
            set_bsdf_input(bsdf, ("Alpha",), alpha)
            set_bsdf_input(bsdf, ("Transmission Weight", "Transmission"), 0.55)
            set_bsdf_input(bsdf, ("IOR",), 1.47)
    if alpha < 0.99 and hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"
    return mat


def make_emissive_material(name: str, rgb: tuple[float, float, float], strength: float = 4.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf:
        set_bsdf_input(bsdf, ("Base Color",), (*rgb, 1.0))
        set_bsdf_input(bsdf, ("Emission Color", "Emission"), (*rgb, 1.0))
        set_bsdf_input(bsdf, ("Emission Strength",), strength)
        set_bsdf_input(bsdf, ("Alpha",), 0.85)
    if hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"
    return mat


def add_area_light(name: str, loc: tuple[float, float, float], target: tuple[float, float, float], energy: float, size: float, color=(1.0, 1.0, 1.0)):
    ldata = bpy.data.lights.new(name=name, type="AREA")
    ldata.energy = energy
    ldata.size = size
    ldata.color = color
    lobj = bpy.data.objects.new(name=name, object_data=ldata)
    bpy.context.scene.collection.objects.link(lobj)
    lobj.location = Vector(loc)
    direction = Vector(target) - Vector(loc)
    lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return lobj


def setup_scene(asm_dir: Path):
    clear_scene()
    scene = bpy.context.scene

    # World background (clean dark studio slate)
    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.045, 0.055, 0.075, 1.0)
        bg.inputs[1].default_value = 1.0

    # Studio desk floor at Z = -0.15
    bpy.ops.mesh.primitive_plane_add(size=1200.0, location=(0.0, -10.0, -0.15))
    floor = bpy.context.active_object
    floor.name = "StudioDeskFloor"
    floor.data.materials.append(make_material("Mat_Floor", (0.10, 0.11, 0.14, 1.0), 0.55, 0.05))

    # Import CAD parts & apply materials
    imported = {}
    for pid, (rgba, rough, metal, alpha) in PART_STYLES.items():
        stl_file = asm_dir / f"{pid}.stl"
        if not stl_file.exists():
            continue
        obj = import_stl(stl_file, pid)
        mat = make_material(f"Mat_{pid}", rgba, rough, metal, alpha)
        if obj.data.materials:
            obj.data.materials[0] = mat
        else:
            obj.data.materials.append(mat)
        # Smooth shading for curved faces where appropriate
        if pid in ("v_beaker", "v_piezo", "07_piezo_cup", "04_hammer_head"):
            for poly in obj.data.polygons:
                poly.use_smooth = True
        imported[pid] = obj

    # Add inner water column inside beaker (50% fill -> H=44 mm, Z=10..54)
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=30.0, depth=44.0, location=(48.0, -26.5, 32.0))
    water = bpy.context.active_object
    water.name = "BeakerWater"
    water.data.materials.append(make_material("Mat_Water", (0.14, 0.52, 0.88, 1.0), 0.12, 0.0, 0.45))

    # Add servo pivot Empty at (-52.0, +14.0, 0.0) and parent arm + hammer head to it
    pivot = bpy.data.objects.new("ServoPivot", None)
    scene.collection.objects.link(pivot)
    pivot_vec = Vector((-52.0, 14.0, 0.0))
    pivot.location = pivot_vec

    for movable_id in ("03_striker_arm", "04_hammer_head"):
        obj = imported[movable_id]
        obj.parent = pivot
        obj.location = -pivot_vec

    # Add animated acoustic ripple rings at beaker impact height (Z = 45.5)
    ripples = []
    for idx in range(2):
        bpy.ops.mesh.primitive_torus_add(
            major_radius=33.0, minor_radius=0.85, major_segments=64, minor_segments=12,
            location=(48.0, -26.5, 45.5 + idx * 5.0)
        )
        ring = bpy.context.active_object
        ring.name = f"AcousticRipple_{idx}"
        ring.data.materials.append(make_emissive_material(f"Mat_Ripple_{idx}", (0.35, 0.85, 1.0), 5.0))
        ring.scale = (0.01, 0.01, 0.01)
        ring.hide_render = True
        ripples.append(ring)

    # 3-Point Studio Lighting (scaled for mm coordinates: 1 unit = 1 mm)
    target_center = (0.0, -5.0, 38.0)
    add_area_light("KeyLight", (220.0, -260.0, 320.0), target_center, energy=1.8e6, size=240.0, color=(1.0, 0.97, 0.93))
    add_area_light("FillLight", (-240.0, -170.0, 200.0), target_center, energy=8.5e5, size=280.0, color=(0.82, 0.90, 1.0))
    add_area_light("RimLight", (-40.0, 280.0, 230.0), target_center, energy=1.2e6, size=220.0, color=(0.95, 0.98, 1.0))

    # Camera + Target Empty
    cam_target = bpy.data.objects.new("CamTarget", None)
    scene.collection.objects.link(cam_target)
    cam_target.location = Vector(target_center)

    cam_data = bpy.data.cameras.new("MainCamera")
    cam_data.lens = 34.0
    cam_data.clip_start = 1.0
    cam_data.clip_end = 4000.0
    cam_obj = bpy.data.objects.new("MainCamera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    track = cam_obj.constraints.new(type="TRACK_TO")
    track.target = cam_target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    # Keyframe animation: 120 frames @ 24 fps (5.0 seconds)
    scene.frame_start = 1
    scene.frame_end = 120
    scene.render.fps = 24

    # Servo angle timeline (deg -> radians around Z)
    servo_keys = [
        (1, 35.0),
        (22, 35.0),   # Wait pose
        (30, 0.0),    # Strike #1 impact!
        (35, 12.0),   # Fast retract (prevent double hit)
        (44, 12.0),
        (60, 35.0),   # Return to wait
        (68, 35.0),
        (76, 0.0),    # Strike #2 impact!
        (81, 12.0),   # Fast retract
        (90, 12.0),
        (108, 35.0),  # Return to wait
        (120, 35.0),
    ]
    for f, deg in servo_keys:
        pivot.rotation_euler = (0.0, 0.0, math.radians(deg))
        pivot.keyframe_insert(data_path="rotation_euler", frame=f)

    # Smooth Bezier / Crisp strike interpolation
    if pivot.animation_data and pivot.animation_data.action and hasattr(pivot.animation_data.action, "fcurves"):
        for fcurve in pivot.animation_data.action.fcurves:
            for kp in fcurve.keyframe_points:
                kp.interpolation = "BEZIER"

    # Camera smooth orbital sweep showing overall chassis -> strike -> piezo probe -> servo tower
    cam_keys = [
        (1,   (215.0, -255.0, 180.0)),
        (30,  (195.0, -215.0, 160.0)),
        (60,  (65.0,  -275.0, 145.0)),
        (90,  (-200.0, -230.0, 170.0)),
        (120, (215.0, -255.0, 180.0)),
    ]
    for f, loc in cam_keys:
        cam_obj.location = Vector(loc)
        cam_obj.keyframe_insert(data_path="location", frame=f)

    # Acoustic ripple pulses triggered at impact frames 30 and 76
    for pulse_start in (30, 76):
        for idx, ring in enumerate(ripples):
            delay = idx * 3
            f0 = pulse_start + delay
            f_end = f0 + 18
            ring.hide_render = True
            ring.scale = (1.0, 1.0, 1.0)
            ring.keyframe_insert(data_path="hide_render", frame=f0 - 1)
            ring.keyframe_insert(data_path="scale", frame=f0 - 1)

            ring.hide_render = False
            ring.scale = (1.0, 1.0, 1.0)
            ring.keyframe_insert(data_path="hide_render", frame=f0)
            ring.keyframe_insert(data_path="scale", frame=f0)

            ring.scale = (1.45, 1.45, 1.0)
            ring.keyframe_insert(data_path="scale", frame=f_end)

            ring.hide_render = True
            ring.keyframe_insert(data_path="hide_render", frame=f_end + 1)

    return scene


def configure_render_engine(scene, test_png: Path) -> str:
    """Pick fastest working engine (EEVEE_NEXT/EEVEE if headless-capable, else Cycles CPU)."""
    engines_enum = [e.identifier for e in scene.render.bl_rna.properties["engine"].enum_items]
    candidates = [e for e in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES") if e in engines_enum]

    for eng in candidates:
        scene.render.engine = eng
        if eng == "CYCLES":
            scene.cycles.device = "CPU"
            scene.cycles.samples = 16
            if hasattr(scene.cycles, "use_denoising"):
                scene.cycles.use_denoising = True
            scene.render.resolution_x = 960
            scene.render.resolution_y = 540
        else:
            scene.render.resolution_x = 1280
            scene.render.resolution_y = 720
            if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
                scene.eevee.taa_render_samples = 6

        scene.render.resolution_percentage = 100
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(test_png)
        scene.frame_set(30)
        try:
            bpy.ops.render.render(write_still=True)
            if test_png.exists() and test_png.stat().st_size > 1000:
                print(f"Selected Blender render engine: {eng} ({scene.render.resolution_x}x{scene.render.resolution_y})")
                return eng
        except Exception as exc:
            print(f"Engine {eng} probe failed ({exc}), trying next...")

    raise RuntimeError("No working Blender render engine found.")


def configure_mp4_output(scene, out_mp4: Path):
    img = scene.render.image_settings
    if hasattr(img, "media_type"):
        # Blender 5.x compatibility if media_type exists
        media_items = [m.identifier for m in img.bl_rna.properties["media_type"].enum_items]
        if "VIDEO" in media_items:
            img.media_type = "VIDEO"
    formats = [f.identifier for f in img.bl_rna.properties["file_format"].enum_items]
    if "FFMPEG" in formats:
        img.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "MEDIUM"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    scene.render.filepath = str(out_mp4)


def main():
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as ascii_tmp:
        print(f"Exporting assembly STLs to ASCII staging dir: {ascii_tmp}")
        asm_dir = export_assembly_stls(ascii_tmp)

        print("Building Blender studio scene...")
        scene = setup_scene(asm_dir)

        tmp_hero = Path(ascii_tmp) / "blender_hero.png"
        tmp_blend = Path(ascii_tmp) / "acoustic_robot.blend"
        tmp_mp4 = Path(ascii_tmp) / "demo_video.mp4"

        # 1. Probe engine & render high-res hero still at impact frame 45
        configure_render_engine(scene, tmp_hero)
        shutil.copyfile(tmp_hero, PREVIEW_DIR / "blender_hero.png")

        # 2. Save .blend file (pack/embed geometry already imported in scene)
        bpy.ops.wm.save_as_mainfile(filepath=str(tmp_blend))
        shutil.copyfile(tmp_blend, PREVIEW_DIR / "acoustic_robot.blend")

        # 3. Render 120-frame MP4 animation
        configure_mp4_output(scene, tmp_mp4)
        print("Rendering 120-frame animation (5.0 s @ 24 fps)...")
        bpy.ops.render.render(animation=True)
        if not tmp_mp4.exists() or tmp_mp4.stat().st_size < 10000:
            raise RuntimeError("MP4 rendering produced empty output")
        shutil.copyfile(tmp_mp4, PREVIEW_DIR / "demo_video.mp4")

    print("Blender artifacts saved:")
    print(f"  - {PREVIEW_DIR / 'blender_hero.png'}")
    print(f"  - {PREVIEW_DIR / 'acoustic_robot.blend'}")
    print(f"  - {PREVIEW_DIR / 'demo_video.mp4'}")


if __name__ == "__main__":
    main()
