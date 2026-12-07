"""
Blender Headless Studio Renderer for Option A:
Auto-Approach Rack-and-Pinion (MG90S x 2) + Vibration-Isolated Bottom Piezo Stage.

Outputs:
  - preview/option_a_robot.blend
  - preview/option_a_hero.png
  - preview/option_a_demo.mp4
"""

from __future__ import annotations

import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import bpy
from mathutils import Vector

ROOT_DIR = Path(__file__).resolve().parent.parent
CAD_SCRIPT = ROOT_DIR / "cad" / "build_option_a.py"
PREVIEW_DIR = ROOT_DIR / "preview"
VENV_PYTHON = ROOT_DIR / ".venv" / "Scripts" / "python.exe"

PART_STYLES = {
    "01_rail_base":            ((0.18, 0.21, 0.27, 1.0), 0.45, 0.05, 1.0),
    "02_striker_carriage":     ((0.28, 0.34, 0.43, 1.0), 0.38, 0.08, 1.0),
    "03_pinion_gear":          ((0.88, 0.56, 0.22, 1.0), 0.30, 0.12, 1.0),
    "04_striker_arm":          ((0.82, 0.42, 0.26, 1.0), 0.32, 0.08, 1.0),
    "05_hammer_head":          ((0.78, 0.22, 0.26, 1.0), 0.30, 0.08, 1.0),
    "06_piezo_stage_base":     ((0.22, 0.45, 0.42, 1.0), 0.45, 0.05, 1.0),
    "07_piezo_sensing_plate":  ((0.76, 0.80, 0.84, 1.0), 0.30, 0.08, 0.72),
    "v_mg90s_striker":         ((0.08, 0.09, 0.11, 1.0), 0.28, 0.25, 1.0),
    "v_mg90s_rack":            ((0.08, 0.09, 0.11, 1.0), 0.28, 0.25, 1.0),
    "v_sponges":               ((0.14, 0.14, 0.16, 1.0), 0.90, 0.00, 1.0),
    "v_piezo":                 ((0.90, 0.72, 0.22, 1.0), 0.18, 0.88, 1.0),
    "v_beaker":                ((0.72, 0.88, 0.98, 1.0), 0.08, 0.00, 0.28),
}


def export_assembly_stls(ascii_dir: str) -> Path:
    out_dir = Path(ascii_dir) / "asm_stl_a"
    out_dir.mkdir(parents=True, exist_ok=True)
    py_exe = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable
    res = subprocess.run(
        [py_exe, str(CAD_SCRIPT), "--export-asm-dir", str(out_dir)],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Option A CAD export failed:\n{res.stdout}\n{res.stderr}")
    return out_dir


def set_bsdf_input(bsdf, names: tuple[str, ...], value):
    for n in names:
        if n in bsdf.inputs:
            bsdf.inputs[n].default_value = value
            return


def make_material(name: str, rgba: tuple[float, float, float, float], roughness: float, metallic: float, alpha: float = 1.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        set_bsdf_input(bsdf, ("Base Color",), rgba)
        set_bsdf_input(bsdf, ("Roughness",), roughness)
        set_bsdf_input(bsdf, ("Metallic",), metallic)
        if alpha < 0.99:
            set_bsdf_input(bsdf, ("Alpha",), alpha)
            set_bsdf_input(bsdf, ("Transmission Weight", "Transmission"), 0.35 if alpha < 0.4 else 0.0)
            set_bsdf_input(bsdf, ("IOR",), 1.47)
    if alpha < 0.99 and hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"
    return mat


def make_emissive_material(name: str, rgb: tuple[float, float, float], strength: float = 5.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        set_bsdf_input(bsdf, ("Base Color",), (*rgb, 1.0))
        set_bsdf_input(bsdf, ("Emission Color", "Emission"), (*rgb, 1.0))
        set_bsdf_input(bsdf, ("Emission Strength",), strength)
        set_bsdf_input(bsdf, ("Alpha",), 0.88)
    if hasattr(mat, "blend_method"):
        mat.blend_method = "BLEND"
    return mat


def import_stl(filepath: Path, name: str) -> bpy.types.Object:
    before = set(bpy.data.objects)
    if hasattr(bpy.ops.wm, "stl_import"):
        bpy.ops.wm.stl_import(filepath=str(filepath))
    else:
        bpy.ops.import_mesh.stl(filepath=str(filepath))
    added = [o for o in bpy.data.objects if o not in before]
    obj = added[0]
    obj.name = name
    return obj


def add_area_light(name: str, loc: tuple[float, float, float], target: tuple[float, float, float], energy: float, size: float, color=(1.0, 1.0, 1.0)):
    ldata = bpy.data.lights.new(name=name, type="AREA")
    ldata.energy = energy
    ldata.size = size
    ldata.color = color
    lobj = bpy.data.objects.new(name=name, object_data=ldata)
    bpy.context.scene.collection.objects.link(lobj)
    lobj.location = Vector(loc)
    lobj.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    return lobj


def setup_scene(asm_dir: Path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene

    world = bpy.data.worlds.new("StudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.045, 0.055, 0.075, 1.0)
        bg.inputs[1].default_value = 1.0

    bpy.ops.mesh.primitive_plane_add(size=1200.0, location=(10.0, 10.0, -0.15))
    floor = bpy.context.active_object
    floor.name = "StudioDeskFloor"
    floor.data.materials.append(make_material("Mat_Floor", (0.10, 0.11, 0.14, 1.0), 0.55, 0.05))

    imported = {}
    for pid, (rgba, rough, metal, alpha) in PART_STYLES.items():
        stl_file = asm_dir / f"{pid}.stl"
        if not stl_file.exists():
            continue
        obj = import_stl(stl_file, pid)
        mat = make_material(f"Mat_{pid}", rgba, rough, metal, alpha)
        obj.data.materials.append(mat)
        if pid in ("v_beaker", "v_piezo", "06_piezo_stage_base", "07_piezo_sensing_plate", "05_hammer_head"):
            for poly in obj.data.polygons:
                poly.use_smooth = True
        imported[pid] = obj

    # Inner water inside Ø65 beaker (Z=16.4..111.4 -> water Z=18.4..62.4)
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=30.0, depth=44.0, location=(43.0, -25.0, 40.4))
    water = bpy.context.active_object
    water.name = "BeakerWater"
    water.data.materials.append(make_material("Mat_Water", (0.14, 0.52, 0.88, 1.0), 0.12, 0.0, 0.45))

    # --- Kinematic Rig ---
    # 1. Pinion pivot at (+6.0, +72.0, 0.0)
    pin_vec = Vector((6.0, 72.0, 0.0))
    pin_pivot = bpy.data.objects.new("PinionPivot", None)
    scene.collection.objects.link(pin_pivot)
    pin_pivot.location = pin_vec
    imported["03_pinion_gear"].parent = pin_pivot
    imported["03_pinion_gear"].location = -pin_vec

    # 2. Carriage linear root translating +X_shift
    car_root = bpy.data.objects.new("CarriageRoot", None)
    scene.collection.objects.link(car_root)
    car_root.location = Vector((0.0, 0.0, 0.0))
    for cid in ("02_striker_carriage", "v_mg90s_striker"):
        imported[cid].parent = car_root
        imported[cid].location = Vector((0.0, 0.0, 0.0))

    # 3. Striker pivot as child of CarriageRoot at (-12.0, +40.5, 0.0)
    stk_vec = Vector((-12.0, 40.5, 0.0))
    stk_pivot = bpy.data.objects.new("StrikerPivot", None)
    scene.collection.objects.link(stk_pivot)
    stk_pivot.parent = car_root
    stk_pivot.location = stk_vec
    for sid in ("04_striker_arm", "05_hammer_head"):
        imported[sid].parent = stk_pivot
        imported[sid].location = -stk_vec

    # --- Acoustic & Touch-Sensing Visual Ripples ---
    bpy.ops.mesh.primitive_torus_add(
        major_radius=37.5, minor_radius=0.85, major_segments=64, minor_segments=12,
        location=(43.0, -25.0, 15.5)
    )
    touch_ring = bpy.context.active_object
    touch_ring.name = "TouchDetectRipple"
    touch_ring.data.materials.append(make_emissive_material("Mat_Touch", (0.35, 0.95, 0.55), 5.5))
    touch_ring.hide_render = True

    impact_ripples = []
    for idx, z_r in enumerate((48.5, 16.8)):
        bpy.ops.mesh.primitive_torus_add(
            major_radius=33.0, minor_radius=0.85, major_segments=64, minor_segments=12,
            location=(43.0, -25.0, z_r)
        )
        ring = bpy.context.active_object
        ring.name = f"ImpactRipple_{idx}"
        ring.data.materials.append(make_emissive_material(f"Mat_Impact_{idx}", (0.30, 0.85, 1.0), 5.5))
        ring.hide_render = True
        impact_ripples.append(ring)

    # --- 3-Point Studio Lighting ---
    target_center = (6.0, 16.0, 34.0)
    add_area_light("KeyLight", (220.0, -230.0, 310.0), target_center, energy=1.8e6, size=240.0, color=(1.0, 0.97, 0.93))
    add_area_light("FillLight", (-240.0, -140.0, 200.0), target_center, energy=8.5e5, size=260.0, color=(0.82, 0.90, 1.0))
    add_area_light("RimLight", (-40.0, 280.0, 220.0), target_center, energy=1.2e6, size=220.0, color=(0.95, 0.98, 1.0))

    # --- Camera ---
    cam_target = bpy.data.objects.new("CamTarget", None)
    scene.collection.objects.link(cam_target)
    cam_target.location = Vector(target_center)

    cam_data = bpy.data.cameras.new("MainCamera")
    cam_data.lens = 35.0
    cam_data.clip_start = 1.0
    cam_data.clip_end = 4000.0
    cam_obj = bpy.data.objects.new("MainCamera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    track = cam_obj.constraints.new(type="TRACK_TO")
    track.target = cam_target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    # --- Keyframes: 120 frames @ 24 fps (5.0 s) ---
    scene.frame_start = 1
    scene.frame_end = 120
    scene.render.fps = 24

    rp = 14.0
    # Synchronized rack-and-pinion keys: (frame, x_shift_mm)
    rack_keys = [
        (1,   0.0),
        (8,   0.0),
        (32,  14.5),   # Auto-approach & touch contact!
        (96,  14.5),   # Hold locked during 2 strikes
        (114, 0.0),    # Retract carriage for next object
        (120, 0.0),
    ]
    for f, xs in rack_keys:
        car_root.location = Vector((xs, 0.0, 0.0))
        car_root.keyframe_insert(data_path="location", frame=f)
        pin_pivot.rotation_euler = (0.0, 0.0, xs / rp)
        pin_pivot.keyframe_insert(data_path="rotation_euler", frame=f)

    # Striker arm keys: (frame, theta_deg) — 0 deg = contact, -35 deg = cocked back
    stk_keys = [
        (1,   0.0),    # Extended to probe surface during approach
        (34,  0.0),
        (48, -35.0),   # Cock back after touch detected
        (52, -35.0),
        (58,  0.0),    # Strike #1 impact! (Hero frame)
        (63, -12.0),   # Fast retract (no double hit)
        (69, -12.0),
        (80, -35.0),   # Cock back for Strike #2
        (84, -35.0),
        (90,  0.0),    # Strike #2 impact!
        (95, -12.0),
        (114, 0.0),
        (120, 0.0),
    ]
    for f, deg in stk_keys:
        stk_pivot.rotation_euler = (0.0, 0.0, math.radians(deg))
        stk_pivot.keyframe_insert(data_path="rotation_euler", frame=f)

    # Touch detection green pulse at frame 32
    touch_ring.hide_render = True
    touch_ring.scale = (1.0, 1.0, 1.0)
    touch_ring.keyframe_insert(data_path="hide_render", frame=31)
    touch_ring.keyframe_insert(data_path="scale", frame=31)
    touch_ring.hide_render = False
    touch_ring.keyframe_insert(data_path="hide_render", frame=32)
    touch_ring.keyframe_insert(data_path="scale", frame=32)
    touch_ring.scale = (1.35, 1.35, 1.0)
    touch_ring.keyframe_insert(data_path="scale", frame=44)
    touch_ring.hide_render = True
    touch_ring.keyframe_insert(data_path="hide_render", frame=45)

    # Impact cyan pulses at frames 58 and 90
    for f_hit in (58, 90):
        for idx, ring in enumerate(impact_ripples):
            f0 = f_hit + idx * 3
            f1 = f0 + 16
            ring.hide_render = True
            ring.scale = (1.0, 1.0, 1.0)
            ring.keyframe_insert(data_path="hide_render", frame=f0 - 1)
            ring.keyframe_insert(data_path="scale", frame=f0 - 1)
            ring.hide_render = False
            ring.keyframe_insert(data_path="hide_render", frame=f0)
            ring.keyframe_insert(data_path="scale", frame=f0)
            ring.scale = (1.42, 1.42, 1.0)
            ring.keyframe_insert(data_path="scale", frame=f1)
            ring.hide_render = True
            ring.keyframe_insert(data_path="hide_render", frame=f1 + 1)

    # Smooth orbital camera
    cam_keys = [
        (1,   (-205.0, -185.0, 165.0)),
        (32,  (-165.0, -210.0, 155.0)),
        (58,  (-145.0, -215.0, 145.0)),  # Hero view: rail + arm + beaker + piezo
        (85,  (165.0,  -195.0, 175.0)),  # Orbit to show rack & pinion + MG90S #2
        (105, (140.0,   195.0, 185.0)),  # Rear view of pinion mesh
        (120, (-205.0, -185.0, 165.0)),
    ]
    for f, loc in cam_keys:
        cam_obj.location = Vector(loc)
        cam_obj.keyframe_insert(data_path="location", frame=f)

    return scene


def configure_render_engine(scene, test_png: Path):
    engines_enum = [e.identifier for e in scene.render.bl_rna.properties["engine"].enum_items]
    # Prefer Cycles CUDA GPU (RTX 4060), then EEVEE fallback
    attempts = []
    if "CYCLES" in engines_enum:
        attempts.append(("CYCLES", "CUDA"))
    for e in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
        if e in engines_enum:
            attempts.append((e, None))

    for eng, gpu_backend in attempts:
        scene.render.engine = eng
        scene.render.resolution_x = 1280
        scene.render.resolution_y = 720
        scene.render.resolution_percentage = 100

        if eng == "CYCLES" and gpu_backend:
            try:
                prefs = bpy.context.preferences.addons["cycles"].preferences
                prefs.compute_device_type = gpu_backend
                prefs.refresh_devices()
                cuda_devs = prefs.get_devices_for_type(gpu_backend)
                active_names = []
                for d in cuda_devs:
                    d.use = (d.type == gpu_backend)
                    if d.use:
                        active_names.append(d.name)
                if not active_names:
                    raise RuntimeError(f"No active {gpu_backend} devices")
                scene.cycles.device = "GPU"
                scene.cycles.samples = 24
                if hasattr(scene.cycles, "use_adaptive_sampling"):
                    scene.cycles.use_adaptive_sampling = True
                    scene.cycles.adaptive_threshold = 0.05
                if hasattr(scene.cycles, "use_denoising"):
                    scene.cycles.use_denoising = True
                if hasattr(scene.cycles, "denoiser"):
                    denoiser_items = [x.identifier for x in scene.cycles.bl_rna.properties["denoiser"].enum_items]
                    if "OPENIMAGEDENOISE" in denoiser_items:
                        scene.cycles.denoiser = "OPENIMAGEDENOISE"
                scene.cycles.max_bounces = 6
                scene.cycles.diffuse_bounces = 2
                scene.cycles.glossy_bounces = 3
                scene.cycles.transmission_bounces = 4
                scene.cycles.transparent_max_bounces = 6
                print(f"Configured Cycles {gpu_backend} GPU: {active_names}")
            except Exception as exc:
                print(f"Cycles {gpu_backend} setup failed: {exc}")
                continue
        else:
            if hasattr(scene, "eevee") and hasattr(scene.eevee, "taa_render_samples"):
                scene.eevee.taa_render_samples = 4

        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(test_png)
        scene.frame_set(58)
        try:
            bpy.ops.render.render(write_still=True)
            if test_png.exists() and test_png.stat().st_size > 1000:
                print(f"Selected Blender engine: {eng} ({scene.render.resolution_x}x{scene.render.resolution_y})")
                return eng
        except Exception as exc:
            print(f"Engine {eng} probe failed: {exc}")
    raise RuntimeError("No working Blender render engine found.")


def configure_mp4_output(scene, out_mp4: Path):
    img = scene.render.image_settings
    if hasattr(img, "media_type"):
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
        asm_dir = export_assembly_stls(ascii_tmp)
        scene = setup_scene(asm_dir)

        tmp_hero = Path(ascii_tmp) / "option_a_hero.png"
        tmp_blend = Path(ascii_tmp) / "option_a_robot.blend"
        tmp_mp4 = Path(ascii_tmp) / "option_a_demo.mp4"

        configure_render_engine(scene, tmp_hero)
        shutil.copyfile(tmp_hero, PREVIEW_DIR / "option_a_hero.png")

        bpy.ops.wm.save_as_mainfile(filepath=str(tmp_blend))
        shutil.copyfile(tmp_blend, PREVIEW_DIR / "option_a_robot.blend")

        configure_mp4_output(scene, tmp_mp4)
        print("Rendering 120-frame Option A animation (5.0 s @ 24 fps)...")
        bpy.ops.render.render(animation=True)
        if not tmp_mp4.exists() or tmp_mp4.stat().st_size < 10000:
            raise RuntimeError("MP4 rendering produced empty output")
        shutil.copyfile(tmp_mp4, PREVIEW_DIR / "option_a_demo.mp4")

    print("Option A Blender artifacts saved successfully.")


if __name__ == "__main__":
    main()
