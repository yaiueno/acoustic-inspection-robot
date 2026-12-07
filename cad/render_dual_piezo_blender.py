"""
Blender Cycles CUDA (RTX 4060 + OpenImageDenoise) Renderer for Dual-Piezo 2-Way Robot.

Renders silky-smooth, zero-noise studio video & still frame showing:
  - Fixed single-MG90S stand + wide 20 mm arm
  - Ch2 Impact-Force Piezo integrated into hammer head (amber pulse on hit)
  - Ch1 Vibration-Isolated Bottom Piezo stage (cyan acoustic wave response)
  - Crystal-clear Cycles transmissive glass beaker + water

Outputs:
  - preview/dual_piezo_robot.blend
  - preview/dual_piezo_hero.png
  - preview/dual_piezo_demo.mp4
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
CAD_SCRIPT = ROOT_DIR / "cad" / "build_dual_piezo.py"
PREVIEW_DIR = ROOT_DIR / "preview"
VENV_PYTHON = ROOT_DIR / ".venv" / "Scripts" / "python.exe"

PART_STYLES = {
    "00_base_plate":           ((0.20, 0.24, 0.31, 1.0), 0.38, 0.05, 0.0),
    "01_servo_stand":          ((0.22, 0.27, 0.35, 1.0), 0.38, 0.05, 0.0),
    "02_wide_striker_arm":     ((0.84, 0.43, 0.25, 1.0), 0.30, 0.08, 0.0),
    "03_impact_piezo_hammer":  ((0.76, 0.22, 0.27, 1.0), 0.28, 0.08, 0.0),
    "04_piezo_stage_base":     ((0.18, 0.44, 0.42, 1.0), 0.40, 0.05, 0.0),
    "05_piezo_sensing_plate":  ((0.78, 0.81, 0.85, 1.0), 0.30, 0.10, 0.0),
    "v_mg90s":                 ((0.06, 0.07, 0.09, 1.0), 0.26, 0.25, 0.0),
    "v_sponges":               ((0.10, 0.10, 0.12, 1.0), 0.92, 0.00, 0.0),
    "v_piezo_ch1":             ((0.92, 0.72, 0.22, 1.0), 0.18, 0.90, 0.0),
    "v_piezo_ch2":             ((0.92, 0.72, 0.22, 1.0), 0.18, 0.90, 0.0),
    "v_m3_bolts_fixed":        ((0.76, 0.79, 0.84, 1.0), 0.20, 0.92, 0.0),
    "v_m3_bolts_arm":          ((0.76, 0.79, 0.84, 1.0), 0.20, 0.92, 0.0),
    "v_bumper":                ((0.88, 0.92, 0.96, 1.0), 0.35, 0.00, 0.45),
    "v_beaker":                ((0.86, 0.94, 0.99, 1.0), 0.02, 0.00, 0.92),
}


def export_assembly_stls(ascii_dir: str) -> Path:
    out_dir = Path(ascii_dir) / "asm_dual_piezo"
    out_dir.mkdir(parents=True, exist_ok=True)
    py_exe = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable
    res = subprocess.run(
        [py_exe, str(CAD_SCRIPT), "--export-asm-dir", str(out_dir)],
        capture_output=True,
        text=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Dual-Piezo CAD export failed:\n{res.stdout}\n{res.stderr}")
    return out_dir


def clear_default_objects():
    """Remove default objects cleanly WITHOUT calling read_factory_settings(use_empty=True)."""
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        bpy.data.meshes.remove(mesh)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat)
    for cam in list(bpy.data.cameras):
        bpy.data.cameras.remove(cam)
    for light in list(bpy.data.lights):
        bpy.data.lights.remove(light)


def set_bsdf_input(bsdf, names: tuple[str, ...], value):
    for n in names:
        if n in bsdf.inputs:
            bsdf.inputs[n].default_value = value
            return


def make_cycles_material(name: str, rgba: tuple[float, float, float, float], roughness: float, metallic: float, transmission: float = 0.0, ior: float = 1.47):
    mat = bpy.data.materials.new(name=name)
    if not mat.use_nodes:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        set_bsdf_input(bsdf, ("Base Color",), rgba)
        set_bsdf_input(bsdf, ("Roughness",), roughness)
        set_bsdf_input(bsdf, ("Metallic",), metallic)
        set_bsdf_input(bsdf, ("Alpha",), 1.0)
        if transmission > 0.01:
            set_bsdf_input(bsdf, ("Transmission Weight", "Transmission"), transmission)
            set_bsdf_input(bsdf, ("IOR",), ior)
    return mat


def make_emissive_material(name: str, rgb: tuple[float, float, float], strength: float = 6.0):
    mat = bpy.data.materials.new(name=name)
    if not mat.use_nodes:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        set_bsdf_input(bsdf, ("Base Color",), (*rgb, 1.0))
        set_bsdf_input(bsdf, ("Emission Color", "Emission"), (*rgb, 1.0))
        set_bsdf_input(bsdf, ("Emission Strength",), strength)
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
    clear_default_objects()
    scene = bpy.context.scene

    # World background: clean dark studio slate
    world = scene.world or bpy.data.worlds.new("StudioWorld")
    scene.world = world
    if not world.use_nodes:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.045, 0.055, 0.075, 1.0)
        bg.inputs[1].default_value = 1.0

    # Studio desk floor
    bpy.ops.mesh.primitive_plane_add(size=1400.0, location=(25.0, 5.0, -0.15))
    floor = bpy.context.active_object
    floor.name = "StudioDeskFloor"
    floor.data.materials.append(make_cycles_material("Mat_Floor", (0.11, 0.12, 0.15, 1.0), 0.42, 0.05))

    imported = {}
    for pid, (rgba, rough, metal, trans) in PART_STYLES.items():
        stl_file = asm_dir / f"{pid}.stl"
        if not stl_file.exists():
            continue
        obj = import_stl(stl_file, pid)
        mat = make_cycles_material(f"Mat_{pid}", rgba, rough, metal, transmission=trans, ior=1.47)
        obj.data.materials.append(mat)
        if pid in ("v_beaker", "v_piezo_ch1", "v_piezo_ch2", "v_bumper", "v_m3_bolts_fixed", "v_m3_bolts_arm", "03_impact_piezo_hammer", "04_piezo_stage_base", "05_piezo_sensing_plate"):
            for poly in obj.data.polygons:
                poly.use_smooth = True
        imported[pid] = obj

    # Inner water inside Ø65 beaker (Z=23.9..118.9 -> water Z=25.9..69.9)
    bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=30.0, depth=44.0, location=(45.0, -25.0, 47.9))
    water = bpy.context.active_object
    water.name = "BeakerWater"
    water.data.materials.append(make_cycles_material("Mat_Water", (0.25, 0.64, 0.96, 1.0), 0.03, 0.0, transmission=0.86, ior=1.33))

    # --- Striker Pivot at (0.0, +50.0, 0.0) ---
    stk_vec = Vector((0.0, 50.0, 0.0))
    stk_pivot = bpy.data.objects.new("StrikerPivot", None)
    scene.collection.objects.link(stk_pivot)
    stk_pivot.location = stk_vec

    for sid in ("02_wide_striker_arm", "03_impact_piezo_hammer", "v_piezo_ch2", "v_bumper", "v_m3_bolts_arm"):
        if sid in imported:
            imported[sid].parent = stk_pivot
            imported[sid].location = -stk_vec

    # --- 2-Way Piezo Visual Pulse Rings ---
    # Ch2 Hammer Piezo Force Pulse (amber ring on hammer face, parented to StrikerPivot)
    bpy.ops.mesh.primitive_torus_add(
        major_radius=15.0, minor_radius=0.75, major_segments=64, minor_segments=16,
        location=(11.8, -25.0, 43.0), rotation=(0.0, math.radians(90.0), 0.0)
    )
    ch2_ring = bpy.context.active_object
    ch2_ring.name = "Ch2ForcePulse"
    ch2_ring.data.materials.append(make_emissive_material("Mat_Ch2Pulse", (1.0, 0.68, 0.18), 8.0))
    ch2_ring.parent = stk_pivot
    ch2_ring.location = Vector((11.8, -25.0, 43.0)) - stk_vec
    ch2_ring.hide_render = True

    # Ch1 Acoustic Response Ripples (cyan rings on beaker & bottom sensing plate)
    ch1_ripples = []
    for idx, z_r in enumerate((43.0, 24.3)):
        bpy.ops.mesh.primitive_torus_add(
            major_radius=33.0, minor_radius=0.75, major_segments=64, minor_segments=16,
            location=(45.0, -25.0, z_r)
        )
        ring = bpy.context.active_object
        ring.name = f"Ch1ResponseRipple_{idx}"
        ring.data.materials.append(make_emissive_material(f"Mat_Ch1Pulse_{idx}", (0.25, 0.85, 1.0), 7.0))
        ring.hide_render = True
        ch1_ripples.append(ring)

    # --- 3-Point Cycles Studio Lighting ---
    target_center = (22.0, 5.0, 45.0)
    add_area_light("KeyLight", (240.0, -250.0, 330.0), target_center, energy=2.1e6, size=250.0, color=(1.0, 0.97, 0.94))
    add_area_light("FillLight", (-250.0, -150.0, 210.0), target_center, energy=9.5e5, size=270.0, color=(0.82, 0.90, 1.0))
    add_area_light("RimLight", (-40.0, 280.0, 230.0), target_center, energy=1.35e6, size=230.0, color=(0.95, 0.98, 1.0))

    # --- Camera ---
    cam_target = bpy.data.objects.new("CamTarget", None)
    scene.collection.objects.link(cam_target)
    cam_target.location = Vector(target_center)

    cam_data = bpy.data.cameras.new("MainCamera")
    cam_data.lens = 30.0
    cam_data.clip_start = 1.0
    cam_data.clip_end = 4000.0
    cam_obj = bpy.data.objects.new("MainCamera", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj

    track = cam_obj.constraints.new(type="TRACK_TO")
    track.target = cam_target
    track.track_axis = "TRACK_NEGATIVE_Z"
    track.up_axis = "UP_Y"

    # --- Animation: 96 frames @ 24 fps (4.0 s) ---
    scene.frame_start = 1
    scene.frame_end = 96
    scene.render.fps = 24

    stk_keys = [
        (1,  -35.0),
        (18, -35.0),   # Wait pose
        (26,   0.0),   # Strike #1 impact! (Hero frame)
        (31, -12.0),   # Fast retract (no double hit)
        (38, -12.0),
        (54, -35.0),   # Return to wait
        (60, -35.0),
        (68,   0.0),   # Strike #2 impact!
        (73, -12.0),   # Fast retract
        (80, -12.0),
        (92, -35.0),
        (96, -35.0),
    ]
    for f, deg in stk_keys:
        stk_pivot.rotation_euler = (0.0, 0.0, math.radians(deg))
        stk_pivot.keyframe_insert(data_path="rotation_euler", frame=f)

    # Pulse rings at strike #1 (frame 26) and strike #2 (frame 68)
    for f_hit in (26, 68):
        # Ch2 amber pulse (frames f_hit .. f_hit + 10)
        ch2_ring.hide_render = True
        ch2_ring.scale = (1.0, 1.0, 1.0)
        ch2_ring.keyframe_insert(data_path="hide_render", frame=f_hit - 1)
        ch2_ring.keyframe_insert(data_path="scale", frame=f_hit - 1)
        ch2_ring.hide_render = False
        ch2_ring.keyframe_insert(data_path="hide_render", frame=f_hit)
        ch2_ring.keyframe_insert(data_path="scale", frame=f_hit)
        ch2_ring.scale = (1.35, 1.35, 1.35)
        ch2_ring.keyframe_insert(data_path="scale", frame=f_hit + 10)
        ch2_ring.hide_render = True
        ch2_ring.keyframe_insert(data_path="hide_render", frame=f_hit + 11)

        # Ch1 cyan ripples
        for idx, ring in enumerate(ch1_ripples):
            f0 = f_hit + idx * 2
            f1 = f0 + 15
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

    # Smooth orbital camera showing arm, Ch2 hammer piezo, Ch1 bottom piezo stage, and 14x14 grid plate
    cam_keys = [
        (1,  (-175.0, -215.0, 178.0)),
        (26, (-135.0, -225.0, 170.0)),   # Hero view: full 14x14 grid plate + beaker + Ch2/Ch1 piezos
        (52, (115.0,  -235.0, 165.0)),   # Front-right view showing cup & bottom sensing stage
        (76, (195.0,   160.0, 185.0)),   # Rear-right view showing wide arm & wire groove
        (96, (-175.0, -215.0, 178.0)),
    ]
    for f, loc in cam_keys:
        cam_obj.location = Vector(loc)
        cam_obj.keyframe_insert(data_path="location", frame=f)

    return scene


def configure_cycles_rtx4060(scene, test_png: Path):
    """Strictly enable RTX 4060 CUDA + OpenImageDenoise (zero sandstorm noise)."""
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "CUDA"
    prefs.refresh_devices()
    cuda_devs = prefs.get_devices_for_type("CUDA")
    enabled = []
    for d in cuda_devs:
        d.use = (d.type == "CUDA")
        if d.use:
            enabled.append(d.name)
    assert enabled, "No CUDA GPU device enabled!"

    scene.cycles.device = "GPU"
    scene.cycles.samples = 24
    if hasattr(scene.cycles, "use_adaptive_sampling"):
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.03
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

    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(test_png)
    scene.frame_set(26)

    assert scene.render.engine == "CYCLES" and scene.cycles.device == "GPU"
    print(f"Rendering Cycles CUDA GPU hero still on {enabled} (24 adaptive samples + OpenImageDenoise)...")
    bpy.ops.render.render(write_still=True)
    assert test_png.exists() and test_png.stat().st_size > 5000, "Hero still render failed"


def switch_to_clean_eevee_video(scene, check_png: Path):
    """Switch to RTX 4060 EEVEE with BLENDED transparency & raytracing OFF (zero sandstorm, ~20s total)."""
    engines_enum = [e.identifier for e in scene.render.bl_rna.properties["engine"].enum_items]
    eevee_id = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines_enum else "BLENDER_EEVEE"
    scene.render.engine = eevee_id
    scene.render.resolution_x = 1280
    scene.render.resolution_y = 720
    scene.render.resolution_percentage = 100

    if hasattr(scene, "eevee"):
        if hasattr(scene.eevee, "taa_render_samples"):
            scene.eevee.taa_render_samples = 32
        if hasattr(scene.eevee, "use_raytracing"):
            scene.eevee.use_raytracing = False

    alpha_overrides = {
        "Mat_v_beaker": 0.22,
        "Mat_Water": 0.42,
        "Mat_v_bumper": 0.60,
    }
    for mat_name, alpha_val in alpha_overrides.items():
        mat = bpy.data.materials.get(mat_name)
        if not mat:
            continue
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        if hasattr(mat, "blend_method"):
            mat.blend_method = "BLEND"
        bsdf = mat.node_tree.nodes.get("Principled BSDF") if mat.use_nodes else None
        if bsdf:
            set_bsdf_input(bsdf, ("Transmission Weight", "Transmission"), 0.0)
            set_bsdf_input(bsdf, ("Alpha",), alpha_val)

    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = str(check_png)
    scene.frame_set(26)
    bpy.ops.render.render(write_still=True)
    assert check_png.exists() and check_png.stat().st_size > 5000, "EEVEE check render failed"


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

        tmp_hero = Path(ascii_tmp) / "dual_piezo_hero.png"
        tmp_check = Path(ascii_tmp) / "dual_piezo_eevee_check.png"
        tmp_blend = Path(ascii_tmp) / "dual_piezo_robot.blend"
        tmp_mp4 = Path(ascii_tmp) / "dual_piezo_demo.mp4"

        # 1. Cycles CUDA hero still (ray-traced glass + OIDN)
        configure_cycles_rtx4060(scene, tmp_hero)
        shutil.copyfile(tmp_hero, PREVIEW_DIR / "dual_piezo_hero.png")

        # 2. Switch to noise-free BLENDED EEVEE for fast 1280x720 video + save .blend
        switch_to_clean_eevee_video(scene, tmp_check)
        shutil.copyfile(tmp_check, PREVIEW_DIR / "dual_piezo_eevee_check.png")

        bpy.ops.wm.save_as_mainfile(filepath=str(tmp_blend))
        shutil.copyfile(tmp_blend, PREVIEW_DIR / "dual_piezo_robot.blend")

        configure_mp4_output(scene, tmp_mp4)
        print("Rendering 96-frame clean EEVEE animation (4.0 s @ 24 fps, 1280x720)...")
        bpy.ops.render.render(animation=True)
        if not tmp_mp4.exists() or tmp_mp4.stat().st_size < 10000:
            raise RuntimeError("MP4 rendering produced empty output")
        shutil.copyfile(tmp_mp4, PREVIEW_DIR / "dual_piezo_demo.mp4")

    print("Dual-Piezo Cycles Hero + Clean EEVEE Video artifacts saved successfully.")


if __name__ == "__main__":
    main()
