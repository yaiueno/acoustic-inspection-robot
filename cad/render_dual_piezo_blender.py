"""
Blender Cycles CUDA (RTX 4060 + OpenImageDenoise) Renderer for Dual-Piezo 2-Way Rev.2 Robot.

Renders Full HD (1920x1080) studio hero still & 96-frame (4.0 s @ 24 fps) video in full Cycles CUDA GPU showing:
  - Strategic 28-hole M3 grid base + fixed single-MG90S stand + 14 mm striker arm
  - Ch2 Impact-Force Piezo integrated into solid-backed Ø31 cup hammer (amber pulse on hit)
  - Ch1 Vibration-Isolated Bottom Piezo stage with Ø55/65/70 rings (cyan acoustic wave response)
  - Thin-walled hollow Architectural Glass beaker + clean water (30-deg edge split normals, zero flicker)

Outputs:
  - preview/dual_piezo_robot.blend
  - preview/dual_piezo_hero.png
  - preview/dual_piezo_demo.mp4
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import bmesh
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


def apply_auto_smooth_edges(obj: bpy.types.Object, angle_deg: float = 30.0):
    """Enable smooth shading while splitting sharp >= angle_deg edges to prevent normal warping."""
    for poly in obj.data.polygons:
        poly.use_smooth = True
    mod = obj.modifiers.new(name="EdgeSplit", type="EDGE_SPLIT")
    mod.use_edge_angle = True
    mod.split_angle = math.radians(angle_deg)
    mod.use_edge_sharp = False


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


def make_arch_glass_material(name: str):
    """Architectural glass shader: crisp subtle Fresnel reflection + shadow/diffuse ray pass-through."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.22

    mul = nt.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = 0.55

    add = nt.nodes.new("ShaderNodeMath")
    add.operation = "ADD"
    add.inputs[1].default_value = 0.05
    add.use_clamp = True

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (0.94, 0.98, 1.0, 1.0)

    gloss = nt.nodes.new("ShaderNodeBsdfGlossy")
    gloss.inputs["Color"].default_value = (0.96, 0.99, 1.0, 1.0)
    gloss.inputs["Roughness"].default_value = 0.05

    mix_glass = nt.nodes.new("ShaderNodeMixShader")

    lp = nt.nodes.new("ShaderNodeLightPath")
    mx_ray = nt.nodes.new("ShaderNodeMath")
    mx_ray.operation = "MAXIMUM"

    transp_shadow = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp_shadow.inputs["Color"].default_value = (0.96, 0.99, 1.0, 1.0)

    mix_shadow = nt.nodes.new("ShaderNodeMixShader")

    nt.links.new(lw.outputs["Facing"], mul.inputs[0])
    nt.links.new(mul.outputs[0], add.inputs[0])
    nt.links.new(add.outputs[0], mix_glass.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_glass.inputs[1])
    nt.links.new(gloss.outputs["BSDF"], mix_glass.inputs[2])

    nt.links.new(lp.outputs["Is Shadow Ray"], mx_ray.inputs[0])
    nt.links.new(lp.outputs["Is Diffuse Ray"], mx_ray.inputs[1])
    nt.links.new(mx_ray.outputs[0], mix_shadow.inputs["Fac"])
    nt.links.new(mix_glass.outputs["Shader"], mix_shadow.inputs[1])
    nt.links.new(transp_shadow.outputs["BSDF"], mix_shadow.inputs[2])
    nt.links.new(mix_shadow.outputs["Shader"], out.inputs["Surface"])
    return mat


def make_clean_water_material(name: str):
    """Flicker-free tinted translucent water shader with transparent shadow pass-through."""
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    lw = nt.nodes.new("ShaderNodeLayerWeight")
    lw.inputs["Blend"].default_value = 0.30

    transp = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp.inputs["Color"].default_value = (0.32, 0.72, 0.98, 1.0)

    princ = nt.nodes.new("ShaderNodeBsdfPrincipled")
    set_bsdf_input(princ, ("Base Color",), (0.18, 0.58, 0.94, 1.0))
    set_bsdf_input(princ, ("Roughness",), 0.06)
    set_bsdf_input(princ, ("Specular IOR Level", "Specular"), 0.45)

    mix_w = nt.nodes.new("ShaderNodeMixShader")

    lp = nt.nodes.new("ShaderNodeLightPath")
    transp_shadow = nt.nodes.new("ShaderNodeBsdfTransparent")
    transp_shadow.inputs["Color"].default_value = (0.68, 0.88, 1.0, 1.0)

    mix_shadow = nt.nodes.new("ShaderNodeMixShader")

    nt.links.new(lw.outputs["Facing"], mix_w.inputs["Fac"])
    nt.links.new(transp.outputs["BSDF"], mix_w.inputs[1])
    nt.links.new(princ.outputs["BSDF"], mix_w.inputs[2])

    nt.links.new(lp.outputs["Is Shadow Ray"], mix_shadow.inputs["Fac"])
    nt.links.new(mix_w.outputs["Shader"], mix_shadow.inputs[1])
    nt.links.new(transp_shadow.outputs["BSDF"], mix_shadow.inputs[2])
    nt.links.new(mix_shadow.outputs["Shader"], out.inputs["Surface"])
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


def add_area_light(
    name: str,
    loc: tuple[float, float, float],
    target: tuple[float, float, float],
    energy: float,
    size: float,
    color=(1.0, 1.0, 1.0),
    shape: str = "RECTANGLE",
    spread_deg: float | None = None,
    visible_glossy: bool = True,
):
    ldata = bpy.data.lights.new(name=name, type="AREA")
    ldata.shape = shape
    ldata.energy = energy
    ldata.size = size
    ldata.color = color
    if spread_deg is not None and hasattr(ldata, "spread"):
        ldata.spread = math.radians(spread_deg)
    lobj = bpy.data.objects.new(name=name, object_data=ldata)
    bpy.context.scene.collection.objects.link(lobj)
    lobj.location = Vector(loc)
    lobj.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    if hasattr(lobj, "visible_glossy"):
        lobj.visible_glossy = visible_glossy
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
    floor.data.materials.append(make_cycles_material("Mat_Floor", (0.11, 0.12, 0.15, 1.0), 0.48, 0.05))

    smooth_parts = {
        "v_piezo_ch1",
        "v_piezo_ch2",
        "v_bumper",
        "v_m3_bolts_fixed",
        "v_m3_bolts_arm",
        "03_impact_piezo_hammer",
        "04_piezo_stage_base",
        "05_piezo_sensing_plate",
    }
    imported = {}
    for pid, (rgba, rough, metal, trans) in PART_STYLES.items():
        stl_file = asm_dir / f"{pid}.stl"
        if not stl_file.exists():
            continue
        obj = import_stl(stl_file, pid)
        mat = make_cycles_material(f"Mat_{pid}", rgba, rough, metal, transmission=trans, ior=1.47)
        obj.data.materials.append(mat)
        if pid in smooth_parts:
            apply_auto_smooth_edges(obj, 30.0)
        imported[pid] = obj

    # True thin-walled hollow glass beaker (Ø65.0 mm OD, 2.0 mm wall, open top, Z = 23.9..118.9)
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=32.5, depth=95.0, location=(45.0, -25.0, 23.9 + 47.5))
    beaker = bpy.context.active_object
    beaker.name = "v_beaker"
    bm = bmesh.new()
    bm.from_mesh(beaker.data)
    top_faces = [f for f in bm.faces if f.normal.z > 0.9]
    bmesh.ops.delete(bm, geom=top_faces, context="FACES")
    bm.to_mesh(beaker.data)
    bm.free()
    beaker.data.update()

    sol = beaker.modifiers.new(name="Solidify", type="SOLIDIFY")
    sol.thickness = 2.0
    sol.offset = -1.0
    sol.use_even_offset = True
    sol.use_rim = True
    apply_auto_smooth_edges(beaker, 30.0)
    beaker.data.materials.append(make_arch_glass_material("Mat_v_beaker"))
    imported["v_beaker"] = beaker

    # Inner water cleanly inside hollow cavity with 0.15 mm clearance (zero glass overlap)
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=30.35, depth=44.0, location=(45.0, -25.0, 26.05 + 22.0))
    water = bpy.context.active_object
    water.name = "BeakerWater"
    apply_auto_smooth_edges(water, 30.0)
    water.data.materials.append(make_clean_water_material("Mat_Water"))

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
    # Ch2 Hammer Piezo Force Pulse (amber ring on Ø31 hammer face X=11.0 / bumper X=12.5, parented to StrikerPivot)
    bpy.ops.mesh.primitive_torus_add(
        major_radius=14.5, minor_radius=0.75, major_segments=64, minor_segments=16,
        location=(11.4, -25.0, 43.0), rotation=(0.0, math.radians(90.0), 0.0)
    )
    ch2_ring = bpy.context.active_object
    ch2_ring.name = "Ch2ForcePulse"
    ch2_ring.data.materials.append(make_emissive_material("Mat_Ch2Pulse", (1.0, 0.68, 0.18), 8.0))
    ch2_ring.parent = stk_pivot
    ch2_ring.location = Vector((11.4, -25.0, 43.0)) - stk_vec
    ch2_ring.scale = (0.0, 0.0, 0.0)
    ch2_ring.keyframe_insert(data_path="scale", frame=1)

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
        ring.scale = (0.0, 0.0, 0.0)
        ring.keyframe_insert(data_path="scale", frame=1)
        ch1_ripples.append(ring)

    # --- Soft 3-Point Studio Lighting (prevents harsh rectangular reflection cards) ---
    target_center = (22.0, 5.0, 45.0)
    add_area_light("KeyLight", (250.0, -240.0, 390.0), target_center, energy=2.2e6, size=340.0, color=(1.0, 0.97, 0.94), shape="DISK", spread_deg=105.0, visible_glossy=True)
    add_area_light("FillLight", (-250.0, -150.0, 210.0), target_center, energy=9.5e5, size=270.0, color=(0.82, 0.90, 1.0), shape="RECTANGLE", visible_glossy=False)
    add_area_light("RimLight", (-40.0, 280.0, 230.0), target_center, energy=1.35e6, size=260.0, color=(0.95, 0.98, 1.0), shape="DISK", visible_glossy=True)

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

    # Pulse rings at strike #1 (frame 26) and strike #2 (frame 68) using scale=0 (safe with use_persistent_data=True)
    for f_hit in (26, 68):
        ch2_ring.scale = (0.0, 0.0, 0.0)
        ch2_ring.keyframe_insert(data_path="scale", frame=f_hit - 1)
        ch2_ring.scale = (1.0, 1.0, 1.0)
        ch2_ring.keyframe_insert(data_path="scale", frame=f_hit)
        ch2_ring.scale = (1.35, 1.35, 1.35)
        ch2_ring.keyframe_insert(data_path="scale", frame=f_hit + 10)
        ch2_ring.scale = (0.0, 0.0, 0.0)
        ch2_ring.keyframe_insert(data_path="scale", frame=f_hit + 11)

        for idx, ring in enumerate(ch1_ripples):
            f0 = f_hit + idx * 2
            f1 = f0 + 15
            ring.scale = (0.0, 0.0, 0.0)
            ring.keyframe_insert(data_path="scale", frame=f0 - 1)
            ring.scale = (1.0, 1.0, 1.0)
            ring.keyframe_insert(data_path="scale", frame=f0)
            ring.scale = (1.42, 1.42, 1.0)
            ring.keyframe_insert(data_path="scale", frame=f1)
            ring.scale = (0.0, 0.0, 0.0)
            ring.keyframe_insert(data_path="scale", frame=f1 + 1)

    # Smooth orbital camera showing 14 mm arm, Ø31 Ch2 hammer piezo, Ch1 bottom piezo stage, and 28-hole M3 grid plate
    cam_keys = [
        (1,  (-175.0, -215.0, 178.0)),
        (26, (-135.0, -225.0, 170.0)),   # Hero view: 28-hole grid plate + beaker + Ch2/Ch1 piezos
        (52, (115.0,  -235.0, 165.0)),   # Front-right view showing Ø31 cup & bottom sensing stage
        (76, (195.0,   160.0, 185.0)),   # Rear-right view showing 14 mm arm & wire groove
        (96, (-175.0, -215.0, 178.0)),
    ]
    for f, loc in cam_keys:
        cam_obj.location = Vector(loc)
        cam_obj.keyframe_insert(data_path="location", frame=f)

    return scene


def configure_cycles_rtx4060(scene, samples: int) -> tuple[str, list[str]]:
    """Prefer RTX OptiX RT+Tensor GPU (fallback CUDA) + persistent BVH + anti-flicker Full HD."""
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    active_backend = None
    enabled: list[str] = []

    for backend in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = backend
            prefs.refresh_devices()
            devs = prefs.get_devices_for_type(backend)
            gpu_devs = [d for d in devs if d.type in ("OPTIX", "CUDA")]
            if gpu_devs:
                for d in devs:
                    d.use = d in gpu_devs
                active_backend = backend
                enabled = [d.name for d in gpu_devs]
                break
        except Exception:
            continue

    assert active_backend and enabled, "No OptiX or CUDA GPU device enabled!"

    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    if hasattr(scene.cycles, "use_adaptive_sampling"):
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.025
    scene.cycles.use_denoising = True
    if hasattr(scene.cycles, "denoiser"):
        denoiser_items = [x.identifier for x in scene.cycles.bl_rna.properties["denoiser"].enum_items]
        if active_backend == "OPTIX" and "OPTIX" in denoiser_items:
            scene.cycles.denoiser = "OPTIX"
        elif "OPENIMAGEDENOISE" in denoiser_items:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
    if hasattr(scene.cycles, "denoising_input_passes"):
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    if hasattr(scene.cycles, "denoising_prefilter"):
        scene.cycles.denoising_prefilter = "ACCURATE"
    if hasattr(scene.cycles, "denoising_use_gpu"):
        scene.cycles.denoising_use_gpu = True

    # Anti-flicker & anti-firefly settings
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False
    scene.cycles.blur_glossy = 1.0
    scene.cycles.sample_clamp_direct = 10.0
    scene.cycles.sample_clamp_indirect = 3.0
    if hasattr(scene.cycles, "use_animated_seed"):
        scene.cycles.use_animated_seed = False
    scene.cycles.seed = 42

    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 4
    scene.cycles.transparent_max_bounces = 6
    if hasattr(scene.render, "use_persistent_data"):
        scene.render.use_persistent_data = True
    if hasattr(scene.render, "use_motion_blur"):
        scene.render.use_motion_blur = False

    scene.render.resolution_x = 1920
    scene.render.resolution_y = 1080
    scene.render.resolution_percentage = 100

    assert scene.render.engine == "CYCLES" and scene.cycles.device == "GPU"
    return active_backend, enabled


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
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    scene.render.filepath = str(out_mp4)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    parser = argparse.ArgumentParser()
    parser.add_argument("--asm-dir", type=str, default=None, help="Pre-exported directory containing the assembly STLs")
    parser.add_argument("--out-dir", type=str, default=str(PREVIEW_DIR), help="Output directory for PNG/MP4/BLEND")
    parser.add_argument("--hero-samples", type=int, default=48, help="Cycles samples for hero still (frame 26)")
    parser.add_argument("--video-samples", type=int, default=32, help="Cycles adaptive samples per frame for 96-frame video")
    return parser.parse_args(argv)


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as ascii_tmp:
        asm_dir = Path(args.asm_dir) if args.asm_dir else export_assembly_stls(ascii_tmp)
        scene = setup_scene(asm_dir)

        tmp_hero = Path(ascii_tmp) / "dual_piezo_hero.png"
        tmp_blend = Path(ascii_tmp) / "dual_piezo_robot.blend"
        tmp_mp4 = Path(ascii_tmp) / "dual_piezo_demo.mp4"

        backend, enabled_gpus = configure_cycles_rtx4060(scene, samples=args.hero_samples)

        # 1. Cycles GPU Full HD hero still at frame 26
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(tmp_hero)
        scene.frame_set(26)
        print(f"Rendering 1920x1080 Cycles {backend} hero still on {enabled_gpus} ({args.hero_samples} samples, denoiser={scene.cycles.denoiser})...")
        bpy.ops.render.render(write_still=True)
        assert tmp_hero.exists() and tmp_hero.stat().st_size > 5000, "Hero still render failed"
        shutil.copyfile(tmp_hero, out_dir / "dual_piezo_hero.png")

        # 2. Save .blend while in Cycles GPU mode (preserving Architectural Glass & Water shaders)
        bpy.ops.wm.save_as_mainfile(filepath=str(tmp_blend))
        assert tmp_blend.exists() and tmp_blend.stat().st_size > 50000, ".blend save failed"
        shutil.copyfile(tmp_blend, out_dir / "dual_piezo_robot.blend")

        # 3. Cycles GPU Full HD 96-frame animation (4.0 s @ 24 fps, 1920x1080)
        scene.cycles.samples = args.video_samples
        configure_mp4_output(scene, tmp_mp4)
        print(f"Rendering 96-frame 1920x1080 Cycles {backend} video on {enabled_gpus} ({args.video_samples} adaptive samples, persistent_data=True)...")
        bpy.ops.render.render(animation=True)
        assert tmp_mp4.exists() and tmp_mp4.stat().st_size > 50000, "MP4 rendering produced empty/small output"
        shutil.copyfile(tmp_mp4, out_dir / "dual_piezo_demo.mp4")

    print(f"Dual-Piezo Rev.2 Full HD Cycles {backend} Hero + 96-frame Video artifacts saved successfully.")


if __name__ == "__main__":
    main()
