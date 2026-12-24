"""
Render a COLMAP/DTU mesh with Blender Cycles on the same cameras used by SPIRE.

The common Blender renderer handles NeRF synthetic JSON cameras. DTU
uses COLMAP sparse cameras, so this utility mirrors
scene.dataset_readers.readColmapSceneInfo for camera ordering/splitting and uses
the same resolution rule as utils.camera_utils.loadCam.
"""

import argparse
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

_COLMAP_SPEC = importlib.util.spec_from_file_location(
    "_spire_colmap_loader", REPO_ROOT / "scene" / "colmap_loader.py"
)
_COLMAP = importlib.util.module_from_spec(_COLMAP_SPEC)
_COLMAP_SPEC.loader.exec_module(_COLMAP)
qvec2rotmat = _COLMAP.qvec2rotmat
read_extrinsics_binary = _COLMAP.read_extrinsics_binary
read_extrinsics_text = _COLMAP.read_extrinsics_text
read_intrinsics_binary = _COLMAP.read_intrinsics_binary
read_intrinsics_text = _COLMAP.read_intrinsics_text


def clear_scene():
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_mesh(filepath):
    import bpy

    ext = os.path.splitext(filepath)[1].lower()
    if ext == ".ply":
        if hasattr(bpy.ops.wm, "ply_import"):
            bpy.ops.wm.ply_import(filepath=filepath)
        else:
            bpy.ops.import_mesh.ply(filepath=filepath)
    elif ext == ".obj":
        if hasattr(bpy.ops.wm, "obj_import"):
            bpy.ops.wm.obj_import(filepath=filepath)
        else:
            bpy.ops.import_scene.obj(filepath=filepath)
    else:
        raise ValueError(f"Unsupported mesh format: {ext}")

    obj = bpy.context.selected_objects[0]
    bpy.context.view_layer.objects.active = obj
    return obj


def setup_vertex_color_material(obj):
    import bpy

    mat = bpy.data.materials.new("VertexColorEmission")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    attr_name = None
    if obj.data.color_attributes:
        attr_name = obj.data.color_attributes[0].name

    attr_node = nodes.new(type="ShaderNodeVertexColor")
    if attr_name:
        attr_node.layer_name = attr_name

    emission = nodes.new(type="ShaderNodeEmission")
    emission.inputs["Strength"].default_value = 1.0

    output = nodes.new(type="ShaderNodeOutputMaterial")
    links.new(attr_node.outputs["Color"], emission.inputs["Color"])
    links.new(emission.outputs["Emission"], output.inputs["Surface"])

    obj.data.materials.clear()
    obj.data.materials.append(mat)


def setup_cycles(samples, device):
    import bpy

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.01
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 0
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0

    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.display_settings.display_device = "sRGB"

    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.film_transparent = True

    if device == "GPU":
        scene.cycles.device = "GPU"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for dev_type in ("CUDA", "OPTIX"):
            try:
                prefs.compute_device_type = dev_type
                prefs.get_devices()
                gpu_devices = [d for d in prefs.devices if d.type != "CPU"]
                if gpu_devices:
                    for dev in prefs.devices:
                        dev.use = dev.type != "CPU"
                    print("GPU:", dev_type, ", ".join(d.name for d in gpu_devices))
                    break
            except Exception:
                continue
        else:
            print("WARNING: no GPU device found, falling back to CPU")
            scene.cycles.device = "CPU"


def setup_world(background):
    import bpy

    color = (1, 1, 1, 1) if background == "white" else (0, 0, 0, 1)
    world = bpy.data.worlds.new("RenderWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    bg.inputs["Color"].default_value = color
    bg.inputs["Strength"].default_value = 1.0
    bpy.context.scene.world = world


def set_camera(focal_x, focal_y, principal_x, principal_y, c2w, width, height):
    import bpy
    from mathutils import Matrix

    if "RenderCam" in bpy.data.objects:
        cam_obj = bpy.data.objects["RenderCam"]
        cam_data = cam_obj.data
    else:
        cam_data = bpy.data.cameras.new("RenderCam")
        cam_obj = bpy.data.objects.new("RenderCam", cam_data)
        bpy.context.scene.collection.objects.link(cam_obj)

    scene = bpy.context.scene
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = focal_x / focal_y

    sensor_width = 36.0
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = sensor_width
    cam_data.lens = focal_x * sensor_width / width
    cam_data.shift_x = (width * 0.5 - principal_x) / width
    cam_data.shift_y = (principal_y - height * 0.5) * scene.render.pixel_aspect_y / width
    cam_data.clip_start = 0.01
    cam_data.clip_end = 100.0
    cam_obj.matrix_world = Matrix([list(row) for row in c2w])

    scene.camera = cam_obj


def render_frame(output_path):
    import bpy

    bpy.context.scene.render.filepath = output_path
    bpy.ops.render.render(write_still=True)


def composite_on_background(png_path, background):
    img = Image.open(png_path)
    if img.mode != "RGBA":
        return
    color = (255, 255, 255) if background == "white" else (0, 0, 0)
    bg = Image.new("RGB", img.size, color)
    bg.paste(img, mask=img.split()[3])
    bg.save(png_path)


def find_sibling_mask(image_path):
    path = Path(image_path)
    mask_dir = path.parent.parent / "mask"
    if not mask_dir.is_dir():
        return None

    candidates = [
        mask_dir / path.name,
        mask_dir / f"{path.stem}.png",
        mask_dir / f"{path.stem}.jpg",
    ]
    try:
        idx = int(path.stem)
    except ValueError:
        idx = None
    if idx is not None:
        candidates.extend([
            mask_dir / f"{idx:03d}.png",
            mask_dir / f"{idx:04d}.png",
            mask_dir / f"{idx:06d}.png",
        ])

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def scaled_size(width, height, resolution):
    if resolution in (1, 2, 4, 8):
        return round(width / resolution), round(height / resolution)

    if resolution == -1:
        if width > 1600:
            scale = width / 1600
        else:
            scale = 1.0
    else:
        scale = width / float(resolution)

    return int(width / scale), int(height / scale)


def parse_intrinsics(intr):
    if intr.model == "SIMPLE_PINHOLE":
        fx = fy = float(intr.params[0])
        cx = float(intr.params[1])
        cy = float(intr.params[2])
    elif intr.model == "PINHOLE":
        fx = float(intr.params[0])
        fy = float(intr.params[1])
        cx = float(intr.params[2])
        cy = float(intr.params[3])
    else:
        raise ValueError(f"Unsupported COLMAP camera model: {intr.model}")
    return fx, fy, cx, cy


def scale_intrinsics(intr, width, height):
    fx, fy, cx, cy = parse_intrinsics(intr)
    scale_x = width / float(intr.width)
    scale_y = height / float(intr.height)
    return fx * scale_x, fy * scale_y, cx * scale_x, cy * scale_y


def colmap_to_blender_c2w(extr):
    r_cw = qvec2rotmat(extr.qvec)
    center = -r_cw.T @ np.asarray(extr.tvec)

    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = r_cw.T
    c2w[:3, 3] = center

    # COLMAP/OpenCV camera coordinates: +Z forward, +Y down.
    # Blender camera coordinates: -Z forward, +Y up.
    c2w[:3, 1:3] *= -1.0
    return c2w


def read_colmap_model(sparse_dir):
    sparse_dir = Path(sparse_dir)
    try:
        extrinsics = read_extrinsics_binary(str(sparse_dir / "images.bin"))
        intrinsics = read_intrinsics_binary(str(sparse_dir / "cameras.bin"))
    except Exception:
        extrinsics = read_extrinsics_text(str(sparse_dir / "images.txt"))
        intrinsics = read_intrinsics_text(str(sparse_dir / "cameras.txt"))
    return extrinsics, intrinsics


def load_cameras(dataset, images_name, split, eval_split, llffhold, resolution):
    dataset = Path(dataset)
    sparse_dir = dataset / "sparse" / "0"
    image_dir = dataset / images_name
    extrinsics, intrinsics = read_colmap_model(sparse_dir)

    cameras = []
    for extr in extrinsics.values():
        intr = intrinsics[extr.camera_id]
        image_path = image_dir / os.path.basename(extr.name)
        image = Image.open(image_path)
        width, height = image.size
        out_w, out_h = scaled_size(width, height, resolution)
        fx, fy, cx, cy = scale_intrinsics(intr, out_w, out_h)
        cameras.append(
            {
                "name": image_path.stem,
                "image_path": image_path,
                "width": out_w,
                "height": out_h,
                "focal_x": fx,
                "focal_y": fy,
                "principal_x": cx,
                "principal_y": cy,
                "c2w": colmap_to_blender_c2w(extr),
            }
        )

    cameras.sort(key=lambda cam: cam["name"])
    if eval_split:
        if split == "train":
            cameras = [c for idx, c in enumerate(cameras) if idx % llffhold != 0]
        elif split == "test":
            cameras = [c for idx, c in enumerate(cameras) if idx % llffhold == 0]
        else:
            raise ValueError(f"Unsupported split: {split}")
    elif split != "train":
        raise ValueError("When --eval is not set, only the train split exists.")

    return cameras


def save_gt(camera, output_path, background):
    image_path = camera["image_path"]
    image = Image.open(image_path)
    if image.size != (camera["width"], camera["height"]):
        image = image.resize((camera["width"], camera["height"]))
    if "A" in image.getbands():
        image = image.convert("RGBA")
    else:
        image = image.convert("RGBA")
        mask_path = find_sibling_mask(image_path)
        if mask_path is not None:
            mask = Image.open(mask_path).convert("L")
            if mask.size != image.size:
                mask = mask.resize(image.size)
            image.putalpha(mask)
    color = (255, 255, 255, 255) if background == "white" else (0, 0, 0, 255)
    bg = Image.new("RGBA", image.size, color)
    Image.alpha_composite(bg, image).convert("RGB").save(output_path)


def main():
    parser = argparse.ArgumentParser(description="Render DTU/COLMAP cameras with Blender")
    parser.add_argument("--mesh", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--images", default="images")
    parser.add_argument("--split", default="train", choices=("train", "test"))
    parser.add_argument("--eval", action="store_true", dest="eval_split")
    parser.add_argument("--llffhold", type=int, default=8)
    parser.add_argument("--resolution", type=int, default=-1)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--device", default="GPU", choices=("GPU", "CPU"))
    parser.add_argument("--background", default="black", choices=("black", "white"))
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--end-idx", type=int, default=0)
    args = parser.parse_args()

    cameras = load_cameras(
        args.dataset,
        args.images,
        args.split,
        args.eval_split,
        args.llffhold,
        args.resolution,
    )
    end_idx = args.end_idx if args.end_idx > 0 else len(cameras)
    cameras = cameras[args.start_idx:end_idx]

    renders_dir = Path(args.output) / "renders"
    gt_dir = Path(args.output) / "gt"
    renders_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loaded {len(cameras)} cameras")
    clear_scene()
    mesh = import_mesh(args.mesh)
    setup_vertex_color_material(mesh)
    setup_cycles(args.samples, args.device)
    setup_world(args.background)

    for local_idx, camera in enumerate(cameras, start=args.start_idx):
        filename = f"{local_idx:05d}.png"
        print(
            f"[{local_idx + 1}/{end_idx}] {camera['name']} "
            f"{camera['width']}x{camera['height']}"
        )
        set_camera(
            camera["focal_x"],
            camera["focal_y"],
            camera["principal_x"],
            camera["principal_y"],
            camera["c2w"],
            camera["width"],
            camera["height"],
        )
        render_path = renders_dir / filename
        gt_path = gt_dir / filename
        render_frame(str(render_path))
        composite_on_background(render_path, args.background)
        save_gt(camera, gt_path, args.background)


if __name__ == "__main__":
    main()
