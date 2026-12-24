"""Render a vertex-color mesh with Blender Cycles and an emission material."""

import argparse
import json
import math
import os
import time

import numpy as np
from PIL import Image


def clear_scene():
    """Remove all default objects."""
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)


def import_mesh(filepath):
    """Import PLY or OBJ mesh and return the object."""
    import bpy

    ext = os.path.splitext(filepath)[1].lower()
    if ext == '.ply':
        bpy.ops.wm.ply_import(filepath=filepath)
    elif ext == '.obj':
        bpy.ops.wm.obj_import(filepath=filepath)
    else:
        raise ValueError(f"Unsupported mesh format: {ext}")

    obj = bpy.context.selected_objects[0]
    bpy.context.view_layer.objects.active = obj
    return obj


def setup_vertex_color_material(obj):
    """Create emission material that reads vertex colors — no lighting."""
    import bpy

    mat = bpy.data.materials.new("VertexColorEmission")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    nodes.clear()

    # Find vertex color attribute name (Col, Color, etc.)
    attr_name = None
    if obj.data.color_attributes:
        attr_name = obj.data.color_attributes[0].name

    # Color Attribute node
    attr_node = nodes.new(type='ShaderNodeVertexColor')
    if attr_name:
        attr_node.layer_name = attr_name

    # Emission shader (no lighting interaction)
    emission = nodes.new(type='ShaderNodeEmission')
    emission.inputs['Strength'].default_value = 1.0

    # Output
    output = nodes.new(type='ShaderNodeOutputMaterial')

    links.new(attr_node.outputs['Color'], emission.inputs['Color'])
    links.new(emission.outputs['Emission'], output.inputs['Surface'])

    obj.data.materials.clear()
    obj.data.materials.append(mat)


def setup_cycles(samples=64, device='GPU', seed=None, use_animated_seed=None):
    """Configure Cycles for emission-only rendering."""
    import bpy

    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'

    # Samples — only for AA (emission has no noise)
    scene.cycles.samples = samples
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.01
    if seed is not None:
        scene.cycles.seed = seed
    if use_animated_seed is not None:
        scene.cycles.use_animated_seed = use_animated_seed

    # No denoising (we want raw AA)
    scene.cycles.use_denoising = False

    # No light bounces (emission only)
    scene.cycles.max_bounces = 0
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0

    # Color management: Standard (no tone mapping)
    scene.view_settings.view_transform = 'Standard'
    scene.view_settings.look = 'None'
    scene.view_settings.exposure = 0.0
    scene.view_settings.gamma = 1.0
    scene.display_settings.display_device = 'sRGB'

    # Output format
    scene.render.image_settings.file_format = 'PNG'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '8'

    # Film: transparent (we'll composite on white bg)
    scene.render.film_transparent = True

    # GPU
    if device == 'GPU':
        scene.cycles.device = 'GPU'
        prefs = bpy.context.preferences.addons['cycles'].preferences
        # Try CUDA first, then OPTIX
        for dev_type in ['CUDA', 'OPTIX']:
            try:
                prefs.compute_device_type = dev_type
                prefs.get_devices()
                gpu_found = any(d.type != 'CPU' for d in prefs.devices)
                if gpu_found:
                    for d in prefs.devices:
                        d.use = (d.type != 'CPU')
                    print(f"  GPU: {dev_type} — " +
                          ", ".join(d.name for d in prefs.devices if d.use))
                    break
            except Exception:
                continue
        else:
            print("  WARNING: No GPU found, falling back to CPU")
            scene.cycles.device = 'CPU'


def add_near_cull_modifier(obj, near_dist):
    """Remove faces with any vertex at or behind the near threshold."""
    import bpy

    ng = bpy.data.node_groups.new("NearFaceCull", "GeometryNodeTree")
    iface = ng.interface
    iface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    iface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    s_campos = iface.new_socket("CamPos", in_out='INPUT', socket_type='NodeSocketVector')
    s_fwd = iface.new_socket("Forward", in_out='INPUT', socket_type='NodeSocketVector')
    nodes, links = ng.nodes, ng.links

    gin = nodes.new("NodeGroupInput")
    gout = nodes.new("NodeGroupOutput")

    # PER-VERTEX depth = dot(Position - CamPos, Forward)  (point-domain field).
    pos = nodes.new("GeometryNodeInputPosition")
    sub = nodes.new("ShaderNodeVectorMath"); sub.operation = 'SUBTRACT'
    links.new(pos.outputs["Position"], sub.inputs[0])
    links.new(gin.outputs["CamPos"], sub.inputs[1])
    dot = nodes.new("ShaderNodeVectorMath"); dot.operation = 'DOT_PRODUCT'
    links.new(sub.outputs["Vector"], dot.inputs[0])
    links.new(gin.outputs["Forward"], dot.inputs[1])

    # FunctionNodeCompare has many same-named A/B sockets -> use the FLOAT pair by index.
    cmp = nodes.new("FunctionNodeCompare")
    cmp.data_type = 'FLOAT'; cmp.operation = 'LESS_EQUAL'
    links.new(dot.outputs["Value"], cmp.inputs[0])      # per-vertex depth
    cmp.inputs[1].default_value = float(near_dist)

    dele = nodes.new("GeometryNodeDeleteGeometry")
    dele.domain = 'POINT'; dele.mode = 'ALL'            # delete near verts + their faces
    links.new(gin.outputs["Geometry"], dele.inputs["Geometry"])
    links.new(cmp.outputs["Result"], dele.inputs["Selection"])
    links.new(dele.outputs["Geometry"], gout.inputs["Geometry"])

    mod = obj.modifiers.new("NearFaceCull", 'NODES')
    mod.node_group = ng
    mod.show_render = True
    mod.show_viewport = True
    # Remember input identifiers for per-frame updates (modifier[identifier] = value).
    mod["_id_campos"] = s_campos.identifier
    mod["_id_fwd"] = s_fwd.identifier
    print(f"  [near-cull] per-face GN cull added: any vertex view-depth <= {near_dist}")
    return mod


def update_near_cull(obj, cam_obj, near_dist):
    """Refresh the NearFaceCull modifier's camera params for the current view.
    Computes camera position + forward (Blender camera looks down local -Z) in world
    space; mesh Position is also world-space here (mesh matrix_world is identity for
    coord='default'). depth = dot(vertex - CamPos, Forward)."""
    from mathutils import Vector
    mod = obj.modifiers.get("NearFaceCull")
    if mod is None:
        return
    cam_pos = cam_obj.matrix_world.translation
    fwd = (cam_obj.matrix_world.to_3x3() @ Vector((0.0, 0.0, -1.0))).normalized()
    mod[mod["_id_campos"]] = (cam_pos.x, cam_pos.y, cam_pos.z)
    mod[mod["_id_fwd"]] = (fwd.x, fwd.y, fwd.z)
    # Setting modifier id-properties does not auto-tag the depsgraph; force re-eval so
    # bpy.ops.render.render() uses the updated cull (otherwise the render ignores it).
    obj.update_tag()


def set_camera(
    camera_angle_x,
    transform_matrix,
    W,
    H,
    clip_start=0.01,
    clip_end=100.0,
    *,
    camera_angle_y=None,
    focal_x=None,
    focal_y=None,
    principal_x=None,
    principal_y=None,
):
    """Create/update a camera while preserving fx, fy, cx, and cy when supplied."""
    import bpy
    from mathutils import Matrix

    # Reuse existing or create new
    if "RenderCam" in bpy.data.objects:
        cam_obj = bpy.data.objects["RenderCam"]
        cam_data = cam_obj.data
    else:
        cam_data = bpy.data.cameras.new("RenderCam")
        cam_obj = bpy.data.objects.new("RenderCam", cam_data)
        bpy.context.scene.collection.objects.link(cam_obj)

    focal_x = (
        float(focal_x)
        if focal_x is not None
        else float(W) / (2.0 * math.tan(float(camera_angle_x) * 0.5))
    )
    if focal_y is not None:
        focal_y = float(focal_y)
    elif camera_angle_y is not None:
        focal_y = float(H) / (2.0 * math.tan(float(camera_angle_y) * 0.5))
    else:
        # Backward-compatible square-pixel interpretation of legacy fovx-only
        # camera JSON and NeRF-Synthetic transforms.
        focal_y = focal_x
    principal_x = float(W) * 0.5 if principal_x is None else float(principal_x)
    principal_y = float(H) * 0.5 if principal_y is None else float(principal_y)
    values = (focal_x, focal_y, principal_x, principal_y)
    if not all(math.isfinite(value) for value in values) or focal_x <= 0 or focal_y <= 0:
        raise ValueError(f"Invalid camera intrinsics: fx/fy/cx/cy={values}")

    scene = bpy.context.scene
    scene.render.resolution_x = W
    scene.render.resolution_y = H
    scene.render.resolution_percentage = 100
    # Blender's horizontal camera fit realizes fy/fx through the pixel-aspect
    # ratio x/y. Keep both components >= 1 because Blender clamps the smaller
    # component in this fit mode instead of treating arbitrary scaled pairs as
    # equivalent.
    pixel_ratio = focal_y / focal_x
    if pixel_ratio >= 1.0:
        scene.render.pixel_aspect_x = pixel_ratio
        scene.render.pixel_aspect_y = 1.0
    else:
        scene.render.pixel_aspect_x = 1.0
        scene.render.pixel_aspect_y = 1.0 / pixel_ratio

    sensor_width = 36.0
    cam_data.sensor_fit = 'HORIZONTAL'
    cam_data.sensor_width = sensor_width
    cam_data.lens = focal_x * sensor_width / float(W)
    cam_data.shift_x = (float(W) * 0.5 - principal_x) / float(W)
    cam_data.shift_y = (
        (principal_y - float(H) * 0.5)
        * (scene.render.pixel_aspect_y / scene.render.pixel_aspect_x)
        / float(W)
    )
    cam_data.clip_start = clip_start
    cam_data.clip_end = clip_end

    # Pose: transform_matrix is c2w in OpenGL convention = Blender convention
    c2w = Matrix([list(row) for row in transform_matrix])
    cam_obj.matrix_world = c2w

    scene.camera = cam_obj


def render_frame(output_path):
    """Render current frame and save."""
    import bpy

    bpy.context.scene.render.filepath = output_path
    bpy.ops.render.render(write_still=True)


def composite_on_bg(png_path, color=(255, 255, 255)):
    """If rendered with transparent film, composite RGBA on the given bg color."""
    img = Image.open(png_path)
    if img.mode == 'RGBA':
        bg = Image.new('RGB', img.size, color)
        bg.paste(img, mask=img.split()[3])
        bg.save(png_path)


def load_cameras_nerf_synthetic(dataset_path, split="test"):
    """Load cameras from nerf_synthetic transforms JSON."""
    json_path = os.path.join(dataset_path, f"transforms_{split}.json")
    with open(json_path) as f:
        meta = json.load(f)

    fovx = meta["camera_angle_x"]
    cameras = []

    for frame in meta["frames"]:
        fp = frame["file_path"]
        if not os.path.isabs(fp):
            fp = os.path.join(dataset_path, fp)
        for ext in ["", ".png", ".jpg"]:
            if os.path.exists(fp + ext):
                fp = fp + ext
                break

        img = Image.open(fp)
        W, H = img.size
        c2w = np.array(frame["transform_matrix"], dtype=np.float64)
        cameras.append({
            "fp": fp, "W": W, "H": H,
            "fovx": fovx, "c2w": c2w,
        })

    return cameras


def load_cameras_metadata(dataset_path, split="test"):
    """Load cameras from metadata.json (multi-scale)."""
    meta_path = os.path.join(dataset_path, "metadata.json")
    with open(meta_path) as f:
        meta = json.load(f)[split]

    cameras = []
    for i in range(len(meta["file_path"])):
        fp = meta["file_path"][i]
        if not os.path.isabs(fp):
            fp = os.path.join(dataset_path, fp)

        img = Image.open(fp)
        W, H = img.size
        focal = meta["focal"][i]
        c2w = np.array(meta["cam2world"][i], dtype=np.float64)
        fovx = 2 * math.atan(W / (2 * focal))

        cameras.append({
            "fp": fp, "W": W, "H": H,
            "fovx": fovx, "c2w": c2w,
        })

    return cameras


def main():
    parser = argparse.ArgumentParser(description="Render mesh with Blender Cycles")
    parser.add_argument("--mesh", required=True, help="Path to PLY mesh file")
    parser.add_argument("--dataset", required=True, help="Path to dataset directory")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--split", default="test")
    parser.add_argument("--samples", type=int, default=64, help="Cycles samples (for AA)")
    parser.add_argument("--cycles-seed", type=int, default=None,
                        help="Explicit Cycles sampling seed. Default: keep Blender's default.")
    parser.add_argument("--cycles-animated-seed", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Enable or disable Blender's animated Cycles seed. "
                             "Default: keep Blender's default.")
    parser.add_argument("--device", default="GPU", choices=["GPU", "CPU"])
    parser.add_argument("--white_background", action="store_true", default=True)
    parser.add_argument("--background", default=None, choices=["white", "black"],
                        help="Composite/GT background color; overrides --white_background. "
                             "Use black for mip360/COLMAP (matches phase2 DC). Default: white.")
    parser.add_argument("--coord", default="default", choices=["default", "neus2", "nvdiffrec"],
                        help="Coordinate convention for mesh")
    parser.add_argument("--start-idx", type=int, default=0, help="Start camera index (inclusive)")
    parser.add_argument("--end-idx", type=int, default=-1, help="End camera index (exclusive, -1=all)")
    parser.add_argument("--cameras_json", default=None,
                        help="Load cameras from a JSON [{fp,W,H,fovx,c2w}] exported by "
                             "export_cameras_json.py (for COLMAP/mip360; overrides dataset auto-detect)")
    parser.add_argument("--clip_start", type=float, default=0.01, help="Camera near clip (Blender units)")
    parser.add_argument("--clip_end", type=float, default=100.0,
                        help="Camera far clip. Default 100 fits bounded synthetic scenes; "
                             "increase for mip360 (large COLMAP world scale) to avoid clipping the background shell.")
    parser.add_argument("--near_cull_dist", type=float, default=0.0,
                        help="Remove faces with any vertex at depth <= this distance. Zero disables culling.")
    parser.add_argument("--resume", action="store_true", help="Reuse existing image pairs with unchanged settings.")
    args = parser.parse_args()

    t0 = time.time()

    # Convert all paths to absolute BEFORE bpy init (bpy may change cwd)
    args.mesh = os.path.abspath(args.mesh)
    args.dataset = os.path.abspath(args.dataset)
    args.output = os.path.abspath(args.output)

    # Load cameras first (before bpy init to avoid import order issues)
    meta_path = os.path.join(args.dataset, "metadata.json")
    if args.cameras_json:
        with open(args.cameras_json) as f:
            cameras = json.load(f)  # [{fp, W, H, fovx, c2w(4x4 list)}], OpenGL/Blender c2w
        print(f"Loaded {len(cameras)} cameras from {args.cameras_json}")
    elif os.path.exists(meta_path):
        cameras = load_cameras_metadata(args.dataset, args.split)
        print(f"Loaded {len(cameras)} cameras from metadata.json ({args.split})")
    else:
        cameras = load_cameras_nerf_synthetic(args.dataset, args.split)
        print(f"Loaded {len(cameras)} cameras from transforms_{args.split}.json")

    # Setup Blender
    import bpy
    from mathutils import Matrix

    clear_scene()
    print(f"Importing mesh: {args.mesh}")
    obj = import_mesh(args.mesh)
    n_verts = len(obj.data.vertices)
    n_faces = len(obj.data.polygons)
    print(f"  {n_verts:,} vertices, {n_faces:,} faces")

    # Apply coordinate transform to mesh object
    if args.coord == "nvdiffrec":
        # nvdiffrec mesh is in Rx(90°) space; undo by rotating -90° around X
        import mathutils
        Rx_neg90 = mathutils.Matrix.Rotation(-math.pi / 2, 4, 'X')
        obj.matrix_world = Rx_neg90
        print("  Applied nvdiffrec coord transform (Rx -90°)")
    elif args.coord == "neus2":
        # neus2 mesh is in scaled/permuted space; transform to NeRF world space
        # neus2 internal: axes permuted (x→y, y→z, z→x), scaled by 0.33, offset 0.5
        NERF_SCALE = 0.33
        OFFSET = 0.5
        # The mesh is stored in neus2's internal space. To get back to NeRF space:
        # world_xyz = (internal_xyz - OFFSET) / NERF_SCALE, with axis unpermute
        # internal: [x_int, y_int, z_int] where x_int=y_nerf, y_int=z_nerf, z_int=x_nerf
        # So: x_nerf = z_int, y_nerf = x_int, z_int = y_int
        # Plus scale + offset
        T = Matrix([
            [0, 0, 1/NERF_SCALE, -OFFSET/NERF_SCALE],
            [1/NERF_SCALE, 0, 0, -OFFSET/NERF_SCALE],
            [0, 1/NERF_SCALE, 0, -OFFSET/NERF_SCALE],
            [0, 0, 0, 1],
        ])
        obj.matrix_world = T
        print("  Applied neus2 coord transform")

    setup_vertex_color_material(obj)
    setup_cycles(
        samples=args.samples,
        device=args.device,
        seed=args.cycles_seed,
        use_animated_seed=args.cycles_animated_seed,
    )

    # Resolve background: --background overrides legacy --white_background (default white).
    bg_mode = args.background if args.background is not None else ("white" if args.white_background else "black")
    bg_color = (255, 255, 255) if bg_mode == "white" else (0, 0, 0)
    # Transparent film + manual composite onto bg_color (works for white and black).
    bpy.context.scene.render.film_transparent = True

    # Render each camera
    renders_dir = os.path.join(args.output, "renders")
    gt_dir = os.path.join(args.output, "gt")
    os.makedirs(renders_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)

    # Apply index range
    start_idx = args.start_idx
    end_idx = len(cameras) if args.end_idx == -1 else min(args.end_idx, len(cameras))
    if start_idx > 0 or end_idx < len(cameras):
        print(f"  Rendering index range [{start_idx}, {end_idx}) of {len(cameras)}")

    rendered_count = 0
    existing_count = 0
    for i, cam in enumerate(cameras):
        if i < start_idx or i >= end_idx:
            continue
        out_path = os.path.join(renders_dir, f"{i:05d}.png")
        gt_path = os.path.join(gt_dir, f"{i:05d}.png")
        if args.resume and os.path.exists(out_path) and os.path.exists(gt_path):
            existing_count += 1
            continue

        set_camera(
            cam["fovx"], cam["c2w"], cam["W"], cam["H"],
            args.clip_start, args.clip_end,
            camera_angle_y=cam.get("fovy"),
            focal_x=cam.get("fx", cam.get("focal_x")),
            focal_y=cam.get("fy", cam.get("focal_y")),
            principal_x=cam.get("cx", cam.get("principal_x")),
            principal_y=cam.get("cy", cam.get("principal_y")),
        )
        # Per-face near cull (Blender-native). Depth uses world-space mesh Position vs
        # world camera, valid when the mesh matrix_world is identity (coord='default').
        if args.near_cull_dist > 0:
            if args.coord != "default":
                if not obj.get("_near_cull_warned"):
                    print(f"  [near-cull] WARNING: --near_cull_dist with --coord {args.coord} "
                          f"(mesh has a world transform) unsupported; skipping near-cull.")
                    obj["_near_cull_warned"] = True
            else:
                if not obj.modifiers.get("NearFaceCull"):
                    add_near_cull_modifier(obj, args.near_cull_dist)
                update_near_cull(obj, bpy.data.objects["RenderCam"], args.near_cull_dist)
        render_frame(out_path)

        # Composite RGBA onto chosen bg color
        composite_on_bg(out_path, bg_color)

        # Save GT (composite alpha onto same bg color if present)
        raw = Image.open(cam["fp"])
        if raw.mode == "RGBA":
            bg = Image.new("RGB", raw.size, bg_color)
            bg.paste(raw, mask=raw.split()[3])
            gt_img = bg
        else:
            gt_img = raw.convert("RGB")
        # Multi-scale camera lists (e.g. ms-mip360 --load_allres exports) render at a
        # per-scale (W,H) below the stored GT file resolution: BOX-downsample the GT to
        # the render size so the (render, gt) pair matches, and hard-fail on any residual
        # mismatch instead of writing a silently unusable pair. Single-scale paths are
        # unaffected (sizes already match -> no-op).
        target_wh = (int(cam["W"]), int(cam["H"]))
        if gt_img.size != target_wh:
            gt_img = gt_img.resize(target_wh, Image.BOX)
        assert gt_img.size == target_wh, f"GT size {gt_img.size} != render size {target_wh}"
        gt_img.save(os.path.join(gt_dir, f"{i:05d}.png"))

        elapsed = time.time() - t0
        rendered_count += 1
        fps = rendered_count / elapsed
        print(f"  [{i+1}/{len(cameras)}] {elapsed:.0f}s ({fps:.1f} fps)")

    print(f"\nDone. {rendered_count} rendered, {existing_count} existing frames → {renders_dir}")
    print(f"Total: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
