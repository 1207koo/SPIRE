import os
import re

import numpy as np
import torch
import torch.nn.functional as F
import trimesh
from einops import einsum
from utils.graphics_utils import centered_intrinsics
from tqdm import tqdm

from scene import TriangleModel
from scene.triangle_model import write_mesh_ply_with_opacity
from utils.tetmesh import marching_tetrahedra


def detect_extraction_mode(source_path, scene_name="", requested="auto"):
    if requested != "auto":
        return requested

    basename = os.path.basename(os.path.normpath(source_path)).lower()
    scene = (scene_name or "").lower()
    looks_like_dtu = (
        re.fullmatch(r"scan\d+", basename) is not None
        or re.fullmatch(r"(dtu_)?scan\d+", scene) is not None
        or re.fullmatch(r"dtu_\d+", scene) is not None
    )
    if looks_like_dtu and os.path.isdir(os.path.join(source_path, "sparse")) and os.path.isdir(os.path.join(source_path, "mask")):
        return "dtu_tsdf"
    return "generic"


def _write_trimesh_for_phase2(mesh, path):
    colors = None
    if getattr(mesh, "visual", None) is not None and hasattr(mesh.visual, "vertex_colors"):
        colors = mesh.visual.vertex_colors
    write_mesh_ply_with_opacity(
        path,
        np.asarray(mesh.vertices),
        np.asarray(mesh.faces),
        colors,
        np.ones((len(mesh.vertices),), dtype=np.float32),
    )


def _open3d_to_trimesh(mesh):
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    colors = np.asarray(mesh.vertex_colors)
    vertex_colors = None
    if colors.shape[0] == vertices.shape[0]:
        vertex_colors = np.clip(colors * 255.0, 0, 255).astype(np.uint8)
    return trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=vertex_colors, process=False)


def triangle_model_to_trimesh(triangles):
    vertices = triangles.get_vertices.detach().cpu().numpy()
    faces = triangles.get_triangle_indices.detach().cpu().numpy()
    sh_dc = triangles._features_dc.detach().cpu().numpy().reshape(-1, 3)
    colors = np.clip(0.5 + 0.28209479177387814 * sh_dc, 0.0, 1.0)
    vertex_colors = (colors * 255.0).astype(np.uint8)
    return trimesh.Trimesh(vertices=vertices, faces=faces, vertex_colors=vertex_colors, process=False)


@torch.no_grad()
def evaluate_alpha(points, views, gaussians, pipeline, background, kernel_size, integrate_func, return_color=False):
    final_alpha = torch.ones((points.shape[0]), dtype=torch.float32, device="cuda")
    if return_color:
        final_color = torch.ones((points.shape[0], 3), dtype=torch.float32, device="cuda")
    for view in tqdm(views, desc="Mesh extraction (alpha eval)"):
        ret = integrate_func(points, view, gaussians, pipeline, background, kernel_size=kernel_size)
        alpha_integrated = ret["alpha_integrated"]
        if return_color:
            color_integrated = ret["color_integrated"]
            final_color = torch.where((alpha_integrated < final_alpha).reshape(-1, 1), color_integrated, final_color)
        final_alpha = torch.min(final_alpha, alpha_integrated)
    alpha = 1 - final_alpha
    if return_color:
        return alpha, final_color
    return alpha


@torch.no_grad()
def compute_gaussian_importance(gaussians, views, near=0.02, far=1e6, view_adaptive=True,
                                view_count_pow=1.0, proj_area_pow=0.5):
    """Per-Gaussian importance score for adaptive thinning.

    importance = opacity * view_count^view_count_pow * mean_projected_area^proj_area_pow

    - opacity (with 3D filter): faint Gaussians contribute little surface.
    - view_count: # of training views whose frustum contains the Gaussian center; a
      Gaussian seen in only one / a few views gets a low count.
    - mean_projected_area: (focal * world_scale / depth)^2 averaged over the views that see
      it; far Gaussians project small. proj_area_pow < 1 softens this so genuinely
      detailed (small-scale) but well-seen Gaussians are NOT over-penalised.

    view_adaptive=False -> importance = opacity only. Returns (importance[N], view_count[N]).
    Projection mirrors scene.gaussian_model.get_frustum_mask (same einsum + view chunking).
    """
    xyz = gaussians.get_xyz
    N = xyz.shape[0]
    opacity = gaussians.get_opacity_with_3D_filter.reshape(-1)
    if not view_adaptive or len(views) == 0:
        return opacity.clone(), torch.zeros(N, device=xyz.device)

    device = xyz.device
    scale_world = gaussians.get_scaling_with_3D_filter.max(dim=-1)[0]          # [N]
    intrinsics = centered_intrinsics(views, device)
    view_mats = torch.stack([c.world_view_transform for c in views], dim=0).transpose(1, 2)  # [V,4,4]
    homo = torch.cat([xyz, torch.ones_like(xyz[:, :1])], dim=-1)              # [N,4]

    view_count = torch.zeros(N, device=device)
    proj_area_sum = torch.zeros(N, device=device)
    n_view = view_mats.shape[0]
    vbatch = max(1, int(1.2e8 // max(N, 1)))     # bound (vbatch*N) intermediate, as in get_frustum_mask
    for s in range(0, n_view, vbatch):
        vm = view_mats[s:s + vbatch]
        intr = intrinsics[s:s + vbatch]
        view_points = einsum(vm, homo, "n_view b c, N c -> n_view N b")[:, :, :3]
        uv = einsum(intr, view_points, "n_view b c, n_view N c -> n_view N b")
        z = uv[:, :, -1:]
        uv2 = uv[:, :, :2] / z
        u, v = uv2[:, :, 0], uv2[:, :, 1]
        width = 2 * intr[:, 0, 2:3]
        height = 2 * intr[:, 1, 2:3]
        depth = view_points[:, :, -1]
        in_frustum = (depth >= near) & (depth <= far) & (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
        view_count += in_frustum.sum(dim=0).float()
        focal = intr[:, 0, 0]                                                # [b] (focal_x)
        proj_r = focal[:, None] * scale_world[None, :] / depth.clamp_min(1e-6)
        proj_area_sum += (in_frustum.float() * proj_r * proj_r).sum(dim=0)

    mean_proj_area = proj_area_sum / view_count.clamp_min(1.0)
    importance = (opacity
                  * view_count.clamp_min(1.0) ** view_count_pow
                  * mean_proj_area.clamp_min(1e-12) ** proj_area_pow)
    return importance, view_count


@torch.no_grad()
def select_gaussians_for_target(gaussians, views, target_tetra_points, near=0.02, far=1e6,
                                view_adaptive=True, points_per_gaussian=9,
                                view_count_pow=1.0, proj_area_pow=0.5):
    """Pick the highest-importance Gaussians so the resulting tetra-point count
    (~points_per_gaussian per kept Gaussian, BEFORE frustum cull) is near
    target_tetra_points. Returns a boolean mask[N], or None to keep all.

    Top-K by importance (= an importance-threshold binary search collapsed into one sort).
    Keeping high-importance Gaussians preserves dense / well-seen regions while
    dropping far / few-view ones. The actual post-cull tetra-point and final mesh
    vertex counts are logged by the caller so the point<->vertex ratio can be calibrated.
    """
    N = gaussians.get_xyz.shape[0]
    target_gaussians = int(round(target_tetra_points / max(points_per_gaussian, 1)))
    target_gaussians = max(1, min(N, target_gaussians))
    if target_gaussians >= N:
        print(f"Keeping all {N:,} Gaussians for triangulation.")
        return None
    importance, _ = compute_gaussian_importance(
        gaussians, views, near, far, view_adaptive, view_count_pow, proj_area_pow)
    thr = torch.topk(importance, target_gaussians, largest=True).values.min()
    mask = importance >= thr
    kept = int(mask.sum())
    print(f"Selected {kept:,} of {N:,} Gaussians for triangulation.")
    return mask


@torch.no_grad()
def extract_generic_marching_tetra_mesh(output_dir, views, gaussians, pipeline, background, kernel_size,
                                        integrate_func, near=0.02, far=1e6, alpha_threshold=0.5,
                                        n_binary_steps=8, filter_mesh=False,
                                        target_mesh_vertices=None, tetra_point_cap=None,
                                        view_adaptive_tetra=True, mesh_vertex_ratio=1.15,
                                        view_count_pow=1.0, proj_area_pow=0.5):
    import hashlib
    from tetranerf.utils.extension import cpp

    extract_dir = os.path.join(output_dir, "gof_mesh")
    os.makedirs(extract_dir, exist_ok=True)

    # Limit tetrahedralization points by selecting complete Gaussians.
    # Convert the target mesh vertex count through mesh_vertex_ratio unless
    # tetra_point_cap specifies the point budget directly.
    gaussian_mask = None
    if tetra_point_cap is not None or target_mesh_vertices is not None:
        if tetra_point_cap is not None:
            tgt_pts = int(tetra_point_cap)
        else:
            tgt_pts = int(round(target_mesh_vertices / max(mesh_vertex_ratio, 1e-6)))
        gaussian_mask = select_gaussians_for_target(
            gaussians, views, tgt_pts, near=near, far=far,
            view_adaptive=view_adaptive_tetra,
            view_count_pow=view_count_pow, proj_area_pow=proj_area_pow)

    points, points_scale = gaussians.get_tetra_points(views, near, far, gaussian_mask=gaussian_mask)
    n_tetra_points = points.shape[0]
    print(f"[mesh extract] tetra points (post frustum-cull): {n_tetra_points:,}")

    # Cache cells PER POINT SET: the Delaunay tetrahedralization depends entirely on the
    # (possibly thinned) point set, so the cache key includes the point count + a content
    # hash. Without this, a cap-A run could silently reuse cap-B's cells -> wrong mesh.
    pts_key = hashlib.sha1(points.detach().cpu().numpy().tobytes()).hexdigest()[:16]
    cells_path = os.path.join(extract_dir, f"cells_n{n_tetra_points}_{pts_key}.pt")
    if os.path.exists(cells_path):
        print(f"[mesh extract] load existing cells: {os.path.basename(cells_path)}")
        cells = torch.load(cells_path)
    else:
        print("[mesh extract] create cells via cpp.triangulate")
        cells = cpp.triangulate(points)
        torch.save(cells, cells_path)

    alpha = evaluate_alpha(points, views, gaussians, pipeline, background, kernel_size, integrate_func)
    vertices = points.cuda()[None]
    tets = cells.cuda().long()

    def alpha_to_sdf(alpha_values):
        return (alpha_values - alpha_threshold)[None]

    torch.cuda.empty_cache()
    verts_list, scale_list, faces_list, _ = marching_tetrahedra(vertices, tets, alpha_to_sdf(alpha), points_scale[None])
    torch.cuda.empty_cache()

    end_points, end_sdf = verts_list[0]
    end_scales = scale_list[0]
    faces = faces_list[0].cpu().numpy()

    left_points = end_points[:, 0, :]
    right_points = end_points[:, 1, :]
    left_sdf = end_sdf[:, 0, :]
    right_sdf = end_sdf[:, 1, :]
    left_scale = end_scales[:, 0, 0]
    right_scale = end_scales[:, 1, 0]
    distance = torch.norm(left_points - right_points, dim=-1)
    scale = left_scale + right_scale

    points = (left_points + right_points) / 2
    for step in range(n_binary_steps):
        print(f"[mesh extract] binary search step {step + 1}/{n_binary_steps}")
        mid_points = (left_points + right_points) / 2
        alpha = evaluate_alpha(mid_points, views, gaussians, pipeline, background, kernel_size, integrate_func)
        mid_sdf = alpha_to_sdf(alpha).squeeze().unsqueeze(-1)
        ind_low = ((mid_sdf < 0) & (left_sdf < 0)) | ((mid_sdf > 0) & (left_sdf > 0))
        left_sdf[ind_low] = mid_sdf[ind_low]
        right_sdf[~ind_low] = mid_sdf[~ind_low]
        left_points[ind_low.flatten()] = mid_points[ind_low.flatten()]
        right_points[~ind_low.flatten()] = mid_points[~ind_low.flatten()]
        points = (left_points + right_points) / 2

    _, color = evaluate_alpha(points, views, gaussians, pipeline, background, kernel_size, integrate_func, return_color=True)
    vertex_colors = (color.cpu().numpy() * 255).astype(np.uint8)
    mesh = trimesh.Trimesh(vertices=points.cpu().numpy(), faces=faces, vertex_colors=vertex_colors, process=False)

    if filter_mesh:
        mask = (distance <= scale).cpu().numpy()
        face_mask = mask[faces].all(axis=1)
        mesh.update_vertices(mask)
        mesh.update_faces(face_mask)

    print(f"Extracted mesh with {len(mesh.vertices):,} vertices and {len(mesh.faces):,} faces.")
    mesh.export(os.path.join(extract_dir, "mesh_binary_search_7.ply"))
    return mesh


def _open3d_device():
    import open3d as o3d
    import open3d.core as o3c

    try:
        return o3d, o3c, o3c.Device("CUDA:0")
    except Exception:
        return o3d, o3c, o3c.Device("CPU:0")


@torch.no_grad()
def extract_dtu_tsdf_mesh(output_dir, views, gaussians, pipeline, background, kernel_size, render_func):
    o3d, o3c, o3d_device = _open3d_device()

    extract_dir = os.path.join(output_dir, "gof_mesh")
    os.makedirs(extract_dir, exist_ok=True)

    voxel_size = 0.002
    alpha_threshold = 0.5
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(o3c.float32, o3c.float32, o3c.float32),
        attr_channels=((1), (1), (3)),
        voxel_size=voxel_size,
        block_resolution=16,
        block_count=50000,
        device=o3d_device,
    )

    for view in tqdm(views, desc="DTU TSDF fusion"):
        rendering = render_func(view, gaussians, pipeline, background, kernel_size=kernel_size)["render"]
        depth = rendering[6:7, :, :].clone()
        alpha = rendering[7:8, :, :]
        rgb = rendering[:3, :, :]

        if view.gt_alpha_mask is not None:
            depth[(view.gt_alpha_mask < 0.5)] = 0
        depth[(alpha < alpha_threshold)] = 0

        width = view.image_width
        height = view.image_height
        ndc2pix = torch.tensor([
            [width / 2, 0, 0, (width - 1) / 2],
            [0, height / 2, 0, (height - 1) / 2],
            [0, 0, 0, 1],
        ], dtype=torch.float32, device="cuda").T
        intrins = (view.projection_matrix @ ndc2pix)[:3, :3].T
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            width=width,
            height=height,
            cx=intrins[0, 2].item(),
            cy=intrins[1, 2].item(),
            fx=intrins[0, 0].item(),
            fy=intrins[1, 1].item(),
        )
        extrinsic = np.asarray(view.world_view_transform.T.cpu().numpy())

        o3d_color = o3d.t.geometry.Image(np.asarray(rgb.permute(1, 2, 0).cpu().numpy(), order="C")).to(o3d_device)
        o3d_depth = o3d.t.geometry.Image(np.asarray(depth.permute(1, 2, 0).cpu().numpy(), order="C")).to(o3d_device)
        intrinsic_t = o3d.core.Tensor(intrinsic.intrinsic_matrix, o3d.core.Dtype.Float64)
        extrinsic_t = o3d.core.Tensor(extrinsic, o3d.core.Dtype.Float64)

        frustum_block_coords = vbg.compute_unique_block_coordinates(o3d_depth, intrinsic_t, extrinsic_t, 1.0, 6.0)
        vbg.integrate(frustum_block_coords, o3d_depth, o3d_color, intrinsic_t, intrinsic_t, extrinsic_t, 1.0, 6.0)

    mesh = vbg.extract_triangle_mesh().to_legacy()
    raw_path = os.path.join(extract_dir, "tsdf_raw.ply")
    o3d.io.write_triangle_mesh(raw_path, mesh)
    print(f"[DTU TSDF] raw mesh saved to {raw_path}")
    return _open3d_to_trimesh(mesh)


def _dilate_mask(mask_np, radius):
    if radius <= 0:
        return mask_np.astype(np.float32)
    import cv2
    k = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate((mask_np > 0.5).astype(np.uint8), kernel, iterations=1).astype(np.float32)


@torch.no_grad()
def cull_mesh_with_dtu_alpha_masks(mesh, views, dilation_radius=6):
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError("Cannot cull an empty mesh")

    vertices = torch.from_numpy(np.asarray(mesh.vertices)).cuda().float()
    vertices_h = torch.cat((vertices, torch.ones_like(vertices[:, :1])), dim=-1).T
    sampled_masks = []

    for camera in tqdm(views, desc="Culling DTU mesh with alpha masks"):
        if camera.gt_alpha_mask is None:
            continue
        c2w = (camera.world_view_transform.T).inverse()
        w2c = torch.inverse(c2w).cuda()
        intrinsic = torch.eye(4, dtype=torch.float32, device="cuda")
        intrinsic[0, 0] = camera.focal_x
        intrinsic[1, 1] = camera.focal_y
        intrinsic[0, 2] = camera.image_width / 2.0
        intrinsic[1, 2] = camera.image_height / 2.0
        width, height = camera.image_width, camera.image_height

        cam_points = intrinsic @ w2c @ vertices_h
        pix_coords = (cam_points[:2, :] / (cam_points[2:3, :] + 1e-6)).T
        pix_coords[..., 0] /= width - 1
        pix_coords[..., 1] /= height - 1
        pix_coords = (pix_coords - 0.5) * 2.0
        valid = ((pix_coords > -1.0) & (pix_coords < 1.0)).all(dim=-1).float()

        mask_np = camera.gt_alpha_mask[0].detach().cpu().numpy()
        mask_np = _dilate_mask(mask_np, dilation_radius)
        mask_t = torch.from_numpy(mask_np)[None, None].cuda()
        sampled_mask = F.grid_sample(
            mask_t,
            pix_coords[None, None],
            mode="nearest",
            padding_mode="zeros",
            align_corners=True,
        )[0, 0, 0]
        sampled_masks.append(sampled_mask + (1.0 - valid))

    if not sampled_masks:
        return mesh

    sampled_masks = torch.stack(sampled_masks, -1)
    keep_vertices = (sampled_masks > 0.0).all(dim=-1).cpu().numpy()
    keep_faces = keep_vertices[np.asarray(mesh.faces)].all(axis=1)
    culled = mesh.copy()
    culled.update_vertices(keep_vertices)
    culled.update_faces(keep_faces)
    return culled


@torch.no_grad()
def save_phase1_gof_mesh_checkpoint(dataset, scene, gaussians, pipe, background, iteration,
                                    render_func, integrate_func, scene_name="", extraction_mode="auto",
                                    filter_mesh=False,
                                    target_mesh_vertices=None, tetra_point_cap=None,
                                    view_adaptive_tetra=True, mesh_vertex_ratio=1.15,
                                    view_count_pow=1.0, proj_area_pow=0.5):
    mode = detect_extraction_mode(dataset.source_path, scene_name, extraction_mode)
    output_dir = os.path.join(dataset.model_path, "point_cloud", f"iteration_{iteration}")
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n[Phase 1 GOF] Extracting {mode} mesh from {iteration}-step model...")
    scene.save(iteration)
    views = scene.getTrainCameras()
    kernel_size = dataset.kernel_size

    if mode == "dtu_tsdf":
        mesh = extract_dtu_tsdf_mesh(output_dir, views, gaussians, pipe, background, kernel_size, render_func)
        mesh = cull_mesh_with_dtu_alpha_masks(mesh, views, dilation_radius=6)
        culled_path = os.path.join(output_dir, "gof_mesh", "tsdf_culled.ply")
        _write_trimesh_for_phase2(mesh, culled_path)
        print(f"[DTU TSDF] culled mesh saved to {culled_path}")
    elif mode == "generic":
        mesh = extract_generic_marching_tetra_mesh(
            output_dir, views, gaussians, pipe, background, kernel_size, integrate_func,
            alpha_threshold=0.5, filter_mesh=filter_mesh,
            target_mesh_vertices=target_mesh_vertices, tetra_point_cap=tetra_point_cap,
            view_adaptive_tetra=view_adaptive_tetra, mesh_vertex_ratio=mesh_vertex_ratio,
            view_count_pow=view_count_pow, proj_area_pow=proj_area_pow,
        )
    else:
        raise ValueError(f"Unknown GOF mesh extraction mode: {mode}")

    mesh_ply_path = os.path.join(output_dir, "mesh.ply")
    _write_trimesh_for_phase2(mesh, mesh_ply_path)
    print(f"[Phase 1 GOF] Mesh saved to {mesh_ply_path}")

    triangles = TriangleModel(dataset.sh_degree)
    triangles.load_ply_file(mesh_ply_path, active_sh_degree=dataset.sh_degree)
    triangles.save_parameters(output_dir)
    print(f"[Phase 1 GOF] TriangleModel checkpoint saved at {output_dir}")
    torch.cuda.empty_cache()
    return mesh_ply_path, mode
