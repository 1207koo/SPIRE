#!/usr/bin/env python3
"""Evaluate a DTU/IDR-space mesh with DTU Chamfer-style metrics.

The input mesh is expected in the normalized IDR coordinate system. By default
it is culled against DTU masks, transformed back to the official DTU coordinate
system with scale_mat_0, then compared with the official STL point cloud.
"""

import argparse
import glob
import json
import multiprocessing as mp
import os
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import sklearn.neighbors as skln
import torch
import torch.nn.functional as F
import trimesh
from scipy.io import loadmat
from tqdm import tqdm


def load_K_Rt_from_P(P):
    K, R, t = cv2.decomposeProjectionMatrix(P)[:3]
    K = K / K[2, 2]
    intrinsics = np.eye(4, dtype=np.float32)
    intrinsics[:3, :3] = K

    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = R.T
    pose[:3, 3] = (t[:3] / t[3])[:, 0]
    return intrinsics, pose


def _image_paths(instance_dir):
    for name in ("image", "images"):
        paths = sorted(glob.glob(os.path.join(instance_dir, name, "*.png")))
        if paths:
            return paths
    raise FileNotFoundError(f"No DTU image/image(s) directory found under {instance_dir}")


def _mask_paths(instance_dir):
    paths = sorted(glob.glob(os.path.join(instance_dir, "mask", "*.png")))
    if not paths:
        raise FileNotFoundError(f"No DTU mask directory found under {instance_dir}")
    return paths


def keep_largest_component(in_path, out_path, min_tris=50):
    """2DGS-style post_process_mesh(cluster_to_keep=1): keep ONLY the largest connected
    component (>= min_tris triangles), then drop unreferenced/degenerate triangles. Applied
    BEFORE cull_scan (matches 2DGS's render.py order). Uses open3d cluster_connected_triangles."""
    m = o3d.io.read_triangle_mesh(in_path)
    with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Error):
        tri_clusters, n_tris, _ = m.cluster_connected_triangles()
    tri_clusters = np.asarray(tri_clusters)
    n_tris = np.asarray(n_tris)
    if n_tris.size == 0:
        o3d.io.write_triangle_mesh(out_path, m)
        print("[DTU eval] keep_largest_cc: no clusters found, mesh unchanged", flush=True)
        return
    n_keep = max(int(n_tris.max()), int(min_tris))
    remove = n_tris[tri_clusters] < n_keep
    m.remove_triangles_by_mask(remove)
    m.remove_unreferenced_vertices()
    m.remove_degenerate_triangles()
    o3d.io.write_triangle_mesh(out_path, m)
    print(f"[DTU eval] keep_largest_cc: {n_tris.size} clusters, largest={int(n_tris.max())} tris "
          f"-> removed {int(remove.sum())}/{tri_clusters.size} tris", flush=True)


def cull_scan(mesh_path, result_mesh_file, instance_dir, dilation_radius=6):
    image_paths = _image_paths(instance_dir)
    mask_paths = _mask_paths(instance_dir)
    n_images = len(image_paths)
    if len(mask_paths) < n_images:
        raise ValueError(f"Found {n_images} images but only {len(mask_paths)} masks in {instance_dir}")

    camera_dict = np.load(os.path.join(instance_dir, "cameras.npz"))
    scale_mats = [camera_dict[f"scale_mat_{idx}"].astype(np.float32) for idx in range(n_images)]
    world_mats = [camera_dict[f"world_mat_{idx}"].astype(np.float32) for idx in range(n_images)]

    intrinsics_all = []
    pose_all = []
    for scale_mat, world_mat in zip(scale_mats, world_mats):
        P = (world_mat @ scale_mat)[:3, :4]
        intrinsics, pose = load_K_Rt_from_P(P)
        intrinsics_all.append(torch.from_numpy(intrinsics).float())
        pose_all.append(torch.from_numpy(pose).float())

    masks = [cv2.imread(p, cv2.IMREAD_GRAYSCALE) for p in mask_paths[:n_images]]
    if any(mask is None for mask in masks):
        raise RuntimeError(f"Failed to read at least one mask under {os.path.join(instance_dir, 'mask')}")
    H, W = masks[0].shape[:2]

    mesh = trimesh.load(mesh_path, force="mesh", process=False)
    if len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        raise ValueError(f"Input mesh is empty or face-less: {mesh_path}")

    vertices = torch.from_numpy(np.asarray(mesh.vertices)).cuda().float()
    vertices_h = torch.cat((vertices, torch.ones_like(vertices[:, :1])), dim=-1).T

    sampled_masks = []
    for i in tqdm(range(n_images), desc="Culling mesh with DTU masks"):
        pose = pose_all[i]
        w2c = torch.inverse(pose).cuda()
        intrinsic = intrinsics_all[i].cuda()

        with torch.no_grad():
            cam_points = intrinsic @ w2c @ vertices_h
            pix_coords = (cam_points[:2, :] / (cam_points[2:3, :] + 1e-6)).T
            pix_coords[..., 0] /= W - 1
            pix_coords[..., 1] /= H - 1
            pix_coords = (pix_coords - 0.5) * 2.0
            valid = ((pix_coords > -1.0) & (pix_coords < 1.0)).all(dim=-1).float()

            mask_np = (masks[i] > 0).astype(np.uint8)
            if dilation_radius > 0:
                k = 2 * dilation_radius + 1
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                mask_np = cv2.dilate(mask_np, kernel, iterations=1)
            mask_np = mask_np.astype(np.float32)
            mask_t = torch.from_numpy(mask_np)[None, None].cuda()
            sampled_mask = F.grid_sample(
                mask_t,
                pix_coords[None, None],
                mode="nearest",
                padding_mode="zeros",
                align_corners=True,
            )[0, 0, 0]
            sampled_masks.append(sampled_mask + (1.0 - valid))

    sampled_masks = torch.stack(sampled_masks, -1)
    keep_vertices = (sampled_masks > 0.0).all(dim=-1).cpu().numpy()
    keep_faces = keep_vertices[np.asarray(mesh.faces)].all(axis=1)
    mesh.update_vertices(keep_vertices)
    mesh.update_faces(keep_faces)

    scale_mat = scale_mats[0]
    mesh.vertices = mesh.vertices * scale_mat[0, 0] + scale_mat[:3, 3][None]
    mesh.export(result_mesh_file)
    return result_mesh_file


def visibility_cull(mesh_path, result_mesh_file, instance_dir, ssaa=1):
    """Occlusion / self-connectivity cull. Keep only faces that are the FRONT-MOST surface
    (the first ray hit) from at least one training view; drop faces that are occluded by other
    faces in EVERY view (the inner stacked-fold layers of a multi-surface mesh) as well as faces
    never seen (back of the object — DTU is not 360). Uses o3d RaycastingScene: per view, cast one
    ray per pixel and read `primitive_ids` (the hit triangle); a face survives iff it is hit in
    some view. Runs in the IDR frame (same cameras cull_scan uses); does NOT apply scale_mat, so it
    composes before cull_scan. CPU (Embree), no GPU. Camera/ray convention = mesh_render._build_rays."""
    image_paths = _image_paths(instance_dir)
    n_images = len(image_paths)
    camera_dict = np.load(os.path.join(instance_dir, "cameras.npz"))
    scale_mats = [camera_dict[f"scale_mat_{i}"].astype(np.float32) for i in range(n_images)]
    world_mats = [camera_dict[f"world_mat_{i}"].astype(np.float32) for i in range(n_images)]
    img0 = cv2.imread(image_paths[0])
    if img0 is None:
        raise RuntimeError(f"Failed to read image for resolution: {image_paths[0]}")
    H, W = img0.shape[:2]

    mesh = o3d.io.read_triangle_mesh(mesh_path)
    n_faces = len(mesh.triangles)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    INVALID = o3d.t.geometry.RaycastingScene.INVALID_ID

    Ws, Hs = W * ssaa, H * ssaa
    j, ii = np.meshgrid((np.arange(Ws) + 0.5) / ssaa - 0.5,
                        (np.arange(Hs) + 0.5) / ssaa - 0.5, indexing="xy")
    visible = np.zeros(n_faces, dtype=bool)
    for i in tqdm(range(n_images), desc="Visibility cull (raycast)"):
        P = (world_mats[i] @ scale_mats[i])[:3, :4]
        K, pose = load_K_Rt_from_P(P)                 # pose = camera-to-world (OpenCV)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        dirs_cam = np.stack([(j - cx) / fx, (ii - cy) / fy, np.ones_like(ii)], -1).astype(np.float32)
        dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
        R = pose[:3, :3].astype(np.float32)
        dirs_world = dirs_cam @ R.T
        origins = np.broadcast_to(pose[:3, 3].astype(np.float32), dirs_world.shape)
        rays = o3d.core.Tensor(np.concatenate([origins, dirs_world], -1).reshape(-1, 6),
                               dtype=o3d.core.Dtype.Float32)
        tids = scene.cast_rays(rays)["primitive_ids"].numpy()
        tids = tids[tids != INVALID]
        if tids.size:
            visible[np.unique(tids)] = True

    tris = np.asarray(mesh.triangles)
    mesh.triangles = o3d.utility.Vector3iVector(tris[visible])
    mesh.remove_unreferenced_vertices()
    mesh.remove_degenerate_triangles()
    o3d.io.write_triangle_mesh(result_mesh_file, mesh)
    print(f"[DTU eval] visibility_cull: kept {int(visible.sum())}/{n_faces} faces "
          f"({100.0 * visible.mean():.1f}%) front-most in >=1 of {n_images} views", flush=True)
    return result_mesh_file


def _subdiv_template(k):
    """Barycentric subdivision of one triangle into k*k sub-triangles.
    Returns bary (M,3) weights of the M=(k+1)(k+2)/2 grid vertices (order: P0,P1,P2 barycentric),
    and sub (k*k,3) vertex-index triples (consistent winding with the parent)."""
    idx = {}
    bary = []
    for i in range(k + 1):
        for j in range(k + 1 - i):
            idx[(i, j)] = len(bary)
            bary.append((1.0 - (i + j) / k, i / k, j / k))     # (w0->P0, w1->P1, w2->P2)
    sub = []
    for i in range(k):
        for j in range(k - i):
            sub.append((idx[(i, j)], idx[(i + 1, j)], idx[(i, j + 1)]))          # upward
            if i + j <= k - 2:
                sub.append((idx[(i + 1, j)], idx[(i + 1, j + 1)], idx[(i, j + 1)]))  # downward
    return np.array(bary, dtype=np.float32), np.array(sub, dtype=np.int64)


def face_split_visible(mesh_path, out_path, instance_dir, level=3, tol_mm=0.5):
    """TRUE face-splitting occlusion cull. Subdivide every triangle into level*level barycentric
    sub-triangles (new vertices coloured by barycentric interpolation of the parent's 3 vertex
    colours = exactly the rendered colour at that position), keep only sub-triangles whose centroid
    is the front-most surface (unoccluded, within tol_mm) in >=1 train view, drop the rest. A
    partially-occluded face thus keeps only its visible sub-region -> a clean visible-shell mesh.
    IDR frame (before scale_mat), composes before cull_scan. o3d RaycastingScene (CPU)."""
    image_paths = _image_paths(instance_dir)
    n_images = len(image_paths)
    cam = np.load(os.path.join(instance_dir, "cameras.npz"))
    scale_mats = [cam[f"scale_mat_{i}"].astype(np.float32) for i in range(n_images)]
    world_mats = [cam[f"world_mat_{i}"].astype(np.float32) for i in range(n_images)]
    tol_idr = float(tol_mm) / float(scale_mats[0][0, 0])       # mm tol -> IDR units
    img0 = cv2.imread(image_paths[0])
    if img0 is None:
        raise RuntimeError(f"Failed to read image for resolution: {image_paths[0]}")
    H, W = img0.shape[:2]

    mesh = o3d.io.read_triangle_mesh(mesh_path)
    V = np.asarray(mesh.vertices, dtype=np.float32)
    T = np.asarray(mesh.triangles)
    has_col = mesh.has_vertex_colors()
    C = np.asarray(mesh.vertex_colors, dtype=np.float32) if has_col else None
    nF = len(T)
    bary, sub = _subdiv_template(int(level))                   # bary(M,3), sub(Tk,3)
    M, Tk = bary.shape[0], sub.shape[0]

    gridV = np.einsum("mb,fbc->fmc", bary, V[T]).reshape(-1, 3)             # (nF*M, 3)
    gridC = np.einsum("mb,fbc->fmc", bary, C[T]).reshape(-1, 3) if has_col else None
    subF = (sub[None] + (np.arange(nF, dtype=np.int64) * M)[:, None, None]).reshape(-1, 3)  # (nF*Tk,3)
    centroids = gridV[subF].mean(axis=1)                       # (nF*Tk, 3)

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))     # original mesh = occluders
    jg, ig = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32), indexing="xy")
    visible = np.zeros(centroids.shape[0], dtype=bool)
    for i in tqdm(range(n_images), desc=f"Face-split visibility (level {level})"):
        P = (world_mats[i] @ scale_mats[i])[:3, :4]
        K, pose = load_K_Rt_from_P(P)
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        R = pose[:3, :3].astype(np.float32)
        cc = pose[:3, 3].astype(np.float32)
        dirs = np.stack([(jg - cx) / fx, (ig - cy) / fy, np.ones_like(jg)], -1)
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        rays = o3d.core.Tensor(np.concatenate([np.broadcast_to(cc, (H, W, 3)), dirs @ R.T], -1).reshape(-1, 6),
                               dtype=o3d.core.Dtype.Float32)
        depth = scene.cast_rays(rays)["t_hit"].numpy().reshape(H, W)
        pc = (centroids - cc) @ R
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = fx * pc[:, 0] / z + cx
            v = fy * pc[:, 1] / z + cy
        dp = np.linalg.norm(centroids - cc, axis=1)
        ui = np.round(u).astype(np.int64)
        vi = np.round(v).astype(np.int64)
        inf = (z > 0) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        buf = np.full(centroids.shape[0], np.inf, dtype=np.float32)
        buf[inf] = depth[vi[inf], ui[inf]]
        visible |= inf & (dp <= buf + tol_idr)

    out = o3d.geometry.TriangleMesh()
    out.vertices = o3d.utility.Vector3dVector(gridV.astype(np.float64))
    out.triangles = o3d.utility.Vector3iVector(subF[visible])
    if has_col:
        out.vertex_colors = o3d.utility.Vector3dVector(gridC.astype(np.float64))
    out.remove_unreferenced_vertices()
    out.merge_close_vertices(1e-6)                             # weld duplicated per-face edge grid verts
    out.remove_degenerate_triangles()
    out.compute_vertex_normals()
    o3d.io.write_triangle_mesh(out_path, out)
    print(f"[DTU eval] face_split(level={level}, tol={tol_mm}mm): {nF} faces -> {nF * Tk} sub-tris, "
          f"kept {int(visible.sum())} ({100.0 * visible.mean():.1f}%) -> {len(out.triangles)} tris / "
          f"{len(out.vertices)} verts", flush=True)
    return out_path


def face_split_adaptive(mesh_path, out_path, instance_dir, level=4, eps_rel=1e-4):
    """Adaptive + EXACT face-splitting. Subdivide each face into level^2 sub-triangles, classify each
    sub-triangle centroid by EXACT ray visibility (camera->centroid first-hit test, ~no tol). Then per
    ORIGINAL face: ALL sub-tris visible -> emit the ORIGINAL triangle (NOT split); none visible -> drop;
    partial -> emit only the visible sub-triangles. So fully-visible faces are never split (clean, small
    mesh); only occlusion-boundary faces get subdivided. New sub-vertices coloured by barycentric
    interpolation of the parent's colours. IDR frame (before scale_mat)."""
    image_paths = _image_paths(instance_dir)
    n_images = len(image_paths)
    cam = np.load(os.path.join(instance_dir, "cameras.npz"))
    scale_mats = [cam[f"scale_mat_{i}"].astype(np.float32) for i in range(n_images)]
    world_mats = [cam[f"world_mat_{i}"].astype(np.float32) for i in range(n_images)]
    img0 = cv2.imread(image_paths[0])
    if img0 is None:
        raise RuntimeError(f"Failed to read image for resolution: {image_paths[0]}")
    H, W = img0.shape[:2]

    mesh = o3d.io.read_triangle_mesh(mesh_path)
    V = np.asarray(mesh.vertices, dtype=np.float32)
    T = np.asarray(mesh.triangles)
    has_col = mesh.has_vertex_colors()
    C = np.asarray(mesh.vertex_colors, dtype=np.float32) if has_col else None
    nF = len(T)
    bary, sub = _subdiv_template(int(level))
    M, Tk = bary.shape[0], sub.shape[0]
    gridV = np.einsum("mb,fbc->fmc", bary, V[T]).reshape(-1, 3)
    subF = (sub[None] + (np.arange(nF, dtype=np.int64) * M)[:, None, None]).reshape(-1, 3)
    centroids = gridV[subF].mean(axis=1).astype(np.float32)

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    Nc = centroids.shape[0]
    vis = np.zeros(Nc, dtype=bool)
    for i in tqdm(range(n_images), desc=f"Adaptive face-split (exact, level {level})"):
        P = (world_mats[i] @ scale_mats[i])[:3, :4]
        K, pose = load_K_Rt_from_P(P)
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        R = pose[:3, :3].astype(np.float32)
        cc = pose[:3, 3].astype(np.float32)                # IDR camera centre
        pc = (centroids - cc) @ R
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = fx * pc[:, 0] / z + cx
            v = fy * pc[:, 1] / z + cy
        idx = np.nonzero((z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H) & (~vis))[0]
        if idx.size == 0:
            continue
        d = centroids[idx] - cc
        dist = np.linalg.norm(d, axis=1)
        dirs = (d / np.maximum(dist[:, None], 1e-12)).astype(np.float32)
        rays = o3d.core.Tensor(np.concatenate([np.broadcast_to(cc, (idx.size, 3)), dirs], -1),
                               dtype=o3d.core.Dtype.Float32)
        thit = scene.cast_rays(rays)["t_hit"].numpy()
        vis[idx[thit >= dist * (1.0 - eps_rel)]] = True

    nvis = vis.reshape(nF, Tk).sum(1)
    full = nvis == Tk
    occ = nvis == 0
    partial = ~full & ~occ
    keep_sub = np.repeat(partial, Tk) & vis                # visible sub-tris of partial faces only
    allV = np.concatenate([V, gridV], 0).astype(np.float64)
    allT = np.concatenate([T[full], subF[keep_sub] + len(V)], 0)
    out = o3d.geometry.TriangleMesh()
    out.vertices = o3d.utility.Vector3dVector(allV)
    out.triangles = o3d.utility.Vector3iVector(allT)
    if has_col:
        gridC = np.einsum("mb,fbc->fmc", bary, C[T]).reshape(-1, 3)
        out.vertex_colors = o3d.utility.Vector3dVector(np.concatenate([C, gridC], 0).astype(np.float64))
    out.remove_unreferenced_vertices()
    out.merge_close_vertices(1e-6)
    out.remove_degenerate_triangles()
    out.compute_vertex_normals()
    o3d.io.write_triangle_mesh(out_path, out)
    print(f"[DTU eval] face_split_adaptive(level={level}, eps={eps_rel}): {nF} faces -> "
          f"full-visible {int(full.sum())} (kept whole), partial {int(partial.sum())} (split), "
          f"occluded {int(occ.sum())} (dropped) -> {len(out.triangles)} tris / {len(out.vertices)} verts",
          flush=True)
    return out_path


def filter_visible_points(points, mesh_path, instance_dir, tol_mm=1.0):
    """Point-level occlusion filter (alternative to face-level visibility_cull). Keep only SAMPLED
    points that are the front surface (not occluded by a closer face) in >=1 train view. Per view,
    raycast the mesh to a front-surface depth buffer, project each point, and keep it if its camera
    distance <= front_depth + tol_mm at its pixel (i.e. it is the visible surface, not behind). tol_mm
    is an ABSOLUTE gap in DTU-mm: large enough to keep true front-surface points (sub-pixel depth
    error) but small enough to drop stacked folds a few mm behind. Relative tol scales with the
    ~500-900mm camera distance and is too loose (0.5% ≈ 2.5mm keeps the folds).
    Operates in the DTU-mm frame (points/mesh are post-scale_mat); cameras transformed to DTU-mm
    (uniform scale+translation → rotation & intrinsics unchanged, centre = s*c_idr + t)."""
    image_paths = _image_paths(instance_dir)
    n_images = len(image_paths)
    cam = np.load(os.path.join(instance_dir, "cameras.npz"))
    scale_mats = [cam[f"scale_mat_{i}"].astype(np.float32) for i in range(n_images)]
    world_mats = [cam[f"world_mat_{i}"].astype(np.float32) for i in range(n_images)]
    sm = scale_mats[0]
    s = float(sm[0, 0])
    tvec = sm[:3, 3].astype(np.float32)
    img0 = cv2.imread(image_paths[0])
    if img0 is None:
        raise RuntimeError(f"Failed to read image for resolution: {image_paths[0]}")
    H, W = img0.shape[:2]

    mesh = o3d.io.read_triangle_mesh(mesh_path)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))

    pts = np.ascontiguousarray(points, dtype=np.float32)
    N = pts.shape[0]
    j, ii = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32), indexing="xy")
    visible = np.zeros(N, dtype=bool)
    for i in tqdm(range(n_images), desc="Visibility filter (points)"):
        P = (world_mats[i] @ scale_mats[i])[:3, :4]
        K, pose = load_K_Rt_from_P(P)
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        R = pose[:3, :3].astype(np.float32)
        c_dtu = (s * pose[:3, 3] + tvec).astype(np.float32)     # camera centre in DTU-mm
        # front-surface depth buffer (Euclidean t_hit; +inf on miss)
        dirs_cam = np.stack([(j - cx) / fx, (ii - cy) / fy, np.ones_like(j)], -1)
        dirs_cam /= np.linalg.norm(dirs_cam, axis=-1, keepdims=True)
        dirs_world = dirs_cam @ R.T
        origins = np.broadcast_to(c_dtu, dirs_world.shape)
        rays = o3d.core.Tensor(np.concatenate([origins, dirs_world], -1).reshape(-1, 6),
                               dtype=o3d.core.Dtype.Float32)
        depth = scene.cast_rays(rays)["t_hit"].numpy().reshape(H, W)
        # project points into this camera
        pc = (pts - c_dtu) @ R                                  # p_cam = R^T (p - c)
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = fx * pc[:, 0] / z + cx
            v = fy * pc[:, 1] / z + cy
        d_p = np.linalg.norm(pts - c_dtu, axis=1)               # matches Euclidean t_hit
        ui = np.round(u).astype(np.int64)
        vi = np.round(v).astype(np.int64)
        inframe = (z > 0) & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        buf = np.full(N, np.inf, dtype=np.float32)
        buf[inframe] = depth[vi[inframe], ui[inframe]]
        visible |= inframe & (d_p <= buf + tol_mm)
    print(f"[DTU eval] visibility_cull_points(tol={tol_mm}mm): kept {int(visible.sum())}/{N} points "
          f"({100.0 * visible.mean():.1f}%) unoccluded in >=1 of {n_images} views", flush=True)
    return points[visible]


def filter_visible_points_exact(points, mesh_path, instance_dir, eps_rel=1e-4):
    """Exact point-visibility (no depth buffer, no pixel discretisation, ~no tol). For each point,
    cast a ray FROM the camera TOWARD the point; the point is visible in that view iff the first
    surface hit is at (>=) the point's own distance — i.e. nothing closer occludes it. Because the
    ray is aimed exactly at the point (not sampled through a pixel grid) there is no discretisation
    error, so the tol collapses to a tiny relative float eps (~1e-4 ≈ 0.05mm) that removes even
    sub-mm stacked folds. DTU-mm frame (cameras transformed: centre = s*c_idr + t)."""
    image_paths = _image_paths(instance_dir)
    n_images = len(image_paths)
    cam = np.load(os.path.join(instance_dir, "cameras.npz"))
    scale_mats = [cam[f"scale_mat_{i}"].astype(np.float32) for i in range(n_images)]
    world_mats = [cam[f"world_mat_{i}"].astype(np.float32) for i in range(n_images)]
    sm = scale_mats[0]
    s = float(sm[0, 0])
    tvec = sm[:3, 3].astype(np.float32)
    img0 = cv2.imread(image_paths[0])
    if img0 is None:
        raise RuntimeError(f"Failed to read image for resolution: {image_paths[0]}")
    H, W = img0.shape[:2]
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    pts = np.ascontiguousarray(points, dtype=np.float32)
    N = pts.shape[0]
    visible = np.zeros(N, dtype=bool)
    for i in tqdm(range(n_images), desc="Exact visibility (ray-to-point)"):
        P = (world_mats[i] @ scale_mats[i])[:3, :4]
        K, pose = load_K_Rt_from_P(P)
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        R = pose[:3, :3].astype(np.float32)
        cc = (s * pose[:3, 3] + tvec).astype(np.float32)      # camera centre in DTU-mm
        pc = (pts - cc) @ R
        z = pc[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = fx * pc[:, 0] / z + cx
            v = fy * pc[:, 1] / z + cy
        inf = (z > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H) & (~visible)  # skip already-visible
        idx = np.nonzero(inf)[0]
        if idx.size == 0:
            continue
        d = pts[idx] - cc
        dist = np.linalg.norm(d, axis=1)
        dirs = (d / np.maximum(dist[:, None], 1e-12)).astype(np.float32)
        rays = o3d.core.Tensor(np.concatenate([np.broadcast_to(cc, (idx.size, 3)), dirs], -1),
                               dtype=o3d.core.Dtype.Float32)
        thit = scene.cast_rays(rays)["t_hit"].numpy()
        visible[idx[thit >= dist * (1.0 - eps_rel)]] = True    # nothing strictly closer than the point
    print(f"[DTU eval] exact point visibility (eps_rel={eps_rel}): kept {int(visible.sum())}/{N} "
          f"({100.0 * visible.mean():.1f}%) unoccluded in >=1 of {n_images} views", flush=True)
    return points[visible]




def sample_single_tri(input_):
    n1, n2, v1, v2, tri_vert = input_
    c = np.mgrid[:n1 + 1, :n2 + 1]
    c += 0.5
    c[0] /= max(n1, 1e-7)
    c[1] /= max(n2, 1e-7)
    c = np.transpose(c, (1, 2, 0))
    k = c[c.sum(axis=-1) < 1]
    return v1 * k[:, :1] + v2 * k[:, 1:] + tri_vert


def write_vis_pcd(path, points, colors):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    pcd.colors = o3d.utility.Vector3dVector(colors)
    o3d.io.write_point_cloud(path, pcd)


def mesh_to_points(path, downsample_density, max_sample_points=0):
    print(f"[DTU eval] read mesh: {path}", flush=True)
    mesh = o3d.io.read_triangle_mesh(path)
    vertices = np.asarray(mesh.vertices)
    triangles = np.asarray(mesh.triangles)
    tri_vert = vertices[triangles]

    v1 = tri_vert[:, 1] - tri_vert[:, 0]
    v2 = tri_vert[:, 2] - tri_vert[:, 0]
    l1 = np.linalg.norm(v1, axis=-1, keepdims=True)
    l2 = np.linalg.norm(v2, axis=-1, keepdims=True)
    area2 = np.linalg.norm(np.cross(v1, v2), axis=-1, keepdims=True)
    non_zero_area = (area2 > 0)[:, 0]
    l1, l2, area2, v1, v2, tri_vert = [
        arr[non_zero_area] for arr in [l1, l2, area2, v1, v2, tri_vert]
    ]
    thr = downsample_density * np.sqrt(l1 * l2 / area2)
    n1 = np.floor(l1 / thr)
    n2 = np.floor(l2 / thr)

    estimated_new_points = int(
        np.sum(np.maximum(n1, 1).astype(np.int64) * np.maximum(n2, 1).astype(np.int64) * 0.5)
    )
    estimated_total = int(vertices.shape[0] + estimated_new_points)
    if max_sample_points and estimated_total > max_sample_points:
        print(
            f"[DTU eval] exact density sampling would create about {estimated_total} "
            f"points; using uniform cap={max_sample_points}",
            flush=True,
        )
        sampled = mesh.sample_points_uniformly(number_of_points=int(max_sample_points))
        points = np.asarray(sampled.points)
        print(f"[DTU eval] sampled points: {points.shape[0]} (capped)", flush=True)
        return points

    processes = max(1, int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    print(f"[DTU eval] sample mesh triangles with density={downsample_density}", flush=True)
    with mp.Pool(processes=processes) as mp_pool:
        new_pts = mp_pool.map(
            sample_single_tri,
            ((n1[i, 0], n2[i, 0], v1[i:i + 1], v2[i:i + 1], tri_vert[i:i + 1, 0])
             for i in range(len(n1))),
            chunksize=1024,
        )
    points = np.concatenate([vertices, np.concatenate(new_pts, axis=0)], axis=0)
    print(f"[DTU eval] sampled points: {points.shape[0]}", flush=True)
    return points


def evaluate_points(data_pcd, scan, dataset_dir, output_dir, downsample_density=0.2,
                    patch_size=60.0, max_dist=20.0, visualize_threshold=10.0,
                    fscore_thresholds=(1.0,), write_visualization=False):
    print("[DTU eval] downsample predicted point cloud", flush=True)
    rng = np.random.default_rng(0)
    rng.shuffle(data_pcd, axis=0)

    nn_engine = skln.NearestNeighbors(
        n_neighbors=1,
        radius=downsample_density,
        algorithm="kd_tree",
        n_jobs=-1,
    )
    nn_engine.fit(data_pcd)
    rnn_idxs = nn_engine.radius_neighbors(data_pcd, radius=downsample_density, return_distance=False)
    mask = np.ones(data_pcd.shape[0], dtype=np.bool_)
    for curr, idxs in enumerate(rnn_idxs):
        if mask[curr]:
            mask[idxs] = 0
            mask[curr] = 1
    data_down = data_pcd[mask]

    print("[DTU eval] apply DTU observation mask", flush=True)
    obs_mask_file = loadmat(os.path.join(dataset_dir, "ObsMask", f"ObsMask{scan}_10.mat"))
    ObsMask, BB, Res = [obs_mask_file[attr] for attr in ["ObsMask", "BB", "Res"]]
    BB = BB.astype(np.float32)

    patch = patch_size
    inbound = ((data_down >= BB[:1] - patch) & (data_down < BB[1:] + patch * 2)).sum(axis=-1) == 3
    data_in = data_down[inbound]
    data_grid = np.around((data_in - BB[:1]) / Res).astype(np.int32)
    grid_inbound = ((data_grid >= 0) & (data_grid < np.expand_dims(ObsMask.shape, 0))).sum(axis=-1) == 3
    data_grid_in = data_grid[grid_inbound]
    in_obs = ObsMask[data_grid_in[:, 0], data_grid_in[:, 1], data_grid_in[:, 2]].astype(np.bool_)
    data_in_obs = data_in[grid_inbound][in_obs]

    empty_fscores = {
        str(float(threshold)): {
            "precision": 0.0,
            "recall": 0.0,
            "fscore": 0.0,
        }
        for threshold in fscore_thresholds
    }
    if data_in.shape[0] == 0 or data_in_obs.shape[0] == 0:
        print("[DTU eval] no predicted points remain inside the DTU observation mask", flush=True)
        return {
            "status": "empty_prediction_after_obs_mask",
            "accuracy_mean_d2s": float("inf"),
            "completeness_mean_s2d": float("inf"),
            "chamfer": float("inf"),
            "downsample_density": float(downsample_density),
            "max_dist": float(max_dist),
            "data_points_after_obs_mask": int(data_in_obs.shape[0]),
            "stl_points_above_plane": 0,
            "fscore": empty_fscores,
        }

    print("[DTU eval] read official STL point cloud", flush=True)
    stl_pcd = o3d.io.read_point_cloud(os.path.join(dataset_dir, "Points", "stl", f"stl{scan:03}_total.ply"))
    stl = np.asarray(stl_pcd.points)

    print("[DTU eval] compute predicted-to-STL distance", flush=True)
    nn_engine.fit(stl)
    dist_d2s, _ = nn_engine.kneighbors(data_in_obs, n_neighbors=1, return_distance=True)
    valid_d2s = dist_d2s[:, 0] < max_dist
    mean_d2s = dist_d2s[:, 0][valid_d2s].mean() if valid_d2s.any() else float("inf")

    ground_plane = loadmat(os.path.join(dataset_dir, "ObsMask", f"Plane{scan}.mat"))["P"]
    stl_hom = np.concatenate([stl, np.ones_like(stl[:, :1])], -1)
    above = (ground_plane.reshape((1, 4)) * stl_hom).sum(-1) > 0
    stl_above = stl[above]

    print("[DTU eval] compute STL-to-predicted distance", flush=True)
    nn_engine.fit(data_in)
    dist_s2d, _ = nn_engine.kneighbors(stl_above, n_neighbors=1, return_distance=True)
    valid_s2d = dist_s2d[:, 0] < max_dist
    mean_s2d = dist_s2d[:, 0][valid_s2d].mean() if valid_s2d.any() else float("inf")
    chamfer = (mean_d2s + mean_s2d) / 2.0

    fscores = {}
    for threshold in fscore_thresholds:
        precision = float((dist_d2s[:, 0] < threshold).mean())
        recall = float((dist_s2d[:, 0] < threshold).mean())
        fscore = 0.0 if precision + recall == 0.0 else 2.0 * precision * recall / (precision + recall)
        fscores[str(float(threshold))] = {
            "precision": precision,
            "recall": recall,
            "fscore": float(fscore),
        }

    if write_visualization:
        vis_dist = visualize_threshold
        red = np.array([[1, 0, 0]], dtype=np.float64)
        green = np.array([[0, 1, 0]], dtype=np.float64)
        blue = np.array([[0, 0, 1]], dtype=np.float64)
        white = np.array([[1, 1, 1]], dtype=np.float64)
        data_color = np.tile(blue, (data_down.shape[0], 1))
        data_alpha = dist_d2s.clip(max=vis_dist) / vis_dist
        data_idx = np.where(inbound)[0][grid_inbound][in_obs]
        data_color[data_idx] = red * data_alpha + white * (1 - data_alpha)
        data_color[data_idx[dist_d2s[:, 0] >= max_dist]] = green
        write_vis_pcd(os.path.join(output_dir, f"vis_{scan:03}_d2s.ply"), data_down, data_color)

        stl_color = np.tile(blue, (stl.shape[0], 1))
        stl_alpha = dist_s2d.clip(max=vis_dist) / vis_dist
        stl_idx = np.where(above)[0]
        stl_color[stl_idx] = red * stl_alpha + white * (1 - stl_alpha)
        stl_color[stl_idx[dist_s2d[:, 0] >= max_dist]] = green
        write_vis_pcd(os.path.join(output_dir, f"vis_{scan:03}_s2d.ply"), stl, stl_color)

    return {
        "status": "ok",
        "accuracy_mean_d2s": float(mean_d2s),
        "completeness_mean_s2d": float(mean_s2d),
        "chamfer": float(chamfer),
        "downsample_density": float(downsample_density),
        "max_dist": float(max_dist),
        "data_points_after_obs_mask": int(data_in_obs.shape[0]),
        "stl_points_above_plane": int(stl_above.shape[0]),
        "fscore": fscores,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_mesh", required=True)
    parser.add_argument("--scan_id", type=int, required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--instance_dir", required=True)
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--skip_cull", action="store_true")
    parser.add_argument("--keep_largest_cc", action="store_true",
                        help="2DGS-style: keep only the largest connected component "
                             "(post_process_mesh, min 50 tris) BEFORE culling/eval")
    parser.add_argument("--visibility_cull", action="store_true",
                        help="Occlusion cull (FACE-level): keep only faces front-most (visible) from "
                             ">=1 train view; drop always-occluded inner multi-surface layers. Before cull_scan.")
    parser.add_argument("--visibility_cull_points", action="store_true",
                        help="Occlusion cull (POINT-level): after sampling, keep only sampled points "
                             "not occluded by a closer face in >=1 train view.")
    parser.add_argument("--vis_point_tol", type=float, default=1.0,
                        help="Absolute occlusion tolerance (DTU-mm) for --visibility_cull_points (depth-buffer mode)")
    parser.add_argument("--vis_exact", action="store_true",
                        help="Use EXACT ray-to-point visibility for --visibility_cull_points (no depth "
                             "buffer / no pixel discretisation / ~no tol); overrides --vis_point_tol")
    parser.add_argument("--vis_exact_eps", type=float, default=1e-4,
                        help="Relative float eps for --vis_exact (fraction of point distance; ~0.05mm)")
    parser.add_argument("--face_split", action="store_true",
                        help="TRUE face-splitting occlusion cull: subdivide faces into sub-triangles "
                             "and keep only the visible ones (clean visible-shell mesh). Before cull_scan.")
    parser.add_argument("--face_split_level", type=int, default=4,
                        help="Subdivision level k (k*k sub-triangles per face) for --face_split / adaptive")
    parser.add_argument("--face_split_tol", type=float, default=0.5,
                        help="Absolute occlusion tolerance (DTU-mm) for --face_split")
    parser.add_argument("--face_split_adaptive", action="store_true",
                        help="Adaptive+exact face-split: fully-visible faces kept WHOLE (not split), "
                             "only occlusion-boundary faces subdivided; exact ray visibility (uses "
                             "--face_split_level, --vis_exact_eps).")
    parser.add_argument("--dilation_radius", type=int, default=6,
                        help="Mask dilation radius in pixels.")
    parser.add_argument("--downsample_density", type=float, default=0.2)
    parser.add_argument("--patch_size", type=float, default=60.0)
    parser.add_argument("--max_dist", type=float, default=20.0)
    parser.add_argument("--visualize_threshold", type=float, default=10.0)
    parser.add_argument("--fscore_thresholds", nargs="+", type=float, default=[1.0])
    parser.add_argument("--max_sample_points", type=int, default=0,
                        help="If exact density sampling would exceed this count, "
                             "use capped uniform surface sampling. 0 disables the cap.")
    parser.add_argument("--write_visualization", action="store_true")
    parser.add_argument("--no_adaptive_default", action="store_true",
                        help="Disable the DEFAULT adaptive face-split L4 cull (use the raw mesh instead)")
    args = parser.parse_args()

    # Apply adaptive visibility culling unless another method is selected.
    _cull_chosen = (args.keep_largest_cc or args.visibility_cull or args.visibility_cull_points
                    or args.face_split or args.face_split_adaptive)
    if not _cull_chosen and not args.no_adaptive_default:
        args.face_split_adaptive = True
        print("[DTU eval] no cull flag given -> DEFAULT adaptive face-split L4", flush=True)

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    mesh_in = args.input_mesh
    if args.keep_largest_cc:
        cc_out = os.path.join(args.output_dir, "mesh_largest_cc.ply")
        keep_largest_component(mesh_in, cc_out)
        mesh_in = cc_out
    if args.visibility_cull:
        vc_out = os.path.join(args.output_dir, "mesh_viscull.ply")
        visibility_cull(mesh_in, vc_out, args.instance_dir)
        mesh_in = vc_out
    if args.face_split:
        fs_out = os.path.join(args.output_dir, "mesh_facesplit.ply")
        face_split_visible(mesh_in, fs_out, args.instance_dir,
                           level=args.face_split_level, tol_mm=args.face_split_tol)
        mesh_in = fs_out
    if args.face_split_adaptive:
        fsa_out = os.path.join(args.output_dir, "mesh_facesplit_adaptive.ply")
        face_split_adaptive(mesh_in, fsa_out, args.instance_dir,
                            level=args.face_split_level, eps_rel=args.vis_exact_eps)
        mesh_in = fsa_out
    if args.skip_cull:
        eval_mesh = mesh_in
    else:
        eval_mesh = os.path.join(args.output_dir, "culled_mesh.ply")
        cull_scan(mesh_in, eval_mesh, args.instance_dir, dilation_radius=args.dilation_radius)

    data_pcd = mesh_to_points(eval_mesh, args.downsample_density, args.max_sample_points)
    if args.visibility_cull_points:
        if args.vis_exact:
            data_pcd = filter_visible_points_exact(data_pcd, eval_mesh, args.instance_dir, eps_rel=args.vis_exact_eps)
        else:
            data_pcd = filter_visible_points(data_pcd, eval_mesh, args.instance_dir, tol_mm=args.vis_point_tol)
    results = evaluate_points(
        data_pcd,
        args.scan_id,
        args.dataset_dir,
        args.output_dir,
        downsample_density=args.downsample_density,
        patch_size=args.patch_size,
        max_dist=args.max_dist,
        visualize_threshold=args.visualize_threshold,
        fscore_thresholds=args.fscore_thresholds,
        write_visualization=args.write_visualization,
    )
    results["input_mesh"] = os.path.abspath(args.input_mesh)
    results["evaluated_mesh"] = os.path.abspath(eval_mesh)
    out_json = os.path.join(args.output_dir, "results.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)

    print(
        "DTU scan {scan}: chamfer={chamfer:.6f}, "
        "accuracy_d2s={accuracy:.6f}, completeness_s2d={completeness:.6f}".format(
            scan=args.scan_id,
            chamfer=results["chamfer"],
            accuracy=results["accuracy_mean_d2s"],
            completeness=results["completeness_mean_s2d"],
        )
    )
    for threshold, metric in results["fscore"].items():
        print(
            f"  F@{threshold}: precision={metric['precision']:.6f}, "
            f"recall={metric['recall']:.6f}, fscore={metric['fscore']:.6f}"
        )
    print(f"Wrote {out_json}")


if __name__ == "__main__":
    main()
