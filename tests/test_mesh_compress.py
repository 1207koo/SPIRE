"""Unit test for mesh_compress: vectorized vs sequential equivalence.

Both implementations should produce the same partition (set of vertex
groups), regardless of the exact label values assigned.

Tested across multiple synthetic meshes and parameter combinations.
"""

import sys
from typing import Tuple
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from utils.mesh_compress import (
    compute_group_labels,
    _per_vertex_normal,
)


def _compute_group_labels_sequential(verts: torch.Tensor, faces: torch.Tensor, colors: torch.Tensor,
                                     dist_thresh: float, color_thresh: float, normal_cos_thresh: float,
                                     max_incident_ratio: float = 5.0,
                                     min_face_normal_dot: float = 0.0,
                                     ) -> Tuple[np.ndarray, int]:
    """Reference sequential greedy implementation (slow). Kept for testing.

    Same semantics as compute_group_labels — output partition must match.
    """
    V = verts.shape[0]
    vn = _per_vertex_normal(verts, faces)

    edges_all = torch.cat([
        torch.stack([faces[:, 0], faces[:, 1]], dim=-1),
        torch.stack([faces[:, 1], faces[:, 2]], dim=-1),
        torch.stack([faces[:, 2], faces[:, 0]], dim=-1),
    ], dim=0)
    edges_all, _ = torch.sort(edges_all, dim=-1)
    edges_unique = torch.unique(edges_all, dim=0)
    a = edges_unique[:, 0]
    b = edges_unique[:, 1]

    dist = (verts[a] - verts[b]).norm(dim=-1)
    color_diff = (colors[a] - colors[b]).norm(dim=-1)
    cosang = (vn[a] * vn[b]).sum(dim=-1)
    cond = (dist < dist_thresh) & (color_diff < color_thresh) & (cosang >= normal_cos_thresh)

    v_max_edge = torch.zeros(V, device=verts.device, dtype=verts.dtype)
    v_max_edge.scatter_reduce_(0, a, dist, reduce="amax", include_self=True)
    v_max_edge.scatter_reduce_(0, b, dist, reduce="amax", include_self=True)
    bound = max_incident_ratio * dist
    short_endpoint = (v_max_edge[a] < bound) & (v_max_edge[b] < bound)
    cond = cond & short_endpoint

    if int(cond.sum().item()) == 0:
        return np.arange(V, dtype=np.int64), 0

    # Lex sort on (dist ASC, a ASC, b ASC) so tie-break agrees with the
    # vectorized mutual-best implementation: shortest dist wins; on ties the
    # smaller endpoint index then the smaller partner index wins.
    cand_dist = dist[cond]
    cand_a = a[cond]
    cand_b = b[cond]
    order_b = torch.argsort(cand_b, stable=True)
    order_a = order_b[torch.argsort(cand_a[order_b], stable=True)]
    sort_idx = order_a[torch.argsort(cand_dist[order_a], stable=True)]
    cand_sorted = edges_unique[cond][sort_idx].cpu().numpy().astype(np.int64)

    F = faces.shape[0]
    faces_np = faces.cpu().numpy().astype(np.int64)
    verts_np = verts.cpu().numpy()
    vert_idx_flat = np.concatenate([faces_np[:, 0], faces_np[:, 1], faces_np[:, 2]])
    face_idx_flat = np.tile(np.arange(F, dtype=np.int64), 3)
    sort_perm = np.argsort(vert_idx_flat, kind="stable")
    face_idx_sorted = face_idx_flat[sort_perm]
    counts = np.bincount(vert_idx_flat, minlength=V)
    starts = np.concatenate([[0], np.cumsum(counts)])

    face_v_np = verts_np[faces_np]
    e1 = face_v_np[:, 1] - face_v_np[:, 0]
    e2 = face_v_np[:, 2] - face_v_np[:, 0]
    face_n = np.cross(e1, e2)
    face_n_unit = face_n / (np.linalg.norm(face_n, axis=-1, keepdims=True) + 1e-12)

    used = np.zeros(V, dtype=bool)
    labels = np.arange(V, dtype=np.int64)
    n_merged = 0
    n_flip_reject = 0

    for k in range(cand_sorted.shape[0]):
        u = int(cand_sorted[k, 0])
        v = int(cand_sorted[k, 1])
        if used[u] or used[v]:
            continue
        midpoint = (verts_np[u] + verts_np[v]) * 0.5
        u_faces = face_idx_sorted[starts[u]:starts[u+1]]
        v_faces = face_idx_sorted[starts[v]:starts[v+1]]
        affected = np.unique(np.concatenate([u_faces, v_faces]))
        flip = False
        for fi in affected:
            f0, f1, f2 = faces_np[fi]
            both_in_face = (f0 == u or f1 == u or f2 == u) and (f0 == v or f1 == v or f2 == v)
            if both_in_face:
                continue
            p0 = midpoint if (f0 == u or f0 == v) else verts_np[f0]
            p1 = midpoint if (f1 == u or f1 == v) else verts_np[f1]
            p2 = midpoint if (f2 == u or f2 == v) else verts_np[f2]
            new_n = np.cross(p1 - p0, p2 - p0)
            n = np.linalg.norm(new_n)
            if n < 1e-12:
                flip = True
                break
            if (new_n / n).dot(face_n_unit[fi]) < min_face_normal_dot:
                flip = True
                break
        if flip:
            n_flip_reject += 1
            continue
        new_root = u if u < v else v
        other = v if u < v else u
        labels[other] = new_root
        used[u] = True
        used[v] = True
        n_merged += 1

    if n_flip_reject > 0:
        print(f"[compress]   flip-reject={n_flip_reject:,}")

    _, labels = np.unique(labels, return_inverse=True)
    return labels.astype(np.int64), n_merged


def canonical_partition(labels: np.ndarray) -> np.ndarray:
    """Return canonical labels (contiguous 0..K-1, smallest member of each
    group is its label, in ascending order of smallest member)."""
    # Step 1: For each group, find smallest member.
    V = labels.shape[0]
    group_min = np.full(V, V, dtype=np.int64)
    for v in range(V):
        if v < group_min[labels[v]]:
            group_min[labels[v]] = v
    # Step 2: New label = rank of group_min in sorted unique values.
    members = group_min[labels]  # for each v, smallest member of its group
    _, canon = np.unique(members, return_inverse=True)
    return canon.astype(np.int64)


def make_grid_mesh(n: int, jitter: float = 0.0, seed: int = 0):
    """Triangulated n×n grid → V=n², F=2(n-1)²."""
    rng = np.random.default_rng(seed)
    verts = np.zeros((n * n, 3), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            verts[i * n + j] = [i, j, 0.0]
    if jitter > 0:
        verts += rng.normal(scale=jitter, size=verts.shape).astype(np.float32)
    faces = []
    for i in range(n - 1):
        for j in range(n - 1):
            v00 = i * n + j
            v01 = i * n + j + 1
            v10 = (i + 1) * n + j
            v11 = (i + 1) * n + j + 1
            faces.append([v00, v01, v11])
            faces.append([v00, v11, v10])
    faces = np.array(faces, dtype=np.int64)
    colors = rng.uniform(size=(n * n, 3)).astype(np.float32) * 0.1  # tiny for high merge rate
    return verts, faces, colors


def make_random_mesh(V: int, F: int, seed: int = 0):
    """Random vertex positions and random face indices (may produce
    degenerate faces; we filter)."""
    rng = np.random.default_rng(seed)
    verts = rng.normal(size=(V, 3)).astype(np.float32) * 0.1
    faces = rng.integers(0, V, size=(F, 3)).astype(np.int64)
    valid = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[valid]
    colors = rng.uniform(size=(V, 3)).astype(np.float32) * 0.1
    return verts, faces, colors


def make_clustered_mesh(n_clusters: int = 10, per_cluster: int = 4, seed: int = 0):
    """Vertex clusters with intra-cluster edges (lots of merge candidates)."""
    rng = np.random.default_rng(seed)
    V = n_clusters * per_cluster
    verts = np.zeros((V, 3), dtype=np.float32)
    for c in range(n_clusters):
        center = rng.uniform(0, 10, size=3).astype(np.float32)
        for k in range(per_cluster):
            verts[c * per_cluster + k] = center + rng.normal(scale=0.001, size=3).astype(np.float32)
    # Triangles among consecutive triples in each cluster.
    faces = []
    for c in range(n_clusters):
        base = c * per_cluster
        for k in range(per_cluster - 2):
            faces.append([base + k, base + k + 1, base + k + 2])
    # Add a few cross-cluster faces to keep the mesh connected.
    for c in range(n_clusters - 1):
        faces.append([c * per_cluster, (c + 1) * per_cluster, c * per_cluster + 1])
    faces = np.array(faces, dtype=np.int64)
    valid = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[valid]
    colors = rng.uniform(size=(V, 3)).astype(np.float32) * 0.1
    return verts, faces, colors


def to_torch(verts, faces, colors, device):
    return (
        torch.from_numpy(verts).to(device).float(),
        torch.from_numpy(faces).to(device).long(),
        torch.from_numpy(colors).to(device).float(),
    )


def run_one(name, verts_np, faces_np, colors_np, device, params):
    v, f, c = to_torch(verts_np, faces_np, colors_np, device)
    labels_new, n_new = compute_group_labels(v, f, c, **params)
    labels_old, n_old = _compute_group_labels_sequential(v, f, c, **params)
    canon_new = canonical_partition(labels_new)
    canon_old = canonical_partition(labels_old)
    if not np.array_equal(canon_new, canon_old):
        # Diagnose mismatch.
        diff = np.where(canon_new != canon_old)[0]
        return False, (
            f"MISMATCH at {name} {params}: n_new={n_new} n_old={n_old} "
            f"first_diff_vertex={diff[0]} new_label={canon_new[diff[0]]} "
            f"old_label={canon_old[diff[0]]}"
        )
    return True, f"OK {name} {params}: V={v.shape[0]} F={f.shape[0]} merged={n_new}"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[test] device = {device}")

    test_specs = [
        ("grid_5_clean", make_grid_mesh(5, jitter=0.0, seed=0)),
        ("grid_6_jitter", make_grid_mesh(6, jitter=0.05, seed=1)),
        ("random_50_100", make_random_mesh(50, 100, seed=2)),
        ("random_80_200", make_random_mesh(80, 200, seed=3)),
        ("clustered", make_clustered_mesh(10, 4, seed=4)),
        ("grid_8_clean", make_grid_mesh(8, jitter=0.0, seed=5)),
        ("grid_8_jitter", make_grid_mesh(8, jitter=0.02, seed=6)),
        ("clustered_more", make_clustered_mesh(15, 5, seed=7)),
    ]

    param_specs = [
        dict(dist_thresh=2.0, color_thresh=1.0, normal_cos_thresh=0.0,
             max_incident_ratio=2.0, min_face_normal_dot=0.0),
        dict(dist_thresh=2.0, color_thresh=1.0, normal_cos_thresh=0.0,
             max_incident_ratio=5.0, min_face_normal_dot=0.5),
        dict(dist_thresh=2.0, color_thresh=1.0, normal_cos_thresh=0.0,
             max_incident_ratio=100.0, min_face_normal_dot=0.9),
        dict(dist_thresh=0.5, color_thresh=0.05, normal_cos_thresh=0.99,
             max_incident_ratio=5.0, min_face_normal_dot=0.0),
    ]

    n_total = 0
    n_pass = 0
    failures = []
    for name, mesh in test_specs:
        for params in param_specs:
            n_total += 1
            ok, msg = run_one(name, *mesh, device=device, params=params)
            print(msg)
            if ok:
                n_pass += 1
            else:
                failures.append(msg)

    print(f"\n[test] {n_pass}/{n_total} passed")
    if failures:
        print("FAIL")
        for f in failures:
            print(" ", f)
        sys.exit(1)
    else:
        print("OK")


if __name__ == "__main__":
    main()
