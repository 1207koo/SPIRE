"""Edge-adjacent face pairs for neighboring-face regularization.

Mesh topology is fixed during phase 2 training (after `compress_triangle_model`),
so we precompute the (f0, f1) pair list once and reuse it. Boundary edges
(degree 1, only one face) are skipped; non-manifold edges (degree > 2) emit
all unordered pairs of incident faces.
"""

import torch


@torch.no_grad()
def compute_edge_face_pairs(triangles_indices: torch.Tensor) -> torch.Tensor:
    """Return [P, 2] tensor of (face_i, face_j) pairs sharing an edge.

    `triangles_indices`: [F, 3] int tensor of vertex indices (CCW or CW; we
    canonicalize each edge as (min, max) so winding does not matter for pair
    discovery).

    Implementation:
      1. Build [3F, 2] edge-vertex array (one per face-edge); sort each row to
         (min, max); pack into uint64 key.
      2. Sort by key; consecutive equal keys = same edge → form pairs.
      3. For non-manifold edges (k > 2 incident faces), emit all C(k, 2)
         pairs by scanning runs.
    """
    F = triangles_indices.shape[0]
    if F == 0:
        return torch.zeros((0, 2), dtype=torch.long, device=triangles_indices.device)

    device = triangles_indices.device
    # 3 directed edges per face: (v0,v1), (v1,v2), (v2,v0)
    edges = torch.stack([
        triangles_indices[:, [0, 1]],
        triangles_indices[:, [1, 2]],
        triangles_indices[:, [2, 0]],
    ], dim=1).reshape(-1, 2)  # [3F, 2]
    edges_sorted, _ = torch.sort(edges.to(torch.long), dim=1)  # canonical (min, max)
    # face_id for each row of edges_sorted
    face_ids = torch.arange(F, device=device, dtype=torch.long).repeat_interleave(3)  # [3F]

    # Pack (a, b) into uint64 key for fast sort. Use V_MAX large enough so
    # there are no collisions between distinct edges.
    V_MAX = int(triangles_indices.max().item()) + 1
    keys = edges_sorted[:, 0] * V_MAX + edges_sorted[:, 1]  # [3F] long

    # Sort by key
    sort_idx = torch.argsort(keys, stable=True)
    sorted_keys = keys[sort_idx]
    sorted_face_ids = face_ids[sort_idx]

    # Find run boundaries: positions where key changes.
    n = sorted_keys.numel()
    if n < 2:
        return torch.zeros((0, 2), dtype=torch.long, device=device)
    same_as_prev = sorted_keys[1:] == sorted_keys[:-1]   # [n-1]
    # Run-start indices: 0 plus positions where same_as_prev is False.
    run_start_mask = torch.cat([torch.tensor([True], device=device), ~same_as_prev])  # [n]
    run_starts = run_start_mask.nonzero(as_tuple=False).squeeze(1)  # [num_runs]
    run_ends = torch.cat([run_starts[1:], torch.tensor([n], device=device, dtype=run_starts.dtype)])  # [num_runs]
    run_lengths = run_ends - run_starts  # [num_runs]

    # Manifold case (degree==2): one pair per run. Non-manifold (>2): all C(k,2).
    pairs_a = []
    pairs_b = []
    # Vectorized degree-2 path (fast common case):
    is_pair = run_lengths == 2
    if is_pair.any():
        starts2 = run_starts[is_pair]
        a = sorted_face_ids[starts2]
        b = sorted_face_ids[starts2 + 1]
        pairs_a.append(a)
        pairs_b.append(b)

    # Non-manifold path (rare): emit all C(k, 2) pairs per run.
    is_higher = run_lengths > 2
    if is_higher.any():
        idx_higher = is_higher.nonzero(as_tuple=False).squeeze(1)
        for r in idx_higher.tolist():
            s = run_starts[r].item()
            ln = run_lengths[r].item()
            faces = sorted_face_ids[s:s + ln]
            i_idx, j_idx = torch.triu_indices(ln, ln, offset=1, device=device)
            pairs_a.append(faces[i_idx])
            pairs_b.append(faces[j_idx])

    if not pairs_a:
        return torch.zeros((0, 2), dtype=torch.long, device=device)
    pa = torch.cat(pairs_a)
    pb = torch.cat(pairs_b)
    pairs = torch.stack([pa, pb], dim=1)  # [P, 2]
    return pairs


def compute_face_normals_and_areas(vertices: torch.Tensor, triangles_indices: torch.Tensor):
    """Return (unit_normals[F, 3], areas[F]) from current vertex positions.

    Differentiable wrt `vertices`. Re-computed per training iteration so
    pair loss is a function of the current geometry.
    """
    v0 = vertices[triangles_indices[:, 0]]
    v1 = vertices[triangles_indices[:, 1]]
    v2 = vertices[triangles_indices[:, 2]]
    cross = torch.linalg.cross(v1 - v0, v2 - v0, dim=1)
    cross_norm = torch.linalg.norm(cross, dim=1).clamp_min(1e-10)
    normals = cross / cross_norm.unsqueeze(1)
    areas = 0.5 * cross_norm
    return normals, areas
