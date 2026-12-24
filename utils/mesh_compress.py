"""Edge-collapse mesh compression where ALL four conditions hold:
  (a) two vertices share an edge of some face
  (b) ||v1 - v2|| < dist_thresh                    (spatial proximity)
  (c) ||c1 - c2|| < color_thresh                   (RGB-norm in [0,1])
  (d) dot(n_avg(v1), n_avg(v2)) >= normal_cos_thresh (flat region)

Pairwise greedy matching: shortest-valid-edges-first, each vertex collapsed
at most once per pass. Group size is exactly 2 — the new representative is
the midpoint of the pair (not a centroid of a transitively-grown group).
Subsequent passes can merge the representative with another neighbor.
"""

from typing import Dict, Tuple
import torch
import numpy as np


SH_C0 = 0.28209479177387814


def _per_vertex_normal(verts: torch.Tensor, faces: torch.Tensor,
                       return_face_normals: bool = False):
    """Average incident face normals and optionally reuse them for the flip check."""
    fl = faces.long()
    v0 = verts[fl[:, 0]]
    v1 = verts[fl[:, 1]]
    v2 = verts[fl[:, 2]]
    fn = torch.cross(v1 - v0, v2 - v0, dim=-1)
    fn = fn / fn.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    del v0, v1, v2
    V = verts.shape[0]
    vn = torch.zeros(V, 3, device=verts.device, dtype=verts.dtype)
    vc = torch.zeros(V, device=verts.device, dtype=verts.dtype)
    ones = torch.ones(faces.shape[0], device=verts.device, dtype=verts.dtype)
    for k in range(3):
        vn.index_add_(0, fl[:, k], fn)
        vc.index_add_(0, fl[:, k], ones)
    vn = vn / vc.unsqueeze(-1).clamp_min(1.0)
    vn = vn / vn.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    if return_face_normals:
        return vn, fn
    del fn
    return vn


def compute_group_labels(verts: torch.Tensor, faces: torch.Tensor, colors: torch.Tensor,
                         dist_thresh: float, color_thresh: float, normal_cos_thresh: float,
                         max_incident_ratio: float = 5.0,
                         min_face_normal_dot: float = 0.0,
                         max_rounds: int = 64,
                         ) -> Tuple[np.ndarray, int]:
    """Vectorized pairwise mutual-best matching of mesh edges.

    Each vertex is collapsed at most once per pass. Group size is exactly 2,
    so the per-vertex average becomes the midpoint of the pair.

    Each round collapses mutually preferred neighbors. Prefer shorter
    edges and break ties by vertex index.

    Spike-prevention #1 — per-vertex max-incident-edge ratio: a candidate
    (u,v) is included only if BOTH endpoints' longest incident edge is
    shorter than max_incident_ratio × ||u - v||. Scales with the candidate
    length.

    Spike-prevention #2 — per-face flip check: when (u,v) merges to
    midpoint, every incident face that contains u or v (but not both)
    becomes a new triangle with that vertex replaced by midpoint. We compute
    its new face normal and reject the merge if `new · old < min_face_normal_dot`
    for ANY affected face. Default 0.0 rejects only flips (>90° rotation);
    larger values reject smaller rotations too. A face that becomes
    degenerate after merge (zero area) is also rejected. Both
    spike-prevention masks are precomputed once per pass — vertex positions
    only change between passes, not within.

    Returns (labels[V], n_merged).
    """
    device = verts.device
    V = verts.shape[0]
    # get per-vertex AND per-face unit normals in one pass; reuse fn in the flip check.
    vn, fn_unit = _per_vertex_normal(verts, faces, return_face_normals=True)

    # Build unique undirected edges. Pack each edge {i, j} into a single int64 key
    # min(i,j)*V + max(i,j) and unique the 1-D key list, instead of materializing
    # the [3F, 2] pair table + unique(dim=0). unique(key) sorts by (min, max)
    # lexicographically, so the (a, b) set AND its order are identical to the
    # row-sort version — only the [3F, 2] table is gone (halves edge-list memory
    # at scale). V^2 < 2^63 holds for any real mesh.
    if V * V >= (1 << 63):
        raise OverflowError(f"V={V} too large for int64 edge key (V^2 overflow)")
    fi = faces.long()
    i0, i1, i2 = fi[:, 0], fi[:, 1], fi[:, 2]
    key = torch.cat([
        torch.minimum(i0, i1) * V + torch.maximum(i0, i1),
        torch.minimum(i1, i2) * V + torch.maximum(i1, i2),
        torch.minimum(i2, i0) * V + torch.maximum(i2, i0),
    ])
    key = torch.unique(key)
    a = (key // V).long()
    b = (key % V).long()
    del key, fi, i0, i1, i2

    dist = (verts[a] - verts[b]).norm(dim=-1)
    color_diff = (colors[a] - colors[b]).norm(dim=-1)
    cosang = (vn[a] * vn[b]).sum(dim=-1)
    static_cond = (dist < dist_thresh) & (color_diff < color_thresh) & (cosang >= normal_cos_thresh)

    # Per-vertex max incident edge length (over ALL edges, not just candidates),
    # then compare to ratio × current candidate distance.
    v_max_edge = torch.zeros(V, device=device, dtype=verts.dtype)
    v_max_edge.scatter_reduce_(0, a, dist, reduce="amax", include_self=True)
    v_max_edge.scatter_reduce_(0, b, dist, reduce="amax", include_self=True)
    bound = max_incident_ratio * dist
    ratio_safe = (v_max_edge[a] < bound) & (v_max_edge[b] < bound)

    precond = static_cond & ratio_safe
    del color_diff, cosang, vn, v_max_edge, bound, static_cond, ratio_safe

    # Check for flips only after filtering the candidate edges.
    pre_idx = torch.nonzero(precond, as_tuple=False).squeeze(-1)
    del precond
    flip_sub = _vectorized_flip_check(
        verts, faces, a[pre_idx], b[pre_idx], min_face_normal_dot, face_n_unit=fn_unit)
    del fn_unit
    cand_idx_all = pre_idx[flip_sub]  # [E_valid] ascending indices into a/b/dist
    del pre_idx, flip_sub

    if cand_idx_all.numel() == 0:
        return np.arange(V, dtype=np.int64), 0

    a_v = a[cand_idx_all]
    b_v = b[cand_idx_all]
    d_v = dist[cand_idx_all]

    # Round-based mutual-best matching. We iterate; each round eliminates at
    # least the globally shortest still-valid candidate and (typically) many
    # disjoint mutual-best pairs simultaneously.
    used = torch.zeros(V, device=device, dtype=torch.bool)
    labels = torch.arange(V, device=device, dtype=torch.long)

    endpoint_full = torch.cat([a_v, b_v])
    partner_full = torch.cat([b_v, a_v])
    dist_full = torch.cat([d_v, d_v])

    n_merged = 0
    converged = False
    for round_i in range(max_rounds):
        # Mask: still-valid expanded rows (neither endpoint used).
        alive_full = (~used[endpoint_full]) & (~used[partner_full])
        if not bool(alive_full.any()):
            converged = True
            break

        ep_alive = endpoint_full[alive_full]
        pa_alive = partner_full[alive_full]
        d_alive = dist_full[alive_full]

        # For each endpoint, find best partner: smallest dist, tie-break on
        # smaller partner idx. We use stable sort with composite key:
        # primary = endpoint, secondary = dist (ascending), tertiary = partner.
        # Stable lexicographic sort: sort by tertiary, then secondary, then
        # primary, all stable, so primary is the dominant key and within each
        # primary group the rows are sub-ordered by (secondary, tertiary).
        order = torch.argsort(pa_alive, stable=True)
        order = order[torch.argsort(d_alive[order], stable=True)]
        order = order[torch.argsort(ep_alive[order], stable=True)]

        ep_sorted = ep_alive[order]
        pa_sorted = pa_alive[order]

        # First-occurrence per endpoint group is the row whose endpoint
        # differs from its predecessor. The row at position 0 is always a
        # first occurrence.
        n_alive = ep_sorted.shape[0]
        first_mask = torch.zeros(n_alive, device=device, dtype=torch.bool)
        first_mask[0] = True
        if n_alive > 1:
            first_mask[1:] = ep_sorted[1:] != ep_sorted[:-1]

        first_ep = ep_sorted[first_mask]
        first_pa = pa_sorted[first_mask]

        # Scatter: best_partner[v] = best partner of v in this round, -1 elsewhere.
        best_partner = torch.full((V,), -1, device=device, dtype=torch.long)
        best_partner[first_ep] = first_pa

        # Mutual best:  best[u] = v  AND  best[v] = u.
        # We further enforce u < v so each pair is processed once.
        u_idx = first_ep
        v_idx = first_pa
        mut_mask = (best_partner[v_idx] == u_idx) & (u_idx < v_idx)
        if not bool(mut_mask.any()):
            converged = True
            break

        m_u = u_idx[mut_mask]
        m_v = v_idx[mut_mask]
        # Apply matches simultaneously.
        labels[m_v] = m_u  # smaller idx is the new root
        used[m_u] = True
        used[m_v] = True
        n_merged += int(m_u.shape[0])

    if not converged and round_i == max_rounds - 1:
        print(f"[compress] WARNING: mutual-best matching hit max_rounds={max_rounds}; "
              f"matched {n_merged:,} pairs before stopping.")

    # Path-compress labels[v] (only one level since each match sets labels[v] = u
    # where u was unmatched at the time of the match — but a later round could
    # match u with another vertex w < u. To be safe, walk to the fixed point).
    labels_np = labels.cpu().numpy()
    while True:
        nxt = labels_np[labels_np]
        if np.array_equal(nxt, labels_np):
            break
        labels_np = nxt

    # Convert labels to contiguous range.
    _, labels_np = np.unique(labels_np, return_inverse=True)
    return labels_np.astype(np.int64), n_merged


def _vectorized_flip_check(verts: torch.Tensor, faces: torch.Tensor,
                           a: torch.Tensor, b: torch.Tensor,
                           min_face_normal_dot: float,
                           face_n_unit: torch.Tensor = None,
                           slot_budget: int = 6_000_000) -> torch.Tensor:
    """Per-candidate flip check. Returns boolean tensor of shape [E].

    For each candidate edge (a_e, b_e), test every face incident to either
    endpoint:
      - If both endpoints are in the face: silently allow (degenerate after
        merge — dropped in remap_faces, no flip rule).
      - Otherwise replace the affected vertex with the midpoint and check the
        new normal: reject if degenerate or if new·old < min_face_normal_dot.
    Aggregate per candidate: ANY flipped face → unsafe.

    Memory strategy — endpoint-filtered CSR / ragged incident lists (NOT a dense
    [V, D] table). Incident faces are a flat array grouped by vertex (`face_sorted`)
    + per-vertex offsets (`starts`); vertex v's faces are
    face_sorted[starts[v]:starts[v+1]]. Two memory cuts vs. a full-3F CSR:
      - Only incidences whose vertex is a CANDIDATE ENDPOINT are kept (the flip
        only ever reads face lists for endpoints `a`/`b`), shrinking the argsort
        input from 3F to Σ deg(endpoint). Bit-exact: dropped vertices' lists are
        never read, and per-candidate aggregation is an order-independent OR.
      - `face_sorted` is int32 (F < 2^31) and the face id of incidence-slot m is
        m // 3 (algebraic identity), so no separate [3F] face_idx table.
    `face_n_unit` (per-face unit normals) is REUSED from `_per_vertex_normal` when
    passed, avoiding a second `verts[faces]` [F,3,3] recompute. Chunked by
    `slot_budget` real incident-face slots (no padded [chunk,2D,…] tensors).
    Result is identical to the dense version.
    """
    device = verts.device
    V = verts.shape[0]
    E = a.shape[0]
    if E == 0:
        return torch.ones(0, device=device, dtype=torch.bool)

    # reuse per-face unit normals if supplied; else compute per-component
    # (no [F,3,3]) with the SAME arithmetic as _per_vertex_normal.
    if face_n_unit is None:
        fl = faces.long()
        v0 = verts[fl[:, 0]]; v1 = verts[fl[:, 1]]; v2 = verts[fl[:, 2]]
        fn = torch.cross(v1 - v0, v2 - v0, dim=-1)
        face_n_unit = fn / fn.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        del fl, v0, v1, v2, fn

    # build the CSR only for vertices that appear as candidate endpoints.
    needed = torch.zeros(V, device=device, dtype=torch.bool)
    needed[a] = True
    needed[b] = True
    vert_idx_flat = faces.reshape(-1).long()           # [3F] (transient)
    keep = needed[vert_idx_flat]                        # [3F] bool
    counts = torch.bincount(vert_idx_flat[keep], minlength=V)
    if counts.numel() == 0 or int(counts.max().item()) == 0:
        return torch.ones(E, device=device, dtype=torch.bool)
    kept_pos = keep.nonzero(as_tuple=False).squeeze(-1)        # [n_kept] slot ids in 0..3F
    vert_kept = vert_idx_flat[kept_pos]                        # [n_kept] endpoint vertex per kept slot
    # face id of incidence-slot m is m // 3 (no [3F] face_idx_flat table).
    face_kept = torch.div(kept_pos, 3, rounding_mode='floor').to(torch.int32)
    del vert_idx_flat, keep, kept_pos
    # argsort over the kept subset only (≪ 3F). stable=False is fine: within-vertex
    # order is irrelevant to the per-candidate OR aggregation below.
    sort_perm = torch.argsort(vert_kept)
    face_sorted = face_kept[sort_perm]                         # [n_kept] int32, grouped by vertex
    del sort_perm, face_kept, vert_kept
    starts = torch.zeros(V + 1, device=device, dtype=torch.long)
    starts[1:] = torch.cumsum(counts, dim=0)

    # Per-candidate real slot counts (deg(a)+deg(b)) and chunk boundaries by slot budget.
    sa = counts[a]
    sb = counts[b]
    s = (sa + sb).long()
    cs = torch.cumsum(s, dim=0)
    total = int(cs[-1].item())
    bad = torch.zeros(E, device=device, dtype=torch.bool)

    budget = max(int(slot_budget), 1)
    bounds = torch.arange(budget, total + budget, budget, device=device)
    split = torch.searchsorted(cs, bounds).clamp_max(E)
    ends = torch.unique(torch.cat([split, torch.tensor([E], device=device)]))
    ends = ends[ends > 0]

    lo = 0
    for hi_t in ends.tolist():
        hi = int(hi_t)
        if hi <= lo:
            continue
        a_c = a[lo:hi]
        b_c = b[lo:hi]
        sa_c = sa[lo:hi]
        s_c = s[lo:hi]
        n = hi - lo
        nslots = int(cs[hi - 1].item() - (cs[lo - 1].item() if lo > 0 else 0))

        # Ragged row -> candidate-local id, and the within-candidate rank. The first
        # deg(a) rows of a candidate index its a-endpoint's incident faces, the rest
        # its b-endpoint's — exactly the dense cat([incident[a], incident[b]]) set.
        cand_local = torch.repeat_interleave(torch.arange(n, device=device), s_c)
        cand_slot_start = torch.cumsum(s_c, 0) - s_c
        within = torch.arange(nslots, device=device) - cand_slot_start[cand_local]
        a_row = a_c[cand_local]
        b_row = b_c[cand_local]
        sa_row = sa_c[cand_local]
        is_a_row = within < sa_row
        ep_vert = torch.where(is_a_row, a_row, b_row)
        within_ep = torch.where(is_a_row, within, within - sa_row)
        face_id = face_sorted[starts[ep_vert] + within_ep].long()  # int32 csr -> long for indexing

        fv = faces[face_id].long()             # [nslots, 3]
        old_n = face_n_unit[face_id]           # [nslots, 3]
        mid = 0.5 * (verts[a_row] + verts[b_row])  # [nslots, 3]

        has_a = (fv == a_row.unsqueeze(-1)).any(dim=-1)
        has_b = (fv == b_row.unsqueeze(-1)).any(dim=-1)
        skip = has_a & has_b  # both endpoints in the face -> degenerate after merge

        pos = verts[fv]                        # [nslots, 3, 3]
        is_ep = (fv == a_row.unsqueeze(-1)) | (fv == b_row.unsqueeze(-1))
        pos_new = torch.where(is_ep.unsqueeze(-1), mid.unsqueeze(1), pos)
        p0 = pos_new[:, 0, :]
        p1 = pos_new[:, 1, :]
        p2 = pos_new[:, 2, :]
        new_n = torch.cross(p1 - p0, p2 - p0, dim=-1)
        nn_norm = new_n.norm(dim=-1)
        new_n_unit = new_n / nn_norm.unsqueeze(-1).clamp_min(1e-12)
        dot = (new_n_unit * old_n).sum(dim=-1)
        flipped = ((nn_norm < 1e-12) | (dot < min_face_normal_dot)) & (~skip)

        # OR per candidate (amax over {0,1} is order-independent -> deterministic).
        bad_local = torch.zeros(n, device=device, dtype=verts.dtype)
        bad_local.scatter_reduce_(0, cand_local, flipped.to(verts.dtype),
                                  reduce="amax", include_self=True)
        bad[lo:hi] = bad_local > 0.5
        lo = hi

    return ~bad


def remap_per_vertex_tensors(per_vertex: Dict[str, torch.Tensor], labels: np.ndarray
                             ) -> Dict[str, torch.Tensor]:
    """Average each per-vertex tensor over union-find groups."""
    new_V = int(labels.max()) + 1
    out = {}
    labels_t = torch.from_numpy(labels).long().to(next(iter(per_vertex.values())).device)
    for name, t in per_vertex.items():
        flat = t.reshape(t.shape[0], -1)  # [V, K]
        agg = torch.zeros(new_V, flat.shape[1], device=t.device, dtype=t.dtype)
        cnt = torch.zeros(new_V, device=t.device, dtype=t.dtype)
        agg.index_add_(0, labels_t, flat)
        cnt.index_add_(0, labels_t, torch.ones(t.shape[0], device=t.device, dtype=t.dtype))
        agg = agg / cnt.unsqueeze(-1).clamp_min(1.0)
        out[name] = agg.reshape(new_V, *t.shape[1:])
    return out


def remap_faces(faces: torch.Tensor, labels: np.ndarray) -> torch.Tensor:
    """Apply label map and drop degenerate / duplicate faces. Returns [F', 3] long.

    Keep the original winding of the first occurrence of each triangle.
    """
    device = faces.device
    labels_t = torch.from_numpy(labels).long().to(device)
    # [F, 3] long on device — same as `labels[faces_np]` but no host copy.
    new_faces = labels_t[faces.long()]
    f0 = new_faces[:, 0]
    f1 = new_faces[:, 1]
    f2 = new_faces[:, 2]
    valid = (f0 != f1) & (f1 != f2) & (f0 != f2)
    new_faces = new_faces[valid]
    if new_faces.shape[0] == 0:
        return new_faces.long()

    # Canonical form for dedup: each row sorted ascending. Original
    # `new_faces` row is preserved separately so winding is unchanged.
    canon, _ = torch.sort(new_faces, dim=1)

    # Lex sort canon rows: 3 stable argsorts, rightmost column first so that
    # leftmost column ends up dominant.
    n = canon.shape[0]
    order = torch.argsort(canon[:, 2], stable=True)
    order = order[torch.argsort(canon[order, 1], stable=True)]
    order = order[torch.argsort(canon[order, 0], stable=True)]
    canon_sorted = canon[order]

    # First-occurrence per equal-row group → kept rows.
    first = torch.ones(n, dtype=torch.bool, device=device)
    if n > 1:
        diff = (canon_sorted[1:] != canon_sorted[:-1]).any(dim=1)
        first[1:] = diff
    keep_idx = order[first]
    return new_faces[keep_idx].long()


def compress_triangle_model(triangles, dist_thresh: float = 0.01,
                            color_thresh: float = 0.05,
                            normal_cos_thresh: float = 0.99,
                            max_iters: int = 10, verbose: bool = True,
                            max_incident_ratio: float = 5.0,
                            min_face_normal_dot: float = 0.0) -> None:
    """In-place edge-collapse compression of a TriangleModel. Updates
    vertices, _triangle_indices, _features_dc, _features_rest, vertex_weight.
    Caller must rebuild the optimizer (call training_setup again afterwards).
    """
    import torch.nn as nn

    for it in range(max_iters):
        verts = triangles.vertices.detach()
        faces = triangles._triangle_indices.detach().long()
        f_dc = triangles._features_dc.detach().squeeze(1)  # [V,3]
        # Convert SH DC → RGB color in [0,1] for the color condition.
        colors = (0.5 + SH_C0 * f_dc).clamp(0, 1)

        labels, n_merged = compute_group_labels(
            verts, faces, colors, dist_thresh, color_thresh, normal_cos_thresh,
            max_incident_ratio=max_incident_ratio,
            min_face_normal_dot=min_face_normal_dot)
        V_old, F_old = verts.shape[0], faces.shape[0]
        if n_merged == 0:
            if verbose:
                print(f"[compress] iter {it+1:02d}: V={V_old:,} F={F_old:,} (no merges, stopping)")
            break

        per_vertex = {
            "vertices": triangles.vertices.detach(),
            "_features_dc": triangles._features_dc.detach(),
            "_features_rest": triangles._features_rest.detach(),
            "vertex_weight": triangles.vertex_weight.detach(),
        }
        new_pv = remap_per_vertex_tensors(per_vertex, labels)
        new_faces = remap_faces(triangles._triangle_indices.detach().long(), labels)

        triangles.vertices = nn.Parameter(new_pv["vertices"].requires_grad_(True))
        triangles._triangle_indices = new_faces.to(torch.int32)
        triangles._features_dc = nn.Parameter(new_pv["_features_dc"].requires_grad_(True))
        triangles._features_rest = nn.Parameter(new_pv["_features_rest"].requires_grad_(True))
        triangles.vertex_weight = nn.Parameter(new_pv["vertex_weight"].requires_grad_(True))

        if verbose:
            print(f"[compress] iter {it+1:02d}: V={V_old:,} → {triangles.vertices.shape[0]:,}, "
                  f"F={F_old:,} → {triangles._triangle_indices.shape[0]:,}, "
                  f"merged={n_merged:,}")

    if verbose:
        print(f"[compress] final V={triangles.vertices.shape[0]:,}, "
              f"F={triangles._triangle_indices.shape[0]:,}")
