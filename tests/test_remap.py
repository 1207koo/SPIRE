"""Unit test for `remap_faces`: GPU-vectorized vs the original NumPy
reference. The set of resulting (canonical, sorted) face triples must be
identical; row order is allowed to differ since `_triangle_indices` is
treated as a list.

Also runs `remap_per_vertex_tensors` on a few small fixtures to sanity-check
the average-over-group behavior.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from utils.mesh_compress import remap_faces, remap_per_vertex_tensors


def remap_faces_old(faces: torch.Tensor, labels: np.ndarray) -> torch.Tensor:
    """Original NumPy reference. Kept here for parity testing."""
    faces_np = faces.cpu().numpy()
    new_faces = labels[faces_np]
    f0, f1, f2 = new_faces[:, 0], new_faces[:, 1], new_faces[:, 2]
    valid = (f0 != f1) & (f1 != f2) & (f0 != f2)
    new_faces = new_faces[valid]
    new_faces_canon = np.sort(new_faces, axis=1)
    _, idx_unique = np.unique(new_faces_canon, axis=0, return_index=True)
    new_faces = new_faces[np.sort(idx_unique)]
    return torch.from_numpy(new_faces).long().to(faces.device)


def canonical_face_set(faces: torch.Tensor) -> set:
    """Return set of frozenset({a,b,c}) for unordered face dedup comparison."""
    arr = faces.cpu().numpy()
    return set(tuple(sorted(row.tolist())) for row in arr)


def make_random_case(V: int, F: int, n_groups: int, seed: int):
    """Random faces + a random label mapping that collapses V vertices into
    n_groups. Some faces will become degenerate, some duplicates."""
    rng = np.random.default_rng(seed)
    faces = rng.integers(0, V, size=(F, 3)).astype(np.int64)
    # Ensure no degenerate input rows (to keep input clean). The remap will
    # still produce degenerate output rows wherever two vertices land in the
    # same group.
    bad = (faces[:, 0] == faces[:, 1]) | (faces[:, 1] == faces[:, 2]) | (faces[:, 0] == faces[:, 2])
    faces[bad, 1] = (faces[bad, 1] + 1) % V
    faces[bad, 2] = (faces[bad, 2] + 2) % V
    faces = torch.from_numpy(faces).long()
    labels = rng.integers(0, n_groups, size=V).astype(np.int64)
    # Make labels contiguous 0..K-1.
    _, labels = np.unique(labels, return_inverse=True)
    return faces, labels.astype(np.int64)


def make_pathological_case():
    """Hand-built case with degenerate + duplicate + winding flip."""
    faces = torch.tensor([
        [0, 1, 2],   # canon (0,1,2) — keep
        [1, 2, 0],   # canon (0,1,2) — duplicate (different winding)
        [3, 4, 5],   # canon (3,4,5) — keep
        [3, 4, 4],   # degenerate input — drop
        [6, 7, 8],   # 7,8 collapse → degenerate after relabel
        [9, 10, 11], # canon → after relabel becomes (3,4,5) — duplicate
    ], dtype=torch.long)
    # labels: 0..5 stay, 7→8 (so face 4 becomes degenerate), 9→3,10→4,11→5
    labels = np.array([0, 1, 2, 3, 4, 5, 6, 8, 8, 3, 4, 5], dtype=np.int64)
    return faces, labels


def run_one(name, faces, labels, device):
    faces = faces.to(device)
    new = remap_faces(faces, labels)
    old = remap_faces_old(faces, labels)
    set_new = canonical_face_set(new)
    set_old = canonical_face_set(old)
    if set_new != set_old:
        only_new = set_new - set_old
        only_old = set_old - set_new
        return False, (
            f"MISMATCH {name}: |new|={len(set_new)} |old|={len(set_old)} "
            f"only_in_new={list(only_new)[:5]} only_in_old={list(only_old)[:5]}"
        )
    if new.shape != old.shape:
        return False, f"SHAPE {name}: new={tuple(new.shape)} old={tuple(old.shape)}"
    if new.dtype != torch.long:
        return False, f"DTYPE {name}: new dtype={new.dtype}"
    if new.device.type != device.type:
        return False, f"DEVICE {name}: expected {device.type} got {new.device.type}"
    # Verify no degenerate rows in output.
    if new.shape[0] > 0:
        f0, f1, f2 = new[:, 0], new[:, 1], new[:, 2]
        deg = ((f0 == f1) | (f1 == f2) | (f0 == f2)).any().item()
        if deg:
            return False, f"DEGEN {name}: degenerate rows present"
    return True, f"OK {name}: F_in={faces.shape[0]} F_out={new.shape[0]}"


def check_per_vertex_basic(device):
    """remap_per_vertex_tensors should average attributes over groups."""
    verts = torch.tensor([
        [0.0, 0.0, 0.0],
        [2.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],  # group with v0
        [4.0, 4.0, 4.0],
    ], device=device)
    weights = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device).unsqueeze(-1)
    labels = np.array([0, 1, 0, 2], dtype=np.int64)
    out = remap_per_vertex_tensors({"v": verts, "w": weights}, labels)
    expected_v = torch.tensor([
        [0.0, 0.0, 0.0],   # avg of v0,v2
        [2.0, 0.0, 0.0],
        [4.0, 4.0, 4.0],
    ], device=device)
    expected_w = torch.tensor([[2.0], [2.0], [4.0]], device=device)
    if not torch.allclose(out["v"], expected_v):
        return False, f"per_vertex v wrong: {out['v']}"
    if not torch.allclose(out["w"], expected_w):
        return False, f"per_vertex w wrong: {out['w']}"
    return True, "OK per_vertex_basic"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[test] device = {device}")

    cases = [
        ("path", *make_pathological_case()),
        ("rand_50_120_25", *make_random_case(50, 120, 25, seed=0)),
        ("rand_200_500_60", *make_random_case(200, 500, 60, seed=1)),
        ("rand_500_2000_120", *make_random_case(500, 2000, 120, seed=2)),
        ("rand_2000_8000_500", *make_random_case(2000, 8000, 500, seed=3)),
        ("rand_5000_20000_1500", *make_random_case(5000, 20000, 1500, seed=4)),
    ]

    n_total = 0
    n_pass = 0
    failures = []
    for spec in cases:
        name, faces, labels = spec
        n_total += 1
        ok, msg = run_one(name, faces, labels, device)
        print(msg)
        if ok:
            n_pass += 1
        else:
            failures.append(msg)

    n_total += 1
    ok, msg = check_per_vertex_basic(device)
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
