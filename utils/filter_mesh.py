"""Remove faces with excessive angular extent from training-camera centers."""
import argparse
import json
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree


def angular_keep_mask(vertices, faces, centers, max_angle_deg=30.0, chunk_size=100000):
    if not 0 < max_angle_deg < 180 or len(centers) == 0:
        raise ValueError("A threshold in (0,180) and training cameras are required")
    centers = np.unique(np.asarray(centers), axis=0)
    tree = cKDTree(centers)
    keep = np.ones(len(faces), dtype=bool)
    for start in range(0, len(faces), chunk_size):
        tri = vertices[faces[start:start + chunk_size]].astype(np.float64)
        midpoint = tri.mean(1)
        radius = np.linalg.norm(tri - midpoint[:, None], axis=2).max(1)
        distance, _ = tree.query(midpoint)
        ratio = radius / np.maximum(distance, 1e-9)
        bound = np.degrees(2 * np.arcsin(np.clip(ratio, 0, 1)))
        candidates = np.flatnonzero((ratio >= 1) | (bound > .5 * max_angle_deg))
        if not len(candidates):
            continue
        selected = tri[candidates]
        largest = np.zeros(len(selected))
        for center in centers:
            direction = selected - center
            direction /= np.maximum(np.linalg.norm(direction, axis=2, keepdims=True), 1e-12)
            for a, b in ((0, 1), (1, 2), (2, 0)):
                angle = np.arccos(np.clip((direction[:, a] * direction[:, b]).sum(1), -1, 1))
                largest = np.maximum(largest, angle)
        keep[start + candidates] = np.degrees(largest) <= max_angle_deg
    return keep


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", required=True, type=Path)
    parser.add_argument("--cameras", required=True, type=Path, help="Training-camera JSON from export_cameras_json.py")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max_angle_deg", type=float, default=30)
    args = parser.parse_args()
    if args.mesh.resolve() == args.output.resolve():
        raise ValueError("Use a separate output path to preserve the original mesh")
    data = PlyData.read(args.mesh)
    vertices = np.column_stack([data["vertex"][key] for key in ("x", "y", "z")])
    faces = np.stack(data["face"]["vertex_indices"])
    cameras = json.loads(args.cameras.read_text())
    centers = np.asarray([np.asarray(camera["c2w"])[:3, 3] for camera in cameras])
    keep = angular_keep_mask(vertices, faces, centers, args.max_angle_deg)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    filtered = PlyElement.describe(data["face"].data[keep], "face")
    PlyData([data["vertex"], filtered], text=False).write(args.output)
    print(f"Saved {int(keep.sum())}/{len(keep)} faces to {args.output}")


if __name__ == "__main__":
    main()
