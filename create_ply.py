#!/usr/bin/env python3
"""Export SH-DC vertex colors from a triangle checkpoint."""
import argparse, os
import numpy as np
import torch
import trimesh

def load_scene(scene_dir, device="cpu"):
    path = os.path.join(scene_dir, "point_cloud_state_dict.pt")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Could not find '{path}'")
    sd = torch.load(path, map_location=device)

    # base mesh
    verts   = sd["triangles_points"].to(device).to(torch.float32)   # [V,3]
    faces   = sd["_triangle_indices"].to(device).to(torch.int64)    # [T,3]
    f_dc    = sd["features_dc"].to(device).to(torch.float32)        # [V,1,3]
    return verts, faces, f_dc


def export_ply(out_path, verts_np, faces_np, colors_rgb, zup_to_yup=False):
    if zup_to_yup:
        # Create a copy to avoid modifying the original data
        transformed_verts = verts_np.copy()
        
        # Apply transformation: (x, y, z) -> (x, z, -y)
        # This should convert from Z-up to Y-up
        transformed_verts[:, 1] = verts_np[:, 2]   # y = z
        transformed_verts[:, 2] = -verts_np[:, 1]  # z = -y
        
        verts_np = transformed_verts

    # Create mesh with vertex colors
    mesh = trimesh.Trimesh(vertices=verts_np.astype(np.float32),
                           faces=faces_np.astype(np.int32),
                           vertex_colors=colors_rgb.astype(np.uint8),
                           process=False)
    
    # Export as PLY
    mesh.export(out_path, file_type='ply')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene_dir", type=str, help="Directory containing point_cloud_state_dict.pt")
    p.add_argument("--out", type=str, default=None, help="Output path, default <scene_dir>/mesh_dc.ply")
    p.add_argument("--cpu", action="store_true", help="Force CPU for loading and SH eval")
    p.add_argument("--zup", action="store_true", help="Input is Z-up, rotate to Y-up for standard viewers")
    args = p.parse_args()

    device = "cpu" if args.cpu else ("cuda" if torch.cuda.is_available() else "cpu")
    verts, faces, f_dc = load_scene(args.scene_dir, device=device)

    # Convert the SH DC coefficient to RGB.
    SH_C0 = 0.28209479177387814
    colors = SH_C0 * f_dc + 0.5
    colors = torch.clamp(colors, 0.0, 1.0)
    colors_u8 = (colors * 255.0).round().to(torch.uint8).cpu().numpy()
    colors_u8 = colors_u8.reshape(-1, 3)

    verts_np = verts.detach().cpu().numpy()
    faces_np = faces.detach().cpu().numpy()

    out_path = args.out or os.path.join(args.scene_dir, "mesh_dc.ply")
    export_ply(out_path, verts_np, faces_np, colors_u8, zup_to_yup=args.zup)
    print(f"Saved PLY to: {out_path}")
    print(f"Vertices: {verts_np.shape[0]}, Faces: {faces_np.shape[0]}")

if __name__ == "__main__":
    main()
