"""Save rendered geometry in view space."""

import torch
import torchvision


@torch.no_grad()
def save_normal_view_image(rend_normal, rend_alpha, viewpoint_camera, background, path):
    """Save view-space normal viz with bg compositing.

    World→COLMAP view→OpenGL flip (y/z) → unit-normalize → 0.5*(n+1) → composite
    with `background` weighted by rend_alpha.
    """
    view_R = viewpoint_camera.world_view_transform[:3, :3].to(rend_normal.device)
    n_view = (rend_normal.permute(1, 2, 0) @ view_R).permute(2, 0, 1)
    n_view = torch.stack([n_view[0], -n_view[1], -n_view[2]], dim=0)
    n_norm = torch.linalg.norm(n_view, dim=0, keepdim=True).clamp_min(1e-6)
    n_unit = n_view / n_norm
    n_vis = 0.5 * (n_unit + 1.0)
    bg = background.to(n_vis.device).view(3, 1, 1)
    n_comp = n_vis * rend_alpha + bg * (1.0 - rend_alpha)
    torchvision.utils.save_image(torch.clamp(n_comp, 0.0, 1.0), path)


@torch.no_grad()
def save_depth_view_image(surf_depth, rend_alpha, background, path):
    """Save the rendered (median) view-space depth as a grayscale PNG, per-image min-max normalised
    over the foreground, composited with `background` (white/black — follows the image) weighted by
    rend_alpha, exactly like save_normal_view_image's bg handling."""
    d = surf_depth[:1]                       # [1,H,W] view-space depth
    fg = rend_alpha > 0.5                     # foreground mask for the normalisation range
    if fg.any():
        dv = d[fg]; dmin = dv.min(); dmax = dv.max()
    else:
        dmin = d.min(); dmax = d.max()
    dn = ((d - dmin) / (dmax - dmin).clamp_min(1e-6)).clamp(0.0, 1.0).repeat(3, 1, 1)  # grayscale
    bg = background.to(dn.device).view(3, 1, 1)
    d_comp = dn * rend_alpha + bg * (1.0 - rend_alpha)
    torchvision.utils.save_image(torch.clamp(d_comp, 0.0, 1.0), path)
