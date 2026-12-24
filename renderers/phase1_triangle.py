#
# Phase 1: Sigma-based renderer (original MeshSplatting)
#
# Uses diff_triangle_rasterization — the CUDA rasterizer
# from the original MeshSplatting paper. Passes sigma parameter for
# opacity computation.
#

import torch
import math
from diff_triangle_rasterization import TriangleRasterizationSettings, TriangleRasterizer
from scene.triangle_model import TriangleModel
from utils.sh_utils import eval_sh
from utils.point_utils import depth_to_normal
import torch.nn.functional as F


def transform_point_4x3(points, matrix):
    """
    Transform 3D points using a 4x4 matrix (matches the CUDA implementation exactly)
    points: (N, 3) tensor of 3D points
    matrix: (4, 4) transformation matrix (COLUMN-MAJOR like OpenGL/CUDA)
    returns: (N, 3) transformed points
    """
    m = matrix.flatten()
    transformed = torch.zeros_like(points)
    transformed[:, 0] = m[0] * points[:, 0] + m[4] * points[:, 1] + m[8] * points[:, 2] + m[12]
    transformed[:, 1] = m[1] * points[:, 0] + m[5] * points[:, 1] + m[9] * points[:, 2] + m[13]
    transformed[:, 2] = m[2] * points[:, 0] + m[6] * points[:, 1] + m[10] * points[:, 2] + m[14]
    return transformed


def compute_image_2d_pytorch_exact(vertices, projmatrix, W, H):
    """
    EXACT match to the CUDA kernel implementation - ROW-MAJOR matrix layout
    """
    m = projmatrix.flatten()
    x = vertices[:, 0]
    y = vertices[:, 1]
    z = vertices[:, 2]

    p_clip_x = m[0] * x + m[4] * y + m[8] * z + m[12]
    p_clip_y = m[1] * x + m[5] * y + m[9] * z + m[13]
    p_clip_z = m[2] * x + m[6] * y + m[10] * z + m[14]
    p_clip_w = m[3] * x + m[7] * y + m[11] * z + m[15]

    invw = 1.0 / (p_clip_w + 1e-8)
    ndc_x = p_clip_x * invw
    ndc_y = p_clip_y * invw

    image_2D_pytorch = torch.stack([
        ((ndc_x + 1.0) * W - 1.0) * 0.5,
        ((ndc_y + 1.0) * H - 1.0) * 0.5
    ], dim=1)

    return image_2D_pytorch


def render(viewpoint_camera, pc: TriangleModel, pipe, bg_color: torch.Tensor, scaling_modifier=1.0, override_color=None):
    """
    Render the scene using the original MeshSplatting sigma-based rasterizer (Phase 1).

    Background tensor (bg_color) must be on GPU!
    """

    triangles_indices = pc.get_triangle_indices
    vertices = pc.get_vertices
    vertex_weights = pc.get_vertex_weight
    scaling = torch.zeros_like(triangles_indices[:, 0], dtype=pc.get_triangles_points.dtype, requires_grad=True, device="cuda").detach()

    vertex_index = pc._triangle_indices.shape[0]

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    H_init = int(viewpoint_camera.image_height)
    W_init = int(viewpoint_camera.image_width)

    upsample = pc.scaling

    H = upsample * H_init
    W = upsample * W_init

    raster_settings = TriangleRasterizationSettings(
        image_height=H,
        image_width=W,
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug
    )

    rasterizer = TriangleRasterizer(raster_settings=raster_settings)

    sigma = pc.get_sigma

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            # Match the CUDA SH evaluator, which treats the viewing direction as constant.
            directions = F.normalize(vertices.detach() - viewpoint_camera.camera_center, dim=-1)
            rgb = eval_sh(pc.active_sh_degree, pc.get_features.transpose(1, 2), directions)
            colors_precomp = (rgb + 0.5).clamp_min(0.0).contiguous()
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color

    # Rasterize visible triangles to image, obtain their radii (on screen).
    rendered_image, radii, scaling, allmap, max_blending, was_rendered = rasterizer(
        vertices=vertices,
        triangles_indices=triangles_indices,
        vertex_weights=vertex_weights.squeeze(),
        sigma=sigma,
        shs=shs,
        colors_precomp=colors_precomp,
        scaling=scaling,
    )

    radii = radii[:vertex_index]
    scaling = scaling[:vertex_index]
    max_blending = max_blending[:vertex_index]

    img_hr = rendered_image.unsqueeze(0)
    img_ds_area = F.interpolate(img_hr, size=(H_init, W_init), mode="area")
    rendered_image_small = img_ds_area.squeeze(0)

    V = vertices.shape[0]
    idx = triangles_indices[was_rendered > 0].reshape(-1).long()
    vertex_rendered = torch.zeros(V, device=triangles_indices.device, dtype=was_rendered.dtype)
    vertex_rendered.index_fill_(0, idx, 1)

    vertices_cam = transform_point_4x3(vertices, viewpoint_camera.world_view_transform)
    vertex_depths_pytorch = vertices_cam[:, 2]
    image_2D_pytorch = compute_image_2d_pytorch_exact(vertices, viewpoint_camera.full_proj_transform, W_init, H_init)

    rets = {"render": rendered_image_small,
            "visibility_filter": radii > 0,
            "radii": radii,
            "scaling": scaling,
            "max_blending": max_blending,
            "vertex_depth_out": vertex_depths_pytorch,
            "image_2D": image_2D_pytorch,
            "vertex_rendered": vertex_rendered,
            "full_image": rendered_image,
            "render_normal_full": allmap[2:5],
            "triangle_was_rendered": was_rendered
            }

    # additional regularizations
    render_alpha = allmap[1:2]
    img_hr = render_alpha.unsqueeze(0)
    img_ds_area = F.interpolate(img_hr, size=(H_init, W_init), mode="area")
    render_alpha = img_ds_area.squeeze(0)

    # get normal map
    render_normal = allmap[2:5]
    img_hr = render_normal.unsqueeze(0)
    img_ds_area = F.interpolate(img_hr, size=(H_init, W_init), mode="area")
    render_normal = img_ds_area.squeeze(0)
    render_normal = (render_normal.permute(1,2,0) @ (viewpoint_camera.world_view_transform[:3,:3].T)).permute(2,0,1)

    # get median depth map
    render_depth_median = allmap[5:6]
    img_hr = render_depth_median.unsqueeze(0)
    img_ds_area = F.interpolate(img_hr, size=(H_init, W_init), mode="area")
    render_depth_median = img_ds_area.squeeze(0)
    render_depth_median = torch.nan_to_num(render_depth_median, 0, 0)

    # get expected depth map
    expected_depth = allmap[0:1]
    img_hr = expected_depth.unsqueeze(0)
    img_ds_area = F.interpolate(img_hr, size=(H_init, W_init), mode="area")
    render_expected_depth = img_ds_area.squeeze(0)
    render_expected_depth = torch.nan_to_num(render_expected_depth, 0, 0)

    # gets the id per pixel of the triangle influencing it
    render_id = allmap[6:7]

    surf_depth = render_depth_median

    # assume the depth points form the 'surface' and generate pseudo surface normal for regularizations.
    surf_normal = depth_to_normal(viewpoint_camera, surf_depth)
    surf_normal = surf_normal.permute(2,0,1)
    # remember to multiply with accum_alpha since render_normal is unnormalized.
    surf_normal = surf_normal * (render_alpha).detach()

    rets.update({
            'rend_alpha': render_alpha,
            'rend_normal': render_normal,
            'rend_ids': render_id,
            'surf_depth': surf_depth,
            'surf_normal': surf_normal,
            "expected_depth": render_expected_depth,
            "depth_full": allmap[5:6]
    })

    return rets
