import torch
import math
from diff_mesh_blending import TriangleRasterizationSettings, TriangleRasterizer
from scene.triangle_model import TriangleModel
from utils.sh_utils import eval_sh
import torch.nn.functional as F


def transform_point_4x3(points, matrix):
    """
    Transform 3D points using a 4x4 matrix (matches the CUDA implementation exactly).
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
    """EXACT match to the CUDA kernel implementation — ROW-MAJOR matrix layout."""
    m = projmatrix.flatten()
    x = vertices[:, 0]
    y = vertices[:, 1]
    z = vertices[:, 2]
    p_clip_x = m[0] * x + m[4] * y + m[8] * z + m[12]
    p_clip_y = m[1] * x + m[5] * y + m[9] * z + m[13]
    p_clip_w = m[3] * x + m[7] * y + m[11] * z + m[15]
    invw = 1.0 / (p_clip_w + 1e-8)
    ndc_x = p_clip_x * invw
    ndc_y = p_clip_y * invw
    image_2D_pytorch = torch.stack([
        ((ndc_x + 1.0) * W - 1.0) * 0.5,
        ((ndc_y + 1.0) * H - 1.0) * 0.5
    ], dim=1)
    return image_2D_pytorch


def render(viewpoint_camera, pc: TriangleModel, pipe, bg_color: torch.Tensor,
           scaling_modifier=1.0, override_color=None, use_backface_culling=False,
           sub_pixel_denom_thresh=None):
    if sub_pixel_denom_thresh is None:
        sub_pixel_denom_thresh = getattr(pipe, "sub_pixel_denom_thresh", 1e-2)
    triangles_indices = pc.get_triangle_indices
    vertices = pc.get_vertices
    vertex_weights = pc.get_vertex_weight
    scaling = torch.zeros_like(triangles_indices[:, 0], dtype=pc.get_triangles_points.dtype, requires_grad=True, device="cuda").detach()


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
        debug=pipe.debug,
        use_backface_culling=use_backface_culling,
        sub_pixel_denom_thresh=sub_pixel_denom_thresh,
    )

    rasterizer = TriangleRasterizer(raster_settings=raster_settings)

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

    rendered_image, radii, scaling, allmap, max_blending, was_rendered = rasterizer(
        vertices=vertices,
        triangles_indices=triangles_indices,
        vertex_weights=vertex_weights.squeeze(),
        shs=shs,
        colors_precomp=colors_precomp,
        scaling=scaling,
    )

    img_hr = rendered_image.unsqueeze(0)
    img_ds_area = F.interpolate(img_hr, size=(H_init, W_init), mode="area")
    rendered_image_small = img_ds_area.squeeze(0)

    V = vertices.shape[0]
    face_rendered = was_rendered
    idx = triangles_indices[face_rendered > 0].reshape(-1).long()
    vertex_rendered = torch.zeros(V, device=triangles_indices.device, dtype=face_rendered.dtype)
    vertex_rendered.index_fill_(0, idx, 1)

    vertices_cam = transform_point_4x3(vertices, viewpoint_camera.world_view_transform)
    vertex_depths_pytorch = vertices_cam[:, 2]
    image_2D_pytorch = compute_image_2d_pytorch_exact(vertices, viewpoint_camera.full_proj_transform, W_init, H_init)

    render_alpha = F.interpolate(allmap[1:2].unsqueeze(0), size=(H_init, W_init), mode="area").squeeze(0)

    render_normal = F.interpolate(allmap[2:5].unsqueeze(0), size=(H_init, W_init), mode="area").squeeze(0)
    render_normal = (render_normal.permute(1, 2, 0) @ (viewpoint_camera.world_view_transform[:3, :3].T)).permute(2, 0, 1)

    render_depth_median = F.interpolate(allmap[5:6].unsqueeze(0), size=(H_init, W_init), mode="area").squeeze(0)
    render_depth_median = torch.nan_to_num(render_depth_median, 0, 0)

    render_expected_depth = F.interpolate(allmap[0:1].unsqueeze(0), size=(H_init, W_init), mode="area").squeeze(0)
    render_expected_depth = torch.nan_to_num(render_expected_depth, 0, 0)

    return {
        "render": rendered_image_small,
        "vertex_depth_out": vertex_depths_pytorch,
        "image_2D": image_2D_pytorch,
        "vertex_rendered": vertex_rendered,
        "rend_alpha": render_alpha,
        "rend_normal": render_normal,
        "rend_ids": allmap[6:7],
        "face_rendered": face_rendered,
        # Screen-space radius and largest blending weight per face.
        "radii": radii,
        "max_blending": max_blending,
        "surf_depth": render_depth_median,
        "expected_depth": render_expected_depth,
        "depth_full": allmap[5:6],
    }
