"""Render a single triangle and differentiate its mean pixel value."""

import math
from pathlib import Path

from PIL import Image
import torch

from diff_mesh_blending import TriangleRasterizationSettings, TriangleRasterizer
from utils.graphics_utils import getProjectionMatrix
from utils.sh_utils import RGB2SH


def main():
    device = "cuda"
    vertices = torch.tensor([[-0.7, -0.5, 2.0], [0.6, -0.4, 2.0], [0.1, 0.7, 2.0]],
                            device=device, requires_grad=True)
    faces = torch.tensor([[0, 1, 2]], device=device, dtype=torch.int32)
    rgb = torch.tensor([[0.9, 0.2, 0.1], [0.1, 0.8, 0.3], [0.2, 0.3, 0.9]],
                       device=device, requires_grad=True)
    # Degree-zero spherical harmonics represent a fixed color at each vertex.
    sh = RGB2SH(rgb).unsqueeze(1)

    fov = math.radians(60)
    view = torch.eye(4, device=device)
    projection = getProjectionMatrix(0.01, 100.0, fov, fov).T.contiguous().to(device)
    settings = TriangleRasterizationSettings(
        image_height=128, image_width=128,
        tanfovx=math.tan(fov / 2), tanfovy=math.tan(fov / 2),
        bg=torch.zeros(3, device=device), scale_modifier=1.0,
        viewmatrix=view, projmatrix=view @ projection,
        sh_degree=0, campos=torch.zeros(3, device=device),
        prefiltered=False, debug=False,
    )
    render = TriangleRasterizer(raster_settings=settings)
    image, *_ = render(
        vertices=vertices, triangles_indices=faces, shs=sh,
        vertex_weights=vertices.new_ones(len(vertices)),
        scaling=vertices.new_zeros(len(faces)),
    )
    image.mean().backward()
    print("Image shape:", tuple(image.shape))
    print("Vertex gradient norm:", vertices.grad.norm().item())
    print("RGB gradient norm:", rgb.grad.norm().item())

    preview = (image.detach().clamp(0, 1) * 255).byte().permute(1, 2, 0)
    output = Path("output") / "triangle.png"
    output.parent.mkdir(exist_ok=True)
    Image.fromarray(preview.cpu().numpy()).save(output)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
