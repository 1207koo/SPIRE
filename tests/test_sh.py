"""Check Python and CUDA spherical harmonics with the same mesh and camera."""

import math
import unittest
from types import SimpleNamespace

import torch

from utils.graphics_utils import getProjectionMatrix


@unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA and the training extensions")
class ShTests(unittest.TestCase):
    def camera(self):
        fov = math.radians(60)
        return SimpleNamespace(
            FoVx=fov, FoVy=fov, image_width=64, image_height=64,
            world_view_transform=torch.eye(4, device="cuda"),
            full_proj_transform=getProjectionMatrix(0.01, 100.0, fov, fov).T.contiguous().cuda(),
            camera_center=torch.zeros(3, device="cuda"),
        )

    def test_mesh_renderers(self):
        from renderers import phase1_triangle, phase2

        camera = self.camera()
        vertices = torch.tensor([[-0.7, -0.5, 2.0], [0.6, -0.4, 2.1], [0.1, 0.7, 2.2]],
                                device="cuda", requires_grad=True)
        faces = torch.tensor([[0, 1, 2]], dtype=torch.int32, device="cuda")
        features = torch.linspace(-0.2, 0.2, 144, device="cuda").view(3, 16, 3).requires_grad_()
        mesh = SimpleNamespace(
            get_vertices=vertices, get_triangle_indices=faces, _triangle_indices=faces,
            get_triangles_points=vertices, get_vertex_weight=vertices.new_ones(3),
            get_features=features, active_sh_degree=3, max_sh_degree=3, scaling=1, get_sigma=1.0,
        )
        for renderer in (phase1_triangle, phase2):
            with self.subTest(renderer=renderer.__name__):
                outputs = []
                for use_python in (False, True):
                    pipe = SimpleNamespace(convert_SHs_python=use_python, debug=False)
                    result = renderer.render(camera, mesh, pipe, vertices.new_zeros(3))
                    image, depth = result["render"], result["expected_depth"]
                    self.assertGreater(image.max().item(), 0)
                    self.assertGreater(depth.max().item(), 0)
                    gradients = torch.autograd.grad(image.mean() + depth.mean(), (vertices, features))
                    for grad in gradients:
                        self.assertTrue(torch.isfinite(grad).all())
                        self.assertGreater(grad.norm().item(), 0)
                    outputs.append((image.detach(), depth.detach(), *gradients))
                torch.testing.assert_close(*outputs, rtol=1e-4, atol=1e-6)


    def test_partial_opacity_coverage(self):
        """Compare an edge gradient with finite differences when two faces share coverage."""
        from renderers.phase2 import render

        camera = self.camera()
        faces = torch.tensor([[0, 1, 2], [0, 1, 3]], device="cuda", dtype=torch.int32)
        vertices = torch.tensor([[-0.6, -0.6, 2.0], [-0.6, 0.6, 2.0],
                                 [0.6, 0.1, 2.0], [0.8, 0.1, 2.01]],
                                device="cuda", requires_grad=True)
        pipe = SimpleNamespace(debug=False, convert_SHs_python=False)

        def intensity(x):
            mesh = SimpleNamespace(get_vertices=x, get_triangle_indices=faces, get_triangles_points=x,
                                   get_vertex_weight=x.new_tensor([1., 1., 0.9, 0.4]),
                                   active_sh_degree=0, scaling=1)
            result = render(camera, mesh, pipe, x.new_zeros(3), override_color=x.new_ones((4, 3)))
            return result["render"][0, 25, 32]

        h = 1e-4
        delta = torch.zeros_like(vertices)
        delta[2, 0] = h
        with torch.no_grad():
            expected = (intensity(vertices + delta) - intensity(vertices - delta)) / (2 * h)
        actual = torch.autograd.grad(intensity(vertices), vertices)[0][2, 0]
        self.assertGreater(expected.abs().item(), 1.0)
        torch.testing.assert_close(actual, expected, rtol=0.01, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
