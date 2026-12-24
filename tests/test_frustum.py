"""Regression tests for mixed-resolution GOF camera batches."""

from types import SimpleNamespace
import unittest

import torch

from scene.gaussian_model import get_frustum_mask
from utils.phase1_gof_mesh import compute_gaussian_importance


class FrustumTests(unittest.TestCase):
    def test_resolution_order(self):
        points = torch.tensor([[1.0, 0, 1], [0.25, 0, 1]])
        model = SimpleNamespace(get_xyz=points, get_opacity_with_3D_filter=torch.ones(2),
                                get_scaling_with_3D_filter=torch.ones(2, 3))
        for widths in [(800, 100), (100, 800), (800, 800)]:
            with self.subTest(widths=widths):
                cameras = [SimpleNamespace(image_width=w, image_height=w, focal_x=w, focal_y=w,
                                           world_view_transform=torch.eye(4)) for w in widths]
                self.assertEqual(get_frustum_mask(points, cameras).tolist(), [False, True])
                _, count = compute_gaussian_importance(model, cameras)
                self.assertEqual(count.tolist(), [0, 2])


if __name__ == "__main__":
    unittest.main()
