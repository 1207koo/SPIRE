"""CPU checks for portable configuration, mesh filtering and image evaluation."""
import tempfile
import unittest
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from arguments import parse_saved_args
from utils.compute_psnr import compute_psnr_dirs
from utils.filter_mesh import angular_keep_mask


class PipelineTests(unittest.TestCase):
    def test_checkpoint_color_export(self):
        import torch
        from plyfile import PlyData

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'iteration_15000'
            checkpoint.mkdir()
            original = checkpoint / 'mesh.ply'
            original.write_bytes(b'original mesh')
            torch.save({
                'triangles_points': torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
                '_triangle_indices': torch.tensor([[0, 1, 2]]),
                'features_dc': torch.tensor([[[-1.772454, 1.772454, 0.]], [[0., 0., 0.]],
                                              [[1.772454, -1.772454, 0.]]]),
            }, checkpoint / 'point_cloud_state_dict.pt')
            script = Path(__file__).resolve().parents[1] / 'create_ply.py'
            subprocess.run([sys.executable, str(script), str(checkpoint), '--cpu'],
                           cwd=root, check=True, capture_output=True, text=True)
            mesh = PlyData.read(checkpoint / 'mesh_dc.ply')
            rgb = np.column_stack([mesh['vertex'][key] for key in ('red', 'green', 'blue')])
            np.testing.assert_array_equal(rgb, [[0, 255, 128], [128, 128, 128], [255, 0, 128]])
            np.testing.assert_array_equal(mesh['face']['vertex_indices'][0], [0, 1, 2])
            self.assertEqual(original.read_bytes(), b'original mesh')
            self.assertFalse((root / 'mesh.ply').exists())

    def test_legacy_configuration(self):
        args = parse_saved_args("Namespace(resolution=-1, eval=True, source_path='/path/to/data', train_scale=0.0)")
        self.assertEqual(args.resolution, -1)
        self.assertTrue(args.eval)
        self.assertEqual(args.train_scale, 0)

    def test_configuration_rejects_code(self):
        for value in ["dict(a=1)", "Namespace(a=len([]))", "Namespace(**{})"]:
            with self.assertRaises((ValueError, SyntaxError)):
                parse_saved_args(value)

    def test_angular_prefilter_against_all_camera_pairs(self):
        rng = np.random.default_rng(4)
        tri = rng.normal(size=(100, 3, 3))
        tri[:50] += np.array([0, 0, 20])
        centers = np.array([[0., 0., 0.], [2., 0., 0.]])
        keep = angular_keep_mask(tri.reshape(-1, 3), np.arange(300).reshape(-1, 3), centers, 30, 17)
        reference = np.ones(100, dtype=bool)
        for triangle_index, triangle in enumerate(tri):
            for center in centers:
                directions = triangle - center
                directions /= np.linalg.norm(directions, axis=1, keepdims=True)
                for a, b in ((0, 1), (1, 2), (2, 0)):
                    angle = np.degrees(np.arccos(np.clip(np.dot(directions[a], directions[b]), -1, 1)))
                    reference[triangle_index] &= angle <= 30
        np.testing.assert_array_equal(keep, reference)
        self.assertTrue(keep.any() and (~keep).any())

    def test_psnr_and_multiscale_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            render, gt = root / 'renders', root / 'gt'
            render.mkdir(); gt.mkdir()
            for i, size in enumerate([8, 4, 2, 1]):
                Image.fromarray(np.full((size, size, 3), 25, np.uint8)).save(render / f'{i}.png')
                Image.fromarray(np.zeros((size, size, 3), np.uint8)).save(gt / f'{i}.png')
            result = compute_psnr_dirs(render, gt)
            self.assertEqual(result['count'], 4)
            self.assertEqual(len(result['by_resolution']), 4)
            self.assertAlmostEqual(result['psnr'], -20 * np.log10(25 / 255))
            (gt / '0.png').unlink()
            with self.assertRaises(ValueError):
                compute_psnr_dirs(render, gt)

    def test_psnr_rejects_mixed_resolution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            render, gt = root / 'renders', root / 'gt'
            render.mkdir(); gt.mkdir()
            Image.new('RGB', (4, 4)).save(render / '0.png')
            Image.new('RGB', (8, 8)).save(gt / '0.png')
            with self.assertRaises(ValueError):
                compute_psnr_dirs(render, gt)


if __name__ == '__main__':
    unittest.main()
