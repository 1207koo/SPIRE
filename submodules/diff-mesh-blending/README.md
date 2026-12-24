# SPIRE CUDA renderer

**Use `diff_mesh_blending` to render an opaque triangle mesh and backpropagate an image loss to its vertices and colors.**
SPIRE integrates each triangle over the pixel area. Adjacent faces on one surface contribute together.
When a surface covers only part of a pixel, the renderer tracks the area still visible to the next surface.

## Try it

Run these commands from the **repository root** with CUDA-enabled PyTorch, NumPy, Pillow, a matching CUDA toolkit and a C++17 compiler.
See the [environment setup](../../README.md#environment) for the tested versions.

```bash
python -m pip install --no-build-isolation --no-deps ./submodules/diff-mesh-blending
python -m examples.render_triangle
```

The [example](../../examples/render_triangle.py) writes `output/triangle.png` and prints the gradient norms for vertex positions and RGB values.
It uses a camera at the origin looking along positive Z with a 60-degree field of view.

## Render your own mesh

Create a `TriangleRasterizer` with `TriangleRasterizationSettings` as in the example.
Use contiguous tensors on the same CUDA device. Here V is the number of vertices and F is the number of faces.

| Argument | Shape and type | Meaning |
| --- | --- | --- |
| `vertices` | `[V, 3]` float32 | World-space vertex positions |
| `triangles_indices` | `[F, 3]` int32 | Zero-based vertex indices, fixed during differentiation |
| `vertex_weights` | `[V]` float32 | Ones for fully opaque vertices |
| `shs` | `[V, (degree + 1)², 3]` float32 | Per-vertex SH coefficients for the chosen SH degree |
| `scaling` | `[F]` float32 | Per-face buffer initialized to zero |
| `colors_precomp` | `[V, 3]` float32 | Optional per-vertex RGB in place of `shs` |

Pass either `shs` or `colors_precomp`. For view-dependent color, set `sh_degree` to the active spherical harmonic degree.
For constant RGB, you can pass the colors directly or follow the degree-zero example.
Use the transposed world-to-view matrix for `viewmatrix` and the combined world-to-clip matrix for `projmatrix`, as in the [camera loader](../../scene/cameras.py).

The first output is the RGB image with shape `[3, height, width]`.
Set `requires_grad=True` on the floating-point inputs you want to optimize and call `loss.backward()`.
The [training wrapper](../../renderers/phase2.py) also shows how to read visibility, depth and normals.

## Upstream work

SPIRE builds on the MeshSplatting rasterizer. The following citations come from the upstream implementation.
See [the license section](../../README.md#license) for the original sources and licenses.

<section class="section" id="BibTeX">
  <div class="container is-max-desktop content">
    <h2 class="title">BibTeX</h2>
    <pre><code>@misc{held2025triangle,
title={Triangle Splatting for Real-Time Radiance Field Rendering}, 
author={Jan Held and Renaud Vandeghen and Adrien Deliege and Abdullah Hamdi and Silvio Giancola and Anthony Cioppa and Andrea Vedaldi and Bernard Ghanem and Andrea Tagliasacchi and Marc Van Droogenbroeck},
year={2025},
eprint={2505.19175},
url={https://arxiv.org/abs/2505.19175}, 
}
</code></pre>
  </div>
</section>

<section class="section" id="BibTeX">
  <div class="container is-max-desktop content">
    <pre><code>@inproceedings{Held20253DConvex,
title = {{3D} Convex Splatting: Radiance Field Rendering with {3D} Smooth Convexes},
author = {Jan Held and Renaud Vandeghen and Abdullah Hamdi and Adrien Deli\`ege and Anthony Cioppa and Silvio Giancola and Andrea Vedaldi and Bernard Ghanem and Marc Van Droogenbroeck},
booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
address = {Nashville, TN, USA},
month = {June},
year = {2025}
}
</code></pre>
  </div>
</section>

<section class="section" id="BibTeX">
  <div class="container is-max-desktop content">
    <!-- <h2 class="title">BibTeX</h2> -->
    <pre><code>@Article{kerbl3Dgaussians,
      author       = {Kerbl, Bernhard and Kopanas, Georgios and Leimk{\"u}hler, Thomas and Drettakis, George},
      title        = {3D Gaussian Splatting for Real-Time Radiance Field Rendering},
      journal      = {ACM Transactions on Graphics},
      number       = {4},
      volume       = {42},
      month        = {July},
      year         = {2023},
      url          = {https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/}
}</code></pre>
  </div>
</section>
