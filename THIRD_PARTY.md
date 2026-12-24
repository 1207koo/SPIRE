# Third-party components

Upstream license and attribution notices are retained in the source files.
Local modifications include coverage-based mesh rendering, its gradients,
mesh initialization/export, dataset loaders and build/evaluation integration.

| Component | Source | License files in this package |
|---|---|---|
| MeshSplatting-derived code | https://github.com/meshsplatting/mesh-splatting | `LICENSE.md`, `LICENSE_GS.md` and rasterizer license files |
| Gaussian Opacity Fields training, Gaussian model, mesh extraction and rasterizer | https://github.com/autonomousvision/gaussian-opacity-fields | `submodules/diff-gaussian-rasterization/LICENSE.md` |
| Gaussian-splatting nearest neighbors | https://github.com/graphdeco-inria/gaussian-splatting | `submodules/simple-knn/LICENSE.md` |
| Restricted Delaunay | bundled MeshSplatting dependency | `submodules/effrdel/LICENSE` |
| Tetra-NeRF triangulation | https://github.com/jkulhanek/tetra-nerf | `submodules/tetra-triangulation/LICENSE` |
| GLM headers | https://github.com/g-truc/glm | each rasterizer's `third_party/glm/copying.txt` |

`utils/tetmesh.py` retains the NVIDIA Kaolin Apache-2.0 notice.
The DTU distance evaluator follows https://github.com/jzhangbs/DTUeval-python.
LPIPS uses the pretrained weights from https://github.com/richzhang/PerceptualSimilarity.
