<h1 align="center">
  SPIRE: A Differentiable Mesh&nbsp;Renderer<br>
  for Closing the Export&nbsp;Gap<br>
  <sub>ICLR 2027</sub>
</h1>

<p align="center">
  <a href="https://1207koo.github.io/">Junseo Koo</a> &nbsp;·&nbsp;
  <a href="https://vision.snu.ac.kr/gunhee/">Gunhee Kim</a><br>
  Seoul National University
</p>

<p align="center">
  Paper (coming soon) &nbsp;|&nbsp;
  <a href="https://openreview.net/forum?id=VWOJNSvPhL">OpenReview</a> &nbsp;|&nbsp;
  <a href="https://1207koo.github.io/html/spire/">Project Page</a>
</p>

<p align="center">
  <a href="https://1207koo.github.io/html/spire/">
    <img src="assets/scene-editing.png" width="640" alt="A reconstructed Lego bulldozer on a garden table">
  </a><br>
  <em>Meshes reconstructed by SPIRE and rendered in <img src="assets/blender.svg" width="18" height="18" align="absmiddle" alt=""> Blender.</em>
  <a href="https://1207koo.github.io/html/spire/">Watch the video</a>
</p>

**SPIRE is a differentiable renderer for fully opaque triangle meshes.**
It integrates triangle coverage over each pixel so image gradients can guide vertex positions and colors.
Use it in your own PyTorch project or reconstruct a mesh from calibrated photos and export it to Blender.

[Setup](#environment) · [Renderer demo](#standalone-renderer) · [Reconstruction](#installation) · [Evaluation](#evaluation) · [More options](#more-options)

## Environment

Use Linux, an NVIDIA GPU, a compatible driver and a C++17 compiler.
Run the commands from the repository root with the GPU visible and `nvcc` on your PATH.

```bash
conda create -n mesh-renderer python=3.11 -y
conda activate mesh-renderer
conda install -c nvidia/label/cuda-12.6.0 cuda=12.6.0 cuda-nvcc=12.6.20 -y
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install numpy==2.4.6 pillow==12.3.0 setuptools==80.10.2 wheel
```

## Standalone renderer

Try SPIRE without a dataset, or skip to [full reconstruction](#installation).

```bash
python -m pip install --no-build-isolation --no-deps ./submodules/diff-mesh-blending
python -m examples.render_triangle
```

The [example](examples/render_triangle.py) saves `output/triangle.png` and prints gradient norms for vertex positions and colors.
See the [renderer guide](submodules/diff-mesh-blending/README.md) to use your own mesh.

## Installation

For full reconstruction, install the remaining dependencies in the same environment.
We tested full scenes on 48 GB GPUs.

```bash
conda install -c conda-forge cgal eigen -y
python -m pip install -r requirements.txt
MAX_JOBS=8 bash compile.sh
python -m pip install git+https://github.com/rahul-goel/fused-ssim/@a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38 --no-build-isolation
```

## Training

The paper uses [Gaussian Opacity Fields (GOF)](https://github.com/autonomousvision/gaussian-opacity-fields) to build the initial mesh.
SPIRE then optimizes vertex positions and colors while keeping the mesh topology fixed.
You can also [initialize with MeshSplatting](#more-options).

Point `SCENE` to a writable copy of the NeRF Synthetic Lego scene with its RGBA images and `transforms_train.json` and `transforms_test.json` files.

```bash
export SCENE="/path/to/nerf_synthetic/lego"

# 1. Build the initial mesh with GOF
python -u train_phase1_gof.py \
  -s "$SCENE" -m output/lego_p1 \
  --eval --white_background --target_mesh_vertices 1000000 \
  --scene_name lego --skip_dtu_eval

# 2. Optimize and export the mesh with SPIRE
python -u train_phase2.py \
  -s "$SCENE" -m output/lego_p2 \
  --phase1_model_path output/lego_p1 --phase1_iteration 30000 \
  --eval --white_background --scene_name lego \
  --iterations 15000 --test_iterations 15000 \
  --save_iterations 15000 --mesh_save_iterations 15000 --skip_dtu_eval
```

Open **`output/lego_p2/point_cloud/iteration_15000/mesh.ply`** in a viewer that supports vertex colors.

## Evaluation

Render the test views with view-dependent colors and with fixed vertex colors, then compare PSNR, SSIM and LPIPS in `output/lego_p2/results.json`.

```bash
python -u render.py -m output/lego_p2 --iteration 15000 --skip_train
python -u render.py -m output/lego_p2 --iteration 15000 --skip_train --dc_only
python -u metrics.py -m output/lego_p2
```

## More options

<details>
<summary><strong>Training options and mesh export</strong></summary>

### Building for more than one GPU type

The build targets the visible GPU by default. If you train on a different GPU architecture, rebuild for that GPU or list the target architectures.
For example, use `TORCH_CUDA_ARCH_LIST="8.6;8.9+PTX" MAX_JOBS=8 bash compile.sh` for A40, RTX A6000 and L40S.

### Reuse a GOF checkpoint

To extract a different mesh without retraining GOF, repeat the command with
`--extract_only --phase1_source output/lego_p1` and change `-m` to a separate directory.
Set `--iterations` to the saved GOF iteration if it differs from 30,000.

### Export vertex colors

After 15,000 iterations, open **`output/lego_p2/point_cloud/iteration_15000/mesh.ply`** in a viewer that supports vertex colors.
The exported mesh uses the view-independent part of the spherical harmonics (SH), also called the DC term.
The same directory contains `point_cloud_state_dict.pt` for rendering with view-dependent colors.

To export DC colors again from a saved checkpoint, run:

```bash
python create_ply.py output/lego_p2/point_cloud/iteration_15000 --cpu
```

This writes `mesh_dc.ply` next to the checkpoint.
SPIRE always saves the final checkpoint and mesh, even for shorter runs.
Use `--seed` to set the training and camera shuffle seeds. The saved configuration includes
the subpixel culling threshold, which `render.py` reuses unless you override `--sub_pixel_denom_thresh`.

Phase 2 starts with fully opaque vertices. By default, CUDA evaluates SH colors. Pass `--convert_SHs_python` to evaluate them in PyTorch instead. Use `--no_phase1_force_opaque` to keep the initial opacity or `--compress_mesh` to try edge-collapse compression. Both options are off by default.

</details>

<details>
<summary><strong>Render outputs and PSNR</strong></summary>

| Result | Location under `output/lego_p2/` |
| --- | --- |
| Native images and ground truth | `test/ours_15000/` |
| DC images and ground truth | `test/dc_15000/` |
| Average PSNR, SSIM and LPIPS | `results.json` |
| Scores for each view | `per_view.json` |

Each method directory contains `renders/` and `gt/`. Their image names and sizes must match.
The renderer reads the scene settings from `cfg_args`. If you moved the scene, pass its new path with `-s`.
LPIPS downloads pretrained weights on first use. For PSNR alone, run:

```bash
python utils/compute_psnr.py output/lego_p2/test/ours_15000/renders \
  output/lego_p2/test/ours_15000/gt
```

</details>

<details>
<summary><strong>Initialize with MeshSplatting</strong></summary>

**You can replace GOF with [MeshSplatting](https://github.com/meshsplatting/mesh-splatting) and keep the same SPIRE training step.**
This option fits triangle splats and connects them using restricted Delaunay triangulation.
Use the [full installation](#installation) and the `SCENE` variable from the [Lego example](#training).

```bash
python -u train_phase1_triangle.py \
  -s "$SCENE" -m output/lego_triangle_p1 \
  --eval --white_background --scene_name lego --skip_dtu_eval

python -u train_phase2.py \
  -s "$SCENE" -m output/lego_triangle_p2 \
  --phase1_model_path output/lego_triangle_p1 --phase1_iteration 12000 \
  --eval --white_background --scene_name lego \
  --iterations 15000 --test_iterations 15000 \
  --save_iterations 15000 --mesh_save_iterations 15000 --skip_dtu_eval
```

The triangle checkpoint is ready at iteration 12,000. Both initializers save `point_cloud/iteration_<N>/point_cloud_state_dict.pt` under the Phase 1 output directory.
For evaluation, replace `output/lego_p2` with `output/lego_triangle_p2` in the [render commands](#evaluation).

</details>

<details>
<summary><strong>Dataset settings</strong></summary>

For other scenes, replace the scene path, output paths and scene name in the [training example](#training).
Use the dataset flags below in place of the Lego flags. The Phase 1 column assumes GOF.
MTMT means that Phase 2 trains and tests at all four image scales.

| Dataset | Input layout | Phase 1 flags | Phase 2 flags |
|---|---|---|---|
| NeRF Synthetic | `transforms_train.json`, `transforms_test.json`, RGBA images | `--eval --white_background --target_mesh_vertices 1000000` | `--eval --white_background` |
| Multi-scale NeRF Synthetic, MTMT | `metadata.json` and the four image scales | `--eval --white_background --target_mesh_vertices 1000000 --load_allres` | `--eval --white_background --load_allres` |
| Mip-NeRF360, single scale | COLMAP `sparse/0`, `images_4` outdoors / `images_2` indoors | `--eval -i images_4 --target_mesh_vertices 12000000 --mesh_vertex_ratio 1.44` | `--eval -i images_4` |
| Multi-scale Mip-NeRF360, MTMT | same COLMAP scene | reuse the single-scale Phase 1 mesh | `--eval -i images_4 --load_allres` |
| DTU | prepared COLMAP cameras, RGB images and sibling masks | `-r 2 --use_decoupled_appearance` | `-r -1` |
| Tanks and Temples | COLMAP scene | `--eval -r 2 --use_decoupled_appearance --target_mesh_vertices 12000000 --mesh_vertex_ratio 1.44` | `--eval -r -1` |

- **Mip-NeRF360:** Use `images_2` indoors and `images_4` outdoors in both phases. Leave `--indoor` off to keep the paper's learning rate.
- **Multi-scale:** Keep `--train_scale` at 0 for MTMT. Scales are 1, 2, 4 and 8 relative to the base images. Positive values select a single training scale. Check `camera_manifest.json` for image sizes and training steps at each scale. GOF now projects points using each camera's own resolution. Regenerating a multi-scale initialization can therefore produce a different mesh from earlier versions.
- **DTU:** GOF uses TSDF fusion here. The tetrahedral vertex budget applies only to marching tetrahedra. Omit `--skip_dtu_eval` for automatic geometry evaluation. Use `--skip_test` instead of `--skip_train` to render the training views with masks. Other datasets use held-out views.
- **Resolution and background:** `-r -1` limits width to 1,600 pixels. Use `-r 1` for full resolution. The default background is black.

</details>

<details>
<summary><strong>Render in Blender</strong></summary>

Use a separate environment for Blender's Python package:

```bash
conda create -n mesh-blender python=3.11 -y
conda activate mesh-blender
python -m pip install bpy==5.0.1 pillow numpy
python -u utils/blender_render.py \
  --mesh output/lego_p2/point_cloud/iteration_15000/mesh.ply \
  --dataset "$SCENE" --split test \
  --output output/lego_p2/test/blender_15000 \
  --background white --samples 64 --device GPU --near_cull_dist 0.2
```

Blender renders the exported vertex colors with an emission material.
Each run refreshes the images. Use `--resume` only if the mesh, cameras and settings are unchanged.
The near cull removes a triangle if any vertex is at or behind the selected depth. To compare the result with the test images, run:

```bash
python utils/compute_psnr.py output/lego_p2/test/blender_15000/renders \
  output/lego_p2/test/blender_15000/gt
```

For Multi-scale NeRF Synthetic, use `--near_cull_dist 0`. Blender reads all test resolutions from `metadata.json`.

### Mip-NeRF360

For Mip-NeRF360, export train and test cameras in the training environment,
filter angularly oversized faces using **training cameras only**, then render
with the exported test JSON. Include `--load_allres` for MTMT camera export.

```bash
conda activate mesh-renderer
python utils/export_cameras_json.py -s /path/to/scene -i images_4 --split train -o output/train_cameras.json
python utils/export_cameras_json.py -s /path/to/scene -i images_4 --split test -o output/test_cameras.json
python utils/filter_mesh.py --mesh output/scene_p2/point_cloud/iteration_15000/mesh.ply \
  --cameras output/train_cameras.json --max_angle_deg 30 --output output/mesh_filtered.ply
conda activate mesh-blender
python utils/blender_render.py --mesh output/mesh_filtered.ply \
  --dataset /path/to/scene --cameras_json output/test_cameras.json \
  --output output/scene_p2/test/blender_15000 --background black --samples 64 --device GPU --near_cull_dist 0
```

This follows the established square-pixel camera approximation in the common
Blender evaluator. Native COLMAP rendering uses both focal lengths. Keep this
convention fixed when comparing against existing Blender measurements.

### DTU

Use the DTU script to load COLMAP cameras and masks.

```bash
conda activate mesh-blender
python utils/blender_render_dtu.py --mesh output/scan24_p2/point_cloud/iteration_15000/mesh.ply \
  --dataset /path/to/scan24 --output output/scan24_p2/train/blender_15000 \
  --split train --resolution -1 --background black --samples 64 --device GPU
```

Keep DTU resolution identical across native, DC and Blender. The half-resolution
Phase 1 recipe does not imply half-resolution Phase 2 evaluation.

</details>

<details>
<summary><strong>Evaluate DTU geometry</strong></summary>

`utils/evaluate_dtu_mesh.py` is bundled for normalized IDR-space DTU meshes.
It needs `cameras.npz`, input images/masks and official DTU ground truth
(`ObsMask/` and `Points/stl/`). Adaptive visibility splitting at level 4 is the
default; `--no_adaptive_default` evaluates the raw mesh before mask culling.
Automatic and standalone evaluation use a six-pixel mask dilation and uncapped sampling at density 0.2.
For a smaller memory footprint, set `--dtu_eval_max_sample_points` during training or
`--max_sample_points` in the standalone command. A cap can change the scores.

```bash
conda activate mesh-renderer
python utils/evaluate_dtu_mesh.py --input_mesh /path/to/mesh.ply --scan_id 24 \
  --instance_dir /path/to/scan24 --dataset_dir /path/to/official/DTU \
  --output_dir output/scan24_geometry --dilation_radius 6 \
  --downsample_density 0.2 --max_sample_points 0 --fscore_thresholds 1.0 2.0
```

</details>

<details>
<summary><strong>Run tests</strong></summary>

Return to the training environment for these checks. The first four use small synthetic inputs.
The last check needs a GPU. It compares Python and CUDA SH gradients and checks the coverage gradient for faces with different opacities.

```bash
conda activate mesh-renderer
python -m tests.test_pipeline
python -m tests.test_remap
python -m tests.test_mesh_compress
python -m tests.test_frustum
python -m tests.test_sh
```

</details>

<details>
<summary><strong>Code layout</strong></summary>

| Path | Purpose |
| --- | --- |
| `train_phase1_gof.py`, `utils/phase1_gof_mesh.py` | Fit GOF and extract the initial mesh. |
| `train_phase2.py`, `renderers/phase2.py` | Optimize mesh geometry and appearance and call the differentiable renderer. |
| `submodules/diff-mesh-blending/` | PyTorch bindings and CUDA kernels for the SPIRE forward and backward passes. |
| `arguments/`, `scene/` | Training defaults, camera loaders, and mesh state. |
| `render.py`, `metrics.py`, `utils/` | Render saved checkpoints, compare images, and evaluate exported meshes. |
| `examples/`, `tests/` | Run the standalone example and check the pipeline. |

</details>

## License

Independent, original SPIRE code by Junseo Koo is available under the [MIT License](LICENSE.md).
[MeshSplatting](assets/LICENSE_MS.md) and [Gaussian Splatting](assets/LICENSE_GS.md) terms still apply to the code they cover.
Commercial use of Gaussian Splatting code and its derivatives requires prior explicit permission.

<details>
<summary><strong>Sources and licenses</strong></summary>

Local modifications include coverage-based mesh rendering, its gradients,
mesh initialization/export, dataset loaders and build/evaluation integration.

| Component | Source | License files in this package |
|---|---|---|
| MeshSplatting-derived code | https://github.com/meshsplatting/mesh-splatting | [Apache 2.0](assets/LICENSE_MS.md), [Gaussian Splatting](assets/LICENSE_GS.md) and rasterizer license files |
| Gaussian Opacity Fields training, Gaussian model, mesh extraction and rasterizer | https://github.com/autonomousvision/gaussian-opacity-fields | `submodules/diff-gaussian-rasterization/LICENSE.md` |
| Gaussian-splatting nearest neighbors | https://github.com/graphdeco-inria/gaussian-splatting | `submodules/simple-knn/LICENSE.md` |
| Restricted Delaunay | bundled MeshSplatting dependency | `submodules/effrdel/LICENSE` |
| Tetra-NeRF triangulation | https://github.com/jkulhanek/tetra-nerf | `submodules/tetra-triangulation/LICENSE` |
| GLM headers | https://github.com/g-truc/glm | each rasterizer's `third_party/glm/copying.txt` |

`utils/tetmesh.py` retains the NVIDIA Kaolin Apache-2.0 notice.
The DTU distance evaluator follows https://github.com/jzhangbs/DTUeval-python.
LPIPS uses the pretrained weights from https://github.com/richzhang/PerceptualSimilarity.

</details>
