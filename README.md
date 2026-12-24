<h1 align="center">
  SPIRE<br>
  A Differentiable Mesh Renderer for Closing the Export Gap<br>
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

**SPIRE is a differentiable renderer for fully opaque triangle meshes.**
It measures how much of each pixel a triangle covers. Even a small shift of an edge can change the pixel color and give a gradient for the vertex positions.
You can use the [PyTorch renderer](submodules/diff-mesh-blending/) on its own or learn a mesh from calibrated images and export it to Blender.

## Contents

1. [Set up the environment](#environment)
2. [Render one triangle without a dataset](#standalone-renderer)
3. [Install the full training pipeline](#installation)
4. [Train and export a mesh with GOF](#training)
5. [Render and evaluate the result](#native-and-vertex-color-rendering)
6. [Try triangle splats for initialization](#triangle-initialization)
7. [Use other datasets](#data-and-protocols) · [Blender](#blender-evaluation) · [DTU geometry](#dtu-geometry-evaluation)
8. [Run tests](#tests) · [Code layout](#code-layout) · [Licenses](#third-party-components)

## Environment

Run all commands from the repository root in the same shell.
Use Linux with an NVIDIA GPU, a compatible driver and a C++17 compiler.
The commands below use the Python, PyTorch and CUDA versions we tested.

```bash
conda create -n mesh-renderer python=3.11 -y
conda activate mesh-renderer
conda install -c nvidia/label/cuda-12.6.0 cuda=12.6.0 cuda-nvcc=12.6.20 -y
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install numpy==2.4.6 pillow==12.3.0 setuptools==80.10.2 wheel
```

**Choose one path.** For a quick demo, continue below. To reproduce the paper, skip to [Installation](#installation).
Both paths build CUDA code, so make sure the GPU is visible and `nvcc` is on your PATH.

## Standalone renderer

Render a triangle and compute gradients for its positions and colors. The example needs no dataset or checkpoint.

```bash
python -m pip install --no-build-isolation --no-deps ./submodules/diff-mesh-blending
python -m examples.render_triangle
```

Open **`output/triangle.png`**. You should see a colored triangle on a black background.
The terminal prints the image shape `(3, 128, 128)` and two nonzero gradient norms.

To use your own mesh, replace the vertices, faces and colors in [the example](examples/render_triangle.py).
Replace `image.mean()` with your loss. The [CUDA renderer guide](submodules/diff-mesh-blending/README.md) explains the tensor shapes and camera matrices.

## Installation

For full reconstruction, start with the [environment](#environment) above.
The repository includes all six native extensions. The build script compiles them and checks that Python can import each one.

```bash
conda install -c conda-forge cgal eigen -y
python -m pip install -r requirements.txt
MAX_JOBS=8 bash compile.sh
python -m pip install git+https://github.com/rahul-goel/fused-ssim/@a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38 --no-build-isolation
```

The last command installs fused SSIM for the paper's training setup. Without it, Phase 2 falls back to PyTorch.
We tested full scenes on 48 GB GPUs. Memory use depends on scene size and mesh extraction.

<details>
<summary>Building for more than one GPU type</summary>

The build targets the visible GPU by default. If you train on a different GPU architecture, rebuild for that GPU or list the target architectures.
For example, use `TORCH_CUDA_ARCH_LIST="8.6;8.9+PTX" MAX_JOBS=8 bash compile.sh` for A40, RTX A6000 and L40S.

</details>

## Training

**The paper uses [Gaussian Opacity Fields (GOF)](https://github.com/autonomousvision/gaussian-opacity-fields) to initialize the mesh.**
GOF estimates the coarse shape and connectivity. SPIRE then adjusts the vertex positions and appearance while keeping the faces connected in the same way.

### 1. Choose a scene

Download NeRF Synthetic and set `SCENE` to your Lego directory. It must contain `transforms_train.json`, `transforms_test.json` and the RGBA images they reference.
Use a writable copy if the loader needs to create a point-cloud cache.

```bash
export SCENE="/path/to/nerf_synthetic/lego"
```

### 2. Build the initial mesh

```bash
python -u train_phase1_gof.py \
  -s "$SCENE" -m output/lego_p1 \
  --eval --white_background --target_mesh_vertices 1000000 \
  --scene_name lego --skip_dtu_eval
```

To extract a different mesh without retraining GOF, repeat the command with
`--extract_only --phase1_source output/lego_p1` and change `-m` to a separate directory.
Set `--iterations` to the saved GOF iteration if it differs from 30,000.

### 3. Train SPIRE and export the mesh

Pass the initialization directory with `--phase1_model_path` and a separate output directory with `-m`. This example loads the GOF checkpoint at iteration 30,000.

```bash
python -u train_phase2.py \
  -s "$SCENE" -m output/lego_p2 \
  --phase1_model_path output/lego_p1 --phase1_iteration 30000 \
  --eval --white_background --scene_name lego \
  --iterations 15000 --test_iterations 15000 \
  --save_iterations 15000 --mesh_save_iterations 15000 --skip_dtu_eval
```

### 4. Open the result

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

## Native and vertex-color rendering

Compare the native renderer with view-dependent colors against the same renderer with DC colors only.
Run both render commands so the images use the same camera order.

```bash
python -u render.py -m output/lego_p2 --iteration 15000 --skip_train
python -u render.py -m output/lego_p2 --iteration 15000 --skip_train --dc_only
python -u metrics.py -m output/lego_p2
```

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

To measure quality after export, see [Blender evaluation](#blender-evaluation).

## Triangle initialization

**You can replace GOF with [MeshSplatting](https://github.com/meshsplatting/mesh-splatting) and keep the same SPIRE training step.**
This option fits triangle splats and connects them using restricted Delaunay triangulation.
Use the [full installation](#installation) and the same `SCENE` variable as above.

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
For evaluation, replace `output/lego_p2` with `output/lego_triangle_p2` in the [render commands](#native-and-vertex-color-rendering).

## Data and protocols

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

## Blender evaluation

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

## DTU geometry evaluation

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

## Tests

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

## Code layout

| Path | Purpose |
| --- | --- |
| `train_phase1_gof.py`, `utils/phase1_gof_mesh.py` | Fit GOF and extract the initial mesh. |
| `train_phase2.py`, `renderers/phase2.py` | Optimize mesh geometry and appearance and call the differentiable renderer. |
| `submodules/diff-mesh-blending/` | PyTorch bindings and CUDA kernels for the SPIRE forward and backward passes. |
| `arguments/`, `scene/` | Training defaults, camera loaders, and mesh state. |
| `render.py`, `metrics.py`, `utils/` | Render saved checkpoints, compare images, and evaluate exported meshes. |
| `examples/`, `tests/` | Run the standalone example and check the pipeline. |

## Third-party components

See [third-party notices](THIRD_PARTY.md) and the included license files.
Some components restrict use to research or non-commercial purposes.
