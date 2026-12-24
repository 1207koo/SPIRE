#!/usr/bin/env bash
# Build the native extensions in the active Python environment.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
BUILD_JOBS=${MAX_JOBS:-8}
export MAX_JOBS="$BUILD_JOBS"
python - <<'CHECK'
import os, sys, torch
in_conda = os.environ.get("CONDA_PREFIX") == sys.prefix and os.environ.get("CONDA_DEFAULT_ENV") != "base"
if not in_conda and sys.prefix == sys.base_prefix:
    raise SystemExit("Activate a dedicated conda environment or virtualenv first.")
if not torch.cuda.is_available():
    raise SystemExit("A CUDA GPU is required to build and validate the extensions.")
print("Build GPU:", torch.cuda.get_device_name())
print("CUDA architecture targets:", os.environ.get("TORCH_CUDA_ARCH_LIST", "visible GPU (automatic)"))
CHECK
command -v nvcc >/dev/null || { echo "nvcc is missing from PATH" >&2; exit 1; }

build_pip() {
    local source_dir="$REPO_ROOT/submodules/$1"
    echo "Building $1"
    # Discard compiled outputs from another Python environment or GPU target.
    python - "$source_dir" <<'CLEAN'
import pathlib, shutil, sys
build = pathlib.Path(sys.argv[1]) / "build"
if build.is_symlink():
    raise SystemExit(f"Expected a generated build directory, found a symlink: {build}")
if build.exists():
    shutil.rmtree(build)
CLEAN
    python -m pip install "$source_dir" --no-build-isolation --no-deps --no-cache-dir
}

build_pip simple-knn
build_pip effrdel
build_pip diff-triangle-mesh-rasterization
build_pip diff-gaussian-rasterization

TETRA_ROOT="$REPO_ROOT/submodules/tetra-triangulation"
TORCH_CMAKE=$(python -c 'import torch; print(torch.utils.cmake_prefix_path)')
PYBIND_CMAKE=$(python -m pybind11 --cmakedir)
CUDA_ROOT=$(dirname "$(dirname "$(command -v nvcc)")")
export CPATH="$CUDA_ROOT/include:$CUDA_ROOT/targets/x86_64-linux/include:${CPATH:-}"
cmake -S "$TETRA_ROOT" -B "$TETRA_ROOT/build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" \
    -DCMAKE_PREFIX_PATH="$TORCH_CMAKE;$PYBIND_CMAKE;${CONDA_PREFIX:-}" \
    -DPython_EXECUTABLE="$(command -v python)"
cmake --build "$TETRA_ROOT/build" --parallel "$BUILD_JOBS"
python -m pip install "$TETRA_ROOT" --no-build-isolation --no-deps
python - "$TETRA_ROOT" <<'INSTALL'
import importlib.util, pathlib, shutil, sys
source = pathlib.Path(sys.argv[1]) / "build" / "tetranerf" / "utils" / "extension"
libraries = list(source.glob("tetranerf_cpp_extension*.so"))
if len(libraries) != 1:
    raise SystemExit(f"Expected one triangulation extension, found {len(libraries)}")
package = importlib.util.find_spec("tetranerf")
target = pathlib.Path(next(iter(package.submodule_search_locations))) / "utils" / "extension"
shutil.copy2(libraries[0], target / libraries[0].name)
INSTALL
build_pip diff-mesh-blending
python - <<'CHECK'
import diff_mesh_blending, diff_triangle_rasterization, diff_gaussian_rasterization
import simple_knn._C, rdel
from tetranerf.utils.extension import cpp
print("All native extensions imported successfully.")
CHECK
