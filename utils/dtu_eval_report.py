import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


@dataclass(frozen=True)
class DtuEvalConfig:
    scan_id: int
    instance_dir: str
    dataset_dir: str


def _mesh_project_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _dtu_eval_script() -> Path:
    return _mesh_project_root() / "utils" / "evaluate_dtu_mesh.py"


def _parse_scan_id(source_path: str) -> Optional[int]:
    match = re.search(r"(?:^|[_/-])(?:dtu_)?scan(\d+)(?:$|[_/-])", source_path)
    if match:
        return int(match.group(1))
    return None


def _has_dtu_gt(dataset_dir: Path, scan_id: int) -> bool:
    return (
        (dataset_dir / "ObsMask" / f"ObsMask{scan_id}_10.mat").is_file()
        and (dataset_dir / "ObsMask" / f"Plane{scan_id}.mat").is_file()
        and (dataset_dir / "Points" / "stl" / f"stl{scan_id:03d}_total.ply").is_file()
    )


def _has_dtu_instance(instance_dir: Path) -> bool:
    return (
        (instance_dir / "cameras.npz").is_file()
        and (instance_dir / "mask").is_dir()
        and ((instance_dir / "image").is_dir() or (instance_dir / "images").is_dir())
    )


def _candidate_dataset_dirs(source: Path) -> Iterable[Path]:
    for path in (source, *source.parents):
        yield path

    for parent in source.parents:
        if parent.name == "2dgs_preprocessed":
            yield parent.parent / "original" / "DTU"
        elif parent.name == "original":
            yield parent / "DTU"


def get_dtu_eval_config(source_path: str) -> Optional[DtuEvalConfig]:
    """Return DTU eval paths only when official GT and masks are present."""
    source = Path(source_path).expanduser().resolve()
    scan_id = _parse_scan_id(str(source))
    if scan_id is None:
        return None

    dataset_dir = None
    for candidate in _candidate_dataset_dirs(source):
        candidate = candidate.resolve()
        if _has_dtu_gt(candidate, scan_id):
            dataset_dir = candidate
            break
    if dataset_dir is None:
        return None

    instance_candidates = [
        source,
        dataset_dir / f"dtu_scan{scan_id}",
        dataset_dir / f"scan{scan_id}",
    ]
    instance_dir = None
    for candidate in instance_candidates:
        candidate = candidate.resolve()
        if _has_dtu_instance(candidate):
            instance_dir = candidate
            break
    if instance_dir is None:
        return None

    return DtuEvalConfig(
        scan_id=scan_id,
        instance_dir=str(instance_dir),
        dataset_dir=str(dataset_dir),
    )


def _threshold_label(threshold: float) -> str:
    value = float(threshold)
    if value.is_integer():
        return str(int(value))
    return str(value).replace(".", "_")


def _read_fscore(results: dict, threshold: float) -> dict:
    key = str(float(threshold))
    return results.get("fscore", {}).get(key, {})


def _empty_cuda_cache():
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


def report_dtu_mesh_metrics(
    config: Optional[DtuEvalConfig],
    model_path: str,
    iteration: int,
    mesh_path: str,
    tb_writer=None,
    max_sample_points: int = 0,
    downsample_density: float = 0.2,
    fscore_thresholds=(1.0, 2.0),
):
    if config is None:
        return None

    mesh_path = os.path.abspath(mesh_path)
    if not os.path.isfile(mesh_path):
        print(f"\n[ITER {iteration}] DTU mesh eval skipped: missing mesh {mesh_path}")
        return None

    eval_script = _dtu_eval_script()
    if not eval_script.is_file():
        print(f"\n[ITER {iteration}] DTU mesh eval skipped: missing {eval_script}")
        return None

    # model_path arrives as given on the command line, so a relative -m (for
    # example "output/<tag>") resolved against the eval subprocess' working
    # directory instead of the run directory and dropped results into the
    # project-level output/ tree. Anchor it the same way mesh_path is anchored.
    output_dir = os.path.join(os.path.abspath(model_path), "dtu_eval",
                              f"iteration_{iteration}")
    os.makedirs(output_dir, exist_ok=True)

    thresholds = [float(threshold) for threshold in fscore_thresholds]
    cmd = [
        sys.executable,
        "-u",
        str(eval_script),
        "--input_mesh",
        mesh_path,
        "--scan_id",
        str(config.scan_id),
        "--output_dir",
        output_dir,
        "--instance_dir",
        config.instance_dir,
        "--dataset_dir",
        config.dataset_dir,
        "--downsample_density",
        str(float(downsample_density)),
        "--max_sample_points",
        str(int(max_sample_points)),
        "--fscore_thresholds",
        *[str(threshold) for threshold in thresholds],
    ]

    print(f"\n[ITER {iteration}] Evaluating DTU mesh metrics: scan{config.scan_id}")
    _empty_cuda_cache()
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    result = subprocess.run(cmd, cwd=str(_mesh_project_root()), env=env, check=False)
    _empty_cuda_cache()
    if result.returncode != 0:
        print(f"[ITER {iteration}] DTU mesh eval failed with exit code {result.returncode}")
        return None

    result_json = os.path.join(output_dir, "results.json")
    if not os.path.isfile(result_json):
        print(f"[ITER {iteration}] DTU mesh eval failed: missing {result_json}")
        return None

    with open(result_json) as f:
        results = json.load(f)

    f1 = _read_fscore(results, 1.0)
    print(
        "[ITER {iteration}] DTU scan{scan}: CD {chamfer:.6f} "
        "accuracy_d2s {accuracy:.6f} completeness_s2d {completeness:.6f} "
        "F@1 {fscore:.6f} P@1 {precision:.6f} R@1 {recall:.6f}".format(
            iteration=iteration,
            scan=config.scan_id,
            chamfer=results.get("chamfer", float("nan")),
            accuracy=results.get("accuracy_mean_d2s", float("nan")),
            completeness=results.get("completeness_mean_s2d", float("nan")),
            fscore=f1.get("fscore", float("nan")),
            precision=f1.get("precision", float("nan")),
            recall=f1.get("recall", float("nan")),
        )
    )

    if tb_writer:
        tb_writer.add_scalar("dtu_mesh/chamfer", results["chamfer"], iteration)
        tb_writer.add_scalar("dtu_mesh/accuracy_d2s", results["accuracy_mean_d2s"], iteration)
        tb_writer.add_scalar("dtu_mesh/completeness_s2d", results["completeness_mean_s2d"], iteration)
        for threshold in thresholds:
            metric = _read_fscore(results, threshold)
            label = _threshold_label(threshold)
            tb_writer.add_scalar(f"dtu_mesh/fscore_{label}", metric.get("fscore", 0.0), iteration)
            tb_writer.add_scalar(f"dtu_mesh/precision_{label}", metric.get("precision", 0.0), iteration)
            tb_writer.add_scalar(f"dtu_mesh/recall_{label}", metric.get("recall", 0.0), iteration)

    return results
