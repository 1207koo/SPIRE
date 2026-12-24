"""Compute per-image and per-resolution PSNR for matching PNG directories."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image


def compute_psnr_dirs(renders_dir, gt_dir):
    renders_dir, gt_dir = Path(renders_dir), Path(gt_dir)
    files = sorted(path.name for path in renders_dir.glob("*.png"))
    targets = sorted(path.name for path in gt_dir.glob("*.png"))
    if not files or files != targets:
        raise ValueError("Render/GT PNG names and counts must match and be nonempty")
    groups = defaultdict(list)
    views = []
    for name in files:
        with Image.open(renders_dir / name) as image:
            pred = np.asarray(image.convert("RGB"), dtype=np.float64) / 255
        with Image.open(gt_dir / name) as image:
            target = np.asarray(image.convert("RGB"), dtype=np.float64) / 255
        if pred.shape != target.shape:
            raise ValueError(f"Image dimensions differ: {name}")
        mse = np.mean((pred - target) ** 2)
        psnr = float(-10 * np.log10(mse)) if mse else 100.0
        height, width = pred.shape[:2]
        groups[f"{width}x{height}"].append(psnr)
        views.append({"image": name, "psnr": psnr, "width": width, "height": height})
    return {"count": len(views), "psnr": float(np.mean([v["psnr"] for v in views])),
            "by_resolution": {size: {"count": len(values), "psnr": float(np.mean(values))}
                              for size, values in groups.items()}, "views": views}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("renders", type=Path)
    parser.add_argument("gt", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = compute_psnr_dirs(args.renders, args.gt)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "views"}, indent=2))


if __name__ == "__main__":
    main()
