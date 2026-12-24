"""Export dataset-order cameras for the Blender evaluation renderer."""
import argparse, json, os, sys
import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--source_path", required=True)
    ap.add_argument("-i", "--images", default="images")
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--white_background", action="store_true")
    ap.add_argument("--load_allres", action="store_true")
    ap.add_argument("-o", "--output", required=True)
    args = ap.parse_args()

    from scene.dataset_readers import sceneLoadTypeCallbacks
    sp = args.source_path
    if os.path.exists(os.path.join(sp, "metadata.json")):
        info = sceneLoadTypeCallbacks["Multi-scale"](sp, args.white_background, True, args.load_allres)
    elif os.path.exists(os.path.join(sp, "sparse")):
        if args.load_allres:
            # ms-mip360: use the SAME multi-scale loader as phase2 --load_allres
            # (readColmapMultiScale, scales 1/2/4/8, so cameras/split/per-scale
            # resolutions match training exactly). Each scale becomes its own
            # camera entry with the downsampled W/H.
            info = sceneLoadTypeCallbacks["ColmapMultiScale"](sp, args.images, True)
        else:
            info = sceneLoadTypeCallbacks["Colmap"](sp, args.images, True)
    elif os.path.exists(os.path.join(sp, "transforms_train.json")):
        info = sceneLoadTypeCallbacks["Blender"](sp, args.white_background, True)
    else:
        sys.exit("unknown scene type")

    cams = info.test_cameras if args.split == "test" else info.train_cameras
    out = []
    maxw = 0
    for c in cams:
        R = np.array(c.R, dtype=np.float64)
        T = np.array(c.T, dtype=np.float64)
        C2W = np.eye(4)
        C2W[:3, :3] = R
        C2W[:3, 3] = -R @ T
        C2W[:3, 1:3] *= -1  # COLMAP cam -> OpenGL/Blender cam
        # Render resolution = the LOADED image size (images_N folder), with 3DGS
        # loadCam's resolution=-1 rule (downscale to 1600px width if larger). The
        # CameraInfo.width is the COLMAP *intrinsic* width (full-res) and must NOT
        # be used. FovX is an angle -> resolution-independent, already correct.
        ow, oh = c.image.size
        if ow > 1600:
            down = ow / 1600.0
            W, H = int(ow / down), int(oh / down)
        else:
            W, H = int(ow), int(oh)
        out.append({"fp": c.image_path, "W": W, "H": H,
                    "fovx": float(c.FovX), "c2w": C2W.tolist(), "name": c.image_name})
        maxw = max(maxw, W)

    with open(args.output, "w") as f:
        json.dump(out, f)
    print(f"exported {len(out)} {args.split} cameras -> {args.output} | max width={maxw}")
    if maxw > 1600:
        print(f"WARNING: max width {maxw} > 1600 -> render.py loadCam auto-downscales to 1600px, "
              f"but blender renders at {maxw}px (mismatch). Use a smaller -i (e.g. images_4).")


if __name__ == "__main__":
    main()
