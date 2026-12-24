#
# The original code is under the following copyright:
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE_GS.md file.
#
# For inquiries contact george.drettakis@inria.fr
#
# The modifications of the code are under the following copyright:
# Copyright (C) 2025, University of Liege
# TELIM research group, http://www.telecom.ulg.ac.be/
# All rights reserved.
# The modifications are under the LICENSE.md file.
#
# For inquiries contact jan.held@uliege.be
#

import torch
from scene.phase2 import Scene
import os
from tqdm import tqdm
from os import makedirs
from renderers.phase2 import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from scene import TriangleModel
from utils.view_images import save_depth_view_image, save_normal_view_image


def render_set(model_path, name, iteration, views, triangles, pipeline, background, override_color=None, tag="ours"):
    render_path = os.path.join(model_path, name, "{}_{}".format(tag, iteration), "renders")
    gts_path = os.path.join(model_path, name, "{}_{}".format(tag, iteration), "gt")
    normal_path = os.path.join(model_path, name, "{}_{}".format(tag, iteration), "normals")
    depth_path = os.path.join(model_path, name, "{}_{}".format(tag, iteration), "depths")

    makedirs(render_path, exist_ok=True)
    makedirs(gts_path, exist_ok=True)
    makedirs(depth_path, exist_ok=True)
    makedirs(normal_path, exist_ok=True)

    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        pkg = render(view, triangles, pipeline, background, override_color=override_color)
        rendering = pkg["render"]
        gt = view.original_image[0:3, :, :]
        torchvision.utils.save_image(rendering, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
        torchvision.utils.save_image(gt, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))
        save_normal_view_image(pkg["rend_normal"], pkg["rend_alpha"], view, background,
                               os.path.join(normal_path, f"{idx:05d}.png"))
        save_depth_view_image(pkg["surf_depth"], pkg["rend_alpha"], background,
                              os.path.join(depth_path, f"{idx:05d}.png"))


def render_sets(dataset : ModelParams, iteration : int, pipeline : PipelineParams, skip_train : bool, skip_test : bool, dc_only : bool = False, scaling : int = 1):
    with torch.no_grad():
        triangles = TriangleModel(dataset.sh_degree)
        triangles.scaling = scaling
        scene = Scene(args=dataset,
                  triangles=triangles,
                  init_opacity=None,
                  set_sigma=None,
                  load_iteration=iteration,
                  shuffle=False)

        bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

        if dc_only:
            # DC-only: force SH evaluator in the rasterizer to use only degree 0.
            # Goes through the normal SH-eval path (no override_color), so
            # vertex_depth is properly computed and face depth-sort is correct.
            triangles.active_sh_degree = 0
            print("Using DC-only (SH degree 0) colors — forced active_sh_degree=0")

        render_tag = "dc" if dc_only else "ours"

        if not skip_train:
            render_set(dataset.model_path, "train", scene.loaded_iter, scene.getTrainCameras(), triangles, pipeline, background, tag=render_tag)

        if not skip_test:
            render_set(dataset.model_path, "test", scene.loaded_iter, scene.getTestCameras(), triangles, pipeline, background, tag=render_tag)

if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Testing script parameters")
    model = ModelParams(parser, sentinel=True)
    pipeline = PipelineParams(parser)
    parser.add_argument("--sub_pixel_denom_thresh", type=float, default=None)
    parser.add_argument("--iteration", default=-1, type=int)
    parser.add_argument("--skip_train", action="store_true")
    parser.add_argument("--skip_test", action="store_true")
    parser.add_argument("--dc_only", action="store_true", help="Render with DC (SH degree 0) colors only, no view-dependent terms")
    parser.add_argument("--scaling", type=int, default=1, help="Render-time SSAA factor (1 = native, 2 = 2x per-axis = 4x rays).")
    parser.add_argument("--quiet", action="store_true")
    args = get_combined_args(parser)
    print("Rendering " + args.model_path)

    # Initialize system state (RNG)
    safe_state(args.quiet)

    args_pipeline = pipeline.extract(args)
    args_pipeline.sub_pixel_denom_thresh = getattr(args, "sub_pixel_denom_thresh", 1e-2)
    render_sets(model.extract(args), args.iteration, args_pipeline, args.skip_train, args.skip_test, dc_only=args.dc_only, scaling=args.scaling)
