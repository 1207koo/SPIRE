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
# Adapted for SPIRE triangle initialization.

import os
import sys
import uuid
import torch
import torchvision
from random import randint
from argparse import ArgumentParser, Namespace
from tqdm import tqdm

from utils.loss_utils import l1_loss, ssim
from utils.general_utils import safe_state, get_expon_lr_func
from utils.image_utils import psnr
from utils.dtu_eval_report import get_dtu_eval_config, report_dtu_mesh_metrics
from renderers.phase1_triangle import render as render_phase1
from scene.phase1_triangle import Scene
from scene import TriangleModel
from arguments import ModelParams, PipelineParams
from arguments.phase1_triangle import OptimizationParams, update_indoor

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
    print("Using fused SSIM for faster training.")
except Exception:
    FUSED_SSIM_AVAILABLE = False


def training_phase1(dataset, opt, pipe, testing_iterations, saving_iterations, scene_name,
                    dtu_eval=True, dtu_eval_max_sample_points=0,
                    dtu_eval_downsample_density=0.2,
                    dtu_eval_fscore_thresholds=(1.0, 2.0)):
    tb_writer = prepare_output_and_logger(dataset)

    triangles = TriangleModel(dataset.sh_degree)
    scene = Scene(dataset, triangles, opt.set_weight, opt.set_sigma, load_iteration=None)
    dtu_eval_config = get_dtu_eval_config(dataset.source_path) if dtu_eval else None
    if dtu_eval_config is not None:
        print(
            f"[DTU eval] enabled for scan{dtu_eval_config.scan_id}: "
            f"instance_dir={dtu_eval_config.instance_dir}, "
            f"dataset_dir={dtu_eval_config.dataset_dir}"
        )

    triangles.training_setup(opt, opt.phase1_feature_lr, opt.phase1_weight_lr, opt.phase1_lr_triangles_points_init)
    triangles.add_percentage = opt.add_percentage

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = scene.getTrainCameras().copy()

    ema_loss_for_log = 0.0
    phase1_last_iter = opt.iteration_mesh - 1
    progress_bar = tqdm(range(0, phase1_last_iter), desc="Phase 1 training")

    init_opacity = 0.1
    final_opacity = 0.9999
    total_iters_opacity = opt.final_opacity_iter

    prune_triangles = opt.prune_triangles_threshold
    prune_size = opt.prune_size
    splitt_large_triangles = opt.splitt_large_triangles
    triangles.size_probs_zero = opt.size_probs_zero
    triangles.size_probs_zero_image_space = opt.size_probs_zero_image_space

    depth_l1_weight = get_expon_lr_func(opt.depth_lambda_init, opt.depth_lambda_final, max_steps=opt.iterations)

    number_of_training_views = len(viewpoint_stack)

    for iteration in range(1, phase1_last_iter + 1):
        iter_start.record()
        triangles.update_learning_rate(iteration)

        if iteration % 1000 == 0:
            triangles.oneupSHdegree()

        bg = torch.rand((3), device="cuda") if opt.random_background else background

        if not viewpoint_stack or len(scene.getTrainCameras()) + iteration == opt.iterations:
            viewpoint_stack = scene.getTrainCameras().copy()
            if len(scene.getTrainCameras()) + iteration == opt.iterations:
                triangles.importance_score = torch.zeros((triangles._triangle_indices.shape[0]), dtype=torch.float, device="cuda")
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        render_pkg = render_phase1(viewpoint_cam, triangles, pipe, bg)
        image = render_pkg["render"]

        gt_image = viewpoint_cam.original_image.cuda()
        pixel_loss = l1_loss(image, gt_image)

        image_size = render_pkg["scaling"].detach()
        mask = image_size > triangles.image_size
        triangles.image_size[mask] = image_size[mask]

        importance_score = render_pkg["max_blending"].detach()
        mask = importance_score > triangles.importance_score
        triangles.importance_score[mask] = importance_score[mask]

        pixel_count = render_pkg["triangle_was_rendered"].detach()
        mask = pixel_count > triangles.pixel_count
        triangles.pixel_count[mask] = pixel_count[mask]

        if FUSED_SSIM_AVAILABLE:
            ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        else:
            ssim_value = ssim(image, gt_image)

        loss_image = (1.0 - opt.lambda_dssim) * pixel_loss + opt.lambda_dssim * (1.0 - ssim_value)
        loss = loss_image

        # Opacity regularization (phase 1, disabled after start_opacity_floor)
        lambda_weight = opt.lambda_weight if iteration < opt.start_opacity_floor else 0
        if lambda_weight > 0:
            mask_out = triangles.vertices.shape[0]
            vertex_weights = triangles.get_vertex_weight[:mask_out][triangles._triangle_indices]
            Lweight_pure = vertex_weights.mean()
            loss = loss + lambda_weight * Lweight_pure

        # Depth loss (shared, active if depth maps exist)
        if depth_l1_weight(iteration) > 0 and getattr(viewpoint_cam, "invdepthmap", None) is not None:
            invDepth = 1.0 / (render_pkg["expected_depth"] + 1e-6)
            mono_invdepth = viewpoint_cam.invdepthmap.cuda()
            depth_mask = viewpoint_cam.depth_mask.cuda()
            Ll1depth_pure = torch.abs((invDepth - mono_invdepth) * depth_mask).mean()
            loss = loss + depth_l1_weight(iteration) * Ll1depth_pure

        loss.backward()
        iter_end.record()

        with torch.no_grad():
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.5f}"})
                progress_bar.update(10)
            if iteration == phase1_last_iter:
                progress_bar.close()

            training_report(tb_writer, scene_name, iteration, pixel_loss, loss, l1_loss,
                            iter_start.elapsed_time(iter_end), testing_iterations, scene,
                            render_phase1, (pipe, background))

            dtu_eval_this_iter = dtu_eval_config is not None and iteration in testing_iterations
            mesh_path = os.path.join(scene.model_path, "point_cloud", f"iteration_{iteration}", "mesh.ply")

            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving checkpoint + mesh...")
                scene.save(iteration)
                scene.save_mesh(iteration)
            elif dtu_eval_this_iter:
                print(f"\n[ITER {iteration}] Mesh snapshot for DTU eval - saving...")
                scene.save_mesh(iteration)
            if dtu_eval_this_iter:
                report_dtu_mesh_metrics(
                    dtu_eval_config, dataset.model_path, iteration, mesh_path, tb_writer,
                    max_sample_points=dtu_eval_max_sample_points,
                    downsample_density=dtu_eval_downsample_density,
                    fscore_thresholds=dtu_eval_fscore_thresholds,
                )

            # Phase 1 pruning + densification + opacity ramp (every 500 iters)
            if iteration % 500 == 0:
                min_weights = triangles.opacity_activation(
                    triangles.vertex_weight[triangles._triangle_indices]
                ).min(dim=1).values

                mask_opacity = (min_weights <= prune_triangles).squeeze()
                mask_importance = (triangles.importance_score <= prune_triangles).squeeze()
                mask_size = (triangles.image_size > prune_size).squeeze()

                delete_mask = mask_opacity | mask_size
                if number_of_training_views < 500:
                    delete_mask = delete_mask | mask_importance

                keep_mask = ~delete_mask

                if iteration > opt.start_pruning:
                    triangles.prune_triangles(keep_mask)

                device = triangles.vertices.device
                used_vertex_mask = torch.zeros(triangles.vertices.shape[0], dtype=torch.bool, device=device)
                if triangles._triangle_indices.numel() > 0:
                    used_vertex_mask[triangles._triangle_indices.flatten()] = True

                weight_mask = (triangles.get_vertex_weight.squeeze() >= prune_triangles)
                mask_out = triangles.vertices.shape[0]
                vertex_mask = weight_mask[:mask_out] | used_vertex_mask
                triangles._prune_vertices(vertex_mask)

                needs_densification = (iteration < opt.densify_until_iter and
                                       iteration % opt.densification_interval == 0 and
                                       iteration > opt.densify_from_iter)
                if needs_densification:
                    triangles.add_new_gs(iteration, cap_max=opt.max_points, splitt_large_triangles=splitt_large_triangles)

                if iteration > opt.start_opacity_floor:
                    start_iter = opt.start_opacity_floor
                    end_iter = total_iters_opacity
                    a = min(1.0, max(0.0, (iteration - start_iter) / max(1, end_iter - start_iter)))
                    current_opacity = init_opacity + (final_opacity - init_opacity) * a
                    current_opacity = min(current_opacity, final_opacity)
                    triangles.update_min_weight(current_opacity)
                    prune_triangles += 0.01

            triangles.optimizer.step()
            triangles.optimizer.zero_grad(set_to_none=True)

    # Phase 1 end: run Delaunay once, save post-Delaunay checkpoint.
    print(f"\n[Phase 1 end] Running Restricted Delaunay at iteration {opt.iteration_mesh}...")
    triangles.run_restricted_delaunay()

    print(f"[Phase 1 end] Saving checkpoint at iteration {opt.iteration_mesh}...")
    scene.save(opt.iteration_mesh)
    scene.save_mesh(opt.iteration_mesh)
    report_dtu_mesh_metrics(
        dtu_eval_config, dataset.model_path, opt.iteration_mesh,
        os.path.join(scene.model_path, "point_cloud", f"iteration_{opt.iteration_mesh}", "mesh.ply"),
        tb_writer,
        max_sample_points=dtu_eval_max_sample_points,
        downsample_density=dtu_eval_downsample_density,
        fscore_thresholds=dtu_eval_fscore_thresholds,
    )



def prepare_output_and_logger(args):
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str = os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])

    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


def training_report(tb_writer, scene_name, iteration, pixel_loss, loss, loss_fn, elapsed,
                    testing_iterations, scene: Scene, renderFunc, renderArgs):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/pixel_loss', pixel_loss.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    save_images = iteration in testing_iterations
    if iteration % 1000 == 0 or save_images:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras': scene.getTestCameras()},
                              {'name': 'train', 'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                if save_images:
                    render_path = os.path.join(scene.model_path, config['name'], "ours_{}".format(iteration), "renders")
                    gts_path = os.path.join(scene.model_path, config['name'], "ours_{}".format(iteration), "gt")
                    os.makedirs(render_path, exist_ok=True)
                    os.makedirs(gts_path, exist_ok=True)

                pixel_loss_test = 0.0
                psnr_test = 0.0
                ssim_test = 0.0
                total_time = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                    start_event.record()
                    image = torch.clamp(renderFunc(viewpoint, scene.triangles, *renderArgs)["render"], 0.0, 1.0)
                    end_event.record()
                    torch.cuda.synchronize()
                    runtime = start_event.elapsed_time(end_event)
                    total_time += runtime

                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if save_images:
                        torchvision.utils.save_image(image, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
                        torchvision.utils.save_image(gt_image, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))
                    pixel_loss_test += loss_fn(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                    ssim_test += ssim(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                pixel_loss_test /= len(config['cameras'])
                ssim_test /= len(config['cameras'])
                total_time /= len(config['cameras'])
                fps = 1000.0 / total_time
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {} SSIM {} FPS {}".format(iteration, config['name'], pixel_loss_test, psnr_test, ssim_test, fps))

                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', pixel_loss_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = ArgumentParser(description="Phase 1 training (triangle soup + Delaunay)")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--test_iterations", nargs="+", type=int,
                        default=[1_000, 3_000, 7_000, 11_500])
    parser.add_argument("--save_iterations", nargs="+", type=int,
                        default=[1_000, 3_000, 7_000, 11_500])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--scene_name", default="Garden", type=str)
    parser.add_argument("--indoor", action="store_true", default=False)
    parser.add_argument("--skip_dtu_eval", action="store_true",
                        help="Disable automatic DTU CD/F-score reports when official DTU GT is detected.")
    parser.add_argument("--dtu_eval_max_sample_points", type=int, default=0)
    parser.add_argument("--dtu_eval_downsample_density", type=float, default=0.2)
    parser.add_argument("--dtu_eval_fscore_thresholds", nargs="+", type=float, default=[1.0, 2.0])

    args = parser.parse_args(sys.argv[1:])

    print("Optimizing " + args.model_path)
    safe_state(args.quiet)

    lps = lp.extract(args)
    ops = op.extract(args)
    pps = pp.extract(args)

    if args.indoor:
        ops = update_indoor(ops)

    training_phase1(lps, ops, pps, args.test_iterations, args.save_iterations, args.scene_name,
                    dtu_eval=not args.skip_dtu_eval,
                    dtu_eval_max_sample_points=args.dtu_eval_max_sample_points,
                    dtu_eval_downsample_density=args.dtu_eval_downsample_density,
                    dtu_eval_fscore_thresholds=args.dtu_eval_fscore_thresholds)
    print("\nPhase 1 training complete.")
