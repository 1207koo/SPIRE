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
# Adapted for SPIRE mesh optimization.

import os
# Reduce fragmentation when training large meshes.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import sys
import uuid
import torch
import torchvision
import random
import numpy as np
from random import randint
from argparse import ArgumentParser, Namespace
from tqdm import tqdm

from utils.loss_utils import l1_loss, ssim, vertex_depth_loss_hr
from utils.general_utils import safe_state, get_expon_lr_func
from utils.view_images import save_depth_view_image, save_normal_view_image
from utils.image_utils import psnr
from utils.camera_manifest import CameraManifest
from utils.mesh_compress import compress_triangle_model
from utils.edge_pairs import compute_edge_face_pairs, compute_face_normals_and_areas
from utils.dtu_eval_report import get_dtu_eval_config, report_dtu_mesh_metrics
from renderers.phase2 import render as render_phase2
from scene.phase2 import Scene
from scene import TriangleModel
from arguments import ModelParams, PipelineParams
from arguments.phase2 import OptimizationParams, update_indoor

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


@torch.no_grad()
def save_phase2_test_renders(model_path, iteration, views, triangles, pipe, background):
    render_dir = os.path.join(model_path, "test", f"ours_{iteration}", "renders")
    gt_dir = os.path.join(model_path, "test", f"ours_{iteration}", "gt")
    normal_dir = os.path.join(model_path, "test", f"ours_{iteration}", "normals")
    depth_dir = os.path.join(model_path, "test", f"ours_{iteration}", "depths")
    os.makedirs(render_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)
    os.makedirs(normal_dir, exist_ok=True)
    os.makedirs(depth_dir, exist_ok=True)
    for idx, view in enumerate(tqdm(views, desc=f"[ITER {iteration}] Rendering test views")):
        render_pkg = render_phase2(view, triangles, pipe, background)
        rendering = render_pkg["render"][:3]
        torchvision.utils.save_image(torch.clamp(rendering, 0.0, 1.0),
                                     os.path.join(render_dir, f"{idx:05d}.png"))
        gt = view.original_image[:3, :, :].to("cuda")
        torchvision.utils.save_image(torch.clamp(gt, 0.0, 1.0),
                                     os.path.join(gt_dir, f"{idx:05d}.png"))
        save_normal_view_image(render_pkg["rend_normal"], render_pkg["rend_alpha"],
                               view, background,
                               os.path.join(normal_dir, f"{idx:05d}.png"))
        save_depth_view_image(render_pkg["surf_depth"], render_pkg["rend_alpha"], background,
                              os.path.join(depth_dir, f"{idx:05d}.png"))
    print(f"[ITER {iteration}] Saved {len(views)} test renders to {os.path.dirname(render_dir)}")


def training_phase2(dataset, opt, pipe, testing_iterations, saving_iterations, scene_name,
                    phase1_model_path, phase1_iteration, mesh_save_iterations=(),
                    phase1_force_opaque=True,
                    compress_mesh=False, compress_dist=0.5, compress_color=1.0,
                    compress_normal_cos=0.99, compress_iters=30,
                    compress_max_incident_ratio=2.0,
                    compress_min_face_normal_dot=0.0, dtu_eval=True,
                    dtu_eval_max_sample_points=0,
                    dtu_eval_downsample_density=0.2,
                    dtu_eval_fscore_thresholds=(1.0, 2.0)):
    phase1_ckpt_dir = os.path.join(phase1_model_path, "point_cloud", f"iteration_{phase1_iteration}")
    if not os.path.isfile(os.path.join(phase1_ckpt_dir, "point_cloud_state_dict.pt")):
        raise FileNotFoundError(f"Initial mesh checkpoint not found at {phase1_ckpt_dir}")
    if os.path.realpath(phase1_model_path) == os.path.realpath(dataset.model_path):
        raise ValueError("Use a separate --model_path to preserve the initial checkpoint")
    dataset.sub_pixel_denom_thresh = opt.sub_pixel_denom_thresh
    pipe.sub_pixel_denom_thresh = opt.sub_pixel_denom_thresh
    tb_writer = prepare_output_and_logger(dataset)

    triangles = TriangleModel(dataset.sh_degree)
    scene = Scene(dataset, triangles, init_opacity=0.5, set_sigma=1.0, load_iteration=None)
    camera_manifest = CameraManifest(scene, dataset.model_path)
    dtu_eval_config = get_dtu_eval_config(dataset.source_path) if dtu_eval else None
    if dtu_eval_config is not None:
        print(
            f"[DTU eval] enabled for scan{dtu_eval_config.scan_id}: "
            f"instance_dir={dtu_eval_config.instance_dir}, "
            f"dataset_dir={dtu_eval_config.dataset_dir}"
        )

    print(f"[Phase 2] Loading phase1 checkpoint from {phase1_ckpt_dir}")
    triangles.load_parameters(phase1_ckpt_dir)

    if phase1_force_opaque:
        with torch.no_grad():
            triangles.vertex_weight.fill_(1.0)
        triangles._set_identity_opacity()
        print("[Phase 2] Forced phase1 vertex opacity to 1.0 (opaque mesh)")

    if compress_mesh:
        print(f"[Phase 2] Compressing mesh (dist<{compress_dist}, color<{compress_color}, "
              f"normal_cos>={compress_normal_cos}, max_incident_ratio={compress_max_incident_ratio}, "
              f"min_face_normal_dot={compress_min_face_normal_dot}, max_iters={compress_iters})")
        compress_triangle_model(
            triangles, dist_thresh=compress_dist, color_thresh=compress_color,
            normal_cos_thresh=compress_normal_cos, max_iters=compress_iters, verbose=True,
            max_incident_ratio=compress_max_incident_ratio,
            min_face_normal_dot=compress_min_face_normal_dot)
        # Release cached compression buffers before allocating renderer buffers.
        torch.cuda.empty_cache()

    face_area_l2_den = None
    if opt.lambda_face_area_l2 > 0:
        with torch.no_grad():
            _, initial_areas_f = compute_face_normals_and_areas(
                triangles.get_vertices.detach(), triangles.get_triangle_indices)
            if opt.face_area_l2_normalization == "constant":
                if opt.face_area_l2_scale <= 0:
                    raise ValueError(
                        "face_area_l2_scale must be > 0 when "
                        "face_area_l2_normalization == 'constant'."
                    )
                face_area_l2_den = torch.tensor(
                    opt.face_area_l2_scale,
                    device=initial_areas_f.device,
                    dtype=initial_areas_f.dtype,
                )
            elif opt.face_area_l2_normalization == "initial_mean":
                face_area_l2_den = initial_areas_f.mean().clamp_min(1e-12)
            elif opt.face_area_l2_normalization == "initial_rms":
                face_area_l2_den = torch.sqrt((initial_areas_f ** 2).mean()).clamp_min(1e-12)
            else:
                raise ValueError(
                    "Unsupported face_area_l2_normalization: "
                    f"{opt.face_area_l2_normalization}"
                )
            if opt.face_area_l2_mode != "preserve":
                del initial_areas_f

    triangles.training_setup(opt, opt.phase2_feature_lr, 0.0, opt.phase2_lr_triangles_points_init)

    pair_active = (opt.lambda_pair_normal > 0) or (opt.lambda_pair_area > 0)
    if pair_active:
        edge_pairs = compute_edge_face_pairs(triangles.get_triangle_indices)
        print(f"[Phase 2] edge-pair regularization: {edge_pairs.shape[0]} pairs "
              f"(lambda_pair_normal={opt.lambda_pair_normal}, "
              f"lambda_pair_area={opt.lambda_pair_area}, "
              f"start_pair_iter={opt.start_pair_iter})")
    else:
        edge_pairs = None

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    viewpoint_stack = scene.getTrainCameras().copy()

    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(0, opt.iterations), desc="Phase 2 training")

    depth_l1_weight = get_expon_lr_func(opt.depth_lambda_init, opt.depth_lambda_final, max_steps=opt.iterations)

    if 0 in mesh_save_iterations or (dtu_eval_config is not None and 0 in testing_iterations):
        print("\n[ITER 0] Initial mesh + test renders (no training yet)")
        scene.save_mesh(0, cull_dtu_masks=True)
        save_phase2_test_renders(dataset.model_path, 0, scene.getTestCameras(),
                                 triangles, pipe, background)
        report_dtu_mesh_metrics(
            dtu_eval_config, dataset.model_path, 0,
            os.path.join(dataset.model_path, "point_cloud", "iteration_0", "mesh.ply"),
            tb_writer,
            max_sample_points=dtu_eval_max_sample_points,
            downsample_density=dtu_eval_downsample_density,
            fscore_thresholds=dtu_eval_fscore_thresholds,
        )

    for iteration in range(1, opt.iterations + 1):
        iter_start.record()
        triangles.update_learning_rate(iteration)

        if iteration % 1000 == 0:
            triangles.oneupSHdegree()

        bg = torch.rand((3), device="cuda") if opt.random_background else background

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        camera_manifest.record(viewpoint_cam)
        render_pkg = render_phase2(viewpoint_cam, triangles, pipe, bg,
                                   sub_pixel_denom_thresh=opt.sub_pixel_denom_thresh)
        image = render_pkg["render"]

        gt_image = viewpoint_cam.original_image.cuda()

        pixel_loss = l1_loss(image, gt_image)

        if FUSED_SSIM_AVAILABLE:
            ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        else:
            ssim_value = ssim(image, gt_image)

        loss_image = (1.0 - opt.lambda_dssim) * pixel_loss + opt.lambda_dssim * (1.0 - ssim_value)
        loss = loss_image

        lambda_vertex = opt.lambda_vertex if iteration > opt.start_vertex_opt else 0
        if lambda_vertex > 0:
            depth_down = render_pkg["surf_depth"]
            vertex_depth_out = render_pkg["vertex_depth_out"]
            image_2D = render_pkg["image_2D"]
            vertex_rendered = render_pkg["vertex_rendered"]
            Lvertex_depth_pure = vertex_depth_loss_hr(
                vertex_depth_out,
                image_2D,
                vertex_rendered,
                depth_down,
                max_diff_threshold=opt.max_diff_threshold,
            )
            loss = loss + lambda_vertex * Lvertex_depth_pure

        if depth_l1_weight(iteration) > 0 and getattr(viewpoint_cam, "invdepthmap", None) is not None:
            invDepth = 1.0 / (render_pkg["expected_depth"] + 1e-6)
            mono_invdepth = viewpoint_cam.invdepthmap.cuda()
            depth_mask = viewpoint_cam.depth_mask.cuda()
            Ll1depth_pure = torch.abs((invDepth - mono_invdepth) * depth_mask).mean()
            loss = loss + depth_l1_weight(iteration) * Ll1depth_pure

        L_pair_normal = None
        L_pair_area = None
        L_face_area_l2 = None
        areas_f = None
        normals_f = None

        lambda_pair_normal = opt.lambda_pair_normal if iteration > opt.start_pair_iter else 0
        lambda_pair_area = opt.lambda_pair_area if iteration > opt.start_pair_iter else 0
        lambda_face_area_l2 = opt.lambda_face_area_l2 if iteration > opt.start_face_area_l2_iter else 0
        need_face_geometry = (
            lambda_face_area_l2 > 0
            or (edge_pairs is not None and (lambda_pair_normal > 0 or lambda_pair_area > 0))
        )
        if need_face_geometry:
            normals_f, areas_f = compute_face_normals_and_areas(
                triangles.get_vertices, triangles.get_triangle_indices)

        if edge_pairs is not None and (lambda_pair_normal > 0 or lambda_pair_area > 0):
            f0 = edge_pairs[:, 0]
            f1 = edge_pairs[:, 1]
            dot_pair = (normals_f[f0] * normals_f[f1]).sum(dim=1)
            if lambda_pair_normal > 0:
                L_pair_normal = (1.0 - dot_pair).mean()
                loss = loss + lambda_pair_normal * L_pair_normal
            if lambda_pair_area > 0:
                a_mean = areas_f.mean().detach().clamp_min(1e-12)
                a_n = areas_f / a_mean
                L_pair_area = ((a_n[f0] - a_n[f1]) ** 2).mean()
                loss = loss + lambda_pair_area * L_pair_area

        if lambda_face_area_l2 > 0:
            if opt.face_area_l2_mode == "preserve":
                # Penalize log-area changes relative to the initial mesh.
                log_ratio = torch.log(areas_f.clamp_min(1e-20)) - torch.log(initial_areas_f.clamp_min(1e-20))
                d = opt.face_area_preserve_huber_delta
                abs_lr = log_ratio.abs()
                area_terms = torch.where(abs_lr <= d, 0.5 * log_ratio ** 2, d * (abs_lr - 0.5 * d))
                if opt.face_area_preserve_floor_frac > 0:
                    floor = opt.face_area_preserve_floor_frac * initial_areas_f.mean()
                    area_terms = area_terms * (initial_areas_f >= floor).to(area_terms.dtype)
            else:
                area_terms = (areas_f / face_area_l2_den) ** 2
            if opt.face_area_l2_visible_only:
                face_rendered = render_pkg.get("face_rendered")
                if face_rendered is None:
                    raise RuntimeError(
                        "face_area_l2_visible_only=True requires renderer to expose "
                        "'face_rendered'; got None."
                    )
                visible_mask = face_rendered > 0
                num_visible = int(visible_mask.sum().item())
                if num_visible > 0:
                    L_face_area_l2 = area_terms[visible_mask].mean()
                    loss = loss + lambda_face_area_l2 * L_face_area_l2
                else:
                    L_face_area_l2 = area_terms.detach().new_zeros(())
            else:
                L_face_area_l2 = area_terms.mean()
                loss = loss + lambda_face_area_l2 * L_face_area_l2

        loss.backward()
        iter_end.record()

        with torch.no_grad():
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if tb_writer and (iteration == 1 or iteration % 100 == 0):
                if L_face_area_l2 is not None:
                    tb_writer.add_scalar('train_loss_patches/L_face_area_l2',
                                         L_face_area_l2.item(), iteration)
                    tb_writer.add_scalar('train_loss_patches/weighted_face_area_l2',
                                         (lambda_face_area_l2 * L_face_area_l2).item(), iteration)
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.5f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            training_report(tb_writer, scene_name, iteration, pixel_loss, loss, l1_loss,
                            iter_start.elapsed_time(iter_end), testing_iterations, scene,
                            render_phase2, (pipe, background))

            dtu_eval_this_iter = dtu_eval_config is not None and iteration in testing_iterations
            mesh_path = os.path.join(scene.model_path, "point_cloud", f"iteration_{iteration}", "mesh.ply")

            if iteration in saving_iterations or iteration == opt.iterations:
                print(f"\n[ITER {iteration}] Saving checkpoint + mesh...")
                scene.save(iteration)
                scene.save_mesh(iteration, cull_dtu_masks=True)
            elif iteration in mesh_save_iterations or dtu_eval_this_iter:
                print(f"\n[ITER {iteration}] Mesh snapshot - saving...")
                scene.save_mesh(iteration, cull_dtu_masks=True)
            if dtu_eval_this_iter:
                report_dtu_mesh_metrics(
                    dtu_eval_config, dataset.model_path, iteration, mesh_path, tb_writer,
                    max_sample_points=dtu_eval_max_sample_points,
                    downsample_density=dtu_eval_downsample_density,
                    fscore_thresholds=dtu_eval_fscore_thresholds,
                )

            if iteration < opt.iterations:
                triangles.optimizer.step()
                triangles.optimizer.zero_grad(set_to_none=True)

    camera_manifest.save()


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
                    normals_path = os.path.join(scene.model_path, config['name'], "ours_{}".format(iteration), "normals")
                    depths_path = os.path.join(scene.model_path, config['name'], "ours_{}".format(iteration), "depths")
                    os.makedirs(render_path, exist_ok=True)
                    os.makedirs(gts_path, exist_ok=True)
                    os.makedirs(normals_path, exist_ok=True)
                    os.makedirs(depths_path, exist_ok=True)

                pixel_loss_test = 0.0
                psnr_test = 0.0
                ssim_test = 0.0
                total_time = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    start_event = torch.cuda.Event(enable_timing=True)
                    end_event = torch.cuda.Event(enable_timing=True)
                    start_event.record()
                    render_pkg = renderFunc(viewpoint, scene.triangles, *renderArgs)
                    image = torch.clamp(render_pkg["render"], 0.0, 1.0)
                    end_event.record()
                    torch.cuda.synchronize()
                    runtime = start_event.elapsed_time(end_event)
                    total_time += runtime

                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if save_images:
                        torchvision.utils.save_image(image, os.path.join(render_path, '{0:05d}'.format(idx) + ".png"))
                        torchvision.utils.save_image(gt_image, os.path.join(gts_path, '{0:05d}'.format(idx) + ".png"))
                        save_normal_view_image(render_pkg["rend_normal"], render_pkg["rend_alpha"],
                                               viewpoint, renderArgs[1],
                                               os.path.join(normals_path, '{0:05d}'.format(idx) + ".png"))
                        save_depth_view_image(render_pkg["surf_depth"], render_pkg["rend_alpha"], renderArgs[1],
                                              os.path.join(depths_path, '{0:05d}'.format(idx) + ".png"))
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
    parser = ArgumentParser(description="Phase 2 training (post-phase1 mesh + coverage renderer)")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    _DEFAULT_ITERS = [0, 1_000, 3_000, 5_000, 7_000, 10_000, 15_000]
    parser.add_argument("--test_iterations", nargs="+", type=int, default=_DEFAULT_ITERS)
    parser.add_argument("--save_iterations", nargs="+", type=int, default=_DEFAULT_ITERS)
    parser.add_argument("--mesh_save_iterations", nargs="+", type=int, default=_DEFAULT_ITERS)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--scene_name", default="Garden", type=str)
    parser.add_argument("--indoor", action="store_true", default=False)
    parser.add_argument("--phase1_model_path", type=str, required=True)
    parser.add_argument("--phase1_iteration", type=int, default=30000)
    parser.add_argument(
        "--no_phase1_force_opaque",
        dest="phase1_force_opaque",
        action="store_false",
        default=True,
        help="Preserve loaded phase1 vertex opacity instead of forcing it to 1.0. "
             "By default, phase2 training starts from an opaque mesh.",
    )
    parser.add_argument("--compress_mesh", dest="compress_mesh", action="store_true", default=False,
                        help="Compress the initial mesh by collapsing edges before training.")
    parser.add_argument("--compress_dist", type=float, default=0.5)
    parser.add_argument("--compress_color", type=float, default=1.0)
    parser.add_argument("--compress_normal_cos", type=float, default=0.99)
    parser.add_argument("--compress_iters", type=int, default=30)
    parser.add_argument("--compress_max_incident_ratio", type=float, default=2.0)
    parser.add_argument("--compress_min_face_normal_dot", type=float, default=0.0)
    parser.add_argument("--skip_dtu_eval", action="store_true",
                        help="Disable automatic DTU CD/F-score reports when official DTU GT is detected.")
    parser.add_argument("--dtu_eval_max_sample_points", type=int, default=0)
    parser.add_argument("--dtu_eval_downsample_density", type=float, default=0.2)
    parser.add_argument("--dtu_eval_fscore_thresholds", nargs="+", type=float, default=[1.0, 2.0])
    parser.add_argument("--seed", type=int, default=None)

    args = parser.parse_args(sys.argv[1:])


    print("Optimizing " + args.model_path)
    safe_state(args.quiet)

    seed = 0 if args.seed is None else args.seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    lps = lp.extract(args)
    lps.camera_seed = 7 if args.seed is None else args.seed
    if args.face_area_l2_mode not in ("shrink", "preserve"):
        parser.error("--face_area_l2_mode must be shrink or preserve")
    ops = op.extract(args)
    pps = pp.extract(args)

    if args.indoor:
        ops = update_indoor(ops)

    training_phase2(lps, ops, pps, args.test_iterations, args.save_iterations, args.scene_name,
                    args.phase1_model_path, args.phase1_iteration,
                    mesh_save_iterations=args.mesh_save_iterations,
                    phase1_force_opaque=args.phase1_force_opaque,
                    compress_mesh=args.compress_mesh,
                    compress_dist=args.compress_dist,
                    compress_color=args.compress_color,
                    compress_normal_cos=args.compress_normal_cos,
                    compress_iters=args.compress_iters,
                    compress_max_incident_ratio=args.compress_max_incident_ratio,
                    compress_min_face_normal_dot=args.compress_min_face_normal_dot,
                    dtu_eval=not args.skip_dtu_eval,
                    dtu_eval_max_sample_points=args.dtu_eval_max_sample_points,
                    dtu_eval_downsample_density=args.dtu_eval_downsample_density,
                    dtu_eval_fscore_thresholds=args.dtu_eval_fscore_thresholds)
    print("\nPhase 2 training complete.")
