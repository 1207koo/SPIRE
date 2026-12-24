"""Fit GOF and initialize a mesh by marching tetrahedra or DTU TSDF fusion."""

import os
import sys
import uuid
import torch
import numpy as np
import random
from random import randint
from argparse import ArgumentParser, Namespace
from tqdm import tqdm

from utils.loss_utils import l1_loss, ssim
from utils.general_utils import safe_state
from utils.image_utils import psnr
from utils.camera_manifest import CameraManifest
from utils.depth_utils import depth_to_normal
from utils.phase1_gof_mesh import save_phase1_gof_mesh_checkpoint
from utils.dtu_eval_report import get_dtu_eval_config, report_dtu_mesh_metrics
from renderers.phase1_gof import render, integrate
from scene.phase1_gof import Scene
from scene.gaussian_model import GaussianModel
from arguments import ModelParams, PipelineParams
from arguments.phase1_gof import OptimizationParams

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False


def L1_loss_appearance(image, gt_image, gaussians, view_idx, return_transformed_image=False):
    appearance_embedding = gaussians.get_apperance_embedding(view_idx)
    origH, origW = image.shape[1:]
    H = origH // 32 * 32
    W = origW // 32 * 32
    left = origW // 2 - W // 2
    top = origH // 2 - H // 2
    crop_image = image[:, top:top + H, left:left + W]
    crop_gt_image = gt_image[:, top:top + H, left:left + W]
    crop_image_down = torch.nn.functional.interpolate(crop_image[None], size=(H // 32, W // 32), mode="bilinear", align_corners=True)[0]
    crop_image_down = torch.cat([crop_image_down, appearance_embedding[None].repeat(H // 32, W // 32, 1).permute(2, 0, 1)], dim=0)[None]
    mapping_image = gaussians.appearance_network(crop_image_down)
    transformed_image = mapping_image * crop_image
    if not return_transformed_image:
        return l1_loss(transformed_image, crop_gt_image)
    transformed_image = torch.nn.functional.interpolate(transformed_image, size=(origH, origW), mode="bilinear", align_corners=True)[0]
    return transformed_image


@torch.no_grad()
def save_test_renders(model_path, iteration, views, gaussians, pipe, background, kernel_size):
    """Render all `views` with the GOF rasterizer and save renders + GT as PNG.

    Output layout matches GOF render.py / SPIRE conventions:
      {model_path}/test/ours_{iteration}/renders/{idx:05d}.png
      {model_path}/test/ours_{iteration}/gt/{idx:05d}.png
    """
    import torchvision
    render_dir = os.path.join(model_path, "test", f"ours_{iteration}", "renders")
    gt_dir = os.path.join(model_path, "test", f"ours_{iteration}", "gt")
    os.makedirs(render_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)
    for idx, view in enumerate(tqdm(views, desc=f"[ITER {iteration}] Rendering test views")):
        rendering = render(view, gaussians, pipe, background, kernel_size=kernel_size)["render"][:3]
        torchvision.utils.save_image(torch.clamp(rendering, 0.0, 1.0),
                                     os.path.join(render_dir, f"{idx:05d}.png"))
        gt = view.original_image[:3, :, :].to("cuda")
        torchvision.utils.save_image(torch.clamp(gt, 0.0, 1.0),
                                     os.path.join(gt_dir, f"{idx:05d}.png"))
    print(f"[ITER {iteration}] Saved {len(views)} test renders to {os.path.dirname(render_dir)}")

@torch.no_grad()
def evaluate_phase1_views(tb_writer, iteration, scene, renderFunc, renderArgs, loss_fn):
    torch.cuda.empty_cache()
    validation_configs = ({'name': 'test', 'cameras': scene.getTestCameras()},
                          {'name': 'train', 'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})
    for config in validation_configs:
        if config['cameras'] and len(config['cameras']) > 0:
            l1_test = 0.0
            psnr_test = 0.0
            for viewpoint in config['cameras']:
                rendering = renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"]
                image = torch.clamp(rendering[:3, :, :], 0.0, 1.0)
                gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                l1_test += loss_fn(image, gt_image).mean().double()
                psnr_test += psnr(image, gt_image).mean().double()
            psnr_test /= len(config['cameras'])
            l1_test /= len(config['cameras'])
            print(f"\n[ITER {iteration}] Evaluating {config['name']}: L1 {l1_test} PSNR {psnr_test}")
            if tb_writer:
                tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)
    if tb_writer:
        tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
    torch.cuda.empty_cache()


def training_phase1_gof(dataset, opt, pipe, testing_iterations, saving_iterations, scene_name,
                        filter_mesh=False, mesh_eval_iterations=(), mesh_extraction_mode="auto",
                        dtu_eval=True, dtu_eval_max_sample_points=0,
                        dtu_eval_downsample_density=0.2,
                        dtu_eval_fscore_thresholds=(1.0, 2.0),
                        extract_only=False, phase1_source=None,
                        target_mesh_vertices=None, tetra_point_cap=None,
                        view_adaptive_tetra=True, mesh_vertex_ratio=1.15,
                        view_count_pow=1.0, proj_area_pow=0.5):
    if extract_only:
        if not phase1_source or not dataset.model_path:
            raise ValueError("--extract_only requires --phase1_source and a separate --model_path")
        src = os.path.realpath(phase1_source)
        dst = os.path.realpath(dataset.model_path)
        relative = os.path.join("point_cloud", f"iteration_{opt.iterations}", "point_cloud.ply")
        ply_path = os.path.join(src, relative)
        if not os.path.isfile(ply_path):
            raise FileNotFoundError(ply_path)
        target = os.path.join(dst, relative)
        if os.path.commonpath([src, dst]) == src or (
                os.path.exists(target) and os.path.samefile(target, ply_path)):
            raise ValueError("Extract into a separate output directory outside --phase1_source")
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians)
    camera_manifest = CameraManifest(scene, dataset.model_path)

    if extract_only:
        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        print(f"[extract_only] loading trained Gaussians from {ply_path} (skipping training)")
        gaussians.load_ply(ply_path)  # restores xyz/opacity/scale/rot/SH/filter_3D; no 3D-filter recompute
        save_phase1_gof_mesh_checkpoint(
            dataset, scene, gaussians, pipe, background, opt.iterations, render, integrate,
            scene_name=scene_name, extraction_mode=mesh_extraction_mode, filter_mesh=filter_mesh,
            target_mesh_vertices=target_mesh_vertices, tetra_point_cap=tetra_point_cap,
            view_adaptive_tetra=view_adaptive_tetra, mesh_vertex_ratio=mesh_vertex_ratio,
            view_count_pow=view_count_pow, proj_area_pow=proj_area_pow)
        torch.cuda.empty_cache()
        print("Phase 1 GOF extract-only complete.")
        return

    gaussians.training_setup(opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    trainCameras = scene.getTrainCameras().copy()
    testCameras = scene.getTestCameras().copy()
    for idx, camera in enumerate(scene.getTrainCameras() + scene.getTestCameras()):
        camera.idx = idx

    highresolution_index = []
    for index, camera in enumerate(trainCameras):
        if camera.image_width >= 800:
            highresolution_index.append(index)

    gaussians.compute_3D_filter(cameras=trainCameras)

    mesh_eval_iterations = set(mesh_eval_iterations or [])
    dtu_eval_config = get_dtu_eval_config(dataset.source_path) if dtu_eval else None
    if dtu_eval_config is not None:
        print(
            f"[DTU eval] enabled for scan{dtu_eval_config.scan_id}: "
            f"instance_dir={dtu_eval_config.instance_dir}, "
            f"dataset_dir={dtu_eval_config.dataset_dir}"
        )
        mesh_eval_iterations.update(testing_iterations)
    if 0 in saving_iterations and 0 not in mesh_eval_iterations:
        print(f"\n[ITER 0] Saving Gaussians")
        scene.save(0)
    if 0 in testing_iterations:
        evaluate_phase1_views(tb_writer, 0, scene, render,
                              (pipe, background, dataset.kernel_size), l1_loss)
    if 0 in mesh_eval_iterations:
        mesh_path, _ = save_phase1_gof_mesh_checkpoint(
            dataset, scene, gaussians, pipe, background, 0, render, integrate,
            scene_name=scene_name, extraction_mode=mesh_extraction_mode, filter_mesh=filter_mesh,
            target_mesh_vertices=target_mesh_vertices, tetra_point_cap=tetra_point_cap,
            view_adaptive_tetra=view_adaptive_tetra, mesh_vertex_ratio=mesh_vertex_ratio,
            view_count_pow=view_count_pow, proj_area_pow=proj_area_pow,
        )
        save_test_renders(dataset.model_path, 0, scene.getTestCameras(),
                          gaussians, pipe, background, dataset.kernel_size)
        report_dtu_mesh_metrics(
            dtu_eval_config, dataset.model_path, 0, mesh_path, tb_writer,
            max_sample_points=dtu_eval_max_sample_points,
            downsample_density=dtu_eval_downsample_density,
            fscore_thresholds=dtu_eval_fscore_thresholds,
        )

    viewpoint_stack = None
    ema_loss_for_log = 0.0
    progress_bar = tqdm(range(0, opt.iterations), desc="Phase 1 GOF training")
    for iteration in range(1, opt.iterations + 1):
        iter_start.record()
        gaussians.update_learning_rate(iteration)
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        viewpoint_cam = viewpoint_stack.pop(randint(0, len(viewpoint_stack) - 1))

        if random.random() < 0.3 and dataset.sample_more_highres:
            viewpoint_cam = trainCameras[highresolution_index[randint(0, len(highresolution_index) - 1)]]

        camera_manifest.record(viewpoint_cam)
        render_pkg = render(viewpoint_cam, gaussians, pipe, background, kernel_size=dataset.kernel_size)
        rendering = render_pkg["render"]
        viewspace_point_tensor = render_pkg["viewspace_points"]
        visibility_filter = render_pkg["visibility_filter"]
        radii = render_pkg["radii"]

        image = rendering[:3, :, :]
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        if dataset.use_decoupled_appearance:
            Ll1 = L1_loss_appearance(image, gt_image, gaussians, viewpoint_cam.idx)
        rgb_loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim(image, gt_image))

        distortion_map = rendering[8, :, :]
        distortion_loss = distortion_map.mean()

        depth = rendering[6, :, :]
        depth_normal, _ = depth_to_normal(viewpoint_cam, depth[None, ...])
        depth_normal = depth_normal.permute(2, 0, 1)

        render_normal = rendering[3:6, :, :]
        render_normal = torch.nn.functional.normalize(render_normal, p=2, dim=0)
        c2w = (viewpoint_cam.world_view_transform.T).inverse()
        normal2 = c2w[:3, :3] @ render_normal.reshape(3, -1)
        render_normal_world = normal2.reshape(3, *render_normal.shape[1:])
        normal_error = 1 - (render_normal_world * depth_normal).sum(dim=0)
        depth_normal_loss = normal_error.mean()

        lambda_distortion = opt.lambda_distortion if iteration >= opt.distortion_from_iter else 0.0
        lambda_depth_normal = opt.lambda_depth_normal if iteration >= opt.depth_normal_from_iter else 0.0
        loss = rgb_loss + depth_normal_loss * lambda_depth_normal + distortion_loss * lambda_distortion
        loss.backward()
        iter_end.record()

        with torch.no_grad():
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if iteration % 10 == 0:
                progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.7f}"})
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            training_report(tb_writer, iteration, Ll1, loss, l1_loss,
                            iter_start.elapsed_time(iter_end), testing_iterations, scene, render,
                            (pipe, background, dataset.kernel_size))
            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)
            if iteration in mesh_eval_iterations:
                mesh_path, _ = save_phase1_gof_mesh_checkpoint(
                    dataset, scene, gaussians, pipe, background, iteration, render, integrate,
                    scene_name=scene_name, extraction_mode=mesh_extraction_mode, filter_mesh=filter_mesh,
                    target_mesh_vertices=target_mesh_vertices, tetra_point_cap=tetra_point_cap,
                    view_adaptive_tetra=view_adaptive_tetra, mesh_vertex_ratio=mesh_vertex_ratio,
                    view_count_pow=view_count_pow, proj_area_pow=proj_area_pow,
                )
                save_test_renders(dataset.model_path, iteration, scene.getTestCameras(),
                                  gaussians, pipe, background, dataset.kernel_size)
                report_dtu_mesh_metrics(
                    dtu_eval_config, dataset.model_path, iteration, mesh_path, tb_writer,
                    max_sample_points=dtu_eval_max_sample_points,
                    downsample_density=dtu_eval_downsample_density,
                    fscore_thresholds=dtu_eval_fscore_thresholds,
                )

            if iteration < opt.densify_until_iter:
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)
                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.05, scene.cameras_extent, size_threshold)
                    gaussians.compute_3D_filter(cameras=trainCameras)
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()
            if iteration % 100 == 0 and iteration > opt.densify_until_iter:
                if iteration < opt.iterations - 100:
                    gaussians.compute_3D_filter(cameras=trainCameras)

            if iteration < opt.iterations:
                gaussians.optimizer.step()
                gaussians.optimizer.zero_grad(set_to_none=True)

    if opt.iterations not in mesh_eval_iterations:
        mesh_path, _ = save_phase1_gof_mesh_checkpoint(
            dataset, scene, gaussians, pipe, background, opt.iterations, render, integrate,
            scene_name=scene_name, extraction_mode=mesh_extraction_mode, filter_mesh=filter_mesh,
            target_mesh_vertices=target_mesh_vertices, tetra_point_cap=tetra_point_cap,
            view_adaptive_tetra=view_adaptive_tetra, mesh_vertex_ratio=mesh_vertex_ratio,
            view_count_pow=view_count_pow, proj_area_pow=proj_area_pow,
        )
        save_test_renders(dataset.model_path, opt.iterations, scene.getTestCameras(),
                          gaussians, pipe, background, dataset.kernel_size)
        report_dtu_mesh_metrics(
            dtu_eval_config, dataset.model_path, opt.iterations, mesh_path, tb_writer,
            max_sample_points=dtu_eval_max_sample_points,
            downsample_density=dtu_eval_downsample_density,
            fscore_thresholds=dtu_eval_fscore_thresholds,
        )

    camera_manifest.save()
    print("Phase 1 GOF training + mesh extraction complete.")


def prepare_output_and_logger(args):
    if not args.model_path:
        if os.getenv('OAR_JOB_ID'):
            unique_str = os.getenv('OAR_JOB_ID')
        else:
            unique_str = str(uuid.uuid4())
        args.model_path = os.path.join("./output/", unique_str[0:10])
    print(f"Output folder: {args.model_path}")
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    else:
        print("Tensorboard not available: not logging progress")
    return tb_writer


def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, testing_iterations, scene, renderFunc, renderArgs):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)
        tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = ({'name': 'test', 'cameras': scene.getTestCameras()},
                              {'name': 'train', 'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]})
        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    rendering = renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"]
                    image = torch.clamp(rendering[:3, :, :], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                print(f"\n[ITER {iteration}] Evaluating {config['name']}: L1 {l1_test} PSNR {psnr_test}")
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)
        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = ArgumentParser(description="Phase 1 training (GOF + TSDF mesh extraction)")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--scene_name", default="Garden", type=str)
    parser.add_argument("--filter_mesh", action="store_true",
                        help="Apply distance<=scale filter to TSDF mesh (matches GOF "
                             "extract_mesh.py --filter_mesh option). Default False.")
    parser.add_argument("--mesh_eval_iterations", nargs="+", type=int, default=[],
                        help="Extract and save phase1 mesh checkpoints/test renders at these iterations.")
    parser.add_argument("--mesh_extraction_mode", choices=["auto", "generic", "dtu_tsdf"], default="auto",
                        help="Mesh extraction policy. auto uses GOF DTU TSDF for DTU scans and generic GOF extraction otherwise.")
    parser.add_argument("--skip_dtu_eval", action="store_true",
                        help="Disable automatic DTU CD/F-score reports when official DTU GT is detected.")
    parser.add_argument("--dtu_eval_max_sample_points", type=int, default=0)
    parser.add_argument("--dtu_eval_downsample_density", type=float, default=0.2)
    parser.add_argument("--dtu_eval_fscore_thresholds", nargs="+", type=float, default=[1.0, 2.0])
    # extract-only (reuse trained Gaussians) + adaptive mesh thinning
    parser.add_argument("--extract_only", action="store_true",
                        help="Extract a mesh from --phase1_source into a separate output directory.")
    parser.add_argument("--phase1_source", type=str, help="Read-only GOF checkpoint directory.")
    parser.add_argument("--target_mesh_vertices", type=int, default=None,
                        help="cap final mesh vertices near this value "
                             "(tetra-point budget = target / --mesh_vertex_ratio).")
    parser.add_argument("--tetra_point_cap", type=int, default=None,
                        help="cap tetra input points directly (overrides --target_mesh_vertices).")
    parser.add_argument("--mesh_vertex_ratio", type=float, default=1.15,
                        help="Assumed mesh_V / tetra_point ratio for target->budget conversion.")
    parser.add_argument("--no_view_adaptive_tetra", dest="view_adaptive_tetra", action="store_false", default=True,
                        help="Disable view-aware importance (opacity-only thinning).")
    parser.add_argument("--view_count_pow", type=float, default=1.0)
    parser.add_argument("--proj_area_pow", type=float, default=0.5)
    args = parser.parse_args(sys.argv[1:])
    if args.iterations not in args.save_iterations:
        args.save_iterations.append(args.iterations)

    print("Optimizing " + args.model_path)
    safe_state(args.quiet)

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.set_device(torch.device("cuda:0"))

    training_phase1_gof(lp.extract(args), op.extract(args), pp.extract(args),
                        args.test_iterations, args.save_iterations, args.scene_name,
                        filter_mesh=args.filter_mesh,
                        mesh_eval_iterations=args.mesh_eval_iterations,
                        mesh_extraction_mode=args.mesh_extraction_mode,
                        dtu_eval=not args.skip_dtu_eval,
                        dtu_eval_max_sample_points=args.dtu_eval_max_sample_points,
                        dtu_eval_downsample_density=args.dtu_eval_downsample_density,
                        dtu_eval_fscore_thresholds=args.dtu_eval_fscore_thresholds,
                        extract_only=args.extract_only, phase1_source=args.phase1_source,
                        target_mesh_vertices=args.target_mesh_vertices,
                        tetra_point_cap=args.tetra_point_cap,
                        view_adaptive_tetra=args.view_adaptive_tetra,
                        mesh_vertex_ratio=args.mesh_vertex_ratio,
                        view_count_pow=args.view_count_pow, proj_area_pow=args.proj_area_pow)
