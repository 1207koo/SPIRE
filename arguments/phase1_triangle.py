#
#  phase 1 triangle (MeshSplatting) optimization params.
# Used only by train_phase1_triangle.py.
#
# Phase 1 here means: triangle soup (sigma renderer) iter 0 → iteration_mesh-1,
# then Restricted Delaunay at iteration_mesh, save post-Delaunay checkpoint.
# train_phase2.py (separate, source-agnostic) consumes the resulting checkpoint.
#
# LR scheduler: queried with phase 1 iter (0..iteration_mesh-1) but
# position_lr_max_steps=30000 keeps the LR profile consistent with what a
# 30k-step single-phase run would produce at iter 12000. Phase 2 does NOT
# inherit this — phase 2 has its own scheduler (see arguments/phase2.py).
#

from arguments import ParamGroup


class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        # ===== iteration / phase boundary =====
        self.iterations = 30_000                      # global iter count for LR query
        self.iteration_mesh = 12000                   # phase1 ends at this iter (Delaunay runs once)

        # ===== loss =====
        self.lambda_dssim = 0.2
        self.random_background = False

        # ===== LR scheduler shape =====
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000

        # ===== opacity ramp (phase1 only here) =====
        self.start_opacity_floor = 5000
        self.final_opacity_iter = 24000
        self.prune_triangles_threshold = 0.235

        # ===== mono-depth loss =====
        self.depth_lambda_init = 0.01
        self.depth_lambda_final = 0.001

        # ===== per-phase LR =====
        self.phase1_feature_lr = 0.0016               # f_dc LR; f_rest = phase1_feature_lr/20
        self.phase1_weight_lr = 0.03                  # vertex_weight (opacity) LR
        self.phase1_lr_triangles_points_init = 0.0015 # vertices LR

        # ===== triangle init / regularization =====
        self.set_weight = 0.28
        self.set_sigma = 1.0
        self.lambda_weight = 1.9e-06                  # opacity reg; zeroed after start_opacity_floor

        # ===== densification =====
        self.densification_interval = 500
        self.densify_from_iter = 500
        self.densify_until_iter = 10000
        self.add_percentage = 1.23
        self.max_points = 4000000
        self.splitt_large_triangles = 100

        # ===== triangle pruning =====
        self.prune_size = 1400
        self.start_pruning = 4000
        self.size_probs_zero = 7.5e-05
        self.size_probs_zero_image_space = 0.0

        super().__init__(parser, "Optimization Parameters (phase1 triangle)")


def update_indoor(params):
    """Indoor-scene overrides (phase1 triangle only)."""
    params.add_percentage = 1.27
    params.densify_from_iter = 1000
    params.densify_until_iter = 10000
    params.phase1_feature_lr = 0.004
    params.phase1_weight_lr = 0.05
    params.size_probs_zero = 0.0
    params.splitt_large_triangles = 500
    params.start_pruning = 3000
    params.lambda_weight = 0.0
    params.prune_size = 1300
    params.depth_lambda_init = 0.0
    params.depth_lambda_final = 0.0
    params.iteration_mesh = 12000
    return params
