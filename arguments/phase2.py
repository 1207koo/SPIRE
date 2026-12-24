from arguments import ParamGroup


class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 15_000

        self.lambda_dssim = 0.2
        self.random_background = False

        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 15_000

        # Optional inverse-depth supervision; disabled by default.
        self.depth_lambda_init = 0.0
        self.depth_lambda_final = 0.0

        self.phase2_feature_lr = 0.0016
        self.phase2_lr_triangles_points_init = 0.00025

        # Adam epsilon for vertex positions.
        self.vertices_adam_eps = 1e-15

        # Edge-shared face pair regularization (normal + relative area).
        # Areas normalized by detached global mean → scale-invariant L2.
        self.lambda_pair_normal = 0.0   # optional neighboring-face normal penalty.
        self.lambda_pair_area = 0.0
        self.start_pair_iter = 0

        # Global face-area control — normalized by initial area by default.
        self.lambda_face_area_l2 = 3e-5
        self.start_face_area_l2_iter = 0
        self.face_area_l2_normalization = "initial_mean"  # constant | initial_mean | initial_rms
        self.face_area_l2_scale = 1.0  # constant denominator when normalization == "constant".
        # Restrict face-area L2 to faces with at least one rendered pixel in the current view.
        # Off would penalize unseen faces uniformly, collapsing geometry the camera does not cover.
        self.face_area_l2_visible_only = True
        # area mode. "shrink" (default) = (A/den)^2 drives area->0. "preserve" = Huber(log(A/A0))
        # vs cached phase1 per-face area A0. Active only when lambda_face_area_l2 > 0.
        self.face_area_l2_mode = "shrink"  # shrink | preserve
        self.face_area_preserve_huber_delta = 1.0   # Huber transition in log-area units
        self.face_area_preserve_floor_frac = 0.0    # ignore faces with A0 < frac*mean(A0)
        # Sub-pixel face cull threshold.
        # |cross(e01, e02)| < this → face culled from forward render. 0 disables the cull.
        self.sub_pixel_denom_thresh = 1e-2

        self.lambda_vertex = 0.00025
        self.max_diff_threshold = 0.5
        self.start_vertex_opt = 0

        super().__init__(parser, "Optimization Parameters (phase2)")
        parser.add_argument("--no_face_area_l2_visible_only", action="store_false",
                            dest="face_area_l2_visible_only")


def update_indoor(params):
    params.phase2_feature_lr = 0.004
    params.depth_lambda_init = 0.0
    params.depth_lambda_final = 0.0
    return params
