"""GOF training and mesh extraction settings."""

from arguments import ParamGroup


class OptimizationParams(ParamGroup):
    def __init__(self, parser):
        self.iterations = 30_000

        # Position LR
        self.position_lr_init = 0.00016
        self.position_lr_final = 0.0000016
        self.position_lr_delay_mult = 0.01
        self.position_lr_max_steps = 30_000

        # Feature / opacity / scaling / rotation LR
        self.feature_lr = 0.0025
        self.opacity_lr = 0.05
        self.scaling_lr = 0.005
        self.rotation_lr = 0.001

        # Decoupled appearance LR
        self.appearance_embeddings_lr = 0.001
        self.appearance_network_lr = 0.001

        # Densification
        self.percent_dense = 0.01
        self.densification_interval = 100
        self.opacity_reset_interval = 3000
        self.densify_from_iter = 500
        self.densify_until_iter = 15_000
        self.densify_grad_threshold = 0.0002

        # Loss weights
        self.lambda_dssim = 0.2
        self.lambda_distortion = 100
        self.lambda_depth_normal = 0.05
        self.distortion_from_iter = 15000
        self.depth_normal_from_iter = 15000

        super().__init__(parser, "Optimization Parameters (phase1 GOF)")
