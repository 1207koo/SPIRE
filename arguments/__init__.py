#
#  shared ModelParams / PipelineParams + helpers.
# Each train script imports its own OptimizationParams from a sibling module:
#   train_phase1_triangle.py  → arguments.phase1_triangle
#   train_phase1_gof.py       → arguments.phase1_gof
#   train_phase2.py           → arguments.phase2
#
# ModelParams here is the union of SPIRE's original fields and GOF-side fields
# (kernel_size, ray_jitter, ...). Phase 1 triangle ignores the GOF-only fields;
# phase 1 GOF and phase 2 reuse them as needed. PipelineParams is similarly
# unioned (SPIRE's depth_ratio + GOF's compute_view2gaussian_python).
#

from argparse import ArgumentParser, Namespace
import ast
import sys
import os


class GroupParams:
    pass


class ParamGroup:
    def __init__(self, parser: ArgumentParser, name: str, fill_none=False):
        group = parser.add_argument_group(name)
        for key, value in vars(self).items():
            shorthand = False
            if key.startswith("_"):
                shorthand = True
                key = key[1:]
            t = type(value)
            value = value if not fill_none else None
            if shorthand:
                if t == bool:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, action="store_true")
                else:
                    group.add_argument("--" + key, ("-" + key[0:1]), default=value, type=t)
            else:
                if t == bool:
                    group.add_argument("--" + key, default=value, action="store_true")
                else:
                    group.add_argument("--" + key, default=value, type=t)

    def extract(self, args):
        group = GroupParams()
        for arg in vars(args).items():
            if arg[0] in vars(self) or ("_" + arg[0]) in vars(self):
                setattr(group, arg[0], arg[1])
        return group


class ModelParams(ParamGroup):
    """Dataset + scene loading. Shared across all train scripts.

    Fields below the divider are GOF-side additions; they default to harmless
    values so the triangle phase 1 path is unaffected.
    """
    def __init__(self, parser, sentinel=False):
        # SPIRE original fields
        self.sh_degree = 3
        self._source_path = ""
        self._model_path = ""
        self._images = "images"
        self._resolution = -1
        self._white_background = False
        self.data_device = "cuda"
        self.eval = False

        # ---- GOF-side additions ----
        self._kernel_size = 0.0                  # Mip-Splatting low-pass kernel
        self.ray_jitter = False
        self.resample_gt_image = False
        self.load_allres = False
        self.train_scale = 0.0   # 0 = off (use load_allres). >0 (1/2/4/8) = single-scale train + multi-scale test.
        self.sample_more_highres = False
        self.use_decoupled_appearance = False

        super().__init__(parser, "Loading Parameters", sentinel)

    def extract(self, args):
        g = super().extract(args)
        g.source_path = os.path.abspath(g.source_path)
        return g


class PipelineParams(ParamGroup):
    """Renderer pipeline flags. Shared across all train scripts."""
    def __init__(self, parser):
        # SPIRE original
        self.convert_SHs_python = False
        self.compute_cov3D_python = False
        self.depth_ratio = 1.0
        self.debug = False
        # GOF-side
        self.compute_view2gaussian_python = False
        super().__init__(parser, "Pipeline Parameters")


def parse_saved_args(text):
    """Read the legacy Namespace format without executing configuration code."""
    node = ast.parse(text, mode="eval").body
    if (not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name)
            or node.func.id != "Namespace" or node.args
            or any(keyword.arg is None for keyword in node.keywords)):
        raise ValueError("Expected a Namespace of literal configuration values")
    return Namespace(**{keyword.arg: ast.literal_eval(keyword.value)
                        for keyword in node.keywords})


def get_combined_args(parser: ArgumentParser):
    cmdlne_string = sys.argv[1:]
    cfgfile_string = "Namespace()"
    args_cmdline = parser.parse_args(cmdlne_string)

    try:
        cfgfilepath = os.path.join(args_cmdline.model_path, "cfg_args")
        print("Looking for config file in", cfgfilepath)
        with open(cfgfilepath) as cfg_file:
            print("Config file found: {}".format(cfgfilepath))
            cfgfile_string = cfg_file.read()
    except TypeError:
        print("Config file not found at")
        pass
    args_cfgfile = parse_saved_args(cfgfile_string)

    merged_dict = vars(args_cfgfile).copy()
    for k, v in vars(args_cmdline).items():
        if v is not None:
            merged_dict[k] = v
    return Namespace(**merged_dict)
