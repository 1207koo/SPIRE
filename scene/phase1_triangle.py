#
# Scene for phase 1 triangle (TriangleModel + sigma renderer).
#
# Phase 1 triangle and phase 2 share the same Scene loader (TriangleModel
# based, dataset readers identical). This module re-exports the phase 2 Scene
# so train_phase1_triangle.py can do `from scene.phase1_triangle import Scene`
# in the same explicit-import style as train_phase2.py / train_phase1_gof.py.
#

from scene.phase2 import Scene  # noqa: F401
