#
# Scene package.
#
# Scene class is phase-specific — explicit-import style:
#   from scene.phase1_triangle import Scene   # phase 1 triangle (TriangleModel)
#   from scene.phase1_gof      import Scene   # phase 1 GOF (GaussianModel)
#   from scene.phase2          import Scene   # phase 2 (TriangleModel)
#
# Models that are not phase-specific (TriangleModel, GaussianModel) are
# re-exported here for convenience. Scene is intentionally NOT re-exported
# so the phase choice is always explicit at the import site.
#

from scene.triangle_model import TriangleModel  # noqa: F401
