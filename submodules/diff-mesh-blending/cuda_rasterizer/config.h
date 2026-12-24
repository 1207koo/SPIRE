/*
 * The original code is under the following copyright:
 * Copyright (C) 2023, Inria
 * GRAPHDECO research group, https://team.inria.fr/graphdeco
 * All rights reserved.
 *
 * This software is free for non-commercial, research and evaluation use
 * under the terms of the LICENSE_GS.md file.
 *
 * For inquiries contact  george.drettakis@inria.fr
 *
 * The modifications of the code are under the following copyright:
 * Copyright (C) 2024, University of Liege, KAUST and University of Oxford
 * TELIM research group, http://www.telecom.ulg.ac.be/
 * IVUL research group, https://ivul.kaust.edu.sa/
 * VGG research group, https://www.robots.ox.ac.uk/~vgg/
 * All rights reserved.
 * The modifications are under the LICENSE.md file.
 *
 * For inquiries contact jan.held@uliege.be
 */

#ifndef CUDA_RASTERIZER_CONFIG_H_INCLUDED
#define CUDA_RASTERIZER_CONFIG_H_INCLUDED

#define NUM_CHANNELS 3 // Default 3, RGB
#define BLOCK_X 16
#define BLOCK_Y 16
#define RENDER_AUX_CHANNELS 7   // DEPTH(0), ALPHA(1), NORMAL(2-4), MIDDEPTH(5), DISTORTION(6)

#define MAX_NB_POINTS 3

#ifndef SPIRE_RENDER_AREA_MIN
#define SPIRE_RENDER_AREA_MIN 1e-7f
#endif

#ifndef SPIRE_WINDOW_AREA_MIN
#define SPIRE_WINDOW_AREA_MIN 1e-7f
#endif

#ifndef SPIRE_ALPHA_SKIP_THRESHOLD
#define SPIRE_ALPHA_SKIP_THRESHOLD (1.0f / 255.0f)
#endif

// Depth gate: in renderCUDA, split same-CCL faces that are
// depth-separated within a pixel — a new face opens a new surface instance when its
// nearest vertex-depth-rank is >= the current surface's farthest rank + this gap.
// 0 = split on any non-overlap .
// A per-pixel depth boundary layered on top of the per-tile CCL (topology) boundary;
// makes front-occludes-back physically correct without a runtime toggle.
#ifndef DEPTH_GATE_RANK_GAP
#define DEPTH_GATE_RANK_GAP 0
#endif

// Record-and-replay backward: one record per surviving (face,pixel)
// contribution, emitted in forward.cu right after `face_hit_count++`. Backward replays
// these sparsely (no dense per-pixel re-probe of the whole tile list, no indirect re-walk).
// 32 B, POD (host + device). j_id high bits pack flags. T_val is stored (not recomputed in
// backward) to avoid (1 - surf_alpha) reassociation drift.
#define CONTRIB_REC_INTERIOR_BIT  (1u << 31)
#define CONTRIB_REC_SURFFIRST_BIT (1u << 30)
#define CONTRIB_REC_JID_MASK      0x3FFFFFFFu
struct ContribRecord {
    int   pix_id;        // W*y + x
    int   seq;           // contributor (1-based): sort-key low bits + median-depth test
    int   j_id_flags;    // (j_id & CONTRIB_REC_JID_MASK) | interior_bit | surffirst_bit
    float T_val;         // transmittance BEFORE this face composites (post-commit window)
    float win_x, win_y;  // active window center (pixel-local origin)
    float win_w, win_h;  // active window size
};

#endif
