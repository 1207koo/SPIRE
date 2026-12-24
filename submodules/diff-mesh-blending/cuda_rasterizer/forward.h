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

#ifndef CUDA_RASTERIZER_FORWARD_H_INCLUDED
#define CUDA_RASTERIZER_FORWARD_H_INCLUDED

#include <cuda.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>
#include "config.h"   // ContribRecord (record-replay)

namespace FORWARD
{
    // Perform initial steps for each Triangle prior to rasterization.
    void preprocess(int P, int D, int M,
        const float* vertices,
        const int* triangles_indices,
        const float* vertex_weights,
        float* scaling,
        const float* shs,
        bool* clamped,
        const float* colors_precomp,
        const float* viewmatrix,
        const float* projmatrix,
        const glm::vec3* cam_pos,
        const int W, int H,
        const float focal_x, float focal_y,
        const float tan_fovx, float tan_fovy,
        int* radii,
        float2* normals,
        float* p_w,
        float2* p_image,
        int* indices,
        float2* points_xy_image,
        float4* conic_opacity,
        uint2* rect_min,
        uint2* rect_max,
        const dim3 grid,
        uint32_t* tiles_touched,
        int* face_back_facing,
        bool prefiltered,
        float sub_pixel_denom_thresh);

    void computeVertexColors(
        int V, int D, int M,
        const float* vertices,
        const float* shs,
        bool* clamped,
        float* rgb,
        float* vertex_depth,
        float* vertex_2d,
        const float* viewmatrix,
        const float* projmatrix,
        const glm::vec3* cam_pos);

    // Compute per-vertex rank (0 = nearest depth, V-1 = farthest), sorted
    // globally. Uses thrust under the hood. Writes vertex_depth_rank[V].
    void computeVertexDepthRank(
        int V,
        const float* vertex_depth,
        int* vertex_depth_rank);

    // Per-face (min, max) of vertex_depth_rank packed as int2.
    // .x = min (radix-sort key), .y = max. Used by surface connectivity.
    void computeFaceDepthRanks(
        int P,
        const int* triangles_indices,
        const int* vertex_depth_rank,
        int2* face_depth_range);

    // Main rasterization method.
    void render(
        const dim3 grid, dim3 block,
        const uint2* ranges,
        const uint32_t* point_list,
        int W, int H,
        const float2* normals,
        const float2* points_xy_image,
        const float* vertex_depth,
        const int* triangles_indices,
        const float* features,
        const float4* conic_opacity,
        const int2* face_depth_range,
        const int* tile_ccl_parent,
        const float2* p_image,
        float* final_T,
        uint32_t* n_contrib,
        const float* bg_color,
        float* out_color,
        float* final_color,
        float* final_depth,
        float* final_normal,
        float* out_others,
        float* max_blending,
        int* was_rendered,
        uint32_t* records_per_pixel,
        ContribRecord* record_out,
        uint32_t* g_count,
        uint32_t record_capacity,
        uint32_t* record_keys);

    // Per-tile CCL pre-pass. Block per tile; global-memory
    // union-find for arbitrary tile sizes. Output `tile_ccl_parent[k]` is
    // the local root index within the k-th tile's point_list slice.
    void perTileCCL(
        int num_tiles,
        int num_rendered,
        const uint64_t* point_list_keys,
        const uint2* ranges,
        const uint32_t* point_list,
        const int* edge_face_offset,
        const int* edge_face_indices,
        const int* face_edges,
        const int* face_back_facing,
        int* tile_ccl_parent,
        uint64_t* ht_key,
        int* ht_val,
        uint32_t H);

    // Normal-based backface culling. One thread per face. Sets
    // face_culled[fi] = 1 when the flat normal (from CCW winding) points away
    // from the camera. Optional pass — controlled by use_backface_culling.
    void backfaceCull(
        int F,
        const int* tri_indices,
        const float* vertices_world,
        const glm::vec3* cam_pos,
        int* face_culled);

    // Build edge→face CSR table from triangle indices.
    // Returns number of unique edges E.
    int buildEdgeTable(
        int F, int V_MAX,
        const int* tri_indices,
        int* edge_face_offset_out,
        int* edge_face_indices_out,
        int* face_edges_out,
        uint64_t* edge_keys,
        int* half_edge_face,
        int* segment_starts,
        int* segment_id);

    void applyCulling(
        int F,
        const int* face_culled,
        int* radii,
        uint32_t* tiles_touched);
}


#endif
