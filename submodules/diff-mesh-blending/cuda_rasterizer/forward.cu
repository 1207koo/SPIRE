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

#include "forward.h"
#include "auxiliary.h"
#include "auxiliary_poly.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <thrust/sort.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/sequence.h>
#include <thrust/scan.h>
#include <thrust/transform.h>
#include <thrust/functional.h>
namespace cg = cooperative_groups;


// ============================================================================
// Edge-based backface culling (all internal to rasterizer)
// ============================================================================

// Zero out radii for culled faces
__global__ void applyCullingCUDA(
    int F,
    const int* __restrict__ face_culled,
    int* __restrict__ radii,
    uint32_t* __restrict__ tiles_touched)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= F) return;
    if (face_culled[i] != 0) {
        radii[i] = 0;
        tiles_touched[i] = 0;
    }
}

// Extract half-edges from triangles: one thread per face, writes 3 half-edges
__global__ void extractHalfEdgesCUDA(
    int F,
    const int* __restrict__ tri_indices,  // [F*3]
    uint64_t* __restrict__ edge_keys,     // [F*3] output
    int* __restrict__ half_edge_face,     // [F*3] output: which face
    uint64_t V_MAX)
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= F) return;

    int v0 = tri_indices[f * 3 + 0];
    int v1 = tri_indices[f * 3 + 1];
    int v2 = tri_indices[f * 3 + 2];

    // Edge 0: (v0,v1), opposite=v2
    int mn0 = min(v0, v1), mx0 = max(v0, v1);
    edge_keys[f * 3 + 0] = (uint64_t)mn0 * V_MAX + mx0;
    half_edge_face[f * 3 + 0] = f;

    // Edge 1: (v1,v2), opposite=v0
    int mn1 = min(v1, v2), mx1 = max(v1, v2);
    edge_keys[f * 3 + 1] = (uint64_t)mn1 * V_MAX + mx1;
    half_edge_face[f * 3 + 1] = f;

    // Edge 2: (v2,v0), opposite=v1
    int mn2 = min(v2, v0), mx2 = max(v2, v0);
    edge_keys[f * 3 + 2] = (uint64_t)mn2 * V_MAX + mx2;
    half_edge_face[f * 3 + 2] = f;
}

// After sorting by edge_key: mark segment starts (where edge_key changes)
__global__ void markEdgeStartsCUDA(
    int N,
    const uint64_t* __restrict__ sorted_keys,
    int* __restrict__ segment_starts)  // [N] output: 1 at start of new edge, 0 otherwise
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    segment_starts[i] = (i == 0 || sorted_keys[i] != sorted_keys[i - 1]) ? 1 : 0;
}

// Build CSR offset array from segment info
__global__ void buildCSRFromSegmentsCUDA(
    int N,
    const int* __restrict__ segment_id,      // [N] inclusive prefix sum of segment_starts (0-based edge id per half-edge)
    const int* __restrict__ segment_starts,   // [N] 1 at segment start
    int* __restrict__ edge_face_offset,       // [E+1] output
    int E)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    if (segment_starts[i]) {
        int eidx = segment_id[i];
        edge_face_offset[eidx] = i;
    }
    // Last thread writes the end sentinel
    if (i == N - 1) {
        edge_face_offset[E] = N;
    }
}

// Build face→edge mapping: for each half-edge, write edge_id to face_edges[face*3+local]
__global__ void buildFaceEdgeMapCUDA(
    int N,
    const int* __restrict__ segment_id,         // [N] edge id per half-edge
    const int* __restrict__ sorted_face_ids,     // [N]
    const uint64_t* __restrict__ sorted_keys,    // [N]
    const int* __restrict__ tri_indices,          // [F*3]
    int* __restrict__ face_edges,                 // [F*3] output
    uint64_t V_MAX)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    int fi = sorted_face_ids[i];
    int eidx = segment_id[i];

    // Decode edge vertices
    uint64_t key = sorted_keys[i];
    int va = (int)(key / V_MAX);
    int vb = (int)(key % V_MAX);

    // Find which local edge (0,1,2) this corresponds to in face fi
    for (int k = 0; k < 3; k++) {
        int fva = tri_indices[fi * 3 + k];
        int fvb = tri_indices[fi * 3 + ((k + 1) % 3)];
        int mn = min(fva, fvb), mx = max(fva, fvb);
        if (mn == va && mx == vb) {
            face_edges[fi * 3 + k] = eidx;
            break;
        }
    }
}


// Forward method for converting the input spherical harmonics
// coefficients of each Triangle to a simple RGB color.
__device__ glm::vec3 computeColorFromSH(int idx, int deg, int max_coeffs, const glm::vec3 means, glm::vec3 campos, const float* shs, bool* clamped)
{
    // The implementation is loosely based on code for
    // "Differentiable Point-Based Radiance Fields for
    // Efficient View Synthesis" by Zhang et al. (2022)
    glm::vec3 pos = means;
    glm::vec3 dir = pos - campos;
    dir = dir / glm::length(dir);

    glm::vec3* sh = ((glm::vec3*)shs) + idx * max_coeffs;
    glm::vec3 result = SH_C0 * sh[0];

    if (deg > 0)
    {
        float x = dir.x;
        float y = dir.y;
        float z = dir.z;
        result = result - SH_C1 * y * sh[1] + SH_C1 * z * sh[2] - SH_C1 * x * sh[3];

        if (deg > 1)
        {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;
            result = result +
                SH_C2[0] * xy * sh[4] +
                SH_C2[1] * yz * sh[5] +
                SH_C2[2] * (2.0f * zz - xx - yy) * sh[6] +
                SH_C2[3] * xz * sh[7] +
                SH_C2[4] * (xx - yy) * sh[8];

            if (deg > 2)
            {
                result = result +
                    SH_C3[0] * y * (3.0f * xx - yy) * sh[9] +
                    SH_C3[1] * xy * z * sh[10] +
                    SH_C3[2] * y * (4.0f * zz - xx - yy) * sh[11] +
                    SH_C3[3] * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh[12] +
                    SH_C3[4] * x * (4.0f * zz - xx - yy) * sh[13] +
                    SH_C3[5] * z * (xx - yy) * sh[14] +
                    SH_C3[6] * x * (xx - 3.0f * yy) * sh[15];
            }
        }
    }
    result += 0.5f;

    // RGB colors are clamped to positive values. If values are
    // clamped, we need to keep track of this for the backward pass.
    clamped[3 * idx + 0] = (result.x < 0);
    clamped[3 * idx + 1] = (result.y < 0);
    clamped[3 * idx + 2] = (result.z < 0);
    return glm::max(result, 0.0f);
}

__global__ void computeVertexColorsCUDA(
    int V, int D, int M,
    const float* vertices,
    const float* shs,
    bool* clamped,
    float* rgb,
    float* vertex_depth,
    float* vertex_2d,
    const float* viewmatrix,
    const float* projmatrix,
    const glm::vec3* cam_pos)
{
    auto idx = cg::this_grid().thread_rank();
    if (idx >= V)
        return;

    float3 vertex = make_float3(
        vertices[3 * idx],
        vertices[3 * idx + 1],
        vertices[3 * idx + 2]
    );

    if (M > 0) {
        glm::vec3 result = computeColorFromSH(
            idx, D, M,
            glm::vec3(vertex.x, vertex.y, vertex.z),
            *cam_pos,
            shs,
            clamped
        );

        rgb[3 * idx + 0] = result.x;
        rgb[3 * idx + 1] = result.y;
        rgb[3 * idx + 2] = result.z;
    }

    float3 p_view = transformPoint4x3(vertex, viewmatrix);
    vertex_depth[idx] = p_view.z;

    // Per-vertex 2D projection for edge culling
    if (vertex_2d != nullptr) {
        float x = vertices[3 * idx], y = vertices[3 * idx + 1], z = vertices[3 * idx + 2];
        float px = projmatrix[0] * x + projmatrix[4] * y + projmatrix[8] * z + projmatrix[12];
        float py = projmatrix[1] * x + projmatrix[5] * y + projmatrix[9] * z + projmatrix[13];
        float pw = projmatrix[3] * x + projmatrix[7] * y + projmatrix[11] * z + projmatrix[15];
        float inv_w = 1.0f / fmaxf(pw, 1e-6f);
        vertex_2d[idx * 2] = px * inv_w;
        vertex_2d[idx * 2 + 1] = py * inv_w;
    }
}



// Normal-based backface culling. One thread per face. Computes flat normal
// from CCW vertex winding and flags the face as culled when its normal points
// away from the camera (dot(centroid - cam_pos, normal) > 0). Assumes
// consistent CCW outward winding.
__global__ void backfaceCullCUDA(
    int F,
    const int* __restrict__ tri_indices,        // [F, 3]
    const float* __restrict__ vertices_world,   // [V, 3]
    const glm::vec3* __restrict__ cam_pos,      // device pointer (matches preprocess/computeVertexColors)
    int* __restrict__ face_culled)              // [F] output
{
    int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= F) return;

    int v0 = tri_indices[f * 3 + 0];
    int v1 = tri_indices[f * 3 + 1];
    int v2 = tri_indices[f * 3 + 2];

    float ax = vertices_world[v0 * 3 + 0], ay = vertices_world[v0 * 3 + 1], az = vertices_world[v0 * 3 + 2];
    float bx = vertices_world[v1 * 3 + 0], by = vertices_world[v1 * 3 + 1], bz = vertices_world[v1 * 3 + 2];
    float cx = vertices_world[v2 * 3 + 0], cy = vertices_world[v2 * 3 + 1], cz = vertices_world[v2 * 3 + 2];

    float abx = bx - ax, aby = by - ay, abz = bz - az;
    float acx = cx - ax, acy = cy - ay, acz = cz - az;

    // n = (B - A) x (C - A); CCW winding from outside → n points outward
    float nx = aby * acz - abz * acy;
    float ny = abz * acx - abx * acz;
    float nz = abx * acy - aby * acx;

    // view_vec = centroid - cam_pos; dot(view_vec, n) > 0 → normal away from camera
    glm::vec3 cp = *cam_pos;
    float ccx = (ax + bx + cx) * (1.0f / 3.0f);
    float ccy = (ay + by + cy) * (1.0f / 3.0f);
    float ccz = (az + bz + cz) * (1.0f / 3.0f);
    float vx = ccx - cp.x;
    float vy = ccy - cp.y;
    float vz = ccz - cp.z;
    float dot_p = vx * nx + vy * ny + vz * nz;

    if (dot_p > 0.0f) {
        face_culled[f] = 1;
    }
}

// Map (tile, face) to the tile-local index for adjacency lookup.
__device__ __forceinline__ uint64_t ccl_hash64(uint64_t k)
{
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33; return k;
}

__device__ __forceinline__ int ccl_hash_lookup(
    const uint64_t* __restrict__ ht_key, const int* __restrict__ ht_val,
    uint32_t H, uint32_t tile, uint32_t face)
{
    if (H == 0u) return -1;
    const uint64_t key = ((uint64_t)tile << 32) | (uint64_t)face;
    const uint32_t mask = H - 1u;
    uint32_t h = (uint32_t)(ccl_hash64(key) & mask);
    for (;;) {
        uint64_t cur = ht_key[h];
        if (cur == key) return ht_val[h];
        if (cur == 0xFFFFFFFFFFFFFFFFULL) return -1;
        h = (h + 1u) & mask;
    }
}

// Build the (tile,face)->local hash: one thread per sorted (tile,face) entry.
__global__ void buildTileFaceHashCUDA(
    int num_rendered,
    const uint64_t* __restrict__ point_list_keys,
    const uint32_t* __restrict__ point_list,
    const uint2* __restrict__ ranges,
    uint64_t* __restrict__ ht_key,
    int* __restrict__ ht_val,
    uint32_t H)
{
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= num_rendered) return;
    uint32_t tile = (uint32_t)(point_list_keys[e] >> 32);
    uint32_t face = point_list[e];
    int local = e - (int)ranges[tile].x;
    uint64_t key = ((uint64_t)tile << 32) | (uint64_t)face;
    uint32_t mask = H - 1u;
    uint32_t h = (uint32_t)(ccl_hash64(key) & mask);
    // (tile,face) is unique across entries -> claim the first EMPTY slot.
    while (atomicCAS((unsigned long long*)&ht_key[h],
                     0xFFFFFFFFFFFFFFFFULL,
                     (unsigned long long)key) != 0xFFFFFFFFFFFFFFFFULL)
        h = (h + 1u) & mask;
    ht_val[h] = local;
}

// Per-tile CCL in a dedicated pre-pass. One block per tile;
// thread cooperation + global-memory union-find via atomicCAS. Works for
// tiles of arbitrary size — no shared-memory fixed cap. Edge-partner local-index
// lookup is O(1) via the (tile,face) hash above.
__global__ void perTileCCLCUDA(
    int num_tiles,
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    const int* __restrict__ edge_face_offset,
    const int* __restrict__ edge_face_indices,
    const int* __restrict__ face_edges,
    const int* __restrict__ face_back_facing,
    int* __restrict__ tile_ccl_parent,
    const uint64_t* __restrict__ ht_key,
    const int* __restrict__ ht_val,
    uint32_t H)
{
    int tile_id = blockIdx.x;
    if (tile_id >= num_tiles) return;
    uint2 range = ranges[tile_id];
    int tile_count = (int)range.y - (int)range.x;
    if (tile_count <= 0) return;

    int* parent = tile_ccl_parent + range.x;
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;

    // Init parent[k] = k (local index within this tile's point_list range)
    for (int idx = tid; idx < tile_count; idx += bdim) parent[idx] = idx;
    __syncthreads();

    // Per-face: walk its 3 edges. For each partner face in the same tile,
    // unite. Partners outside this tile are silently skipped.
    // Orientation-aware: union only with edge-adjacent faces of the same
    // orientation (front-front or back-back), keeping fold layers separate.
    for (int idx = tid; idx < tile_count; idx += bdim) {
        int fi = (int)point_list[range.x + idx];
        int fi_orient = face_back_facing[fi];
        #pragma unroll
        for (int k = 0; k < 3; k++) {
            int eidx = face_edges[fi * 3 + k];
            if (eidx < 0) continue;
            int s = edge_face_offset[eidx];
            int t = edge_face_offset[eidx + 1];
            for (int j = s; j < t; j++) {
                int fo = edge_face_indices[j];
                if (fo == fi) continue;
                if (face_back_facing[fo] != fi_orient) continue;
                int lo = ccl_hash_lookup(ht_key, ht_val, H, (uint32_t)tile_id, (uint32_t)fo);
                if (lo < 0 || lo == idx) continue;
                ccl_unite(parent, idx, lo);
            }
        }
    }
    __syncthreads();

    // Path-flatten so renderCUDA's lookup is a single load.
    for (int idx = tid; idx < tile_count; idx += bdim) {
        parent[idx] = ccl_find_pc(parent, idx);
    }
}

void FORWARD::perTileCCL(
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
    uint32_t H)
{
    if (num_tiles <= 0) return;
    if (num_rendered > 0 && H > 0u) {
        // EMPTY sentinel: all-0xFF bytes == 0xFFFF...FF per uint64.
        cudaMemset(ht_key, 0xFF, (size_t)H * sizeof(uint64_t));
        buildTileFaceHashCUDA<<<(num_rendered + 255) / 256, 256>>>(
            num_rendered, point_list_keys, point_list, ranges, ht_key, ht_val, H);
    }
    perTileCCLCUDA<<<num_tiles, 256>>>(
        num_tiles, ranges, point_list,
        edge_face_offset, edge_face_indices, face_edges,
        face_back_facing,
        tile_ccl_parent,
        ht_key, ht_val, H);
}

// ============================================================================
// Per-vertex depth rank (0 = nearest, V-1 = farthest). Sorted deterministically
// so that vertices with equal depths get distinct ranks (stable sort).
// ============================================================================
__global__ void scatterRankCUDA(
    int V,
    const int* __restrict__ sorted_idx,
    int* __restrict__ rank_out)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= V) return;
    rank_out[sorted_idx[k]] = k;
}

void FORWARD::computeVertexDepthRank(
    int V,
    const float* vertex_depth,
    int* vertex_depth_rank)
{
    if (V <= 0) return;
    // Copy depths + build identity permutation, then sort_by_key.
    thrust::device_vector<float> depth_copy(
        thrust::device_pointer_cast(vertex_depth),
        thrust::device_pointer_cast(vertex_depth) + V);
    thrust::device_vector<int> sorted_idx(V);
    thrust::sequence(sorted_idx.begin(), sorted_idx.end());
    thrust::stable_sort_by_key(depth_copy.begin(), depth_copy.end(), sorted_idx.begin());
    // sorted_idx[k] = original vertex id of the k-th smallest depth.
    // Invert: rank[sorted_idx[k]] = k.
    scatterRankCUDA<<<(V + 255) / 256, 256>>>(
        V, thrust::raw_pointer_cast(sorted_idx.data()), vertex_depth_rank);
}

// ============================================================================
// Per-face (min, max) of vertex_depth_rank packed as int2 for 1-load access.
// .x = min (radix-sort key), .y = max.
// ============================================================================
__global__ void computeFaceDepthRanksCUDA(
    int P,
    const int* __restrict__ tri_indices,
    const int* __restrict__ vertex_depth_rank,
    int2* __restrict__ face_depth_range)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= P) return;
    int v0 = tri_indices[3 * idx + 0];
    int v1 = tri_indices[3 * idx + 1];
    int v2 = tri_indices[3 * idx + 2];
    int r0 = vertex_depth_rank[v0];
    int r1 = vertex_depth_rank[v1];
    int r2 = vertex_depth_rank[v2];
    int2 rng;
    rng.x = min(min(r0, r1), r2);
    rng.y = max(max(r0, r1), r2);
    face_depth_range[idx] = rng;
}

void FORWARD::computeFaceDepthRanks(
    int P,
    const int* triangles_indices,
    const int* vertex_depth_rank,
    int2* face_depth_range)
{
    if (P <= 0) return;
    computeFaceDepthRanksCUDA<<<(P + 255) / 256, 256>>>(
        P, triangles_indices, vertex_depth_rank, face_depth_range);
}

// Perform initial steps for each Triangle prior to rasterization.
template<int C>
__global__ void preprocessCUDA(int P, int D, int M,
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
    const float tan_fovx, float tan_fovy,
    const float focal_x, float focal_y,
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
    float sub_pixel_denom_thresh)
{

    auto idx = cg::this_grid().thread_rank();
    if (idx >= P)
        return;


    // Initialize radius and touched tiles to 0. If this isn't changed,
    // this Triangle will not be processed further.

    const int cumsum_for_triangle = 3 * idx;

    radii[idx] = 0;
    tiles_touched[idx] = 0;
    scaling[idx] = 0.0f;

    float stopping_influence = 0.01f;

    float3 center_triangle = {0.0f, 0.0f, 0.0f};
    float min_weight = INFINITY;
    for (int i = 0; i < 3; i++) {
        indices[cumsum_for_triangle + i] = i;

        int vertex_index = triangles_indices[cumsum_for_triangle + i];

        center_triangle.x += vertices[3 * vertex_index];
        center_triangle.y += vertices[3 * vertex_index + 1];
        center_triangle.z += vertices[3 * vertex_index + 2];

        float weight = vertex_weights[vertex_index];

        if (weight < min_weight) {
            min_weight = weight;
        }
    }

    center_triangle.x /= 3;
    center_triangle.y /= 3;
    center_triangle.z /= 3;


    int vertex_index = triangles_indices[cumsum_for_triangle];
    float3 p0 = make_float3(
        vertices[3 * vertex_index + 0],
        vertices[3 * vertex_index + 1],
        vertices[3 * vertex_index + 2]
    );
    vertex_index = triangles_indices[cumsum_for_triangle + 1];
    float3 p1 = make_float3(
        vertices[3 * vertex_index + 0],
        vertices[3 * vertex_index + 1],
        vertices[3 * vertex_index + 2]
    );
    vertex_index = triangles_indices[cumsum_for_triangle + 2];
    float3 p2 = make_float3(
        vertices[3 * vertex_index + 0],
        vertices[3 * vertex_index + 1],
        vertices[3 * vertex_index + 2]
    );


    // Perform near culling, quit if outside.
    float3 p_view_triangle;
    if (!in_frustum_triangle(idx, center_triangle, viewmatrix, projmatrix, prefiltered, p_view_triangle)){
        return;
    }

    // Calculate the normal of the Triangle
    float3 normal_cvx = {0.0f, 0.0f, 0.0f};
    float3 v1 = make_float3(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
    float3 v2 = make_float3(p2.x - p0.x, p2.y - p0.y, p2.z - p0.z);

    float3 cross_prod = make_float3(
        v1.y * v2.z - v1.z * v2.y,
        v1.z * v2.x - v1.x * v2.z,
        v1.x * v2.y - v1.y * v2.x
    );
    cross_prod = transformVec4x3(cross_prod, viewmatrix);

    float length_cross = __fsqrt_rn(cross_prod.x*cross_prod.x + cross_prod.y*cross_prod.y + cross_prod.z*cross_prod.z);
    // Normalize tiny-face normals without making the grazing threshold area-dependent.
    length_cross = max(length_cross, 1e-12f);
    cross_prod.x /= length_cross;
    cross_prod.y /= length_cross;
    cross_prod.z /= length_cross;

    normal_cvx = cross_prod;
    // 2. Normalize the camera viewpoint direction
    float length_viewpoint = __fsqrt_rn(p_view_triangle.x * p_view_triangle.x +
        p_view_triangle.y * p_view_triangle.y +
        p_view_triangle.z * p_view_triangle.z);
    length_viewpoint = max(length_viewpoint, 1e-4f);

    float3 normalized_camera_center;
    normalized_camera_center.x = p_view_triangle.x / length_viewpoint;
    normalized_camera_center.y = p_view_triangle.y / length_viewpoint;
    normalized_camera_center.z = p_view_triangle.z / length_viewpoint;

    // 3. Compute cosine (before flipping the normal)
    float cos_theta = normal_cvx.x * normalized_camera_center.x +
    normal_cvx.y * normalized_camera_center.y +
    normal_cvx.z * normalized_camera_center.z;

    // 4. Back-facing face: flip normal (mesh-splatting style) and record
    // orientation. perTileCCL uses face_back_facing to keep front/back in
    // separate surfaces. When use_backface_culling=true the host applies
    // an explicit cull pass that overrides this for back-faces.
    if (cos_theta > 0) {
        normal_cvx.x = -normal_cvx.x;
        normal_cvx.y = -normal_cvx.y;
        normal_cvx.z = -normal_cvx.z;
        cos_theta = -cos_theta;
        face_back_facing[idx] = 1;
    } else {
        face_back_facing[idx] = 0;
    }

    // Near-grazing-angle cull: silhouette faces (|cos_theta| < 1e-3) feed
    // consistent-sign image-residual gradients per iter, which drifts silhouette
    // vertices outward into stretched face sheets. Mirrors the backward-side
    // cull so forward/backward stay symmetric.
    const float cos_threshold = 0.001f;
    if (fabsf(cos_theta) < cos_threshold) {
        return;
    }

    if (min_weight < stopping_influence){
        return;
    }

    float4 p_hom_center = transformPoint4x4(center_triangle, projmatrix);
    float p_w_center = 1.0f / (p_hom_center.w + 0.0000001f);
    float3 center_triangle_camera_view = { p_hom_center.x * p_w_center, p_hom_center.y * p_w_center, p_hom_center.z * p_w_center };
    float2 center_triangle_2D = { ndc2Pix(center_triangle_camera_view.x, W), ndc2Pix(center_triangle_camera_view.y, H) };
    if (!isfinite(center_triangle_2D.x) || !isfinite(center_triangle_2D.y)) {
        radii[idx] = 0;
        tiles_touched[idx] = 0;
        scaling[idx] = 0.0f;
        return;
    }

    float distance = 0.0f;
    float distance_points = 0.0f;

    for (int i = 0; i < 3; i++) {
        int index_new = triangles_indices[cumsum_for_triangle + i];
        float3 triangle_point = {vertices[3 * index_new], vertices[3 * index_new + 1], vertices[3 * index_new + 2]};

        float4 p_hom = transformPoint4x4(triangle_point, projmatrix);
        p_w[cumsum_for_triangle + i] = 1.0f / (p_hom.w + 0.0000001f);
        float3 p_proj = { p_hom.x * p_w[cumsum_for_triangle + i], p_hom.y * p_w[cumsum_for_triangle + i], p_hom.z * p_w[cumsum_for_triangle + i] };
        p_image[cumsum_for_triangle + i] = { ndc2Pix(p_proj.x, W), ndc2Pix(p_proj.y, H) };
        if (!isfinite(p_image[cumsum_for_triangle + i].x) || !isfinite(p_image[cumsum_for_triangle + i].y)) {
            radii[idx] = 0;
            tiles_touched[idx] = 0;
            scaling[idx] = 0.0f;
            return;
        }

        // calculate distance from p_image to center_triangle_2D
        distance = __fsqrt_rn((p_image[cumsum_for_triangle + i].x - center_triangle_2D.x) * (p_image[cumsum_for_triangle + i].x - center_triangle_2D.x) + (p_image[cumsum_for_triangle + i].y - center_triangle_2D.y) * (p_image[cumsum_for_triangle + i].y - center_triangle_2D.y));

        if (distance > distance_points) {
            distance_points = distance;
        }
    }

    // Get the three projected 2D points
    float2 A1 = p_image[cumsum_for_triangle + 0];
    float2 B1 = p_image[cumsum_for_triangle + 1];
    float2 C1 = p_image[cumsum_for_triangle + 2];

    // Signed area (x2) of the projected triangle. Besides the sub-pixel cull,
    // its SIGN now decides the edge-normal orientation below (): for
    // denom2d > 0 the raw edge normal (dy, -dx) already points outward
    // (inside = d <= 0); for denom2d < 0 all three edges flip. The previous
    // per-edge incenter-distance test evaluated (n·incenter + offset) in
    // absolute screen coordinates, where a sliver passing this cull has
    // altitude << coordinate ulp — the sign was rounding noise, and one
    // flipped edge turned rect_inside_triangle into raw_cov=1 phantom
    // coverage streaks. |denom2d| >= sub_pixel_denom_thresh (1e-2) makes the
    // winding sign itself rounding-safe (abs error ~1e-4 at 1600px coords).
    // Double arithmetic: fp32 coordinate differences/products fit exactly in
    // double (24-bit mantissas), so the sign of denom2d is EXACT for the
    // stored fp32 vertices. In fp32 the two ~coord^2 products (up to ~2.6e6)
    // carry ~0.25 rounding each — sign noise near the 1e-2 cull for
    // screen-spanning slivers.
    double e01x = (double)B1.x - (double)A1.x, e01y = (double)B1.y - (double)A1.y;
    double e02x = (double)C1.x - (double)A1.x, e02y = (double)C1.y - (double)A1.y;
    double denom2d = e01x * e02y - e02x * e01y;
    if (fabs(denom2d) < (double)sub_pixel_denom_thresh) {
        radii[idx] = 0;
        tiles_touched[idx] = 0;
        scaling[idx] = 0.0f;
        return;
    }
    const float orient_flip = (denom2d < 0.0) ? -1.0f : 1.0f;


    for (int i = 0; i < 3; i++) {
        // Points forming the segment
        float2 p1_conv = p_image[cumsum_for_triangle + i];
        float2 p2_conv = p_image[cumsum_for_triangle + (i + 1) % 3];

        float nx = p2_conv.y - p1_conv.y;
        float ny = -(p2_conv.x - p1_conv.x);
        float norm = __fsqrt_rn(nx * nx + ny * ny);
        if (norm < 1e-6f) {
            radii[idx] = 0;
            tiles_touched[idx] = 0;
            scaling[idx] = 0.0f;
            return;
        }
        float inv_norm = orient_flip / norm;

        float2 normal = {nx * inv_norm, ny * inv_norm};
        normals[cumsum_for_triangle + i] = normal;
    }

    // Reject only the degenerate max-extent case; sub-pixel and sliver faces
    // are kept.
    if (distance_points > 1600) {
            radii[idx] = 0;
            tiles_touched[idx] = 0;
            scaling[idx] = 0.0f;
            return;
    }

    // Simple and robust bounding box calculation
    uint2 rect_min_triangle_test = { grid.x, grid.y };
    uint2 rect_max_triangle_test = { 0, 0 };

    // Include all three vertices in the bounding box
    for (int i = 0; i < 3; i++) {
        float2 vertex_pos = p_image[cumsum_for_triangle + i];

        // Keep tile math signed until after clamping. Casting negative
        // projected coordinates to uint before clamp can invert rect bounds.
        int bx_min_i = (int)floorf((vertex_pos.x - 0.5f) / BLOCK_X);
        int by_min_i = (int)floorf((vertex_pos.y - 0.5f) / BLOCK_Y);
        int bx_max_i = (int)ceilf((vertex_pos.x + 0.5f) / BLOCK_X);
        int by_max_i = (int)ceilf((vertex_pos.y + 0.5f) / BLOCK_Y);

        bx_min_i = bx_min_i < 0 ? 0 : bx_min_i;
        by_min_i = by_min_i < 0 ? 0 : by_min_i;
        bx_max_i = bx_max_i < 0 ? 0 : bx_max_i;
        by_max_i = by_max_i < 0 ? 0 : by_max_i;
        bx_min_i = bx_min_i > (int)grid.x ? (int)grid.x : bx_min_i;
        by_min_i = by_min_i > (int)grid.y ? (int)grid.y : by_min_i;
        bx_max_i = bx_max_i > (int)grid.x ? (int)grid.x : bx_max_i;
        by_max_i = by_max_i > (int)grid.y ? (int)grid.y : by_max_i;

        uint bx_min = (uint)bx_min_i;
        uint by_min = (uint)by_min_i;
        uint bx_max = (uint)bx_max_i;
        uint by_max = (uint)by_max_i;

        rect_min_triangle_test.x = min(rect_min_triangle_test.x, bx_min);
        rect_min_triangle_test.y = min(rect_min_triangle_test.y, by_min);
        rect_max_triangle_test.x = max(rect_max_triangle_test.x, bx_max);
        rect_max_triangle_test.y = max(rect_max_triangle_test.y, by_max);
    }


    rect_max[idx] = rect_max_triangle_test;
    rect_min[idx] = rect_min_triangle_test;


    if (rect_max_triangle_test.x <= rect_min_triangle_test.x ||
        rect_max_triangle_test.y <= rect_min_triangle_test.y) {
        radii[idx] = 0;
        tiles_touched[idx] = 0;
        scaling[idx] = 0.0f;
        return;
    }

    float max_distance = ceil(distance_points);

    // We save the 2D Size in Image Space
    scaling[idx] = max_distance;

    radii[idx] = max_distance;
    points_xy_image[idx] = center_triangle_2D;
    conic_opacity[idx] = {normal_cvx.x, normal_cvx.y, normal_cvx.z, min_weight};
    uint32_t tile_w = rect_max_triangle_test.x - rect_min_triangle_test.x;
    uint32_t tile_h = rect_max_triangle_test.y - rect_min_triangle_test.y;
    tiles_touched[idx] = tile_h * tile_w;

}

// Main rasterization method. Collaboratively works on one tile per
// block, each thread treats one pixel. Alternates between fetching
// and rasterizing data.
// Surface-aware forward renderer.
//   * All per-pixel geometry math (clipping, centroid, moments, window update)
//     is done in PIXEL-LOCAL coordinates (origin at pixel center) to avoid
//     catastrophic cancellation from x² with x ~ hundreds of pixels.
//   * Connectivity decisions use INT vertex-depth ranks, not float depths —
//     deterministic across equal depths, immune to FP noise.
template <uint32_t CHANNELS>
__global__ void __launch_bounds__(BLOCK_X * BLOCK_Y)
renderCUDA(
    const uint2* __restrict__ ranges,
    const uint32_t* __restrict__ point_list,
    int W, int H,
    const float2* __restrict__ normals,
    const float2* __restrict__ points_xy_image,
    const float* __restrict__ vertex_depth,
    const int* __restrict__ triangles_indices,
    const float* __restrict__ features,
    const float4* __restrict__ conic_opacity,
    const int2* __restrict__ face_depth_range,
    const int* __restrict__ tile_ccl_parent,
    const float2* __restrict__ p_image,
    float* __restrict__ final_T,
    uint32_t* __restrict__ n_contrib,
    const float* __restrict__ bg_color,
    float* __restrict__ out_color,
    float* __restrict__ final_color,
    float* __restrict__ final_depth,
    float* __restrict__ final_normal,
    float* __restrict__ out_others,
    float* __restrict__ max_blending,
    int* __restrict__ was_rendered,
    // Record surviving face-pixel pairs in per-pixel order for backward.
    uint32_t* __restrict__ records_per_pixel,
    ContribRecord* __restrict__ record_out,
    uint32_t* __restrict__ g_count,
    uint32_t record_capacity,
    uint32_t* __restrict__ record_keys)
{
    auto block = cg::this_thread_block();
    uint32_t horizontal_blocks = (W + BLOCK_X - 1) / BLOCK_X;
    uint2 pix_min = { block.group_index().x * BLOCK_X, block.group_index().y * BLOCK_Y };
    uint2 pix_max = { min(pix_min.x + BLOCK_X, W), min(pix_min.y + BLOCK_Y , H) };
    uint2 pix = { pix_min.x + block.thread_index().x, pix_min.y + block.thread_index().y };
    uint32_t pix_id = W * pix.y + pix.x;
    float2 pixf = { (float)pix.x, (float)pix.y };

    bool inside = pix.x < W&& pix.y < H;
    bool done = !inside;

    uint2 range = ranges[block.group_index().y * horizontal_blocks + block.group_index().x];
    const int rounds = ((range.y - range.x + BLOCK_SIZE - 1) / BLOCK_SIZE);
    int toDo = range.y - range.x;

    __shared__ int collected_id[BLOCK_SIZE];
    __shared__ float4 collected_conic_opacity[BLOCK_SIZE];
    __shared__ float2 collected_normals[BLOCK_SIZE * MAX_NB_POINTS];
    __shared__ float2 collected_p_images[BLOCK_SIZE * MAX_NB_POINTS];

    // per-tile CCL parent is pre-computed in a dedicated pass
    // (see perTileCCLCUDA) and read here directly from global memory. No
    // shared-memory cap, so tiles of arbitrary size are supported.
    const int* tile_parent_slice = tile_ccl_parent + range.x;

    // Window state in PIXEL-LOCAL coords (origin = pixf). Initial window is
    // the unit pixel rectangle [-0.5, 0.5]^2.
    // Coverage-based clip, NORMALIZED form:
    //   raw_cov    = area / W                    (W = T_wh.x * T_wh.y, window_area)
    //   clipped_cov = min(raw_cov, 1 - surf_cov)
    //   alpha      = opacity * clipped_cov       ([0, opacity])
    //   surf_cov   = sum(clipped_cov) in [0, 1] (geometric coverage budget)
    //   surf_alpha = sum(alpha) in [0, 1]       (T_val and residual mass)
    //   surf_m1/m2 = alpha-weighted moments     (residual window geometry)
    float T_val = 1.0f;
    float2 T_xy = {0.0f, 0.0f};
    float2 T_wh = {1.0f, 1.0f};
    // Tile-local surface id currently being accumulated. -1 = none open.
    // Boundary fires when tile_parent[local_idx] != active_surface_id.
    int active_surface_id = -1;
    // Depth gate: max vertex-depth-rank accepted in the current
    // surface. Splits same-CCL faces depth-separated in THIS pixel
    // (f_min_r >= max_rank + DEPTH_GATE_RANK_GAP) — per-pixel depth boundary on tile CCL.
    int max_rank = -1;
    float surf_cov = 0.0f;
    float surf_alpha = 0.0f;
    float2 surf_m1 = {0.0f, 0.0f};
    float2 surf_m2 = {0.0f, 0.0f};

    uint32_t contributor = 0;
    uint32_t last_contributor = 0;
    float C[CHANNELS] = { 0 };

    float N[3] = {0};
    float D = 0.0f;
    float median_depth = 0.0f;
    int median_contributor = -1;
    int pixel_influence = 0;
	uint32_t face_hit_count = 0;

    for (int i = 0; i < rounds; i++, toDo -= BLOCK_SIZE)
    {
        int num_done = __syncthreads_count(done);
        if (num_done == BLOCK_SIZE)
            break;

        int progress = i * BLOCK_SIZE + block.thread_rank();
        if (range.x + progress < range.y)
        {
            int coll_id = point_list[range.x + progress];
            collected_id[block.thread_rank()] = coll_id;
            collected_conic_opacity[block.thread_rank()] = conic_opacity[coll_id];
            for (int k = 0; k < 3; k++) {
                collected_normals[MAX_NB_POINTS * block.thread_rank() + k] = normals[3 * coll_id + k];
                collected_p_images[MAX_NB_POINTS * block.thread_rank() + k] = p_image[3 * coll_id + k];
            }
        }
        block.sync();

        for (int j = 0; !done && j < min(BLOCK_SIZE, toDo); j++)
        {
            contributor++;

            int j_id = collected_id[j];
            float4 con_o = collected_conic_opacity[j];
            float opacity = con_o.w;
            int base = j * MAX_NB_POINTS;

            // ---- 1. Surface boundary probe (delayed commit) ----
            int face_local_idx = (int)contributor - 1;
            int current_surface = tile_parent_slice[face_local_idx];
			int f_min_r = face_depth_range[j_id].x;
                int f_max_r = face_depth_range[j_id].y;
                // Depth gate (per-pixel depth boundary on top of tile CCL).
                bool depth_break = (max_rank >= 0 && f_min_r >= max_rank + DEPTH_GATE_RANK_GAP);
                bool pending_boundary = (active_surface_id != -1 && (current_surface != active_surface_id || depth_break));
			float2 cand_T_xy = T_xy;
			float2 cand_T_wh = T_wh;
            if (pending_boundary) {
                float R_cov = fmaxf(0.0f, 1.0f - surf_alpha);
                float2 R_m1 = {T_xy.x - surf_m1.x, T_xy.y - surf_m1.y};
                float2 R_m2 = {
                    T_xy.x * T_xy.x + T_wh.x * T_wh.x / 12.0f - surf_m2.x,
                    T_xy.y * T_xy.y + T_wh.y * T_wh.y / 12.0f - surf_m2.y
                };
                float inv_R = 1.0f / fmaxf(R_cov, 1e-12f);
                float2 nc = {R_m1.x * inv_R, R_m1.y * inv_R};
                float2 nv = {
                    fmaxf(0.001f, R_m2.x * inv_R - nc.x * nc.x),
                    fmaxf(0.001f, R_m2.y * inv_R - nc.y * nc.y)
                };
                cand_T_xy = nc;
                cand_T_wh = {sqrtf(12.0f * nv.x), sqrtf(12.0f * nv.y)};
            }

            // ---- 2. Convert triangle + edge offsets to PIXEL-LOCAL coords ----
            // Triangle vertices: p_local = p_screen - pixf.
            // Edge offsets: o_local = o_screen + n · pixf
            //   (so that signed distance in local = n·p_local + o_local).
            float2 tri_local[3];
            for (int k = 0; k < 3; k++) {
                float2 p = collected_p_images[j * 3 + k];
                tri_local[k] = {p.x - pixf.x, p.y - pixf.y};
            }
            float2 edge_n[3];
            float edge_o_local[3];
            for (int k = 0; k < 3; k++) {
                edge_n[k] = collected_normals[base + k];
                // Form the offset in local coordinates to avoid cancellation.
                edge_o_local[k] = -(edge_n[k].x * tri_local[k].x + edge_n[k].y * tri_local[k].y);
            }

            // ---- 3. Coverage (normalized) in the active local window ----
            float2 active_T_xy = pending_boundary ? cand_T_xy : T_xy;
            float2 active_T_wh = pending_boundary ? cand_T_wh : T_wh;
            float raw_cov = 0.0f;
            float2 color_point = active_T_xy;   // local
            float2 m_center = active_T_xy;
            float2 m_secmom = {
                active_T_xy.x * active_T_xy.x + active_T_wh.x * active_T_wh.x / 12.0f,
                active_T_xy.y * active_T_xy.y + active_T_wh.y * active_T_wh.y / 12.0f
            };
            bool is_interior = false;

            float2 rect_half = {active_T_wh.x * 0.5f, active_T_wh.y * 0.5f};
            // ---- Bounding-box early-reject (bit-exact) ----
            // If the triangle bbox is disjoint from the active window rect, the exact
            // triangle-rect clip is provably empty (intersection area 0 -> n_clip < 3),
            // so this face takes the same skip path as the n_clip<3 branch below. No
            // persistent state (window/surf/color/max_rank) is mutated between the
            // boundary probe and here, and the window commit happens only after a face
            // is accepted, so `continue` here is identical to the n_clip<3 continue.
            // This avoids the Sutherland-Hodgman clip for the ~95-98% sub-pixel pairs.
            {
                float2 bmin = tri_local[0], bmax = tri_local[0];
                #pragma unroll
                for (int k = 1; k < 3; k++) {
                    bmin.x = fminf(bmin.x, tri_local[k].x); bmax.x = fmaxf(bmax.x, tri_local[k].x);
                    bmin.y = fminf(bmin.y, tri_local[k].y); bmax.y = fmaxf(bmax.y, tri_local[k].y);
                }
                if (bmax.x < active_T_xy.x - rect_half.x || bmin.x > active_T_xy.x + rect_half.x ||
                    bmax.y < active_T_xy.y - rect_half.y || bmin.y > active_T_xy.y + rect_half.y) {
                    continue;
                }
            }
			if (rect_inside_triangle(active_T_xy, rect_half, edge_n, edge_o_local, 3)) {
				raw_cov = 1.0f;         // full window coverage
				color_point = active_T_xy;
				is_interior = true;
			} else {
				float2 clipped[MAX_CLIP_VERTS];
				int n_clip = clip_triangle_to_rect(tri_local, active_T_xy, rect_half, clipped);
				if (n_clip < 3) {
					continue;
				}

				float sa = shoelace_signed_area(clipped, n_clip);
				float area = fabsf(sa);
				float window_area = active_T_wh.x * active_T_wh.y;
				if (area < SPIRE_RENDER_AREA_MIN || window_area < SPIRE_WINDOW_AREA_MIN) {
					continue;
				}

                raw_cov = area / window_area;   // normalized ∈ [0, 1]
                color_point = polygon_centroid(clipped, n_clip, sa);
                m_center = color_point;
                m_secmom = polygon_second_moment(clipped, n_clip, sa);
            }

			if (pending_boundary) {
				T_val *= fmaxf(0.0f, 1.0f - surf_alpha);
				T_xy = cand_T_xy;
				T_wh = cand_T_wh;
                surf_cov = 0.0f; surf_alpha = 0.0f;
                surf_m1 = {0.0f, 0.0f}; surf_m2 = {0.0f, 0.0f};
                active_surface_id = -1;
                max_rank = -1;
                if (T_val < 0.0001f) { done = true; continue; }
            }

            // ---- 4. Coverage-based per-face clip ----
            float remaining_cov = fmaxf(0.0f, 1.0f - surf_cov);
            float clipped_cov = fminf(raw_cov, remaining_cov);
            float alpha = fminf(1.0f, opacity * clipped_cov);

			// Skip sub-threshold alpha contributions.
			if (alpha < SPIRE_ALPHA_SKIP_THRESHOLD) {
				continue;
			}

			face_hit_count++;
            // The first contribution after a boundary opens a new surface.
			// T_val is the surface-entry transmittance (already updated by the
			// boundary commit above), active_T_xy/wh is the window the face was
			// clipped in. Stored so backward replays without re-deriving them.
			if (record_out != nullptr) {
				uint32_t slot = atomicAdd(g_count, 1u);
				ContribRecord rec;
				rec.pix_id = (int)pix_id;
				rec.seq = (int)contributor;
				uint32_t flags = ((uint32_t)j_id & CONTRIB_REC_JID_MASK)
					| (is_interior ? CONTRIB_REC_INTERIOR_BIT : 0u)
					| ((active_surface_id == -1) ? CONTRIB_REC_SURFFIRST_BIT : 0u);
				rec.j_id_flags = (int)flags;
				rec.T_val = T_val;
				rec.win_x = active_T_xy.x; rec.win_y = active_T_xy.y;
				rec.win_w = active_T_wh.x; rec.win_h = active_T_wh.y;
				if (slot < record_capacity) { record_out[slot] = rec; record_keys[slot] = face_hit_count; }
			}
            atomicAdd(was_rendered + j_id, 1);

            float effective_T_before = T_val * fmaxf(0.0f, 1.0f - surf_alpha);
            float blending_weight = T_val * alpha;
            atomicMax(((int*)max_blending) + j_id, *((int*)(&blending_weight)));

            // ---- 5. Color interpolation at color_point (LOCAL coords) ----
            float2 uv0_l = tri_local[0];
            float2 uv1_l = tri_local[1];
            float2 uv2_l = tri_local[2];

            float2 v0 = { uv1_l.x - uv0_l.x, uv1_l.y - uv0_l.y };
            float2 v1 = { uv2_l.x - uv0_l.x, uv2_l.y - uv0_l.y };
            float2 v2 = { color_point.x - uv0_l.x, color_point.y - uv0_l.y };

            float denom  = v0.x * v1.y - v1.x * v0.y;
            float invDen = 1.0f / fmaxf(fabsf(denom), 1e-7f);
            if (denom < 0) invDen = -invDen;

            float b0 = ( v2.x * v1.y - v1.x * v2.y) * invDen;
            float b1 = (-v2.x * v0.y + v0.x * v2.y) * invDen;
            float b2 = 1.0f - b0 - b1;

            int aux = 3 * j_id;
            int vertex_idx0 = triangles_indices[aux];
            int vertex_idx1 = triangles_indices[aux + 1];
            int vertex_idx2 = triangles_indices[aux + 2];

            float wA = b2;
            float wB = b0;
            float wC = b1;

            for (int ch = 0; ch < CHANNELS; ++ch) {
                float c0 = features[vertex_idx0 * CHANNELS + ch];
                float c1 = features[vertex_idx1 * CHANNELS + ch];
                float c2 = features[vertex_idx2 * CHANNELS + ch];
                float interp = wA * c0 + wB * c1 + wC * c2;
                C[ch] += T_val * alpha * interp;
            }

            float depth_interp = wA * vertex_depth[vertex_idx0]
                                + wB * vertex_depth[vertex_idx1]
                                + wC * vertex_depth[vertex_idx2];
            D += depth_interp * blending_weight;

            float face_normal[3] = {con_o.x, con_o.y, con_o.z};
            for (int ch = 0; ch < 3; ch++) N[ch] += face_normal[ch] * blending_weight;

            if (effective_T_before > 0.5f) {
                median_depth = depth_interp;
                median_contributor = contributor;
                pixel_influence = j_id;
            }

            // ---- 6. Moment accumulation (alpha-weighted) ----
            surf_cov   += clipped_cov;
            surf_alpha += alpha;
            surf_m1.x  += alpha * m_center.x;
            surf_m1.y  += alpha * m_center.y;
            surf_m2.x  += alpha * m_secmom.x;
            surf_m2.y  += alpha * m_secmom.y;
            active_surface_id = current_surface;
            max_rank = (f_max_r > max_rank) ? f_max_r : max_rank;

            last_contributor = contributor;

            float eff_T = T_val * fmaxf(0.0f, 1.0f - surf_alpha);
            if (eff_T < 0.0001f) { done = true; continue; }
        }
    }

	// Final T_val contribution from the last surface (geometry not needed).
	T_val *= fmaxf(0.0f, 1.0f - surf_alpha);

    if (inside)
    {
        out_others[pix_id + 0 * H * W] = last_contributor;
        final_T[pix_id] = T_val;
        n_contrib[pix_id] = last_contributor;
        for (int ch = 0; ch < CHANNELS; ch++) {
            float px_color = C[ch] + T_val * bg_color[ch];
            out_color[ch * H * W + pix_id] = px_color;
            final_color[ch * H * W + pix_id] = px_color;
        }

        n_contrib[pix_id + H * W] = median_contributor;
        out_others[pix_id + DEPTH_OFFSET * H * W] = D;
        out_others[pix_id + ALPHA_OFFSET * H * W] = 1.0f - T_val;
        for (int ch = 0; ch < 3; ch++) out_others[pix_id + (NORMAL_OFFSET + ch) * H * W] = N[ch];
        out_others[pix_id + MIDDEPTH_OFFSET * H * W] = median_depth;
		// Store for backward's indirect-term access
        final_depth[pix_id] = D;
        for (int ch = 0; ch < 3; ch++) final_normal[ch * H * W + pix_id] = N[ch];
        out_others[pix_id + DISTORTION_OFFSET * H * W] = pixel_influence;
        // record-replay: per-pixel survivor count (== number of records for
        // this pixel). Drives the exclusive scan -> record_offsets that the host
        // scatter uses to place each record at offsets[pix] + (survivor index - 1).
        if (records_per_pixel != nullptr)
            records_per_pixel[pix_id] = face_hit_count;
    }
}

void FORWARD::render(
    const dim3 grid, dim3 block,
    const uint2* ranges,
    const uint32_t* point_list,
    int W, int H,
    const float2* normals,
    const float2* points_xy_image,
    const float* vertex_depth,
    const int* triangles_indices,
    const float* colors,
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
    uint32_t* record_keys)
{
    renderCUDA<NUM_CHANNELS> << <grid, block >> > (
        ranges,
        point_list,
        W, H,
        normals,
        points_xy_image,
        vertex_depth,
        triangles_indices,
        colors,
        conic_opacity,
        face_depth_range,
        tile_ccl_parent,
        p_image,
        final_T,
        n_contrib,
        bg_color,
        out_color,
        final_color,
        final_depth,
        final_normal,
        out_others,
        max_blending,
        was_rendered,
        records_per_pixel,
        record_out,
        g_count,
        record_capacity,
        record_keys
        );
}


// Add this to the FORWARD namespace implementation
void FORWARD::computeVertexColors(
    int V, int D, int M,
    const float* vertices,
    const float* shs,
    bool* clamped,
    float* rgb,
    float* vertex_depth,
    float* vertex_2d,
    const float* viewmatrix,
    const float* projmatrix,
    const glm::vec3* cam_pos)
{
    computeVertexColorsCUDA<<<(V + 255) / 256, 256>>>(
        V, D, M, vertices, shs, clamped, rgb, vertex_depth, vertex_2d,
        viewmatrix, projmatrix, cam_pos
    );
}

void FORWARD::preprocess(int P, int D, int M,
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
    float2* means2D,
    float4* conic_opacity,
    uint2* rect_min,
    uint2* rect_max,
    const dim3 grid,
    uint32_t* tiles_touched,
    int* face_back_facing,
    bool prefiltered,
    float sub_pixel_denom_thresh)
{
    preprocessCUDA<NUM_CHANNELS> << <(P + 255) / 256, 256 >> > (
        P, D, M,
        vertices,
        triangles_indices,
        vertex_weights,
        scaling,
        shs,
        clamped,
        colors_precomp,
        viewmatrix,
        projmatrix,
        cam_pos,
        W, H,
        tan_fovx, tan_fovy,
        focal_x, focal_y,
        radii,
        normals,
        p_w,
        p_image,
        indices,
        means2D,
        conic_opacity,
        rect_min,
        rect_max,
        grid,
        tiles_touched,
        face_back_facing,
        prefiltered,
        sub_pixel_denom_thresh
        );
}

void FORWARD::backfaceCull(
    int F,
    const int* tri_indices,
    const float* vertices_world,
    const glm::vec3* cam_pos,
    int* face_culled)
{
    backfaceCullCUDA<<<(F + 255) / 256, 256>>>(
        F, tri_indices, vertices_world, cam_pos, face_culled);
}

int FORWARD::buildEdgeTable(
    int F, int V_MAX,
    const int* tri_indices,
    int* edge_face_offset_out,
    int* edge_face_indices_out,
    int* face_edges_out,
    // Temp buffers (caller allocates)
    uint64_t* edge_keys,
    int* half_edge_face,
    int* segment_starts,
    int* segment_id)
{
    int N = F * 3;
    int blocks = (N + 255) / 256;

    // 1. Extract half-edges
    extractHalfEdgesCUDA<<<(F + 255) / 256, 256>>>(
        F, tri_indices, edge_keys, half_edge_face, (uint64_t)V_MAX);

    // 2. Group incident faces by edge.
    thrust::device_ptr<uint64_t> keys_ptr(edge_keys);
    thrust::device_ptr<int> face_ptr(half_edge_face);
    thrust::sort_by_key(keys_ptr, keys_ptr + N, face_ptr);

    // 3. Mark segment starts
    markEdgeStartsCUDA<<<blocks, 256>>>(N, edge_keys, segment_starts);

    // 4. Prefix sum → segment_id (0-based edge index per half-edge)
    thrust::device_ptr<int> starts_ptr(segment_starts);
    thrust::device_ptr<int> id_ptr(segment_id);
    thrust::inclusive_scan(starts_ptr, starts_ptr + N, id_ptr);
    // segment_id is 1-based after inclusive_scan of {1,0,0,1,0,...}
    // Convert to 0-based by subtracting 1
    thrust::transform(id_ptr, id_ptr + N, id_ptr, thrust::placeholders::_1 - 1);

    // Total unique edges
    int E;
    cudaMemcpy(&E, segment_id + N - 1, sizeof(int), cudaMemcpyDeviceToHost);
    E += 1;  // 0-based last id + 1

    // 5. Build CSR offsets
    buildCSRFromSegmentsCUDA<<<blocks, 256>>>(
        N, segment_id, segment_starts, edge_face_offset_out, E);

    // edge_face_indices = sorted_face_ids (already in CSR order)
    cudaMemcpy(edge_face_indices_out, half_edge_face, N * sizeof(int), cudaMemcpyDeviceToDevice);

    // 6. Build face→edge mapping
    buildFaceEdgeMapCUDA<<<blocks, 256>>>(
        N, segment_id, half_edge_face, edge_keys,
        tri_indices, face_edges_out, (uint64_t)V_MAX);

    return E;
}

void FORWARD::applyCulling(
    int F,
    const int* face_culled,
    int* radii,
    uint32_t* tiles_touched)
{
    applyCullingCUDA<<<(F + 255) / 256, 256>>>(F, face_culled, radii, tiles_touched);
}
