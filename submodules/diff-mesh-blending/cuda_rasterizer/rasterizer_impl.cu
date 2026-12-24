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

#include "rasterizer_impl.h"
#include <iostream>
#include <fstream>
#include <algorithm>
#include <climits>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <cuda.h>
#include <thrust/device_vector.h>
#include <thrust/device_ptr.h>
#include <thrust/sequence.h>
#include <thrust/fill.h>
#include "cuda_runtime.h"
#include "device_launch_parameters.h"
#include <cub/cub.cuh>
#include <cub/device/device_radix_sort.cuh>
#define GLM_FORCE_CUDA
#include <glm/glm.hpp>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

#include "auxiliary.h"
#include "auxiliary_poly.h"
#include "forward.h"
#include "backward.h"

// Buffers grow dynamically; the explicit INT_MAX guard protects 32-bit indices.

// Helper function to find the next-highest bit of the MSB
// on the CPU.
uint32_t getHigherMsb(uint32_t n)
{
    uint32_t msb = sizeof(n) * 4;
    uint32_t step = msb;
    while (step > 1)
    {
        step /= 2;
        if (n >> msb)
            msb += step;
        else
            msb -= step;
    }
    if (n >> msb)
        msb++;
    return msb;
}

// Wrapper method to call auxiliary coarse frustum containment test.
// Mark all triangles that pass it.
__global__ void checkFrustum(int P,
    const float* orig_points,
    const float* viewmatrix,
    const float* projmatrix,
    bool* present)
{
    auto idx = cg::this_grid().thread_rank();
    if (idx >= P)
        return;

    float3 p_view;
    present[idx] = in_frustum(idx, orig_points, viewmatrix, projmatrix, false, p_view);
}

// Generates one key/value pair for all Triangle / tile overlaps.
// Run once per Triangle (1:N mapping).
__global__ void duplicateWithKeys(
    int P,
    const float2* points_xy,
    const int2* face_depth_range,      // .x = min rank (sort key), .y = max rank
    const uint32_t* offsets,
    const float2* p_image,
    uint2* rect_min,
    uint2* rect_max,
    uint64_t* Triangle_keys_unsorted,
    uint32_t* Triangle_values_unsorted,
    int* radii,
    dim3 grid)
{
    auto idx = cg::this_grid().thread_rank();
    if (idx >= P)
        return;

    if (radii[idx] > 0)
    {    uint32_t off = (idx == 0) ? 0 : offsets[idx - 1];
        uint2 rect_min_conv = rect_min[idx];
        uint2 rect_max_conv = rect_max[idx];
        // Key = [ tile ID | min_rank (uint32 bits) ]. Non-negative ranks sort
        // front-to-back deterministically via uint32 bit pattern.
        uint32_t min_rank_bits = (uint32_t)face_depth_range[idx].x;
        for (int y = rect_min_conv.y; y < rect_max_conv.y; y++)
        {
            for (int x = rect_min_conv.x; x < rect_max_conv.x; x++)
            {
                uint64_t key = y * grid.x + x;
                key <<= 32;
                key |= min_rank_bits;
                Triangle_keys_unsorted[off] = key;
                Triangle_values_unsorted[off] = idx;
                off++;
            }
        }
    }
}

// Check keys to see if it is at the start/end of one tile's range in
// the full sorted list. If yes, write start/end of this tile.
// Run once per instanced (duplicated) Triangle ID.
__global__ void identifyTileRanges(int L, uint64_t* point_list_keys, uint2* ranges)
{
    auto idx = cg::this_grid().thread_rank();
    if (idx >= L)
        return;

    // Read tile ID from key. Update start/end of tile range if at limit.
    uint64_t key = point_list_keys[idx];
    uint32_t currtile = key >> 32;
    if (idx == 0)
        ranges[currtile].x = 0;
    else
    {
        uint32_t prevtile = point_list_keys[idx - 1] >> 32;
        if (currtile != prevtile)
        {
            ranges[prevtile].y = idx;
            ranges[currtile].x = idx;
        }
    }
    if (idx == L - 1)
        ranges[currtile].y = L;
}

// Mark triangles as visible/invisible, based on view frustum testing
void CudaRasterizer::Rasterizer::markVisible(
    int P,
    float* means3D,
    float* viewmatrix,
    float* projmatrix,
    bool* present)
{
    checkFrustum << <(P + 255) / 256, 256 >> > (
        P,
        means3D,
        viewmatrix, projmatrix,
        present);
}

CudaRasterizer::GeometryState CudaRasterizer::GeometryState::fromChunk(char*& chunk, size_t P, size_t total_nb_points, size_t V)
{
    GeometryState geom;
    geom.scan_size = 0;
    obtain(chunk, geom.vertex_depth_rank, V, 128);
    obtain(chunk, geom.face_depth_range, P, 128);
    obtain(chunk, geom.clamped, V * 3, 128);
    obtain(chunk, geom.internal_radii, P, 128);
    obtain(chunk, geom.means2D, P, 128);
    obtain(chunk, geom.conic_opacity, P, 128);
    obtain(chunk, geom.rgb, V * 3, 128);
    obtain(chunk, geom.tiles_touched, P, 128);
    cudaError_t scan_query = cub::DeviceScan::InclusiveSum(nullptr, geom.scan_size, geom.tiles_touched, geom.tiles_touched, P);
    if (scan_query != cudaSuccess)
    {
        fprintf(stderr,
            "[FWD-FATAL] GeometryState scan-size query failed for P=%zu: %s\n",
            P,
            cudaGetErrorString(scan_query));
        fflush(stderr);
        throw std::runtime_error("forward: GeometryState scan-size query failed");
    }
    // (SCAN_SIZE_CAP guard removed — scan temp is dynamically sized; oversize -> natural OOM.)
    obtain(chunk, geom.scanning_space, geom.scan_size, 128);
    obtain(chunk, geom.point_offsets, P, 128);
    obtain(chunk, geom.p_image, total_nb_points, 128);
    obtain(chunk, geom.indices, total_nb_points, 128);
    obtain(chunk, geom.normals, total_nb_points, 128);
    obtain(chunk, geom.p_w, total_nb_points, 128);
    obtain(chunk, geom.rect_min, P, 128);
    obtain(chunk, geom.rect_max, P, 128);
    obtain(chunk, geom.vertex_depth, V, 128);
    // Edge CSR (per-tile CCL): worst-case sizes
    obtain(chunk, geom.edge_face_offset, P * 3 + 1, 128);
    obtain(chunk, geom.edge_face_indices, P * 3, 128);
    obtain(chunk, geom.face_edges, P * 3, 128);

    return geom;
}

CudaRasterizer::ImageState CudaRasterizer::ImageState::fromChunk(char*& chunk, size_t N)
{
    ImageState img;
    obtain(chunk, img.accum_alpha, N * 3, 128);
    obtain(chunk, img.n_contrib, N * 2, 128);
    obtain(chunk, img.ranges, N, 128);
    obtain(chunk, img.final_color, NUM_CHANNELS * N, 128);
    obtain(chunk, img.final_depth, N, 128);
    obtain(chunk, img.final_normal, 3 * N, 128);
    return img;
}

CudaRasterizer::RecordState CudaRasterizer::RecordState::fromChunk(char*& chunk, size_t N, size_t num_records)
{
    RecordState rec;
    obtain(chunk, rec.record_offsets, N + 1, 128);
    obtain(chunk, rec.records, num_records > 0 ? num_records : 1, 128);
    return rec;
}

CudaRasterizer::BinningState CudaRasterizer::BinningState::fromChunk(char*& chunk, size_t P)
{
    BinningState binning;
    binning.sorting_size = 0;
    obtain(chunk, binning.point_list, P, 128);
    obtain(chunk, binning.point_list_unsorted, P, 128);
    obtain(chunk, binning.point_list_keys, P, 128);
    obtain(chunk, binning.point_list_keys_unsorted, P, 128);
    obtain(chunk, binning.tile_ccl_parent, P, 128);
    cudaError_t sort_query = cub::DeviceRadixSort::SortPairs(
        nullptr, binning.sorting_size,
        binning.point_list_keys_unsorted, binning.point_list_keys,
        binning.point_list_unsorted, binning.point_list, P);
    if (sort_query != cudaSuccess)
    {
        fprintf(stderr,
            "[FWD-FATAL] BinningState sort-size query failed for P=%zu: %s\n",
            P,
            cudaGetErrorString(sort_query));
        fflush(stderr);
        throw std::runtime_error("forward: BinningState sort-size query failed");
    }
    // (SORTING_SIZE_CAP guard removed — sort temp is dynamically sized; oversize -> natural OOM.)
    obtain(chunk, binning.list_sorting_space, binning.sorting_size, 128);
    return binning;
}

// Forward rendering procedure for differentiable rasterization
// of triangles.
// Scatter the race-ordered emit records into per-pixel-grouped,
// front-to-back order. dst = record_offsets[pix] + (per-pixel survivor index - 1).
// Bijective: within pixel p, keys 1..count map onto [offsets[p], offsets[p+1]).
__global__ void scatterRecordsCUDA(
    uint32_t num_records,
    const ContribRecord* __restrict__ scratch,
    const uint32_t* __restrict__ keys,
    const uint32_t* __restrict__ record_offsets,
    ContribRecord* __restrict__ out)
{
    uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_records) return;
    const ContribRecord rec = scratch[r];
    out[record_offsets[rec.pix_id] + (keys[r] - 1u)] = rec;
}

int CudaRasterizer::Rasterizer::forward(
    std::function<char* (size_t)> geometryBuffer,
    std::function<char* (size_t)> binningBuffer,
    std::function<char* (size_t)> imageBuffer,
    std::function<char* (size_t)> recordBuffer,
    const int P, const int V, int D, int M,
    const float* background,
    const int width, int height,
    const float* vertices,
    const int* triangles_indices,
    const float* vertex_weights,
    const int total_nb_points,
    const float* shs,
    const float* colors_precomp,
    float* scaling,
    const float* viewmatrix,
    const float* projmatrix,
    const float* cam_pos,
    const float tan_fovx, float tan_fovy,
    const bool prefiltered,
    float* out_color,
    float* out_others,
    float* max_blending,
    int* radii,
    int* was_rendered,
    int* num_records_out,
    bool debug,
    bool use_backface_culling,
    float sub_pixel_denom_thresh)
{
    if (P < 0 || V < 0 || total_nb_points < 0 || width <= 0 || height <= 0)
    {
        fprintf(stderr,
            "[FWD-FATAL] invalid rasterizer dimensions P=%d V=%d total_nb_points=%d width=%d height=%d\n",
            P,
            V,
            total_nb_points,
            width,
            height);
        fflush(stderr);
        throw std::runtime_error("forward: invalid rasterizer dimensions");
    }
    const float focal_y = height / (2.0f * tan_fovy);
    const float focal_x = width / (2.0f * tan_fovx);

    size_t chunk_size = required<GeometryState>(P, total_nb_points, V);
    // (GEOM_CHUNK_CAP guard removed — geometry buffer is dynamically sized; oversize -> natural OOM.)
    char* chunkptr = geometryBuffer(chunk_size);
    GeometryState geomState = GeometryState::fromChunk(chunkptr, P, total_nb_points, V);

    if (radii == nullptr)
    {
        radii = geomState.internal_radii;
    }

    dim3 tile_grid((width + BLOCK_X - 1) / BLOCK_X, (height + BLOCK_Y - 1) / BLOCK_Y, 1);
    dim3 block(BLOCK_X, BLOCK_Y, 1);

    // Dynamically resize image-based auxiliary buffers during training
    const size_t pixel_count = static_cast<size_t>(width) * static_cast<size_t>(height);
    size_t img_chunk_size = required<ImageState>(pixel_count);
    // (IMG_CHUNK_CAP guard removed — image buffer is dynamically sized; oversize -> natural OOM.)
    char* img_chunkptr = imageBuffer(img_chunk_size);
    ImageState imgState = ImageState::fromChunk(img_chunkptr, pixel_count);

    if (NUM_CHANNELS != 3 && colors_precomp == nullptr)
    {
        throw std::runtime_error("For non-RGB, provide precomputed Triangle colors!");
    }

    // Per-face orientation buffer (1 = back-facing in view). Written by
    // preprocess, consumed by perTileCCL to keep front/back in separate
    // surfaces (so fold layers don't merge).
    thrust::device_vector<int> face_back_facing_buf(P, 0);

    // Run preprocessing per-Triangle (transformation, bounding, conversion of SHs to RGB)
    CHECK_CUDA(FORWARD::preprocess(
        P, D, M,
        vertices,
        triangles_indices,
        vertex_weights,
        scaling,
        shs,
        geomState.clamped,
        colors_precomp,
        viewmatrix, projmatrix,
        (glm::vec3*)cam_pos,
        width, height,
        focal_x, focal_y,
        tan_fovx, tan_fovy,
        radii,
        geomState.normals,
        geomState.p_w,
        geomState.p_image,
        geomState.indices,
        geomState.means2D,
        geomState.conic_opacity,
        geomState.rect_min,
        geomState.rect_max,
        tile_grid,
        geomState.tiles_touched,
        thrust::raw_pointer_cast(face_back_facing_buf.data()),
        prefiltered,
        sub_pixel_denom_thresh
    ), debug)


    // Always call computeVertexColors (also computes vertex_depth). Skipping
    // it when colors_precomp != nullptr leaves vertex_depth uninitialized →
    // computeVertexDepthRank gets garbage → wrong front-to-back sort.
    FORWARD::computeVertexColors(
        V, D, M,
        vertices,
        shs,
        geomState.clamped,
        geomState.rgb,
        geomState.vertex_depth,
        /* vertex_2d = */ nullptr,
        viewmatrix,
        projmatrix,
        (glm::vec3*)cam_pos
    );

    // (1) Global sort of vertex_depth → per-vertex rank (int).
    // (2) Per-face min/max of ranks. face_min_rank also serves as the
    //     radix-sort key in duplicateWithKeys.
    FORWARD::computeVertexDepthRank(
        V,
        geomState.vertex_depth,
        geomState.vertex_depth_rank);
    FORWARD::computeFaceDepthRanks(
        P,
        triangles_indices,
        geomState.vertex_depth_rank,
        geomState.face_depth_range);

    // Build edge table (consumed by perTileCCL surface detection).
    if (P > 0)
    {
        int N = P * 3;

        thrust::device_vector<uint64_t> edge_keys(N);
        thrust::device_vector<int> segment_starts(N);
        thrust::device_vector<int> segment_id(N);

        int V_MAX = V + 1;
        FORWARD::buildEdgeTable(
            P, V_MAX, triangles_indices,
            geomState.edge_face_offset,
            geomState.edge_face_indices,       // sorted half-edge face ids
            geomState.face_edges,
            thrust::raw_pointer_cast(edge_keys.data()),
            geomState.edge_face_indices,       // same buffer: sort_by_key in place
            thrust::raw_pointer_cast(segment_starts.data()),
            thrust::raw_pointer_cast(segment_id.data()));
    }

    // Optional normal-based backface culling. When enabled, back-faces are
    // marked (radii=0, tiles_touched=0) and never enter point_list, so they
    // skip CCL and rendering entirely. Default false → both sides render and
    // perTileCCL partitions front/back into separate surfaces.
    if (use_backface_culling && P > 0)
    {
        thrust::device_vector<int> face_culled_buf(P, 0);
        FORWARD::backfaceCull(
            P,
            triangles_indices,
            vertices,
            (glm::vec3*)cam_pos,
            thrust::raw_pointer_cast(face_culled_buf.data()));
        FORWARD::applyCulling(
            P,
            thrust::raw_pointer_cast(face_culled_buf.data()),
            radii,
            geomState.tiles_touched);
    }

    // Compute prefix sum over full list of touched tile counts by triangles
    // E.g., [2, 3, 0, 2, 1] -> [2, 5, 5, 7, 8]
    CHECK_CUDA(cub::DeviceScan::InclusiveSum(geomState.scanning_space, geomState.scan_size, geomState.tiles_touched, geomState.point_offsets, P), debug)

    // Retrieve total number of Triangle instances to launch and resize aux buffers.
    // Keep allocator inputs bounded: corrupt prefix sums otherwise widen into
    // enormous size_t requests inside PyTorch's CUDA allocator.
    uint32_t num_rendered_u = 0;
    const uint64_t tile_grid_max = static_cast<uint64_t>(tile_grid.x) * static_cast<uint64_t>(tile_grid.y);
    const uint64_t hard_cap = static_cast<uint64_t>(P) * tile_grid_max;
    if (P > 0)
    {
        CHECK_CUDA(cudaMemcpy(&num_rendered_u, geomState.point_offsets + P - 1, sizeof(uint32_t), cudaMemcpyDeviceToHost), debug);
    }
    if (num_rendered_u > hard_cap)
        throw std::runtime_error("Invalid face-tile count");
    // The hash table needs a power of two at least twice the number of pairs.
    if (num_rendered_u > (1u << 30))
        throw std::runtime_error("Too many face-tile pairs for the 32-bit hash table");
    int num_rendered = static_cast<int>(num_rendered_u);

    size_t binning_chunk_size = required<BinningState>(num_rendered);
    char* binning_chunkptr = binningBuffer(binning_chunk_size);
    BinningState binningState = BinningState::fromChunk(binning_chunkptr, num_rendered);

    // For each instance to be rendered, produce adequate [ tile | depth ] key
    // and corresponding dublicated Triangle indices to be sorted
    duplicateWithKeys << <(P + 255) / 256, 256 >> > (
        P,
        geomState.means2D,
        geomState.face_depth_range,
        geomState.point_offsets,
        geomState.p_image,
        geomState.rect_min,
        geomState.rect_max,
        binningState.point_list_keys_unsorted,
        binningState.point_list_unsorted,
        radii,
        tile_grid)
    CHECK_CUDA(, debug)

    int bit = getHigherMsb(tile_grid.x * tile_grid.y);

    // Sort complete list of (duplicated) Triangle indices by keys
    CHECK_CUDA(cub::DeviceRadixSort::SortPairs(
        binningState.list_sorting_space,
        binningState.sorting_size,
        binningState.point_list_keys_unsorted, binningState.point_list_keys,
        binningState.point_list_unsorted, binningState.point_list,
        num_rendered, 0, 32 + bit), debug)

    CHECK_CUDA(cudaMemset(imgState.ranges, 0, tile_grid.x * tile_grid.y * sizeof(uint2)), debug);

    // Identify start and end of per-tile workloads in sorted list
    if (num_rendered > 0)
        identifyTileRanges << <(num_rendered + 255) / 256, 256 >> > (
            num_rendered,
            binningState.point_list_keys,
            imgState.ranges);
    CHECK_CUDA(, debug)

    // Label connected faces within each tile.
    if (num_rendered > 0) {
        int num_tiles = tile_grid.x * tile_grid.y;
        uint32_t ccl_H = 1u;
        while ((size_t)ccl_H < (size_t)num_rendered * 2ULL) ccl_H <<= 1;
        thrust::device_vector<uint64_t> ccl_ht_key(ccl_H);
        thrust::device_vector<int> ccl_ht_val(ccl_H);
        FORWARD::perTileCCL(
            num_tiles,
            num_rendered,
            binningState.point_list_keys,
            imgState.ranges,
            binningState.point_list,
            geomState.edge_face_offset,
            geomState.edge_face_indices,
            geomState.face_edges,
            thrust::raw_pointer_cast(face_back_facing_buf.data()),
            binningState.tile_ccl_parent,
            thrust::raw_pointer_cast(ccl_ht_key.data()),
            thrust::raw_pointer_cast(ccl_ht_val.data()),
            ccl_H);
    }

    // Let each tile blend its range of triangles independently in parallel
    const float* feature_ptr = colors_precomp != nullptr ? colors_precomp : geomState.rgb;

    // The single real render emits each surviving (face,pixel) into a scratch buffer
    // at an atomically-claimed slot (race order), recording its per-pixel survivor
    // index in record_keys and the per-pixel survivor count in records_per_pixel.
    // A host exclusive scan gives per-pixel offsets; scatterRecordsCUDA then places
    // each record at offsets[pix]+key-1 (per-pixel-grouped, front-to-back). The
    // backward replays directly (no backward re-render). Scratch capacity is a
    // self-tuning high-water mark; on the rare overflow we grow + reset side effects
    // (was_rendered, g_count, counts) and re-run the render (idempotent: image
    // outputs are per-pixel assignments, max_blending is atomicMax).
    thrust::device_vector<uint32_t> records_per_pixel(pixel_count, 0u);
    thrust::device_vector<uint32_t> g_count(1, 0u);

    static size_t s_rec_hwm = 0;                       // per-process running max of num_records
    size_t cap = s_rec_hwm + s_rec_hwm / 8;            // +12.5% margin over the running max
    if (cap < (size_t)num_rendered) cap = (size_t)num_rendered;   // first-call / growth floor
    if (cap < 1) cap = 1;
    thrust::device_vector<ContribRecord> record_scratch(cap);
    thrust::device_vector<uint32_t> record_keys(cap);

    uint32_t num_records = 0;
    for (int attempt = 0; attempt < 2; ++attempt) {
        CHECK_CUDA(FORWARD::render(
            tile_grid, block, imgState.ranges, binningState.point_list, width, height,
            geomState.normals, geomState.means2D, geomState.vertex_depth,
            triangles_indices, feature_ptr, geomState.conic_opacity, geomState.face_depth_range,
            binningState.tile_ccl_parent, geomState.p_image,
            imgState.accum_alpha, imgState.n_contrib, background, out_color,
            imgState.final_color, imgState.final_depth, imgState.final_normal,
            out_others, max_blending, was_rendered,
            thrust::raw_pointer_cast(records_per_pixel.data()),
            thrust::raw_pointer_cast(record_scratch.data()),
            thrust::raw_pointer_cast(g_count.data()),
            (uint32_t)cap,
            thrust::raw_pointer_cast(record_keys.data())), debug)
        CHECK_CUDA(cudaMemcpy(&num_records, thrust::raw_pointer_cast(g_count.data()),
            sizeof(uint32_t), cudaMemcpyDeviceToHost), debug)
        if ((size_t)num_records <= cap) break;
        // Overflow: grow + reset, then re-run the (idempotent) render.
        cap = (size_t)num_records + (size_t)num_records / 8;
        record_scratch.resize(cap); record_keys.resize(cap);
        CHECK_CUDA(cudaMemset(was_rendered, 0, (size_t)(P > 0 ? P : 1) * sizeof(int)), debug)
        thrust::fill(g_count.begin(), g_count.end(), 0u);
        records_per_pixel.assign(pixel_count, 0u);
    }
    if ((size_t)num_records > s_rec_hwm) s_rec_hwm = num_records;

    // Exclusive scan of per-pixel counts -> dev_offsets[0]=0 .. [pixel_count]=num_records.
    thrust::device_vector<uint32_t> dev_offsets(pixel_count + 1, 0u);
    {
        size_t scan_bytes = 0;
        cub::DeviceScan::InclusiveSum(nullptr, scan_bytes,
            thrust::raw_pointer_cast(records_per_pixel.data()),
            thrust::raw_pointer_cast(dev_offsets.data()) + 1, (int)pixel_count);
        thrust::device_vector<char> scan_tmp(scan_bytes);
        CHECK_CUDA(cub::DeviceScan::InclusiveSum(
            thrust::raw_pointer_cast(scan_tmp.data()), scan_bytes,
            thrust::raw_pointer_cast(records_per_pixel.data()),
            thrust::raw_pointer_cast(dev_offsets.data()) + 1, (int)pixel_count), debug)
    }

    // Allocate the threaded RecordState (record_offsets[N+1] + records[num_records])
    // and copy the offsets in.
    size_t record_chunk_size = required<RecordState>(pixel_count, (size_t)num_records);
    char* record_chunkptr = recordBuffer(record_chunk_size);
    RecordState recState = RecordState::fromChunk(record_chunkptr, pixel_count, (size_t)num_records);
    CHECK_CUDA(cudaMemcpy(recState.record_offsets,
        thrust::raw_pointer_cast(dev_offsets.data()),
        (pixel_count + 1) * sizeof(uint32_t), cudaMemcpyDeviceToDevice), debug)

    // Scatter the race-ordered scratch records into per-pixel-grouped order.
    if (num_records > 0) {
        scatterRecordsCUDA<<<((int)num_records + 255) / 256, 256>>>(
            num_records,
            thrust::raw_pointer_cast(record_scratch.data()),
            thrust::raw_pointer_cast(record_keys.data()),
            recState.record_offsets,
            recState.records);
        CHECK_CUDA(, debug)
    }

    if (num_records_out != nullptr) *num_records_out = (int)num_records;
    return num_rendered;
}

// Produce necessary gradients for optimization, corresponding
// to forward render pass
void CudaRasterizer::Rasterizer::backward(
    const int P, const int V, int D, int M, int R,
    const float* background,
    const int width, int height,
    const float* vertices,
    const int* triangles_indices,
    const float* vertex_weights,
    const int total_nb_points,
    const float* shs,
    const float* colors_precomp,
    const float* viewmatrix,
    const float* projmatrix,
    const float* campos,
    const float tan_fovx, float tan_fovy,
    const int* radii,
    char* geom_buffer,
    char* binning_buffer,
    char* img_buffer,
    char* record_buffer,
    int num_records,
    const float* dL_dpix,
    const float* dL_depths,
    float* dL_dmeans2D,
    float* dL_dnormal3D,
    float* dL_dvertices3D,
    float* dL_dvertice_weights,
    float* dL_dnormals,
    float* dL_doffsets,
    float* dL_dopacity,
    float* dL_dcolor,
    float* dL_dsh,
    float* dL_dpoints2D,
    float* dL_dvertice_depth,
    bool debug)
{
    GeometryState geomState = GeometryState::fromChunk(geom_buffer, P, total_nb_points, V);
    ImageState imgState = ImageState::fromChunk(img_buffer, width * height);

    if (radii == nullptr)
    {
        radii = geomState.internal_radii;
    }

    const float focal_y = height / (2.0f * tan_fovy);
    const float focal_x = width / (2.0f * tan_fovx);

    // Compute loss gradients w.r.t. 2D mean position, conic matrix,
    // opacity and RGB of triangles from per-pixel loss gradients.
    // If we were given precomputed colors and not SHs, use them.
    const float* color_ptr = (colors_precomp != nullptr) ? colors_precomp : geomState.rgb;

    // ---- replay the records emitted by the forward ----
    // The forward already emitted one ContribRecord per surviving (face,pixel) into
    // the threaded RecordState (record_offsets[N+1] + records[num_records]); replay
    // them directly in the 2 sweeps — no backward re-render. sweep1 = per-pixel
    // surface indirect term K_s, sweep2 = per-record gradient scatter.
    {
        const size_t pixel_count = (size_t)width * (size_t)height;
        RecordState recState = RecordState::fromChunk(record_buffer, pixel_count, (size_t)num_records);
        thrust::device_vector<float> record_K_s(num_records > 0 ? num_records : 1, 0.0f);
        thrust::device_vector<float> record_scb(num_records > 0 ? num_records : 1, 0.0f);
        thrust::device_vector<float> record_gm(num_records > 0 ? num_records : 1, 0.0f);
        BACKWARD::renderSparse(
            width, height, (uint32_t)num_records, background, recState.records, recState.record_offsets,
            thrust::raw_pointer_cast(record_K_s.data()), thrust::raw_pointer_cast(record_scb.data()),
            thrust::raw_pointer_cast(record_gm.data()),
            geomState.p_image, geomState.normals, geomState.conic_opacity,
            triangles_indices, geomState.vertex_depth, color_ptr,
            imgState.final_color, imgState.final_depth, imgState.final_normal,
            imgState.accum_alpha, imgState.n_contrib,
            dL_dpix, dL_depths, dL_dopacity, dL_dnormal3D, dL_dcolor, dL_dpoints2D, dL_dvertice_depth);
    }


    // Depth and its gradients are needed even when Python supplies RGB.
    CHECK_CUDA(BACKWARD::computeVertexColorGradients(
        V, D, M,
        width, height,
        viewmatrix,
        projmatrix,
        geomState.p_w,
        vertices,
        shs,
        geomState.clamped,
        (glm::vec3*)campos,
        dL_dcolor,  // From render output
        dL_dpoints2D,
        (glm::vec3*)dL_dvertices3D,
        dL_dsh,
        dL_dvertice_depth
    ), debug)

    // Convert dL_dpoints2D → dL_dvertices3D via projection jacobian (always runs)
    CHECK_CUDA(BACKWARD::convertPoints2DToVertices3D(
        V, vertices, projmatrix, width, height,
        dL_dpoints2D, (glm::vec3*)dL_dvertices3D
    ), debug)

    // Take care of the rest of preprocessing. Was the precomputed covariance
    // given to us or a scales/rot pair? If precomputed, pass that. If not,
    // use the one we computed ourselves.
    CHECK_CUDA(BACKWARD::preprocess(P, D, M,
        vertices,
        triangles_indices,
        vertex_weights,
        width, height,
        radii,
        shs,
        geomState.clamped,
        viewmatrix,
        projmatrix,
        geomState.means2D,
        geomState.p_w,
        geomState.p_image,
        geomState.indices,
        focal_x, focal_y,
        tan_fovx, tan_fovy,
        (glm::vec3*)campos,
        (glm::vec3*)dL_dvertices3D,
        (float*)dL_dvertice_weights,
        (float2*)dL_dnormals,
        dL_doffsets,
        (float3*)dL_dmeans2D,
        dL_dopacity,
        dL_dnormal3D,
        dL_dcolor,
        dL_dsh
        ), debug)
}
