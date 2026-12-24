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
#include <cstdint>
#include <cstddef>
#pragma once

#include <iostream>
#include <vector>
#include "rasterizer.h"
#include <cuda_runtime_api.h>

// Forward declaration only — RecordState holds a ContribRecord*, so the full type
// is not needed here. Including config.h here would leak its `#define NUM_CHANNELS 3`
// ahead of <cub/cub.cuh> in rasterizer_impl.cu and break CUB's DeviceHistogram
// (NUM_CHANNELS is one of its template parameters). The .cu gets the full
// ContribRecord definition via auxiliary.h, which is included after the cub headers.
struct ContribRecord;

namespace CudaRasterizer
{
    template <typename T>
    static void obtain(char*& chunk, T*& ptr, std::size_t count, std::size_t alignment)
    {
        std::size_t offset = (reinterpret_cast<std::uintptr_t>(chunk) + alignment - 1) & ~(alignment - 1);
        ptr = reinterpret_cast<T*>(offset);
        chunk = reinterpret_cast<char*>(ptr + count);
    }

    struct GeometryState
    {
        size_t scan_size;
        // Per-vertex rank (vertex_depth sorted, 0 = nearest, V-1 = farthest)
        int* vertex_depth_rank;
        // Per-face (min, max) of vertex_depth_rank packed as int2:
        //   .x = min rank (serves as radix-sort key via uint32 bit pattern)
        //   .y = max rank
        // Both used by surface connectivity test; single 8-byte load per face.
        int2* face_depth_range;
        char* scanning_space;
        bool* clamped;
        int* internal_radii;
        float2* means2D;
        float4* conic_opacity;
        float* rgb;
        uint32_t* point_offsets;
        uint32_t* tiles_touched;


        float* p_w;
        float2* p_image;
        int* indices;

        float2* normals;

        uint2* rect_min;
        uint2* rect_max;

        float* vertex_depth;

        // Edge CSR (per-tile CCL). Persistent across forward+backward
        // so render kernels can reconstruct per-tile connectivity.
        //   edge_face_offset[E+1]     : CSR start for each unique edge
        //   edge_face_indices[F*3]    : sorted half-edge face ids
        //   face_edges[F*3]           : per-face 3 edge indices
        // Allocated at worst-case F*3+1 / F*3 / F*3.
        int* edge_face_offset;
        int* edge_face_indices;
        int* face_edges;

        static GeometryState fromChunk(char*& chunk, size_t P, size_t total_nb_points, size_t V);
    };

    struct ImageState
    {
        uint2* ranges;
        uint32_t* n_contrib;
        float* accum_alpha;
        float* final_color;
        // Per-pixel final depth/normal from forward; consumed by backward's
        // indirect-term computation for depth/normal (via (accum − final)/(1−α)).
        float* final_depth;
        float* final_normal;  // 3 * N

        static ImageState fromChunk(char*& chunk, size_t N);
    };

    // record-replay threading: the per-(face,pixel) contribution records +
    // per-pixel offsets are carried forward->backward via a dedicated resizable
    // buffer (same mechanism as geom/binning/img), so the backward replays without
    // re-emitting. Layout: record_offsets[N+1] then records[num_records].
    struct RecordState
    {
        uint32_t* record_offsets;   // [N+1] exclusive scan of per-pixel survivor counts
        ContribRecord* records;     // [num_records] grouped by pixel, front-to-back

        static RecordState fromChunk(char*& chunk, size_t N, size_t num_records);
    };

    struct BinningState
    {
        size_t sorting_size;
        uint64_t* point_list_keys_unsorted;
        uint64_t* point_list_keys;
        uint32_t* point_list_unsorted;
        uint32_t* point_list;
        // per-tile CCL parent in global memory. Per-tile slice is
        // `tile_ccl_parent + range.x`, size = range.y - range.x. Union-find
        // roots are local indices into point_list[range.x..range.y], so this
        // supports tiles of arbitrary size (no shared-memory fixed cap).
        int* tile_ccl_parent;
        char* list_sorting_space;

        static BinningState fromChunk(char*& chunk, size_t P);
    };

    template <typename T>
    size_t required(size_t P, size_t total_nb_points = 0, size_t V = 0);

    // General case for states that don't need `total_nb_points`
    template<typename T>
    size_t required(size_t P, size_t total_nb_points, size_t V)
    {
        char* size = nullptr;
        T::fromChunk(size, P);
        return ((size_t)size) + 128;
    }

    // Specialization for GeometryState
    template<>
    size_t required<GeometryState>(size_t P, size_t total_nb_points, size_t V)
    {
        char* size = nullptr;
        GeometryState::fromChunk(size, P, total_nb_points, V);
        return ((size_t)size) + 128;
    }

    // Specialization for RecordState (P reused as N pixels, total_nb_points as num_records)
    template<>
    size_t required<RecordState>(size_t P, size_t total_nb_points, size_t V)
    {
        char* size = nullptr;
        RecordState::fromChunk(size, P, total_nb_points);
        return ((size_t)size) + 128;
    }
};
