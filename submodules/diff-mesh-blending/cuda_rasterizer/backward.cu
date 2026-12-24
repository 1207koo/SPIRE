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

#include "backward.h"
#include "auxiliary.h"
#include "auxiliary_poly.h"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
namespace cg = cooperative_groups;

__device__ void circumcenter_backward(float3 A, float3 B, float3 C, float3 dU, float3* dA, float3* dB, float3* dC) {
    // Forward recomputation
    float3 AB = make_float3(B.x-A.x, B.y-A.y, B.z-A.z);
    float3 AC = make_float3(C.x-A.x, C.y-A.y, C.z-A.z);

    float3 N = make_float3(
        AB.y*AC.z - AB.z*AC.y,
        AB.z*AC.x - AB.x*AC.z,
        AB.x*AC.y - AB.y*AC.x
    );

    float AB2 = dot_float3(AB, AB);
    float AC2 = dot_float3(AC, AC);
    float denom = 2.0f * dot_float3(N, N);
    float inv_denom = 1.0f / denom;

    // Backward pass
    float3 term_sum = make_float3(
        (N.y*AB.z - N.z*AB.y)*AC2 + (AC.y*N.z - AC.z*N.y)*AB2,
        (N.z*AB.x - N.x*AB.z)*AC2 + (AC.z*N.x - AC.x*N.z)*AB2,
        (N.x*AB.y - N.y*AB.x)*AC2 + (AC.x*N.y - AC.y*N.x)*AB2
    );

    // Gradient through U = term_sum / denom
    float3 dterm_sum = scale_float3(dU, inv_denom);
    float ddenom = -dot_float3(term_sum, dU) / (denom*denom);

    // Intermediate gradients
    float dAB2 = 0.0f, dAC2 = 0.0f;
    float3 dN = make_float3(0,0,0);
    float3 dAB = make_float3(0,0,0);
    float3 dAC = make_float3(0,0,0);

    // Backprop through term_sum components
    for (int i = 0; i < 2; i++) {
        float3 cross_vec = (i == 0) ?
            make_float3(N.y*AB.z - N.z*AB.y, N.z*AB.x - N.x*AB.z, N.x*AB.y - N.y*AB.x) :
            make_float3(AC.y*N.z - AC.z*N.y, AC.z*N.x - AC.x*N.z, AC.x*N.y - AC.y*N.x);

        float scalar = (i == 0) ? AC2 : AB2;
        float3 dcross_vec = scale_float3(dterm_sum, scalar);
        float dscalar = dot_float3(dterm_sum, cross_vec);

        if (i == 0) dAC2 += dscalar;
        else dAB2 += dscalar;

        // Cross product gradients
        if (i == 0) {
            dN = add_float3(dN, cross_float3(AB, dcross_vec));
            dAB = add_float3(dAB, cross_float3(dcross_vec, N));
        } else {
            dAC = add_float3(dAC, cross_float3(N, dcross_vec));
            dN = add_float3(dN, cross_float3(dcross_vec, AC));
        }
    }

    // Gradient through |N|^2
    dN = add_float3(dN, scale_float3(N, 2.0f * ddenom * 2.0f));

    // Gradient through N = cross(AB, AC)
    dAB = add_float3(dAB, cross_float3(AC, dN));
    dAC = add_float3(dAC, cross_float3(dN, AB));

    // Gradients through squared lengths
    dAB = add_float3(dAB, scale_float3(AB, 2.0f * dAB2));
    dAC = add_float3(dAC, scale_float3(AC, 2.0f * dAC2));

    // Final vertex gradients
    *dA = add_float3(scale_float3(dAB, -1.0f), scale_float3(dAC, -1.0f));
    *dB = dAB;
    *dC = dAC;
    *dA = add_float3(*dA, dU);
}

// Backward pass for conversion of spherical harmonics to RGB for
// each Triangle.
__device__ void computeColorFromSH(int idx, int deg, int max_coeffs, const glm::vec3 means, glm::vec3 campos, const float* shs, const bool* clamped, const glm::vec3* dL_dcolor, glm::vec3* dL_dvertices3D, glm::vec3* dL_dshs)
{
    // Compute intermediate values, as it is done during forward
    glm::vec3 pos = means;
    glm::vec3 dir_orig = pos - campos;
    glm::vec3 dir = dir_orig / glm::length(dir_orig);

    glm::vec3* sh = ((glm::vec3*)shs) + idx * max_coeffs;

    // Use PyTorch rule for clamping: if clamping was applied,
    // gradient becomes 0.
    glm::vec3 dL_dRGB = dL_dcolor[idx];
    dL_dRGB.x *= clamped[3 * idx + 0] ? 0 : 1;
    dL_dRGB.y *= clamped[3 * idx + 1] ? 0 : 1;
    dL_dRGB.z *= clamped[3 * idx + 2] ? 0 : 1;


    glm::vec3 dRGBdx(0, 0, 0);
    glm::vec3 dRGBdy(0, 0, 0);
    glm::vec3 dRGBdz(0, 0, 0);
    float x = dir.x;
    float y = dir.y;
    float z = dir.z;

    // Target location for this Triangle to write SH gradients to
    glm::vec3* dL_dsh = dL_dshs + idx * max_coeffs;

    // No tricks here, just high school-level calculus.
    float dRGBdsh0 = SH_C0;
    dL_dsh[0] = dRGBdsh0 * dL_dRGB;
    if (deg > 0)
    {
        float dRGBdsh1 = -SH_C1 * y;
        float dRGBdsh2 = SH_C1 * z;
        float dRGBdsh3 = -SH_C1 * x;
        dL_dsh[1] = dRGBdsh1 * dL_dRGB;
        dL_dsh[2] = dRGBdsh2 * dL_dRGB;
        dL_dsh[3] = dRGBdsh3 * dL_dRGB;

        dRGBdx = -SH_C1 * sh[3];
        dRGBdy = -SH_C1 * sh[1];
        dRGBdz = SH_C1 * sh[2];

        if (deg > 1)
        {
            float xx = x * x, yy = y * y, zz = z * z;
            float xy = x * y, yz = y * z, xz = x * z;

            float dRGBdsh4 = SH_C2[0] * xy;
            float dRGBdsh5 = SH_C2[1] * yz;
            float dRGBdsh6 = SH_C2[2] * (2.f * zz - xx - yy);
            float dRGBdsh7 = SH_C2[3] * xz;
            float dRGBdsh8 = SH_C2[4] * (xx - yy);
            dL_dsh[4] = dRGBdsh4 * dL_dRGB;
            dL_dsh[5] = dRGBdsh5 * dL_dRGB;
            dL_dsh[6] = dRGBdsh6 * dL_dRGB;
            dL_dsh[7] = dRGBdsh7 * dL_dRGB;
            dL_dsh[8] = dRGBdsh8 * dL_dRGB;

            dRGBdx += SH_C2[0] * y * sh[4] + SH_C2[2] * 2.f * -x * sh[6] + SH_C2[3] * z * sh[7] + SH_C2[4] * 2.f * x * sh[8];
            dRGBdy += SH_C2[0] * x * sh[4] + SH_C2[1] * z * sh[5] + SH_C2[2] * 2.f * -y * sh[6] + SH_C2[4] * 2.f * -y * sh[8];
            dRGBdz += SH_C2[1] * y * sh[5] + SH_C2[2] * 2.f * 2.f * z * sh[6] + SH_C2[3] * x * sh[7];

            if (deg > 2)
            {
                float dRGBdsh9 = SH_C3[0] * y * (3.f * xx - yy);
                float dRGBdsh10 = SH_C3[1] * xy * z;
                float dRGBdsh11 = SH_C3[2] * y * (4.f * zz - xx - yy);
                float dRGBdsh12 = SH_C3[3] * z * (2.f * zz - 3.f * xx - 3.f * yy);
                float dRGBdsh13 = SH_C3[4] * x * (4.f * zz - xx - yy);
                float dRGBdsh14 = SH_C3[5] * z * (xx - yy);
                float dRGBdsh15 = SH_C3[6] * x * (xx - 3.f * yy);
                dL_dsh[9] = dRGBdsh9 * dL_dRGB;
                dL_dsh[10] = dRGBdsh10 * dL_dRGB;
                dL_dsh[11] = dRGBdsh11 * dL_dRGB;
                dL_dsh[12] = dRGBdsh12 * dL_dRGB;
                dL_dsh[13] = dRGBdsh13 * dL_dRGB;
                dL_dsh[14] = dRGBdsh14 * dL_dRGB;
                dL_dsh[15] = dRGBdsh15 * dL_dRGB;

                dRGBdx += (
                    SH_C3[0] * sh[9] * 3.f * 2.f * xy +
                    SH_C3[1] * sh[10] * yz +
                    SH_C3[2] * sh[11] * -2.f * xy +
                    SH_C3[3] * sh[12] * -3.f * 2.f * xz +
                    SH_C3[4] * sh[13] * (-3.f * xx + 4.f * zz - yy) +
                    SH_C3[5] * sh[14] * 2.f * xz +
                    SH_C3[6] * sh[15] * 3.f * (xx - yy));

                dRGBdy += (
                    SH_C3[0] * sh[9] * 3.f * (xx - yy) +
                    SH_C3[1] * sh[10] * xz +
                    SH_C3[2] * sh[11] * (-3.f * yy + 4.f * zz - xx) +
                    SH_C3[3] * sh[12] * -3.f * 2.f * yz +
                    SH_C3[4] * sh[13] * -2.f * xy +
                    SH_C3[5] * sh[14] * -2.f * yz +
                    SH_C3[6] * sh[15] * -3.f * 2.f * xy);

                dRGBdz += (
                    SH_C3[1] * sh[10] * xy +
                    SH_C3[2] * sh[11] * 4.f * 2.f * yz +
                    SH_C3[3] * sh[12] * 3.f * (2.f * zz - xx - yy) +
                    SH_C3[4] * sh[13] * 4.f * 2.f * xz +
                    SH_C3[5] * sh[14] * (xx - yy));
            }
        }
    }

}


__global__ void computeVertexColorsCUDA(
    int V, int D, int M,
    int W, int H,
    const float* viewmatrix,
    const float* proj,
    const float* vertices,
    const float* shs,
    const bool* clamped,
    const glm::vec3* campos,
    const float* dL_dcolor,
    const float* dL_dpoints2D,
    glm::vec3* dL_dvertices3D,
    float* dL_dsh,
    const float* dL_dvertice_depth)
{

    auto idx = cg::this_grid().thread_rank();
    if (idx >= V)
        return;


    glm::vec3 vertex {
        vertices[3 * idx + 0],
        vertices[3 * idx + 1],
        vertices[3 * idx + 2]
    };

    // back‑prop its own color→SH and color→position
    if (M > 0) {
        computeColorFromSH(idx, D, M, vertex, *campos,
            shs,
            clamped,
            (glm::vec3*)dL_dcolor,
            (glm::vec3*)dL_dvertices3D,
            (glm::vec3*)dL_dsh
        );
    }

    float3 dL_ddepht = {0.0f, 0.0f, dL_dvertice_depth[idx]};
    float3 transposed_dL_ddepth = transformPoint4x3Transpose(dL_ddepht, viewmatrix);

    dL_dvertices3D[idx].x = transposed_dL_ddepth.x;
    dL_dvertices3D[idx].y = transposed_dL_ddepth.y;
    dL_dvertices3D[idx].z = transposed_dL_ddepth.z;

}


// Backward pass of the preprocessing steps, except
// for the covariance computation and inversion
// (those are handled by a previous kernel call)
template<int C>
__global__ void preprocessCUDA(
    int P, int D, int M,
    const float* vertices,
    const int* triangles_indices,
    const float* vertex_weights,
    int W, int H,
    const int* radii,
    const float* shs,
    const bool* clamped,
    const float* proj,
    const float* viewmatrix,
    float2* points_xy_image,
    float* p_w,
    float2* p_image,
    int* indices,
    const glm::vec3* campos,
    glm::vec3* dL_dvertices3D,
    float* dL_dvertice_weights,
    const float2* dL_dnormals,
    const float* dL_doffsets,
    float3* dL_dmean2D,
    float* dL_dopacity,
    float* dL_dnormal3D,
    float* dL_dcolor,
    float* dL_dsh)
{
    auto idx = cg::this_grid().thread_rank();

    if (idx >= P || !(radii[idx] > 0))
        return;


    const int cumsum_for_triangle = 3 * idx;;
    const int offset = 3 * cumsum_for_triangle;
    float3 center_triangle = {0.0f, 0.0f, 0.0f};
    float sum_x[MAX_NB_POINTS] = {0.0f};
    float sum_y[MAX_NB_POINTS] = {0.0f};
    float sum_z[MAX_NB_POINTS] = {0.0f};

    float min_weight = INFINITY;
    int id_lowest_weight = -1;
    for (int i = 0; i < 3; i++) {
        int vertex_index = triangles_indices[cumsum_for_triangle + i];

        center_triangle.x += vertices[3 * vertex_index];
        center_triangle.y += vertices[3 * vertex_index + 1];
        center_triangle.z += vertices[3 * vertex_index + 2];

        float weight = vertex_weights[vertex_index];

        if (weight < min_weight) {
            id_lowest_weight = vertex_index;
            min_weight = weight;
        }
    }

    float3 total_sum = {center_triangle.x, center_triangle.y, center_triangle.z};

    center_triangle.x /= 3;
    center_triangle.y /= 3;
    center_triangle.z /= 3;

    float3 p_view_triangle;
    if (!in_frustum_triangle(idx, center_triangle, viewmatrix, proj, false, p_view_triangle)){
        return;
    }

    // Initialize loss accumulators for normals and offsets
    float loss_points_x[MAX_NB_POINTS] = {0.0f};
    float loss_points_y[MAX_NB_POINTS] = {0.0f};


    for (int i = 0; i < 3; i++) {
        float dL_dnormal_x = dL_dnormals[cumsum_for_triangle + i].x;
        float dL_dnormal_y = dL_dnormals[cumsum_for_triangle + i].y;
        float dL_doffset = dL_doffsets[cumsum_for_triangle + i];

        float2 p1_conv = p_image[cumsum_for_triangle + i];
        float2 p2_conv = p_image[cumsum_for_triangle + (i + 1) % 3];

        // Calculate unnormalized normal components
        float nx = p2_conv.y - p1_conv.y;
        float ny = -(p2_conv.x - p1_conv.x);
        float norm = __fsqrt_rn(nx * nx + ny * ny);
        float inv_norm = 1.0f / norm;

        // Calculate normalized normal and offset
        float2 normal = {nx * inv_norm, ny * inv_norm};
        float offset = -(normal.x * p1_conv.x + normal.y * p1_conv.y);

        if (normal.x * points_xy_image[idx].x + normal.y * points_xy_image[idx].y + offset > 0) {
            dL_dnormal_x = -dL_dnormal_x;
            dL_dnormal_y = -dL_dnormal_y;
            dL_doffset = -dL_doffset;
        }

        // Add gradients from offset to normal gradients
        dL_dnormal_x += (-p1_conv.x) * dL_doffset;
        dL_dnormal_y += (-p1_conv.y) * dL_doffset;

        // Backprop through normalization
        float norm_sq = norm * norm;
        float inv_norm_cubed = 1.0f / (norm * norm_sq);
        float dL_dnx = (dL_dnormal_x * ny * ny - dL_dnormal_y * nx * ny) * inv_norm_cubed;
        float dL_dny = (-dL_dnormal_x * nx * ny + dL_dnormal_y * nx * nx) * inv_norm_cubed;

        // Compute gradients from unnormalized normal to points
        float2 dL_dp1_conv = {dL_dny, -dL_dnx}; // From ny: p1_conv.x, from nx: p1_conv.y
        float2 dL_dp2_conv = {-dL_dny, dL_dnx}; // From ny: p2_conv.x, from nx: p2_conv.y

        // Add gradients from offset to p1_conv
        dL_dp1_conv.x += (-normal.x) * dL_doffset;
        dL_dp1_conv.y += (-normal.y) * dL_doffset;

        loss_points_x[indices[cumsum_for_triangle + i]] += dL_dp1_conv.x;
        loss_points_y[indices[cumsum_for_triangle + i]] += dL_dp1_conv.y;

        loss_points_x[indices[cumsum_for_triangle + (i + 1) % 3]] += dL_dp2_conv.x;
        loss_points_y[indices[cumsum_for_triangle + (i + 1) % 3]] += dL_dp2_conv.y;
    }

    float3 dL_ddepht = {0.0f, 0.0f, dL_dmean2D[idx].x};
    float3 transposed_dL_ddepth = transformPoint4x3Transpose(dL_ddepht, viewmatrix);

    for (int i = 0; i < 3; i++) {

        int vertex_index = triangles_indices[cumsum_for_triangle + i];

        float mul1 = (proj[0] * vertices[3 * vertex_index] + proj[4] * vertices[3 * vertex_index + 1] + proj[8] * vertices[3 * vertex_index + 2] + proj[12]) * p_w[cumsum_for_triangle + i] * p_w[cumsum_for_triangle + i];
        float mul2 = (proj[1] * vertices[3 * vertex_index] + proj[5] * vertices[3 * vertex_index + 1] + proj[9] * vertices[3 * vertex_index + 2] + proj[13]) * p_w[cumsum_for_triangle + i] * p_w[cumsum_for_triangle + i];

        dL_dvertices3D[vertex_index].x += (proj[0] * p_w[cumsum_for_triangle + i] - proj[3] * mul1) * loss_points_x[i]  + (proj[1] * p_w[cumsum_for_triangle + i] - proj[3] * mul2) * loss_points_y[i] + transposed_dL_ddepth.x / 3;
        dL_dvertices3D[vertex_index].y += (proj[4] * p_w[cumsum_for_triangle + i] - proj[7] * mul1) * loss_points_x[i] + (proj[5] * p_w[cumsum_for_triangle + i] - proj[7] * mul2) * loss_points_y[i] + transposed_dL_ddepth.y / 3;
        dL_dvertices3D[vertex_index].z += (proj[8] * p_w[cumsum_for_triangle + i] - proj[11] * mul1) * loss_points_x[i] + (proj[9] * p_w[cumsum_for_triangle + i] - proj[11] * mul2) * loss_points_y[i] + transposed_dL_ddepth.z / 3;

    }


    // Calculate the normal of the Triangle
    float3 normal_cvx = {0.0f, 0.0f, 0.0f};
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
    float3 v1 = make_float3(p1.x - p0.x, p1.y - p0.y, p1.z - p0.z);
    float3 v2 = make_float3(p2.x - p0.x, p2.y - p0.y, p2.z - p0.z);
    float3 v3 = make_float3(p2.x - p1.x, p2.y - p1.y, p2.z - p1.z);

    float3 unnorm_ross_prod = make_float3(
        v1.y * v2.z - v1.z * v2.y,
        v1.z * v2.x - v1.x * v2.z,
        v1.x * v2.y - v1.y * v2.x
    );
    float3 cross_prod = transformVec4x3(unnorm_ross_prod, viewmatrix);

    float length = sqrtf(cross_prod.x*cross_prod.x + cross_prod.y*cross_prod.y + cross_prod.z*cross_prod.z);
    // mirror forward's max(length, 1e-12) normalization so the
    // grazing gate below sees the same cos as forward's cull (a face that
    // rendered must also pass here — set-inclusion invariant).
    length = max(length, 1e-12f);
    cross_prod.x /= length;
    cross_prod.y /= length;
    cross_prod.z /= length;
    normal_cvx = cross_prod;

    float3 p_view_triangle_ = transformPoint4x3(center_triangle, viewmatrix);
    // we normalize such that we have a unit vector and cos is between -1 and 1
    float length_viewpoint = sqrtf(p_view_triangle_.x*p_view_triangle_.x + p_view_triangle_.y*p_view_triangle_.y + p_view_triangle_.z*p_view_triangle_.z);
    length_viewpoint = max(length_viewpoint, 1e-4f);
    float3 normalized_camera_center;
    normalized_camera_center.x = p_view_triangle_.x / length_viewpoint;
    normalized_camera_center.y = p_view_triangle_.y / length_viewpoint;
    normalized_camera_center.z = p_view_triangle_.z / length_viewpoint;

    float3 dir = make_float3(
        normalized_camera_center.x * normal_cvx.x,
        normalized_camera_center.y * normal_cvx.y,
        normalized_camera_center.z * normal_cvx.z
    );

    float cos = -sumf3(dir);

    const float threshold = 0.001f;
    if (fabsf(cos) < threshold) {
        return;
    }


    atomicAdd(&dL_dvertice_weights[id_lowest_weight], dL_dopacity[idx]);


}

// ============================================================================
// First accumulate the transmittance gradient per surface in pixel order.
// Then differentiate the clipped geometry and color of each contribution in parallel.
// ============================================================================

template <uint32_t C>
__global__ void renderBackwardSweep1(
    int W, int H,
    const float* __restrict__ bg_color,
    const ContribRecord* __restrict__ records,
    const uint32_t* __restrict__ record_offsets,
    const float2* __restrict__ p_image,
    const float2* __restrict__ normals,
    const float4* __restrict__ conic_opacity,
    const int* __restrict__ triangles_indices,
    const float* __restrict__ vertex_depth,
    const float* __restrict__ colors,
    const float* __restrict__ final_color,
    const float* __restrict__ final_depth,
    const float* __restrict__ final_normal,
    const float* __restrict__ final_Ts,
    const float* __restrict__ dL_dpixels,
    const float* __restrict__ dL_depths,
    float* __restrict__ record_K_s,
    float* __restrict__ record_surf_cov_before,
    float* __restrict__ record_g_marginal)
{
    const uint32_t pix_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (pix_id >= (uint32_t)(W * H)) return;
    const uint32_t r0 = record_offsets[pix_id];
    const uint32_t r1 = record_offsets[pix_id + 1];
    if (r1 <= r0) return;

    const float2 pixf = { (float)(pix_id % (uint32_t)W), (float)(pix_id / (uint32_t)W) };

    float dL_dpix[C], F[C];
    #pragma unroll
    for (int ch = 0; ch < C; ch++) { dL_dpix[ch] = dL_dpixels[ch * H * W + pix_id]; F[ch] = final_color[ch * H * W + pix_id]; }
    const float D_final = final_depth[pix_id];
    float N_final[3]; for (int i = 0; i < 3; i++) N_final[i] = final_normal[i * H * W + pix_id];
    const float alpha_final = 1.0f - final_Ts[pix_id];
    const float dL_ddepth = dL_depths[DEPTH_OFFSET * H * W + pix_id];
    const float dL_daccum = dL_depths[ALPHA_OFFSET * H * W + pix_id];
    float dL_dnormal2D[3]; for (int i = 0; i < 3; i++) dL_dnormal2D[i] = dL_depths[(NORMAL_OFFSET + i) * H * W + pix_id];

    // double accumulators. K_s subtracts two O(1) fp32 sums built
    // from up to hundreds of terms and multiplies by inv <= 1e4; double
    // registers drop that cancellation noise floor by ~2^-29. Per-pixel
    // sequential loop -> registers only, no memory cost.
    double surf_cov = 0.0, surf_alpha = 0.0;
    double current_color[C] = {0}; double current_depth = 0.0, current_alpha = 0.0; double current_normal[3] = {0};
    uint32_t surf_start = r0;
    float cur_T_entry = 1.0f;   // T_val of the current surface's first record
    // Increasing one face's coverage removes the same area from the face
    // that fills the coverage budget. Each area carries its own opacity.
    float marginal_opacity = 0.0f;
    double dL_dalpha_marg = 0.0; bool has_marg = false;

    for (uint32_t r = r0; r < r1; r++) {
        const ContribRecord rec = records[r];
        const int j_id = rec.j_id_flags & CONTRIB_REC_JID_MASK;
        const bool surf_first = (rec.j_id_flags & CONTRIB_REC_SURFFIRST_BIT) != 0u;
        const float2 win_xy = { rec.win_x, rec.win_y };
        const float2 win_wh = { rec.win_w, rec.win_h };
        const float T_val = rec.T_val;

        // Close the PREVIOUS surface at a surf-first record.
        if (surf_first && r > r0) {
            const double sr = 1.0 - surf_alpha;
            double K_s = 0.0;
            if (sr > 1e-4) {
                const double inv = 1.0 / sr;
                #pragma unroll
                for (int ch = 0; ch < C; ch++) K_s += (current_color[ch] - (double)F[ch]) * inv * (double)dL_dpix[ch];
                K_s += (current_depth - (double)D_final) * inv * (double)dL_ddepth;
                K_s += (current_alpha - (double)alpha_final) * inv * (double)dL_daccum;
                #pragma unroll
                for (int ch = 0; ch < 3; ch++) K_s += (current_normal[ch] - (double)N_final[ch]) * inv * (double)dL_dnormal2D[ch];
            }
            const double g_M = has_marg ? marginal_opacity * (dL_dalpha_marg + K_s) : 0.0;
            for (uint32_t rr = surf_start; rr < r; rr++) { record_K_s[rr] = (float)K_s; record_g_marginal[rr] = (float)g_M; }
            surf_cov = 0.0; surf_alpha = 0.0; surf_start = r;
            dL_dalpha_marg = 0.0; has_marg = false;                        // reset for next surface
        }
        if (surf_first || r == r0) cur_T_entry = T_val;

        // Re-clip (NO Jacobian — same fn as forward) in the recorded window.
        const float opacity = conic_opacity[j_id].w;
        float2 tri_local[3], edge_n[3]; float edge_o[3];
        #pragma unroll
        for (int k = 0; k < 3; k++) {
            const float2 p = p_image[3 * j_id + k];
            tri_local[k] = { p.x - pixf.x, p.y - pixf.y };
            edge_n[k] = normals[3 * j_id + k];
            // pixel-local offset (mirror forward's edge_o_local).
            edge_o[k] = -(edge_n[k].x * tri_local[k].x + edge_n[k].y * tri_local[k].y);
        }
        const float2 rect_half = { win_wh.x * 0.5f, win_wh.y * 0.5f };
        float raw_cov; float2 color_point;
        if (rect_inside_triangle(win_xy, rect_half, edge_n, edge_o, 3)) {
            raw_cov = 1.0f; color_point = win_xy;
        } else {
            // Match the clipping arithmetic in both sweeps to limit cancellation error.
            float2 clipped[MAX_CLIP_VERTS];
            ClipJacobian s1_jacs[MAX_CLIP_VERTS];
            int n_clip = clip_triangle_to_rect_with_jacobian(tri_local, win_xy, rect_half, clipped, s1_jacs);
            if (n_clip < 3) { raw_cov = 0.0f; color_point = win_xy; }  // degenerate -> 0 contribution
            else {
                const float sa = shoelace_signed_area(clipped, n_clip);
                raw_cov = fabsf(sa) / (win_wh.x * win_wh.y);
                color_point = polygon_centroid(clipped, n_clip, sa);
            }
        }

        // Stamp the float-rounded value and reuse IT for clipped_cov so sweep2
        // (which reads the float buffer) recomputes bit-identical alpha.
        const float scb = (float)surf_cov;
        record_surf_cov_before[r] = scb;
        const float clipped_cov = fminf(raw_cov, fmaxf(0.0f, 1.0f - scb));
        const float alpha = fminf(1.0f, opacity * clipped_cov);
        const float weight = T_val * alpha;

        // Barycentric @ color_point -> interpolated color/depth (for accumulators).
        const float2 v0 = { tri_local[1].x - tri_local[0].x, tri_local[1].y - tri_local[0].y };
        const float2 v1 = { tri_local[2].x - tri_local[0].x, tri_local[2].y - tri_local[0].y };
        const float2 v2 = { color_point.x - tri_local[0].x, color_point.y - tri_local[0].y };
        const float denom = v0.x * v1.y - v1.x * v0.y;
        float invDen = 1.0f / fmaxf(fabsf(denom), 1e-7f); if (denom < 0) invDen = -invDen;
        const float b0 = (v2.x * v1.y - v1.x * v2.y) * invDen;
        const float b1 = (-v2.x * v0.y + v0.x * v2.y) * invDen;
        const float wA = 1.0f - b0 - b1, wB = b0, wC = b1;
        const int aux = 3 * j_id;
        const int vi0 = triangles_indices[aux], vi1 = triangles_indices[aux + 1], vi2 = triangles_indices[aux + 2];
        #pragma unroll
        for (int ch = 0; ch < C; ch++) {
            const float ic = wA * colors[vi0 * C + ch] + wB * colors[vi1 * C + ch] + wC * colors[vi2 * C + ch];
            current_color[ch] += (double)ic * (double)weight;
        }
        current_depth += (double)((wA * vertex_depth[vi0] + wB * vertex_depth[vi1] + wC * vertex_depth[vi2])) * (double)weight;
        current_alpha += (double)weight;
        #pragma unroll
        for (int ch = 0; ch < 3; ch++) current_normal[ch] += (double)((&conic_opacity[j_id].x)[ch]) * (double)weight;

        // the FIRST budget-clipped face in this surface is the marginal face M
        // (raw_cov > remaining ⇒ clipped_cov = remaining, it absorbs the residual budget). Cache
        // its DIRECT dL_dalpha so earlier faces subtract it. All records here
        // survived forward's alpha≥1/255 gate.
        // Only a clipped, NON-saturated M couples to the budget: if opacity*(1-scb) >= 1 the
        // marginal alpha is pinned at 1 and is insensitive to remaining_cov ⇒ no coupling (g_M=0).
        if (!has_marg && raw_cov > fmaxf(0.0f, 1.0f - scb) && opacity * fmaxf(0.0f, 1.0f - scb) < 1.0f) {
            double da = 0.0;
            #pragma unroll
            for (int ch = 0; ch < C; ch++) {
                const float icM = wA * colors[vi0 * C + ch] + wB * colors[vi1 * C + ch] + wC * colors[vi2 * C + ch];
                da += (double)(T_val * icM * dL_dpix[ch]);
            }
            da += (double)((wA * vertex_depth[vi0] + wB * vertex_depth[vi1] + wC * vertex_depth[vi2]) * T_val * dL_ddepth);
            da += (double)(T_val * dL_daccum);
            #pragma unroll
            for (int ch = 0; ch < 3; ch++) da += (double)(((&conic_opacity[j_id].x)[ch]) * T_val * dL_dnormal2D[ch]);
            dL_dalpha_marg = da; marginal_opacity = opacity; has_marg = true;
        }

        surf_cov += (double)clipped_cov;
        surf_alpha += (double)alpha;
    }

    // Close the FINAL surface — exact form. For the pixel's last
    // surface everything behind it is background only, and the exact limit of
    // (current - final)/sr is finite with the division cancelling:
    //   color:  (current_color - F)/sr = -T_final·bg/sr = -T_entry·bg
    //   depth/alpha/normal: current == final identically -> 0.
    {
        double K_s = 0.0;
        #pragma unroll
        for (int ch = 0; ch < C; ch++)
            K_s -= (double)cur_T_entry * (double)bg_color[ch] * (double)dL_dpix[ch];
        const double g_M = has_marg ? marginal_opacity * (dL_dalpha_marg + K_s) : 0.0;
        for (uint32_t rr = surf_start; rr < r1; rr++) { record_K_s[rr] = (float)K_s; record_g_marginal[rr] = (float)g_M; }
    }
}

template <uint32_t C>
__global__ void renderBackwardSweep2(
    int W, int H, uint32_t num_records,
    const ContribRecord* __restrict__ records,
    const float* __restrict__ record_K_s,
    const float* __restrict__ record_surf_cov_before,
    const float* __restrict__ record_g_marginal,
    const float2* __restrict__ p_image,
    const float2* __restrict__ normals,
    const float4* __restrict__ conic_opacity,
    const int* __restrict__ triangles_indices,
    const float* __restrict__ vertex_depth,
    const float* __restrict__ colors,
    const uint32_t* __restrict__ n_contrib,
    const float* __restrict__ dL_dpixels,
    const float* __restrict__ dL_depths,
    float* __restrict__ dL_dopacity,
    float* __restrict__ dL_dnormal3D,
    float* __restrict__ dL_dcolors,
    float* __restrict__ dL_dpoints2D,
    float* __restrict__ dL_dvertice_depth)
{
    const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= num_records) return;
    const ContribRecord rec = records[r];
    const uint32_t pix_id = (uint32_t)rec.pix_id;
    const int j_id = rec.j_id_flags & CONTRIB_REC_JID_MASK;
    const float T_val = rec.T_val;
    const float2 win_xy = { rec.win_x, rec.win_y };
    const float2 win_wh = { rec.win_w, rec.win_h };
    const float surf_cov_before = record_surf_cov_before[r];
    const float K_s = record_K_s[r];
    const float g_marginal = record_g_marginal[r];   // (0 for non-saturated surfaces)

    const float2 pixf = { (float)(pix_id % (uint32_t)W), (float)(pix_id / (uint32_t)W) };

    float dL_dpix[C];
    #pragma unroll
    for (int ch = 0; ch < C; ch++) dL_dpix[ch] = dL_dpixels[ch * H * W + pix_id];
    const float dL_ddepth = dL_depths[DEPTH_OFFSET * H * W + pix_id];
    const float dL_daccum = dL_depths[ALPHA_OFFSET * H * W + pix_id];
    float dL_dnormal2D[3]; for (int i = 0; i < 3; i++) dL_dnormal2D[i] = dL_depths[(NORMAL_OFFSET + i) * H * W + pix_id];
    const float dL_dmedian_depth = dL_depths[MIDDEPTH_OFFSET * H * W + pix_id];
    const int median_contributor = (int)n_contrib[pix_id + H * W];

    const float opacity = conic_opacity[j_id].w;

    float2 tri_local[3], edge_n[3]; float edge_o[3];
    #pragma unroll
    for (int k = 0; k < 3; k++) {
        const float2 p = p_image[3 * j_id + k];
        tri_local[k] = { p.x - pixf.x, p.y - pixf.y };
        edge_n[k] = normals[3 * j_id + k];
        // pixel-local offset (mirror forward's edge_o_local).
        edge_o[k] = -(edge_n[k].x * tri_local[k].x + edge_n[k].y * tri_local[k].y);
    }
    const float2 rect_half = { win_wh.x * 0.5f, win_wh.y * 0.5f };
    const float window_area = win_wh.x * win_wh.y;

    bool is_interior = false;
    float2 clipped[MAX_CLIP_VERTS];
    ClipJacobian clip_jacs[MAX_CLIP_VERTS];
    int n_clip = 0;
    float sa_sign = 1.0f;
    float sa_signed = 0.0f;   // kept for the exact centroid Jacobian
    float raw_cov;
    float2 color_point;
    if (rect_inside_triangle(win_xy, rect_half, edge_n, edge_o, 3)) {
        raw_cov = 1.0f; is_interior = true; color_point = win_xy;
    } else {
        n_clip = clip_triangle_to_rect_with_jacobian(tri_local, win_xy, rect_half, clipped, clip_jacs);
        if (n_clip < 3) { raw_cov = 0.0f; color_point = win_xy; }  // degenerate -> 0 contribution
        else {
            const float sa = shoelace_signed_area(clipped, n_clip);
            sa_sign = (sa >= 0.0f) ? 1.0f : -1.0f;
            sa_signed = sa;
            raw_cov = fabsf(sa) / window_area;
            color_point = polygon_centroid(clipped, n_clip, sa);
        }
    }

    const float remaining_cov = fmaxf(0.0f, 1.0f - surf_cov_before);
    const float clipped_cov = fminf(raw_cov, remaining_cov);
    const bool is_clipped = (raw_cov > remaining_cov);
    const float alpha_pre = opacity * clipped_cov;
    const float alpha = fminf(1.0f, alpha_pre);
    const bool alpha_saturated = (alpha_pre >= 1.0f);
    if (alpha < SPIRE_ALPHA_SKIP_THRESHOLD) return;   // mirror forward survivor gate
    const float weight = T_val * alpha;

    // Barycentric @ color_point.
    const float2 v0 = { tri_local[1].x - tri_local[0].x, tri_local[1].y - tri_local[0].y };
    const float2 v1 = { tri_local[2].x - tri_local[0].x, tri_local[2].y - tri_local[0].y };
    const float2 v2 = { color_point.x - tri_local[0].x, color_point.y - tri_local[0].y };
    const float denom = v0.x * v1.y - v1.x * v0.y;
    float invDen = 1.0f / fmaxf(fabsf(denom), 1e-7f); if (denom < 0) invDen = -invDen;
    const float b0 = (v2.x * v1.y - v1.x * v2.y) * invDen;
    const float b1 = (-v2.x * v0.y + v0.x * v2.y) * invDen;
    const float wA = 1.0f - b0 - b1, wB = b0, wC = b1;
    const int aux = 3 * j_id;
    const int vi0 = triangles_indices[aux], vi1 = triangles_indices[aux + 1], vi2 = triangles_indices[aux + 2];

    // dL_dalpha (DIRECT) = Σ_X T_val·X·dL_dX.
    float dL_dalpha = 0.0f;
    #pragma unroll
    for (int ch = 0; ch < C; ch++) {
        const float ic = wA * colors[vi0 * C + ch] + wB * colors[vi1 * C + ch] + wC * colors[vi2 * C + ch];
        dL_dalpha += T_val * ic * dL_dpix[ch];
    }
    const float depth_interp = wA * vertex_depth[vi0] + wB * vertex_depth[vi1] + wC * vertex_depth[vi2];
    dL_dalpha += depth_interp * T_val * dL_ddepth;
    dL_dalpha += T_val * dL_daccum;
    #pragma unroll
    for (int ch = 0; ch < 3; ch++) dL_dalpha += ((&conic_opacity[j_id].x)[ch]) * T_val * dL_dnormal2D[ch];

    // ---- Direct scatter ----
    #pragma unroll
    for (int ch = 0; ch < C; ch++) {
        const float dL_dc = weight * dL_dpix[ch];
        atomicAdd(&dL_dcolors[vi0 * C + ch], wA * dL_dc);
        atomicAdd(&dL_dcolors[vi1 * C + ch], wB * dL_dc);
        atomicAdd(&dL_dcolors[vi2 * C + ch], wC * dL_dc);
    }
    atomicAdd(&dL_dvertice_depth[vi0], weight * wA * dL_ddepth);
    atomicAdd(&dL_dvertice_depth[vi1], weight * wB * dL_ddepth);
    atomicAdd(&dL_dvertice_depth[vi2], weight * wC * dL_ddepth);
    #pragma unroll
    for (int ch = 0; ch < 3; ch++) atomicAdd(&dL_dnormal3D[j_id * 3 + ch], weight * dL_dnormal2D[ch]);

    const bool is_median = (rec.seq == median_contributor);
    if (is_median) {
        atomicAdd(&dL_dvertice_depth[vi0], dL_dmedian_depth * wA);
        atomicAdd(&dL_dvertice_depth[vi1], dL_dmedian_depth * wB);
        atomicAdd(&dL_dvertice_depth[vi2], dL_dmedian_depth * wC);
    }

    float sum0 = 0, sum1 = 0, sum2 = 0;
    #pragma unroll
    for (int ch = 0; ch < C; ch++) {
        const float dL_dcolor_ch = weight * dL_dpix[ch];
        sum0 += dL_dcolor_ch * colors[vi0 * C + ch];
        sum1 += dL_dcolor_ch * colors[vi1 * C + ch];
        sum2 += dL_dcolor_ch * colors[vi2 * C + ch];
    }
    if (is_median) {
        sum0 += dL_dmedian_depth * vertex_depth[vi0];
        sum1 += dL_dmedian_depth * vertex_depth[vi1];
        sum2 += dL_dmedian_depth * vertex_depth[vi2];
    }
    const float dL_db0 = sum1, dL_db1 = sum2, dL_db2 = sum0;
    const float denom_val = v0.x * v1.y - v1.x * v0.y;
    const float Nn0 = v2.x * v1.y - v1.x * v2.y;
    const float Nn1 = v0.x * v2.y - v2.x * v0.y;
    const float factor = invDen * invDen;
    {
        const float dN0_dx0 = -v1.y + v2.y, dN0_dy0 = -v2.x + v1.x;
        const float dN1_dx0 = -v2.y + v0.y, dN1_dy0 = v2.x - v0.x;
        const float dD_dx0 = -v1.y + v0.y,  dD_dy0 = -v0.x + v1.x;
        const float db0_dx0 = (dN0_dx0 * denom_val - Nn0 * dD_dx0) * factor;
        const float db0_dy0 = (dN0_dy0 * denom_val - Nn0 * dD_dy0) * factor;
        const float db1_dx0 = (dN1_dx0 * denom_val - Nn1 * dD_dx0) * factor;
        const float db1_dy0 = (dN1_dy0 * denom_val - Nn1 * dD_dy0) * factor;
        atomicAdd(&dL_dpoints2D[vi0 * 2],     dL_db0*db0_dx0 + dL_db1*db1_dx0 + dL_db2*(-db0_dx0-db1_dx0));
        atomicAdd(&dL_dpoints2D[vi0 * 2 + 1], dL_db0*db0_dy0 + dL_db1*db1_dy0 + dL_db2*(-db0_dy0-db1_dy0));
    }
    {
        const float dN1_dx1 = v2.y, dN1_dy1 = -v2.x;
        const float dD_dx1 = v1.y,  dD_dy1 = -v1.x;
        const float db0_dx1 = (-Nn0 * dD_dx1) * factor;
        const float db0_dy1 = (-Nn0 * dD_dy1) * factor;
        const float db1_dx1 = (dN1_dx1 * denom_val - Nn1 * dD_dx1) * factor;
        const float db1_dy1 = (dN1_dy1 * denom_val - Nn1 * dD_dy1) * factor;
        atomicAdd(&dL_dpoints2D[vi1 * 2],     dL_db0*db0_dx1 + dL_db1*db1_dx1 + dL_db2*(-db0_dx1-db1_dx1));
        atomicAdd(&dL_dpoints2D[vi1 * 2 + 1], dL_db0*db0_dy1 + dL_db1*db1_dy1 + dL_db2*(-db0_dy1-db1_dy1));
    }
    {
        const float dN0_dx2 = -v2.y, dN0_dy2 = v2.x;
        const float dD_dx2 = -v0.y,  dD_dy2 = v0.x;
        const float db0_dx2 = (dN0_dx2 * denom_val - Nn0 * dD_dx2) * factor;
        const float db0_dy2 = (dN0_dy2 * denom_val - Nn0 * dD_dy2) * factor;
        const float db1_dx2 = (-Nn1 * dD_dx2) * factor;
        const float db1_dy2 = (-Nn1 * dD_dy2) * factor;
        atomicAdd(&dL_dpoints2D[vi2 * 2],     dL_db0*db0_dx2 + dL_db1*db1_dx2 + dL_db2*(-db0_dx2-db1_dx2));
        atomicAdd(&dL_dpoints2D[vi2 * 2 + 1], dL_db0*db0_dy2 + dL_db1*db1_dy2 + dL_db2*(-db0_dy2-db1_dy2));
    }

    // ---- Opacity + area (folded indirect: g = dL_dalpha_direct + K_s) ----
    const float g = dL_dalpha + K_s;
    if (!alpha_saturated) atomicAdd(&dL_dopacity[j_id], g * clipped_cov);
    if (!alpha_saturated && !is_clipped && !is_interior && n_clip >= 3) {
        const float dL_darea = (g * opacity - g_marginal) / window_area;
        for (int k = 0; k < n_clip; k++) {
            float2 sg = shoelace_grad(clipped, n_clip, k);
            float gx = sa_sign * dL_darea * sg.x;
            float gy = sa_sign * dL_darea * sg.y;
            for (int m = 0; m < 3; m++) {
                int vi = triangles_indices[aux + m];
                float J00 = clip_jacs[k].J[m][0], J01 = clip_jacs[k].J[m][1];
                float J10 = clip_jacs[k].J[m][2], J11 = clip_jacs[k].J[m][3];
                atomicAdd(&dL_dpoints2D[vi * 2],     gx * J00 + gy * J10);
                atomicAdd(&dL_dpoints2D[vi * 2 + 1], gx * J01 + gy * J11);
            }
        }
    }
    // Centroid (color_point -> vertex) — direct, always flows.
    // Area-weighted polygon centroid Jacobian, c = q/(6*A_signed):
    //   dc/dp_k = (dq/dp_k)/(6A) - c·(dA/dp_k)/A,   then chain via clip_jacs.
    if (!is_interior && n_clip >= 3 && fabsf(sa_signed) > 1e-12f) {
        const float dL_dcpx = dL_db0 * v1.y * invDen + dL_db1 * (-v0.y) * invDen + dL_db2 * (v0.y - v1.y) * invDen;
        const float dL_dcpy = dL_db0 * (-v1.x) * invDen + dL_db1 * v0.x * invDen + dL_db2 * (v1.x - v0.x) * invDen;
        if (dL_dcpx != 0.0f || dL_dcpy != 0.0f) {
            const float inv6A = 1.0f / (6.0f * sa_signed);
            const float invA  = 1.0f / sa_signed;
            float acc_x[3] = {0.0f, 0.0f, 0.0f}, acc_y[3] = {0.0f, 0.0f, 0.0f};
            for (int k = 0; k < n_clip; k++) {
                const int kp = (k > 0) ? k - 1 : n_clip - 1;
                const int kn = (k + 1 < n_clip) ? k + 1 : 0;
                const float xk = clipped[k].x,  yk = clipped[k].y;
                const float xp = clipped[kp].x, yp = clipped[kp].y;
                const float xn = clipped[kn].x, yn = clipped[kn].y;
                const float crk  = xk * yn - xn * yk;   // cross(k, k+1)
                const float crkm = xp * yk - xk * yp;   // cross(k-1, k)
                // dq/dp_k where q_x = Σ (x_i+x_j)·cr_i, q_y = Σ (y_i+y_j)·cr_i
                const float dqx_dxk = crk + (xk + xn) * yn + crkm - (xp + xk) * yp;
                const float dqx_dyk = xp * (xp + xk) - xn * (xk + xn);
                const float dqy_dxk = yn * (yk + yn) - yp * (yp + yk);
                const float dqy_dyk = crk + crkm - xn * (yk + yn) + xp * (yp + yk);
                // dA_signed/dp_k (shoelace)
                const float dA_dxk = 0.5f * (yn - yp);
                const float dA_dyk = 0.5f * (xp - xn);
                // dc/dp_k via quotient rule
                const float dcx_dxk = dqx_dxk * inv6A - color_point.x * dA_dxk * invA;
                const float dcx_dyk = dqx_dyk * inv6A - color_point.x * dA_dyk * invA;
                const float dcy_dxk = dqy_dxk * inv6A - color_point.y * dA_dxk * invA;
                const float dcy_dyk = dqy_dyk * inv6A - color_point.y * dA_dyk * invA;
                const float gx = dL_dcpx * dcx_dxk + dL_dcpy * dcy_dxk;
                const float gy = dL_dcpx * dcx_dyk + dL_dcpy * dcy_dyk;
                #pragma unroll
                for (int m = 0; m < 3; m++) {
                    acc_x[m] += gx * clip_jacs[k].J[m][0] + gy * clip_jacs[k].J[m][2];
                    acc_y[m] += gx * clip_jacs[k].J[m][1] + gy * clip_jacs[k].J[m][3];
                }
            }
            #pragma unroll
            for (int m = 0; m < 3; m++) {
                const int vi = triangles_indices[aux + m];
                atomicAdd(&dL_dpoints2D[vi * 2],     acc_x[m]);
                atomicAdd(&dL_dpoints2D[vi * 2 + 1], acc_y[m]);
            }
        }
    }
}

void BACKWARD::renderSparse(
    int W, int H, uint32_t num_records,
    const float* bg_color,
    const ContribRecord* records,
    const uint32_t* record_offsets,
    float* record_K_s,
    float* record_surf_cov_before,
    float* record_g_marginal,
    const float2* p_image,
    const float2* normals,
    const float4* conic_opacity,
    const int* triangles_indices,
    const float* vertex_depth,
    const float* colors,
    const float* final_color,
    const float* final_depth,
    const float* final_normal,
    const float* final_Ts,
    const uint32_t* n_contrib,
    const float* dL_dpix,
    const float* dL_depths,
    float* dL_dopacity,
    float* dL_dnormal3D,
    float* dL_dcolors,
    float* dL_dpoints2D,
    float* dL_dvertice_depth)
{
    const int n_pix = W * H;
    renderBackwardSweep1<NUM_CHANNELS><<<(n_pix + 255) / 256, 256>>>(
        W, H, bg_color, records, record_offsets, p_image, normals, conic_opacity,
        triangles_indices, vertex_depth, colors, final_color, final_depth, final_normal,
        final_Ts, dL_dpix, dL_depths, record_K_s, record_surf_cov_before, record_g_marginal);
    if (num_records > 0)
        renderBackwardSweep2<NUM_CHANNELS><<<((int)num_records + 255) / 256, 256>>>(
            W, H, num_records, records, record_K_s, record_surf_cov_before, record_g_marginal,
            p_image, normals, conic_opacity, triangles_indices, vertex_depth, colors,
            n_contrib, dL_dpix, dL_depths, dL_dopacity, dL_dnormal3D, dL_dcolors,
            dL_dpoints2D, dL_dvertice_depth);
}

void BACKWARD::preprocess(
    int P, int D, int M,
    const float* vertices,
    const int* triangles_indices,
    const float* vertex_weights,
    int W, int H,
    const int* radii,
    const float* shs,
    const bool* clamped,
    const float* viewmatrix,
    const float* projmatrix,
    float2* points_xy_image,
    float* p_w,
    float2* p_image,
    int* indices,
    const float focal_x, float focal_y,
    const float tan_fovx, float tan_fovy,
    const glm::vec3* campos,
    glm::vec3* dL_dvertices3D,
    float* dL_dvertice_weights,
    const float2* dL_dnormals,
    const float* dL_doffsets,
    float3* dL_dmean2D,
    float* dL_dopacity,
    float* dL_dnormal3D,
    float* dL_dcolor,
    float* dL_dsh
    )
{

    // Propagate gradients for remaining steps: finish 3D mean gradients,
    // propagate color gradients to SH (if desireD), propagate 3D covariance
    // matrix gradients to scale and rotation.
    preprocessCUDA<NUM_CHANNELS> << < (P + 255) / 256, 256 >> > (
        P, D, M,
        vertices,
        triangles_indices,
        vertex_weights,
        W, H,
        radii,
        shs,
        clamped,
        projmatrix,
        viewmatrix,
        points_xy_image,
        p_w,
        p_image,
        indices,
        campos,
        (glm::vec3*)dL_dvertices3D,
        (float*) dL_dvertice_weights,
        (float2*) dL_dnormals,
        dL_doffsets,
        (float3*)dL_dmean2D,
        dL_dopacity,
        dL_dnormal3D,
        dL_dcolor,
        dL_dsh
        );
}

// Add this to the FORWARD namespace implementation
void BACKWARD::computeVertexColorGradients(
    int V, int D, int M,
    int W, int H,
    const float* viewmatrix,
    const float* projmatrix,
    float* p_w,
    const float* vertices,
    const float* shs,
    const bool* clamped,
    const glm::vec3* campos,
    const float* dL_dcolor,
    const float* dL_dpoints2D,
    glm::vec3* dL_dvertices3D,
    float* dL_dsh,
    const float* dL_dvertice_depth)
{
    computeVertexColorsCUDA<<<(V + 255) / 256, 256>>>(
        V, D, M, W, H, viewmatrix, projmatrix, vertices, shs, clamped, campos, dL_dcolor, dL_dpoints2D, (glm::vec3*)dL_dvertices3D, dL_dsh, dL_dvertice_depth
    );
}

// Kernel: convert dL_dpoints2D (per-vertex 2D gradient) → dL_dvertices3D via projection jacobian
__global__ void convertPoints2DToVertices3DCUDA(
    int V,
    const float* vertices,
    const float* proj,
    int W, int H,
    const float* dL_dpoints2D,
    glm::vec3* dL_dvertices3D)
{
    auto idx = cg::this_grid().thread_rank();
    if (idx >= V)
        return;

    float dL_dp2d_x = dL_dpoints2D[2 * idx + 0];
    float dL_dp2d_y = dL_dpoints2D[2 * idx + 1];

    if (dL_dp2d_x == 0.0f && dL_dp2d_y == 0.0f)
        return;

    float vx = vertices[3 * idx + 0];
    float vy = vertices[3 * idx + 1];
    float vz = vertices[3 * idx + 2];

    float clip_w = proj[3] * vx + proj[7] * vy + proj[11] * vz + proj[15];
    float inv_w = 1.0f / (clip_w + 1e-7f);
    float inv_w2 = inv_w * inv_w;

    float clip_x = proj[0] * vx + proj[4] * vy + proj[8] * vz + proj[12];
    float clip_y = proj[1] * vx + proj[5] * vy + proj[9] * vz + proj[13];

    float dL_dndc_x = dL_dp2d_x * (float)W * 0.5f;
    float dL_dndc_y = dL_dp2d_y * (float)H * 0.5f;

    for (int j = 0; j < 3; j++) {
        float dclipx_dvj = proj[j * 4 + 0];
        float dclipy_dvj = proj[j * 4 + 1];
        float dw_dvj     = proj[j * 4 + 3];

        float dndcx_dvj = (dclipx_dvj * clip_w - clip_x * dw_dvj) * inv_w2;
        float dndcy_dvj = (dclipy_dvj * clip_w - clip_y * dw_dvj) * inv_w2;

        float dL_dvj = dL_dndc_x * dndcx_dvj + dL_dndc_y * dndcy_dvj;

        if (j == 0) dL_dvertices3D[idx].x += dL_dvj;
        else if (j == 1) dL_dvertices3D[idx].y += dL_dvj;
        else dL_dvertices3D[idx].z += dL_dvj;
    }
}

void BACKWARD::convertPoints2DToVertices3D(
    int V,
    const float* vertices,
    const float* proj,
    int W, int H,
    const float* dL_dpoints2D,
    glm::vec3* dL_dvertices3D)
{
    convertPoints2DToVertices3DCUDA<<<(V + 255) / 256, 256>>>(
        V, vertices, proj, W, H, dL_dpoints2D, dL_dvertices3D);
}
