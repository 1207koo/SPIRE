/*
 * Polygon utility functions for analytical anti-aliasing mesh renderer.
 * Provides exact polygon coverage computation via Sutherland-Hodgman clipping.
 *
 * Copyright (C) 2025
 * All rights reserved.
 */

#ifndef CUDA_RASTERIZER_AUXILIARY_POLY_H_INCLUDED
#define CUDA_RASTERIZER_AUXILIARY_POLY_H_INCLUDED

#include "auxiliary.h"
#include <cstdint>

// Maximum vertices after clipping a triangle against an axis-aligned rect.
// Triangle (3 verts) clipped by 4 edges: max 3+4 = 7 vertices.
#define MAX_CLIP_VERTS 7

// ============================================================================
// Sutherland-Hodgman clipping of a triangle against an axis-aligned rect
// Returns vertex count (0–7). < 3 means no intersection.
// ============================================================================
__forceinline__ __device__ int clip_triangle_to_rect(
    const float2 tri[3],
    float2 rect_center,
    float2 rect_half,
    float2 out_poly[MAX_CLIP_VERTS])
{
    float2 buf_a[MAX_CLIP_VERTS], buf_b[MAX_CLIP_VERTS];

    // Initialize with triangle vertices
    int n_a = 3;
    #pragma unroll
    for (int i = 0; i < 3; i++) {
        buf_a[i] = tri[i];
    }

    // Rectangle edges
    float xmin = rect_center.x - rect_half.x;
    float xmax = rect_center.x + rect_half.x;
    float ymin = rect_center.y - rect_half.y;
    float ymax = rect_center.y + rect_half.y;

    // edge_val[e], axis[e] (0=x,1=y), side[e] (0=min,1=max)
    // Inside test: min-side → coord >= val, max-side → coord <= val
    float edge_val[4] = {xmin, xmax, ymin, ymax};
    uint8_t edge_axis[4] = {0, 0, 1, 1};
    uint8_t edge_side[4] = {0, 1, 0, 1};

    for (int e = 0; e < 4; e++) {
        float val = edge_val[e];
        uint8_t axis = edge_axis[e];
        uint8_t side = edge_side[e];
        int n_b = 0;

        for (int i = 0; i < n_a; i++) {
            int j = (i + 1 < n_a) ? i + 1 : 0;

            float ci = (axis == 0) ? buf_a[i].x : buf_a[i].y;
            float cj = (axis == 0) ? buf_a[j].x : buf_a[j].y;

            bool i_in = (side == 0) ? (ci >= val) : (ci <= val);
            bool j_in = (side == 0) ? (cj >= val) : (cj <= val);

            if (i_in && j_in) {
                // Both inside: emit j
                buf_b[n_b] = buf_a[j];
                n_b++;
            } else if (i_in) {
                // i inside, j outside: emit intersection
                float denom = cj - ci;
                float t_clip = (fabsf(denom) > 1e-10f) ? (val - ci) / denom : 0.5f;
                t_clip = fminf(fmaxf(t_clip, 0.0f), 1.0f);

                buf_b[n_b] = make_float2(
                    buf_a[i].x + t_clip * (buf_a[j].x - buf_a[i].x),
                    buf_a[i].y + t_clip * (buf_a[j].y - buf_a[i].y));
                n_b++;
            } else if (j_in) {
                // i outside, j inside: emit intersection, then j
                if (n_b >= MAX_CLIP_VERTS) break;
                float denom = cj - ci;
                float t_clip = (fabsf(denom) > 1e-10f) ? (val - ci) / denom : 0.5f;
                t_clip = fminf(fmaxf(t_clip, 0.0f), 1.0f);

                buf_b[n_b] = make_float2(
                    buf_a[i].x + t_clip * (buf_a[j].x - buf_a[i].x),
                    buf_a[i].y + t_clip * (buf_a[j].y - buf_a[i].y));
                n_b++;

                if (n_b >= MAX_CLIP_VERTS) break;
                buf_b[n_b] = buf_a[j];
                n_b++;
            }
            // Both outside: skip
        }

        // Swap buffers
        n_a = n_b;
        for (int k = 0; k < n_a; k++) {
            buf_a[k] = buf_b[k];
        }

        if (n_a < 3) break; // degenerate — no useful polygon
    }

    // Copy to output
    for (int k = 0; k < n_a; k++) {
        out_poly[k] = buf_a[k];
    }

    return n_a;
}


// ============================================================================
// Full Jacobian of clipped vertex w.r.t. each original triangle vertex.
// J[k] is a 2x2 matrix: d(clip_vert) / d(tri_vert[k])
// Stored as: [d(clip.x)/d(orig.x), d(clip.x)/d(orig.y),
//             d(clip.y)/d(orig.x), d(clip.y)/d(orig.y)]
// ============================================================================
struct ClipJacobian {
    float J[3][4];  // J[orig_vert_idx][2*row+col], 3 orig verts × 2×2 matrix = 12 floats
};


// ============================================================================
// Sutherland-Hodgman clipping with full Jacobian tracking.
// Same as clip_triangle_to_rect but additionally outputs a ClipJacobian per
// clipped vertex, enabling exact gradient propagation through clip intersections.
// ============================================================================
__forceinline__ __device__ int clip_triangle_to_rect_with_jacobian(
    const float2 tri[3],
    float2 rect_center,
    float2 rect_half,
    float2 out_poly[MAX_CLIP_VERTS],
    ClipJacobian out_jac[MAX_CLIP_VERTS])
{
    float2 buf_a[MAX_CLIP_VERTS], buf_b[MAX_CLIP_VERTS];
    ClipJacobian jac_a[MAX_CLIP_VERTS], jac_b[MAX_CLIP_VERTS];

    // Initialize with triangle vertices and identity Jacobians
    int n_a = 3;
    #pragma unroll
    for (int i = 0; i < 3; i++) {
        buf_a[i] = tri[i];
        // J_tri[i][k] = I if k==i, else 0
        #pragma unroll
        for (int k = 0; k < 3; k++) {
            if (k == i) {
                jac_a[i].J[k][0] = 1.0f; jac_a[i].J[k][1] = 0.0f;
                jac_a[i].J[k][2] = 0.0f; jac_a[i].J[k][3] = 1.0f;
            } else {
                jac_a[i].J[k][0] = 0.0f; jac_a[i].J[k][1] = 0.0f;
                jac_a[i].J[k][2] = 0.0f; jac_a[i].J[k][3] = 0.0f;
            }
        }
    }

    // Rectangle edges
    float xmin = rect_center.x - rect_half.x;
    float xmax = rect_center.x + rect_half.x;
    float ymin = rect_center.y - rect_half.y;
    float ymax = rect_center.y + rect_half.y;

    float edge_val[4] = {xmin, xmax, ymin, ymax};
    int edge_axis[4] = {0, 0, 1, 1};

    for (int e = 0; e < 4; e++) {
        float val = edge_val[e];
        int axis = edge_axis[e];
        int side = (e == 0 || e == 2) ? 0 : 1;  // 0=min, 1=max
        int n_b = 0;

        for (int i = 0; i < n_a; i++) {
            int j = (i + 1 < n_a) ? i + 1 : 0;

            float ci = (axis == 0) ? buf_a[i].x : buf_a[i].y;
            float cj = (axis == 0) ? buf_a[j].x : buf_a[j].y;

            bool i_in = (side == 0) ? (ci >= val) : (ci <= val);
            bool j_in = (side == 0) ? (cj >= val) : (cj <= val);

            if (i_in && j_in) {
                // Both inside: emit j (pass-through)
                buf_b[n_b] = buf_a[j];
                jac_b[n_b] = jac_a[j];
                n_b++;
            } else if (i_in) {
                // i inside, j outside: emit intersection
                float D = cj - ci;
                float t_clip = (fabsf(D) > 1e-10f) ? (val - ci) / D : 0.5f;
                t_clip = fminf(fmaxf(t_clip, 0.0f), 1.0f);
                float omt = 1.0f - t_clip;

                buf_b[n_b] = make_float2(
                    buf_a[i].x + t_clip * (buf_a[j].x - buf_a[i].x),
                    buf_a[i].y + t_clip * (buf_a[j].y - buf_a[i].y));

                // Compute Jacobian of clip intersection w.r.t. poly_i and poly_j
                // t = (val - poly_i[ax]) / (poly_j[ax] - poly_i[ax])
                // clip = (1-t)*poly_i + t*poly_j
                // d(clip)/d(poly_i) = (1-t)*I + (poly_j - poly_i) ⊗ (dt/d(poly_i))
                //   dt/d(poly_i[ax]) = (t-1)/D = -omt/D
                //   dt/d(poly_i[other]) = 0
                // d(clip)/d(poly_j) = t*I + (poly_j - poly_i) ⊗ (dt/d(poly_j))
                //   dt/d(poly_j[ax]) = -t/D
                //   dt/d(poly_j[other]) = 0
                float dx = buf_a[j].x - buf_a[i].x;
                float dy = buf_a[j].y - buf_a[i].y;
                float invD = (fabsf(D) > 1e-10f) ? (1.0f / D) : 0.0f;

                // d(clip)/d(poly_i): 2x2 matrix [A00 A01; A10 A11]
                // d(clip)/d(poly_j): 2x2 matrix [B00 B01; B10 B11]
                float A00, A01, A10, A11;
                float B00, B01, B10, B11;

                if (axis == 0) {
                    // x-axis clip: dt/d(poly_i.x) = -omt/D, dt/d(poly_i.y) = 0
                    float dt_dix = -omt * invD;
                    float dt_djx = -t_clip * invD;
                    A00 = omt + dx * dt_dix;  A01 = 0.0f;
                    A10 = dy * dt_dix;         A11 = omt;
                    B00 = t_clip + dx * dt_djx;  B01 = 0.0f;
                    B10 = dy * dt_djx;           B11 = t_clip;
                } else {
                    // y-axis clip: dt/d(poly_i.y) = -omt/D, dt/d(poly_i.x) = 0
                    float dt_diy = -omt * invD;
                    float dt_djy = -t_clip * invD;
                    A00 = omt;   A01 = dx * dt_diy;
                    A10 = 0.0f;  A11 = omt + dy * dt_diy;
                    B00 = t_clip;  B01 = dx * dt_djy;
                    B10 = 0.0f;   B11 = t_clip + dy * dt_djy;
                }

                // Compose: J_new[k] = A * J_i[k] + B * J_j[k]
                #pragma unroll
                for (int k = 0; k < 3; k++) {
                    float Ji00 = jac_a[i].J[k][0], Ji01 = jac_a[i].J[k][1];
                    float Ji10 = jac_a[i].J[k][2], Ji11 = jac_a[i].J[k][3];
                    float Jj00 = jac_a[j].J[k][0], Jj01 = jac_a[j].J[k][1];
                    float Jj10 = jac_a[j].J[k][2], Jj11 = jac_a[j].J[k][3];
                    // A * J_i + B * J_j (matrix multiply each 2x2)
                    jac_b[n_b].J[k][0] = A00*Ji00 + A01*Ji10 + B00*Jj00 + B01*Jj10;
                    jac_b[n_b].J[k][1] = A00*Ji01 + A01*Ji11 + B00*Jj01 + B01*Jj11;
                    jac_b[n_b].J[k][2] = A10*Ji00 + A11*Ji10 + B10*Jj00 + B11*Jj10;
                    jac_b[n_b].J[k][3] = A10*Ji01 + A11*Ji11 + B10*Jj01 + B11*Jj11;
                }
                n_b++;
            } else if (j_in) {
                // i outside, j inside: emit intersection, then j
                if (n_b >= MAX_CLIP_VERTS) break;
                float D = cj - ci;
                float t_clip = (fabsf(D) > 1e-10f) ? (val - ci) / D : 0.5f;
                t_clip = fminf(fmaxf(t_clip, 0.0f), 1.0f);
                float omt = 1.0f - t_clip;

                buf_b[n_b] = make_float2(
                    buf_a[i].x + t_clip * (buf_a[j].x - buf_a[i].x),
                    buf_a[i].y + t_clip * (buf_a[j].y - buf_a[i].y));

                float dx = buf_a[j].x - buf_a[i].x;
                float dy = buf_a[j].y - buf_a[i].y;
                float invD = (fabsf(D) > 1e-10f) ? (1.0f / D) : 0.0f;

                float A00, A01, A10, A11;
                float B00, B01, B10, B11;

                if (axis == 0) {
                    float dt_dix = -omt * invD;
                    float dt_djx = -t_clip * invD;
                    A00 = omt + dx * dt_dix;  A01 = 0.0f;
                    A10 = dy * dt_dix;         A11 = omt;
                    B00 = t_clip + dx * dt_djx;  B01 = 0.0f;
                    B10 = dy * dt_djx;           B11 = t_clip;
                } else {
                    float dt_diy = -omt * invD;
                    float dt_djy = -t_clip * invD;
                    A00 = omt;   A01 = dx * dt_diy;
                    A10 = 0.0f;  A11 = omt + dy * dt_diy;
                    B00 = t_clip;  B01 = dx * dt_djy;
                    B10 = 0.0f;   B11 = t_clip + dy * dt_djy;
                }

                #pragma unroll
                for (int k = 0; k < 3; k++) {
                    float Ji00 = jac_a[i].J[k][0], Ji01 = jac_a[i].J[k][1];
                    float Ji10 = jac_a[i].J[k][2], Ji11 = jac_a[i].J[k][3];
                    float Jj00 = jac_a[j].J[k][0], Jj01 = jac_a[j].J[k][1];
                    float Jj10 = jac_a[j].J[k][2], Jj11 = jac_a[j].J[k][3];
                    jac_b[n_b].J[k][0] = A00*Ji00 + A01*Ji10 + B00*Jj00 + B01*Jj10;
                    jac_b[n_b].J[k][1] = A00*Ji01 + A01*Ji11 + B00*Jj01 + B01*Jj11;
                    jac_b[n_b].J[k][2] = A10*Ji00 + A11*Ji10 + B10*Jj00 + B11*Jj10;
                    jac_b[n_b].J[k][3] = A10*Ji01 + A11*Ji11 + B10*Jj01 + B11*Jj11;
                }
                n_b++;

                if (n_b >= MAX_CLIP_VERTS) break;
                buf_b[n_b] = buf_a[j];
                jac_b[n_b] = jac_a[j];
                n_b++;
            }
            // Both outside: skip
        }

        // Swap buffers
        n_a = n_b;
        for (int m = 0; m < n_a; m++) {
            buf_a[m] = buf_b[m];
            jac_a[m] = jac_b[m];
        }

        if (n_a < 3) break;
    }

    // Copy to output
    for (int m = 0; m < n_a; m++) {
        out_poly[m] = buf_a[m];
        out_jac[m] = jac_a[m];
    }

    return n_a;
}


// ============================================================================
// Signed area (needed internally for centroid/moments)
// ============================================================================
__forceinline__ __device__ float shoelace_signed_area(const float2* poly, int n)
{
    if (n < 3) return 0.0f;
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        int j = (i + 1 < n) ? i + 1 : 0;
        sum += poly[i].x * poly[j].y - poly[j].x * poly[i].y;
    }
    return 0.5f * sum;
}


// ============================================================================
// Polygon centroid
// cx = (1/(6A)) * sum((x_i + x_{i+1}) * cross_i)
// cy = (1/(6A)) * sum((y_i + y_{i+1}) * cross_i)
// Requires pre-computed SIGNED area.
// ============================================================================
__forceinline__ __device__ float2 polygon_centroid(const float2* poly, int n, float signed_area)
{
    if (n < 3 || fabsf(signed_area) < 1e-12f) return make_float2(0.0f, 0.0f);

    float cx = 0.0f, cy = 0.0f;
    for (int i = 0; i < n; i++) {
        int j = (i + 1 < n) ? i + 1 : 0;
        float cross_i = poly[i].x * poly[j].y - poly[j].x * poly[i].y;
        cx += (poly[i].x + poly[j].x) * cross_i;
        cy += (poly[i].y + poly[j].y) * cross_i;
    }
    float inv6A = 1.0f / (6.0f * signed_area);
    return make_float2(cx * inv6A, cy * inv6A);
}


// ============================================================================
// Second moment of area about origin
// Returns (E[x²], E[y²]) = (Ixx/A, Iyy/A) where:
// Ixx = (1/12) * sum((x_i² + x_i*x_{i+1} + x_{i+1}²) * cross_i)
// ============================================================================
__forceinline__ __device__ float2 polygon_second_moment(const float2* poly, int n, float signed_area)
{
    if (n < 3 || fabsf(signed_area) < 1e-12f) return make_float2(0.0f, 0.0f);

    float Ixx = 0.0f, Iyy = 0.0f;
    for (int i = 0; i < n; i++) {
        int j = (i + 1 < n) ? i + 1 : 0;
        float cross_i = poly[i].x * poly[j].y - poly[j].x * poly[i].y;
        Ixx += (poly[i].x * poly[i].x + poly[i].x * poly[j].x + poly[j].x * poly[j].x) * cross_i;
        Iyy += (poly[i].y * poly[i].y + poly[i].y * poly[j].y + poly[j].y * poly[j].y) * cross_i;
    }
    // The sum is signed (matches winding). Divide by |A| and correct sign
    // so that E[x²] = integral(x² dA) / A is always positive.
    float inv12Aabs = 1.0f / (12.0f * fabsf(signed_area));
    float sign = (signed_area > 0) ? 1.0f : -1.0f;
    return make_float2(Ixx * inv12Aabs * sign, Iyy * inv12Aabs * sign);
}


// ============================================================================
// Interior test — all 4 rect corners inside triangle?
// Uses pre-computed edge normals/offsets from preprocessCUDA.
// Convention: normal points inward, so dot(normal, p) + offset <= 0 means inside.
// ============================================================================
__forceinline__ __device__ bool rect_inside_triangle(
    float2 rect_center,
    float2 rect_half,
    const float2* edge_normals,
    const float* edge_offsets,
    int n_edges)
{
    // 4 corners of the rectangle
    float2 corners[4] = {
        make_float2(rect_center.x - rect_half.x, rect_center.y - rect_half.y),
        make_float2(rect_center.x + rect_half.x, rect_center.y - rect_half.y),
        make_float2(rect_center.x + rect_half.x, rect_center.y + rect_half.y),
        make_float2(rect_center.x - rect_half.x, rect_center.y + rect_half.y)
    };

    for (int c = 0; c < 4; c++) {
        for (int e = 0; e < n_edges; e++) {
            float d = edge_normals[e].x * corners[c].x
                    + edge_normals[e].y * corners[c].y
                    + edge_offsets[e];
            if (d > 0.0f) return false; // corner outside this edge
        }
    }
    return true;
}


// ============================================================================
// Shoelace gradient
// d(signed_area)/d(poly[k]) = {0.5*(y_{k+1}-y_{k-1}), 0.5*(x_{k-1}-x_{k+1})}
// For unsigned area, multiply by sign(signed_area).
// ============================================================================
__forceinline__ __device__ float2 shoelace_grad(const float2* poly, int n, int k)
{
    if (n < 3) return make_float2(0.0f, 0.0f);
    int prev = (k > 0) ? k - 1 : n - 1;
    int next = (k + 1 < n) ? k + 1 : 0;
    return make_float2(
        0.5f * (poly[next].y - poly[prev].y),
        0.5f * (poly[prev].x - poly[next].x)
    );
}


#endif // CUDA_RASTERIZER_AUXILIARY_POLY_H_INCLUDED
