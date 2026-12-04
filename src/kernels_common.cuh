// Shared CUDA kernels for the Inkling 2 engine (sm_86). Frozen GEMV baseline:
// NVFP4 fused top-8 with shared-memory x, 4 rows per warp, byte-pair LUT (v9 rows=4 LUT).
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

// ------------------------------------------------------------ helpers ----

constexpr int RMS_NV = 9;   // E / 256 values per thread for the register-resident RMS kernels

__device__ __constant__ float kE2M1d[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// ggml_ue4m3_to_fp32: unsigned E4M3 (bias 7), value * 0.5 (E2M1 table is doubled).
__device__ __forceinline__ float ue4m3_dev(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    int e = (x >> 3) & 0xF, m = x & 0x7;
    float raw = (e == 0) ? ldexpf((float) m, -9) : ldexpf(1.0f + (float) m / 8.0f, e - 7);
    return raw * 0.5f;
}

// Block-wide sum for blockDim.x <= 1024. smem must hold 32 floats.
__device__ __forceinline__ float block_sum(float v, float * smem) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    const int nw = (blockDim.x + 31) >> 5;
    float t = (threadIdx.x < nw) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
        for (int off = 16; off > 0; off >>= 1) t += __shfl_xor_sync(0xffffffffu, t, off);
        if (lane == 0) smem[0] = t;
    }
    __syncthreads();
    float r = smem[0];
    __syncthreads();
    return r;
}

// bf16 bits -> float
__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(((uint32_t) b) << 16);
}

// ------------------------------------------------------------ GEMV ----
// Q8_0 in SoA: qs int8 [N][K], sc half [N][K/32]. Two rows per warp, x read as float4.
__global__ void gemv_q8_soa_rows2(const int8_t * __restrict__ qs, const __half * __restrict__ sc,
                                  const float * __restrict__ x, float * __restrict__ y, int K, int N) {
    constexpr int ROWS = 2;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = warp * ROWS;
    if (row0 >= N) return;
    const int nb = K / 32;
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    float acc[ROWS] = {0.0f, 0.0f};
    for (int b = lane; b < nb; b += 32) {
        float4 xv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = __ldg(x4 + b * 8 + i);
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int row = row0 + r;
            if (row < N) {
                const uint4 * q = reinterpret_cast<const uint4 *>(qs + (size_t) row * K);
                const float d = __half2float(sc[(size_t) row * nb + b]);
                const uint4 a0 = __ldg(q + b * 2), a1 = __ldg(q + b * 2 + 1);
                const uint32_t w[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                float t = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float4 v = xv[i];
                    t += (float) (int8_t) w[i] * v.x + (float) (int8_t) (w[i] >> 8) * v.y
                       + (float) (int8_t) (w[i] >> 16) * v.z + (float) (int8_t) (w[i] >> 24) * v.w;
                }
                acc[r] += d * t;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float a = acc[r];
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        if (lane == 0 && row0 + r < N) y[row0 + r] = a;
    }
}

// Q8_0 GEMV, template R rows per warp. Same per-row arithmetic as gemv_q8_soa_rows2 (bit-identical results).
template <int R>
__global__ void gemv_q8_rows(const int8_t * __restrict__ qs, const __half * __restrict__ sc, const float * __restrict__ x,
                             float * __restrict__ y, int K, int N) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    const int row0 = warp * R;
    if (row0 >= N) return;
    const int nb = K / 32;
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        float4 xv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = __ldg(x4 + b * 8 + i);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < N) {
                const uint4 * q = reinterpret_cast<const uint4 *>(qs + (size_t) row * K);
                const float d = __half2float(sc[(size_t) row * nb + b]);
                const uint4 a0 = __ldg(q + b * 2), a1 = __ldg(q + b * 2 + 1);
                const uint32_t w[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                float t = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float4 v = xv[i];
                    t += (float) (int8_t) w[i] * v.x + (float) (int8_t) (w[i] >> 8) * v.y
                       + (float) (int8_t) (w[i] >> 16) * v.z + (float) (int8_t) (w[i] >> 24) * v.w;
                }
                acc[r] += d * t;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float a = acc[r];
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        if (lane == 0 && row0 + r < N) y[row0 + r] = a;
    }
}

// Q8_0 GEMV with int8 dot products (dp4a). The input block is quantized to int8 in registers
// (scale amax/127), so every weight is used as its packed int8 word: no per-element conversion.
// Same row/lane decomposition as gemv_q8_rows: a warp owns R rows and walks the K blocks by lane.
template <int R>
__global__ void __launch_bounds__(128) gemv_q8dp_rows(const int8_t * __restrict__ qs, const __half * __restrict__ sc,
                                                      const float * __restrict__ x, float * __restrict__ y, int K, int N) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    const int row0 = warp * R;
    if (row0 >= N) return;
    const int nb = K / 32;
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        float4 xv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = __ldg(x4 + b * 8 + i);
        // quantize the 32 input values of block b: q = round(v * 127 / amax)
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(xv[i].x), fabsf(xv[i].y)), fmaxf(fabsf(xv[i].z), fabsf(xv[i].w))));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        int xp[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q0 = __float2int_rn(xv[i].x * inv), q1 = __float2int_rn(xv[i].y * inv);
            const int q2 = __float2int_rn(xv[i].z * inv), q3 = __float2int_rn(xv[i].w * inv);
            xp[i] = (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < N) {
                const uint4 * q = reinterpret_cast<const uint4 *>(qs + (size_t) row * K);
                const float d = __half2float(sc[(size_t) row * nb + b]) * dx;
                const uint4 a0 = __ldg(q + b * 2), a1 = __ldg(q + b * 2 + 1);
                int t = 0;
                t = __dp4a((int) a0.x, xp[0], t); t = __dp4a((int) a0.y, xp[1], t);
                t = __dp4a((int) a0.z, xp[2], t); t = __dp4a((int) a0.w, xp[3], t);
                t = __dp4a((int) a1.x, xp[4], t); t = __dp4a((int) a1.y, xp[5], t);
                t = __dp4a((int) a1.z, xp[6], t); t = __dp4a((int) a1.w, xp[7], t);
                acc[r] += d * (float) t;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float a = acc[r];
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        if (lane == 0 && row0 + r < N) y[row0 + r] = a;
    }
}

// Q8_0 GEMV, int8 dot products, all weight loads of a warp issued before any use (memory-level parallelism).
// The input vector is quantized once per block into shared memory (layout [word][block], so lanes read
// consecutive banks). Needs nb = K/32 <= 128 and K % 32 == 0. NBL = ceil(nb / 32) blocks per lane.
template <int R, int NBL>
__global__ void __launch_bounds__(128) gemv_q8mlp_rows(const int8_t * __restrict__ qs, const __half * __restrict__ sc,
                                                       const float * __restrict__ x, float * __restrict__ y, int K, int N) {
    __shared__ int xp[8 * 128];        // [j][b]: packed int8 words of block b, word j
    __shared__ float xs[128];          // per-block scale amax/127
    const int nb = K / 32;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    const int row0 = warp * R;
    // weight loads do not depend on x: issue them before the quantization prologue and its barrier
    uint4 wq[R][NBL][2];
    __half ws[R][NBL];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        const bool ok = row < N;
        const uint4 * q = reinterpret_cast<const uint4 *>(qs + (size_t) (ok ? row : 0) * K);
        const __half * srow = sc + (size_t) (ok ? row : 0) * nb;
#pragma unroll
        for (int i = 0; i < NBL; ++i) {
            const int b = lane + 32 * i;
            const int bb = (ok && b < nb) ? b : 0;
            wq[r][i][0] = __ldg(q + bb * 2);
            wq[r][i][1] = __ldg(q + bb * 2 + 1);
            ws[r][i] = srow[bb];
        }
    }
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        const float4 * xb = reinterpret_cast<const float4 *>(x + b * 32);
        float4 v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = __ldg(xb + i);
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        xs[b] = amax * (1.0f / 127.0f);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q0 = __float2int_rn(v[i].x * inv), q1 = __float2int_rn(v[i].y * inv);
            const int q2 = __float2int_rn(v[i].z * inv), q3 = __float2int_rn(v[i].w * inv);
            xp[i * 128 + b] = (q0 & 0xff) | ((q1 & 0xff) << 8) | ((q2 & 0xff) << 16) | ((q3 & 0xff) << 24);
        }
    }
    __syncthreads();
    if (row0 >= N) return;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float a = 0.0f;
#pragma unroll
        for (int i = 0; i < NBL; ++i) {
            const int b = lane + 32 * i;
            if (b < nb) {
                const uint4 a0 = wq[r][i][0], a1 = wq[r][i][1];
                int t = 0;
                t = __dp4a((int) a0.x, xp[0 * 128 + b], t); t = __dp4a((int) a0.y, xp[1 * 128 + b], t);
                t = __dp4a((int) a0.z, xp[2 * 128 + b], t); t = __dp4a((int) a0.w, xp[3 * 128 + b], t);
                t = __dp4a((int) a1.x, xp[4 * 128 + b], t); t = __dp4a((int) a1.y, xp[5 * 128 + b], t);
                t = __dp4a((int) a1.z, xp[6 * 128 + b], t); t = __dp4a((int) a1.w, xp[7 * 128 + b], t);
                a += __half2float(ws[r][i]) * xs[b] * (float) t;
            }
        }
        acc[r] = a;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float a = acc[r];
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        if (lane == 0 && row0 + r < N) y[row0 + r] = a;
    }
}

// Several Q8_0 GEMVs with the same K in one launch (a QKV-style group). Warps are numbered over all
// matrices; each matrix has its own input vector, so the input is quantized per block in the prologue.
struct Q8Job {
    const int8_t * qs; const __half * sc; const float * x; float * y; int N;
    const int * qx = nullptr;     // pre-quantized limbs of the job's input (token 0): [16][nb] per token (grouped path)
    const float * qsx = nullptr;  // pre-quantized scales: [2][nb] per token
};
struct Q8Group { Q8Job j[3]; int nj; int warps_end[3]; };

#ifndef GQ_MINB
#define GQ_MINB 1
#endif
#ifndef GQ_R
#define GQ_R 2
#endif
template <int R, int NBL, int MINB>
__global__ void __launch_bounds__(128, MINB) gemv_q8group(Q8Group G, int K) {
    // two int8 limbs of the input: x = s1*h + s2*l, h,l in [-127,127]; both used with dp4a
    __shared__ int xh[8 * 128], xl[8 * 128];
    __shared__ float sh[128], sl[128];
    const int nb = K / 32;
    const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int ji = 0;
    while (ji < G.nj - 1 && gw >= G.warps_end[ji]) ++ji;
    const Q8Job J = G.j[ji];
    const int first_warp = ji == 0 ? 0 : G.warps_end[ji - 1];
    const int row0 = (gw - first_warp) * R;
    const bool active = row0 < J.N;
    uint4 wq[R][NBL][2];
    __half ws[R][NBL];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        const bool ok = active && row < J.N;
        const uint4 * q = reinterpret_cast<const uint4 *>(J.qs + (size_t) (ok ? row : 0) * K);
        const __half * srow = J.sc + (size_t) (ok ? row : 0) * nb;
#pragma unroll
        for (int i = 0; i < NBL; ++i) {
            const int b = lane + 32 * i;
            const int bb = (ok && b < nb) ? b : 0;
            wq[r][i][0] = __ldg(q + bb * 2);
            wq[r][i][1] = __ldg(q + bb * 2 + 1);
            ws[r][i] = srow[bb];
        }
    }
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        const float4 * xb = reinterpret_cast<const float4 *>(J.x + b * 32);
        float4 v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = __ldg(xb + i);
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        const float s1 = amax * (1.0f / 127.0f);
        // residual after the high limb, quantized with its own scale
        float rmax = 0.0f;
        int hq[32];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float vv[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int q = __float2int_rn(vv[k] * inv);
                hq[i * 4 + k] = q;
                rmax = fmaxf(rmax, fabsf(vv[k] - (float) q * s1));
            }
        }
        const float inv2 = rmax > 0.0f ? 127.0f / rmax : 0.0f;
        sh[b] = s1;
        sl[b] = rmax * (1.0f / 127.0f);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float vv[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
            int ph = 0, pl = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int q = hq[i * 4 + k];
                const int ql = __float2int_rn((vv[k] - (float) q * s1) * inv2);
                ph |= (q & 0xff) << (8 * k);
                pl |= (ql & 0xff) << (8 * k);
            }
            xh[i * 128 + b] = ph;
            xl[i * 128 + b] = pl;
        }
    }
    __syncthreads();
    if (!active) return;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float a = 0.0f;
#pragma unroll
        for (int i = 0; i < NBL; ++i) {
            const int b = lane + 32 * i;
            if (b < nb) {
                const uint4 a0 = wq[r][i][0], a1 = wq[r][i][1];
                const int w[8] = {(int) a0.x, (int) a0.y, (int) a0.z, (int) a0.w,
                                  (int) a1.x, (int) a1.y, (int) a1.z, (int) a1.w};
                int th = 0, tl = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    th = __dp4a(w[j], xh[j * 128 + b], th);
                    tl = __dp4a(w[j], xl[j * 128 + b], tl);
                }
                a += __half2float(ws[r][i]) * ((float) th * sh[b] + (float) tl * sl[b]);
            }
        }
        acc[r] = a;
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float a = acc[r];
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        if (lane == 0 && row0 + r < J.N) J.y[row0 + r] = a;
    }
}

// Batched GEMV for a few tokens (M <= 8): each warp reads its weight rows once and computes the dot products of all M
// tokens. Per token the arithmetic is exactly that of gemv_q8group (same in-kernel quantization of the token's input,
// same dp4a order), so a token's result does not depend on M.
template <int R, int NBL>
__global__ void __launch_bounds__(128) gemv_q8_tokens(const int8_t * __restrict__ qs, const __half * __restrict__ sc,
                                                      const float * __restrict__ X, float * __restrict__ Y, int K, int N, int M) {
    __shared__ int xh[8 * 128], xl[8 * 128];
    __shared__ float sh[128], sl[128];
    const int nb = K / 32;
    const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    const int row0 = gw * R;
    const bool active = row0 < N;
    uint4 wq[R][NBL][2];
    __half ws[R][NBL];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        const bool ok = active && row < N;
        const uint4 * q = reinterpret_cast<const uint4 *>(qs + (size_t) (ok ? row : 0) * K);
        const __half * srow = sc + (size_t) (ok ? row : 0) * nb;
#pragma unroll
        for (int i = 0; i < NBL; ++i) {
            const int b = lane + 32 * i;
            const int bb = (ok && b < nb) ? b : 0;
            wq[r][i][0] = __ldg(q + bb * 2);
            wq[r][i][1] = __ldg(q + bb * 2 + 1);
            ws[r][i] = srow[bb];
        }
    }
    for (int tk = 0; tk < M; ++tk) {
        const float * x_t = X + (size_t) tk * K;
        __syncthreads();
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        const float4 * xb = reinterpret_cast<const float4 *>(x_t + b * 32);
        float4 v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = __ldg(xb + i);
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        const float s1 = amax * (1.0f / 127.0f);
        // residual after the high limb, quantized with its own scale
        float rmax = 0.0f;
        int hq[32];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float vv[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int q = __float2int_rn(vv[k] * inv);
                hq[i * 4 + k] = q;
                rmax = fmaxf(rmax, fabsf(vv[k] - (float) q * s1));
            }
        }
        const float inv2 = rmax > 0.0f ? 127.0f / rmax : 0.0f;
        sh[b] = s1;
        sl[b] = rmax * (1.0f / 127.0f);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float vv[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
            int ph = 0, pl = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int q = hq[i * 4 + k];
                const int ql = __float2int_rn((vv[k] - (float) q * s1) * inv2);
                ph |= (q & 0xff) << (8 * k);
                pl |= (ql & 0xff) << (8 * k);
            }
            xh[i * 128 + b] = ph;
            xl[i * 128 + b] = pl;
        }
    }
        __syncthreads();
        if (!active) continue;
        float acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float a = 0.0f;
#pragma unroll
            for (int i = 0; i < NBL; ++i) {
                const int b = lane + 32 * i;
                if (b < nb) {
                    const uint4 a0 = wq[r][i][0], a1 = wq[r][i][1];
                    const int w[8] = {(int) a0.x, (int) a0.y, (int) a0.z, (int) a0.w,
                                      (int) a1.x, (int) a1.y, (int) a1.z, (int) a1.w};
                    int th = 0, tl = 0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        th = __dp4a(w[j], xh[j * 128 + b], th);
                        tl = __dp4a(w[j], xl[j * 128 + b], tl);
                    }
                    a += __half2float(ws[r][i]) * ((float) th * sh[b] + (float) tl * sl[b]);
                }
            }
            acc[r] = a;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float a = acc[r];
            for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane == 0 && row0 + r < N) Y[(size_t) tk * N + row0 + r] = a;
        }
    }
}

// Launch a group of GEMVs (same K, rows per warp R=2, 4 warps per block).
inline void launch_gemv_q8_group(const Q8Job * jobs, int nj, int K, cudaStream_t s) {
    Q8Group G{};
    G.nj = nj;
    int total = 0;
    for (int i = 0; i < nj; ++i) {
        G.j[i] = jobs[i];
        total += (jobs[i].N + GQ_R - 1) / GQ_R;
        G.warps_end[i] = total;
    }
    gemv_q8group<GQ_R, 3, GQ_MINB><<<(total + 3) / 4, 128, 0, s>>>(G, K);
}

// Q8_0 GEMV, four warps per row, warps split the K blocks; partials reduced in shared memory (small N).
__global__ void gemv_q8_split4(const int8_t * __restrict__ qs, const __half * __restrict__ sc, const float * __restrict__ x,
                               float * __restrict__ y, int K, int N) {
    __shared__ float red[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rl = warp / 4, part = warp % 4;
    const int row = blockIdx.x * 2 + rl;
    const int nb = K / 32;
    float acc = 0.0f;
    if (row < N) {
        const uint4 * q = reinterpret_cast<const uint4 *>(qs + (size_t) row * K);
        const __half * s = sc + (size_t) row * nb;
        for (int b = part * 32 + lane; b < nb; b += 128) {
            const uint4 a0 = __ldg(q + b * 2), a1 = __ldg(q + b * 2 + 1);
            const float d = __half2float(s[b]);
            const uint32_t w[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float4 * xb = reinterpret_cast<const float4 *>(x + b * 32);
            float t = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float4 v = __ldg(xb + j);
                t += (float) (int8_t) w[j] * v.x + (float) (int8_t) (w[j] >> 8) * v.y
                   + (float) (int8_t) (w[j] >> 16) * v.z + (float) (int8_t) (w[j] >> 24) * v.w;
            }
            acc += d * t;
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (part == 0 && lane == 0 && row < N) {
        float t = 0.0f;
        for (int p = 0; p < 4; ++p) t += red[rl * 4 + p];
        y[row] = t;
    }
}

// Dispatch by shape (measured best per shape on RTX 3090, see q8_bench).
inline void launch_gemv_q8(const int8_t * qs, const __half * sc, const float * x, float * y, int K, int N,
                           cudaStream_t s) {
#ifdef MIKASA_Q8_DP4A
    if (K == 2304 && N == 384) {                        // wrel: keep the split kernel (small)
        gemv_q8_split4<<<(N + 1) / 2, 256, 0, s>>>(qs, sc, x, y, K, N);
    } else {                                            // all other shapes: 2-limb dp4a group kernel
        Q8Job job{qs, sc, x, y, N};
        launch_gemv_q8_group(&job, 1, K, s);
    }
    return;
#endif
    if (K == 2304 && N == 384) {                        // wrel: 4 warps per row
        gemv_q8_split4<<<(N + 1) / 2, 256, 0, s>>>(qs, sc, x, y, K, N);
    } else if (K == 2304 && N == 3072) {                // wq, wgate
        gemv_q8_rows<2><<<(N / 2 + 3) / 4, 128, 0, s>>>(qs, sc, x, y, K, N);
    } else if (K == 2304 && N == 1024) {                // wk, wv
        gemv_q8_rows<2><<<(N / 2 + 1) / 2, 64, 0, s>>>(qs, sc, x, y, K, N);
    } else if (K == 3072 && N == 2304) {                // wo
        gemv_q8_rows<2><<<(N / 2 + 1) / 2, 64, 0, s>>>(qs, sc, x, y, K, N);
    } else {                                            // head and others: 2 rows per warp, 128 threads
        gemv_q8_rows<2><<<((N + 1) / 2 * 32 + 127) / 128, 128, 0, s>>>(qs, sc, x, y, K, N);
    }
}

// F32 weights [N][K], warp per row.
__global__ void gemv_f32(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                         int K, int N) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= N) return;
    float acc = 0.0f;
    const float * row = W + (size_t) warp * K;
    for (int k = lane; k < K; k += 32) acc += row[k] * x[k];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) y[warp] = acc;
}

// BF16 weights [N][K], warp per row.
__global__ void gemv_bf16(const uint16_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                          int K, int N) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= N) return;
    float acc = 0.0f;
    const uint16_t * row = W + (size_t) warp * K;
    for (int k = lane; k < K; k += 32) acc += bf16_to_f32(row[k]) * x[k];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) y[warp] = acc;
}

// Row-per-block GEMVs for K <= 9*256 (E = 2304): 256 threads, each loads its 9 elements up front.
// y[row] = dot(W[row], x). Replaces warp-per-row loops whose loads serialize (latency-bound at 24..128 rows).
__global__ void gemv_bf16_row9(const uint16_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                               int K, int N) {
    __shared__ float red[32];
    const int row = blockIdx.x;
    const uint16_t * wr = W + (size_t) row * K;
    float w[RMS_NV], acc = 0.0f;
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) { const int i = threadIdx.x + 256 * j; w[j] = (i < K) ? bf16_to_f32(wr[i]) : 0.0f; }
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) { const int i = threadIdx.x + 256 * j; if (i < K) acc += w[j] * x[i]; }
    const float t = block_sum(acc, red);
    if (threadIdx.x == 0) y[row] = t;
}

__global__ void gemv_f32_row9(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y,
                              int K, int N) {
    __shared__ float red[32];
    const int row = blockIdx.x;
    const float * wr = W + (size_t) row * K;
    float w[RMS_NV], acc = 0.0f;
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) { const int i = threadIdx.x + 256 * j; w[j] = (i < K) ? wr[i] : 0.0f; }
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) { const int i = threadIdx.x + 256 * j; if (i < K) acc += w[j] * x[i]; }
    const float t = block_sum(acc, red);
    if (threadIdx.x == 0) y[row] = t;
}
__global__ void gemv_f32_row9_b(const float * __restrict__ W, const float * __restrict__ x0, float * __restrict__ y0,
                                int K, int N) {
    __shared__ float red[32];
    const int row = blockIdx.x, tok = blockIdx.y;
    const float * x = x0 + (size_t) tok * K;
    const float * wr = W + (size_t) row * K;
    float w[RMS_NV], acc = 0.0f;
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) { const int i = threadIdx.x + 256 * j; w[j] = (i < K) ? wr[i] : 0.0f; }
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) { const int i = threadIdx.x + 256 * j; if (i < K) acc += w[j] * x[i]; }
    const float dot = block_sum(acc, red);
    if (threadIdx.x == 0) y0[(size_t) tok * N + row] = dot;
}

// NVFP4 SoA: qs u8 [E][N][K/2], sc u8 [E][N][K/16]. Fused over `slots` experts:
// expert = ids[slot] (ids may be null: expert 0), x for slot = x + slot * x_slot_stride.
// Output y[slot][row]. This is the frozen v9 rows=4 LUT kernel.
template <int ROWS>
__global__ void nvfp4_gemv_fused(const uint8_t * __restrict__ qs_all, const uint8_t * __restrict__ sc_all,
                                 const float * __restrict__ x, int64_t x_slot_stride,
                                 float * __restrict__ y, int K, int N, const int * __restrict__ ids) {
    extern __shared__ float xs[];
    __shared__ float lut_ue[256];
    __shared__ float2 lut2[256];
    const int nb = K / 64;
    const int slot = blockIdx.y;
    const int64_t e = ids ? ids[slot] : 0;
    const uint8_t * qs = qs_all + e * (int64_t) N * (K / 2);
    const uint8_t * sc = sc_all + e * (int64_t) N * (K / 16);
    const float * xin = x + slot * x_slot_stride;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        const int b = i >> 6, r = i & 63;
        xs[b * 68 + r] = xin[i];
    }
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        lut_ue[i] = ue4m3_dev((uint8_t) i);
        lut2[i] = make_float2(kE2M1d[i & 15], kE2M1d[i >> 4]);
    }
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * ROWS;
    if (row0 >= N) return;
    float acc[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r] = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const float4 * xb = reinterpret_cast<const float4 *>(xs + b * 68);
        float4 xv[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) xv[i] = xb[i];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const int row = row0 + r;
            if (row < N) {
                const uint4 * q = reinterpret_cast<const uint4 *>(qs + (size_t) row * (K / 2));
                const uint32_t sw = __ldg(reinterpret_cast<const uint32_t *>(sc + (size_t) row * (K / 16)) + b);
                const uint4 a0 = __ldg(q + b * 2), a1 = __ldg(q + b * 2 + 1);
                const uint32_t w[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                float tot = 0.0f;
#pragma unroll
                for (int s2 = 0; s2 < 4; ++s2) {
                    const float d = lut_ue[(sw >> (8 * s2)) & 0xFF];
                    float sub = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int bi = s2 * 8 + j;
                        const uint32_t byte = (w[bi >> 2] >> (8 * (bi & 3))) & 0xFF;
                        const float xl = reinterpret_cast<const float *>(&xv[(s2 * 16 + j) >> 2])[(s2 * 16 + j) & 3];
                        const float xh = reinterpret_cast<const float *>(&xv[(s2 * 16 + j + 8) >> 2])[(s2 * 16 + j + 8) & 3];
                        const float2 v = lut2[byte];
                        sub += v.x * xl + v.y * xh;
                    }
                    tot += d * sub;
                }
                acc[r] += tot;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        float a = acc[r];
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        if (lane == 0 && row0 + r < N) y[(size_t) slot * N + row0 + r] = a;
    }
}

// Same math as nvfp4_gemv_fused<4>, block of 128 threads (4 warps x 4 rows).
__global__ void nvfp4_gemv_fused_t128(const uint8_t * __restrict__ qs_all, const uint8_t * __restrict__ sc_all,
                                      const float * __restrict__ x, int64_t x_slot_stride,
                                      float * __restrict__ y, int K, int N, const int * __restrict__ ids) {
    extern __shared__ float xs[];
    __shared__ float lut_ue[256];
    __shared__ float2 lut2[256];
    constexpr int R = 4, T = 128;
    const int nb = K / 64, slot = blockIdx.y;
    const int64_t e = ids ? ids[slot] : 0;
    const uint8_t * qs = qs_all + e * (int64_t) N * (K / 2);
    const uint8_t * sc = sc_all + e * (int64_t) N * (K / 16);
    const float * xin = x + slot * x_slot_stride;
    for (int i = threadIdx.x; i < K; i += T) { const int b = i >> 6, r = i & 63; xs[b * 68 + r] = xin[i]; }
    for (int i = threadIdx.x; i < 256; i += T) { lut_ue[i] = ue4m3_dev((uint8_t) i); lut2[i] = make_float2(kE2M1d[i & 15], kE2M1d[i >> 4]); }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * (T / 32) + warp) * R;
    if (row0 >= N) return;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const float4 * xb = reinterpret_cast<const float4 *>(xs + b * 68);
        float4 xv[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) xv[i] = xb[i];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < N) {
                const uint4 * q = reinterpret_cast<const uint4 *>(qs + (size_t) row * (K / 2));
                const uint32_t sw = __ldg(reinterpret_cast<const uint32_t *>(sc + (size_t) row * (K / 16)) + b);
                const uint4 a0 = __ldg(q + b * 2), a1 = __ldg(q + b * 2 + 1);
                const uint32_t w[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                float tot = 0.0f;
#pragma unroll
                for (int s2 = 0; s2 < 4; ++s2) {
                    const float d = lut_ue[(sw >> (8 * s2)) & 0xFF];
                    float sub = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int bi = s2 * 8 + j;
                        const uint32_t byte = (w[bi >> 2] >> (8 * (bi & 3))) & 0xFF;
                        const float xl = reinterpret_cast<const float *>(&xv[(s2 * 16 + j) >> 2])[(s2 * 16 + j) & 3];
                        const float xh = reinterpret_cast<const float *>(&xv[(s2 * 16 + j + 8) >> 2])[(s2 * 16 + j + 8) & 3];
                        const float2 v = lut2[byte];
                        sub += v.x * xl + v.y * xh;
                    }
                    tot += d * sub;
                }
                acc[r] += tot;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        float a = acc[r];
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        if (lane == 0 && row0 + r < N) y[(size_t) slot * N + row0 + r] = a;
    }
}

// UE4M3 scale decode by bit construction (exact; same value as ue4m3_dev). Used by the packed kernel
// so the scale lookup needs no shared-memory LDS.
__device__ __forceinline__ float ue4m3_arith(uint32_t x) {
    const uint32_t e = (x >> 3) & 0xF, m = x & 0x7;
    const float norm = __uint_as_float((e + 119u) << 23 | (m << 20));   // (1 + m/8) * 2^(e-8)
    const float sub = (float) m * (1.0f / 1024.0f);                     // e == 0: m * 2^-10
    return (x == 0x7F) ? 0.0f : (e ? norm : sub);
}

// Row-packed NVFP4 expert GEMV (the adopted decomposition, see engine/src/nvfp4_warp_split.cu).
// A warp owns RP = 4 rows and walks RP*NCH (row, 16-byte chunk) units spread over its 32 lanes
// (unit u = lane + 32 t). Consecutive lanes read consecutive chunks of one row, so the weight loads stay
// 128-bit and coalesced. NCH = K/32. Lane utilization is 100% for K=2304 (288 units) and 90% for K=1152.
// Measured on RTX 3090: gate_up 50.2 -> 41.5 us, down 29.4 -> 25.1 us, same results (rel diff ~1e-7).
template <int NCH>
__global__ void __launch_bounds__(128)
nvfp4_gemv_pack4(const uint8_t * __restrict__ qs_all, const uint8_t * __restrict__ sc_all,
                 const float * __restrict__ x, int64_t x_slot_stride, float * __restrict__ y,
                 int K, int N, const int * __restrict__ ids) {
    extern __shared__ float xs[];
    __shared__ float kt[16];
    constexpr int T = 128, RP = 4, UNITS = RP * NCH;
    const int slot = blockIdx.y;
    const int64_t e = ids ? ids[slot] : 0;
    const uint8_t * qs = qs_all + e * (int64_t) N * (K / 2);
    const uint8_t * sc = sc_all + e * (int64_t) N * (K / 16);
    const float * xin = x + slot * x_slot_stride;
    // x is staged scaled by 2^15: the fp16-bit E2M1 decode below yields doubled values * 2^-15 (exact product)
    for (int i = threadIdx.x; i < K; i += T) { const int b = i >> 6, r = i & 63; xs[b * 68 + r] = xin[i] * 32768.0f; }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rowbase = (blockIdx.x * 4 + warp) * RP;
    if (rowbase >= N) return;
    float acc[RP];
#pragma unroll
    for (int r = 0; r < RP; ++r) acc[r] = 0.0f;
#pragma unroll
    for (int u0 = 0; u0 < UNITS; u0 += 32) {
        const int u = u0 + lane;
        if (u < UNITS) {
            const int rs = u / NCH, c = u - rs * NCH;
            const int row = rowbase + rs;
            const int b = c >> 1, half = c & 1;
            float tot = 0.0f;
            if (row < N) {
                const float4 * xb = reinterpret_cast<const float4 *>(xs + b * 68 + half * 32);
                float4 xv[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) xv[i] = xb[i];
                const float * xf = reinterpret_cast<const float *>(xv);
                const uint4 a = __ldg(reinterpret_cast<const uint4 *>(qs + (size_t) row * (K / 2)) + c);
                const uint32_t sw = __ldg(reinterpret_cast<const uint32_t *>(sc + (size_t) row * (K / 16)) + b);
                const uint32_t w[4] = {a.x, a.y, a.z, a.w};
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float d = ue4m3_arith((sw >> (8 * (2 * half + h))) & 0xFF);
                    float sub = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int bi = h * 8 + j;
                        const uint32_t byte = (w[bi >> 2] >> (8 * (bi & 3))) & 0xFF;
                        // E2M1 nibble -> fp16 bits (n&7)<<9 | (n&8)<<12 (value * 2^-15), both nibbles in one word; no LUT, no LDS
                        const uint32_t bu = byte;
                        const uint32_t wpair = ((bu << 9) & 0x0E00u) | ((bu << 12) & 0x8000u)
                                             | ((bu << 21) & 0x0E000000u) | ((bu << 24) & 0x80000000u);
                        const float2 vv = __half22float2(*reinterpret_cast<const __half2 *>(&wpair));
                        sub += vv.x * xf[h * 16 + j] + vv.y * xf[h * 16 + j + 8];
                    }
                    tot += d * sub;
                }
            }
#pragma unroll
            for (int r = 0; r < RP; ++r) acc[r] += (rs == r) ? tot : 0.0f;
        }
    }
#pragma unroll
    for (int r = 0; r < RP; ++r) {
        float a = acc[r];
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        if (lane == 0 && rowbase + r < N) y[(size_t) slot * N + rowbase + r] = a;
    }
}

// Launch helper: smem = (K/64)*68 floats.
inline void launch_nvfp4_fused(const uint8_t * qs_all, const uint8_t * sc_all, const float * x, int64_t x_slot_stride,
                               float * y, int K, int N, const int * ids, int slots, cudaStream_t s) {
    const size_t smem = (size_t) (K / 64) * 68 * sizeof(float);
    if (N % 16 == 0 && (K == 2304 || K == 1152)) {
        // row-packed decomposition (4 rows per warp): faster for both expert shapes, see nvfp4_gemv_pack4
        dim3 grid(N / 16, slots);
        if (K == 2304) nvfp4_gemv_pack4<72><<<grid, 128, smem, s>>>(qs_all, sc_all, x, x_slot_stride, y, K, N, ids);
        else           nvfp4_gemv_pack4<36><<<grid, 128, smem, s>>>(qs_all, sc_all, x, x_slot_stride, y, K, N, ids);
        return;
    }
    // 4 rows per warp, 4 warps per block: measured best (nvfp4_sweep), same per-row math as the 256-thread variant
    dim3 grid((N + 15) / 16, slots);
    nvfp4_gemv_fused_t128<<<grid, 128, smem, s>>>(qs_all, sc_all, x, x_slot_stride, y, K, N, ids);
}

// ---------------------------------------------------------- norms, clip ----

// out[r][i] = in[r][i] * rsqrt(mean(in[r]^2) + eps) * (w ? w[i] : 1). One block per row.
__global__ void k_rms_rows(const float * __restrict__ in, const float * __restrict__ w, float * __restrict__ out,
                           int n, float eps) {
    __shared__ float red[32];
    const float * a = in + (size_t) blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += a[i] * a[i];
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = a[i] * inv;
        if (w) v *= w[i];
        out[(size_t) blockIdx.x * n + i] = v;
    }
}

// RMS-normalize S states without staging them: row s comes from head[s] for s < nhead, else tail.
// Grid = S, block = 256, out row s = rms(row s) (no weight). Same math as k_rms_rows.
__global__ void k_rms_states(const float * __restrict__ head, int nhead, const float * __restrict__ tail,
                             float * __restrict__ out, int n, float eps) {
    __shared__ float red[32];
    const int st = blockIdx.x;
    const float * in = st < nhead ? head + (size_t) st * n : tail;
    float * o = out + (size_t) st * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += in[i] * in[i];
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) o[i] = in[i] * inv;
}

// Two RMS norms in one launch: out[0:n] = rms(a), out[n:2n] = rms(b). Grid = 2, block = 256.
__global__ void k_rms2_rows(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ out, int n, float eps) {
    __shared__ float red[32];
    const float * in = blockIdx.x ? b : a;
    float * o = out + (size_t) blockIdx.x * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += in[i] * in[i];
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) o[i] = in[i] * inv;
}

// Per-head clip (inkling2 clip()): optional per-channel scale, then rows over L2 norm thr are shrunk.
// One block per head, blockDim >= dim.
__global__ void k_clip_heads(const float * __restrict__ in, const float * __restrict__ scale, float * __restrict__ out,
                             int dim, float thr) {
    __shared__ float red[32];
    const int h = blockIdx.x, d = threadIdx.x;
    float v = 0.0f;
    if (d < dim) {
        v = in[h * dim + d];
        if (scale) v *= scale[h * dim + d];
    }
    float ss = block_sum(d < dim ? v * v : 0.0f, red);
    float norm = sqrtf(ss) + 1e-6f;
    float f = fminf(1.0f, thr / norm);
    if (d < dim) out[h * dim + d] = v * f;
}

// Causal short conv with residual (convolve() with zero dynamic taps). state = last 3 inputs [3][C].
// out = (cur + sum_j w[c][j] * hist_j) / sqrt(5), then state shifts.
__global__ void k_conv4(const float * __restrict__ in, float * __restrict__ state, const float * __restrict__ w,
                        float * __restrict__ out, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float h0 = state[c], h1 = state[C + c], h2 = state[2 * C + c];
    const float cur = in[c];
    const float y = w[c * 4 + 0] * h0 + w[c * 4 + 1] * h1 + w[c * 4 + 2] * h2 + w[c * 4 + 3] * cur;
    out[c] = (cur + y) * 0.44721359549995794f;  // 1/sqrt(5)
    state[c] = h1;
    state[C + c] = h2;
    state[2 * C + c] = cur;
}

// ------------------------------------------------------- MoE, mix ----

// mix(blocks=[a, b], cur=b, query): rms-normalize both states, softmax over 2 dot products / sqrt(E),
// out = sum_s p_s * norm_s. One block of 256 threads.
__global__ void k_mix2(const float * __restrict__ a, const float * __restrict__ b, const float * __restrict__ q,
                       float * __restrict__ out, int E) {
    __shared__ float red[32];
    __shared__ float p[2];
    const float eps = 1e-6f;
    float ssa = 0.0f, ssb = 0.0f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) { ssa += a[i] * a[i]; ssb += b[i] * b[i]; }
    ssa = block_sum(ssa, red);
    ssb = block_sum(ssb, red);
    const float ia = rsqrtf(ssa / E + eps), ib = rsqrtf(ssb / E + eps);
    float da = 0.0f, db = 0.0f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        da += a[i] * ia * q[i];
        db += b[i] * ib * q[i];
    }
    da = block_sum(da, red);
    db = block_sum(db, red);
    if (threadIdx.x == 0) {
        const float s0 = da / sqrtf((float) E), s1 = db / sqrtf((float) E);
        const float m = fmaxf(s0, s1);
        const float e0 = expf(s0 - m), e1 = expf(s1 - m);
        p[0] = e0 / (e0 + e1);
        p[1] = e1 / (e0 + e1);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        out[i] = p[0] * (a[i] * ia) + p[1] * (b[i] * ib);
    }
}

// Router: probs = sigmoid(logits), top-8 on probs + bias (ties: smallest index), weights = probs / (sum + 1e-20) * scale.
// Single block of 128 threads (one per expert). Writes ids[8], wts[8].
// Router selection tolerance: scores within this are a tie, broken by the lower expert index. Decode and chunk paths
// then pick the same experts even when their last bits differ (a near-exact tie at the 8th expert flipped before).
constexpr float ROUTE_TOL = 1e-6f;
__device__ __forceinline__ void router_top8_dev(const float * __restrict__ logits, const float * __restrict__ bias,
                              int * __restrict__ ids, float * __restrict__ wts, float scale) {
    __shared__ float probs[128];
    __shared__ float sel[128];
    __shared__ float wv[4];
    __shared__ int wi[4];
    __shared__ int chosen[8];
    const int e = threadIdx.x;
    const float pr = 1.0f / (1.0f + expf(-logits[e]));
    probs[e] = pr;
    sel[e] = pr + bias[e];
    __syncthreads();
    const int lane = e & 31, warp = e >> 5;
    for (int k = 0; k < 8; ++k) {
        bool used = false;
        for (int u = 0; u < k; ++u) used |= (chosen[u] == e);
        float v = used ? -INFINITY : sel[e];
        int idx = e;
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, off);
            const int oi = __shfl_xor_sync(0xffffffffu, idx, off);
            if (ov > v + ROUTE_TOL || (fabsf(ov - v) <= ROUTE_TOL && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { wv[warp] = v; wi[warp] = idx; }
        __syncthreads();
        if (e == 0) {
            float bv = wv[0];
            int bi = wi[0];
            for (int w = 1; w < 4; ++w)
                if (wv[w] > bv + ROUTE_TOL || (fabsf(wv[w] - bv) <= ROUTE_TOL && wi[w] < bi)) { bv = wv[w]; bi = wi[w]; }
            chosen[k] = bi;
            ids[k] = bi;
        }
        __syncthreads();
    }
    if (e == 0) {
        float sum = 0.0f;
        for (int k = 0; k < 8; ++k) sum += probs[chosen[k]];
        sum += 1e-20f;
        for (int k = 0; k < 8; ++k) wts[k] = probs[chosen[k]] / sum * scale;
    }
}

__global__ void k_router_top8(const float * __restrict__ logits, const float * __restrict__ bias,
                              int * __restrict__ ids, float * __restrict__ wts, float scale) {
    router_top8_dev(logits, bias, ids, wts, scale);
}
// one block of NEXP threads per token: logits [M][NEXP] -> ids [M][8], wts [M][8]
__global__ void k_router_top8_b(const float * __restrict__ logits, const float * __restrict__ bias,
                                int * __restrict__ ids, float * __restrict__ wts, float scale) {
    const int t = blockIdx.x;
    router_top8_dev(logits + (size_t) t * 128, bias, ids + t * 8, wts + t * 8, scale);
}

// SITU on gate_up of the 8 slots: gu[s][0:1152] = gate, gu[s][1152:2304] = up, both scaled by gu_scale[expert].
// h[s][i] = beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb).
__global__ void k_situ(const float * __restrict__ gu, const float * __restrict__ gu_scale, const int * __restrict__ ids,
                       float * __restrict__ h, float beta, float lb) {
    const int s = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1152) return;
    const float sc = gu_scale[ids[s]];
    const float g = gu[s * 2304 + i] * sc;
    const float u = gu[s * 2304 + 1152 + i] * sc;
    const float act = beta * tanhf(g / beta) * (1.0f / (1.0f + expf(-g)));
    const float up = lb * tanhf(u / lb);
    h[s * 1152 + i] = act * up;
}

// moe_out[i] = sum_s wts[s] * down_scale[ids[s]] * dn[s][i]
__global__ void k_moe_sum(const float * __restrict__ dn, const float * __restrict__ dn_scale, const int * __restrict__ ids,
                          const float * __restrict__ wts, float * __restrict__ out, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float acc = 0.0f;
    for (int s = 0; s < 8; ++s) acc += wts[s] * dn_scale[ids[s]] * dn[s * N + i];
    out[i] = acc;
}

// Gate: out[i] = o[i] * sigmoid(g[i]).
__global__ void k_gate_mul(const float * __restrict__ o, const float * __restrict__ g, float * __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = o[i] * (1.0f / (1.0f + expf(-g[i])));
}

// Attention for one query position (decode), one block of 128 threads per head.
// Q [24][128] (clipped), K/V cache [T][8][128], R [24][16] (clipped), relW [1024][16], sink [24].
// bias(h, j) = sum_r relW[pos - j][r] * R[h][r] - sink[h]; keys j in [max(0, pos-1023), pos].
// p = exp(s - m) / (exp(-m) + sum exp(s - m)) with the zero sink logit.
__global__ void k_attn_decode(const float * __restrict__ Q, const float * __restrict__ Kc, const float * __restrict__ Vc,
                              const float * __restrict__ R, const float * __restrict__ relW, const float * __restrict__ sink,
                              int pos, float * __restrict__ O) {
    __shared__ float q[128];
    __shared__ float r[16];
    __shared__ float sc[1024];
    __shared__ float denom;
    const int h = blockIdx.x, tid = threadIdx.x, kvh = h / 3;
    q[tid] = Q[h * 128 + tid];
    if (tid < 16) r[tid] = R[h * 16 + tid];
    __syncthreads();
    const int j0 = pos - 1023 > 0 ? pos - 1023 : 0;
    const int nk = pos - j0 + 1;
    const float inv_sqrt_d = 0.08838834764831845f;  // 1/sqrt(128)
    for (int j = j0 + tid; j <= pos; j += blockDim.x) {
        const int d = pos - j;
        float rb = 0.0f;
        for (int k = 0; k < 16; ++k) rb += relW[d * 16 + k] * r[k];
        const float bias = rb - sink[h];
        const float * kp = Kc + ((size_t) j * 8 + kvh) * 128;
        float dot = 0.0f;
        for (int dd = 0; dd < 128; ++dd) dot += q[dd] * kp[dd];
        sc[j - j0] = dot * inv_sqrt_d + bias;
    }
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;  // zero sink logit
        for (int i = 0; i < nk; ++i) m = fmaxf(m, sc[i]);
        float den = expf(-m);
        for (int i = 0; i < nk; ++i) {
            sc[i] = expf(sc[i] - m);
            den += sc[i];
        }
        denom = den;
    }
    __syncthreads();
    float o = 0.0f;
    for (int i = 0; i < nk; ++i) o += sc[i] * Vc[((size_t) (j0 + i) * 8 + kvh) * 128 + tid];
    O[h * 128 + tid] = o / denom;
}

__global__ void k_add(const float * a, const float * __restrict__ b, float * __restrict__ out, int n) {  // a may alias out
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

// Token embedding row gather from Q8 SoA: out[i] = qs[tok][i] * sc[tok][i/32].
__global__ void k_embed_q8(const int8_t * __restrict__ qs, const __half * __restrict__ sc, int tok, int E,
                           float * __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    out[i] = (float) qs[(size_t) tok * E + i] * __half2float(sc[(size_t) tok * (E / 32) + i / 32]);
}

// ------------------------------------------------ inkling2 layer extras ----

// Causal conv with input-dependent taps (dynamic). Taps per KV head h (C/8 channels each): dyn[h*4 + lag].
// y = sum_j w[c][j] * x_{t+j-3} + sum_lag tap[h][lag] * x_{t-lag};  out = (cur + y) / 3.
__global__ void k_conv4_dyn(const float * __restrict__ in, float * __restrict__ state, const float * __restrict__ w,
                            const float * __restrict__ dyn, float * __restrict__ out, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float h0 = state[c], h1 = state[C + c], h2 = state[2 * C + c];
    const float cur = in[c];
    const int head = c / (C / 8);
    const float * tap = dyn + head * 4;
    const float y = w[c * 4 + 0] * h0 + w[c * 4 + 1] * h1 + w[c * 4 + 2] * h2 + w[c * 4 + 3] * cur
                  + tap[0] * cur + tap[1] * h2 + tap[2] * h1 + tap[3] * h0;
    out[c] = (cur + y) * (1.0f / 3.0f);
    state[c] = h1;
    state[C + c] = h2;
    state[2 * C + c] = cur;
}

__global__ void k_scale_inplace(float * __restrict__ v, int n, float s) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) v[i] *= s;
}

// Multi-query mix, stage 1: scores[q][s] = <nst[s], query[q]> / sqrt(E). One block per (q, s).
__global__ void k_mix_scores(const float * __restrict__ nst, const float * __restrict__ q, float * __restrict__ scores,
                             int S, int E) {
    __shared__ float red[32];
    const int qi = blockIdx.x / S, si = blockIdx.x % S;
    float d = 0.0f;
    for (int i = threadIdx.x; i < E; i += blockDim.x) d += nst[si * E + i] * q[qi * E + i];
    d = block_sum(d, red);
    if (threadIdx.x == 0) scores[qi * S + si] = d / sqrtf((float) E);
}

// Stage 2: softmax over S per query row. One block of 32 threads per query.
__global__ void k_softmax_rows(float * __restrict__ scores, int S) {
    if (threadIdx.x != 0) return;
    float * r = scores + blockIdx.x * S;
    float m = r[0];
    for (int i = 1; i < S; ++i) m = fmaxf(m, r[i]);
    float s = 0.0f;
    for (int i = 0; i < S; ++i) { r[i] = expf(r[i] - m); s += r[i]; }
    for (int i = 0; i < S; ++i) r[i] /= s;
}

// Stage 3: out[q][i] = sum_s p[q][s] * nst[s][i].
__global__ void k_mix_out(const float * __restrict__ nst, const float * __restrict__ probs, float * __restrict__ out,
                          int S, int E) {
    const int qi = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    float a = 0.0f;
    for (int s = 0; s < S; ++s) a += probs[qi * S + s] * nst[s * E + i];
    out[qi * E + i] = a;
}

// Fused mix stage 1: one block per state s (row from head/tail). Computes the state's RMS scale and the
// scaled dot product with each of the nq queries (score = <rms(state), q> / sqrt(E)); writes scores[q][s], inv[s].
// Same math as k_rms_states + k_mix_scores, but the states are read once and not written back. nq <= 3.
__global__ void k_mix_scores2(const float * __restrict__ head, int nhead, const float * __restrict__ tail,
                              const float * __restrict__ q, int nq, float * __restrict__ scores,
                              float * __restrict__ inv_out, int S, int E, float eps) {
    __shared__ float red[4][32];
    const int st = blockIdx.x;
    const float * in = st < nhead ? head + (size_t) st * E : tail;
    // three query slots, fixed indices (registers, no local memory); slots >= nq are ignored
    float ss = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
    float v[RMS_NV];
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) { const int i = threadIdx.x + 256 * j; v[j] = (i < E) ? in[i] : 0.0f; }
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) {
        const int i = threadIdx.x + 256 * j;
        if (i < E) {
            ss += v[j] * v[j];
            d0 += v[j] * q[i];
            if (nq > 1) d1 += v[j] * q[E + i];
            if (nq > 2) d2 += v[j] * q[2 * E + i];
        }
    }
    const float inv = rsqrtf(block_sum(ss, red[3]) / E + eps);
    const float sc = 1.0f / sqrtf((float) E);
    const float dd0 = block_sum(d0, red[0]);
    const float dd1 = block_sum(d1, red[1]);
    const float dd2 = block_sum(d2, red[2]);
    if (threadIdx.x == 0) {
        scores[st] = dd0 * inv * sc;
        if (nq > 1) scores[S + st] = dd1 * inv * sc;
        if (nq > 2) scores[2 * S + st] = dd2 * inv * sc;
        inv_out[st] = inv;
    }
}

// Fused mix stage 2: out[q][i] = sum_s softmax_s(scores[q])_s * inv[s] * state_s[i]. Each block recomputes
// the S-way softmax of its query row (S <= 49, negligible) and writes one 256-element slice of out.
__global__ void k_mix_out2(const float * __restrict__ head, int nhead, const float * __restrict__ tail,
                           const float * __restrict__ scores, const float * __restrict__ inv, float * __restrict__ out,
                           int S, int E) {
    const int qi = blockIdx.y;
    const float * sc = scores + qi * S;
    float m = sc[0];
    for (int s = 1; s < S; ++s) m = fmaxf(m, sc[s]);
    float tot = 0.0f;
    for (int s = 0; s < S; ++s) tot += expf(sc[s] - m);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    float a = 0.0f;
    for (int s = 0; s < S; ++s) {
        const float p = expf(sc[s] - m) / tot;
        const float * in = s < nhead ? head + (size_t) s * E : tail;
        a += p * inv[s] * in[i];
    }
    out[qi * E + i] = a;
}

// k_moe_sum followed by k_conv4_res, fused (the conv is per channel, so each thread needs only moe[c]).
// Also writes moe (for the dumper). cur = res + conv(moe).
__global__ void k_moe_conv_res(const float * __restrict__ dn, const float * __restrict__ dn_scale, const int * __restrict__ ids,
                               const float * __restrict__ wts, float * __restrict__ moe, float * state,
                               const float * __restrict__ w, const float * res, float * out, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float acc = 0.0f;
    for (int s2 = 0; s2 < 8; ++s2) acc += wts[s2] * dn_scale[ids[s2]] * dn[s2 * C + c];
    moe[c] = acc;
    const float h0 = state[c], h1 = state[C + c], h2 = state[2 * C + c];
    const float y = w[c * 4 + 0] * h0 + w[c * 4 + 1] * h1 + w[c * 4 + 2] * h2 + w[c * 4 + 3] * acc;
    const float v = (acc + y) * 0.44721359549995794f;
    state[c] = h1;
    state[C + c] = h2;
    state[2 * C + c] = acc;
    out[c] = res[c] + v;
}

// Causal short conv (as k_conv4) with the residual add fused: out = add ? res + conv : conv.
// res may alias out (same element, read before write).
__global__ void k_conv4_res(const float * in, float * state, const float * __restrict__ w, const float * res,
                            float * out, int C, int add) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float h0 = state[c], h1 = state[C + c], h2 = state[2 * C + c];
    const float cur = in[c];
    const float y = w[c * 4 + 0] * h0 + w[c * 4 + 1] * h1 + w[c * 4 + 2] * h2 + w[c * 4 + 3] * cur;
    const float v = (cur + y) * 0.44721359549995794f;   // 1/sqrt(5)
    state[c] = h1;
    state[C + c] = h2;
    state[2 * C + c] = cur;
    out[c] = add ? res[c] + v : v;
}

// Two independent k_conv4 launches in one grid (blockIdx.y = 0 for K, 1 for V).
__global__ void k_conv4_pair(const float * in0, float * st0, const float * __restrict__ w0, float * out0,
                             const float * in1, float * st1, const float * __restrict__ w1, float * out1, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float * in = blockIdx.y ? in1 : in0;
    float * st = blockIdx.y ? st1 : st0;
    const float * w = blockIdx.y ? w1 : w0;
    float * out = blockIdx.y ? out1 : out0;
    const float h0 = st[c], h1 = st[C + c], h2 = st[2 * C + c];
    const float cur = in[c];
    const float y = w[c * 4 + 0] * h0 + w[c * 4 + 1] * h1 + w[c * 4 + 2] * h2 + w[c * 4 + 3] * cur;
    out[c] = (cur + y) * 0.44721359549995794f;
    st[c] = h1;
    st[C + c] = h2;
    st[2 * C + c] = cur;
}

// gemv of the 2E-vector [rms(a); rms(b)] (no weights) with a row-major W, one block per row, 256 threads.
// Same result as k_rms2_rows followed by gemv_f32_row8, without materializing the normalized vector.
__global__ void gemv_f32_row8_rms2(const float * __restrict__ W, const float * a, const float * b,
                                   float * __restrict__ y, int n, float eps) {
    __shared__ float ra[32], rb[32], rr[32];
    float sa = 0.0f, sb = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) { sa += a[i] * a[i]; sb += b[i] * b[i]; }
    const float inva = rsqrtf(block_sum(sa, ra) / n + eps);
    const float invb = rsqrtf(block_sum(sb, rb) / n + eps);
    const int row = blockIdx.x, K = 2 * n;
    const float * wr = W + (size_t) row * K;
    float acc = 0.0f;
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        const float xk = (k < n) ? a[k] * inva : b[k - n] * invb;
        acc += wr[k] * xk;
    }
    const float t = block_sum(acc, rr);
    if (threadIdx.x == 0) y[row] = t;
}

// Per-head clip of one head (dim <= blockDim), same math as k_clip_heads.
__device__ __forceinline__ void clip_head(const float * in, const float * scale, float * out, int dim, float thr, int d,
                                          float * red) {
    float v = 0.0f;
    if (d < dim) { v = in[d]; if (scale) v *= scale[d]; }
    const float ss = block_sum(d < dim ? v * v : 0.0f, red);
    const float f = fminf(1.0f, thr / (sqrtf(ss) + 1e-6f));
    if (d < dim) out[d] = v * f;
}

// Q clip (NH heads, HD) and R clip (NH heads, NREL) in one launch: blocks [0,NH) do Q, [NH,2NH) do R. blockDim = 128.
__global__ void k_clip_qr(const float * Qv, const float * qscale, float * Qc, int qdim, float qthr,
                          const float * R0, const float * rscale, float * Rc, int rdim, float rthr, int NHh) {
    __shared__ float red[32];
    const int b = blockIdx.x, d = threadIdx.x;
    if (b < NHh) clip_head(Qv + b * qdim, qscale ? qscale + b * qdim : nullptr, Qc + b * qdim, qdim, qthr, d, red);
    else { const int h = b - NHh; clip_head(R0 + h * rdim, rscale ? rscale + h * rdim : nullptr, Rc + h * rdim, rdim, rthr, d, red); }
}

// K clip at pos (blocks [0,NKV)) and V rms at pos (blocks [NKV,2NKV)) in one launch; cache row stride NKV*dim.
// blockDim = 256 (dim <= 256). Same math as k_clip_heads_pos and k_rms_heads_pos.
constexpr int KV_BLK = 16;   // tokens per KV block (paged cache; see block table in inkling_model.cu)
// ring > 0: sliding-window layer with a ring buffer of `ring` rows (row = j % ring); otherwise the block table.
constexpr int SWA_RING = 1024 + 128;   // sliding-window ring rows: window (1024) + a chunk of 128, so a chunk's writes never reach a row an earlier token's window still needs
__device__ __forceinline__ int kv_phys(const int * __restrict__ bt, int j, int ring) {
    return ring > 0 ? j % ring : bt[j / KV_BLK] * KV_BLK + j % KV_BLK;
}

__global__ void k_kclip_vrms_pos(const float * Kconv, __half * kbase, float thr, const float * Vconv, __half * vbase,
                                 const int * pos_p, int NKVh, int dim, float eps, const int * __restrict__ bt, int ring) {
    __shared__ float red[32];
    const int b = blockIdx.x, d = threadIdx.x;
    const int pos = kv_phys(bt, *pos_p, ring);
    if (b < NKVh) {
        const float * in = Kconv + b * dim;
        float v = (d < dim) ? in[d] : 0.0f;
        const float ss = block_sum(d < dim ? v * v : 0.0f, red);
        const float f = fminf(1.0f, thr / (sqrtf(ss) + 1e-6f));
        if (d < dim) kbase[(size_t) pos * NKVh * dim + b * dim + d] = __float2half(v * f);
    } else {
        const int h = b - NKVh;
        const float v = (d < dim) ? Vconv[h * dim + d] : 0.0f;
        const float ss = block_sum(v * v, red);
        const float inv = rsqrtf(ss / dim + eps);
        if (d < dim) vbase[(size_t) pos * NKVh * dim + h * dim + d] = __float2half(v * inv);
    }
}

// ---- register-resident RMS kernels for n <= 9*256 (E = 2304): all loads issued before the reduction.
// Same math as k_rms_rows / k_rms_rows3 / k_rms2_rows: out = in * rsqrt(mean(in^2) + eps) * w (w optional).
__global__ void k_rms_rows9(const float * __restrict__ in, const float * __restrict__ w, float * __restrict__ out,
                            int n, float eps) {
    __shared__ float red[32];
    float v[RMS_NV], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) { const int i = threadIdx.x + 256 * j; v[j] = (i < n) ? in[i] : 0.0f; ss += v[j] * v[j]; }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / n + eps);
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) {
        const int i = threadIdx.x + 256 * j;
        if (i < n) out[i] = (v[j] * inv) * (w ? w[i] : 1.0f);
    }
}

// Three rows (blockIdx.x = 0..2) with their own weights (see k_rms_rows3).
__global__ void k_rms_rows3_9(const float * __restrict__ in, const float * __restrict__ w0, const float * __restrict__ w1,
                              const float * __restrict__ w2, float * __restrict__ out, int n, float eps) {
    __shared__ float red[32];
    const int r = blockIdx.x;
    const float * w = (r == 0) ? w0 : (r == 1 ? w1 : w2);
    const float * a = in + (size_t) r * n;
    float v[RMS_NV], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) { const int i = threadIdx.x + 256 * j; v[j] = (i < n) ? a[i] : 0.0f; ss += v[j] * v[j]; }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / n + eps);
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) {
        const int i = threadIdx.x + 256 * j;
        if (i < n) out[(size_t) r * n + i] = v[j] * inv * w[i];
    }
}

// Two rows (blockIdx.x = 0: rms(a), 1: rms(b)) into out[0:n] and out[n:2n] (see k_rms2_rows).
__global__ void k_rms2_rows9(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ out,
                             int n, float eps) {
    __shared__ float red[32];
    const float * in = blockIdx.x ? b : a;
    float * o = out + (size_t) blockIdx.x * n;
    float v[RMS_NV], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) { const int i = threadIdx.x + 256 * j; v[j] = (i < n) ? in[i] : 0.0f; ss += v[j] * v[j]; }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / n + eps);
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) {
        const int i = threadIdx.x + 256 * j;
        if (i < n) o[i] = v[j] * inv;
    }
}

// loop control output: (1 - tanh(f)) * cur + tanh(g) * msg
__global__ void k_ctrl_out(const float * __restrict__ cur, const float * __restrict__ msg, const float * __restrict__ g,
                           const float * __restrict__ f, float * __restrict__ out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = (1.0f - tanhf(f[i])) * cur[i] + tanhf(g[i]) * msg[i];
}

// Attention for one query position. window > 0: keys in [pos-window+1, pos] (SWA); window == 0: all keys.
// Relative bias uses row d = pos - j when d < 1024, else zero row. Requires pos < 1024 (smem scores).
__global__ void k_attn_decode_gen(const float * __restrict__ Q, const float * __restrict__ Kc, const float * __restrict__ Vc,
                                  const float * __restrict__ R, const float * __restrict__ relW, const float * __restrict__ sink,
                                  const int * __restrict__ pos_p, int window, float * __restrict__ O,
                                  const float * __restrict__ G, float * __restrict__ gated, const int * __restrict__ bt) {
    // Online softmax over tiles of 1024 positions: any context length (full layers attend over pos+1 keys).
    // The zero sink is the initial state (max 0, denominator 1), as in the one-tile formulation.
    const int pos = *pos_p;   // logical; physical rows are kv_phys(bt, j)
    __shared__ float q[128];
    __shared__ float r[16];
    __shared__ float sc[1024];
    __shared__ float mrun, denom, scale_sh;
    const int h = blockIdx.x, tid = threadIdx.x, kvh = h / 3;
    q[tid] = Q[h * 128 + tid];
    if (tid < 16) r[tid] = R[h * 16 + tid];
    if (tid == 0) { mrun = 0.0f; denom = 1.0f; }
    __syncthreads();
    const int j0 = (window > 0 && pos - window + 1 > 0) ? pos - window + 1 : 0;
    const float inv_sqrt_d = 0.08838834764831845f;
    float o = 0.0f;
    for (int t0 = j0; t0 <= pos; t0 += 1024) {
        const int t1 = min(pos, t0 + 1023);
        const int n = t1 - t0 + 1;
        for (int j = t0 + tid; j <= t1; j += blockDim.x) {
            const int d = pos - j;
            float rb = 0.0f;
            if (d < 1024) {
                for (int k = 0; k < 16; ++k) rb += relW[d * 16 + k] * r[k];
            }
            const float bias = rb - sink[h];
            const float * kp = Kc + ((size_t) kv_phys(bt, j, window > 0 ? SWA_RING : 0) * 8 + kvh) * 128;
            float dot = 0.0f;
            for (int dd = 0; dd < 128; ++dd) dot += q[dd] * kp[dd];
            sc[j - t0] = dot * inv_sqrt_d + bias;
        }
        __syncthreads();
        if (tid == 0) {
            float tm = mrun;
            for (int i = 0; i < n; ++i) tm = fmaxf(tm, sc[i]);
            const float scale = expf(mrun - tm);
            denom *= scale;
            for (int i = 0; i < n; ++i) { sc[i] = expf(sc[i] - tm); denom += sc[i]; }
            mrun = tm;
            scale_sh = scale;
        }
        __syncthreads();
        o *= scale_sh;
        for (int i = 0; i < n; ++i) o += sc[i] * Vc[((size_t) kv_phys(bt, t0 + i, window > 0 ? SWA_RING : 0) * 8 + kvh) * 128 + tid];
        __syncthreads();
    }
    O[h * 128 + tid] = o / denom;
    // gate fused in: gated = O * sigmoid(G)   (same as k_gate_mul)
    if (G) gated[h * 128 + tid] = (o / denom) * (1.0f / (1.0f + expf(-G[h * 128 + tid])));
}

// Split-KV decode attention (flash-decoding). Grid (NH heads, ASPLIT splits): each block owns a chunk of the
// visible positions for one head, warp-cooperative dot products over coalesced K rows, and an online softmax
// over 512-position tiles. k_attn_combine merges the splits and adds the zero sink (logit 0), then gates.
constexpr int ASPLIT = 16;
constexpr int ATILE = 512;
__global__ void __launch_bounds__(128) k_attn_split(const float * __restrict__ Q, const __half * __restrict__ Kc,
                                                    const __half * __restrict__ Vc, const float * __restrict__ R,
                                                    const float * __restrict__ relW, const float * __restrict__ sink,
                                                    const int * __restrict__ pos_p, int window, float * __restrict__ part,
                                                    const int * __restrict__ bt) {
    const int pos = *pos_p;
    const int h = blockIdx.x, sp = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, kvh = h / 3;
    __shared__ float r[16];
    __shared__ float sc[ATILE];
    __shared__ float mrun, drun, scale_sh;
    const float4 q4 = reinterpret_cast<const float4 *>(Q + h * 128)[lane];
    if (tid < 16) r[tid] = R[h * 16 + tid];
    if (tid == 0) { mrun = -1e30f; drun = 0.0f; }
    __syncthreads();
    const int j0 = (window > 0 && pos - window + 1 > 0) ? pos - window + 1 : 0;
    const int nk = pos - j0 + 1;
    const int chunk = (nk + ASPLIT - 1) / ASPLIT;
    const int a = j0 + sp * chunk, b = min(pos, a + chunk - 1);
    const float inv_sqrt_d = 0.08838834764831845f;
    float o = 0.0f;
    for (int t0 = a; t0 <= b; t0 += ATILE) {
        const int t1 = min(b, t0 + ATILE - 1), n = t1 - t0 + 1;
        for (int jj = warp; jj < n; jj += 4) {
            const int j = t0 + jj, d = pos - j;
            const __half2 * kp = reinterpret_cast<const __half2 *>(Kc + ((size_t) kv_phys(bt, j, window > 0 ? SWA_RING : 0) * 8 + kvh) * 128) + 2 * lane;
            const float2 k01 = __half22float2(kp[0]), k23 = __half22float2(kp[1]);
            const float4 kv = make_float4(k01.x, k01.y, k23.x, k23.y);
            float dot = q4.x * kv.x + q4.y * kv.y + q4.z * kv.z + q4.w * kv.w;
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            if (lane == 0) {
                float rb = 0.0f;
                if (d < 1024) for (int k = 0; k < 16; ++k) rb += relW[d * 16 + k] * r[k];
                sc[jj] = dot * inv_sqrt_d + (rb - sink[h]);
            }
        }
        __syncthreads();
        if (tid == 0) {
            float tm = mrun;
            for (int i = 0; i < n; ++i) tm = fmaxf(tm, sc[i]);
            const float scale = expf(mrun - tm);
            drun *= scale;
            for (int i = 0; i < n; ++i) { sc[i] = expf(sc[i] - tm); drun += sc[i]; }
            mrun = tm;
            scale_sh = scale;
        }
        __syncthreads();
        o *= scale_sh;
        for (int i = 0; i < n; ++i) o += sc[i] * __half2float(Vc[((size_t) kv_phys(bt, t0 + i, window > 0 ? SWA_RING : 0) * 8 + kvh) * 128 + tid]);
        __syncthreads();
    }
    float * dst = part + ((size_t) h * ASPLIT + sp) * 130;
    if (tid == 0) { dst[0] = mrun; dst[1] = drun; }
    dst[2 + tid] = o;
}

// Merge the splits of each head (the zero sink is the initial state: max 0, denominator 1), then gate.
__global__ void k_attn_combine(const float * __restrict__ part, float * __restrict__ O, const float * __restrict__ G,
                               float * __restrict__ gated) {
    const int h = blockIdx.x, tid = threadIdx.x;
    float M = 0.0f;
    for (int sp = 0; sp < ASPLIT; ++sp) M = fmaxf(M, part[((size_t) h * ASPLIT + sp) * 130]);
    float D = expf(-M), o = 0.0f;
    for (int sp = 0; sp < ASPLIT; ++sp) {
        const float * src = part + ((size_t) h * ASPLIT + sp) * 130;
        const float w = expf(src[0] - M);
        D += w * src[1];
        o += w * src[2 + tid];
    }
    O[h * 128 + tid] = o / D;
    if (G) gated[h * 128 + tid] = (o / D) * (1.0f / (1.0f + expf(-G[h * 128 + tid])));
}

__global__ void k_softcap_cut(float * __restrict__ logits, int n, float cap) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) logits[i] = cap * tanhf(logits[i] / cap);
}

// Q8_0 experts in SoA: qs int8 [E][N][K], sc half [E][N][K/32]. Two rows per warp, grid.y = slots.
__global__ void q8_experts_rows2(const int8_t * __restrict__ qs_all, const __half * __restrict__ sc_all,
                                 const float * __restrict__ x, int64_t x_slot_stride, float * __restrict__ y,
                                 int K, int N, const int * __restrict__ ids) {
    const int slot = blockIdx.y;
    const int64_t e = ids ? ids[slot] : 0;
    const int8_t * qs = qs_all + e * (int64_t) N * K;
    const __half * sc = sc_all + e * (int64_t) N * (K / 32);
    const float * xin = x + slot * x_slot_stride;
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = warp * 2;
    if (row0 >= N) return;
    const int nb = K / 32;
    const float4 * x4 = reinterpret_cast<const float4 *>(xin);
    float acc[2] = {0.0f, 0.0f};
    for (int b = lane; b < nb; b += 32) {
        float4 xv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = __ldg(x4 + b * 8 + i);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = row0 + r;
            if (row < N) {
                const uint4 * q = reinterpret_cast<const uint4 *>(qs + (size_t) row * K);
                const float d = __half2float(sc[(size_t) row * nb + b]);
                const uint4 a0 = __ldg(q + b * 2), a1 = __ldg(q + b * 2 + 1);
                const uint32_t w[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                float t = 0.0f;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float4 v = xv[i];
                    t += (float) (int8_t) w[i] * v.x + (float) (int8_t) (w[i] >> 8) * v.y
                       + (float) (int8_t) (w[i] >> 16) * v.z + (float) (int8_t) (w[i] >> 24) * v.w;
                }
                acc[r] += d * t;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        float a = acc[r];
        for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
        if (lane == 0 && row0 + r < N) y[(size_t) slot * N + row0 + r] = a;
    }
}

inline void launch_q8_fused(const int8_t * qs_all, const __half * sc_all, const float * x, int64_t xs, float * y,
                            int K, int N, const int * ids, int slots, cudaStream_t s) {
    dim3 grid((N + 15) / 16, slots);
    q8_experts_rows2<<<grid, 256, 0, s>>>(qs_all, sc_all, x, xs, y, K, N, ids);
}


// ------------------------------------------- device-side position and token ----

// Token embedding with the token id read from device memory.
__global__ void k_embed_q8_dev(const int8_t * __restrict__ qs, const __half * __restrict__ sc, const int * __restrict__ tok_p,
                               int E, float * __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    const size_t tok = (size_t) (*tok_p);
    out[i] = (float) qs[tok * E + i] * __half2float(sc[tok * (E / 32) + i / 32]);
}

// Per-head clip writing into a cache row chosen by *pos_p. One block per head, row stride gridDim.x * dim.
__global__ void k_clip_heads_pos(const float * __restrict__ in, const float * __restrict__ scale, float * __restrict__ base,
                                 const int * __restrict__ pos_p, int dim, float thr) {
    __shared__ float red[32];
    const int h = blockIdx.x, d = threadIdx.x;
    float v = 0.0f;
    if (d < dim) {
        v = in[h * dim + d];
        if (scale) v *= scale[h * dim + d];
    }
    const float ss = block_sum(d < dim ? v * v : 0.0f, red);
    const float f = fminf(1.0f, thr / (sqrtf(ss) + 1e-6f));
    if (d < dim) base[(size_t) (*pos_p) * gridDim.x * dim + h * dim + d] = v * f;
}

// RMS normalize per head into a cache row chosen by *pos_p (one block per head, 256 threads, dim <= 256).
__global__ void k_rms_heads_pos(const float * __restrict__ in, float * __restrict__ base, const int * __restrict__ pos_p,
                                int dim, float eps) {
    __shared__ float red[32];
    const int h = blockIdx.x, d = threadIdx.x;
    const float v = (d < dim) ? in[h * dim + d] : 0.0f;
    const float ss = block_sum(v * v, red);
    const float inv = rsqrtf(ss / dim + eps);
    if (d < dim) base[(size_t) (*pos_p) * gridDim.x * dim + h * dim + d] = v * inv;
}

// Scale by tau(pos) = 1 + alpha * log(max(1, (pos + 1) / floor)), pos from device.
__global__ void k_scale_tau_pos(float * __restrict__ v, int n, const int * __restrict__ pos_p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const float tau = 1.0f + 0.10000000149011612f * logf(fmaxf(1.0f, ((float) (*pos_p) + 1.0f) / 8192.0f));
    if (i < n) v[i] *= tau;
}

// Argmax over n logits (first index on ties); single block of 1024 threads, writes out[0].
// Greedy argmax over the tokens allowed by `allow` (one byte per token; 0 = forbidden). Read at run time, so a
// graph captured once follows mask changes made between launches.
__global__ void k_argmax(const float * __restrict__ logits, int n, int * __restrict__ out, const unsigned char * __restrict__ allow) {
    __shared__ float bv[32];
    __shared__ int bi[32];
    float v = -INFINITY;
    int idx = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (allow[i] && logits[i] > v) { v = logits[i]; idx = i; }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, off);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, off);
        if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
    }
    if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = v; bi[threadIdx.x >> 5] = idx; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float bvv = bv[0];
        int bii = bi[0];
        for (int w = 1; w < (blockDim.x + 31) / 32; ++w)
            if (bv[w] > bvv || (bv[w] == bvv && bi[w] < bii)) { bvv = bv[w]; bii = bi[w]; }
        out[0] = bii;
    }
}

// pos += 1 on device.
__global__ void k_pos_inc(int * __restrict__ pos_p) { if (threadIdx.x == 0 && blockIdx.x == 0) *pos_p += 1; }

// Fused Mix over S states (contiguous [S][E], states[S-1] = current) and nq queries. One block (256 threads) per query.
// Each state is RMS-normalized by its inverse rms; scores = <state, q> * inv / sqrt(E); softmax over S;
// out = sum_s p_s * inv_s * state_s. No intermediate normalized copies are written.
__global__ void k_mix_fused(const float * __restrict__ states, int S, const float * __restrict__ query,
                            float * __restrict__ out, int E) {
    __shared__ float red[32];
    __shared__ float pw[16];
    __shared__ float inv_s[16];
    const int qi = blockIdx.x;
    const float * q = query + (size_t) qi * E;
    for (int s = 0; s < S; ++s) {
        const float * st = states + (size_t) s * E;
        float ss = 0.0f, dot = 0.0f;
        for (int i = threadIdx.x; i < E; i += blockDim.x) {
            const float v = st[i];
            ss += v * v;
            dot += v * q[i];
        }
        ss = block_sum(ss, red);
        dot = block_sum(dot, red);
        if (threadIdx.x == 0) {
            inv_s[s] = rsqrtf(ss / E + 1e-6f);
            pw[s] = dot * inv_s[s] / sqrtf((float) E);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float m = pw[0];
        for (int s = 1; s < S; ++s) m = fmaxf(m, pw[s]);
        float z = 0.0f;
        for (int s = 0; s < S; ++s) { pw[s] = expf(pw[s] - m); z += pw[s]; }
        for (int s = 0; s < S; ++s) pw[s] = pw[s] / z * inv_s[s];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        float a = 0.0f;
        for (int s = 0; s < S; ++s) a += pw[s] * states[(size_t) s * E + i];
        out[(size_t) qi * E + i] = a;
    }
}

// Router: logits = W x (128 experts, K = E), sigmoid, top-8 on probs + bias, weights normalized and scaled.
// One block of 256 threads: warp w computes experts w, w+8, ... (lanes stride K). logits are also written
// to out_logits for validation dumps.
__global__ void k_router_fused(const float * __restrict__ W, const float * __restrict__ x, const float * __restrict__ bias,
                               float * __restrict__ out_logits, int * __restrict__ ids, float * __restrict__ wts,
                               int K, float scale) {
    __shared__ float probs[128];
    __shared__ float sel[128];
    __shared__ float wv[8];
    __shared__ int wi[8];
    __shared__ int chosen[8];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int e = warp; e < 128; e += 8) {
        const float * row = W + (size_t) e * K;
        float acc = 0.0f;
        for (int k = lane; k < K; k += 32) acc += row[k] * x[k];
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) {
            out_logits[e] = acc;
            const float pr = 1.0f / (1.0f + expf(-acc));
            probs[e] = pr;
            sel[e] = pr + bias[e];
        }
    }
    __syncthreads();
    for (int k = 0; k < 8; ++k) {
        // each warp finds its best unchosen expert among 16 candidates (e = warp*16 + j)
        float best = -INFINITY;
        int bi = 0;
        if (lane < 16) {
            const int e = warp * 16 + lane;
            bool used = false;
            for (int u = 0; u < k; ++u) used |= (chosen[u] == e);
            if (!used) { best = sel[e]; bi = e; }
        }
        for (int off = 8; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best, off);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > best || (ov == best && oi < bi)) { best = ov; bi = oi; }
        }
        if (lane == 0) { wv[warp] = best; wi[warp] = bi; }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bv = wv[0];
            int bb = wi[0];
            for (int w = 1; w < 8; ++w)
                if (wv[w] > bv || (wv[w] == bv && wi[w] < bb)) { bv = wv[w]; bb = wi[w]; }
            chosen[k] = bb;
            ids[k] = bb;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int k = 0; k < 8; ++k) sum += probs[chosen[k]];
        sum += 1e-20f;
        for (int k = 0; k < 8; ++k) wts[k] = probs[chosen[k]] / sum * scale;
    }
}

// RMSNorm of three rows (blockIdx.x = row), each with its own weight and output. One block of 256 threads per row.
__global__ void k_rms_rows3(const float * __restrict__ in, const float * __restrict__ w0, const float * __restrict__ w1,
                            const float * __restrict__ w2, float * __restrict__ out, int n, float eps) {
    __shared__ float red[32];
    const int r = blockIdx.x;
    const float * w = (r == 0) ? w0 : (r == 1 ? w1 : w2);
    const float * a = in + (size_t) r * n;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss += a[i] * a[i];
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) out[(size_t) r * n + i] = a[i] * inv * w[i];
}


// F32 GEMV with one block (256 threads = 8 warps) per output row: K split over warps, float4 loads.
// Used for the 64-row loop-control down projection (K = 4608), where warp-per-row leaves the GPU latency-bound.
__global__ void gemv_f32_row8(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int K) {
    __shared__ float red[8];
    const int row = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float4 * w4 = reinterpret_cast<const float4 *>(W + (size_t) row * K);
    const float4 * x4 = reinterpret_cast<const float4 *>(x);
    float acc = 0.0f;
    for (int k = warp * 32 + lane; k < K / 4; k += 256) {
        const float4 a = __ldg(w4 + k), b = __ldg(x4 + k);
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < 8; ++i) t += red[i];
        y[row] = t;
    }
}

// Loop control, gain and forget in one warp-per-row kernel (coalesced reads of the 64-wide rows):
// out[i] = (1 - tanh(F_i . r)) * cur[i] + tanh(G_i . r) * msg[i].
__global__ void k_ctrl_gf_warp(const float * cur, const float * __restrict__ msg,  // cur may alias out (per-element, same lane)
                                const float * __restrict__ G,
                               const float * __restrict__ F, const float * __restrict__ r, float * __restrict__ out, int E) {
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= E) return;
    const float r0 = r[lane], r1 = r[lane + 32];
    const float * gr = G + (size_t) i * 64;
    const float * fr = F + (size_t) i * 64;
    float g = gr[lane] * r0 + gr[lane + 32] * r1;
    float f = fr[lane] * r0 + fr[lane + 32] * r1;
    for (int off = 16; off > 0; off >>= 1) {
        g += __shfl_xor_sync(0xffffffffu, g, off);
        f += __shfl_xor_sync(0xffffffffu, f, off);
    }
    if (lane == 0) out[i] = (1.0f - tanhf(f)) * cur[i] + tanhf(g) * msg[i];
}

// Grouped multi-token GEMV: the jobs of one launch (rows split over warps as in gemv_q8group); job.x and job.y hold M
// token rows (strides K and N). Same per-token arithmetic as gemv_q8_tokens / gemv_q8group.
template <int R, int NBL>
__global__ void __launch_bounds__(128) gemv_q8g_tokens(Q8Group G, int K, int M) {
    __shared__ int xh[8 * 128], xl[8 * 128];
    __shared__ float sh[128], sl[128];
    const int nb = K / 32;
    const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int ji = 0;
    while (ji < G.nj - 1 && gw >= G.warps_end[ji]) ++ji;
    const Q8Job J = G.j[ji];
    const int first_warp = ji == 0 ? 0 : G.warps_end[ji - 1];
    const int row0 = (gw - first_warp) * R;
    const bool active = row0 < J.N;
    uint4 wq[R][NBL][2];
    __half ws[R][NBL];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        const bool ok = active && row < J.N;
        const uint4 * q = reinterpret_cast<const uint4 *>(J.qs + (size_t) (ok ? row : 0) * K);
        const __half * srow = J.sc + (size_t) (ok ? row : 0) * nb;
#pragma unroll
        for (int i = 0; i < NBL; ++i) {
            const int b = lane + 32 * i;
            const int bb = (ok && b < nb) ? b : 0;
            wq[r][i][0] = __ldg(q + bb * 2);
            wq[r][i][1] = __ldg(q + bb * 2 + 1);
            ws[r][i] = srow[bb];
        }
    }
    for (int tk = 0; tk < M; ++tk) {
        const float * x_t = J.x + (size_t) tk * K;
        __syncthreads();
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        const float4 * xb = reinterpret_cast<const float4 *>(x_t + b * 32);
        float4 v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = __ldg(xb + i);
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        const float s1 = amax * (1.0f / 127.0f);
        // residual after the high limb, quantized with its own scale
        float rmax = 0.0f;
        int hq[32];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float vv[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int q = __float2int_rn(vv[k] * inv);
                hq[i * 4 + k] = q;
                rmax = fmaxf(rmax, fabsf(vv[k] - (float) q * s1));
            }
        }
        const float inv2 = rmax > 0.0f ? 127.0f / rmax : 0.0f;
        sh[b] = s1;
        sl[b] = rmax * (1.0f / 127.0f);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float vv[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
            int ph = 0, pl = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int q = hq[i * 4 + k];
                const int ql = __float2int_rn((vv[k] - (float) q * s1) * inv2);
                ph |= (q & 0xff) << (8 * k);
                pl |= (ql & 0xff) << (8 * k);
            }
            xh[i * 128 + b] = ph;
            xl[i * 128 + b] = pl;
        }
    }
        __syncthreads();
        if (!active) continue;
        float acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float a = 0.0f;
#pragma unroll
            for (int i = 0; i < NBL; ++i) {
                const int b = lane + 32 * i;
                if (b < nb) {
                    const uint4 a0 = wq[r][i][0], a1 = wq[r][i][1];
                    const int w[8] = {(int) a0.x, (int) a0.y, (int) a0.z, (int) a0.w,
                                      (int) a1.x, (int) a1.y, (int) a1.z, (int) a1.w};
                    int th = 0, tl = 0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        th = __dp4a(w[j], xh[j * 128 + b], th);
                        tl = __dp4a(w[j], xl[j * 128 + b], tl);
                    }
                    a += __half2float(ws[r][i]) * ((float) th * sh[b] + (float) tl * sl[b]);
                }
            }
            acc[r] = a;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float a = acc[r];
            for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane == 0 && row0 + r < J.N) J.y[(size_t) tk * J.N + row0 + r] = a;
        }
    }
}

// Quantize the M token rows of up to three inputs (block = (input v, token tk)) into the limbs of the grouped GEMV:
// qx[v][tk][16][nb] (high limbs 0..7, low limbs 8..15 per block), qsx[v][tk][2][nb]. Same arithmetic as the prologue.
__global__ void __launch_bounds__(128) k_q8_quant_xvm(const float * __restrict__ x0, const float * __restrict__ x1,
                                                      const float * __restrict__ x2, int K, int M,
                                                      int * __restrict__ qx, float * __restrict__ qsx) {
    const int nb = K / 32;
    const int v = blockIdx.x, tk = blockIdx.y;
    const float * x_base = v == 0 ? x0 : (v == 1 ? x1 : x2);
    const float * x_t = x_base + (size_t) tk * K;
    int * xh_out = qx + ((size_t) v * M + tk) * 16 * nb;
    float * sx_out = qsx + ((size_t) v * M + tk) * 2 * nb;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        const float4 * xb = reinterpret_cast<const float4 *>(x_t + b * 32);
        float4 v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = __ldg(xb + i);
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i)
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        const float s1 = amax * (1.0f / 127.0f);
        // residual after the high limb, quantized with its own scale
        float rmax = 0.0f;
        int hq[32];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float vv[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int q = __float2int_rn(vv[k] * inv);
                hq[i * 4 + k] = q;
                rmax = fmaxf(rmax, fabsf(vv[k] - (float) q * s1));
            }
        }
        const float inv2 = rmax > 0.0f ? 127.0f / rmax : 0.0f;
        sx_out[b] = s1;
        sx_out[nb + b] = rmax * (1.0f / 127.0f);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float vv[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
            int ph = 0, pl = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int q = hq[i * 4 + k];
                const int ql = __float2int_rn((vv[k] - (float) q * s1) * inv2);
                ph |= (q & 0xff) << (8 * k);
                pl |= (ql & 0xff) << (8 * k);
            }
            xh_out[i * nb + b] = ph;
            xh_out[(8 + i) * nb + b] = pl;
        }
    }
}

// Grouped GEMV reading pre-quantized limbs (k_q8_quant_xvm); J.qx / J.qsx point at token 0 of the job's input.
template <int R, int NBL>
__global__ void __launch_bounds__(128) gemv_q8g_pq(Q8Group G, int K, int M) {
    // no shared memory and no barriers: every warp reads its token's pre-quantized limbs from global memory (the
    // same integer products and the same float expression as gemv_q8group)
    const int nb = K / 32;
    const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int ji = 0;
    while (ji < G.nj - 1 && gw >= G.warps_end[ji]) ++ji;
    const Q8Job J = G.j[ji];
    const int first_warp = ji == 0 ? 0 : G.warps_end[ji - 1];
    const int row0 = (gw - first_warp) * R;
    const bool active = row0 < J.N;
    if (!active) return;
    uint4 wq[R][NBL][2];
    __half ws[R][NBL];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int row = row0 + r;
        const bool ok = row < J.N;
        const uint4 * q = reinterpret_cast<const uint4 *>(J.qs + (size_t) (ok ? row : 0) * K);
        const __half * srow = J.sc + (size_t) (ok ? row : 0) * nb;
#pragma unroll
        for (int i = 0; i < NBL; ++i) {
            const int b = lane + 32 * i;
            const int bb = (ok && b < nb) ? b : 0;
            wq[r][i][0] = __ldg(q + bb * 2);
            wq[r][i][1] = __ldg(q + bb * 2 + 1);
            ws[r][i] = srow[bb];
        }
    }
    for (int tk = 0; tk < M; ++tk) {
        const int * qxt = J.qx + (size_t) tk * 16 * nb;
        const float * qst = J.qsx + (size_t) tk * 2 * nb;
        float acc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float a = 0.0f;
#pragma unroll
            for (int i = 0; i < NBL; ++i) {
                const int b = lane + 32 * i;
                if (b < nb) {
                    const uint4 a0 = wq[r][i][0], a1 = wq[r][i][1];
                    const int w[8] = {(int) a0.x, (int) a0.y, (int) a0.z, (int) a0.w,
                                      (int) a1.x, (int) a1.y, (int) a1.z, (int) a1.w};
                    int th = 0, tl = 0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        th = __dp4a(w[j], qxt[j * nb + b], th);
                        tl = __dp4a(w[j], qxt[(8 + j) * nb + b], tl);
                    }
                    a += __half2float(ws[r][i]) * ((float) th * qst[b] + (float) tl * qst[nb + b]);
                }
            }
            acc[r] = a;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float a = acc[r];
            for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane == 0 && row0 + r < J.N) J.y[(size_t) tk * J.N + row0 + r] = a;
        }
    }
}

// ---- chunk versions of the per-token conv / SwiGLU kernels: one launch for all M tokens. Each thread walks the tokens
// in order (the conv state is a recurrence over the chunk), so the arithmetic per token is the per-token kernel's.
__global__ void k_conv4_pair_seq(const float * in0, float * st0, const float * __restrict__ w0, float * out0,
                                 const float * in1, float * st1, const float * __restrict__ w1, float * out1, int C, int M) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float * in = blockIdx.y ? in1 : in0;
    float * st = blockIdx.y ? st1 : st0;
    const float * w = blockIdx.y ? w1 : w0;
    float * out = blockIdx.y ? out1 : out0;
    float h0 = st[c], h1 = st[C + c], h2 = st[2 * C + c];
    for (int t = 0; t < M; ++t) {
        const float cur = in[(size_t) t * C + c];
        const float y = w[c * 4 + 0] * h0 + w[c * 4 + 1] * h1 + w[c * 4 + 2] * h2 + w[c * 4 + 3] * cur;
        out[(size_t) t * C + c] = (cur + y) * 0.44721359549995794f;
        h0 = h1; h1 = h2; h2 = cur;
    }
    st[c] = h0; st[C + c] = h1; st[2 * C + c] = h2;
}

// dynamic taps per token: dyn is [M][32]; same arithmetic as k_conv4_dyn for each token in order
__global__ void k_conv4_dyn_seq(const float * __restrict__ in, float * __restrict__ state, const float * __restrict__ w,
                                const float * __restrict__ dyn, float * __restrict__ out, int C, int M) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int head = c / (C / 8);
    float h0 = state[c], h1 = state[C + c], h2 = state[2 * C + c];
    for (int t = 0; t < M; ++t) {
        const float cur = in[(size_t) t * C + c];
        const float * tap = dyn + (size_t) t * 32 + head * 4;
        const float y = w[c * 4 + 0] * h0 + w[c * 4 + 1] * h1 + w[c * 4 + 2] * h2 + w[c * 4 + 3] * cur
                      + tap[0] * cur + tap[1] * h2 + tap[2] * h1 + tap[3] * h0;
        out[(size_t) t * C + c] = (cur + y) * (1.0f / 3.0f);
        h0 = h1; h1 = h2; h2 = cur;
    }
    state[c] = h0; state[C + c] = h1; state[2 * C + c] = h2;
}

// post-attention conv with residual, token order: out = res + conv(in) (or conv(in) when add == 0); ffin = the result
__global__ void k_conv4_res_seq(const float * in, float * state, const float * __restrict__ w, float * cur, float * ffin,
                                int C, int M, int add) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float h0 = state[c], h1 = state[C + c], h2 = state[2 * C + c];
    for (int t = 0; t < M; ++t) {
        const size_t o = (size_t) t * C + c;
        const float cu = in[o];
        const float y = w[c * 4 + 0] * h0 + w[c * 4 + 1] * h1 + w[c * 4 + 2] * h2 + w[c * 4 + 3] * cu;
        const float v = (cu + y) * 0.44721359549995794f;   // 1/sqrt(5)
        const float r = add ? cur[o] + v : v;
        cur[o] = r;
        ffin[o] = r;
        h0 = h1; h1 = h2; h2 = cu;
    }
    state[c] = h0; state[C + c] = h1; state[2 * C + c] = h2;
}

// block append for all tokens of the chunk: blk[t][nb0] = cur[t] (before the residual update); every token has block count nb0
__global__ void k_blk_append(const float * __restrict__ cur, float * __restrict__ blk, long blk_stride, int nb0, int C) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C) return;
    blk[(size_t) t * blk_stride + (size_t) nb0 * C + i] = cur[(size_t) t * C + i];
}

// SwiGLU for all tokens: blockIdx.z is the token (gu [M][NUSED][2*1152], ids [M][NUSED], h [M][NUSED][1152])
__global__ void k_situ_seq(const float * __restrict__ gu, const float * __restrict__ gu_scale, const int * __restrict__ ids,
                           float * __restrict__ h, float beta, float lb) {
    const int s = blockIdx.y, t = blockIdx.z;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 1152) return;
    const int * ids_t = ids + t * 8;
    const float * gu_t = gu + (size_t) t * 8 * 2304;
    const float sc = gu_scale[ids_t[s]];
    const float g = gu_t[s * 2304 + i] * sc;
    const float u = gu_t[s * 2304 + 1152 + i] * sc;
    const float act = beta * tanhf(g / beta) * (1.0f / (1.0f + expf(-g)));
    const float up = lb * tanhf(u / lb);
    h[((size_t) t * 8 + s) * 1152 + i] = act * up;
}

// C5 for the chunk: weighted expert sum (moe) and the post-MoE conv with residual, all tokens in order (recurrence in state).
// dn [M][NUSED][C], ids/wts [M][NUSED], res/out [M][C], moe [M][C] (per-token arithmetic of k_moe_conv_res).
__global__ void k_moe_conv_res_seq(const float * __restrict__ dn, const float * __restrict__ dn_scale, const int * __restrict__ ids,
                                   const float * __restrict__ wts, float * __restrict__ moe, float * state,
                                   const float * __restrict__ w, const float * res, float * out, int C, int M) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float h0 = state[c], h1 = state[C + c], h2 = state[2 * C + c];
    for (int t = 0; t < M; ++t) {
        const int * ids_t = ids + t * 8;
        const float * wts_t = wts + t * 8;
        const float * dn_t = dn + (size_t) t * 8 * C;
        float acc = 0.0f;
        for (int s2 = 0; s2 < 8; ++s2) acc += wts_t[s2] * dn_scale[ids_t[s2]] * dn_t[s2 * C + c];
        moe[(size_t) t * C + c] = acc;
        const float y = w[c * 4 + 0] * h0 + w[c * 4 + 1] * h1 + w[c * 4 + 2] * h2 + w[c * 4 + 3] * acc;
        const float v = (acc + y) * 0.44721359549995794f;
        out[(size_t) t * C + c] = res[(size_t) t * C + c] + v;
        h0 = h1; h1 = h2; h2 = acc;
    }
    state[c] = h0; state[C + c] = h1; state[2 * C + c] = h2;
}

// ---- token-parallel chunk conv. The conv state holds the last three inputs, so the output of token t depends only on
// inputs of tokens t-3..t (or the state for t < 3): every (channel, token) pair is independent. Same expressions as the
// sequential kernels (the sequential versions are kept above for reference).
__device__ __forceinline__ float conv_hist(const float * in, const float * state, int j, int C, int c) {
    return j >= 0 ? in[(size_t) j * C + c] : state[(size_t) (j + 3) * C + c];
}

// moe weighted sum for every (token, channel): moe[t][c] = sum_s wts[t][s] * dn_scale[ids[t][s]] * dn[t][s][c]
__global__ void k_moe_acc_par(const float * __restrict__ dn, const float * __restrict__ dn_scale, const int * __restrict__ ids,
                              const float * __restrict__ wts, float * __restrict__ moe, int C, int M) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= C) return;
    const int * ids_t = ids + t * 8;
    const float * wts_t = wts + t * 8;
    const float * dn_t = dn + (size_t) t * 8 * C;
    float acc = 0.0f;
    for (int s2 = 0; s2 < 8; ++s2) acc += wts_t[s2] * dn_scale[ids_t[s2]] * dn_t[s2 * C + c];
    moe[(size_t) t * C + c] = acc;
}

// short conv with residual over the chunk: out[t] = add ? res[t] + v : v, v = (cur + y) / sqrt(5); ffin (optional) = out
__global__ void k_conv_res_par(const float * in, const float * state, const float * __restrict__ w, const float * res,
                               float * out, float * ffin, int C, int M, int add) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= C) return;
    const float h0 = conv_hist(in, state, t - 3, C, c), h1 = conv_hist(in, state, t - 2, C, c), h2 = conv_hist(in, state, t - 1, C, c);
    const size_t o = (size_t) t * C + c;
    const float cu = in[o];
    const float y = w[c * 4 + 0] * h0 + w[c * 4 + 1] * h1 + w[c * 4 + 2] * h2 + w[c * 4 + 3] * cu;
    const float v = (cu + y) * 0.44721359549995794f;
    const float r = add ? res[o] + v : v;
    out[o] = r;
    if (ffin) ffin[o] = r;
}

// K and V short convs without residual, one launch (blockIdx.z = 0 for K, 1 for V)
__global__ void k_conv_pair_par(const float * in0, const float * st0, const float * __restrict__ w0, float * out0,
                                const float * in1, const float * st1, const float * __restrict__ w1, float * out1, int C, int M) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= C) return;
    const float * in = blockIdx.z ? in1 : in0;
    const float * st = blockIdx.z ? st1 : st0;
    const float * w = blockIdx.z ? w1 : w0;
    float * out = blockIdx.z ? out1 : out0;
    const float h0 = conv_hist(in, st, t - 3, C, c), h1 = conv_hist(in, st, t - 2, C, c), h2 = conv_hist(in, st, t - 1, C, c);
    const size_t o = (size_t) t * C + c;
    const float cu = in[o];
    const float y = w[c * 4 + 0] * h0 + w[c * 4 + 1] * h1 + w[c * 4 + 2] * h2 + w[c * 4 + 3] * cu;
    out[o] = (cu + y) * 0.44721359549995794f;
}

// state after the chunk: the last three inputs (must run after the token-parallel kernels that read the old state)
__global__ void k_conv_state_seq(const float * in, float * state, int C, int M) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const float a = conv_hist(in, state, M - 3, C, c), b = conv_hist(in, state, M - 2, C, c), d = conv_hist(in, state, M - 1, C, c);
    state[c] = a; state[C + c] = b; state[2 * C + c] = d;
}
