// Batched-prefill building block: Q8_0 GEMV for T tokens at once. The weights of a row pair are read once per
// launch and multiplied with every token's quantized input (two int8 limbs, as in the decode path).
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

// x[M][K] fp32 -> xh[M][K/32][8], xl[M][K/32][8] (int8 packed words), sh/sl[M][K/32] (limb scales)
__global__ void q8m_quant(const float * __restrict__ x, int K, int * __restrict__ xh, int * __restrict__ xl,
                          float * __restrict__ sh, float * __restrict__ sl) {
    const int t = blockIdx.x, nb = K / 32;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        const float * xb = x + (size_t) t * K + b * 32;
        float v[32], amax = 0.0f;
        for (int i = 0; i < 32; ++i) { v[i] = xb[i]; amax = fmaxf(amax, fabsf(v[i])); }
        const float inv = amax > 0.0f ? 127.0f / amax : 0.0f;
        const float s1 = amax * (1.0f / 127.0f);
        float rmax = 0.0f;
        int hq[32];
        for (int i = 0; i < 32; ++i) { hq[i] = __float2int_rn(v[i] * inv); rmax = fmaxf(rmax, fabsf(v[i] - hq[i] * s1)); }
        const float inv2 = rmax > 0.0f ? 127.0f / rmax : 0.0f;
        const size_t base = ((size_t) t * nb + b) * 8;
        sh[(size_t) t * nb + b] = s1;
        sl[(size_t) t * nb + b] = rmax * (1.0f / 127.0f);
        for (int w = 0; w < 8; ++w) {
            int ph = 0, pl = 0;
            for (int k = 0; k < 4; ++k) {
                const int q = hq[w * 4 + k];
                const int ql = __float2int_rn((v[w * 4 + k] - q * s1) * inv2);
                ph |= (q & 0xff) << (8 * k);
                pl |= (ql & 0xff) << (8 * k);
            }
            xh[base + w] = ph;
            xl[base + w] = pl;
        }
    }
}

// y[t][n] = W[n] . x_t for T tokens (T <= 8 per launch). One warp per two rows; lanes walk the K blocks.
// The T tokens' quantized inputs are staged in shared memory once per block.
template <int T>
__global__ void __launch_bounds__(128) q8m_gemv(const int8_t * __restrict__ qs, const __half * __restrict__ sc,
                                                const int * __restrict__ xh, const int * __restrict__ xl,
                                                const float * __restrict__ sh, const float * __restrict__ sl,
                                                float * __restrict__ y, int K, int N, int M, int t0) {
    constexpr int MAXB = 128;                      // K/32 <= 128
    __shared__ int shh[T][MAXB * 8], shl[T][MAXB * 8];
    __shared__ float sss[T][MAXB], ssl[T][MAXB];
    const int nb = K / 32;
    const int ntok = min(T, M - t0);
    for (int idx = threadIdx.x; idx < ntok * nb * 8; idx += blockDim.x) {
        const int t = idx / (nb * 8), w = idx % (nb * 8);
        shh[t][w] = xh[((size_t) (t0 + t) * nb) * 8 + w];
        shl[t][w] = xl[((size_t) (t0 + t) * nb) * 8 + w];
    }
    for (int idx = threadIdx.x; idx < ntok * nb; idx += blockDim.x) {
        const int t = idx / nb, b = idx % nb;
        sss[t][b] = sh[(size_t) (t0 + t) * nb + b];
        ssl[t][b] = sl[(size_t) (t0 + t) * nb + b];
    }
    __syncthreads();
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    const int row0 = warp * 2;
    if (row0 >= N) return;
    float acc[T][2];
#pragma unroll
    for (int t = 0; t < T; ++t) acc[t][0] = acc[t][1] = 0.0f;
    for (int b = lane; b < nb; b += 32) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = row0 + r;
            if (row >= N) continue;
            const uint4 * q = reinterpret_cast<const uint4 *>(qs + (size_t) row * K) + b * 2;
            const uint4 a0 = __ldg(q), a1 = __ldg(q + 1);
            const float d = __half2float(sc[(size_t) row * nb + b]);
            const int w[8] = {(int) a0.x, (int) a0.y, (int) a0.z, (int) a0.w, (int) a1.x, (int) a1.y, (int) a1.z, (int) a1.w};
#pragma unroll
            for (int t = 0; t < T; ++t) {
                if (t >= ntok) break;
                int th = 0, tl = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    th = __dp4a(w[j], shh[t][b * 8 + j], th);
                    tl = __dp4a(w[j], shl[t][b * 8 + j], tl);
                }
                acc[t][r] += d * ((float) th * sss[t][b] + (float) tl * ssl[t][b]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float a = acc[t][r];
            for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
            const int tok = t0 + t;
            if (lane == 0 && row0 + r < N && t < ntok) y[(size_t) tok * N + row0 + r] = a;
        }
}
