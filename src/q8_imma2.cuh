// IMMA Q8 GEMM, step 2: two-stage software pipeline. K is walked in chunks of 4 Q8 blocks; the next chunk's weights and
// activation limbs are fetched with cp.async while the current chunk runs on the tensor cores. Two buffers:
// 2 x 27,136 B = 54,272 B of dynamic shared memory (cudaFuncAttributeMaxDynamicSharedMemorySize = 96 KB).
#pragma once
#include "q8_imma.cuh"

constexpr int IMMA2_KC = 4;
constexpr int IMMA2_BUF = IMMA_ROWS * IMMA2_KC * 32 + IMMA_ROWS * IMMA2_KC * 2        // weights + scales
                        + 2 * IMMA_TOKENS * IMMA2_KC * 32 + 2 * IMMA_TOKENS * IMMA2_KC * 4;  // act limbs + scales
constexpr int IMMA2_SMEM = 2 * IMMA2_BUF;

__device__ __forceinline__ void cp_async16(void * smem, const void * gmem) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
}
__device__ __forceinline__ void cp_async4(void * smem, const void * gmem) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"((unsigned) __cvta_generic_to_shared(smem)), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::); }

template <int NT>   // NT = 8-token tiles per block (1, 2, 4 or 8): a block covers 8*NT tokens
__global__ void __launch_bounds__(128) q8_imma_gemm2(const int8_t * __restrict__ qs, const __half * __restrict__ sc,
                                                     const int * __restrict__ xh, const int * __restrict__ xl,
                                                     const float * __restrict__ sh, const float * __restrict__ sl,
                                                     float * __restrict__ y, int K, int N, int M,
                                                     int S, float * __restrict__ yp) {
    // split-K: blockIdx.z selects a contiguous range of the K chunks; S > 1 writes fp32 partials yp[z][tok][row]
    // (summed in fixed order by q8_splitk_reduce), S == 1 writes y directly
    extern __shared__ __align__(16) unsigned char smem[];
    const int nchunks_all = (K / 32) / IMMA2_KC;
    const int kb0 = blockIdx.z * nchunks_all / S, nloc = (blockIdx.z + 1) * nchunks_all / S - kb0;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
    constexpr int TOKN = 8 * NT;
    const int row_base = blockIdx.x * IMMA_ROWS, tok_base = blockIdx.y * TOKN;
    const int nb = K / 32;
    float acc[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;

    // buffer layout (per stage): [weights 64x4x32 B][wscale 64x4 half][act hi 64x4x8 w][act lo 64x4x8 w][sh 64x4 f][sl 64x4 f]
    auto stage_ptr = [&](int s) { return smem + s * IMMA2_BUF; };
    auto load_stage = [&](int s, int kc) {          // issue async copies for chunk kc into buffer s (no wait here)
        unsigned char * base = stage_ptr(s);
        uint4 * w4 = reinterpret_cast<uint4 *>(base);
        for (int i = tid; i < IMMA_ROWS * IMMA2_KC * 2; i += 128) {          // 16-byte weight vectors
            const int r = i / (IMMA2_KC * 2), v = i % (IMMA2_KC * 2), row = row_base + r;
            if (row < N) cp_async16(&w4[r * IMMA2_KC * 2 + v], qs + (size_t) row * K + kc * 32 + v * 16);
            else w4[r * IMMA2_KC * 2 + v] = make_uint4(0, 0, 0, 0);
        }
        __half * wsc = reinterpret_cast<__half *>(base + IMMA_ROWS * IMMA2_KC * 32);
        for (int i = tid; i < IMMA_ROWS * IMMA2_KC; i += 128) {
            const int r = i / IMMA2_KC, b = i % IMMA2_KC, row = row_base + r;
            wsc[i] = row < N ? sc[(size_t) row * nb + kc + b] : __float2half(0.0f);
        }
        uint32_t * ah = reinterpret_cast<uint32_t *>(base + IMMA_ROWS * IMMA2_KC * 34);
        uint32_t * al = ah + IMMA_TOKENS * IMMA2_KC * 8;
        for (int i = tid; i < TOKN * IMMA2_KC * 8; i += 128) {
            const int t = i / (IMMA2_KC * 8), w = i % (IMMA2_KC * 8), tok = tok_base + t;
            if (tok < M) {
                const size_t idx = ((size_t) tok * nb + kc) * 8 + w;
                cp_async4(&ah[i], xh + idx);
                cp_async4(&al[i], xl + idx);
            } else { ah[i] = 0; al[i] = 0; }
        }
        float * ash = reinterpret_cast<float *>(al + IMMA_TOKENS * IMMA2_KC * 8);
        float * asl = ash + IMMA_TOKENS * IMMA2_KC;
        for (int i = tid; i < TOKN * IMMA2_KC; i += 128) {
            const int t = i / IMMA2_KC, b = i % IMMA2_KC, tok = tok_base + t;
            ash[i] = tok < M ? sh[(size_t) tok * nb + kc + b] : 0.0f;
            asl[i] = tok < M ? sl[(size_t) tok * nb + kc + b] : 0.0f;
        }
    };

    const int nchunks = nloc;
    load_stage(0, kb0 * IMMA2_KC);
    cp_async_commit();
    for (int ci = 0; ci < nchunks; ++ci) {
        const int cur = ci & 1;
        cp_async_wait_all();                       // chunk ci has landed
        __syncthreads();
        if (ci + 1 < nchunks) { load_stage(cur ^ 1, (kb0 + ci + 1) * IMMA2_KC); cp_async_commit(); }
        // compute chunk ci from buffer cur
        const unsigned char * base = stage_ptr(cur);
        const uint32_t * sw = reinterpret_cast<const uint32_t *>(base);
        const __half * wsc = reinterpret_cast<const __half *>(base + IMMA_ROWS * IMMA2_KC * 32);
        const uint32_t * ah = reinterpret_cast<const uint32_t *>(base + IMMA_ROWS * IMMA2_KC * 34);
        const uint32_t * al = ah + IMMA_TOKENS * IMMA2_KC * 8;
        const float * ash = reinterpret_cast<const float *>(al + IMMA_TOKENS * IMMA2_KC * 8);
        const float * asl = ash + IMMA_TOKENS * IMMA2_KC;
#pragma unroll
        for (int b = 0; b < IMMA2_KC; ++b) {
            const int rA0 = warp * 16 + g, rA1 = rA0 + 8;
            const uint32_t af[4] = {sw[(rA0 * IMMA2_KC + b) * 8 + t4], sw[(rA1 * IMMA2_KC + b) * 8 + t4],
                                    sw[(rA0 * IMMA2_KC + b) * 8 + 4 + t4], sw[(rA1 * IMMA2_KC + b) * 8 + 4 + t4]};
            const float dw0 = __half2float(wsc[rA0 * IMMA2_KC + b]), dw1 = __half2float(wsc[rA1 * IMMA2_KC + b]);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int tok = n * 8 + g;
                const uint32_t bh0 = ah[(tok * IMMA2_KC + b) * 8 + t4], bh1 = ah[(tok * IMMA2_KC + b) * 8 + 4 + t4];
                const uint32_t bl0 = al[(tok * IMMA2_KC + b) * 8 + t4], bl1 = al[(tok * IMMA2_KC + b) * 8 + 4 + t4];
                int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0};
                imma_s8(ch, af, bh0, bh1);
                imma_s8(cl, af, bl0, bl1);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int t = n * 8 + 2 * t4 + j;
                    const float sa = ash[t * IMMA2_KC + b], sb = asl[t * IMMA2_KC + b];
                    acc[n][j]     += dw0 * (sa * (float) ch[j]     + sb * (float) cl[j]);
                    acc[n][2 + j] += dw1 * (sa * (float) ch[2 + j] + sb * (float) cl[2 + j]);
                }
            }
        }
        __syncthreads();                           // buffer cur may be refilled by the next iteration
    }
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = row_base + warp * 16 + g + (j >= 2 ? 8 : 0);
            const int tok = tok_base + n * 8 + 2 * t4 + (j & 1);
            if (row < N && tok < M) {
                if (S == 1) y[(size_t) tok * N + row] = acc[n][j];
                else yp[((size_t) blockIdx.z * M + tok) * N + row] = acc[n][j];
            }
        }
}

// sums the S split-K partials of a [M][N] output in fixed order (deterministic)
__global__ void q8_splitk_reduce(const float * __restrict__ yp, float * __restrict__ y, int MN, int S) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= MN) return;
    float a = 0.0f;
    for (int z = 0; z < S; ++z) a += yp[(size_t) z * MN + i];
    y[i] = a;
}

// dispatch on the token count: the smallest tile count that covers M (decode-size M uses one 8-token tile)
template <int NT>
static void q8_imma_launch(const int8_t * qs, const __half * sc, const int * xh, const int * xl, const float * sh, const float * sl,
                           float * y, int K, int N, int M, int S, float * yp, cudaStream_t s) {
    dim3 grid((N + IMMA_ROWS - 1) / IMMA_ROWS, (M + 8 * NT - 1) / (8 * NT), S);
    q8_imma_gemm2<NT><<<grid, 128, IMMA2_SMEM, s>>>(qs, sc, xh, xl, sh, sl, y, K, N, M, S, yp);
}
static void q8_imma_dispatch(const int8_t * qs, const __half * sc, const int * xh, const int * xl, const float * sh, const float * sl,
                             float * y, int K, int N, int M, int S, float * yp, cudaStream_t s) {
    if (M <= 8) q8_imma_launch<1>(qs, sc, xh, xl, sh, sl, y, K, N, M, S, yp, s);
    else if (M <= 16) q8_imma_launch<2>(qs, sc, xh, xl, sh, sl, y, K, N, M, S, yp, s);
    else if (M <= 32) q8_imma_launch<4>(qs, sc, xh, xl, sh, sl, y, K, N, M, S, yp, s);
    else q8_imma_launch<8>(qs, sc, xh, xl, sh, sl, y, K, N, M, S, yp, s);
}
template <int NT> static void q8_imma_set_attr() {
    cudaFuncSetAttribute(q8_imma_gemm2<NT>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
}
