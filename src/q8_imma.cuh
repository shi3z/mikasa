// Batched-prefill GEMM for Q8_0 weights on sm_86: int8 tensor cores (mma.sync m16n8k32, s8 x s8 -> s32).
// One Q8 block (32 values) is exactly one k=32 MMA. Output rows are the M dimension (16 per warp, 4 warps = 64
// rows per CTA); tokens are the N dimension (8 per MMA, 64 per CTA). Activations use the two int8 limbs of the decode
// path (hi, lo): two MMAs per block, scaled per (row, block) and (token, block) in fp32.
// Shared memory: 8 blocks of K at a time (weights 16 KB, activation limbs 32 KB, scales) = ~54 KB -> dynamic smem
// with cudaFuncAttributeMaxDynamicSharedMemorySize raised to 96 KB.
#pragma once
#include <cuda_fp16.h>
#include <cstdint>

constexpr int IMMA_ROWS = 64, IMMA_TOKENS = 64, IMMA_KC = 8;   // rows and tokens per CTA, blocks per K chunk
constexpr int IMMA_SMEM_BYTES = IMMA_ROWS * IMMA_KC * 32 + IMMA_ROWS * IMMA_KC * 2
                              + 2 * IMMA_TOKENS * IMMA_KC * 32 + 2 * IMMA_TOKENS * IMMA_KC * 4;   // 54272

__device__ __forceinline__ void imma_s8(int * c, const uint32_t * a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// xh/xl: [M][K/32][8] packed int8 words of the activation limbs; sh/sl: [M][K/32] limb scales (from q8m_quant).
// qs: [N][K] int8, sc: [N][K/32] fp16. y: [M][N] fp32. Grid: (N/64, ceil(M/64)). Block: 128 threads.
__global__ void __launch_bounds__(128) q8_imma_gemm(const int8_t * __restrict__ qs, const __half * __restrict__ sc,
                                                    const int * __restrict__ xh, const int * __restrict__ xl,
                                                    const float * __restrict__ sh, const float * __restrict__ sl,
                                                    float * __restrict__ y, int K, int N, int M) {
    extern __shared__ __align__(16) unsigned char smem[];
    uint32_t * sw = reinterpret_cast<uint32_t *>(smem);                         // [64 rows][8 blocks][8 words]
    __half * swsc = reinterpret_cast<__half *>(smem + IMMA_ROWS * IMMA_KC * 32);   // [64][8]
    uint32_t * sah = reinterpret_cast<uint32_t *>(smem + IMMA_ROWS * IMMA_KC * 34);   // [64 tokens][8][8] hi
    uint32_t * sal = sah + IMMA_TOKENS * IMMA_KC * 8;                           // lo
    float * sash = reinterpret_cast<float *>(sal + IMMA_TOKENS * IMMA_KC * 8);   // [64][8] hi scale
    float * sasl = sash + IMMA_TOKENS * IMMA_KC;                                 // lo scale

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t4 = lane & 3;
    const int row_base = blockIdx.x * IMMA_ROWS, tok_base = blockIdx.y * IMMA_TOKENS;
    const int nb = K / 32, ntok = min(IMMA_TOKENS, M - tok_base);
    float acc[8][4];
#pragma unroll
    for (int n = 0; n < 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;

    for (int kc = 0; kc < nb; kc += IMMA_KC) {
        // stage weights: 64 rows x 8 blocks x 32 bytes (16-byte vectors), and their fp16 scales
        for (int i = tid; i < IMMA_ROWS * IMMA_KC * 2; i += 128) {
            const int r = i / (IMMA_KC * 2), v = i % (IMMA_KC * 2), row = row_base + r;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (row < N) val = __ldg(reinterpret_cast<const uint4 *>(qs + (size_t) row * K + (kc * 32) + v * 16));
            reinterpret_cast<uint4 *>(sw)[r * IMMA_KC * 2 + v] = val;
        }
        for (int i = tid; i < IMMA_ROWS * IMMA_KC; i += 128) {
            const int r = i / IMMA_KC, b = i % IMMA_KC, row = row_base + r;
            swsc[i] = row < N ? sc[(size_t) row * nb + kc + b] : __float2half(0.0f);
        }
        // stage activation limbs for the CTA's tokens
        for (int i = tid; i < IMMA_TOKENS * IMMA_KC * 8; i += 128) {
            const int t = i / (IMMA_KC * 8), w = i % (IMMA_KC * 8);
            const int tok = tok_base + t;
            uint32_t vh = 0, vl = 0;
            if (tok < M) {
                const size_t idx = ((size_t) tok * nb + kc) * 8 + w;
                vh = (uint32_t) xh[idx]; vl = (uint32_t) xl[idx];
            }
            sah[i] = vh; sal[i] = vl;
        }
        for (int i = tid; i < IMMA_TOKENS * IMMA_KC; i += 128) {
            const int t = i / IMMA_KC, b = i % IMMA_KC, tok = tok_base + t;
            sash[i] = tok < M ? sh[(size_t) tok * nb + kc + b] : 0.0f;
            sasl[i] = tok < M ? sl[(size_t) tok * nb + kc + b] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int b = 0; b < IMMA_KC; ++b) {
            // A fragment: rows warp*16 + g (and +8), k bytes 4*t4 and 16 + 4*t4 of block b
            const int rA0 = warp * 16 + g, rA1 = rA0 + 8;
            const uint32_t a0 = sw[(rA0 * IMMA_KC + b) * 8 + t4];
            const uint32_t a1 = sw[(rA1 * IMMA_KC + b) * 8 + t4];
            const uint32_t a2 = sw[(rA0 * IMMA_KC + b) * 8 + 4 + t4];
            const uint32_t a3 = sw[(rA1 * IMMA_KC + b) * 8 + 4 + t4];
            const uint32_t af[4] = {a0, a1, a2, a3};
            const float dw0 = __half2float(swsc[rA0 * IMMA_KC + b]), dw1 = __half2float(swsc[rA1 * IMMA_KC + b]);
#pragma unroll
            for (int n = 0; n < 8; ++n) {
                // B fragment: token n*8 + g (column g), k bytes 4*t4 and 16 + 4*t4 of block b
                const int tok = n * 8 + g;
                const uint32_t bh0 = sah[(tok * IMMA_KC + b) * 8 + t4], bh1 = sah[(tok * IMMA_KC + b) * 8 + 4 + t4];
                const uint32_t bl0 = sal[(tok * IMMA_KC + b) * 8 + t4], bl1 = sal[(tok * IMMA_KC + b) * 8 + 4 + t4];
                int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0};
                imma_s8(ch, af, bh0, bh1);
                imma_s8(cl, af, bl0, bl1);
                // C layout: c0 (row g, token 2t4), c1 (row g, token 2t4+1), c2 (row g+8, 2t4), c3 (row g+8, 2t4+1)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int t = n * 8 + 2 * t4 + j;
                    const float sa = sash[t * IMMA_KC + b], sb = sasl[t * IMMA_KC + b];
                    acc[n][j]     += dw0 * (sa * (float) ch[j]     + sb * (float) cl[j]);
                    acc[n][2 + j] += dw1 * (sa * (float) ch[2 + j] + sb * (float) cl[2 + j]);
                }
            }
        }
        __syncthreads();
    }
    // write: row = row_base + warp*16 + g (+8), token = tok_base + n*8 + 2*t4 (+1)
#pragma unroll
    for (int n = 0; n < 8; ++n)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = row_base + warp * 16 + g + (j >= 2 ? 8 : 0);
            const int tok = tok_base + n * 8 + 2 * t4 + (j & 1);
            if (row < N && tok < M) y[(size_t) tok * N + row] = acc[n][j];
        }
}
