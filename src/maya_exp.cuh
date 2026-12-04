// Ported from Maya (github.com/alesha-pro/maya-inkling-mini, src/ik2/ik2_kernels.cu, MIT):
// the tensor-core NVFP4 expert GEMV (experts_mma_kernel) with its helpers, renamed mk_*.
// The gate/up version writes the raw sums (no SwiGLU) so that only the GEMV is compared.
#pragma once
#include <cstdint>
#include <cuda_fp16.h>

__device__ __forceinline__ uint32_t mk_ue4m3_h2(uint32_t x) {   // FP16 bits of ue4m3(x) in both halves
    const uint32_t e = (x >> 3) & 15u, m = x & 7u;
    const uint32_t sub = __byte_perm(0x1a181400u, 0x1f1e1d1cu, m) << 8;   // m 2^-10
    uint32_t h = e ? (((e + 7u) << 10) | (m << 7)) : sub;
    h = (x == 0x7Fu) ? 0u : h;
    return h | (h << 16);
}
__device__ __forceinline__ uint32_t mk_nv_pair_h2(uint32_t s, uint32_t scale) {
    const uint32_t mag = __byte_perm(0x42403c00u, 0x4a484644u, (s & 0x0707u) << 4);
    const uint32_t sign = ((s & 0x0808u) * 0x101000u) & 0x80008000u;
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(mag | sign), "r"(scale));
    return r;
}
__device__ __forceinline__ void mk_mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
struct MkStep { uint32_t sa, sb, wa0, wa1, wb0, wb1; };
__device__ __forceinline__ MkStep mk_step_load(const uint8_t* a, const uint8_t* b, int k, int t) {
    const uint32_t* ap = (const uint32_t*) (a + (size_t) k * 36);
    const uint32_t* bp = (const uint32_t*) (b + (size_t) k * 36);
    MkStep r;
    r.sa = __ldg(ap), r.sb = __ldg(bp);
    r.wa0 = __ldg(ap + 1 + 2 * t), r.wa1 = __ldg(ap + 2 + 2 * t);
    r.wb0 = __ldg(bp + 1 + 2 * t), r.wb1 = __ldg(bp + 2 + 2 * t);
    return r;
}

// Gate/up: one warp pair per 8 rows; rows g (gate) and g+8 (up) of the same tile; SPLIT warps stride the K blocks.
// x16 = [2][C] fp16: hi limb then lo limb (B column 0 takes hi, column 1 lo). Output y[slot][2F]: gate then up.
template <int SPLIT>
__global__ void __launch_bounds__(SPLIT * 32)
mk_gateup_raw(const uint8_t* const* __restrict__ blob, size_t off, int C, int F,
              const uint16_t* __restrict__ x16, float* __restrict__ y) {
    __shared__ float2 part[SPLIT][8];
    const int lane = threadIdx.x & 31, split = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, slot = blockIdx.y;
    const int K = C;
    const int r = blockIdx.x * 8 + g;
    const size_t rb = (size_t) (K / 64) * 36;
    const uint8_t* a = blob[slot] + (size_t) r * rb;
    const uint8_t* b = a + off;
    const uint4* xp = (const uint4*) (x16 + (g == 1 ? (size_t) C : 0)) + 2 * t;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int nk = K / 64;
    MkStep cur = mk_step_load(a, b, split, t);
    for (int k = split; k < nk; k += SPLIT) {
        MkStep nxt = cur;
        if (k + SPLIT < nk) nxt = mk_step_load(a, b, k + SPLIT, t);
        const uint32_t sa = mk_ue4m3_h2((cur.sa >> (8 * t)) & 0xFFu), sb = mk_ue4m3_h2((cur.sb >> (8 * t)) & 0xFFu);
        const uint32_t wa[2] = {cur.wa0, cur.wa1}, wb[2] = {cur.wb0, cur.wb1};
        const uint4 x0 = __ldg(xp + k * 8), x1 = __ldg(xp + k * 8 + 1);
        const uint32_t xx[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint32_t qa = wa[m >> 1] >> (16 * (m & 1)), qb = wb[m >> 1] >> (16 * (m & 1));
            const uint32_t af[4] = {mk_nv_pair_h2(qa, sa), mk_nv_pair_h2(qb, sb), mk_nv_pair_h2(qa >> 4, sa),
                                    mk_nv_pair_h2(qb >> 4, sb)};
            mk_mma16816(v, af, xx[m], xx[4 + m]);
        }
        cur = nxt;
    }
    if (t == 0) part[split][g] = make_float2(v[0] + v[1], v[2] + v[3]);
    __syncthreads();
    if (split || t) return;
    float2 tot = part[0][g];
#pragma unroll
    for (int i = 1; i < SPLIT; ++i) tot.x += part[i][g].x, tot.y += part[i][g].y;
    y[(size_t) slot * 2 * F + r] = tot.x;
    y[(size_t) slot * 2 * F + F + r] = tot.y;
}

// Down: rows g and g+8 of a 16-row tile; B = fp16 h (same in all columns) of each slot.
template <int SPLIT>
__global__ void __launch_bounds__(SPLIT * 32)
mk_down_raw(const uint8_t* const* __restrict__ blob, size_t off, int C, int F,
            const uint16_t* __restrict__ h16, float* __restrict__ y) {
    __shared__ float2 part[SPLIT][8];
    const int lane = threadIdx.x & 31, split = threadIdx.x >> 5, g = lane >> 2, t = lane & 3, slot = blockIdx.y;
    const int K = F;
    const int r = blockIdx.x * 16 + g;
    const size_t rb = (size_t) (K / 64) * 36;
    const uint8_t* a = blob[slot] + off + (size_t) r * rb;
    const uint8_t* b = a + 8 * rb;
    // h16 = [slot][2][F]: hi limb then lo limb; B column 1 takes lo, column 0 hi (a row's two columns add up)
    const uint4* xp = (const uint4*) (h16 + (size_t) slot * 2 * F + (g == 1 ? (size_t) F : 0)) + 2 * t;
    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int nk = K / 64;
    MkStep cur = mk_step_load(a, b, split, t);
    for (int k = split; k < nk; k += SPLIT) {
        MkStep nxt = cur;
        if (k + SPLIT < nk) nxt = mk_step_load(a, b, k + SPLIT, t);
        const uint32_t sa = mk_ue4m3_h2((cur.sa >> (8 * t)) & 0xFFu), sb = mk_ue4m3_h2((cur.sb >> (8 * t)) & 0xFFu);
        const uint32_t wa[2] = {cur.wa0, cur.wa1}, wb[2] = {cur.wb0, cur.wb1};
        const uint4 x0 = __ldg(xp + k * 8), x1 = __ldg(xp + k * 8 + 1);
        const uint32_t xx[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const uint32_t qa = wa[m >> 1] >> (16 * (m & 1)), qb = wb[m >> 1] >> (16 * (m & 1));
            const uint32_t af[4] = {mk_nv_pair_h2(qa, sa), mk_nv_pair_h2(qb, sb), mk_nv_pair_h2(qa >> 4, sa),
                                    mk_nv_pair_h2(qb >> 4, sb)};
            mk_mma16816(v, af, xx[m], xx[4 + m]);
        }
        cur = nxt;
    }
    if (t == 0) part[split][g] = make_float2(v[0] + v[1], v[2] + v[3]);
    __syncthreads();
    if (split || t) return;
    float2 tot = part[0][g];
#pragma unroll
    for (int i = 1; i < SPLIT; ++i) tot.x += part[i][g].x, tot.y += part[i][g].y;
    y[(size_t) slot * C + r] = tot.x;
    y[(size_t) slot * C + r + 8] = tot.y;
}

// ---- engine glue (Mikasa): per-slot expert pointers from the device ids, fp16 limbs of the inputs.
__global__ void mk_expert_ptrs(const uint8_t * base, size_t per, const int * ids, const uint8_t ** out) {
    const int s = threadIdx.x;
    out[s] = base + (size_t) ids[s] * per;
}
// x (fp32, n) -> x16[0..n) = fp16(x), x16[n..2n) = fp16(x - fp16(x)): the two limbs the gate/up kernel multiplies
__global__ void mk_f16_limbs(const float * __restrict__ x, int n, uint16_t * __restrict__ x16) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const __half hi = __float2half(x[i]);
    x16[i] = __half_as_ushort(hi);
    x16[n + i] = __half_as_ushort(__float2half(x[i] - __half2float(hi)));
}
// h (fp32, [slots][F]) -> h16 [slot][2][F]: hi then lo limb of each slot's vector (the down kernel's B input)
__global__ void mk_f16_limbs_slots(const float * __restrict__ h, int F, int n, uint16_t * __restrict__ h16) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int s = i / F, j = i - s * F;
    const __half hi = __float2half(h[i]);
    h16[(size_t) s * 2 * F + j] = __half_as_ushort(hi);
    h16[(size_t) s * 2 * F + F + j] = __half_as_ushort(__float2half(h[i] - __half2float(hi)));
}
