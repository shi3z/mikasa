// Q8_0 experts with int8 activations: each input vector is split into two int8 limbs per 32-value block,
//   x ~= H*s1 + L*s1/127,   s1 = max|x|/127 (per block),
// and the dot product runs as __dp4a(int8 weights, int8 limbs). Used by BOTH the sequential and chunk paths,
// so their results are identical. Accuracy: the residual after two limbs is below 1e-4 of the block max.

// Quantize vector v (x + v*vstride, length K) into H[v][K], L[v][K], S1[v][K/32]. Grid nvec, block 128 (>= K/32).
__global__ void q8dp_quant(const float * __restrict__ x, int vstride, int K, int8_t * __restrict__ Hq,
                           int8_t * __restrict__ Lq, float * __restrict__ S1) {
    const int v = blockIdx.x, b = threadIdx.x, nb = K / 32;
    if (b >= nb) return;
    const float * xv = x + (size_t) v * vstride + b * 32;
    float mx = 0.0f;
    for (int i = 0; i < 32; ++i) mx = fmaxf(mx, fabsf(xv[i]));
    const float s1 = (mx > 0.0f ? mx : 1.0f) / 127.0f, s2 = s1 / 127.0f;
    S1[(size_t) v * nb + b] = s1;
    for (int i = 0; i < 32; ++i) {
        const float xf = xv[i];
        int hq = __float2int_rn(xf / s1);
        hq = min(127, max(-127, hq));
        const float r = xf - (float) hq * s1;
        int lq = __float2int_rn(r / s2);
        lq = min(127, max(-127, lq));
        Hq[(size_t) v * K + b * 32 + i] = (int8_t) hq;
        Lq[(size_t) v * K + b * 32 + i] = (int8_t) lq;
    }
}

// y[slot][row] = sum_k W[e][row][k] * x_v[k], e = ids[slot], v = slot / adiv. Grid (N/16, pairs), block 256.
__global__ void __launch_bounds__(256) q8dp_pairs(const int8_t * __restrict__ qs_all, const __half * __restrict__ sc_all,
                                                  const int8_t * __restrict__ Hq, const int8_t * __restrict__ Lq,
                                                  const float * __restrict__ S1, int K, int N, const int * __restrict__ ids,
                                                  int adiv, float * __restrict__ y) {
    const int slot = blockIdx.y;
    const int e = ids[slot], v = slot / adiv;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 16 + warp * 2;
    if (row0 >= N) return;
    const int nb = K / 32;
    const int8_t * qs = qs_all + (size_t) e * N * K;
    const __half * sc = sc_all + (size_t) e * N * nb;
    const int8_t * h = Hq + (size_t) v * K;
    const int8_t * l = Lq + (size_t) v * K;
    const float * s1v = S1 + (size_t) v * nb;
    float acc[2] = {0.0f, 0.0f};
    for (int b = lane; b < nb; b += 32) {
        const int4 h0 = __ldg(reinterpret_cast<const int4 *>(h + b * 32)), h1 = __ldg(reinterpret_cast<const int4 *>(h + b * 32 + 16));
        const int4 l0 = __ldg(reinterpret_cast<const int4 *>(l + b * 32)), l1 = __ldg(reinterpret_cast<const int4 *>(l + b * 32 + 16));
        const int hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
        const int lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
        const float s1 = s1v[b], s2 = s1 * (1.0f / 127.0f);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = row0 + r;
            if (row < N) {
                const uint4 * q = reinterpret_cast<const uint4 *>(qs + (size_t) row * K);
                const float d = __half2float(sc[(size_t) row * nb + b]);
                const uint4 a0 = __ldg(q + b * 2), a1 = __ldg(q + b * 2 + 1);
                const uint32_t w[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                int ih = 0, il = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ih = __dp4a((int) w[i], hw[i], ih);
                    il = __dp4a((int) w[i], lw[i], il);
                }
                acc[r] += d * (s1 * (float) ih + s2 * (float) il);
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

// quantize pairs' inputs, then the expert dot products: one call for the sequential token (pairs = NUSED) or the chunk
inline void q8dp_run(const int8_t * qs_all, const __half * sc_all, const float * x, int vstride, int nvec, int K, int N,
                     const int * ids, int adiv, int pairs, float * y, int8_t * qh, int8_t * ql, float * qs1, cudaStream_t s) {
    q8dp_quant<<<nvec, 128, 0, s>>>(x, vstride, K, qh, ql, qs1);
    q8dp_pairs<<<dim3((N + 15) / 16, pairs), 256, 0, s>>>(qs_all, sc_all, qh, ql, qs1, K, N, ids, adiv, y);
}

// Union over pairs: each expert's rows are read once per group of PB routed pairs (lists from k_build_lists).
// Per pair the arithmetic is identical to q8dp_pairs (same block order, same reduction), so results match bit for bit.
// Grid (N/16, NEXP, ceil(PCH/PB)), block 256.
template <int PB>
__global__ void __launch_bounds__(256, 2) q8dp_union(const int8_t * __restrict__ qs_all, const __half * __restrict__ sc_all,
                                                     const int8_t * __restrict__ Hq, const int8_t * __restrict__ Lq,
                                                     const float * __restrict__ S1, int K, int N, const int * __restrict__ cnt,
                                                     const int * __restrict__ lists, int adiv, float * __restrict__ y) {
    const int e = blockIdx.y, grp = blockIdx.z;
    const int n_e = cnt[e];
    if (grp * PB >= n_e) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 16 + warp * 2;
    if (row0 >= N) return;
    const int nb = K / 32;
    const int8_t * qs = qs_all + (size_t) e * N * K;
    const __half * sc = sc_all + (size_t) e * N * nb;
    int pr[PB], vv[PB];
    bool ok[PB];
#pragma unroll
    for (int j = 0; j < PB; ++j) {
        ok[j] = grp * PB + j < n_e;
        pr[j] = ok[j] ? lists[e * PCH + grp * PB + j] : 0;
        vv[j] = pr[j] / adiv;
    }
    float acc[PB][2];
#pragma unroll
    for (int j = 0; j < PB; ++j) { acc[j][0] = 0.0f; acc[j][1] = 0.0f; }
    for (int b = lane; b < nb; b += 32) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = row0 + r;
            if (row >= N) continue;
            const uint4 * q = reinterpret_cast<const uint4 *>(qs + (size_t) row * K);
            const float d = __half2float(sc[(size_t) row * nb + b]);
            const uint4 a0 = __ldg(q + b * 2), a1 = __ldg(q + b * 2 + 1);
            const uint32_t w[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
            for (int j = 0; j < PB; ++j) {
                if (!ok[j]) continue;
                const int8_t * h = Hq + (size_t) vv[j] * K + b * 32;
                const int8_t * l = Lq + (size_t) vv[j] * K + b * 32;
                const int4 h0 = __ldg(reinterpret_cast<const int4 *>(h)), h1 = __ldg(reinterpret_cast<const int4 *>(h + 16));
                const int4 l0 = __ldg(reinterpret_cast<const int4 *>(l)), l1 = __ldg(reinterpret_cast<const int4 *>(l + 16));
                const int hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
                const int lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
                const float s1 = S1[(size_t) vv[j] * nb + b], s2 = s1 * (1.0f / 127.0f);
                int ih = 0, il = 0;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ih = __dp4a((int) w[i], hw[i], ih);
                    il = __dp4a((int) w[i], lw[i], il);
                }
                acc[j][r] += d * (s1 * (float) ih + s2 * (float) il);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < PB; ++j) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float a = acc[j][r];
            for (int off = 16; off > 0; off >>= 1) a += __shfl_xor_sync(0xffffffffu, a, off);
            if (lane == 0 && ok[j] && row0 + r < N) y[(size_t) pr[j] * N + row0 + r] = a;
        }
    }
}

#ifndef Q8PB
#define Q8PB 8
#endif
// chunk version: quantize, then the union over pairs (lists must be built for this chunk)
inline void q8dp_run_union(const int8_t * qs_all, const __half * sc_all, const float * x, int vstride, int nvec, int K, int N,
                           const int * cnt, const int * lists, int adiv, float * y, int8_t * qh, int8_t * ql, float * qs1,
                           cudaStream_t s) {
    q8dp_quant<<<nvec, 128, 0, s>>>(x, vstride, K, qh, ql, qs1);
    q8dp_union<Q8PB><<<dim3((N + 15) / 16, NEXP, (std::max(1, nvec) + Q8PB - 1) / Q8PB), 256, 0, s>>>(qs_all, sc_all, qh, ql, qs1, K, N, cnt, lists, adiv, y);
}
