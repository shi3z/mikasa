// Compressed older KV for the full-attention layers (decode path), see photon_compress/ (PyTorch reference).
// A full layer keeps only a ring of PH_RING rows of exact keys/values (the window: keys from start(t) = 8 * floor((t - 1024) / 8)
// to t) plus one learned summary per completed 8-token chunk (feature transform before scoring, tied pooling, one slot).
// Summaries of chunks entirely older than the window enter the attention; their scores carry no relative bias.
// The attention writes its partial result in the layout of k_attn_split / k_attn_combine (split 0; other splits neutral).
#pragma once

constexpr int PH_NKV = 8;        // KV heads
constexpr int PH_NH = 24;        // query heads
constexpr int PH_HD = 128;       // head dim
constexpr int PH_C = 8;          // chunk length of the summaries
constexpr int PH_WIN = 1024;     // exact window (chunk-aligned start)
constexpr int PH_RING = 1160;    // ring rows for exact keys: window (1024) + one 8-token group + one prefill chunk (128)
// weight block per full layer (floats): Wf [PH_NKV][PH_HD][PH_HD], u [PH_NKV][PH_HD], beta [PH_NKV][PH_C], bk [PH_NKV][PH_HD], bv [PH_NKV][PH_HD]
constexpr int PH_OFF_U = PH_NKV * PH_HD * PH_HD;
constexpr int PH_OFF_BETA = PH_OFF_U + PH_NKV * PH_HD;
constexpr int PH_OFF_BK = PH_OFF_BETA + PH_NKV * PH_C;
constexpr int PH_OFF_BV = PH_OFF_BK + PH_NKV * PH_HD;
constexpr int PH_WSIZE = PH_OFF_BV + PH_NKV * PH_HD;   // 134208

__device__ __forceinline__ float ph_block_sum(float v, float * red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) red[wid] = v;
    __syncthreads();
    float t = 0.0f;
    for (int w = 0; w < (int) (blockDim.x >> 5); ++w) t += red[w];
    __syncthreads();
    return t;
}
__device__ __forceinline__ float ph_block_max(float v, float * red) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    if (lane == 0) red[wid] = v;
    __syncthreads();
    float t = red[0];
    for (int w = 1; w < (int) (blockDim.x >> 5); ++w) t = fmaxf(t, red[w]);
    __syncthreads();
    return t;
}

// Summary of the chunk that completes at pos (no-op otherwise). One block per KV head, PH_HD threads (one per dim).
__global__ void __launch_bounds__(PH_HD) k_photon_summ(const __half * __restrict__ kring, const __half * __restrict__ vring,
                                                     const int * __restrict__ pos_p, const float * __restrict__ w,
                                                     float * __restrict__ sk, float * __restrict__ sv) {
    const int pos = *pos_p;
    if ((pos + 1) % PH_C != 0) return;
    const int c = pos / PH_C, base = c * PH_C;
    const int h = blockIdx.x, e = threadIdx.x;
    __shared__ float Kc[PH_C][PH_HD], Vc[PH_C][PH_HD], KF[PH_C][PH_HD], a[PH_C];
    for (int i = 0; i < PH_C; ++i) {
        const size_t row = (size_t) ((base + i) % PH_RING);
        Kc[i][e] = __half2float(kring[(row * PH_NKV + h) * PH_HD + e]);
        Vc[i][e] = __half2float(vring[(row * PH_NKV + h) * PH_HD + e]);
    }
    __syncthreads();
    const float * Wf = w + h * PH_HD * PH_HD;
    for (int i = 0; i < PH_C; ++i) {
        float acc = 0.0f;
        for (int d = 0; d < PH_HD; ++d) acc += Kc[i][d] * Wf[d * PH_HD + e];
        KF[i][e] = acc;
    }
    __syncthreads();
    const float * u = w + PH_OFF_U + h * PH_HD;
    const float * beta = w + PH_OFF_BETA + h * PH_C;
    if (e < PH_C) {
        float l = 0.0f;
        for (int k = 0; k < PH_HD; ++k) l += KF[e][k] * u[k];
        a[e] = l * 0.08838834764831845f + beta[e];
    }
    __syncthreads();
    if (e == 0) {
        float m = a[0];
        for (int i = 1; i < PH_C; ++i) m = fmaxf(m, a[i]);
        float s = 0.0f;
        for (int i = 0; i < PH_C; ++i) { a[i] = expf(a[i] - m); s += a[i]; }
        for (int i = 0; i < PH_C; ++i) a[i] /= s;
    }
    __syncthreads();
    float ks = w[PH_OFF_BK + h * PH_HD + e], vs = w[PH_OFF_BV + h * PH_HD + e];
    for (int i = 0; i < PH_C; ++i) { ks += a[i] * Kc[i][e]; vs += a[i] * Vc[i][e]; }
    sk[((size_t) c * PH_NKV + h) * PH_HD + e] = ks;
    sv[((size_t) c * PH_NKV + h) * PH_HD + e] = vs;
}

// Attention of one query over the exact window and the older summaries. One block per query head, PH_HD threads.
// Dynamic shared memory: (PH_RING + max summaries) floats.
__global__ void __launch_bounds__(PH_HD) k_attn_photon(const float * __restrict__ Q, const __half * __restrict__ kring,
                                                     const __half * __restrict__ vring, const float * __restrict__ R,
                                                     const float * __restrict__ relW, const float * __restrict__ sink,
                                                     const int * __restrict__ pos_p, const float * __restrict__ sk,
                                                     const float * __restrict__ sv, float * __restrict__ part) {
    extern __shared__ float sc[];
    __shared__ float qs[PH_HD], rs[16], red[4];
    const int pos = *pos_p;
    const int h = blockIdx.x, kvh = h / 3, d = threadIdx.x;
    const int start = pos >= PH_WIN ? PH_C * ((pos - PH_WIN) / PH_C) : 0;
    const int nex = pos - start + 1;
    const int ncs = start / PH_C;
    const float inv = 0.08838834764831845f;
    qs[d] = Q[h * PH_HD + d];
    if (d < 16) rs[d] = R[h * 16 + d];
    __syncthreads();
    const float sh = sink[h];
    for (int k = d; k < nex; k += PH_HD) {
        const int j = start + k, dd = pos - j;
        const __half * kp = kring + ((size_t) (j % PH_RING) * PH_NKV + kvh) * PH_HD;
        float dot = 0.0f;
        for (int e = 0; e < PH_HD; ++e) dot += qs[e] * __half2float(kp[e]);
        float rb = 0.0f;
        if (dd < 1024) for (int r = 0; r < 16; ++r) rb += relW[dd * 16 + r] * rs[r];
        sc[k] = dot * inv + rb - sh;
    }
    for (int c = d; c < ncs; c += PH_HD) {
        const float * kp = sk + ((size_t) c * PH_NKV + kvh) * PH_HD;
        float dot = 0.0f;
        for (int e = 0; e < PH_HD; ++e) dot += qs[e] * kp[e];
        sc[nex + c] = dot * inv - sh;
    }
    __syncthreads();
    const int n = nex + ncs;
    float mx = -1e30f;
    for (int i = d; i < n; i += PH_HD) mx = fmaxf(mx, sc[i]);
    const float M = ph_block_max(mx, red);
    float sum = 0.0f;
    for (int i = d; i < n; i += PH_HD) { const float p = expf(sc[i] - M); sc[i] = p; sum += p; }
    const float D = ph_block_sum(sum, red);
    float o = 0.0f;
    for (int k = 0; k < nex; ++k) {
        const size_t row = (size_t) ((start + k) % PH_RING);
        o += sc[k] * __half2float(vring[(row * PH_NKV + kvh) * PH_HD + d]);
    }
    for (int c = 0; c < ncs; ++c) o += sc[nex + c] * sv[((size_t) c * PH_NKV + kvh) * PH_HD + d];
    float * pb = part + (size_t) h * ASPLIT * 130;
    if (d == 0) { pb[0] = M; pb[1] = D; }
    pb[2 + d] = o;
    for (int sp = 1; sp < ASPLIT; ++sp) {
        float * pn = part + ((size_t) h * ASPLIT + sp) * 130;
        if (d == 0) { pn[0] = -INFINITY; pn[1] = 0.0f; }
        pn[2 + d] = 0.0f;
    }
}

// Tiled version for long contexts: exact window and summaries are processed in tiles of PH_TILE scores with an online
// softmax (running max, sum and output), so the shared memory does not grow with the context.
constexpr int PH_TILE = 1024;
__global__ void __launch_bounds__(128) k_attn_photon_t(const float * __restrict__ Q, const __half * __restrict__ kring,
                                                       const __half * __restrict__ vring, const float * __restrict__ R,
                                                       const float * __restrict__ relW, const float * __restrict__ sink,
                                                       const int * __restrict__ pos_p, const float * __restrict__ sk,
                                                       const float * __restrict__ sv, float * __restrict__ part) {
    extern __shared__ float sc[];                 // PH_TILE scores
    __shared__ float qs[PH_HD], rs[16], red[4], tm_sh;
    const int pos = *pos_p;
    const int h = blockIdx.x, kvh = h / 3, d = threadIdx.x;
    const int start = pos >= PH_WIN ? PH_C * ((pos - PH_WIN) / PH_C) : 0;
    const int nex = pos - start + 1;
    const int ncs = start / PH_C;
    const float inv = 0.08838834764831845f;
    qs[d] = Q[h * PH_HD + d];
    if (d < 16) rs[d] = R[h * 16 + d];
    __syncthreads();
    const float sh = sink[h];
    float m = -1e30f, l = 0.0f, o = 0.0f;         // running max, sum of exp(s - m), output (dim d)
    // ---- tiles over the exact window
    for (int t0 = 0; t0 < nex; t0 += PH_TILE) {
        const int n = min(PH_TILE, nex - t0);
        for (int i = d; i < n; i += PH_HD) {
            const int k = t0 + i, j = start + k, dd = pos - j;
            const __half * kp = kring + ((size_t) (j % PH_RING) * PH_NKV + kvh) * PH_HD;
            float dot = 0.0f;
            for (int e = 0; e < PH_HD; ++e) dot += qs[e] * __half2float(kp[e]);
            float rb = 0.0f;
            if (dd < 1024) for (int r = 0; r < 16; ++r) rb += relW[dd * 16 + r] * rs[r];
            sc[i] = dot * inv + rb - sh;
        }
        __syncthreads();
        float tmx = -1e30f;
        for (int i = d; i < n; i += PH_HD) tmx = fmaxf(tmx, sc[i]);
        const float tm = ph_block_max(tmx, red);
        const float mn = fmaxf(m, tm);
        const float scale = expf(m - mn);
        float ls = 0.0f;
        for (int i = d; i < n; i += PH_HD) { const float p = expf(sc[i] - mn); sc[i] = p; ls += p; }
        const float lt = ph_block_sum(ls, red);
        l = l * scale + lt;
        o *= scale;
        for (int i = 0; i < n; ++i) {
            const size_t row = (size_t) ((start + t0 + i) % PH_RING);
            o += sc[i] * __half2float(vring[(row * PH_NKV + kvh) * PH_HD + d]);
        }
        m = mn;
        __syncthreads();
    }
    // ---- tiles over the summaries (chunks entirely older than the window; no relative bias)
    for (int t0 = 0; t0 < ncs; t0 += PH_TILE) {
        const int n = min(PH_TILE, ncs - t0);
        for (int i = d; i < n; i += PH_HD) {
            const float * kp = sk + ((size_t) (t0 + i) * PH_NKV + kvh) * PH_HD;
            float dot = 0.0f;
            for (int e = 0; e < PH_HD; ++e) dot += qs[e] * kp[e];
            sc[i] = dot * inv - sh;
        }
        __syncthreads();
        float tmx = -1e30f;
        for (int i = d; i < n; i += PH_HD) tmx = fmaxf(tmx, sc[i]);
        const float tm = ph_block_max(tmx, red);
        const float mn = fmaxf(m, tm);
        const float scale = expf(m - mn);
        float ls = 0.0f;
        for (int i = d; i < n; i += PH_HD) { const float p = expf(sc[i] - mn); sc[i] = p; ls += p; }
        const float lt = ph_block_sum(ls, red);
        l = l * scale + lt;
        o *= scale;
        for (int i = 0; i < n; ++i) o += sc[i] * sv[((size_t) (t0 + i) * PH_NKV + kvh) * PH_HD + d];
        m = mn;
        __syncthreads();
    }
    float * pb = part + (size_t) h * ASPLIT * 130;
    if (d == 0) { pb[0] = m; pb[1] = l; }
    pb[2 + d] = o;
    for (int sp = 1; sp < ASPLIT; ++sp) {
        float * pn = part + ((size_t) h * ASPLIT + sp) * 130;
        if (d == 0) { pn[0] = -INFINITY; pn[1] = 0.0f; }
        pn[2 + d] = 0.0f;
    }
}

// Split version (fast): grid (PH_NH, ASPLIT). Each block handles a contiguous range of the entries (exact window keys first,
// then summaries) and writes its own partial (M, D, o) into split sp, merged by k_attn_combine. Warps score entries
// (lanes own 4 dims, coalesced loads), tiles of 128 entries with an online softmax. Summaries are fp16.
__device__ __forceinline__ float ph_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__global__ void __launch_bounds__(128) k_photon_summ_h(const __half * __restrict__ kring, const __half * __restrict__ vring,
                                                       const int * __restrict__ pos_p, const float * __restrict__ w,
                                                       __half * __restrict__ sk, __half * __restrict__ sv) {
    const int pos = *pos_p;
    if ((pos + 1) % PH_C != 0) return;
    const int c = pos / PH_C, base = c * PH_C;
    const int h = blockIdx.x, e = threadIdx.x;
    __shared__ float Kc[PH_C][PH_HD], Vc[PH_C][PH_HD], KF[PH_C][PH_HD], a[PH_C];
    for (int i = 0; i < PH_C; ++i) {
        const size_t row = (size_t) ((base + i) % PH_RING);
        Kc[i][e] = __half2float(kring[(row * PH_NKV + h) * PH_HD + e]);
        Vc[i][e] = __half2float(vring[(row * PH_NKV + h) * PH_HD + e]);
    }
    __syncthreads();
    const float * Wf = w + h * PH_HD * PH_HD;
    for (int i = 0; i < PH_C; ++i) {
        float acc = 0.0f;
        for (int d = 0; d < PH_HD; ++d) acc += Kc[i][d] * Wf[d * PH_HD + e];
        KF[i][e] = acc;
    }
    __syncthreads();
    const float * u = w + PH_OFF_U + h * PH_HD;
    const float * beta = w + PH_OFF_BETA + h * PH_C;
    if (e < PH_C) {
        float l = 0.0f;
        for (int k = 0; k < PH_HD; ++k) l += KF[e][k] * u[k];
        a[e] = l * 0.08838834764831845f + beta[e];
    }
    __syncthreads();
    if (e == 0) {
        float m = a[0];
        for (int i = 1; i < PH_C; ++i) m = fmaxf(m, a[i]);
        float s = 0.0f;
        for (int i = 0; i < PH_C; ++i) { a[i] = expf(a[i] - m); s += a[i]; }
        for (int i = 0; i < PH_C; ++i) a[i] /= s;
    }
    __syncthreads();
    float ks = w[PH_OFF_BK + h * PH_HD + e], vs = w[PH_OFF_BV + h * PH_HD + e];
    for (int i = 0; i < PH_C; ++i) { ks += a[i] * Kc[i][e]; vs += a[i] * Vc[i][e]; }
    sk[((size_t) c * PH_NKV + h) * PH_HD + e] = __float2half(ks);
    sv[((size_t) c * PH_NKV + h) * PH_HD + e] = __float2half(vs);
}

__global__ void __launch_bounds__(128) k_attn_photon_s(const float * __restrict__ Q, const __half * __restrict__ kring,
                                                       const __half * __restrict__ vring, const float * __restrict__ R,
                                                       const float * __restrict__ relW, const float * __restrict__ sink,
                                                       const int * __restrict__ pos_p, const __half * __restrict__ sk,
                                                       const __half * __restrict__ sv, float * __restrict__ part) {
    constexpr int TL = 128;                        // entries per tile
    __shared__ float sc[TL];
    __shared__ float rs[16], red[4];
    __shared__ float tm_sh;
    const int pos = *pos_p;
    const int h = blockIdx.x, sp = blockIdx.y, kvh = h / 3;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int start = pos >= PH_WIN ? PH_C * ((pos - PH_WIN) / PH_C) : 0;
    const int nex = pos - start + 1;
    const int ncs = start / PH_C;
    const int total = nex + ncs;
    const int per = (total + ASPLIT - 1) / ASPLIT;
    const int ea = min(total, sp * per), eb = min(total, ea + per);
    const float inv = 0.08838834764831845f;
    const float sh = sink[h];
    if (tid < 16) rs[tid] = R[h * 16 + tid];
    float q[4];
    for (int i = 0; i < 4; ++i) q[i] = Q[h * PH_HD + lane * 4 + i];
    __syncthreads();
    float m = -1e30f, l = 0.0f, o = 0.0f;
    for (int t0 = ea; t0 < eb; t0 += TL) {
        const int t1 = min(eb, t0 + TL);
        // scores: warp w handles entries t0 + w, t0 + w + 4, ...
        for (int e = t0 + warp; e < t1; e += 4) {
            float dot;
            if (e < nex) {
                const int j = start + e, dd = pos - j;
                const __half2 * kp = reinterpret_cast<const __half2 *>(kring + ((size_t) (j % PH_RING) * PH_NKV + kvh) * PH_HD) + 2 * lane;
                const float2 k01 = __half22float2(kp[0]), k23 = __half22float2(kp[1]);
                dot = q[0] * k01.x + q[1] * k01.y + q[2] * k23.x + q[3] * k23.y;
                dot = ph_warp_sum(dot);
                if (lane == 0) {
                    float rb = 0.0f;
                    if (dd < 1024) for (int r = 0; r < 16; ++r) rb += relW[dd * 16 + r] * rs[r];
                    sc[e - t0] = dot * inv + rb - sh;
                }
            } else {
                const int c = e - nex;
                const __half2 * kp = reinterpret_cast<const __half2 *>(sk + ((size_t) c * PH_NKV + kvh) * PH_HD) + 2 * lane;
                const float2 k01 = __half22float2(kp[0]), k23 = __half22float2(kp[1]);
                dot = q[0] * k01.x + q[1] * k01.y + q[2] * k23.x + q[3] * k23.y;
                dot = ph_warp_sum(dot);
                if (lane == 0) sc[e - t0] = dot * inv - sh;
            }
        }
        __syncthreads();
        const int n = t1 - t0;
        float tmx = -1e30f;
        for (int i = tid; i < n; i += 128) tmx = fmaxf(tmx, sc[i]);
        tmx = ph_block_max(tmx, red);
        const float mn = fmaxf(m, tmx);
        const float scale = expf(m - mn);
        for (int i = tid; i < n; i += 128) sc[i] = expf(sc[i] - mn);
        __syncthreads();
        float ls = 0.0f;
        for (int i = tid; i < n; i += 128) ls += sc[i];
        l = l * scale + ph_block_sum(ls, red);
        o *= scale;
        for (int i = 0; i < n; ++i) {
            const int e = t0 + i;
            const float v = (e < nex) ? __half2float(vring[((size_t) ((start + e) % PH_RING) * PH_NKV + kvh) * PH_HD + tid])
                                      : __half2float(sv[((size_t) (e - nex) * PH_NKV + kvh) * PH_HD + tid]);
            o += sc[i] * v;
        }
        m = mn;
        __syncthreads();
    }
    float * pb = part + ((size_t) h * ASPLIT + sp) * 130;
    if (tid == 0) { pb[0] = m; pb[1] = l; }
    pb[2 + tid] = o;
}

// ---- chunked prefill (photon mode): summaries of the 8-token groups that end inside the chunk, per-token attention
// over window + summaries (split over ASPLIT), and the merge with the gate. Positions come from device arrays, so the
// kernels can be captured in a graph for a fixed chunk length M.
__global__ void __launch_bounds__(128) k_photon_summ_chunk(const __half * __restrict__ kring, const __half * __restrict__ vring,
                                                           const int * __restrict__ pos_arr, const float * __restrict__ w,
                                                           __half * __restrict__ sk, __half * __restrict__ sv, int M) {
    const int pos0 = pos_arr[0];
    const int gi = (pos0 + 7) / PH_C - 1 + (int) blockIdx.y;          // candidate group; valid if it ends inside the chunk
    if (gi < 0) return;
    const int e_end = gi * PH_C + PH_C - 1;
    if (e_end < pos0 || e_end > pos0 + M - 1) return;
    const int h = blockIdx.x, e = threadIdx.x;
    const int base = gi * PH_C, c = gi;
    __shared__ float Kc[PH_C][PH_HD], Vc[PH_C][PH_HD], KF[PH_C][PH_HD], a[PH_C];
    for (int i = 0; i < PH_C; ++i) {
        const size_t row = (size_t) ((base + i) % PH_RING);
        Kc[i][e] = __half2float(kring[(row * PH_NKV + h) * PH_HD + e]);
        Vc[i][e] = __half2float(vring[(row * PH_NKV + h) * PH_HD + e]);
    }
    __syncthreads();
    const float * Wf = w + h * PH_HD * PH_HD;
    for (int i = 0; i < PH_C; ++i) {
        float acc = 0.0f;
        for (int d = 0; d < PH_HD; ++d) acc += Kc[i][d] * Wf[d * PH_HD + e];
        KF[i][e] = acc;
    }
    __syncthreads();
    const float * u = w + PH_OFF_U + h * PH_HD;
    const float * beta = w + PH_OFF_BETA + h * PH_C;
    if (e < PH_C) {
        float l = 0.0f;
        for (int k = 0; k < PH_HD; ++k) l += KF[e][k] * u[k];
        a[e] = l * 0.08838834764831845f + beta[e];
    }
    __syncthreads();
    if (e == 0) {
        float m = a[0];
        for (int i = 1; i < PH_C; ++i) m = fmaxf(m, a[i]);
        float s = 0.0f;
        for (int i = 0; i < PH_C; ++i) { a[i] = expf(a[i] - m); s += a[i]; }
        for (int i = 0; i < PH_C; ++i) a[i] /= s;
    }
    __syncthreads();
    float ks = w[PH_OFF_BK + h * PH_HD + e], vs = w[PH_OFF_BV + h * PH_HD + e];
    for (int i = 0; i < PH_C; ++i) { ks += a[i] * Kc[i][e]; vs += a[i] * Vc[i][e]; }
    sk[((size_t) c * PH_NKV + h) * PH_HD + e] = __float2half(ks);
    sv[((size_t) c * PH_NKV + h) * PH_HD + e] = __float2half(vs);
}

// per token (blockIdx.y), head (blockIdx.x), split (blockIdx.z): same arithmetic as k_attn_photon_s
__global__ void __launch_bounds__(128) k_attn_photon_chunk(const float * __restrict__ Qc, const __half * __restrict__ kring,
                                                           const __half * __restrict__ vring, const float * __restrict__ Rc,
                                                           const float * __restrict__ relW, const float * __restrict__ sinks,
                                                           const int * __restrict__ pos_arr, const __half * __restrict__ sk,
                                                           const __half * __restrict__ sv, float * __restrict__ part) {
    constexpr int TL = 128;
    __shared__ float sc[TL];
    __shared__ float rs[16], red[4];
    const int tk = blockIdx.y, h = blockIdx.x, sp = blockIdx.z;
    const int pos = pos_arr[tk];
    const int kvh = h / 3;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int start = pos >= PH_WIN ? PH_C * ((pos - PH_WIN) / PH_C) : 0;
    const int nex = pos - start + 1;
    const int ncs = start / PH_C;
    const int total = nex + ncs;
    const int per = (total + ASPLIT - 1) / ASPLIT;
    const int ea = min(total, sp * per), eb = min(total, ea + per);
    const float inv = 0.08838834764831845f;
    const float sh = sinks[tk * PH_NH + h];
    const float * Q = Qc + (size_t) tk * PH_NH * PH_HD;
    const float * R = Rc + (size_t) tk * PH_NH * 16;
    if (tid < 16) rs[tid] = R[h * 16 + tid];
    float q[4];
    for (int i = 0; i < 4; ++i) q[i] = Q[h * PH_HD + lane * 4 + i];
    __syncthreads();
    float m = -1e30f, l = 0.0f, o = 0.0f;
    for (int t0 = ea; t0 < eb; t0 += TL) {
        const int t1 = min(eb, t0 + TL);
        for (int e = t0 + warp; e < t1; e += 4) {
            float dot;
            if (e < nex) {
                const int j = start + e, dd = pos - j;
                const __half2 * kp = reinterpret_cast<const __half2 *>(kring + ((size_t) (j % PH_RING) * PH_NKV + kvh) * PH_HD) + 2 * lane;
                const float2 k01 = __half22float2(kp[0]), k23 = __half22float2(kp[1]);
                dot = q[0] * k01.x + q[1] * k01.y + q[2] * k23.x + q[3] * k23.y;
                dot = ph_warp_sum(dot);
                if (lane == 0) {
                    float rb = 0.0f;
                    if (dd < 1024) for (int r = 0; r < 16; ++r) rb += relW[dd * 16 + r] * rs[r];
                    sc[e - t0] = dot * inv + rb - sh;
                }
            } else {
                const int c = e - nex;
                const __half2 * kp = reinterpret_cast<const __half2 *>(sk + ((size_t) c * PH_NKV + kvh) * PH_HD) + 2 * lane;
                const float2 k01 = __half22float2(kp[0]), k23 = __half22float2(kp[1]);
                dot = q[0] * k01.x + q[1] * k01.y + q[2] * k23.x + q[3] * k23.y;
                dot = ph_warp_sum(dot);
                if (lane == 0) sc[e - t0] = dot * inv - sh;
            }
        }
        __syncthreads();
        const int n = t1 - t0;
        float tmx = -1e30f;
        for (int i = tid; i < n; i += 128) tmx = fmaxf(tmx, sc[i]);
        tmx = ph_block_max(tmx, red);
        const float mn = fmaxf(m, tmx);
        const float scale = expf(m - mn);
        for (int i = tid; i < n; i += 128) sc[i] = expf(sc[i] - mn);
        __syncthreads();
        float ls = 0.0f;
        for (int i = tid; i < n; i += 128) ls += sc[i];
        l = l * scale + ph_block_sum(ls, red);
        o *= scale;
        for (int i = 0; i < n; ++i) {
            const int e = t0 + i;
            const float v = (e < nex) ? __half2float(vring[((size_t) ((start + e) % PH_RING) * PH_NKV + kvh) * PH_HD + tid])
                                      : __half2float(sv[((size_t) (e - nex) * PH_NKV + kvh) * PH_HD + tid]);
            o += sc[i] * v;
        }
        m = mn;
        __syncthreads();
    }
    float * pb = part + ((size_t) (tk * PH_NH + h) * ASPLIT + sp) * 130;
    if (tid == 0) { pb[0] = m; pb[1] = l; }
    pb[2 + tid] = o;
}

// merge the ASPLIT partials of (token, head): O = sum / (exp(-M) + sum), gated = O * sigmoid(G) (as k_attn_combine)
__global__ void __launch_bounds__(128) k_attn_combine_pc(const float * __restrict__ part, float * __restrict__ O,
                                                         const float * __restrict__ G, float * __restrict__ gated) {
    const int h = blockIdx.x, tk = blockIdx.y, tid = threadIdx.x;
    const size_t base = (size_t) (tk * PH_NH + h) * ASPLIT;
    float M = 0.0f;
    for (int sp = 0; sp < ASPLIT; ++sp) M = fmaxf(M, part[(base + sp) * 130]);
    float D = expf(-M), o = 0.0f;
    for (int sp = 0; sp < ASPLIT; ++sp) {
        const float * src = part + (base + sp) * 130;
        const float w = expf(src[0] - M);
        D += w * src[1];
        o += w * src[2 + tid];
    }
    const size_t ix = (size_t) (tk * PH_NH + h) * PH_HD + tid;
    O[ix] = o / D;
    gated[ix] = (o / D) * (1.0f / (1.0f + expf(-G[ix])));
}
