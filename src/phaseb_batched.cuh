// Batched phase-B kernels: one launch for all M tokens of a chunk. Token index = blockIdx.y (or .z).
// Each token reads and writes its own slice (strides below); attention for token t reads only keys <= pos_t.
// Included from inkling_model.cu after the model constants (NH, HD, NKV, NREL, E, ASPLIT, ...).

// bf16 gemv over tokens: y[t][row] = W[row] . x[t]   (grid (N, M))
__global__ void gemv_bf16_row9_b(const uint16_t * __restrict__ W, const float * __restrict__ x0, float * __restrict__ y0,
                                 int K, int N) {
    __shared__ float red[32];
    const int row = blockIdx.x, tok = blockIdx.y;
    const float * x = x0 + (size_t) tok * K;
    const uint16_t * wr = W + (size_t) row * K;
    float w[RMS_NV], acc = 0.0f;
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) { const int i = threadIdx.x + 256 * j; w[j] = (i < K) ? bf16_to_f32(wr[i]) : 0.0f; }
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) { const int i = threadIdx.x + 256 * j; if (i < K) acc += w[j] * x[i]; }
    const float dot = block_sum(acc, red);
    if (threadIdx.x == 0) y0[(size_t) tok * N + row] = dot;
}

// Q clip (blocks [0,NHh)) and R clip (blocks [NHh,2NHh)) for all tokens; grid (2*NHh, M), blockDim 128.
__global__ void k_clip_qr_b(const float * Qv, const float * qscale, float * Qc, int qdim, float qthr,
                            const float * R0, const float * rscale, float * Rc, int rdim, float rthr, int NHh) {
    __shared__ float red[32];
    const int b = blockIdx.x, tok = blockIdx.y, d = threadIdx.x;
    if (b < NHh) {
        const size_t o = (size_t) tok * NHh * qdim + (size_t) b * qdim;
        clip_head(Qv + o, qscale ? qscale + b * qdim : nullptr, Qc + o, qdim, qthr, d, red);
    } else {
        const int h = b - NHh;
        const size_t o = (size_t) tok * NHh * rdim + (size_t) h * rdim;
        clip_head(R0 + o, rscale ? rscale + h * rdim : nullptr, Rc + o, rdim, rthr, d, red);
    }
}

// K clip at pos_t (blocks [0,NKVh)) and V rms at pos_t (blocks [NKVh,2NKVh)); grid (2*NKVh, M), blockDim 256.
__global__ void k_kclip_b(const float * Kconv, __half * kbase, float thr, const float * Vconv, __half * vbase,
                          const int * pos_c, int NKVh, int dim, float eps, const int * __restrict__ bt, int ring) {
    __shared__ float red[32];
    const int b = blockIdx.x, tok = blockIdx.y, d = threadIdx.x;
    const int pos = kv_phys(bt, pos_c[tok], ring);
    if (b < NKVh) {
        const float * in = Kconv + (size_t) tok * NKVh * dim + b * dim;
        float v = (d < dim) ? in[d] : 0.0f;
        const float ss = block_sum(d < dim ? v * v : 0.0f, red);
        const float f = fminf(1.0f, thr / (sqrtf(ss) + 1e-6f));
        if (d < dim) kbase[(size_t) pos * NKVh * dim + b * dim + d] = __float2half(v * f);
    } else {
        const int h = b - NKVh;
        const float v = (d < dim) ? Vconv[(size_t) tok * NKVh * dim + h * dim + d] : 0.0f;
        const float ss = block_sum(v * v, red);
        const float inv = rsqrtf(ss / dim + eps);
        if (d < dim) vbase[(size_t) pos * NKVh * dim + h * dim + d] = __float2half(v * inv);
    }
}

// v[t][i] *= tau(pos_t)   (grid ((n+255)/256, M))
__global__ void k_scale_tau_b(float * __restrict__ v, int n, const int * __restrict__ pos_c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, tok = blockIdx.y;
    const float tau = 1.0f + 0.10000000149011612f * logf(fmaxf(1.0f, ((float) pos_c[tok] + 1.0f) / 8192.0f));
    if (i < n) v[(size_t) tok * n + i] *= tau;
}

// Split-KV attention for all tokens (grid (NH, ASPLIT, M)); same math as k_attn_split with per-token Q, R, sinks, pos.
__global__ void __launch_bounds__(128) k_attn_split_b(const float * __restrict__ Qc, const float * __restrict__ Kc,
                                                      const float * __restrict__ Vc, const float * __restrict__ Rc,
                                                      const float * __restrict__ relW, const float * __restrict__ sinks,
                                                      const int * __restrict__ pos_c, int window, float * __restrict__ part,
                                                      const int * __restrict__ bt) {
    const int tok = blockIdx.z;
    const int pos = pos_c[tok];
    const int h = blockIdx.x, sp = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, kvh = h / 3;
    const float * Q = Qc + (size_t) tok * NH * HD;
    const float * R = Rc + (size_t) tok * NH * NREL;
    const float * sink = sinks + (size_t) tok * NH;
    __shared__ float r[16];
    __shared__ float sc[ATILE];
    __shared__ float mrun, drun, scale_sh;
    const float4 q4 = reinterpret_cast<const float4 *>(Q + h * HD)[lane];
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
            const float4 kv = reinterpret_cast<const float4 *>(Kc + ((size_t) kv_phys(bt, j, window > 0 ? SWA_RING : 0) * 8 + kvh) * HD)[lane];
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
        for (int i = 0; i < n; ++i) o += sc[i] * Vc[((size_t) kv_phys(bt, t0 + i, window > 0 ? SWA_RING : 0) * 8 + kvh) * HD + tid];
        __syncthreads();
    }
    float * dst = part + (size_t) tok * NH * ASPLIT * 130 + ((size_t) h * ASPLIT + sp) * 130;
    if (tid == 0) { dst[0] = mrun; dst[1] = drun; }
    dst[2 + tid] = o;
}

// Merge splits and gate for all tokens (grid (NH, M), blockDim HD).
__global__ void k_attn_combine_b(const float * __restrict__ part, float * __restrict__ O, const float * __restrict__ G,
                                 float * __restrict__ gated) {
    const int h = blockIdx.x, tok = blockIdx.y, tid = threadIdx.x;
    const float * pt = part + (size_t) tok * NH * ASPLIT * 130;
    float M = 0.0f;
    for (int sp = 0; sp < ASPLIT; ++sp) M = fmaxf(M, pt[((size_t) h * ASPLIT + sp) * 130]);
    float D = expf(-M), o = 0.0f;
    for (int sp = 0; sp < ASPLIT; ++sp) {
        const float * src = pt + ((size_t) h * ASPLIT + sp) * 130;
        const float w = expf(src[0] - M);
        D += w * src[1];
        o += w * src[2 + tid];
    }
    const size_t go = (size_t) tok * NH * HD + h * HD + tid;
    O[go] = o / D;
    if (G) gated[go] = (o / D) * (1.0f / (1.0f + expf(-G[go])));
}

// Loop-state staging for all tokens: states[t][s] = bank[t][s] for s < nbk, states[t][nbk] = bank_last[t]
// (grid (nbk+1, M)). bank_stride = row stride of the bank per token.
__global__ void k_states_b(const float * __restrict__ bank, const float * __restrict__ bank_last, float * __restrict__ states,
                           int nbk, int bank_stride, int n) {
    const int s = blockIdx.x, tok = blockIdx.y;
    float * dst = states + (size_t) tok * (MAXSTATES + 1) * n + (size_t) s * n;
    const float * src = s < nbk ? bank + (size_t) tok * bank_stride + (size_t) s * n : bank_last + (size_t) tok * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

// Chunk-causal attention, query tiles: block (h, tile of QT tokens). KV tiles of KT keys are loaded once into shared
// memory and used by all QT queries of the tile (the per-token kernel re-read the whole prefix for every token).
// Same math as k_attn_split_b + k_attn_combine_b: zero sink as the initial state (max 0, denominator 1), score
// = q.k/sqrt(d) + (rel_bias(pos-j) . R - sink), causal and SWA masks, output = o/denominator, gated by sigmoid(G).
// Token t of the chunk has position pos_c[t]; query and key rows are per token (strides NH*HD / NH*NREL / NKV*HD).
template <int QT, int KT>
__global__ void __launch_bounds__(128) k_attn_chunk_b(const float * __restrict__ Qc, const __half * __restrict__ Kc,
                                                      const __half * __restrict__ Vc, const float * __restrict__ Rc,
                                                      const float * __restrict__ relW, const float * __restrict__ sinks,
                                                      const int * __restrict__ pos_c, int M, int window,
                                                      const float * __restrict__ G, float * __restrict__ O,
                                                      float * __restrict__ gated, const int * __restrict__ bt, int ring) {
    const int h = blockIdx.x, tq0 = blockIdx.y * QT, tid = threadIdx.x, kvh = h / 3;
    const int nq = min(QT, M - tq0);
    __shared__ float Qs[QT][HD];
    __shared__ float Ks[KT][HD + 1];
    __shared__ float Vs[KT][HD];
    __shared__ float Rs[QT][NREL];
    __shared__ float S[QT][KT];
    __shared__ float mrun[QT], drun[QT], scl[QT], sinkq[QT];
    __shared__ int posq[QT];
    for (int q = 0; q < nq; ++q) Qs[q][tid] = Qc[(size_t) (tq0 + q) * NH * HD + h * HD + tid];
    if (tid < nq * NREL) Rs[tid / NREL][tid % NREL] = Rc[(size_t) (tq0 + tid / NREL) * NH * NREL + h * NREL + tid % NREL];
    if (tid < QT) {
        const int q = tid;
        posq[q] = q < nq ? pos_c[tq0 + q] : -1;
        sinkq[q] = q < nq ? sinks[(size_t) (tq0 + q) * NH + h] : 0.0f;
        mrun[q] = 0.0f;   // zero sink: max 0, denominator 1
        drun[q] = 1.0f;
    }
    float o[QT];
#pragma unroll
    for (int q = 0; q < QT; ++q) o[q] = 0.0f;
    __syncthreads();
    const int pmin = posq[0], pmax = posq[nq - 1];
    const int jlo = (window > 0 && pmin - window + 1 > 0) ? pmin - window + 1 : 0, jhi = pmax;
    const float inv_sqrt_d = 0.08838834764831845f;
    for (int j0 = jlo; j0 <= jhi; j0 += KT) {
        const int nk = min(KT, jhi - j0 + 1);
        for (int kk = 0; kk < nk; ++kk) {
            const int row = kv_phys(bt, j0 + kk, ring);
            Ks[kk][tid] = __half2float(Kc[((size_t) row * NKV + kvh) * HD + tid]);
            Vs[kk][tid] = __half2float(Vc[((size_t) row * NKV + kvh) * HD + tid]);
        }
        __syncthreads();
        for (int p = tid; p < QT * KT; p += 128) {
            const int q = p / KT, kk = p % KT;
            float s = -INFINITY;
            if (q < nq && kk < nk) {
                const int j = j0 + kk, pq = posq[q], d = pq - j;
                const bool valid = j <= pq && (window <= 0 || j > pq - window);
                if (valid) {
                    float dot = 0.0f;
                    for (int dd = 0; dd < HD; ++dd) dot += Qs[q][dd] * Ks[kk][dd];
                    float rb = 0.0f;
                    if (d >= 0 && d < 1024)
                        for (int k = 0; k < NREL; ++k) rb += relW[d * NREL + k] * Rs[q][k];
                    s = dot * inv_sqrt_d + (rb - sinkq[q]);
                }
            }
            S[q][kk] = s;
        }
        __syncthreads();
        if (tid < nq) {
            const int q = tid;
            float tm = mrun[q];
            for (int kk = 0; kk < nk; ++kk) tm = fmaxf(tm, S[q][kk]);
            const float sc = expf(mrun[q] - tm);
            float dsum = drun[q] * sc;
            for (int kk = 0; kk < nk; ++kk) {
                const float pv = expf(S[q][kk] - tm);
                S[q][kk] = pv;
                dsum += pv;
            }
            mrun[q] = tm;
            drun[q] = dsum;
            scl[q] = sc;
        }
        __syncthreads();
#pragma unroll
        for (int q = 0; q < QT; ++q) {
            if (q < nq) {
                float acc = o[q] * scl[q];
                for (int kk = 0; kk < nk; ++kk) acc += S[q][kk] * Vs[kk][tid];
                o[q] = acc;
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int q = 0; q < QT; ++q) {
        if (q < nq) {
            const float out = o[q] / drun[q];
            const size_t go = (size_t) (tq0 + q) * NH * HD + h * HD + tid;
            O[go] = out;
            gated[go] = out * (1.0f / (1.0f + expf(-G[go])));
        }
    }
}

// ---- tensor-core chunk attention (fp16 Q/K/V/P, fp32 accumulate), query tiles of 32 tokens, key splits.
// Block (h, query tile, split): keys of the tile's causal/SWA range split ASPLIT ways; each block writes its partial
// softmax state (m, d, o) into part[tok][h][split] (same layout as k_attn_split), merged by k_attn_combine_b (which
// also adds the zero sink and gates). Warps: S = Q K^T with warp (mt = w/2, n-tiles 2(w&1), +1); O = P V with warp w
// owning d-tiles 4w..4w+3 for both query tiles. Per-row softmax: 4 threads per row.
__device__ __forceinline__ void mma16816_f16(float * c, const uint32_t * a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(__half lo, __half hi) {
    __half2 h = __halves2half2(lo, hi);
    return *reinterpret_cast<uint32_t *>(&h);
}

constexpr int AQT = 32, AKT = 32, AQS = HD + 8, AKS = HD + 8, ASS = AKT + 4, APS = AKT + 8;
__global__ void __launch_bounds__(128) k_attn_mma(const float * __restrict__ Qc, const __half * __restrict__ Kc,
                                                  const __half * __restrict__ Vc, const float * __restrict__ Rc,
                                                  const float * __restrict__ relW, const float * __restrict__ sinks,
                                                  const int * __restrict__ pos_c, int M, int window,
                                                  float * __restrict__ part, const int * __restrict__ bt, int ring) {
    const int h = blockIdx.x, tq0 = blockIdx.y * AQT, sp = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, kvh = h / 3;
    const int nq = min(AQT, M - tq0);
    __shared__ __align__(16) __half Qs[AQT][AQS];
    __shared__ __align__(16) __half Ks[AKT][AKS];
    __shared__ __align__(16) __half Vs[AKT][AKS];
    __shared__ float Ss[AQT][ASS];
    __shared__ __align__(4) __half Ps[AQT][APS];
    __shared__ float Rs[AQT][NREL];
    __shared__ int posq[AQT];
    __shared__ float sinkq[AQT], m_s[AQT], d_s[AQT], sc_s[AQT];
    // ---- load Q (rows >= nq zero), R, per-row position and sink
    for (int i = tid; i < AQT * HD; i += 128) {
        const int r = i / HD, d = i % HD;
        Qs[r][d] = __float2half(r < nq ? Qc[(size_t) (tq0 + r) * NH * HD + h * HD + d] : 0.0f);
    }
    for (int i = tid; i < AQT * NREL; i += 128) {   // strided: 512 entries, 128 threads
        const int r = i / NREL, k = i % NREL;
        Rs[r][k] = r < nq ? Rc[(size_t) (tq0 + r) * NH * NREL + h * NREL + k] : 0.0f;
    }
    if (tid < AQT) {
        const int r = tid;
        posq[r] = r < nq ? pos_c[tq0 + r] : -1;
        sinkq[r] = r < nq ? sinks[(size_t) (tq0 + r) * NH + h] : 0.0f;
        m_s[r] = -1e30f; d_s[r] = 0.0f; sc_s[r] = 1.0f;
    }
    float o[2][4][4];   // [query tile][d-tile of this warp][c]
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) o[a][b][c] = 0.0f;
    __syncthreads();
    // ---- this block's key range: union of the rows' causal/SWA ranges, split ASPLIT ways
    const int pmin = posq[0], pmax = posq[nq - 1];
    const int jlo = (window > 0 && pmin - window + 1 > 0) ? pmin - window + 1 : 0, jhi = pmax;
    const int nkeys = jhi - jlo + 1;
    const int chunk = (nkeys + ASPLIT - 1) / ASPLIT;
    const int ka = jlo + sp * chunk, kb = min(jhi, ka + chunk - 1);
    const float inv_sqrt_d = 0.08838834764831845f;
    for (int j0 = ka; j0 <= kb; j0 += AKT) {
        const int nk = min(AKT, kb - j0 + 1);
        // ---- K and V tile (uint4 = 8 halves per copy)
        for (int i = tid; i < AKT * (HD / 8); i += 128) {
            const int kk = i / (HD / 8), c8 = i % (HD / 8);
            const uint4 kv = (kk < nk) ? *reinterpret_cast<const uint4 *>(Kc + ((size_t) kv_phys(bt, j0 + kk, ring) * NKV + kvh) * HD + c8 * 8)
                                       : make_uint4(0, 0, 0, 0);
            const uint4 vv = (kk < nk) ? *reinterpret_cast<const uint4 *>(Vc + ((size_t) kv_phys(bt, j0 + kk, ring) * NKV + kvh) * HD + c8 * 8)
                                       : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&Ks[kk][c8 * 8]) = kv;
            *reinterpret_cast<uint4 *>(&Vs[kk][c8 * 8]) = vv;
        }
        __syncthreads();
        // ---- S = Q K^T for this warp's (query tile, two key tiles)
        {
            const int mt = warp >> 1;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int nt = (warp & 1) * 2 + q;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int kk = 0; kk < HD / 16; ++kk) {
                    uint32_t a[4];
                    a[0] = *reinterpret_cast<const uint32_t *>(&Qs[mt * 16 + g][kk * 16 + 2 * t]);
                    a[1] = *reinterpret_cast<const uint32_t *>(&Qs[mt * 16 + g + 8][kk * 16 + 2 * t]);
                    a[2] = *reinterpret_cast<const uint32_t *>(&Qs[mt * 16 + g][kk * 16 + 8 + 2 * t]);
                    a[3] = *reinterpret_cast<const uint32_t *>(&Qs[mt * 16 + g + 8][kk * 16 + 8 + 2 * t]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&Ks[nt * 8 + g][kk * 16 + 2 * t]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&Ks[nt * 8 + g][kk * 16 + 8 + 2 * t]);
                    mma16816_f16(acc, a, b0, b1);
                }
                // scores of (row, key) pairs held by this lane
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int row = mt * 16 + g + (c >> 1) * 8;
                    const int key = nt * 8 + 2 * t + (c & 1);
                    float s = -INFINITY;
                    if (row < nq && key < nk) {
                        const int j = j0 + key, pq = posq[row], d = pq - j;
                        const bool valid = j <= pq && (window <= 0 || j > pq - window);
                        if (valid) {
                            float rb = 0.0f;
                            if (d >= 0 && d < 1024)
                                for (int k = 0; k < NREL; ++k) rb += relW[d * NREL + k] * Rs[row][k];
                            s = acc[c] * inv_sqrt_d + (rb - sinkq[row]);
                        }
                    }
                    Ss[row][key] = s;
                }
            }
        }
        __syncthreads();
        // ---- online softmax: 4 threads per row (8 keys each)
        if (tid < AQT * 4) {
            const int row = tid >> 2, part4 = tid & 3;
            float tmax = -1e30f;
#pragma unroll
            for (int k = 0; k < 8; ++k) tmax = fmaxf(tmax, Ss[row][part4 * 8 + k]);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float mold = m_s[row];
            const float mnew = fmaxf(mold, tmax);
            const float sc = expf(mold - mnew);
            float psum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float pv = expf(Ss[row][part4 * 8 + k] - mnew);
                psum += pv;
                Ps[row][part4 * 8 + k] = __float2half(pv);
            }
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            if (part4 == 0) {
                d_s[row] = d_s[row] * sc + psum;
                m_s[row] = mnew;
                sc_s[row] = sc;
            }
        }
        __syncthreads();
        // ---- O = O * scale + P V, warp owns d-tiles 4*warp .. 4*warp+3 for both query tiles
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            const int r0 = a * 16 + g, r1 = r0 + 8;
            const float s0 = sc_s[r0], s1 = sc_s[r1];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                o[a][b][0] *= s0; o[a][b][1] *= s0; o[a][b][2] *= s1; o[a][b][3] *= s1;
            }
#pragma unroll
            for (int kk = 0; kk < AKT / 16; ++kk) {
                uint32_t pa[4];
                pa[0] = *reinterpret_cast<const uint32_t *>(&Ps[r0][kk * 16 + 2 * t]);
                pa[1] = *reinterpret_cast<const uint32_t *>(&Ps[r1][kk * 16 + 2 * t]);
                pa[2] = *reinterpret_cast<const uint32_t *>(&Ps[r0][kk * 16 + 8 + 2 * t]);
                pa[3] = *reinterpret_cast<const uint32_t *>(&Ps[r1][kk * 16 + 8 + 2 * t]);
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int dcol = (warp * 4 + b) * 8 + g;
                    const uint32_t b0 = pack_h2(Vs[kk * 16 + 2 * t][dcol], Vs[kk * 16 + 2 * t + 1][dcol]);
                    const uint32_t b1 = pack_h2(Vs[kk * 16 + 8 + 2 * t][dcol], Vs[kk * 16 + 8 + 2 * t + 1][dcol]);
                    mma16816_f16(o[a][b], pa, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    // ---- write the partial state of every row this block owns
#pragma unroll
    for (int a = 0; a < 2; ++a) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int row = a * 16 + g + (c >> 1) * 8;
            if (row >= nq) continue;
            float * dst = part + ((size_t) (tq0 + row) * NH * ASPLIT + (size_t) h * ASPLIT + sp) * 130;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int dim = (warp * 4 + b) * 8 + 2 * t + (c & 1);
                dst[2 + dim] = o[a][b][c];
            }
        }
    }
    if (tid < AQT && tid < nq) {
        float * dst = part + ((size_t) (tq0 + tid) * NH * ASPLIT + (size_t) h * ASPLIT + sp) * 130;
        dst[0] = m_s[tid];
        dst[1] = d_s[tid];
    }
}

// ---- Phase 1: chunk-size-invariant attention (absolute key splits of ASPW keys)
constexpr int ASPW = 256, ASPNMAX = 256;   // ASPNMAX * ASPW >= MAXT
__global__ void __launch_bounds__(128) k_attn_mma2(const float * __restrict__ Qc, const __half * __restrict__ Kc,
                                                  const __half * __restrict__ Vc, const float * __restrict__ Rc,
                                                  const float * __restrict__ relW, const float * __restrict__ sinks,
                                                  const int * __restrict__ pos_c, int M, int window,
                                                  float * __restrict__ part, const int * __restrict__ bt, int ring) {
    const int h = blockIdx.x, tq0 = blockIdx.y * AQT, sp = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3, kvh = h / 3;
    const int nq = min(AQT, M - tq0);
    // split beyond every position of this tile: nothing to compute (uniform over the block, no barrier skipped)
    if (sp * ASPW > pos_c[tq0 + nq - 1]) return;
    __shared__ __align__(16) __half Qs[AQT][AQS];
    __shared__ __align__(16) __half Ks[AKT][AKS];
    __shared__ __align__(16) __half Vs[AKT][AKS];
    __shared__ float Ss[AQT][ASS];
    __shared__ __align__(4) __half Ps[AQT][APS];
    __shared__ float Rs[AQT][NREL];
    __shared__ int posq[AQT];
    __shared__ float sinkq[AQT], m_s[AQT], d_s[AQT], sc_s[AQT];
    // ---- load Q (rows >= nq zero), R, per-row position and sink
    for (int i = tid; i < AQT * HD; i += 128) {
        const int r = i / HD, d = i % HD;
        Qs[r][d] = __float2half(r < nq ? Qc[(size_t) (tq0 + r) * NH * HD + h * HD + d] : 0.0f);
    }
    for (int i = tid; i < AQT * NREL; i += 128) {   // strided: 512 entries, 128 threads
        const int r = i / NREL, k = i % NREL;
        Rs[r][k] = r < nq ? Rc[(size_t) (tq0 + r) * NH * NREL + h * NREL + k] : 0.0f;
    }
    if (tid < AQT) {
        const int r = tid;
        posq[r] = r < nq ? pos_c[tq0 + r] : -1;
        sinkq[r] = r < nq ? sinks[(size_t) (tq0 + r) * NH + h] : 0.0f;
        m_s[r] = -1e30f; d_s[r] = 0.0f; sc_s[r] = 1.0f;
    }
    float o[2][4][4];   // [query tile][d-tile of this warp][c]
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 4; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) o[a][b][c] = 0.0f;
    __syncthreads();
    // ---- this block's key range: union of the rows' causal/SWA ranges, split ASPLIT ways
    const int pmin = posq[0], pmax = posq[nq - 1];
    const int jlo = (window > 0 && pmin - window + 1 > 0) ? pmin - window + 1 : 0, jhi = pmax;
    // absolute key splits: split sp covers keys [sp*ASPW, sp*ASPW + ASPW), tiles aligned to multiples of AKT.
    // The partial of a query and split does not depend on the chunk it was computed in.
    const int jlo_al = (jlo / AKT) * AKT;
    const int ka = max(sp * ASPW, jlo_al), kb = min(jhi, sp * ASPW + ASPW - 1);
    const float inv_sqrt_d = 0.08838834764831845f;
    for (int j0 = ka; j0 <= kb; j0 += AKT) {
        const int nk = min(AKT, kb - j0 + 1);
        // ---- K and V tile (uint4 = 8 halves per copy)
        for (int i = tid; i < AKT * (HD / 8); i += 128) {
            const int kk = i / (HD / 8), c8 = i % (HD / 8);
            const uint4 kv = (kk < nk) ? *reinterpret_cast<const uint4 *>(Kc + ((size_t) kv_phys(bt, j0 + kk, ring) * NKV + kvh) * HD + c8 * 8)
                                       : make_uint4(0, 0, 0, 0);
            const uint4 vv = (kk < nk) ? *reinterpret_cast<const uint4 *>(Vc + ((size_t) kv_phys(bt, j0 + kk, ring) * NKV + kvh) * HD + c8 * 8)
                                       : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&Ks[kk][c8 * 8]) = kv;
            *reinterpret_cast<uint4 *>(&Vs[kk][c8 * 8]) = vv;
        }
        __syncthreads();
        // ---- S = Q K^T for this warp's (query tile, two key tiles)
        {
            const int mt = warp >> 1;
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int nt = (warp & 1) * 2 + q;
                float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int kk = 0; kk < HD / 16; ++kk) {
                    uint32_t a[4];
                    a[0] = *reinterpret_cast<const uint32_t *>(&Qs[mt * 16 + g][kk * 16 + 2 * t]);
                    a[1] = *reinterpret_cast<const uint32_t *>(&Qs[mt * 16 + g + 8][kk * 16 + 2 * t]);
                    a[2] = *reinterpret_cast<const uint32_t *>(&Qs[mt * 16 + g][kk * 16 + 8 + 2 * t]);
                    a[3] = *reinterpret_cast<const uint32_t *>(&Qs[mt * 16 + g + 8][kk * 16 + 8 + 2 * t]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t *>(&Ks[nt * 8 + g][kk * 16 + 2 * t]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t *>(&Ks[nt * 8 + g][kk * 16 + 8 + 2 * t]);
                    mma16816_f16(acc, a, b0, b1);
                }
                // scores of (row, key) pairs held by this lane
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int row = mt * 16 + g + (c >> 1) * 8;
                    const int key = nt * 8 + 2 * t + (c & 1);
                    float s = -INFINITY;
                    if (row < nq && key < nk) {
                        const int j = j0 + key, pq = posq[row], d = pq - j;
                        const bool valid = j <= pq && (window <= 0 || j > pq - window);
                        if (valid) {
                            float rb = 0.0f;
                            if (d >= 0 && d < 1024)
                                for (int k = 0; k < NREL; ++k) rb += relW[d * NREL + k] * Rs[row][k];
                            s = acc[c] * inv_sqrt_d + (rb - sinkq[row]);
                        }
                    }
                    Ss[row][key] = s;
                }
            }
        }
        __syncthreads();
        // ---- online softmax: 4 threads per row (8 keys each)
        if (tid < AQT * 4) {
            const int row = tid >> 2, part4 = tid & 3;
            float tmax = -1e30f;
#pragma unroll
            for (int k = 0; k < 8; ++k) tmax = fmaxf(tmax, Ss[row][part4 * 8 + k]);
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
            tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
            const float mold = m_s[row];
            const float mnew = fmaxf(mold, tmax);
            const float sc = expf(mold - mnew);
            float psum = 0.0f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float pv = expf(Ss[row][part4 * 8 + k] - mnew);
                psum += pv;
                Ps[row][part4 * 8 + k] = __float2half(pv);
            }
            psum += __shfl_xor_sync(0xffffffffu, psum, 1);
            psum += __shfl_xor_sync(0xffffffffu, psum, 2);
            if (part4 == 0) {
                d_s[row] = d_s[row] * sc + psum;
                m_s[row] = mnew;
                sc_s[row] = sc;
            }
        }
        __syncthreads();
        // ---- O = O * scale + P V, warp owns d-tiles 4*warp .. 4*warp+3 for both query tiles
#pragma unroll
        for (int a = 0; a < 2; ++a) {
            const int r0 = a * 16 + g, r1 = r0 + 8;
            const float s0 = sc_s[r0], s1 = sc_s[r1];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                o[a][b][0] *= s0; o[a][b][1] *= s0; o[a][b][2] *= s1; o[a][b][3] *= s1;
            }
#pragma unroll
            for (int kk = 0; kk < AKT / 16; ++kk) {
                uint32_t pa[4];
                pa[0] = *reinterpret_cast<const uint32_t *>(&Ps[r0][kk * 16 + 2 * t]);
                pa[1] = *reinterpret_cast<const uint32_t *>(&Ps[r1][kk * 16 + 2 * t]);
                pa[2] = *reinterpret_cast<const uint32_t *>(&Ps[r0][kk * 16 + 8 + 2 * t]);
                pa[3] = *reinterpret_cast<const uint32_t *>(&Ps[r1][kk * 16 + 8 + 2 * t]);
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const int dcol = (warp * 4 + b) * 8 + g;
                    const uint32_t b0 = pack_h2(Vs[kk * 16 + 2 * t][dcol], Vs[kk * 16 + 2 * t + 1][dcol]);
                    const uint32_t b1 = pack_h2(Vs[kk * 16 + 8 + 2 * t][dcol], Vs[kk * 16 + 8 + 2 * t + 1][dcol]);
                    mma16816_f16(o[a][b], pa, b0, b1);
                }
            }
        }
        __syncthreads();
    }
    // ---- write the partial state of every row this block owns
#pragma unroll
    for (int a = 0; a < 2; ++a) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int row = a * 16 + g + (c >> 1) * 8;
            if (row >= nq) continue;
            float * dst = part + (((size_t) (tq0 + row) * NH + h) * ASPNMAX + sp) * 130;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int dim = (warp * 4 + b) * 8 + 2 * t + (c & 1);
                dst[2 + dim] = o[a][b][c];
            }
        }
    }
    if (tid < AQT && tid < nq) {
        float * dst = part + (((size_t) (tq0 + tid) * NH + h) * ASPNMAX + sp) * 130;
        dst[0] = m_s[tid];
        dst[1] = d_s[tid];
    }
}

// Merge the absolute key splits of each query in a fixed order (split 0, 1, ...), starting from the zero sink.
// nsplit depends only on the query's position, so a token gives the same result in any chunk.
__global__ void k_attn_combine_v(const float * __restrict__ part, float * __restrict__ O, const float * __restrict__ G,
                                 float * __restrict__ gated, const int * __restrict__ pos_c) {
    const int h = blockIdx.x, tok = blockIdx.y, dim = threadIdx.x;
    const int n = pos_c[tok] / ASPW + 1;
    const float * pt = part + ((size_t) tok * NH + h) * ASPNMAX * 130;
    float M = 0.0f;
    for (int sp = 0; sp < n; ++sp) M = fmaxf(M, pt[sp * 130]);
    float D = expf(-M), o = 0.0f;
    for (int sp = 0; sp < n; ++sp) {
        const float w = expf(pt[sp * 130] - M);
        D += w * pt[sp * 130 + 1];
        o += w * pt[sp * 130 + 2 + dim];
    }
    const size_t go = (size_t) tok * NH * HD + h * HD + dim;
    O[go] = o / D;
    if (G) gated[go] = (o / D) * (1.0f / (1.0f + expf(-G[go])));
}

// ---- decode attention for one token, one block per KV head (GQA: the 3 query heads that share it read K/V once).
// Grid (NKV, ASPLIT), block 256 (8 warps). Warp w handles keys w, w+8, ... of the block's split; lane owns 4 dims
// (8 bytes of each fp16 K/V row). Relative bias is tabulated per head in shared memory (rb(d) - sink). Writes the
// same partial states as k_attn_split (m, d, o) for the 3 heads; k_attn_combine merges them.
__global__ void __launch_bounds__(512) k_attn_dec_gqa(const float * __restrict__ Q, const __half * __restrict__ Kc,
                                                      const __half * __restrict__ Vc, const float * __restrict__ R,
                                                      const float * __restrict__ relW, const float * __restrict__ sinks,
                                                      const int * __restrict__ pos_p, int window, float * __restrict__ part,
                                                      const int * __restrict__ bt) {
    constexpr int NW = 16;   // warps per block; 4 keys per warp step, loads of the 4 keys issued together
    const int kvh = blockIdx.x, sp = blockIdx.y, hb = kvh * 3;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int pos = *pos_p;
    const int ring = window > 0 ? SWA_RING : 0;
    __shared__ float bias[3][1024];
    __shared__ float4 qv[3][32];
    __shared__ float wm[NW][3], wd[NW][3];
    __shared__ float wo[NW][3][HD];
    // the block's keys are [a, b] (computed below); their distances d = pos - j lie in [dlo, dhi] and only d < 1024
    // has a bias row. Tabulate just that range: bias[hh][d - dlo].
    const int nk0 = (window > 0 && pos - window + 1 > 0) ? (pos - (pos - window + 1) + 1) : pos + 1;
    const int j00 = (window > 0 && pos - window + 1 > 0) ? pos - window + 1 : 0;
    const int chunk0 = (nk0 + ASPLIT - 1) / ASPLIT;
    const int a0 = j00 + sp * chunk0, b0 = min(pos, a0 + chunk0 - 1);
    const int dlo = max(0, pos - b0), dhi = min(1023, pos - a0);
    const int width = dhi - dlo + 1;
    for (int i = tid; i < 3 * width; i += 512) {
        const int hh = i / width, d = dlo + i % width;
        float rb = 0.0f;
        for (int k = 0; k < NREL; ++k) rb += relW[d * NREL + k] * R[(hb + hh) * NREL + k];
        bias[hh][d - dlo] = rb - sinks[hb + hh];
    }
    if (tid < 3 * 32) {
        const int hh = tid / 32, l = tid % 32;
        qv[hh][l] = reinterpret_cast<const float4 *>(Q + (hb + hh) * HD)[l];
    }
    __syncthreads();
    const int j0 = (window > 0 && pos - window + 1 > 0) ? pos - window + 1 : 0;
    const int nk = pos - j0 + 1;
    const int chunk = (nk + ASPLIT - 1) / ASPLIT;
    const int a = j0 + sp * chunk, b = min(pos, a + chunk - 1);
    const float inv_sqrt_d = 0.08838834764831845f;
    float m[3] = {-1e30f, -1e30f, -1e30f}, dn[3] = {0.0f, 0.0f, 0.0f};
    float o[3][4];
#pragma unroll
    for (int hh = 0; hh < 3; ++hh)
#pragma unroll
        for (int c = 0; c < 4; ++c) o[hh][c] = 0.0f;
    float4 q[3];
#pragma unroll
    for (int hh = 0; hh < 3; ++hh) q[hh] = qv[hh][lane];
    for (int kb = a + 4 * warp; kb <= b; kb += 4 * NW) {
        float4 kf[4];
        float vf[4][4];
        bool ok[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int j = kb + u;
            ok[u] = j <= b;
            const size_t krow = ((size_t) kv_phys(bt, ok[u] ? j : kb, ring) * NKV + kvh) * HD;
            const __half2 * kp = reinterpret_cast<const __half2 *>(Kc + krow) + 2 * lane;
            const __half2 * vp = reinterpret_cast<const __half2 *>(Vc + krow) + 2 * lane;
            const float2 k01 = __half22float2(kp[0]), k23 = __half22float2(kp[1]);
            const float2 v01 = __half22float2(vp[0]), v23 = __half22float2(vp[1]);
            kf[u] = make_float4(k01.x, k01.y, k23.x, k23.y);
            vf[u][0] = v01.x; vf[u][1] = v01.y; vf[u][2] = v23.x; vf[u][3] = v23.y;
        }
        float dot[4][3];
#pragma unroll
        for (int u = 0; u < 4; ++u)
#pragma unroll
            for (int hh = 0; hh < 3; ++hh) {
                float x = q[hh].x * kf[u].x + q[hh].y * kf[u].y + q[hh].z * kf[u].z + q[hh].w * kf[u].w;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off);
                dot[u][hh] = x;
            }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (!ok[u]) continue;
            const int j = kb + u, d = pos - j;
            const bool valid = (window <= 0 || j > pos - window);
#pragma unroll
            for (int hh = 0; hh < 3; ++hh) {
                if (!valid) continue;
                const float bb = (d < 1024) ? bias[hh][d - dlo] : -sinks[hb + hh];
                const float s = dot[u][hh] * inv_sqrt_d + bb;
                const float mn = fmaxf(m[hh], s);
                const float scl = expf(m[hh] - mn), p = expf(s - mn);
                dn[hh] = dn[hh] * scl + p;
#pragma unroll
                for (int c = 0; c < 4; ++c) o[hh][c] = o[hh][c] * scl + p * vf[u][c];
                m[hh] = mn;
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int hh = 0; hh < 3; ++hh) { wm[warp][hh] = m[hh]; wd[warp][hh] = dn[hh]; }
    }
#pragma unroll
    for (int hh = 0; hh < 3; ++hh)
#pragma unroll
        for (int c = 0; c < 4; ++c) wo[warp][hh][lane * 4 + c] = o[hh][c];
    __syncthreads();
    for (int idx = tid; idx < 3 * HD; idx += 512) {   // 384 (head, dim) outputs
        const int hh = idx / HD, dim = idx % HD;
        float M = -1e30f;
        for (int w = 0; w < NW; ++w) M = fmaxf(M, wm[w][hh]);
        float D = 0.0f, O = 0.0f;
        for (int w = 0; w < NW; ++w) {
            const float sc = expf(wm[w][hh] - M);
            D += sc * wd[w][hh];
            O += sc * wo[w][hh][dim];
        }
        float * dst = part + ((size_t) (hb + hh) * ASPLIT + sp) * 130;
        if (dim == 0) { dst[0] = M; dst[1] = D; }
        dst[2 + dim] = O;
    }
}

// Loop control, first half in one launch: r[row] = W[row] . [rms(cur); rms(msg)] (grid 64, block 256). Each block
// normalizes both inputs itself (2 x E values, L2-resident), so no separate RMS launch is needed.
__global__ void __launch_bounds__(256) k_ctrl_rms_gemv(const float * __restrict__ cur, const float * __restrict__ msg,
                                                       const float * __restrict__ W, float * __restrict__ r64, int E, float eps) {
    __shared__ float red[2][8];
    const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float ssc = 0.0f, ssm = 0.0f;
    for (int i = tid; i < E; i += 256) { ssc += cur[i] * cur[i]; ssm += msg[i] * msg[i]; }
    for (int off = 16; off > 0; off >>= 1) {
        ssc += __shfl_xor_sync(0xffffffffu, ssc, off);
        ssm += __shfl_xor_sync(0xffffffffu, ssm, off);
    }
    if (lane == 0) { red[0][warp] = ssc; red[1][warp] = ssm; }
    __syncthreads();
    float tc = (tid < 8) ? red[0][tid] : 0.0f, tm = (tid < 8) ? red[1][tid] : 0.0f;
    if (warp == 0) {
        for (int off = 4; off > 0; off >>= 1) {
            tc += __shfl_xor_sync(0xffffffffu, tc, off);
            tm += __shfl_xor_sync(0xffffffffu, tm, off);
        }
        if (lane == 0) { red[0][0] = tc; red[1][0] = tm; }
    }
    __syncthreads();
    const float invc = rsqrtf(red[0][0] / E + eps), invm = rsqrtf(red[1][0] / E + eps);
    const float * wr = W + (size_t) row * 2 * E;
    float acc = 0.0f;
    for (int k = tid; k < E; k += 256) acc += wr[k] * (cur[k] * invc) + wr[E + k] * (msg[k] * invm);
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    __syncthreads();
    if (lane == 0) red[0][warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float t = 0.0f;
        for (int w = 0; w < 8; ++w) t += red[0][w];
        r64[row] = t;
    }
}
