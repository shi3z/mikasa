// Inkling 2 Mini, full 48-application graph on the GPU (sm_86). Sequential decode, one token per step.
// usage: inkling_model <model.gguf> <outdir> [--tokens a,b,...] [--reps N] [--graph]
// Writes l_out-<il>.bin ([T][E]) and logits.bin ([T][200058]) to outdir.
#include "gguf.hpp"
#include "kernels_common.cuh"
#include "photon_dec.cuh"
static const bool g_photon = std::getenv("MIKASA_PHOTON") != nullptr;   // compressed older KV of the full layers (per-token decode path)
#include "maya_exp.cuh"
#include "q8_multi.cuh"
#include "q8_imma2.cuh"

#include <cuda_runtime.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <string>
#include <algorithm>
#include <vector>
#include <fstream>
#include <sys/stat.h>

#define CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

constexpr int E = 2304, NH = 24, NKV = 8, HD = 128, NREL = 16, NSWA = 1024, NEXP = 128, NUSED = 8, FFN = 1152;
constexpr int NAPP = 48, NPHYS = 24, CORE_START = 6, CORE_END = 18, NPASS = 3, BLOCK = 6;
static float * proj_splitk_buf();   // [6][PCH][NH*HD] fp32 partials, allocated at start-up (not during graph capture)
constexpr int PCH = 256;        // tokens per chunk (the expert weights are read once per chunk: more tokens, less traffic per token)
constexpr int MAXT = 65536;          // positions per KV cache of a full-attention layer (attention streams over tiles)
static const int g_ctxmax = g_photon ? 262144 : MAXT;   // positions: photon mode keeps only a ring per full layer plus summaries
constexpr int NVOCAB = 200058, NVOCAB_PAD = 201024, MAXSTATES = 24;
#include "phaseb_batched.cuh"
#include "q8_dp.cuh"
constexpr float QK_CLIP = 22.627416610717773f, REL_CLIP = 8.0f, RMS_EPS = 1e-6f;
constexpr float SITU_BETA = 4.0f, SITU_LB = 25.0f, W_SCALE = 8.0f, SOFTCAP = 30.0f;
constexpr float LOG_ALPHA = 0.10000000149011612f, LOG_FLOOR = 8192.0f;

// ------------------------------------------------------------ host utils ----

struct Model {
    gguf::File f;
    const gguf::Tensor * find(const std::string & name) {
        for (const auto & t : f.tensors) if (t.name == name) return &t;
        std::fprintf(stderr, "missing tensor %s\n", name.c_str());
        std::exit(1);
    }
    bool has(const std::string & name) {
        for (const auto & t : f.tensors) if (t.name == name) return true;
        return false;
    }
    const uint8_t * ptr(const gguf::Tensor * t) { return f.base + f.data_start + t->offset; }
};

static void repack_q8_soa(const uint8_t * src, int K, int N, std::vector<int8_t> & qs, std::vector<uint16_t> & sc) {
    const int nb = K / 32;
    qs.resize((size_t) N * K);
    sc.resize((size_t) N * nb);
    for (int n = 0; n < N; ++n)
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = src + ((size_t) n * nb + b) * 34;
            std::memcpy(&sc[(size_t) n * nb + b], blk, 2);
            std::memcpy(&qs[(size_t) n * K + b * 32], blk + 2, 32);
        }
}

static void repack_nv_soa(const uint8_t * src, int K, int N, uint8_t * qs, uint8_t * sc) {
    const int nb = K / 64;
    for (int n = 0; n < N; ++n)
        for (int b = 0; b < nb; ++b) {
            const uint8_t * blk = src + ((size_t) n * nb + b) * 36;
            std::memcpy(sc + (size_t) n * (K / 16) + b * 4, blk, 4);
            std::memcpy(qs + (size_t) n * (K / 2) + b * 32, blk + 4, 32);
        }
}

template <typename T>
static T * upload(const void * host, size_t count) {
    T * d = nullptr;
    CHECK(cudaMalloc(&d, count * sizeof(T)));
    CHECK(cudaMemcpy(d, host, count * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

static float * f32_or_null(Model & m, const std::string & name, size_t count) {
    if (!m.has(name)) return nullptr;
    const gguf::Tensor * t = m.find(name);
    return upload<float>(m.ptr(t), count);
}

static float * f32(Model & m, const std::string & name, size_t count) {
    float * p = f32_or_null(m, name, count);
    if (!p) { std::fprintf(stderr, "missing %s\n", name.c_str()); std::exit(1); }
    return p;
}

struct Q8W { int8_t * qs = nullptr; __half * sc = nullptr; int K = 0, N = 0; };

static Q8W load_q8(Model & m, const std::string & name, int K, int N) {
    const gguf::Tensor * t = m.find(name);
    std::vector<int8_t> qs;
    std::vector<uint16_t> sc;
    repack_q8_soa(m.ptr(t), K, N, qs, sc);
    Q8W w;
    w.qs = upload<int8_t>(qs.data(), qs.size());
    w.sc = upload<__half>(sc.data(), sc.size());
    w.K = K;
    w.N = N;
    return w;
}

static uint16_t * raw_bf16(Model & m, const std::string & name, size_t count) {
    const gguf::Tensor * t = m.find(name);
    return upload<uint16_t>(m.ptr(t), count);
}

// --------------------------------------------------------- physical layers ----

struct Phys {
    Q8W wq, wk, wv, wrel, wgate, wo;
    float *attn_norm = nullptr, *q_inp = nullptr, *k_inp = nullptr, *v_inp = nullptr;
    float *attn_res_query = nullptr;   // [nq][E], nq = 3 for full layers, 1 for SWA layers
    float *q_clip, *rel_clip, *rel_bias, *kconv, *vconv, *post_conv, *ffn_post_conv;
    uint16_t *kconv_proj = nullptr, *vconv_proj = nullptr, *sink_w;
    float *ffn_norm, *ffn_res_query, *router_w, *exp_bias, *gu_scale = nullptr, *dn_scale = nullptr;
    uint8_t *gu_qs = nullptr, *gu_sc = nullptr, *dn_qs = nullptr, *dn_sc = nullptr;   // NVFP4 experts
#ifdef MIKASA_EXP_MMA
    uint8_t *gu_raw = nullptr, *dn_raw = nullptr;   // raw GGUF NVFP4 expert blocks (36 B per 64 values)
#endif
    int8_t *gu_q8 = nullptr, *dn_q8 = nullptr;                                         // Q8_0 experts
    __half *gu_q8s = nullptr, *dn_q8s = nullptr;
    bool exp_q8 = false;
    float *loop_down[4] = {nullptr, nullptr, nullptr, nullptr};
    float *loop_gain[4] = {nullptr, nullptr, nullptr, nullptr};
    float *loop_forget[4] = {nullptr, nullptr, nullptr, nullptr};
};

// application index -> physical layer (hparams.loop_layer)
static int loop_layer(int il) {
    const int n_core = CORE_END - CORE_START;
    if (il < CORE_START) return il;
    if (il < CORE_START + NPASS * n_core) return CORE_START + (il - CORE_START) % n_core;
    return il - (NPASS - 1) * n_core;
}

static bool app_is_swa(int il) { return (il % 6) != 5; }   // GGUF sliding_window_pattern

static void load_phys(Model & m, int ip, Phys & P) {
    const std::string p = "blk." + std::to_string(ip) + ".";
    P.wq = load_q8(m, p + "attn_q.weight", E, NH * HD);
    P.wk = load_q8(m, p + "attn_k.weight", E, NKV * HD);
    P.wv = load_q8(m, p + "attn_v.weight", E, NKV * HD);
    P.wrel = load_q8(m, p + "attn_rel.weight", E, NH * NREL);
    P.wgate = load_q8(m, p + "attn_gate.weight", E, NH * HD);
    P.wo = load_q8(m, p + "attn_output.weight", NH * HD, E);
    P.attn_norm = f32_or_null(m, p + "attn_norm.weight", E);
    P.q_inp = f32_or_null(m, p + "attn_q_inp_norm.weight", E);
    P.k_inp = f32_or_null(m, p + "attn_k_inp_norm.weight", E);
    P.v_inp = f32_or_null(m, p + "attn_v_inp_norm.weight", E);
    if (ip > 0) {
        const bool full = (ip % 6) == 5;
        P.attn_res_query = f32(m, p + "attn_res_query.weight", (full ? 3 : 1) * E);
    }
    P.q_clip = f32(m, p + "attn_q_clip.weight", NH * HD);
    P.rel_clip = f32(m, p + "attn_rel_clip.weight", NH * NREL);
    P.rel_bias = f32(m, p + "attn_rel_bias.weight", NSWA * NREL);
    P.kconv = f32(m, p + "attn_k_conv.weight", NKV * HD * 4);
    P.vconv = f32(m, p + "attn_v_conv.weight", NKV * HD * 4);
    P.post_conv = f32(m, p + "attn_post_conv.weight", E * 4);
    P.ffn_post_conv = f32(m, p + "ffn_post_conv.weight", E * 4);
    if ((ip % 6) == 5) {  // full attention: BF16 dynamic tap projections [E][32]
        P.kconv_proj = raw_bf16(m, p + "attn_k_conv_proj.weight", (size_t) E * 32);
        P.vconv_proj = raw_bf16(m, p + "attn_v_conv_proj.weight", (size_t) E * 32);
    }
    P.sink_w = raw_bf16(m, p + "attn_sink_proj.weight", (size_t) E * NH);
    P.ffn_norm = f32(m, p + "ffn_norm.weight", E);
    P.ffn_res_query = f32(m, p + "ffn_res_query.weight", E);
    P.router_w = f32(m, p + "ffn_gate_inp.weight", NEXP * E);
    P.exp_bias = f32(m, p + "exp_probs_b.bias", NEXP);
    P.gu_scale = f32_or_null(m, p + "ffn_gate_up_exps.scale", NEXP);
    P.dn_scale = f32_or_null(m, p + "ffn_down_exps.scale", NEXP);
    {
        // expert tensors are NVFP4 (type 40) or Q8_0 (type 8), depending on the layer
        const gguf::Tensor * tg = m.find(p + "ffn_gate_up_exps.weight");  // [E][2304][128]
        const gguf::Tensor * td = m.find(p + "ffn_down_exps.weight");     // [1152][2304][128]
        P.exp_q8 = (tg->type == 8);
        if (P.exp_q8) {
            std::vector<int8_t> qs((size_t) NEXP * 2304 * E);
            std::vector<uint16_t> sc((size_t) NEXP * 2304 * (E / 32));
            std::vector<int8_t> qd((size_t) NEXP * 2304 * FFN);
            std::vector<uint16_t> sd((size_t) NEXP * 2304 * (FFN / 32));
            const size_t pg = (size_t) 2304 * (E / 32) * 34, pd = (size_t) 2304 * (FFN / 32) * 34;
            for (int e = 0; e < NEXP; ++e) {
                std::vector<int8_t> q1; std::vector<uint16_t> s1;
                repack_q8_soa(m.ptr(tg) + e * pg, E, 2304, q1, s1);
                std::copy(q1.begin(), q1.end(), qs.begin() + (size_t) e * 2304 * E);
                std::copy(s1.begin(), s1.end(), sc.begin() + (size_t) e * 2304 * (E / 32));
                repack_q8_soa(m.ptr(td) + e * pd, FFN, 2304, q1, s1);
                std::copy(q1.begin(), q1.end(), qd.begin() + (size_t) e * 2304 * FFN);
                std::copy(s1.begin(), s1.end(), sd.begin() + (size_t) e * 2304 * (FFN / 32));
            }
            P.gu_q8 = upload<int8_t>(qs.data(), qs.size());
            P.gu_q8s = upload<__half>(sc.data(), sc.size());
            P.dn_q8 = upload<int8_t>(qd.data(), qd.size());
            P.dn_q8s = upload<__half>(sd.data(), sd.size());
        } else {
#ifdef MIKASA_EXP_MMA
            P.gu_raw = upload<uint8_t>(m.ptr(tg), (size_t) NEXP * 2304 * (E / 64) * 36);
            P.dn_raw = upload<uint8_t>(m.ptr(td), (size_t) NEXP * 2304 * (FFN / 64) * 36);
#else
            const size_t per = (size_t) 2304 * (E / 64) * 36;
            std::vector<uint8_t> qs((size_t) NEXP * 2304 * (E / 2)), sc((size_t) NEXP * 2304 * (E / 16));
            for (int e = 0; e < NEXP; ++e)
                repack_nv_soa(m.ptr(tg) + e * per, E, 2304, &qs[(size_t) e * 2304 * (E / 2)], &sc[(size_t) e * 2304 * (E / 16)]);
            P.gu_qs = upload<uint8_t>(qs.data(), qs.size());
            P.gu_sc = upload<uint8_t>(sc.data(), sc.size());
            const size_t perd = (size_t) 2304 * (FFN / 64) * 36;
            std::vector<uint8_t> qd((size_t) NEXP * 2304 * (FFN / 2)), sd((size_t) NEXP * 2304 * (FFN / 16));
            for (int e = 0; e < NEXP; ++e)
                repack_nv_soa(m.ptr(td) + e * perd, FFN, 2304, &qd[(size_t) e * 2304 * (FFN / 2)], &sd[(size_t) e * 2304 * (FFN / 16)]);
            P.dn_qs = upload<uint8_t>(qd.data(), qd.size());
            P.dn_sc = upload<uint8_t>(sd.data(), sd.size());
#endif
        }
    }
    if (ip >= CORE_START && ip < CORE_END) {
        const char * names[4] = {"attn", "k", "v", "mlp"};
        for (int k = 0; k < 4; ++k) {
            P.loop_down[k] = f32(m, p + "loop_" + names[k] + "_down.weight", 4608 * 64);
            P.loop_gain[k] = f32(m, p + "loop_" + names[k] + "_gain.weight", 64 * E);
            P.loop_forget[k] = f32(m, p + "loop_" + names[k] + "_forget.weight", 64 * E);
        }
    }
}

// ------------------------------------------------------------- model state ----

struct Engine {
    Phys phys[NPHYS];
    Q8W tok_embd, head;
    float *tok_norm, *output_norm, *output_res_query, *loop_res_query, *loop_kv_res_query;
    // per application state
    __half *kcache[NAPP], *vcache[NAPP];                       // KV cache in fp16 (halves the attention traffic)
    __half *psum_k[NAPP], *psum_v[NAPP];                        // MIKASA_PHOTON: summaries of the full layers (fp16)
    float *pw[NAPP];                                            // MIKASA_PHOTON: compressor weights
    float *kstate[NAPP], *vstate[NAPP], *poststate[NAPP], *ffnstate[NAPP];
    unsigned char *allow = nullptr;   // token mask for the greedy argmax (1 = allowed), NVOCAB_PAD bytes
    float *attn_part = nullptr;   // split-KV attention partials: [NH][ASPLIT][130]
    int8_t *qh = nullptr, *ql = nullptr; float *qs1 = nullptr;   // int8 limbs of the Q8 expert inputs
    int *bt = nullptr;     // block table of the stream: logical KV block -> physical block (device, MAXT/16)
    // scratch
    float *emb, *cur, *inp_sa, *x1, *x2, *tmp2, *hcat, *xw, *Qv, *K0, *V0, *R0, *G, *sinks, *Kconv, *Vconv, *Qc, *Rc,
        *dyn, *O, *gated, *attn_o, *attn_post, *ffn_inp, *mixed, *xf, *logits_router, *gu, *hbuf, *dn, *moe, *ffn_post,
        *lout, *head_in, *ctrl_g, *ctrl_f, *ctrl_out, *msgs, *bank_buf, *prelude_buf, *blocks_buf, *states_buf,
        *nst_buf, *scores_buf, *mix_out_buf, *logits, *inv_buf;
    int *ids;
#ifdef MIKASA_EXP_MMA
    const uint8_t ** ptr_gu, ** ptr_dn;   // per slot expert base pointers (device)
    uint16_t *x16, *h16;                  // fp16 limbs of the gate/up input, fp16 of the down input
#endif
    float *wts;
    // block bookkeeping (device buffers, host counters)
    int nb = 0, prelude_nb = 0, bank_nb = 0;
    float *inbuf, *mixed3, *mixA, *mixK, *r64, *dynk, *dynv, *ones, *head_norm, *xnorm;
    float *bank_last, *prelude_cur, *xs3;
    // msgs slots are ordered [attn-q(0), attn-q(3), k(1), v(2)] in memory so each 2-query mix writes contiguously:
    // msgs_ptr(0) = A0, msgs_ptr(3) = A1 (mixA rows), msgs_ptr(1) = K0, msgs_ptr(2) = K1 (mixK rows).
    float * msgs_ptr(int j) { static const int slot[4] = {0, 2, 3, 1}; return msgs + (size_t) slot[j] * E; }
    int *pos_dev = nullptr, *tok_dev = nullptr;
};

static void alloc_zero_dev(float ** p, size_t n);

static void init_scratch(Engine & g) {
    alloc_zero_dev(&g.inbuf, 3 * E);
    alloc_zero_dev(&g.mixed3, 3 * E);
    alloc_zero_dev(&g.mixA, 2 * E);
    alloc_zero_dev(&g.mixK, 2 * E);
    alloc_zero_dev(&g.r64, 3 * 64);
    alloc_zero_dev(&g.dynk, 32);
    alloc_zero_dev(&g.dynv, 32);
    alloc_zero_dev(&g.head_norm, E);
    alloc_zero_dev(&g.xnorm, E);
    CHECK(cudaMalloc(&g.pos_dev, sizeof(int)));
    CHECK(cudaMalloc(&g.allow, NVOCAB_PAD));
    CHECK(cudaMalloc(&g.attn_part, (size_t) NH * ASPLIT * 130 * sizeof(float)));
    CHECK(cudaMalloc(&g.qh, (size_t) NUSED * E)); CHECK(cudaMalloc(&g.ql, (size_t) NUSED * E));
    CHECK(cudaMalloc(&g.qs1, (size_t) NUSED * (E / 32) * sizeof(float)));
    CHECK(cudaMemset(g.allow, 1, NVOCAB_PAD));
    {   // identity block table: one stream owning blocks 0..MAXT/16-1 of the pool
        std::vector<int> ident(MAXT / 16);
        for (int i = 0; i < (int) ident.size(); ++i) ident[i] = i;
        CHECK(cudaMalloc(&g.bt, ident.size() * sizeof(int)));
        CHECK(cudaMemcpy(g.bt, ident.data(), ident.size() * sizeof(int), cudaMemcpyHostToDevice));
    }
    CHECK(cudaMalloc(&g.tok_dev, sizeof(int)));
    std::vector<float> ones(NEXP, 1.0f);
    g.ones = upload<float>(ones.data(), NEXP);
}

static void alloc_zero_dev(float ** p, size_t n);
static void alloc_zero(float ** p, size_t n) {
    CHECK(cudaMalloc(p, n * sizeof(float)));
    CHECK(cudaMemset(*p, 0, n * sizeof(float)));
}

static void alloc_zero_dev(float ** p, size_t n) {
    CHECK(cudaMalloc(p, n * sizeof(float)));
    CHECK(cudaMemset(*p, 0, n * sizeof(float)));
}

static Engine * build_engine(Model & m) {
    Engine * en = new Engine();
    Engine & g = *en;
    {
        const gguf::Tensor * t = m.find("token_embd.weight");
        const int V = (int) t->ne[1];
        std::vector<int8_t> qs;
        std::vector<uint16_t> sc;
        repack_q8_soa(m.ptr(t), E, V, qs, sc);
        g.tok_embd.qs = upload<int8_t>(qs.data(), qs.size());
        g.tok_embd.sc = upload<__half>(sc.data(), sc.size());
        g.tok_embd.K = E;
        g.tok_embd.N = V;
    }
    g.tok_norm = f32(m, "token_embd_norm.weight", E);
    g.output_norm = f32(m, "output_norm.weight", E);
    g.output_res_query = f32(m, "output_res_query.weight", E);
    g.loop_res_query = f32(m, "loop_res_query.weight", E * 24);
    g.loop_kv_res_query = f32(m, "loop_kv_res_query.weight", E * 24);
    {
        const gguf::Tensor * t = m.find("output.weight");
        std::vector<int8_t> qs;
        std::vector<uint16_t> sc;
        repack_q8_soa(m.ptr(t), E, NVOCAB_PAD, qs, sc);
        g.head.qs = upload<int8_t>(qs.data(), qs.size());
        g.head.sc = upload<__half>(sc.data(), sc.size());
        g.head.K = E;
        g.head.N = NVOCAB_PAD;
    }
    for (int ip = 0; ip < NPHYS; ++ip) load_phys(m, ip, g.phys[ip]);

    for (int il = 0; il < NAPP; ++il) {
        const size_t rows = app_is_swa(il) ? (size_t) SWA_RING : (g_photon ? (size_t) PH_RING : (size_t) MAXT);   // sliding layers: ring of SWA_RING rows
        CHECK(cudaMalloc(&g.kcache[il], rows * NKV * HD * sizeof(__half))); CHECK(cudaMemset(g.kcache[il], 0, rows * NKV * HD * sizeof(__half)));
        CHECK(cudaMalloc(&g.vcache[il], rows * NKV * HD * sizeof(__half))); CHECK(cudaMemset(g.vcache[il], 0, rows * NKV * HD * sizeof(__half)));
        if (g_photon && !app_is_swa(il)) {   // summaries (one per 8-token chunk) and the compressor weights of this layer
            const size_t ns = (size_t) (g_ctxmax / PH_C) * NKV * HD;
            CHECK(cudaMalloc(&g.psum_k[il], ns * sizeof(__half))); CHECK(cudaMalloc(&g.psum_v[il], ns * sizeof(__half)));
            CHECK(cudaMemset(g.psum_k[il], 0, ns * sizeof(__half))); CHECK(cudaMemset(g.psum_v[il], 0, ns * sizeof(__half)));
            const char * dir = std::getenv("MIKASA_PHOTON_DIR");
            char fn[512]; std::snprintf(fn, sizeof fn, "%s/photon_il%d.bin", dir ? dir : ".", il);
            std::vector<float> hw(PH_WSIZE);
            FILE * fw = std::fopen(fn, "rb");
            if (!fw || std::fread(hw.data(), sizeof(float), PH_WSIZE, fw) != (size_t) PH_WSIZE) { std::fprintf(stderr, "missing photon weights %s\n", fn); std::exit(1); }
            std::fclose(fw);
            CHECK(cudaMalloc(&g.pw[il], PH_WSIZE * sizeof(float)));
            CHECK(cudaMemcpy(g.pw[il], hw.data(), PH_WSIZE * sizeof(float), cudaMemcpyHostToDevice));
        }
        alloc_zero(&g.kstate[il], 3 * NKV * HD);
        alloc_zero(&g.vstate[il], 3 * NKV * HD);
        alloc_zero(&g.poststate[il], 3 * E);
        alloc_zero(&g.ffnstate[il], 3 * E);
    }
    alloc_zero(&g.emb, E); alloc_zero(&g.cur, E); alloc_zero(&g.inp_sa, E);
    alloc_zero(&g.x1, E); alloc_zero(&g.x2, E); alloc_zero(&g.tmp2, 2 * E); alloc_zero(&g.hcat, 2 * E);
    alloc_zero(&g.xs3, 3 * E);
    g.xw = g.xs3; g.x1 = g.xs3 + E; g.x2 = g.xs3 + 2 * E;
    alloc_zero(&g.Qv, NH * HD); alloc_zero(&g.K0, NKV * HD); alloc_zero(&g.V0, NKV * HD);
    alloc_zero(&g.R0, NH * NREL); alloc_zero(&g.G, NH * HD); alloc_zero(&g.sinks, NH);
    alloc_zero(&g.Kconv, NKV * HD); alloc_zero(&g.Vconv, NKV * HD); alloc_zero(&g.Qc, NH * HD); alloc_zero(&g.Rc, NH * NREL);
    alloc_zero(&g.dyn, 32); alloc_zero(&g.O, NH * HD); alloc_zero(&g.gated, NH * HD); alloc_zero(&g.attn_o, E);
    alloc_zero(&g.attn_post, E); alloc_zero(&g.ffn_inp, E); alloc_zero(&g.mixed, E); alloc_zero(&g.xf, E);
    alloc_zero(&g.logits_router, NEXP); alloc_zero(&g.gu, NUSED * 2304); alloc_zero(&g.hbuf, NUSED * FFN);
    alloc_zero(&g.dn, NUSED * E); alloc_zero(&g.moe, E); alloc_zero(&g.ffn_post, E); alloc_zero(&g.lout, E);
    alloc_zero(&g.head_in, E); alloc_zero(&g.ctrl_g, E); alloc_zero(&g.ctrl_f, E); alloc_zero(&g.ctrl_out, E);
    alloc_zero(&g.msgs, 4 * E); alloc_zero(&g.bank_buf, MAXSTATES * E); alloc_zero(&g.prelude_buf, MAXSTATES * E);
    alloc_zero(&g.blocks_buf, MAXSTATES * E); alloc_zero(&g.states_buf, (MAXSTATES + 1) * E);
    alloc_zero(&g.nst_buf, (MAXSTATES + 1) * E); alloc_zero(&g.scores_buf, 4 * (MAXSTATES + 1)); alloc_zero(&g.inv_buf, MAXSTATES + 1);
    alloc_zero(&g.mix_out_buf, 3 * E); alloc_zero(&g.logits, NVOCAB_PAD); alloc_zero(&g.bank_last, E);
    alloc_zero(&g.prelude_cur, E);
    CHECK(cudaMalloc(&g.ids, NUSED * sizeof(int)));
#ifdef MIKASA_EXP_MMA
    CHECK(cudaMalloc(&g.ptr_gu, NUSED * sizeof(void *)));
    CHECK(cudaMalloc(&g.ptr_dn, NUSED * sizeof(void *)));
    CHECK(cudaMalloc(&g.x16, 2 * E * sizeof(uint16_t)));
    CHECK(cudaMalloc(&g.h16, 2 * NUSED * FFN * sizeof(uint16_t)));
#endif
    alloc_zero(&g.wts, NUSED);
    init_scratch(g);
    return en;
}

// ----------------------------------------------------------- mix over states ----

// states_buf holds the S states (contiguous [S][E]). out = [nq][E].
// Mix with states given as head rows [0,nhead) plus an optional tail row (no staging copy).
static void mix_states_src(Engine & g, int S, const float * head, int nhead, const float * tail,
                           const float * query, int nq, float * out, cudaStream_t s) {
    k_mix_scores2<<<S, 256, 0, s>>>(head, nhead, tail, query, nq, g.scores_buf, g.inv_buf, S, E, RMS_EPS);
    k_mix_out2<<<dim3((E + 255) / 256, nq), 256, 0, s>>>(head, nhead, tail, g.scores_buf, g.inv_buf, out, S, E);
}

// Mix over the staged states_buf (loop-message path).
static void mix_states(Engine & g, int S, const float * query, int nq, float * out, cudaStream_t s) {
    mix_states_src(g, S, g.states_buf, S, nullptr, query, nq, out, s);
}

// Mix over [blocks..., cur] without copying them into states_buf.
static int mix_cur(Engine & g, const float * query, int nq, float * out, cudaStream_t s) {
    const int S = g.nb + 1;
    mix_states_src(g, S, g.blocks_buf, g.nb, g.cur, query, nq, out, s);
    return S;
}

// states_buf = blocks[0..nb-1] followed by cur. Returns S.
static int stage_states(Engine & g, const float * cur, cudaStream_t s) {
    const int S = g.nb + 1;
    if (g.nb) CHECK(cudaMemcpyAsync(g.states_buf, g.blocks_buf, (size_t) g.nb * E * sizeof(float), cudaMemcpyDeviceToDevice, s));
    CHECK(cudaMemcpyAsync(g.states_buf + (size_t) g.nb * E, cur, E * sizeof(float), cudaMemcpyDeviceToDevice, s));
    return S;
}

// ------------------------------------------------------------- one token ----

// Host-side collection of intermediates (validation runs only).
struct Dumper {
    bool on = false;
    std::map<std::string, std::vector<float>> data;
    void grab(const std::string & name, const float * dev, size_t n, cudaStream_t s) {
        if (!on) return;
        std::vector<float> h(n);
        CHECK(cudaMemcpyAsync(h.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost, s));
        CHECK(cudaStreamSynchronize(s));
        auto & v = data[name];
        v.insert(v.end(), h.begin(), h.end());
    }
};

// control(cur, msg, module) into out: h = [rms(cur); rms(msg)], r = D h (64), g = G r, f = F r.
static void control(Engine & g, const Phys & P, const float * cur, const float * msg, int module, float * out, cudaStream_t s) {
    k_ctrl_rms_gemv<<<64, 256, 0, s>>>(cur, msg, P.loop_down[module], g.r64, E, RMS_EPS);   // r = W [rms(cur); rms(msg)]
    k_ctrl_gf_warp<<<(E * 32 + 255) / 256, 256, 0, s>>>(cur, msg, P.loop_gain[module], P.loop_forget[module], g.r64, out, E);
}

// Engine forward for one token at position pos. Applications il = 0..47 in the order of inkling2.cpp.
// Loop-skip drafting: number of core passes forward_token runs (NPASS = full model, 1 = draft).
static int g_npass = NPASS;
// Routing log (probe only): top-8 expert ids of every application for the current token, [NAPP][NUSED].
static int * g_ids_log = nullptr;
static bool g_dbg_eager = false;   // set only around eager forward_token calls (dump mode)
static int g_dbg_tok = -1, g_dbg_pos = -2;   // debug: token whose router scores are printed

static void forward_token(Engine & g, Dumper & D, cudaStream_t s) {
    k_embed_q8_dev<<<(E + 255) / 256, 256, 0, s>>>(g.tok_embd.qs, g.tok_embd.sc, g.tok_dev, E, g.emb);
    k_rms_rows<<<1, 256, 0, s>>>(g.emb, g.tok_norm, g.cur, E, RMS_EPS);
    g.nb = 0;
    g.prelude_nb = 0;

    for (int il = 0; il < NAPP; ++il) {
        const int ip = loop_layer(il);
        const Phys & P = g.phys[ip];
        const bool swa = app_is_swa(il);
        const bool in_core_range = il >= CORE_START && il < CORE_START + NPASS * (CORE_END - CORE_START);
        const int pass = in_core_range ? (il - CORE_START) / (CORE_END - CORE_START) : 0;
        if (in_core_range && pass >= g_npass) continue;   // loop-skip: passes after g_npass are not run

        if (il == CORE_START) {                       // remember the prelude state
            g.prelude_nb = g.nb;
            CHECK(cudaMemcpyAsync(g.prelude_cur, g.cur, E * sizeof(float), cudaMemcpyDeviceToDevice, s));
        }
        bool have_msgs = false;
        if (in_core_range && pass > 0 && ip == CORE_START) {   // start of pass p>0: bank from previous pass
            g.bank_nb = g.nb - (g.prelude_nb + 1);
            if (g.bank_nb > 0)
                CHECK(cudaMemcpyAsync(g.bank_buf, g.blocks_buf + (size_t) (g.prelude_nb + 1) * E,
                                      (size_t) g.bank_nb * E * sizeof(float), cudaMemcpyDeviceToDevice, s));
            CHECK(cudaMemcpyAsync(g.bank_last, g.cur, E * sizeof(float), cudaMemcpyDeviceToDevice, s));
            g.nb = g.prelude_nb;
            CHECK(cudaMemcpyAsync(g.cur, g.prelude_cur, E * sizeof(float), cudaMemcpyDeviceToDevice, s));
        }
        if (in_core_range && pass > 0) {                // loop messages for this core layer
            have_msgs = true;
            const int row = 2 * (ip - CORE_START);
            const int Sb = g.bank_nb + 1;
            if (g.bank_nb > 0)
                CHECK(cudaMemcpyAsync(g.states_buf, g.bank_buf, (size_t) g.bank_nb * E * sizeof(float), cudaMemcpyDeviceToDevice, s));
            CHECK(cudaMemcpyAsync(g.states_buf + (size_t) g.bank_nb * E, g.bank_last, E * sizeof(float), cudaMemcpyDeviceToDevice, s));
            // msgs: 0 = attn-q, 1 = k, 2 = v, 3 = mlp (see inkling2.cpp); written directly by the mixes
            mix_states(g, Sb, g.loop_res_query + (size_t) row * E, 2, g.msgs_ptr(0), s);   // rows: msgs 0 and 3
            mix_states(g, Sb, g.loop_kv_res_query + (size_t) row * E, 2, g.msgs_ptr(1), s); // rows: msgs 1 and 2
        }

        // ----- attention input: attn_res mix (ip > 0), then loop control, then norms
        if (ip > 0) {
            const int nq = swa ? 1 : 3;
            mix_cur(g, P.attn_res_query, nq, g.inbuf, s);   // full: 3 rows; SWA: row 0, replicated below
            if (swa)
                for (int j = 1; j < 3; ++j)
                    CHECK(cudaMemcpyAsync(g.inbuf + (size_t) j * E, g.inbuf, E * sizeof(float), cudaMemcpyDeviceToDevice, s));
        } else {
            for (int j = 0; j < 3; ++j)
                CHECK(cudaMemcpyAsync(g.inbuf + (size_t) j * E, g.cur, E * sizeof(float), cudaMemcpyDeviceToDevice, s));
        }
        if (have_msgs) {
            for (int j = 0; j < 3; ++j) {
                control(g, P, g.inbuf + (size_t) j * E, g.msgs_ptr(j), j, g.inbuf + (size_t) j * E, s);   // in place
            }
        }
        // the three inputs are rows 0, 1, 2 of inbuf with their norm weights (attn_norm for SWA layers)
        const float * w0 = swa ? P.attn_norm : P.q_inp;
        const float * w1 = swa ? P.attn_norm : P.k_inp;
        const float * w2 = swa ? P.attn_norm : P.v_inp;
#if defined(MIKASA_Q8_GROUP) && defined(MIKASA_RMS_FUSE)
        {   // RMSNorm fused into the GEMV prologue (slower: every block recomputes the row statistics)
            Q8Job qg[3] = {{P.wq.qs, P.wq.sc, g.xw, g.Qv, NH * HD, g.inbuf, w0, RMS_EPS, g.xw},
                           {P.wgate.qs, P.wgate.sc, g.xw, g.G, NH * HD, g.inbuf, w0, RMS_EPS, nullptr},
                           {P.wrel.qs, P.wrel.sc, g.xw, g.R0, NH * NREL, g.inbuf, w0, RMS_EPS, nullptr}};
            launch_gemv_q8_group(qg, 3, E, s);
        }
        {   // wk (input row 1) and wv (input row 2)
            Q8Job kv[2] = {{P.wk.qs, P.wk.sc, g.x1, g.K0, NKV * HD, g.inbuf + E, w1, RMS_EPS, g.x1},
                           {P.wv.qs, P.wv.sc, g.x2, g.V0, NKV * HD, g.inbuf + 2 * E, w2, RMS_EPS, g.x2}};
            launch_gemv_q8_group(kv, 2, E, s);
        }
#else
        if (swa) {
            k_rms_rows3_9<<<3, 256, 0, s>>>(g.inbuf, P.attn_norm, P.attn_norm, P.attn_norm, g.xs3, E, RMS_EPS);
        } else {
            k_rms_rows3_9<<<3, 256, 0, s>>>(g.inbuf, P.q_inp, P.k_inp, P.v_inp, g.xs3, E, RMS_EPS);
        }
#ifdef MIKASA_Q8_GROUP
        {   // same input and K: one launch for wq, wgate, wrel (their rows are in xs3)
            Q8Job qg[3] = {{P.wq.qs, P.wq.sc, g.xw, g.Qv, NH * HD}, {P.wgate.qs, P.wgate.sc, g.xw, g.G, NH * HD},
                           {P.wrel.qs, P.wrel.sc, g.xw, g.R0, NH * NREL}};
            launch_gemv_q8_group(qg, 3, E, s);
        }
        {
            Q8Job kv[2] = {{P.wk.qs, P.wk.sc, g.x1, g.K0, NKV * HD}, {P.wv.qs, P.wv.sc, g.x2, g.V0, NKV * HD}};
            launch_gemv_q8_group(kv, 2, E, s);
        }
#endif
#ifndef MIKASA_Q8_GROUP
        launch_gemv_q8(P.wq.qs, P.wq.sc, g.xw, g.Qv, E, NH * HD, s);
        launch_gemv_q8(P.wk.qs, P.wk.sc, g.x1, g.K0, E, NKV * HD, s);
        launch_gemv_q8(P.wv.qs, P.wv.sc, g.x2, g.V0, E, NKV * HD, s);
        launch_gemv_q8(P.wrel.qs, P.wrel.sc, g.xw, g.R0, E, NH * NREL, s);
        launch_gemv_q8(P.wgate.qs, P.wgate.sc, g.xw, g.G, E, NH * HD, s);
#endif
#endif
        gemv_bf16_row9<<<NH, 256, 0, s>>>(P.sink_w, g.xw, g.sinks, E, NH);

        // ----- convolutions (state per application); full layers add input-dependent taps
        if (swa) {
            k_conv4_pair<<<dim3((NKV * HD + 255) / 256, 2), 256, 0, s>>>(g.K0, g.kstate[il], P.kconv, g.Kconv,
                                                                       g.V0, g.vstate[il], P.vconv, g.Vconv, NKV * HD);
        } else {
            gemv_bf16_row9<<<32, 256, 0, s>>>(P.kconv_proj, g.x1, g.dynk, E, 32);
            gemv_bf16_row9<<<32, 256, 0, s>>>(P.vconv_proj, g.x2, g.dynv, E, 32);
            k_conv4_dyn<<<(NKV * HD + 255) / 256, 256, 0, s>>>(g.K0, g.kstate[il], P.kconv, g.dynk, g.Kconv, NKV * HD);
            k_conv4_dyn<<<(NKV * HD + 255) / 256, 256, 0, s>>>(g.V0, g.vstate[il], P.vconv, g.dynv, g.Vconv, NKV * HD);
        }

        // ----- clips, norms, cache write at pos
        k_clip_qr<<<2 * NH, 128, 0, s>>>(g.Qv, P.q_clip, g.Qc, HD, QK_CLIP, g.R0, P.rel_clip, g.Rc, NREL, REL_CLIP, NH);
        k_kclip_vrms_pos<<<2 * NKV, 256, 0, s>>>(g.Kconv, g.kcache[il], QK_CLIP, g.Vconv, g.vcache[il], g.pos_dev, NKV, HD, RMS_EPS, g.bt, swa ? SWA_RING : (g_photon ? PH_RING : 0));
        if (!swa) {
            k_scale_tau_pos<<<(NH * HD + 255) / 256, 256, 0, s>>>(g.Qc, NH * HD, g.pos_dev);
            k_scale_tau_pos<<<1, 256, 0, s>>>(g.Rc, NH * NREL, g.pos_dev);
        }
        if (g_photon && !swa) {   // compressed full layer: summary of a completed chunk, then window + summaries attention
            k_photon_summ_h<<<NKV, 128, 0, s>>>(g.kcache[il], g.vcache[il], g.pos_dev, g.pw[il], g.psum_k[il], g.psum_v[il]);
            k_attn_photon_s<<<dim3(NH, ASPLIT), 128, 0, s>>>(g.Qc, g.kcache[il], g.vcache[il], g.Rc, P.rel_bias, g.sinks,
                                                              g.pos_dev, g.psum_k[il], g.psum_v[il], g.attn_part);
        } else

        // ----- attention over the window (SWA) or all keys (full)
        if (g_dbg_eager && std::getenv("MIKASA_DBG_DEC")) {   // debug: old and new partial states on the same inputs (eager only)
            static float * ref = nullptr;
            if (!ref) CHECK(cudaMalloc(&ref, (size_t) NH * ASPLIT * 130 * sizeof(float)));
            k_attn_split<<<dim3(NH, ASPLIT), 128, 0, s>>>(g.Qc, g.kcache[il], g.vcache[il], g.Rc, P.rel_bias, g.sinks,
                                                          g.pos_dev, swa ? NSWA : 0, ref, g.bt);
            k_attn_dec_gqa<<<dim3(NKV, ASPLIT), 512, 0, s>>>(g.Qc, g.kcache[il], g.vcache[il], g.Rc, P.rel_bias, g.sinks,
                                                             g.pos_dev, swa ? NSWA : 0, g.attn_part, g.bt);
            CHECK(cudaStreamSynchronize(s));
            std::vector<float> A((size_t) NH * ASPLIT * 130), B(A.size());
            CHECK(cudaMemcpy(A.data(), ref, A.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(B.data(), g.attn_part, B.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double mx = 0; int wh = -1, ws = -1, wi = -1;
            for (int h = 0; h < NH; ++h) for (int sp2 = 0; sp2 < ASPLIT; ++sp2) for (int i = 0; i < 130; ++i) {
                const size_t ix = ((size_t) h * ASPLIT + sp2) * 130 + i;
                const double dd = std::fabs(A[ix] - B[ix]);
                if (dd > mx) { mx = dd; wh = h; ws = sp2; wi = i; }
            }
            if (il == 0) std::printf("DBG sample ref[0..3]=%.6f %.6f %.6f %.6f new=%.6f %.6f %.6f %.6f\n", A[2], A[3], A[4], A[5], B[2], B[3], B[4], B[5]);
            std::printf("DBG il %2d partial max|d| %.3e at head %d split %d idx %d (ref %.6f new %.6f)\n", il, mx, wh, ws, wi, wh >= 0 ? A[((size_t) wh * ASPLIT + ws) * 130 + wi] : 0.0,
                        wh >= 0 ? B[((size_t) wh * ASPLIT + ws) * 130 + wi] : 0.0);
        } else {
        k_attn_dec_gqa<<<dim3(NKV, ASPLIT), 512, 0, s>>>(g.Qc, g.kcache[il], g.vcache[il], g.Rc, P.rel_bias, g.sinks,
                                                         g.pos_dev, swa ? NSWA : 0, g.attn_part, g.bt);
        }
        k_attn_combine<<<NH, HD, 0, s>>>(g.attn_part, g.O, g.G, g.gated);
        D.grab("kqv_out-" + std::to_string(il), g.O, NH * HD, s);
        launch_gemv_q8(P.wo.qs, P.wo.sc, g.gated, g.attn_o, NH * HD, E, s);


        // ----- block residual rules (ip % 6 == 0 starts a block)
        if (ip % BLOCK == 0) {
            CHECK(cudaMemcpyAsync(g.blocks_buf + (size_t) g.nb * E, g.cur, E * sizeof(float), cudaMemcpyDeviceToDevice, s));
            g.nb++;
            // cur (old) was copied to blocks above; the conv writes the new cur directly
            k_conv4_res<<<(E + 255) / 256, 256, 0, s>>>(g.attn_o, g.poststate[il], P.post_conv, g.cur, g.cur, E, 0);
        } else {
            k_conv4_res<<<(E + 255) / 256, 256, 0, s>>>(g.attn_o, g.poststate[il], P.post_conv, g.cur, g.cur, E, 1);  // cur += conv
        }
        CHECK(cudaMemcpyAsync(g.ffn_inp, g.cur, E * sizeof(float), cudaMemcpyDeviceToDevice, s));
        D.grab("ffn_inp-" + std::to_string(il), g.ffn_inp, E, s);

        // ----- FFN input mix and loop control (module 3)
        {
            mix_cur(g, P.ffn_res_query, 1, g.mixed, s);
        }
        if (have_msgs) {
            control(g, P, g.mixed, g.msgs_ptr(3), 3, g.mixed, s);   // in place
        }
        k_rms_rows9<<<1, 256, 0, s>>>(g.mixed, P.ffn_norm, g.xf, E, RMS_EPS);

        // ----- MoE
        gemv_f32_row9<<<NEXP, 256, 0, s>>>(P.router_w, g.xf, g.logits_router, E, NEXP);
        k_router_top8<<<1, NEXP, 0, s>>>(g.logits_router, P.exp_bias, g.ids, g.wts, W_SCALE);
        if (g_dbg_tok >= 0 && g_dbg_tok == g_dbg_pos) {   // debug: router scores of one token (eager path only)
            CHECK(cudaStreamSynchronize(s));
            std::vector<float> lr(NEXP); int ids8[NUSED];
            CHECK(cudaMemcpy(lr.data(), g.logits_router, NEXP * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(ids8, g.ids, NUSED * sizeof(int), cudaMemcpyDeviceToHost));
            std::vector<float> bs(NEXP); CHECK(cudaMemcpy(bs.data(), P.exp_bias, NEXP * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<std::pair<float,int>> sc; for (int e = 0; e < NEXP; ++e) sc.push_back({1.0f / (1.0f + std::exp(-lr[e])) + bs[e], e});
            std::sort(sc.rbegin(), sc.rend());
            std::printf("DBG seq il %2d top8 %d %d %d %d %d %d %d %d  score8 %.6f score9 %.6f\n", il, ids8[0], ids8[1], ids8[2], ids8[3], ids8[4], ids8[5], ids8[6], ids8[7], sc[7].first, sc[8].first);
        }
        if (g_ids_log) CHECK(cudaMemcpyAsync(g_ids_log + il * NUSED, g.ids, NUSED * sizeof(int), cudaMemcpyDeviceToDevice, s));
        if (P.exp_q8) q8dp_run(P.gu_q8, P.gu_q8s, g.xf, E, 1, E, 2304, g.ids, NUSED, NUSED, g.gu, g.qh, g.ql, g.qs1, s);
#ifdef MIKASA_EXP_MMA
        else {   // Maya's tensor-core expert GEMV: gate rows then up rows of each expert (F rows each)
            mk_expert_ptrs<<<1, NUSED, 0, s>>>(P.gu_raw, (size_t) 2304 * (E / 64) * 36, g.ids, g.ptr_gu);
            mk_f16_limbs<<<(E + 255) / 256, 256, 0, s>>>(g.xf, E, g.x16);
            mk_gateup_raw<8><<<dim3(FFN / 8, NUSED), 256, 0, s>>>(g.ptr_gu, (size_t) FFN * ((E / 64) * 36), E, FFN,
                                                                g.x16, g.gu);
        }
#else
        else launch_nvfp4_fused(P.gu_qs, P.gu_sc, g.xf, 0, g.gu, E, 2304, g.ids, NUSED, s);
#endif
        if (D.on && il == 44) { D.grab("dbg_gu-44", g.gu, NUSED * 2304, s); D.grab("dbg_wts-44", g.wts, NUSED, s); }
        k_situ<<<dim3((FFN + 255) / 256, NUSED), 256, 0, s>>>(g.gu, P.gu_scale ? P.gu_scale : g.ones, g.ids, g.hbuf,
                                                             SITU_BETA, SITU_LB);
        if (D.on && il == 44) D.grab("dbg_hbuf-44", g.hbuf, NUSED * FFN, s);
        if (P.exp_q8) q8dp_run(P.dn_q8, P.dn_q8s, g.hbuf, FFN, NUSED, FFN, E, g.ids, 1, NUSED, g.dn, g.qh, g.ql, g.qs1, s);
#ifdef MIKASA_EXP_MMA
        else {
            mk_expert_ptrs<<<1, NUSED, 0, s>>>(P.dn_raw, (size_t) 2304 * (FFN / 64) * 36, g.ids, g.ptr_dn);
            mk_f16_limbs_slots<<<(NUSED * FFN + 255) / 256, 256, 0, s>>>(g.hbuf, FFN, NUSED * FFN, g.h16);
            mk_down_raw<8><<<dim3(E / 16, NUSED), 256, 0, s>>>(g.ptr_dn, 0, E, FFN, g.h16, g.dn);
        }
#else
        else launch_nvfp4_fused(P.dn_qs, P.dn_sc, g.hbuf, FFN, g.dn, FFN, E, g.ids, NUSED, s);
#endif
        if (D.on && il == 44) D.grab("dbg_dn-44", g.dn, NUSED * E, s);

        D.grab("ffn_moe_out-" + std::to_string(il), g.moe, E, s);
        k_moe_conv_res<<<(E + 255) / 256, 256, 0, s>>>(g.dn, P.dn_scale ? P.dn_scale : g.ones, g.ids, g.wts, g.moe,
                                                      g.ffnstate[il], P.ffn_post_conv, g.ffn_inp, g.cur, E);  // cur = ffn_inp + conv(moe)
        D.grab("l_out-" + std::to_string(il), g.cur, E, s);
    }

    // ----- output: mix over all blocks + cur, output norm, head, softcap
    mix_cur(g, g.output_res_query, 1, g.head_in, s);
    k_rms_rows9<<<1, 256, 0, s>>>(g.head_in, g.output_norm, g.xnorm, E, RMS_EPS);
    launch_gemv_q8(g.head.qs, g.head.sc, g.xnorm, g.logits, E, NVOCAB_PAD, s);
    k_softcap_cut<<<(NVOCAB + 255) / 256, 256, 0, s>>>(g.logits, NVOCAB, SOFTCAP);
}

static void set_pos_tok(Engine & g, int pos, int tok, cudaStream_t s) {
    CHECK(cudaMemcpyAsync(g.pos_dev, &pos, sizeof(int), cudaMemcpyHostToDevice, s));
    CHECK(cudaMemcpyAsync(g.tok_dev, &tok, sizeof(int), cudaMemcpyHostToDevice, s));
}

// Acceptance probe for loop-skip self-speculation. At every position the 1-pass draft and the full
// 3-pass model both predict the next token. The draft's conv histories are restored afterwards; the full
// pass rewrites the KV of the same position. Teacher forcing on the prompt, greedy continuation from the full model.
static int run_accept_probe(Engine & g, const std::vector<int> & prompt, int N, const std::string & outdir, cudaStream_t s) {
    const int P = (int) prompt.size();
    Dumper none;
    std::vector<float *> bk(NAPP * 4);
    std::vector<size_t> bn(NAPP * 4);
    for (int il = 0; il < NAPP; ++il) {
        bn[il * 4 + 0] = 3 * NKV * HD; bn[il * 4 + 1] = 3 * NKV * HD; bn[il * 4 + 2] = 3 * E; bn[il * 4 + 3] = 3 * E;
        for (int j = 0; j < 4; ++j) CHECK(cudaMalloc(&bk[il * 4 + j], bn[il * 4 + j] * sizeof(float)));
    }
    auto conv_ptr = [&](int il, int j) -> float * {
        return j == 0 ? g.kstate[il] : j == 1 ? g.vstate[il] : j == 2 ? g.poststate[il] : g.ffnstate[il];
    };
    auto save = [&]() {
        for (int il = 0; il < NAPP; ++il)
            for (int j = 0; j < 4; ++j)
                CHECK(cudaMemcpyAsync(bk[il * 4 + j], conv_ptr(il, j), bn[il * 4 + j] * sizeof(float), cudaMemcpyDeviceToDevice, s));
    };
    auto restore = [&]() {
        for (int il = 0; il < NAPP; ++il)
            for (int j = 0; j < 4; ++j)
                CHECK(cudaMemcpyAsync(conv_ptr(il, j), bk[il * 4 + j], bn[il * 4 + j] * sizeof(float), cudaMemcpyDeviceToDevice, s));
    };
    auto predict = [&](int pos, int tok) {
        set_pos_tok(g, pos, tok, s);
        CHECK(cudaStreamSynchronize(s));
        forward_token(g, none, s);
        k_argmax<<<1, 1024, 0, s>>>(g.logits, NVOCAB, g.tok_dev, g.allow);
        int out = 0;
        CHECK(cudaMemcpyAsync(&out, g.tok_dev, sizeof(int), cudaMemcpyDeviceToHost, s));
        CHECK(cudaStreamSynchronize(s));
        return out;
    };
    std::vector<int> seq = prompt;
    int total = 0, match = 0;
    // routing of every full pass in the generated region, for expert-union statistics
    int * ids_dev = nullptr;
    CHECK(cudaMalloc(&ids_dev, sizeof(int) * NAPP * NUSED));
    std::vector<std::vector<int>> picks;   // per position: NAPP * NUSED ids
    auto t0 = std::chrono::steady_clock::now();
    for (int pos = 0; (int) seq.size() < P + N; ++pos) {
        save();
        g_npass = 1;
        const int d = predict(pos, seq[pos]);      // loop-skip draft
        restore();
        g_npass = NPASS;
        g_ids_log = ids_dev;
        const int f = predict(pos, seq[pos]);      // full model
        g_ids_log = nullptr;
        if (pos + 1 >= P) {
            std::vector<int> h(NAPP * NUSED);
            CHECK(cudaMemcpy(h.data(), ids_dev, sizeof(int) * NAPP * NUSED, cudaMemcpyDeviceToHost));
            picks.push_back(h);
        }
        if (pos + 1 >= (int) seq.size()) seq.push_back(f);
        if (pos + 1 >= P) { ++total; match += (d == f); }
    }
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const double a = total ? (double) match / total : 0.0;
    std::printf("accept probe: %d positions, draft (1 loop) == full (3 loops) on %d  -> alpha = %.3f  (%.1f s)\n",
                total, match, a, secs);
    // expert-union factor: distinct experts over K consecutive positions (per application), relative to 8
    for (int K : {2, 3, 4}) {
        double sum_union = 0; long n = 0;
        for (size_t w = 0; w + K <= picks.size(); ++w)
            for (int il = 0; il < NAPP; ++il) {
                std::vector<int> u;
                for (int k = 0; k < K; ++k)
                    for (int j = 0; j < NUSED; ++j) {
                        const int e = picks[w + k][il * NUSED + j];
                        if (std::find(u.begin(), u.end(), e) == u.end()) u.push_back(e);
                    }
                sum_union += (double) u.size() / NUSED; ++n;
            }
        std::printf("  K=%d window: experts touched per layer = %.2fx one token's 8 (over %ld windows)\n", K, n ? sum_union / n : 0.0, n);
    }
    CHECK(cudaFree(ids_dev));
    for (int K : {2, 3, 4}) {   // expected accepted tokens per round, i.i.d. approximation
        double e = 0, pw = 1;
        for (int i = 0; i <= K; ++i) { pw *= (i == 0 ? 1.0 : a); e += pw; }
        std::printf("  K=%d drafts: expected tokens per round ~ %.2f (verify = %d full token passes)\n", K, e, K + 1);
    }
    mkdir(outdir.c_str(), 0755);
    FILE * f = std::fopen((outdir + "/probe_tokens.txt").c_str(), "w");
    for (int i = P; i < P + N; ++i) std::fprintf(f, "%d\n", seq[i]);
    std::fclose(f);
    for (auto * p_ : bk) CHECK(cudaFree(p_));
    return 0;
}

static void reset_conv_state(Engine & g, cudaStream_t s) {
    for (int il = 0; il < NAPP; ++il) {
        CHECK(cudaMemsetAsync(g.kstate[il], 0, 3 * NKV * HD * sizeof(float), s));
        CHECK(cudaMemsetAsync(g.vstate[il], 0, 3 * NKV * HD * sizeof(float), s));
        CHECK(cudaMemsetAsync(g.poststate[il], 0, 3 * E * sizeof(float), s));
        CHECK(cudaMemsetAsync(g.ffnstate[il], 0, 3 * E * sizeof(float), s));
    }
    CHECK(cudaStreamSynchronize(s));
}

// Serve mode: a long-lived process for the harness. Commands on stdin, one per line:
//   reset                 zero the conv states, position 0
//   feed id [id ...]      run the tokens at consecutive positions; answer "pred <greedy next token>"
//   quit
// Conv-state snapshots (the state that carries across positions): slot k holds the state after snap_pos[k]
// tokens. "restore k" puts the state back and continues at that position; KV entries after it are rewritten
// by the next feeds, and attention only reads positions below the current one.
static const int NSNAP = 4;
static float * snap_buf[NSNAP][NAPP][4];
static int snap_pos[NSNAP];

static void copy_conv_state(Engine & g, float * const (&dst)[NAPP][4], bool to_snap, cudaStream_t s) {
    for (int il = 0; il < NAPP; ++il) {
        float * src[4] = {g.kstate[il], g.vstate[il], g.poststate[il], g.ffnstate[il]};
        const size_t n[4] = {3 * NKV * HD, 3 * NKV * HD, 3 * E, 3 * E};
        for (int j = 0; j < 4; ++j) {
            if (to_snap) CHECK(cudaMemcpyAsync(dst[il][j], src[j], n[j] * sizeof(float), cudaMemcpyDeviceToDevice, s));
            else         CHECK(cudaMemcpyAsync(src[j], dst[il][j], n[j] * sizeof(float), cudaMemcpyDeviceToDevice, s));
        }
    }
    CHECK(cudaStreamSynchronize(s));
}

static int prefill_chunk(Engine & g, const int * toks, int M, int pos0, cudaStream_t s);
// Batched (chunked) prefill is the default path; MIKASA_SEQ=1 selects the per-token sequential path.
static bool g_verify_all = false;
static bool g_dbg_eager_chunk = true;      // debug/verify: argmax of every position of the chunk
static std::vector<int> g_vtok;          // host copy of the per-position argmax (verify mode)
static bool use_chunk_prefill() { return std::getenv("MIKASA_SEQ") == nullptr; }
int serve_loop(Engine & g, cudaGraphExec_t exec, cudaStream_t s) {
    int pos = 0;
    for (int k = 0; k < NSNAP; ++k)
        for (int il = 0; il < NAPP; ++il)
            for (int j = 0; j < 4; ++j) {
                const size_t n = j < 2 ? 3 * NKV * HD : 3 * E;
                CHECK(cudaMalloc(&snap_buf[k][il][j], n * sizeof(float)));
            }
    std::printf("ready\n");
    std::fflush(stdout);
    static char line[1 << 20];
    while (std::fgets(line, sizeof line, stdin)) {
        if (std::strncmp(line, "reset", 5) == 0) {
            reset_conv_state(g, s);
            pos = 0;
            std::printf("ok\n");
        } else if (std::strncmp(line, "snap", 4) == 0) {
            const int k = std::atoi(line + 4);
            if (k < 0 || k >= NSNAP) { std::printf("err bad slot\n"); }
            else {
                copy_conv_state(g, snap_buf[k], true, s);
                snap_pos[k] = pos;
                std::printf("ok %d\n", pos);
            }
        } else if (std::strncmp(line, "restore", 7) == 0) {
            const int k = std::atoi(line + 7);
            if (k < 0 || k >= NSNAP) { std::printf("err bad slot\n"); }
            else {
                copy_conv_state(g, snap_buf[k], false, s);
                pos = snap_pos[k];
                std::printf("ok %d\n", pos);
            }
        } else if (std::strncmp(line, "feed", 4) == 0) {
            const char * q = line + 4;
            int n = 0, last = -1, bad = 0;
            std::vector<int> ids;
            while (true) {
                while (*q == ' ') ++q;
                if (*q == '\n' || *q == 0) break;
                const int tok = std::atoi(q);
                while (*q && *q != ' ' && *q != '\n') ++q;
                ids.push_back(tok);
            }
            if (pos + (int) ids.size() > g_ctxmax) bad = 1;
            if (!bad && use_chunk_prefill() && !ids.empty()) {   // every length uses the chunk path (the exact reference)
                // batched prefill: the prompt runs in chunks of PCH tokens at positions pos.., the last token's argmax is kept
                for (int p0 = 0; p0 < (int) ids.size(); p0 += PCH) {
                    const int m = std::min(PCH, (int) ids.size() - p0);
                    prefill_chunk(g, ids.data() + p0, m, pos + p0, s);
                }
                pos += (int) ids.size(); n = (int) ids.size();
            } else if (!bad) {
                for (int tok : ids) {
                    CHECK(cudaMemcpyAsync(g.pos_dev, &pos, sizeof(int), cudaMemcpyHostToDevice, s));
                    CHECK(cudaMemcpyAsync(g.tok_dev, &tok, sizeof(int), cudaMemcpyHostToDevice, s));
                    CHECK(cudaGraphLaunch(exec, s));
                    CHECK(cudaStreamSynchronize(s));
                    ++pos; ++n;
                }
            }
            if (bad) std::printf("err context full at %d\n", g_ctxmax);
            else {
                CHECK(cudaMemcpy(&last, g.tok_dev, sizeof(int), cudaMemcpyDeviceToHost));
                std::printf("pred %d %d\n", last, n);
            }
        } else if (std::strncmp(line, "vfeed", 5) == 0) {
            // verification: run the ids (chunk path) and return the argmax of every position: vpred p0 p1 ...
            const char * q = line + 5;
            std::vector<int> ids;
            while (true) {
                while (*q == ' ') ++q;
                if (*q == '\n' || *q == 0) break;
                ids.push_back(std::atoi(q));
                while (*q && *q != ' ' && *q != '\n') ++q;
            }
            if (pos + (int) ids.size() > g_ctxmax || ids.empty()) { std::printf("err vfeed\n"); }
            else {
                g_verify_all = true; g_vtok.clear();
                for (int p0 = 0; p0 < (int) ids.size(); p0 += PCH) {
                    const int m = std::min(PCH, (int) ids.size() - p0);
                    prefill_chunk(g, ids.data() + p0, m, pos + p0, s);
                }
                g_verify_all = false;
                pos += (int) ids.size();
                std::printf("vpred");
                for (int v : g_vtok) std::printf(" %d", v);
                std::printf("\n");
            }
        } else if (std::strncmp(line, "allowall", 8) == 0) {
            CHECK(cudaMemsetAsync(g.allow, 1, NVOCAB_PAD, s));
            std::printf("ok\n");
        } else if (std::strncmp(line, "allow", 5) == 0 || std::strncmp(line, "ban", 3) == 0) {
            // allow n id...: only the listed tokens may be predicted; ban id...: the listed tokens may not
            const bool is_allow = line[0] == 'a';
            std::vector<unsigned char> m(NVOCAB_PAD, is_allow ? 0 : 1);
            const char * q = line + (is_allow ? 5 : 3);
            int cnt = 0;
            while (true) {
                while (*q == ' ') ++q;
                if (*q == '\n' || *q == 0) break;
                const int id = std::atoi(q);
                while (*q && *q != ' ' && *q != '\n') ++q;
                if (id >= 0 && id < NVOCAB_PAD) { m[id] = is_allow ? 1 : 0; ++cnt; }
            }
            CHECK(cudaMemcpyAsync(g.allow, m.data(), NVOCAB_PAD, cudaMemcpyHostToDevice, s));
            std::printf("ok %d\n", cnt);
        } else if (std::strncmp(line, "quit", 4) == 0) {
            break;
        } else {
            std::printf("err unknown command\n");
        }
        std::fflush(stdout);
    }
    return 0;
}

// ------------------------------------------------------------- chunked prefill ----
// M prompt tokens per chunk. Layers run in layer-major order: per-token parts (attn-res mixes, loop control,
// convolutions, attention, residuals, MoE) use slot t of the chunk state (pointers rebound per token, no copies);
// the Q8 projections of all tokens run as one IMMA GEMM (weights read once per chunk).
constexpr int PBLK = 16;         // block-state slots per token (attn-res blocks, loop banks)

struct Chunk {
    float *cur, *prelude, *bank_last, *blk, *bank, *in3, *xw, *x1, *x2, *Qv, *G, *R0, *K0, *V0, *gated, *attn_o, *msgs;
    int *toks, *pos, *pos0;           // device: tokens of the chunk, their positions, the chunk's first position
    int *xh, *xl; float *sh, *sl;     // quantized GEMM inputs for K = E (xw, x1, x2) and K = NH*HD (gated)
    int *xhg, *xlg; float *shg, *slg;
    int *ids_c, *cnt, *lists;                       // routing: [PCH][NUSED] ids, [NEXP] counts, [NEXP][PCH] pair lists
    float *wts_c, *xf_c, *ffin_c, *gu_c, *hbuf_c, *dn_c, *logits_c, *moe_c;
    int *qxm = nullptr; float *qsxm = nullptr;   // pre-quantized projection inputs: [3][PCH][16][nb], [3][PCH][2][nb]
    float *vnorm = nullptr, *vlog = nullptr;     // verification: normalized rows and the head output of every position
    int *qxo = nullptr; float *qsxo = nullptr;   // pre-quantized attention output (wo input): [PCH][16][NH*HD/32]
    float *sc_c, *inv_c, *hcat, *r64, *mixed_c;      // attn-res scores/inv per token, control scratch, FFN mix output
    float *Kconv_c, *Vconv_c, *dynk_c, *dynv_c, *Qc_c, *Rc_c, *O_c, *sinks_c, *attn_part_c, *attn_part_pc;   // phase B per token
    float *states_c;                                   // loop-state mix: [PCH][MAXSTATES+1][E]
    int8_t *qh_c, *ql_c; float *qs1_c;                 // int8 limbs of the Q8 expert inputs: [PCH*NUSED][E]
    uint16_t *x16c, *h16c;
    int nb_t[PCH], prelude_nb_t[PCH], bank_nb_t[PCH];
};
static Chunk * g_chunk = nullptr;

static Chunk * chunk_alloc() {
    if (g_chunk) return g_chunk;
    Chunk * c = new Chunk();
    auto A = [](float ** p, size_t n) { CHECK(cudaMalloc(p, n * sizeof(float))); };
    auto I = [](int ** p, size_t n) { CHECK(cudaMalloc(p, n * sizeof(int))); };
    A(&c->cur, (size_t) PCH * E); A(&c->prelude, (size_t) PCH * E); A(&c->bank_last, (size_t) PCH * E);
    A(&c->blk, (size_t) PCH * PBLK * E); A(&c->bank, (size_t) PCH * PBLK * E); A(&c->in3, (size_t) PCH * 3 * E);
    A(&c->xw, (size_t) PCH * E); A(&c->x1, (size_t) PCH * E); A(&c->x2, (size_t) PCH * E);
    A(&c->Qv, (size_t) PCH * NH * HD); A(&c->G, (size_t) PCH * NH * HD); A(&c->R0, (size_t) PCH * NH * NREL);
    A(&c->K0, (size_t) PCH * NKV * HD); A(&c->V0, (size_t) PCH * NKV * HD);
    A(&c->gated, (size_t) PCH * NH * HD); A(&c->attn_o, (size_t) PCH * E); A(&c->msgs, (size_t) PCH * 4 * E);
    const size_t nbE = E / 32, nbG = NH * HD / 32;   // 72 and 96 Q8 blocks
    I(&c->xh, (size_t) PCH * nbE * 8); I(&c->xl, (size_t) PCH * nbE * 8); A(&c->sh, (size_t) PCH * nbE); A(&c->sl, (size_t) PCH * nbE);
    I(&c->toks, PCH); I(&c->pos, PCH); I(&c->pos0, 1);
    I(&c->ids_c, PCH * NUSED); I(&c->cnt, NEXP); I(&c->lists, NEXP * PCH);
    A(&c->wts_c, (size_t) PCH * NUSED); A(&c->logits_c, (size_t) PCH * NEXP);
    A(&c->sc_c, (size_t) PCH * 3 * (MAXSTATES + 1)); A(&c->inv_c, (size_t) PCH * (MAXSTATES + 1)); A(&c->hcat, (size_t) PCH * 2 * E);
    A(&c->r64, (size_t) PCH * 64); A(&c->mixed_c, (size_t) PCH * E);
    CHECK(cudaMalloc(&c->qxm, (size_t) 3 * PCH * 16 * (E / 32) * sizeof(int))); CHECK(cudaMalloc(&c->qsxm, (size_t) 3 * PCH * 2 * (E / 32) * sizeof(float)));
    CHECK(cudaMalloc(&c->vnorm, (size_t) PCH * E * sizeof(float))); CHECK(cudaMalloc(&c->vlog, (size_t) PCH * NVOCAB_PAD * sizeof(float)));
    CHECK(cudaMalloc(&c->qxo, (size_t) PCH * 16 * (NH * HD / 32) * sizeof(int))); CHECK(cudaMalloc(&c->qsxo, (size_t) PCH * 2 * (NH * HD / 32) * sizeof(float)));
    A(&c->Kconv_c, (size_t) PCH * NKV * HD); A(&c->Vconv_c, (size_t) PCH * NKV * HD); A(&c->dynk_c, (size_t) PCH * 32);
    A(&c->dynv_c, (size_t) PCH * 32); A(&c->Qc_c, (size_t) PCH * NH * HD); A(&c->Rc_c, (size_t) PCH * NH * NREL);
    A(&c->states_c, (size_t) PCH * (MAXSTATES + 1) * E);
    CHECK(cudaMalloc(&c->qh_c, (size_t) PCH * NUSED * E)); CHECK(cudaMalloc(&c->ql_c, (size_t) PCH * NUSED * E));
    CHECK(cudaMalloc(&c->qs1_c, (size_t) PCH * NUSED * (E / 32) * sizeof(float)));
    A(&c->O_c, (size_t) PCH * NH * HD); A(&c->sinks_c, (size_t) PCH * NH); A(&c->attn_part_c, (size_t) PCH * NH * ASPNMAX * 130); A(&c->attn_part_pc, (size_t) PCH * NH * ASPLIT * 130); A(&c->xf_c, (size_t) PCH * E); A(&c->ffin_c, (size_t) PCH * E);
    A(&c->moe_c, (size_t) PCH * E);
    A(&c->gu_c, (size_t) PCH * NUSED * 2 * FFN); A(&c->hbuf_c, (size_t) PCH * NUSED * FFN); A(&c->dn_c, (size_t) PCH * NUSED * E);
    CHECK(cudaMalloc(&c->x16c, (size_t) PCH * 2 * E * sizeof(uint16_t)));
    CHECK(cudaMalloc(&c->h16c, (size_t) PCH * NUSED * 2 * FFN * sizeof(uint16_t)));
    I(&c->xhg, (size_t) PCH * nbG * 8); I(&c->xlg, (size_t) PCH * nbG * 8); A(&c->shg, (size_t) PCH * nbG); A(&c->slg, (size_t) PCH * nbG);
    q8_imma_set_attr<1>(); q8_imma_set_attr<2>(); q8_imma_set_attr<4>(); q8_imma_set_attr<8>();
    proj_splitk_buf();   // allocate the split-K partials before any graph capture
    g_chunk = c;
    return c;
}


// ---- chunk-batched kernels: one launch for all M tokens; blockIdx.y (or .z) = token. Each token reads and writes
// its own slice (strides passed in), so no state is shared between tokens of the chunk.
constexpr int MSTAT = MAXSTATES + 1;
__global__ void k_mix_scores_b(const float * __restrict__ hb, long hs, int nhead, const float * __restrict__ tb, long ts,
                               const float * __restrict__ q, int nq, float * __restrict__ scb, long ss,
                               float * __restrict__ invb, long is, int S, int E, float eps) {
    __shared__ float red[4][32];
    const int st = blockIdx.x, t = blockIdx.y;
    const float * in = st < nhead ? hb + (size_t) t * hs + (size_t) st * E : tb + (size_t) t * ts;
    float * scores = scb + (size_t) t * ss;
    float * inv_out = invb + (size_t) t * is;
    float ss2 = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
    float v[RMS_NV];
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) { const int i = threadIdx.x + 256 * j; v[j] = (i < E) ? in[i] : 0.0f; }
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) {
        const int i = threadIdx.x + 256 * j;
        if (i < E) {
            ss2 += v[j] * v[j];
            d0 += v[j] * q[i];
            if (nq > 1) d1 += v[j] * q[E + i];
            if (nq > 2) d2 += v[j] * q[2 * E + i];
        }
    }
    const float inv = rsqrtf(block_sum(ss2, red[3]) / E + eps);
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
__global__ void k_mix_out_b(const float * __restrict__ hb, long hs, int nhead, const float * __restrict__ tb, long ts,
                            const float * __restrict__ scb, long ss, const float * __restrict__ invb, long is,
                            float * __restrict__ outb, long os, int S, int E) {
    const int qi = blockIdx.y, t = blockIdx.z;
    const float * sc = scb + (size_t) t * ss + qi * S;
    const float * inv = invb + (size_t) t * is;
    float m = sc[0];
    for (int s2 = 1; s2 < S; ++s2) m = fmaxf(m, sc[s2]);
    float tot = 0.0f;
    for (int s2 = 0; s2 < S; ++s2) tot += expf(sc[s2] - m);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E) return;
    float a = 0.0f;
    for (int s2 = 0; s2 < S; ++s2) {
        const float p = expf(sc[s2] - m) / tot;
        const float * in = s2 < nhead ? hb + (size_t) t * hs + (size_t) s2 * E : tb + (size_t) t * ts;
        a += p * inv[s2] * in[i];
    }
    outb[(size_t) t * os + qi * E + i] = a;
}
// in3[t][j] = cur[t] for j = 0..2 (first layer)
__global__ void k_bcast3_b(const float * __restrict__ cur, float * __restrict__ in3, int E) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float v = cur[(size_t) t * E + i];
        for (int j = 0; j < 3; ++j) in3[((size_t) t * 3 + j) * E + i] = v;
    }
}
// rows 1 and 2 of in3[t] := row 0 (sliding-window layers)
__global__ void k_copy_row0_b(float * __restrict__ in3, int E) {
    const int t = blockIdx.x;
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        const float v = in3[((size_t) t * 3) * E + i];
        in3[((size_t) t * 3 + 1) * E + i] = v;
        in3[((size_t) t * 3 + 2) * E + i] = v;
    }
}
// hcat[t] = [rms(cur[t]); rms(msg[t])]   (grid (2, M))
__global__ void k_rms2_b(const float * __restrict__ a0, long as_, const float * __restrict__ b0, long bs,
                         float * __restrict__ hcat, int n, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.y;
    const float * in = (blockIdx.x ? b0 + (size_t) t * bs : a0 + (size_t) t * as_);
    float * o = hcat + (size_t) t * 2 * n + (size_t) blockIdx.x * n;
    float v[RMS_NV], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) { const int i = threadIdx.x + 256 * j; v[j] = (i < n) ? in[i] : 0.0f; ss += v[j] * v[j]; }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / n + eps);
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) { const int i = threadIdx.x + 256 * j; if (i < n) o[i] = v[j] * inv; }
}
// r[t][row] = W[row] . hcat[t]   (grid (64, M))
__global__ void gemv_f32_row8_b(const float * __restrict__ W, const float * __restrict__ hcat, float * __restrict__ r64, int K) {
    __shared__ float red[8];
    const int row = blockIdx.x, t = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float4 * w4 = reinterpret_cast<const float4 *>(W + (size_t) row * K);
    const float4 * x4 = reinterpret_cast<const float4 *>(hcat + (size_t) t * K);
    float acc = 0.0f;
    for (int k = warp * 32 + lane; k < K / 4; k += 256) {
        const float4 a = __ldg(w4 + k), b = __ldg(x4 + k);
        acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s2 = 0.0f;
        for (int i = 0; i < 8; ++i) s2 += red[i];
        r64[(size_t) t * 64 + row] = s2;
    }
}
// out[t] = (1 - tanh f) * cur[t] + tanh g * msg[t]   (grid ((E*32+255)/256, M))
__global__ void k_ctrl_gf_b(const float * __restrict__ curb, long cs, const float * __restrict__ msgb, long ms,
                            const float * __restrict__ G, const float * __restrict__ F, const float * __restrict__ r64,
                            float * __restrict__ outb, long os, int E) {
    const int t = blockIdx.y;
    const int i = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    if (i >= E) return;
    const float * r = r64 + (size_t) t * 64;
    const float r0 = r[lane], r1 = r[lane + 32];
    const float * gr = G + (size_t) i * 64;
    const float * fr = F + (size_t) i * 64;
    float g = gr[lane] * r0 + gr[lane + 32] * r1;
    float f = fr[lane] * r0 + fr[lane + 32] * r1;
    for (int off = 16; off > 0; off >>= 1) {
        g += __shfl_xor_sync(0xffffffffu, g, off);
        f += __shfl_xor_sync(0xffffffffu, f, off);
    }
    if (lane == 0) {
        const float cur = curb[(size_t) t * cs + i], msg = msgb[(size_t) t * ms + i];
        outb[(size_t) t * os + i] = (1.0f - tanhf(f)) * cur + tanhf(g) * msg;
    }
}
// out[t] = rms(in[t]) * w   (grid M)
__global__ void k_rms_b(const float * __restrict__ inb, long is, const float * __restrict__ w, float * __restrict__ outb,
                        long os, int n, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x;
    const float * in = inb + (size_t) t * is;
    float v[RMS_NV], ss = 0.0f;
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) { const int i = threadIdx.x + 256 * j; v[j] = (i < n) ? in[i] : 0.0f; ss += v[j] * v[j]; }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / n + eps);
#pragma unroll
    for (int j = 0; j < RMS_NV; ++j) { const int i = threadIdx.x + 256 * j; if (i < n) outb[(size_t) t * os + i] = v[j] * inv * w[i]; }
}

// batched RMSNorm of the three attention inputs of all tokens: in3[t][j] -> out_j[t]
__global__ void k_rms_batch3(const float * __restrict__ in3, const float * __restrict__ w0, const float * __restrict__ w1,
                             const float * __restrict__ w2, float * __restrict__ o0, float * __restrict__ o1,
                             float * __restrict__ o2, int n, float eps) {
    __shared__ float red[32];
    const int t = blockIdx.x, j = blockIdx.y;
    const float * a = in3 + ((size_t) t * 3 + j) * n;
    const float * w = j == 0 ? w0 : (j == 1 ? w1 : w2);
    float * o = (j == 0 ? o0 : (j == 1 ? o1 : o2)) + (size_t) t * n;
    float v[RMS_NV], ss = 0.0f;
#pragma unroll
    for (int k = 0; k < RMS_NV; ++k) { const int i = threadIdx.x + 256 * k; v[k] = (i < n) ? a[i] : 0.0f; ss += v[k] * v[k]; }
    ss = block_sum(ss, red);
    const float inv = rsqrtf(ss / n + eps);
#pragma unroll
    for (int k = 0; k < RMS_NV; ++k) { const int i = threadIdx.x + 256 * k; if (i < n) o[i] = v[k] * inv * w[i]; }
}

// Chunk projection mode. Default: IMMA (int8 tensor cores, two-limb activations) for chunks of >= 4 tokens, which is
// close to but not bitwise equal to the decode GEMV. MIKASA_EXACT=1 keeps the decode-identical GEMV everywhere.
static bool chunk_exact_mode() { static const bool e = std::getenv("MIKASA_EXACT") != nullptr; return e; }
static bool chunk_use_imma(int M) { return !chunk_exact_mode() && M >= 4; }
static float * proj_splitk_buf() {   // [S][PCH][NH*HD] fp32 partials (S <= 6, N <= NH*HD)
    static float * buf = nullptr;
    if (!buf) CHECK(cudaMalloc(&buf, (size_t) 6 * PCH * NH * HD * sizeof(float)));
    return buf;
}
static void proj_imma(const int8_t * qs, const __half * sc, const int * xh, const int * xl, const float * sh, const float * sl,
                      float * y, int K, int N, int M, cudaStream_t s) {
    const int S = (K / 32 / IMMA2_KC) % 6 == 0 ? 6 : 1;   // split-K: 6 K ranges (more blocks, same fixed-order sum)
    if (S > 1) {
        float * part = proj_splitk_buf();
        q8_imma_dispatch(qs, sc, xh, xl, sh, sl, y, K, N, M, S, part, s);
        q8_splitk_reduce<<<(M * N + 255) / 256, 256, 0, s>>>(part, y, M * N, S);
    } else {
        q8_imma_dispatch(qs, sc, xh, xl, sh, sl, y, K, N, M, 1, nullptr, s);
    }
}

// One Q8 projection of the chunk: x [M][K] -> y [M][N]. IMMA over all tokens, or per-token dp4a GEMVs (debug).
static void chunk_proj(const int8_t * qs, const __half * sc, const float * x, float * y, int K, int N, int M,
                       int * xh, int * xl, float * sh, float * sl, cudaStream_t s) {
    static const bool dp4a = std::getenv("MIKASA_CHUNK_DP4A") != nullptr;
    if (dp4a) {
        for (int tt = 0; tt < M; ++tt) launch_gemv_q8(qs, sc, x + (size_t) tt * K, y + (size_t) tt * N, K, N, s);
        return;
    }
    if (!std::getenv("MIKASA_PROJ_IMMA")) {   // default: decode-identical GEMV for every chunk length (exact across M)   // few tokens (verify / small chunks): weights read once, decode-identical per-token arithmetic
        gemv_q8_tokens<2, 3><<<(N + 7) / 8, 128, 0, s>>>(qs, sc, x, y, K, N, M);
        return;
    }
    q8m_quant<<<M, 128, 0, s>>>(x, K, xh, xl, sh, sl);
    proj_imma(qs, sc, xh, xl, sh, sl, y, K, N, M, s);
}


// attention-residual mix over the chunk: out[t][qi] = sum_s softmax(score) * inv * state_s  (states: blocks[t][0..nhead), cur[t])
static void chunk_mix(Chunk * c, const float * query, int nq, float * outb, long os, int nhead, int M, cudaStream_t s) {
    const int S = nhead + 1;
    k_mix_scores_b<<<dim3(S, M), 256, 0, s>>>(c->blk, (long) PBLK * E, nhead, c->cur, (long) E, query, nq, c->sc_c, 3 * MSTAT,
                                              c->inv_c, MSTAT, S, E, RMS_EPS);
    k_mix_out_b<<<dim3((E + 255) / 256, nq, M), 256, 0, s>>>(c->blk, (long) PBLK * E, nhead, c->cur, (long) E, c->sc_c,
                                                             3 * MSTAT, c->inv_c, MSTAT, outb, os, S, E);
}
// loop control over the chunk: out[t] = (1 - tanh f) * cur[t] + tanh g * msg[t]   (module j of the model)
static void chunk_ctrl(Chunk * c, const Phys & P, int module, const float * curb, long cs, const float * msgb, long ms,
                       float * outb, long os, int M, cudaStream_t s) {
    k_rms2_b<<<dim3(2, M), 256, 0, s>>>(curb, cs, msgb, ms, c->hcat, E, RMS_EPS);
    gemv_f32_row8_b<<<dim3(64, M), 256, 0, s>>>(P.loop_down[module], c->hcat, c->r64, 2 * E);
    k_ctrl_gf_b<<<dim3((E * 32 + 255) / 256, M), 256, 0, s>>>(curb, cs, msgb, ms, P.loop_gain[module], P.loop_forget[module],
                                                              c->r64, outb, os, E);
}
static const int MSG_SLOT[4] = {0, 2, 3, 1};   // msgs_ptr(j) = msgs + MSG_SLOT[j] * E

// rebind the per-token scratch/state pointers of the engine to token t of the chunk
static void chunk_bind(Engine & g, Chunk * c, int t) {
    g.cur = c->cur + (size_t) t * E;
    g.prelude_cur = c->prelude + (size_t) t * E;
    g.bank_last = c->bank_last + (size_t) t * E;
    g.blocks_buf = c->blk + (size_t) t * PBLK * E;
    g.bank_buf = c->bank + (size_t) t * PBLK * E;
    g.inbuf = c->in3 + (size_t) t * 3 * E;
    g.xw = c->xw + (size_t) t * E; g.x1 = c->x1 + (size_t) t * E; g.x2 = c->x2 + (size_t) t * E;
    g.Qv = c->Qv + (size_t) t * NH * HD; g.G = c->G + (size_t) t * NH * HD; g.R0 = c->R0 + (size_t) t * NH * NREL;
    g.K0 = c->K0 + (size_t) t * NKV * HD; g.V0 = c->V0 + (size_t) t * NKV * HD;
    g.gated = c->gated + (size_t) t * NH * HD; g.attn_o = c->attn_o + (size_t) t * E;
    g.msgs = c->msgs + (size_t) t * 4 * E;   // loop messages live from phase A to phase C of the same token
    g.pos_dev = c->pos + t;
    g.ids = c->ids_c + t * NUSED; g.wts = c->wts_c + t * NUSED; g.xf = c->xf_c + (size_t) t * E;
    g.ffn_inp = c->ffin_c + (size_t) t * E; g.gu = c->gu_c + (size_t) t * NUSED * 2 * FFN;
    g.hbuf = c->hbuf_c + (size_t) t * NUSED * FFN; g.dn = c->dn_c + (size_t) t * NUSED * E;
    g.nb = c->nb_t[t]; g.prelude_nb = c->prelude_nb_t[t]; g.bank_nb = c->bank_nb_t[t];
    g.Kconv = c->Kconv_c + (size_t) t * NKV * HD; g.Vconv = c->Vconv_c + (size_t) t * NKV * HD;
    g.dynk = c->dynk_c + (size_t) t * 32; g.dynv = c->dynv_c + (size_t) t * 32;
    g.Qc = c->Qc_c + (size_t) t * NH * HD; g.Rc = c->Rc_c + (size_t) t * NH * NREL; g.O = c->O_c + (size_t) t * NH * HD;
    g.sinks = c->sinks_c + (size_t) t * NH;
}
static void chunk_unbind(Engine & g, Chunk * c, int t) {
    c->nb_t[t] = g.nb; c->prelude_nb_t[t] = g.prelude_nb; c->bank_nb_t[t] = g.bank_nb;
}

// Prefill of tokens toks[0..M) at positions pos0..pos0+M-1 (M <= PCH). Leaves conv states and KV as the
// sequential path would, and returns the greedy next token after the last one.

// ---- chunk-wide NVFP4 experts: each expert's weights are read once per chunk for all tokens routed to it.
// The MMA's eight B columns hold four tokens x (hi, lo) limbs: column c = token group*4 + c/2, limb c%2.
constexpr int UGRP = PCH / 4;   // token groups of four per expert (up to PCH tokens per expert)
#ifndef UQG
#define UQG 4                      // token groups per block (grid z); lower registers, more blocks
#endif
// token groups of 4 pairs per expert that can exist for M tokens (an expert is picked at most once per token),
// grouped UQG per block: grid z for the union kernels (M = 128 gives UGRP / UQG as before)
static int zgroups(int M) { return std::max(1, ((M + 3) / 4 + UQG - 1) / UQG); }

// ids: [M][NUSED] expert of each (token, slot). lists[e][*]: pair index tok*NUSED+slot routed to expert e.
// blockDim 256 (a 1024-thread launch of this kernel is rejected: the register count does not fit); loop over the pairs
__global__ void k_build_lists(const int * __restrict__ ids, int M, int * __restrict__ cnt, int * __restrict__ lists) {
    if (threadIdx.x < NEXP) cnt[threadIdx.x] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < M * NUSED; i += blockDim.x) {
        const int e = ids[i];
        const int pos = atomicAdd(&cnt[e], 1);
        lists[e * PCH + pos] = i;
    }
}

// x [M][E] fp32 -> x16 [M][2][E]: hi and lo FP16 limbs per token (the gate/up B input)
__global__ void k_f16_limbs_tok(const float * __restrict__ x, int n, uint16_t * __restrict__ x16) {
    const int tok = blockIdx.x;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = x[(size_t) tok * n + i];
        const __half hi = __float2half(v);
        x16[((size_t) tok * 2 + 0) * n + i] = __half_as_ushort(hi);
        x16[((size_t) tok * 2 + 1) * n + i] = __half_as_ushort(__float2half(v - __half2float(hi)));
    }
}

// gate/up for all (token, slot) pairs of an expert: gu[pair][2F] raw sums (gate rows then up rows), like mk_gateup_raw
template <int SPLIT, int QG>
__global__ void __launch_bounds__(SPLIT * 32) mk_gateup_union(const uint8_t * __restrict__ base, size_t per, size_t off,
                                                            int C, int F, const uint16_t * __restrict__ x16,
                                                            const int * __restrict__ cnt, const int * __restrict__ lists,
                                                            float * __restrict__ gu) {
    __shared__ float2 part[SPLIT][QG][4][8];
    const int e = blockIdx.y;
    const int n = cnt[e];
    if (n == 0) return;
    const int qb0 = blockIdx.z * QG;                 // this block's token groups: [qb0, qb0+QG)
    if (qb0 * 4 >= n) return;
    const int G = min(QG, (n + 3) / 4 - qb0);
    const int lane = threadIdx.x & 31, split = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int K = C, nk = K / 64;
    const size_t rb = (size_t) (K / 64) * 36;
    const uint8_t * a = base + (size_t) e * per + (size_t) (blockIdx.x * 8 + g) * rb;
    const uint8_t * b = a + off;
    float v[QG][4];
#pragma unroll
    for (int q = 0; q < QG; ++q) v[q][0] = v[q][1] = v[q][2] = v[q][3] = 0.0f;
    // this lane's B column: g = token group offset (g >> 1), limb (g & 1)
    int pair[UGRP];
#pragma unroll
    for (int q = 0; q < QG; ++q) {
        const int idx = (qb0 + q) * 4 + (g >> 1);
        pair[q] = (q < G && idx < n) ? lists[e * PCH + idx] : -1;
    }
    const int limb = g & 1;
    MkStep cur = mk_step_load(a, b, split, t);
    for (int k = split; k < nk; k += SPLIT) {
        MkStep nxt = cur;
        if (k + SPLIT < nk) nxt = mk_step_load(a, b, k + SPLIT, t);
        const uint32_t sa = mk_ue4m3_h2((cur.sa >> (8 * t)) & 0xFFu), sb = mk_ue4m3_h2((cur.sb >> (8 * t)) & 0xFFu);
        const uint32_t wa[2] = {cur.wa0, cur.wa1}, wb[2] = {cur.wb0, cur.wb1};
#pragma unroll
        for (int q = 0; q < QG; ++q) {
            if (q >= G) break;
            uint32_t xx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (pair[q] >= 0) {
                const int tok = pair[q] / NUSED;
                const uint4 * xp = reinterpret_cast<const uint4 *>(x16 + ((size_t) tok * 2 + limb) * K) + 2 * t;
                const uint4 x0 = __ldg(xp + k * 8), x1 = __ldg(xp + k * 8 + 1);
                xx[0] = x0.x; xx[1] = x0.y; xx[2] = x0.z; xx[3] = x0.w; xx[4] = x1.x; xx[5] = x1.y; xx[6] = x1.z; xx[7] = x1.w;
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint32_t qa = wa[m >> 1] >> (16 * (m & 1)), qb = wb[m >> 1] >> (16 * (m & 1));
                const uint32_t af[4] = {mk_nv_pair_h2(qa, sa), mk_nv_pair_h2(qb, sb), mk_nv_pair_h2(qa >> 4, sa),
                                        mk_nv_pair_h2(qb >> 4, sb)};
                mk_mma16816(v[q], af, xx[m], xx[4 + m]);
            }
        }
        cur = nxt;
    }
#pragma unroll
    for (int q = 0; q < QG; ++q)
        if (q < G && t * 0 == 0) {   // every lane holds token (q*4 + t) in columns 2t, 2t+1
            part[split][q][t][g] = make_float2(v[q][0] + v[q][1], v[q][2] + v[q][3]);
        }
    __syncthreads();
    // threads reduce the splits and write: pair q*4+t, rows blockIdx.x*8 + g (gate) and + F (up)
    for (int i = threadIdx.x; i < G * 4 * 8; i += SPLIT * 32) {
        const int q = i / 32, tt = (i / 8) % 4, gg = i % 8;
        const int idx = (qb0 + q) * 4 + tt;
        if (idx >= n) continue;
        float2 tot = make_float2(0.0f, 0.0f);
        for (int s2 = 0; s2 < SPLIT; ++s2) { tot.x += part[s2][q][tt][gg].x; tot.y += part[s2][q][tt][gg].y; }
        const int p = lists[e * PCH + idx];
        const int r = blockIdx.x * 8 + gg;
        gu[(size_t) p * 2 * F + r] = tot.x;
        gu[(size_t) p * 2 * F + F + r] = tot.y;
    }
}

// down for all pairs of an expert: y[pair][C] from h16[pair][2][F] (limbs), like mk_down_raw
template <int SPLIT, int QG>
__global__ void __launch_bounds__(SPLIT * 32) mk_down_union(const uint8_t * __restrict__ base, size_t per, int C, int F,
                                                          const uint16_t * __restrict__ h16, const int * __restrict__ cnt,
                                                          const int * __restrict__ lists, float * __restrict__ y) {
    __shared__ float2 part[SPLIT][QG][4][8];
    const int e = blockIdx.y;
    const int n = cnt[e];
    if (n == 0) return;
    const int qb0 = blockIdx.z * QG;                 // this block's token groups: [qb0, qb0+QG)
    if (qb0 * 4 >= n) return;
    const int G = min(QG, (n + 3) / 4 - qb0);
    const int lane = threadIdx.x & 31, split = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const int K = F, nk = K / 64;
    const size_t rb = (size_t) (K / 64) * 36;
    const uint8_t * a = base + (size_t) e * per + (size_t) (blockIdx.x * 16 + g) * rb;
    const uint8_t * b = a + 8 * rb;
    float v[QG][4];
#pragma unroll
    for (int q = 0; q < QG; ++q) v[q][0] = v[q][1] = v[q][2] = v[q][3] = 0.0f;
    int pair[UGRP];
#pragma unroll
    for (int q = 0; q < QG; ++q) {
        const int idx = (qb0 + q) * 4 + (g >> 1);
        pair[q] = (q < G && idx < n) ? lists[e * PCH + idx] : -1;
    }
    const int limb = g & 1;
    MkStep cur = mk_step_load(a, b, split, t);
    for (int k = split; k < nk; k += SPLIT) {
        MkStep nxt = cur;
        if (k + SPLIT < nk) nxt = mk_step_load(a, b, k + SPLIT, t);
        const uint32_t sa = mk_ue4m3_h2((cur.sa >> (8 * t)) & 0xFFu), sb = mk_ue4m3_h2((cur.sb >> (8 * t)) & 0xFFu);
        const uint32_t wa[2] = {cur.wa0, cur.wa1}, wb[2] = {cur.wb0, cur.wb1};
#pragma unroll
        for (int q = 0; q < QG; ++q) {
            if (q >= G) break;
            uint32_t xx[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            if (pair[q] >= 0) {
                const uint4 * xp = reinterpret_cast<const uint4 *>(h16 + ((size_t) pair[q] * 2 + limb) * K) + 2 * t;
                const uint4 x0 = __ldg(xp + k * 8), x1 = __ldg(xp + k * 8 + 1);
                xx[0] = x0.x; xx[1] = x0.y; xx[2] = x0.z; xx[3] = x0.w; xx[4] = x1.x; xx[5] = x1.y; xx[6] = x1.z; xx[7] = x1.w;
            }
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const uint32_t qa = wa[m >> 1] >> (16 * (m & 1)), qb = wb[m >> 1] >> (16 * (m & 1));
                const uint32_t af[4] = {mk_nv_pair_h2(qa, sa), mk_nv_pair_h2(qb, sb), mk_nv_pair_h2(qa >> 4, sa),
                                        mk_nv_pair_h2(qb >> 4, sb)};
                mk_mma16816(v[q], af, xx[m], xx[4 + m]);
            }
        }
        cur = nxt;
    }
#pragma unroll
    for (int q = 0; q < QG; ++q)
        if (q < G) part[split][q][t][g] = make_float2(v[q][0] + v[q][1], v[q][2] + v[q][3]);
    __syncthreads();
    for (int i = threadIdx.x; i < G * 4 * 8; i += SPLIT * 32) {
        const int q = i / 32, tt = (i / 8) % 4, gg = i % 8;
        const int idx = (qb0 + q) * 4 + tt;
        if (idx >= n) continue;
        float2 tot = make_float2(0.0f, 0.0f);
        for (int s2 = 0; s2 < SPLIT; ++s2) { tot.x += part[s2][q][tt][gg].x; tot.y += part[s2][q][tt][gg].y; }
        const int p = lists[e * PCH + idx];
        const int r = blockIdx.x * 16 + gg;
        y[(size_t) p * C + r] = tot.x;
        y[(size_t) p * C + r + 8] = tot.y;
    }
}

__global__ void k_chunk_pos(int * pos, const int * pos0, int M) {
    const int tt = threadIdx.x;
    if (tt < M) pos[tt] = *pos0 + tt;
}

struct ScratchPtrs {
    float *cur, *prelude_cur, *bank_last, *blocks_buf, *bank_buf, *inbuf, *xw, *x1, *x2, *Qv, *G, *R0, *K0, *V0, *gated, *attn_o, *msgs;
    float *xf, *ffn_inp, *gu, *hbuf, *dn, *wts; int *ids;
};
static int prefill_chunk_impl(Engine & g, const int * toks, int M, int pos0, cudaStream_t s);
// The decode graph captured the scratch pointers of the engine; chunk binding must not leak into it.
// The chunk body is captured once per chunk length M into a CUDA graph; tokens and the first position are device inputs.
static std::map<int, cudaGraphExec_t> g_chunk_graphs;
static int prefill_chunk(Engine & g, const int * toks, int M, int pos0, cudaStream_t s) {
    Chunk * c = chunk_alloc();
    CHECK(cudaMemcpy(c->toks, toks, M * sizeof(int), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(c->pos0, &pos0, sizeof(int), cudaMemcpyHostToDevice));
    ScratchPtrs sv{g.cur, g.prelude_cur, g.bank_last, g.blocks_buf, g.bank_buf, g.inbuf, g.xw, g.x1, g.x2,
                   g.Qv, g.G, g.R0, g.K0, g.V0, g.gated, g.attn_o, g.msgs, g.xf, g.ffn_inp, g.gu, g.hbuf, g.dn, g.wts, g.ids};
    int * pos_sv = g.pos_dev;
    float * const sv_b[8] = {g.Kconv, g.Vconv, g.dynk, g.dynv, g.Qc, g.Rc, g.O, g.sinks};
    auto restore_b = [&g, &sv_b]() { g.Kconv = sv_b[0]; g.Vconv = sv_b[1]; g.dynk = sv_b[2]; g.dynv = sv_b[3];
                                     g.Qc = sv_b[4]; g.Rc = sv_b[5]; g.O = sv_b[6]; g.sinks = sv_b[7]; };
    const int nb0 = g.nb, pnb0 = g.prelude_nb, bnb0 = g.bank_nb;
    // Graphs are captured for full chunks only: a graph per distinct length would pile up in GPU memory when the serve
    // loop feeds prompts of many lengths. Partial chunks run eagerly (same code, no graph).
    if (std::getenv("MIKASA_CHUNK_EAGER") || ((M != PCH && M > 8 && M != 16 && M != 32) && !std::getenv("MIKASA_GRAPH_ANY"))) {
        prefill_chunk_impl(g, toks, M, pos0, s);
        CHECK(cudaStreamSynchronize(s));
        if (g_verify_all) {   // per-position argmax of this chunk (computed into c->toks by prefill_chunk_impl)
            std::vector<int> vt(M);
            CHECK(cudaMemcpy(vt.data(), c->toks, M * sizeof(int), cudaMemcpyDeviceToHost));
            g_vtok.insert(g_vtok.end(), vt.begin(), vt.end());
        }
        int nx = -1; CHECK(cudaMemcpy(&nx, g.tok_dev, sizeof(int), cudaMemcpyDeviceToHost));
        g.cur = sv.cur; g.xf = sv.xf; g.ids = sv.ids; g.wts = sv.wts; g.gu = sv.gu; g.hbuf = sv.hbuf; g.dn = sv.dn;
        g.ffn_inp = sv.ffn_inp; g.prelude_cur = sv.prelude_cur; g.bank_last = sv.bank_last; g.blocks_buf = sv.blocks_buf;
        g.bank_buf = sv.bank_buf; g.inbuf = sv.inbuf; g.xw = sv.xw; g.x1 = sv.x1; g.x2 = sv.x2; g.Qv = sv.Qv; g.G = sv.G;
        g.R0 = sv.R0; g.K0 = sv.K0; g.V0 = sv.V0; g.gated = sv.gated; g.attn_o = sv.attn_o; g.msgs = sv.msgs; g.pos_dev = pos_sv;
        g.nb = nb0; g.prelude_nb = pnb0; g.bank_nb = bnb0;
        restore_b();
        return nx;
    }
    const int gkey = M + (g_verify_all ? 1000 : 0);   // verification graphs include the per-position head
    auto it = g_chunk_graphs.find(gkey);
    if (it == g_chunk_graphs.end()) {
        CHECK(cudaStreamSynchronize(s));
        CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        prefill_chunk_impl(g, toks, M, pos0, s);     // host logic runs now; the launches are recorded
        cudaGraph_t gr;
        CHECK(cudaStreamEndCapture(s, &gr));
        cudaGraphExec_t ex;
        CHECK(cudaGraphInstantiate(&ex, gr, nullptr, nullptr, 0));
        CHECK(cudaGraphDestroy(gr));
        it = g_chunk_graphs.emplace(gkey, ex).first;
    }
    g.cur = sv.cur; g.prelude_cur = sv.prelude_cur; g.bank_last = sv.bank_last; g.blocks_buf = sv.blocks_buf;
    g.bank_buf = sv.bank_buf; g.inbuf = sv.inbuf; g.xw = sv.xw; g.x1 = sv.x1; g.x2 = sv.x2; g.Qv = sv.Qv; g.G = sv.G;
    g.R0 = sv.R0; g.K0 = sv.K0; g.V0 = sv.V0; g.gated = sv.gated; g.attn_o = sv.attn_o; g.msgs = sv.msgs;
    g.pos_dev = pos_sv;
    g.xf = sv.xf; g.ffn_inp = sv.ffn_inp; g.gu = sv.gu; g.hbuf = sv.hbuf; g.dn = sv.dn; g.wts = sv.wts; g.ids = sv.ids;
    g.nb = nb0; g.prelude_nb = pnb0; g.bank_nb = bnb0;
    restore_b();
    CHECK(cudaGraphLaunch(it->second, s));
    CHECK(cudaStreamSynchronize(s));
    if (g_verify_all) {   // per-position argmax of this chunk (written into c->toks by the graph)
        std::vector<int> vt(M);
        CHECK(cudaMemcpy(vt.data(), c->toks, M * sizeof(int), cudaMemcpyDeviceToHost));
        g_vtok.insert(g_vtok.end(), vt.begin(), vt.end());
    }
    int next = -1;
    CHECK(cudaMemcpy(&next, g.tok_dev, sizeof(int), cudaMemcpyDeviceToHost));
    return next;
}

static int prefill_chunk_impl(Engine & g, const int * toks, int M, int pos0, cudaStream_t s) {
    Chunk * c = chunk_alloc();
    k_chunk_pos<<<1, PCH, 0, s>>>(c->pos, c->pos0, M);
    // embedding per token into cur[t]
    for (int t = 0; t < M; ++t) {
        k_embed_q8_dev<<<(E + 255) / 256, 256, 0, s>>>(g.tok_embd.qs, g.tok_embd.sc, c->toks + t, E, g.emb);
        k_rms_rows<<<1, 256, 0, s>>>(g.emb, g.tok_norm, c->cur + (size_t) t * E, E, RMS_EPS);
        c->nb_t[t] = 0; c->prelude_nb_t[t] = 0; c->bank_nb_t[t] = 0;
    }
    for (int il = 0; il < NAPP; ++il) {
        const int ip = loop_layer(il);
        const Phys & P = g.phys[ip];
        const bool swa = app_is_swa(il);
        const bool in_core_range = il >= CORE_START && il < CORE_START + NPASS * (CORE_END - CORE_START);
        const int pass = in_core_range ? (il - CORE_START) / (CORE_END - CORE_START) : 0;
        const float * w0 = swa ? P.attn_norm : P.q_inp;
        const float * w1 = swa ? P.attn_norm : P.k_inp;
        const float * w2 = swa ? P.attn_norm : P.v_inp;

        // ----- phase A: per token only the bookkeeping and the loop-state mix (they touch the token's own slots);
        // then the attn-res mix and the loop control run batched over the chunk.
        const bool have_msgs = in_core_range && pass > 0;
        for (int t = 0; t < M; ++t) {
            chunk_bind(g, c, t);
            if (il == CORE_START) {
                g.prelude_nb = g.nb;
                CHECK(cudaMemcpyAsync(g.prelude_cur, g.cur, E * sizeof(float), cudaMemcpyDeviceToDevice, s));
            }
            if (in_core_range && pass > 0 && ip == CORE_START) {
                g.bank_nb = g.nb - (g.prelude_nb + 1);
                if (g.bank_nb > 0)
                    CHECK(cudaMemcpyAsync(g.bank_buf, g.blocks_buf + (size_t) (g.prelude_nb + 1) * E,
                                          (size_t) g.bank_nb * E * sizeof(float), cudaMemcpyDeviceToDevice, s));
                CHECK(cudaMemcpyAsync(g.bank_last, g.cur, E * sizeof(float), cudaMemcpyDeviceToDevice, s));
                g.nb = g.prelude_nb;
                CHECK(cudaMemcpyAsync(g.cur, g.prelude_cur, E * sizeof(float), cudaMemcpyDeviceToDevice, s));
            }
            chunk_unbind(g, c, t);
        }
        // loop-state mix over the chunk: states = bank rows + bank_last per token; two queries -> msgs slots (0,1), (2,3)
        if (have_msgs) {
            const int row = 2 * (ip - CORE_START);
            const int Sb = c->bank_nb_t[0] + 1;
            k_states_b<<<dim3(Sb, M), 256, 0, s>>>(c->bank, c->bank_last, c->states_c, Sb - 1, PBLK * E, E);
            const size_t hs = (size_t) (MAXSTATES + 1) * E;
            k_mix_scores_b<<<dim3(Sb, M), 256, 0, s>>>(c->states_c, hs, Sb, c->states_c, 0, g.loop_res_query + (size_t) row * E, 2,
                                                       c->sc_c, 3 * MSTAT, c->inv_c, MSTAT, Sb, E, RMS_EPS);
            k_mix_out_b<<<dim3((E + 255) / 256, 2, M), 256, 0, s>>>(c->states_c, hs, Sb, c->states_c, 0, c->sc_c, 3 * MSTAT,
                                                                   c->inv_c, MSTAT, c->msgs, 4 * E, Sb, E);
            k_mix_scores_b<<<dim3(Sb, M), 256, 0, s>>>(c->states_c, hs, Sb, c->states_c, 0, g.loop_kv_res_query + (size_t) row * E, 2,
                                                       c->sc_c, 3 * MSTAT, c->inv_c, MSTAT, Sb, E, RMS_EPS);
            k_mix_out_b<<<dim3((E + 255) / 256, 2, M), 256, 0, s>>>(c->states_c, hs, Sb, c->states_c, 0, c->sc_c, 3 * MSTAT,
                                                                   c->inv_c, MSTAT, c->msgs + 2 * E, 4 * E, Sb, E);
        }
        // attn-res block count is the same for every token of the chunk (it depends on the application only)
        const int nbA = c->nb_t[0];
        if (ip > 0) {
            chunk_mix(c, P.attn_res_query, swa ? 1 : 3, c->in3, 3 * E, nbA, M, s);   // rows: in3[t][j]
            if (swa) k_copy_row0_b<<<M, 256, 0, s>>>(c->in3, E);
        } else {
            k_bcast3_b<<<M, 256, 0, s>>>(c->cur, c->in3, E);
        }
        if (have_msgs)
            for (int j = 0; j < 3; ++j)
                chunk_ctrl(c, P, j, c->in3 + (size_t) j * E, 3 * E, c->msgs + (size_t) MSG_SLOT[j] * E, 4 * E,
                           c->in3 + (size_t) j * E, 3 * E, M, s);
        // ----- batched RMSNorm + IMMA projections (wq, wgate, wrel on xw; wk on x1; wv on x2)
        if (std::getenv("MIKASA_CHUNK_RMS1")) {   // debug: the batched norm one token at a time
            for (int tt = 0; tt < M; ++tt)
                k_rms_batch3<<<dim3(1, 3), 256, 0, s>>>(c->in3 + (size_t) tt * 3 * E, w0, w1, w2, c->xw + (size_t) tt * E,
                                                        c->x1 + (size_t) tt * E, c->x2 + (size_t) tt * E, E, RMS_EPS);
        } else {
            k_rms_batch3<<<dim3(M, 3), 256, 0, s>>>(c->in3, w0, w1, w2, c->xw, c->x1, c->x2, E, RMS_EPS);
        }
        if (chunk_use_imma(M)) {   // approximate, tensor-core path: one activation quantization per input, one IMMA per projection
            const int nbG_ = NH * HD / 32;
            q8m_quant<<<M, 128, 0, s>>>(c->xw, E, c->xh, c->xl, c->sh, c->sl);
            proj_imma(P.wq.qs, P.wq.sc, c->xh, c->xl, c->sh, c->sl, c->Qv, E, NH * HD, M, s);
            proj_imma(P.wgate.qs, P.wgate.sc, c->xh, c->xl, c->sh, c->sl, c->G, E, NH * HD, M, s);
            proj_imma(P.wrel.qs, P.wrel.sc, c->xh, c->xl, c->sh, c->sl, c->R0, E, NH * NREL, M, s);
            q8m_quant<<<M, 128, 0, s>>>(c->x1, E, c->xhg, c->xlg, c->shg, c->slg);
            proj_imma(P.wk.qs, P.wk.sc, c->xhg, c->xlg, c->shg, c->slg, c->K0, E, NKV * HD, M, s);
            q8m_quant<<<M, 128, 0, s>>>(c->x2, E, c->xh, c->xl, c->sh, c->sl);
            proj_imma(P.wv.qs, P.wv.sc, c->xh, c->xl, c->sh, c->sl, c->V0, E, NKV * HD, M, s);
            (void) nbG_;
        } else {
        {   // grouped projections: the three inputs are quantized once for all rows (k_q8_quant_xvm), then one launch
            // for wq/wgate/wrel (input xw) and one for wk/wv (inputs x1, x2); per-token arithmetic is the decode GEMV's
            const int nbq = E / 32;
            k_q8_quant_xvm<<<dim3(3, M), 128, 0, s>>>(c->xw, c->x1, c->x2, E, M, c->qxm, c->qsxm);
            Q8Group gq{}; gq.nj = 3; int tot = 0;
            const Q8Job jq[3] = {{P.wq.qs, P.wq.sc, c->xw, c->Qv, NH * HD, c->qxm, c->qsxm},
                                 {P.wgate.qs, P.wgate.sc, c->xw, c->G, NH * HD, c->qxm, c->qsxm},
                                 {P.wrel.qs, P.wrel.sc, c->xw, c->R0, NH * NREL, c->qxm, c->qsxm}};
            for (int i = 0; i < 3; ++i) { gq.j[i] = jq[i]; tot += (jq[i].N + 1) / 2; gq.warps_end[i] = tot; }
            if (M <= 8) gemv_q8g_pq<2, 3><<<(tot + 3) / 4, 128, 0, s>>>(gq, E, M);
            else gemv_q8g_tokens<2, 3><<<(tot + 3) / 4, 128, 0, s>>>(gq, E, M);   // long chunks: in-kernel quantization
            Q8Group gk{}; gk.nj = 2; tot = 0;
            const Q8Job jk[2] = {{P.wk.qs, P.wk.sc, c->x1, c->K0, NKV * HD, c->qxm + (size_t) M * 16 * nbq, c->qsxm + (size_t) M * 2 * nbq},
                                 {P.wv.qs, P.wv.sc, c->x2, c->V0, NKV * HD, c->qxm + (size_t) 2 * M * 16 * nbq, c->qsxm + (size_t) 2 * M * 2 * nbq}};
            for (int i = 0; i < 2; ++i) { gk.j[i] = jk[i]; tot += (jk[i].N + 1) / 2; gk.warps_end[i] = tot; }
            if (M <= 8) gemv_q8g_pq<2, 3><<<(tot + 3) / 4, 128, 0, s>>>(gk, E, M);
            else gemv_q8g_tokens<2, 3><<<(tot + 3) / 4, 128, 0, s>>>(gk, E, M);
        }
        }
        // ----- phase B: sinks and dynamic projections for all tokens (batched); conv states (a recurrence: token
        //       order); clip, KV write, scale, attention and combine for all tokens (batched). KV rows are written
        //       for the whole chunk before the reads: safe because the SWA ring has a chunk of margin over the
        //       window, and token t reads only keys <= pos_t.
        gemv_bf16_row9_b<<<dim3(NH, M), 256, 0, s>>>(P.sink_w, c->xw, c->sinks_c, E, NH);
        if (!swa) {
            gemv_bf16_row9_b<<<dim3(32, M), 256, 0, s>>>(P.kconv_proj, c->x1, c->dynk_c, E, 32);
            gemv_bf16_row9_b<<<dim3(32, M), 256, 0, s>>>(P.vconv_proj, c->x2, c->dynv_c, E, 32);
        }
        // conv over the chunk, one launch per kernel: a recurrence over tokens inside each thread
        if (swa) {
            k_conv_pair_par<<<dim3((NKV * HD + 255) / 256, M, 2), 256, 0, s>>>(c->K0, g.kstate[il], P.kconv, c->Kconv_c,
                                                                             c->V0, g.vstate[il], P.vconv, c->Vconv_c, NKV * HD, M);
            k_conv_state_seq<<<(NKV * HD + 255) / 256, 256, 0, s>>>(c->K0, g.kstate[il], NKV * HD, M);
            k_conv_state_seq<<<(NKV * HD + 255) / 256, 256, 0, s>>>(c->V0, g.vstate[il], NKV * HD, M);
        } else {
            k_conv4_dyn_seq<<<(NKV * HD + 255) / 256, 256, 0, s>>>(c->K0, g.kstate[il], P.kconv, c->dynk_c, c->Kconv_c, NKV * HD, M);
            k_conv4_dyn_seq<<<(NKV * HD + 255) / 256, 256, 0, s>>>(c->V0, g.vstate[il], P.vconv, c->dynv_c, c->Vconv_c, NKV * HD, M);
        }
        k_clip_qr_b<<<dim3(2 * NH, M), 128, 0, s>>>(c->Qv, P.q_clip, c->Qc_c, HD, QK_CLIP, c->R0, P.rel_clip, c->Rc_c, NREL,
                                                    REL_CLIP, NH);
        k_kclip_b<<<dim3(2 * NKV, M), 256, 0, s>>>(c->Kconv_c, g.kcache[il], QK_CLIP, c->Vconv_c, g.vcache[il], c->pos, NKV,
                                                   HD, RMS_EPS, g.bt, swa ? SWA_RING : (g_photon ? PH_RING : 0));
        if (!swa) {
            k_scale_tau_b<<<dim3((NH * HD + 255) / 256, M), 256, 0, s>>>(c->Qc_c, NH * HD, c->pos);
            k_scale_tau_b<<<dim3(1, M), 256, 0, s>>>(c->Rc_c, NH * NREL, c->pos);
        }
        if (g_photon && !swa) {   // compressed full layer: summaries of the groups that end in this chunk, window + summaries
            k_photon_summ_chunk<<<dim3(NKV, PCH / PH_C + 2), 128, 0, s>>>(g.kcache[il], g.vcache[il], c->pos, g.pw[il],
                                                                          g.psum_k[il], g.psum_v[il], M);
            k_attn_photon_chunk<<<dim3(NH, M, ASPLIT), 128, 0, s>>>(c->Qc_c, g.kcache[il], g.vcache[il], c->Rc_c, P.rel_bias,
                                                                    c->sinks_c, c->pos, g.psum_k[il], g.psum_v[il], c->attn_part_pc);
            k_attn_combine_pc<<<dim3(NH, M), 128, 0, s>>>(c->attn_part_pc, c->O_c, c->G, c->gated);
        } else {
        // causal attention over query tiles of 8 tokens (KV tiles shared by the tile)
        // causal attention: tensor-core tiles of 32 queries, key splits (partials), then merge with the sink and gate
        k_attn_mma2<<<dim3(NH, (M + 31) / 32, ASPNMAX), 128, 0, s>>>(c->Qc_c, g.kcache[il], g.vcache[il], c->Rc_c, P.rel_bias,
                                                                   c->sinks_c, c->pos, M, swa ? NSWA : 0, c->attn_part_c, g.bt,
                                                                   swa ? SWA_RING : 0);
        k_attn_combine_v<<<dim3(NH, M), HD, 0, s>>>(c->attn_part_c, c->O_c, c->G, c->gated, c->pos);
        }
        if ((std::getenv("MIKASA_DBG_P1") || std::getenv("MIKASA_OLD_ATTN")) && g_dbg_eager_chunk) {   // debug: new vs old attention on the same inputs
            static float * oPart = nullptr; static float * oO = nullptr; static float * oG = nullptr;
            if (!oPart) { CHECK(cudaMalloc(&oPart, (size_t) PCH * NH * ASPLIT * 130 * sizeof(float))); CHECK(cudaMalloc(&oO, (size_t) PCH * NH * HD * sizeof(float))); CHECK(cudaMalloc(&oG, (size_t) PCH * NH * HD * sizeof(float))); }
            k_attn_mma<<<dim3(NH, (M + 31) / 32, ASPLIT), 128, 0, s>>>(c->Qc_c, g.kcache[il], g.vcache[il], c->Rc_c, P.rel_bias, c->sinks_c, c->pos, M, swa ? NSWA : 0, oPart, g.bt, swa ? SWA_RING : 0);
            k_attn_combine_b<<<dim3(NH, M), HD, 0, s>>>(oPart, oO, c->G, oG);
            CHECK(cudaStreamSynchronize(s));
            std::vector<float> a1((size_t) M * NH * HD), a2((size_t) M * NH * HD);
            CHECK(cudaMemcpy(a1.data(), c->O_c, a1.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(a2.data(), oO, a2.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double mx = 0; for (size_t i = 0; i < a1.size(); ++i) mx = std::max(mx, (double) std::fabs(a1[i] - a2[i]));
            std::printf("DBG il %2d O max|new-old| %.3e  new[0] %.6f old[0] %.6f\n", il, mx, a1[0], a2[0]);
            if (std::getenv("MIKASA_OLD_ATTN")) CHECK(cudaMemcpyAsync(c->O_c, oO, (size_t) M * NH * HD * sizeof(float), cudaMemcpyDeviceToDevice, s));
        }
        // ----- wo over the chunk (IMMA)
        if (chunk_use_imma(M)) {
            q8m_quant<<<M, 128, 0, s>>>(c->gated, NH * HD, c->xhg, c->xlg, c->shg, c->slg);
            proj_imma(P.wo.qs, P.wo.sc, c->xhg, c->xlg, c->shg, c->slg, c->attn_o, NH * HD, E, M, s);
        } else
        {   // output projection: input quantized once for all rows, then the grouped GEMV over the pre-quantized limbs
            k_q8_quant_xvm<<<dim3(1, M), 128, 0, s>>>(c->gated, c->gated, c->gated, NH * HD, M, c->qxo, c->qsxo);
            Q8Group go{}; go.nj = 1;
            go.j[0] = Q8Job{P.wo.qs, P.wo.sc, c->gated, c->attn_o, E, c->qxo, c->qsxo};
            go.warps_end[0] = (E + 1) / 2;
            if (M <= 8) gemv_q8g_pq<2, 3><<<(go.warps_end[0] + 3) / 4, 128, 0, s>>>(go, NH * HD, M);
            else gemv_q8g_tokens<2, 3><<<(go.warps_end[0] + 3) / 4, 128, 0, s>>>(go, NH * HD, M);
        }
        // ----- phase C: per token residual and FFN input + router; then the experts for the whole chunk;
        //       then per token SwiGLU, down-sum and residual
        if (std::getenv("MIKASA_CHUNK_EAGER")) { CHECK(cudaStreamSynchronize(s)); std::printf("  il %d after C1\n", il); }
        // C1a: residual, block append and post-conv for the chunk (the conv is a recurrence in token order, done inside
        //      one launch). Every token of the chunk has the same block count (nb_t), so one index serves all tokens.
        {
            const bool blk_branch = (ip % BLOCK == 0);
            const int nb0 = c->nb_t[0];
            for (int t = 0; t < M; ++t) {   // host bookkeeping only: block count per token, as before
                chunk_bind(g, c, t);
                if (blk_branch) g.nb++;
                chunk_unbind(g, c, t);
            }
            if (blk_branch) k_blk_append<<<dim3((E + 255) / 256, M), 256, 0, s>>>(c->cur, c->blk, (long) PBLK * E, nb0, E);
            k_conv_res_par<<<dim3((E + 255) / 256, M), 256, 0, s>>>(c->attn_o, g.poststate[il], P.post_conv, c->cur, c->cur, c->ffin_c,
                                                                  E, M, blk_branch ? 0 : 1);
            k_conv_state_seq<<<(E + 255) / 256, 256, 0, s>>>(c->attn_o, g.poststate[il], E, M);
        }
        // C1b (batched): FFN attn-res mix, FFN loop control, RMSNorm -> xf for all tokens
        chunk_mix(c, P.ffn_res_query, 1, c->mixed_c, E, c->nb_t[0], M, s);
        if (have_msgs)
            chunk_ctrl(c, P, 3, c->mixed_c, E, c->msgs + (size_t) MSG_SLOT[3] * E, 4 * E, c->mixed_c, E, M, s);
        k_rms_b<<<M, 256, 0, s>>>(c->mixed_c, E, P.ffn_norm, c->xf_c, E, E, RMS_EPS);
        // router for all tokens of the chunk: one launch each (grid NEXP x M, then one block per token)
        gemv_f32_row9_b<<<dim3(NEXP, M), 256, 0, s>>>(P.router_w, c->xf_c, c->logits_c, E, NEXP);
        k_router_top8_b<<<M, NEXP, 0, s>>>(c->logits_c, P.exp_bias, c->ids_c, c->wts_c, W_SCALE);
        if (g_dbg_tok >= pos0 && g_dbg_tok < pos0 + M) {   // debug: router scores of the same token in the chunk path
            const int tt = g_dbg_tok - pos0;
            CHECK(cudaStreamSynchronize(s));
            std::vector<float> lr(NEXP), bs(NEXP); int ids8[NUSED];
            CHECK(cudaMemcpy(lr.data(), c->logits_c + (size_t) tt * NEXP, NEXP * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(ids8, c->ids_c + tt * NUSED, NUSED * sizeof(int), cudaMemcpyDeviceToHost));
            CHECK(cudaMemcpy(bs.data(), P.exp_bias, NEXP * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<std::pair<float,int>> sc; for (int e = 0; e < NEXP; ++e) sc.push_back({1.0f / (1.0f + std::exp(-lr[e])) + bs[e], e});
            std::sort(sc.rbegin(), sc.rend());
            std::printf("DBG chunk il %2d top8 %d %d %d %d %d %d %d %d  score8 %.6f score9 %.6f\n", il, ids8[0], ids8[1], ids8[2], ids8[3], ids8[4], ids8[5], ids8[6], ids8[7], sc[7].first, sc[8].first);
        }
        if (std::getenv("MIKASA_CHUNK_EAGER")) { CHECK(cudaStreamSynchronize(s)); std::printf("  il %d after C1done\n", il); }
#ifdef MIKASA_EXP_MMA
        k_build_lists<<<1, 256, 0, s>>>(c->ids_c, M, c->cnt, c->lists);
        if (P.exp_q8) {   // Q8 experts (last layers): int8 limbs of every token, then one dp4a launch for all pairs
            q8dp_run_union(P.gu_q8, P.gu_q8s, c->xf_c, E, M, E, 2304, c->cnt, c->lists, NUSED, c->gu_c, c->qh_c, c->ql_c, c->qs1_c, s);
        } else {   // C2: gate/up of every expert for the tokens routed to it (weights read once per chunk)
            k_f16_limbs_tok<<<M, 256, 0, s>>>(c->xf_c, E, c->x16c);
            mk_gateup_union<8, UQG><<<dim3(FFN / 8, NEXP, zgroups(M)), 256, 0, s>>>(P.gu_raw, (size_t) 2304 * (E / 64) * 36,
                                                                  (size_t) FFN * ((E / 64) * 36), E, FFN, c->x16c,
                                                                  c->cnt, c->lists, c->gu_c);
        }
#else
        for (int t = 0; t < M; ++t) {
            chunk_bind(g, c, t);
            launch_nvfp4_fused(P.gu_qs, P.gu_sc, g.xf, 0, g.gu, E, 2304, g.ids, NUSED, s);
            chunk_unbind(g, c, t);
        }
#endif
        if (std::getenv("MIKASA_CHUNK_EAGER")) { CHECK(cudaStreamSynchronize(s)); std::printf("  il %d after C2\n", il); }
        // C3: SwiGLU for all tokens and pairs in one launch
        k_situ_seq<<<dim3((FFN + 255) / 256, NUSED, M), 256, 0, s>>>(c->gu_c, P.gu_scale ? P.gu_scale : g.ones, c->ids_c, c->hbuf_c,
                                                                  SITU_BETA, SITU_LB);
        if (std::getenv("MIKASA_CHUNK_EAGER")) { CHECK(cudaStreamSynchronize(s)); std::printf("  il %d after C3\n", il); }
#ifdef MIKASA_EXP_MMA
        if (P.exp_q8) {   // down, Q8: the input of pair p is hbuf_c[p]
            q8dp_run_union(P.dn_q8, P.dn_q8s, c->hbuf_c, FFN, M * NUSED, FFN, E, c->cnt, c->lists, 1, c->dn_c, c->qh_c, c->ql_c, c->qs1_c, s);
        } else {   // C4: down of every expert for its (token, slot) pairs
            mk_f16_limbs_slots<<<(M * NUSED * FFN + 255) / 256, 256, 0, s>>>(c->hbuf_c, FFN, M * NUSED * FFN, c->h16c);
            mk_down_union<8, UQG><<<dim3(E / 16, NEXP, zgroups(M)), 256, 0, s>>>(P.dn_raw, (size_t) 2304 * (FFN / 64) * 36, E, FFN, c->h16c,
                                                               c->cnt, c->lists, c->dn_c);
        }
#else
        for (int t = 0; t < M; ++t) {
            chunk_bind(g, c, t);
            launch_nvfp4_fused(P.dn_qs, P.dn_sc, g.hbuf, FFN, g.dn, FFN, E, g.ids, NUSED, s);
            chunk_unbind(g, c, t);
        }
#endif
        if (std::getenv("MIKASA_CHUNK_EAGER")) { CHECK(cudaStreamSynchronize(s)); std::printf("  il %d after C4\n", il); }
        // C5: weighted expert sum and the post-MoE conv with residual, all tokens in one launch (token order inside)
        k_moe_acc_par<<<dim3((E + 255) / 256, M), 256, 0, s>>>(c->dn_c, P.dn_scale ? P.dn_scale : g.ones, c->ids_c, c->wts_c, c->moe_c, E, M);
        k_conv_res_par<<<dim3((E + 255) / 256, M), 256, 0, s>>>(c->moe_c, g.ffnstate[il], P.ffn_post_conv, c->ffin_c, c->cur, nullptr, E, M, 1);
        k_conv_state_seq<<<(E + 255) / 256, 256, 0, s>>>(c->moe_c, g.ffnstate[il], E, M);
        if (std::getenv("MIKASA_CHUNK_LAYERDUMP")) {   // debug: token 0 residual after each layer
            std::vector<float> h0(E);
            CHECK(cudaMemcpyAsync(h0.data(), c->cur, E * sizeof(float), cudaMemcpyDeviceToHost, s));
            CHECK(cudaStreamSynchronize(s));
            double ss = 0; for (int i = 0; i < E; ++i) ss += (double) h0[i] * h0[i];
            std::printf("  L%02d tok0 |cur| %.6f  [0..2] %.6f %.6f %.6f\n", il, std::sqrt(ss), h0[0], h0[1], h0[2]);
        }
    }
    if (std::getenv("MIKASA_CHUNK_DUMPCUR")) {   // debug: per-token residual stream at the end of the layers
        std::vector<float> h((size_t) M * E);
        CHECK(cudaMemcpyAsync(h.data(), c->cur, h.size() * sizeof(float), cudaMemcpyDeviceToHost, s));
        CHECK(cudaStreamSynchronize(s));
        for (int tt = 0; tt < M; ++tt) {
            double ss = 0; for (int i = 0; i < E; ++i) ss += (double) h[(size_t) tt * E + i] * h[(size_t) tt * E + i];
            std::printf("  tok %d (pos %d): |cur| %.6f  cur[0..2] %.6f %.6f %.6f\n", tt, pos0 + tt, std::sqrt(ss),
                        h[(size_t) tt * E], h[(size_t) tt * E + 1], h[(size_t) tt * E + 2]);
        }
    }
    // ----- output for the last token: its blocks and cur, then head
    const int t = M - 1;
    chunk_bind(g, c, t);
    mix_cur(g, g.output_res_query, 1, g.head_in, s);
    k_rms_rows9<<<1, 256, 0, s>>>(g.head_in, g.output_norm, g.xnorm, E, RMS_EPS);
    launch_gemv_q8(g.head.qs, g.head.sc, g.xnorm, g.logits, E, NVOCAB_PAD, s);
    k_softcap_cut<<<(NVOCAB + 255) / 256, 256, 0, s>>>(g.logits, NVOCAB, SOFTCAP);
    k_argmax<<<1, 1024, 0, s>>>(g.logits, NVOCAB, g.tok_dev, g.allow);
    if (g_verify_all) {   // verify mode: the head for every position; one GEMV over all rows (same arithmetic per row)
        float * vnorm = c->vnorm, * vlog = c->vlog;   // allocated in chunk_alloc (no allocation during graph capture)
        for (int tt = 0; tt < M; ++tt) {
            chunk_bind(g, c, tt);
            mix_cur(g, g.output_res_query, 1, g.head_in, s);
            k_rms_rows9<<<1, 256, 0, s>>>(g.head_in, g.output_norm, vnorm + (size_t) tt * E, E, RMS_EPS);
            chunk_unbind(g, c, tt);
        }
        gemv_q8_tokens<2, 3><<<(NVOCAB_PAD + 7) / 8, 128, 0, s>>>(g.head.qs, g.head.sc, vnorm, vlog, E, NVOCAB_PAD, M);
        for (int tt = 0; tt < M; ++tt) {
            k_softcap_cut<<<(NVOCAB + 255) / 256, 256, 0, s>>>(vlog + (size_t) tt * NVOCAB_PAD, NVOCAB, SOFTCAP);
            k_argmax<<<1, 1024, 0, s>>>(vlog + (size_t) tt * NVOCAB_PAD, NVOCAB, c->toks + tt, g.allow);
        }
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: inkling_model model.gguf outdir [--tokens a,b] [--gen N] [--reps N] [--dump]\n"); return 2; }
    const std::string outdir = argv[2];
    std::vector<int> toks = {371, 151451, 149879, 151194, 149884};
    int gen = 0, reps = 0, accept = 0;
    bool dump = false;
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--tokens-file") == 0 && i + 1 < argc) {   // long prompts: comma list in a file
            std::ifstream tf(argv[++i]);
            std::string all((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());
            toks.clear();
            std::stringstream ss(all);
            std::string item;
            while (std::getline(ss, item, ',')) if (!item.empty()) toks.push_back(std::atoi(item.c_str()));
        } else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            toks.clear();
            std::stringstream ss(argv[++i]);
            std::string item;
            while (std::getline(ss, item, ',')) toks.push_back(std::atoi(item.c_str()));
        } else if (std::strcmp(argv[i], "--gen") == 0 && i + 1 < argc) gen = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--reps") == 0 && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--dump") == 0) dump = true;
        else if (std::strcmp(argv[i], "--accept") == 0 && i + 1 < argc) accept = std::atoi(argv[++i]);
    }
    const int P = (int) toks.size();
    mkdir(outdir.c_str(), 0755);
    if (P + gen > g_ctxmax) { std::fprintf(stderr, "prompt + gen exceeds the context limit\n"); return 1; }

    Model m;
    m.f = gguf::open(argv[1]);
    Engine * en = build_engine(m);
    Engine & g = *en;
    std::printf("loaded model to GPU\n");
    cudaStream_t s;
    CHECK(cudaStreamCreate(&s));
    if (accept > 0) return run_accept_probe(g, toks, accept, outdir, s);
    if (accept < 0) {   // timing of one draft (1 loop) vs one full token, as CUDA graphs
        Dumper none0;
        for (int np : {NPASS, 1}) {
            g_npass = np;
            cudaGraph_t gg; cudaGraphExec_t ge;
            CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
            forward_token(g, none0, s);
            k_argmax<<<1, 1024, 0, s>>>(g.logits, NVOCAB, g.tok_dev, g.allow);
            CHECK(cudaStreamEndCapture(s, &gg));
            CHECK(cudaGraphInstantiate(&ge, gg, nullptr, nullptr, 0));
            set_pos_tok(g, 40, 13, s);
            for (int i = 0; i < 20; ++i) CHECK(cudaGraphLaunch(ge, s));
            CHECK(cudaStreamSynchronize(s));
            cudaEvent_t e0, e1; CHECK(cudaEventCreate(&e0)); CHECK(cudaEventCreate(&e1));
            CHECK(cudaEventRecord(e0, s));
            const int R = 100;
            for (int i = 0; i < R; ++i) CHECK(cudaGraphLaunch(ge, s));
            CHECK(cudaEventRecord(e1, s)); CHECK(cudaEventSynchronize(e1));
            float ms = 0; CHECK(cudaEventElapsedTime(&ms, e0, e1));
            std::printf("graph: %s pass = %.3f ms/token\n", np == NPASS ? "full (3 loops)" : "draft (1 loop)", ms / R);
        }
        g_npass = NPASS;
        return 0;
    }

    // one graph for every step: forward + argmax (position and token come from device memory)
    Dumper none;
    cudaGraph_t gr;
    CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    forward_token(g, none, s);
    k_argmax<<<1, 1024, 0, s>>>(g.logits, NVOCAB, g.tok_dev, g.allow);
    CHECK(cudaStreamEndCapture(s, &gr));
    cudaGraphExec_t exec;
    CHECK(cudaGraphInstantiate(&exec, gr, nullptr, nullptr, 0));
    if (std::getenv("MIKASA_SERVE")) {   // harness mode: stdin/stdout protocol, see serve_loop
        cudaStream_t ss; CHECK(cudaStreamCreate(&ss));
        return serve_loop(g, exec, ss);
    }

    // prompt pass (teacher forcing) through the graph; optional eager pass with dumps
    if (std::getenv("MIKASA_DBG_TOK")) g_dbg_tok = std::atoi(std::getenv("MIKASA_DBG_TOK"));
    const auto prefill_t0 = std::chrono::steady_clock::now();
    std::vector<float> logits_all;
    Dumper D;
    D.on = dump;
    if (dump) {
        for (int t = 0; t < P; ++t) {
            set_pos_tok(g, t, toks[t], s);
            g_dbg_pos = t;
            g_dbg_eager = true;
            forward_token(g, D, s);
            g_dbg_eager = false;
            k_argmax<<<1, 1024, 0, s>>>(g.logits, NVOCAB, g.tok_dev, g.allow);
            std::vector<float> lg(NVOCAB);
            CHECK(cudaMemcpy(lg.data(), g.logits, NVOCAB * sizeof(float), cudaMemcpyDeviceToHost));
            logits_all.insert(logits_all.end(), lg.begin(), lg.end());
        }
        mkdir(outdir.c_str(), 0755);
        for (auto & kv : D.data) {
            FILE * f = std::fopen((outdir + "/" + kv.first + ".bin").c_str(), "wb");
            std::fwrite(kv.second.data(), sizeof(float), kv.second.size(), f);
            std::fclose(f);
        }
        FILE * f = std::fopen((outdir + "/logits.bin").c_str(), "wb");
        std::fwrite(logits_all.data(), sizeof(float), logits_all.size(), f);
        std::fclose(f);
    } else if (std::getenv("MIKASA_CHUNK_CHECK")) {   // chunked vs sequential prefill: logits of the last prompt token
        std::vector<float> lc(NVOCAB), ls(NVOCAB);
        const int cm = std::getenv("MIKASA_CHUNK_M") ? std::atoi(std::getenv("MIKASA_CHUNK_M")) : PCH;
        for (int p0 = 0; p0 < P; p0 += cm) prefill_chunk(g, toks.data() + p0, std::min(cm, P - p0), p0, s);
        CHECK(cudaMemcpy(lc.data(), g.logits, NVOCAB * sizeof(float), cudaMemcpyDeviceToHost));
        reset_conv_state(g, s);
        for (int t2 = 0; t2 < P; ++t2) { set_pos_tok(g, t2, toks[t2], s); CHECK(cudaGraphLaunch(exec, s)); }
        CHECK(cudaStreamSynchronize(s));
        CHECK(cudaMemcpy(ls.data(), g.logits, NVOCAB * sizeof(float), cudaMemcpyDeviceToHost));
        double mx = 0, mean = 0; int ac = 0, as = 0;
        for (int i = 0; i < NVOCAB; ++i) { mx = std::max(mx, (double) std::fabs(lc[i] - ls[i])); mean += std::fabs(lc[i] - ls[i]); }
        for (int i = 0; i < NVOCAB; ++i) { if (lc[i] > lc[ac]) ac = i; if (ls[i] > ls[as]) as = i; }
        std::printf("chunk vs sequential prefill: logits max|d| %.3e mean|d| %.3e, argmax %d vs %d\n", mx, mean / NVOCAB, ac, as);
        set_pos_tok(g, P - 1, toks[P - 1], s);   // restore the decode state of the sequential path
    } else if (use_chunk_prefill()) {   // chunked prefill: PCH tokens per pass, then decode from the next token
        g_verify_all = std::getenv("MIKASA_VERIFY_ALL") != nullptr;
        const int cm = std::getenv("MIKASA_CHUNK_M") ? std::atoi(std::getenv("MIKASA_CHUNK_M")) : PCH;
        for (int p0 = 0; p0 < P; p0 += cm) {
            const int m = std::min(cm, P - p0);
            prefill_chunk(g, toks.data() + p0, m, p0, s);
        }
    } else {
        for (int t = 0; t < P; ++t) {
            set_pos_tok(g, t, toks[t], s);
            CHECK(cudaGraphLaunch(exec, s));
        }
        CHECK(cudaStreamSynchronize(s));
    }
    int first_gen = 0;
    CHECK(cudaMemcpy(&first_gen, g.tok_dev, sizeof(int), cudaMemcpyDeviceToHost));
    if (g_verify_all) {
        std::printf("VTOK");
        for (int v : g_vtok) std::printf(" %d", v);
        std::printf("\n");
    }
    if (std::getenv("MIKASA_DUMP_KV")) {   // debug: K and V cache rows [0,P) of every application (identity table, no ring wrap)
        mkdir(outdir.c_str(), 0755);
        for (int il = 0; il < NAPP; ++il) {
            const int rows = std::min(P, app_is_swa(il) ? (int) SWA_RING : MAXT);
            for (int kv = 0; kv < 2; ++kv) {
                std::vector<__half> hh((size_t) rows * NKV * HD);
                CHECK(cudaMemcpy(hh.data(), kv == 0 ? g.kcache[il] : g.vcache[il], hh.size() * sizeof(__half), cudaMemcpyDeviceToHost));
                std::vector<float> hbuf(hh.size()); for (size_t i = 0; i < hh.size(); ++i) hbuf[i] = __half2float(hh[i]);
                FILE * f = std::fopen((outdir + (kv == 0 ? "/k" : "/v") + std::to_string(il) + ".bin").c_str(), "wb");
                std::fwrite(hbuf.data(), sizeof(float), hbuf.size(), f);
                std::fclose(f);
            }
        }
    }
    if (std::getenv("MIKASA_DUMP_LAST")) {   // debug: logits after the prompt (last token), for cross-process comparison
        std::vector<float> lg(NVOCAB);
        CHECK(cudaMemcpy(lg.data(), g.logits, NVOCAB * sizeof(float), cudaMemcpyDeviceToHost));
        mkdir(outdir.c_str(), 0755);
        FILE * f = std::fopen((outdir + "/last_logits.bin").c_str(), "wb");
        std::fwrite(lg.data(), sizeof(float), lg.size(), f);
        std::fclose(f);
    }
    const double prefill_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prefill_t0).count();
    std::printf("prompt done; next token: %d; prefill %d tokens in %.1f ms (%.1f tok/s, %.2f ms/token) [%s]\n", first_gen, P,
                prefill_ms, P * 1000.0 / prefill_ms, prefill_ms / P, use_chunk_prefill() ? "chunked" : "sequential");

    // continuous generation: same graph, pos incremented on the host, token fed back on device
    std::vector<int> out_tokens(gen > 0 ? gen : 1);
    int * host_tok = nullptr;
    CHECK(cudaMallocHost(&host_tok, sizeof(int) * (gen > 0 ? gen : 1)));
    int * pos_pin = nullptr;
    CHECK(cudaMallocHost(&pos_pin, sizeof(int) * (gen > 0 ? gen : 1)));
    for (int i = 0; i < gen; ++i) pos_pin[i] = P + i;
    if (gen > 0) {
        for (int i = 0; i < gen; ++i) {
            CHECK(cudaMemcpyAsync(g.pos_dev, pos_pin + i, sizeof(int), cudaMemcpyHostToDevice, s));
            CHECK(cudaGraphLaunch(exec, s));
            if (i == 0 && std::getenv("MIKASA_DBG_TOP")) {   // debug: top-2 logits of the first decoded token
                CHECK(cudaStreamSynchronize(s));
                std::vector<float> lg(NVOCAB);
                CHECK(cudaMemcpy(lg.data(), g.logits, NVOCAB * sizeof(float), cudaMemcpyDeviceToHost));
                int b1 = 0, b2 = -1;
                for (int k = 1; k < NVOCAB; ++k) if (lg[k] > lg[b1]) { b2 = b1; b1 = k; } else if (b2 < 0 || lg[k] > lg[b2]) { if (k != b1) b2 = k; }
                std::printf("DBG top1 %d %.6f  top2 %d %.6f  gap %.6f\n", b1, lg[b1], b2, lg[b2], lg[b1] - lg[b2]);
            }
            CHECK(cudaMemcpyAsync(host_tok + i, g.tok_dev, sizeof(int), cudaMemcpyDeviceToHost, s));
        }
        CHECK(cudaStreamSynchronize(s));
        for (int i = 0; i < gen; ++i) out_tokens[i] = host_tok[i];
        std::printf("generated %d tokens: ", gen);
        for (int i = 0; i < gen && i < 16; ++i) std::printf("%d ", out_tokens[i]);
        std::printf("...\n");
        FILE * f = std::fopen((outdir + "/gen_tokens.txt").c_str(), "w");
        for (int i = 0; i < gen; ++i) std::fprintf(f, "%d\n", out_tokens[i]);
        std::fclose(f);
    }

    if (reps > 0 && gen > 0) {
        cudaEvent_t e0, e1;
        CHECK(cudaEventCreate(&e0));
        CHECK(cudaEventCreate(&e1));
        CHECK(cudaEventRecord(e0, s));
        auto h0 = std::chrono::steady_clock::now();
        for (int r = 0; r < reps; ++r)
            for (int i = 0; i < gen; ++i) {
                CHECK(cudaMemcpyAsync(g.pos_dev, pos_pin + i, sizeof(int), cudaMemcpyHostToDevice, s));
                CHECK(cudaGraphLaunch(exec, s));
            }
        auto h1 = std::chrono::steady_clock::now();
        CHECK(cudaEventRecord(e1, s));
        CHECK(cudaEventSynchronize(e1));
        float ms = 0;
        CHECK(cudaEventElapsedTime(&ms, e0, e1));
        const double n = (double) reps * gen;
        const double host_us = std::chrono::duration<double, std::micro>(h1 - h0).count() / n;
        std::printf("generation over %d tokens x %d: GPU %.1f us/token, host %.1f us/token, tok/s %.1f\n",
                    gen, reps, ms * 1000.0 / n, host_us, 1e6 / (ms * 1000.0 / n));
    }
    gguf::close(m.f);
    return 0;
}
