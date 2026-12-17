"""PyTorch (GPU) port of the Inkling 2 Mini graph, following ref/full_ref.py (prefill of all tokens at once).

Weights are read from the GGUF file and dequantized on the GPU (NVFP4 type 40, Q8_0 type 8, bf16 type 30, f32 type 0).
Expert tensors are dequantized per physical layer and per application (no cache: the model does not fit in bf16).
Validated against the NumPy reference (ref/full_ref.py) by comparing logits.
"""
import math
import os
import sys

import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tattn as TA

sys.path.insert(0, "/home/shi3z/inkling-harness/engine")
from gguf_inspect import read_gguf  # noqa: E402

MODEL = os.path.expanduser("~/inkling-harness/models/Inkling-2-Mini-UD-Q4_K_XL.gguf")
E = 2304
NH, NKV, HD, NREL = 24, 8, 128, 16
NSWA = 1024
N_EXP, N_USED, FFN = 128, 8, 1152
EPS = 1e-6
QK_CLIP, REL_CLIP = 22.627416610717773, 8.0
LOG_FLOOR, LOG_ALPHA = 8192, 0.10000000149011612
SITU_BETA, SITU_LB = 4.0, 25.0
W_SCALE = 8.0
SOFTCAP = 30.0
N_VOCAB = 200058
CORE_START, CORE_END, N_PASS = 6, 18, 3
N_APP = 48
BLOCK = 6
KVAL = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=torch.float32)


def ue4m3_table():
    x = np.arange(256, dtype=np.uint8)
    exp = (x >> 3) & 0xF
    man = (x & 0x7).astype(np.float32)
    raw = np.where(exp == 0, man * 2.0 ** -9, (1.0 + man / 8.0) * np.exp2(exp.astype(np.float32) - 7.0))
    raw = np.where((x == 0) | (x == 0x7F), 0.0, raw)
    return torch.tensor(raw * 0.5, dtype=torch.float32)


UE = None


def loop_layer(il):
    n_core = CORE_END - CORE_START
    if il < CORE_START:
        return il
    if il < CORE_START + N_PASS * n_core:
        return CORE_START + (il - CORE_START) % n_core
    return il - (N_PASS - 1) * n_core


def is_swa(il):
    return (il % 6) != 5


# ------------------------------------------------------------------ primitives ----

def rms(x, w=None):
    y = x * torch.rsqrt((x * x).mean(-1, keepdim=True) + EPS)
    return y if w is None else y * w


def mix_multi(states, queries, tchunk=1024):
    """states: list of [T,E] (float32 or float16); queries [nq,E] -> list over queries of [T,E].
    Each token is independent, so the computation runs over token chunks (memory)."""
    T = states[0].shape[0]
    outs = [[] for _ in range(queries.shape[0])]
    for t0 in range(0, T, tchunk):
        S = torch.stack([rms(s[t0:t0 + tchunk].float()) for s in states], dim=1)       # [t,S,E]
        scores = torch.einsum("tse,qe->tqs", S, queries) / math.sqrt(E)
        p = torch.softmax(scores, dim=-1)
        out = torch.einsum("tqs,tse->qte", p, S)
        for q in range(queries.shape[0]):
            outs[q].append(out[q])
    return [torch.cat(o, dim=0) for o in outs]


def control(cur, msg, lm, module):
    h = torch.cat([rms(cur), rms(msg)], dim=-1) @ lm["down"][module].T
    gain = torch.tanh(h @ lm["gain"][module].T)
    forget = torch.tanh(h @ lm["forget"][module].T)
    return (1.0 - forget) * cur + gain * msg


def conv_causal(x, w, n=4):
    """(x + sum_j xs[j:j+T] * w[:,j]) / sqrt(n+1), zero history. x [T,C], w [C,n]."""
    T = x.shape[0]
    xs = torch.cat([torch.zeros(n - 1, x.shape[1], device=x.device, dtype=x.dtype), x], dim=0)
    y = torch.zeros_like(x)
    for j in range(n):
        y = y + xs[j:j + T] * w[:, j][None, :]
    return (x + y) / math.sqrt(n + 1.0)


def conv_dynamic(x, w, dyn_raw):
    T, C = x.shape
    xs = torch.cat([torch.zeros(3, C, device=x.device, dtype=x.dtype), x], dim=0)
    y = torch.zeros_like(x)
    for j in range(4):
        y = y + xs[j:j + T] * w[:, j][None, :]
    taps = dyn_raw.reshape(T, NKV, 4)
    per_chan = taps.repeat_interleave(C // NKV, dim=1)                # [T,C,4]
    for lag in range(4):
        if lag == 0:
            shifted = x
        else:
            shifted = torch.cat([torch.zeros(lag, C, device=x.device, dtype=x.dtype), x[:-lag]], dim=0)
        y = y + per_chan[:, :, lag] * shifted
    return (x + y) / 3.0


def clip_heads(x, thr, scale):
    if scale is not None:
        x = x * scale[None]
    n = torch.sqrt((x * x).sum(-1, keepdim=True)) + 1e-6
    return x * torch.clamp(thr / n, 0.0, 1.0)


def attention(Q, K, V, Rr, relW, sink, swa):
    """Q [T,H,D], K/V [T,KV,D], Rr [T,H,NREL] (clipped, scaled), sink [T,H]. Causal (SWA window NSWA).
    The sink enters as bias -sink and an extra logit 0 in the softmax denominator (as in the reference)."""
    T = Q.shape[0]
    rep = NH // NKV
    Kh = K.repeat_interleave(rep, dim=1)                              # [T,H,D]
    Vh = V.repeat_interleave(rep, dim=1)
    s = torch.einsum("thd,jhd->htj", Q, Kh) / math.sqrt(HD)           # [H,T,T]
    t_idx = torch.arange(T, device=Q.device)
    d = t_idx[:, None] - t_idx[None, :]                               # [T,T]  t - j
    relA = torch.einsum("dr,thr->thd", relW, Rr)                      # [T,H,NSWA]
    idx = d.clamp(min=0, max=NSWA - 1)
    rel = torch.gather(relA.permute(1, 0, 2), 2, idx[None].expand(NH, T, T))   # [H,T,T]
    rel = torch.where((d < NSWA)[None], rel, torch.zeros_like(rel))
    s = s + rel - sink.T[:, :, None]
    mask = d >= 0
    if swa:
        mask = mask & (d < NSWA)
    s = s.masked_fill(~mask[None], float("-inf"))
    zero = torch.zeros(NH, T, 1, device=Q.device, dtype=s.dtype)
    p = torch.softmax(torch.cat([s, zero], dim=-1), dim=-1)[..., :-1]
    return torch.einsum("htj,jhd->thd", p, Vh)


# ------------------------------------------------------------------ model ----

class Inkling:
    def __init__(self, path=MODEL, device="cuda"):
        global UE
        self.dev = device
        self.g = read_gguf(path)
        self.data_start = self.g["data_start"]
        self.by_name = {t["name"]: t for t in self.g["tensors"]}
        self.f = open(path, "rb")
        UE = ue4m3_table().to(device)
        self.kval = KVAL.to(device)
        # non-expert weights: dequantized once and kept on the GPU (float32)
        # expert weights: quantized bytes kept in pinned host memory, dequantized on the GPU when used
        self.cache = {}
        self.exp_raw = {}
        for name, t in self.by_name.items():
            if name.endswith("_exps.weight"):
                raw, _, _ = self.raw(name)
                self.exp_raw[name] = torch.frombuffer(bytearray(raw), dtype=torch.uint8).pin_memory()
            elif name in ("token_embd.weight", "output.weight"):     # big: dequantized on demand (same values)
                raw, _, _ = self.raw(name)
                self.exp_raw[name] = torch.frombuffer(bytearray(raw), dtype=torch.uint8).pin_memory()
                self.dtype_of = getattr(self, "dtype_of", {})
                self.dtype_of[name] = self.by_name[name]["type"]
            else:
                self.cache[name] = self._deq(*self.raw(name)[:1], int(np.prod(t["dims"])), t["type"]).float()

    def raw(self, name):
        t = self.by_name[name]
        n_elem = int(np.prod(t["dims"]))
        blck, nbytes = {0: (1, 4), 1: (1, 2), 8: (32, 34), 30: (1, 2), 40: (64, 36)}[t["type"]]
        size = n_elem // blck * nbytes
        self.f.seek(self.data_start + t["offset"])
        return self.f.read(size), n_elem, t

    def _deq(self, raw, n_elem, typ, nexp=1):
        b = raw.to(self.dev) if isinstance(raw, torch.Tensor) else torch.frombuffer(bytearray(raw), dtype=torch.uint8).to(self.dev)
        if typ == 0:
            return b.view(torch.float32).reshape(-1)
        if typ == 30:
            u = b.view(torch.int16).to(torch.int32) & 0xFFFF
            return (u << 16).view(torch.float32).reshape(-1)
        if typ == 8:
            blk = b.view(-1, 34)
            d = blk[:, :2].contiguous().view(torch.float16).to(torch.float32)[:, 0]
            q = blk[:, 2:].view(torch.int8).to(torch.float32)
            return (q * d[:, None]).reshape(-1)
        if typ == 40:
            blk = b.view(-1, 36)
            scales = UE[blk[:, :4].long()]                            # [nb,4]
            qs = blk[:, 4:].reshape(-1, 4, 8).long()
            lo = self.kval[(qs & 0x0F)]
            del qs
            hi = self.kval[((blk[:, 4:].reshape(-1, 4, 8) >> 4)).long()]
            out = torch.zeros(blk.shape[0], 4, 16, device=self.dev)
            out[:, :, :8] = lo * scales[:, :, None]
            out[:, :, 8:] = hi * scales[:, :, None]
            return out.reshape(-1)
        raise ValueError(typ)

    def tensor(self, name):
        if name in self.cache:
            return self.cache[name]
        raw_t = self.exp_raw[name]
        n = int(np.prod(self.by_name[name]["dims"]))
        return self._deq(raw_t, n, self.dtype_of[name]).reshape(-1)

    def mat(self, name):
        t = self.by_name[name]
        ne0, ne1 = t["dims"][0], t["dims"][1]
        return self.tensor(name).reshape(ne1, ne0)

    def experts(self, name, K, N):
        """all experts of a tensor: [N_EXP, N, K] float32 on device (one physical layer)."""
        t = self.by_name[name]
        raw_all = self.exp_raw[name]
        per = raw_all.numel() // N_EXP                       # bytes per expert
        out = torch.empty(N_EXP, N, K, device=self.dev, dtype=torch.float32)
        for e0 in range(0, N_EXP, 16):                       # chunks of experts: smaller temporaries, same values
            e1 = min(N_EXP, e0 + 16)
            raw = raw_all[e0 * per:e1 * per].to(self.dev, non_blocking=True)
            out[e0:e1] = self._deq(raw, (e1 - e0) * N * K, t["type"]).reshape(e1 - e0, N, K)
            del raw
        return out

    def has(self, name):
        return name in self.by_name

    @torch.no_grad()
    def forward(self, toks, record=None, attn_full=None, return_hidden=False):
        """toks: LongTensor [T] on device -> logits [T, N_VOCAB] (softcapped), like full_ref.run."""
        T = toks.shape[0]
        emb = self.mat("token_embd.weight")[toks]
        cur = rms(emb, self.tensor("token_embd_norm.weight"))
        blocks = []
        prelude_blocks = prelude_cur = None
        bank = bank_last = None
        loop_mats = None
        for il in range(N_APP):
            ip = loop_layer(il)
            p = f"blk.{ip}."
            swa = is_swa(il)
            in_range = CORE_START <= il < CORE_START + N_PASS * (CORE_END - CORE_START)
            pass_idx = (il - CORE_START) // (CORE_END - CORE_START) if in_range else 0
            in_core = CORE_START <= ip < CORE_END and in_range
            if il == CORE_START:
                prelude_blocks, prelude_cur = list(blocks), cur.clone()
            if in_core and pass_idx > 0 and ip == CORE_START:
                bank = blocks[len(prelude_blocks) + 1:]
                bank_last = cur.clone()
                blocks = list(prelude_blocks)
                cur = prelude_cur.clone()
            msgs = None
            if in_core and pass_idx > 0:
                row = 2 * (ip - CORE_START)
                qa = self.tensor("loop_res_query.weight").reshape(24, E)[row:row + 2]
                qk = self.tensor("loop_kv_res_query.weight").reshape(24, E)[row:row + 2]
                ma = mix_multi(bank + [bank_last], qa)
                mk = mix_multi(bank + [bank_last], qk)
                msgs = [ma[0], mk[0], mk[1], ma[1]]
                lm = {k: [] for k in ("down", "gain", "forget")}
                for nm in ["attn", "k", "v", "mlp"]:
                    lm["down"].append(self.mat(p + f"loop_{nm}_down.weight"))
                    lm["gain"].append(self.mat(p + f"loop_{nm}_gain.weight"))
                    lm["forget"].append(self.mat(p + f"loop_{nm}_forget.weight"))
                loop_mats = lm
            inp_sa = cur
            if ip > 0:
                nq = 1 if swa else 3
                aq = self.tensor(p + "attn_res_query.weight").reshape(nq, E)
                mixed = mix_multi(blocks + [cur], aq)
                inputs = [mixed[0] if swa else mixed[j] for j in range(3)]
            else:
                inputs = [cur, cur, cur]
            if msgs is not None:
                inputs = [control(inputs[j], msgs[j], loop_mats, j) for j in range(3)]
            if swa:
                w = self.tensor(p + "attn_norm.weight")
                x0, x1, x2 = rms(inputs[0], w), rms(inputs[1], w), rms(inputs[2], w)
            else:
                x0 = rms(inputs[0], self.tensor(p + "attn_q_inp_norm.weight"))
                x1 = rms(inputs[1], self.tensor(p + "attn_k_inp_norm.weight"))
                x2 = rms(inputs[2], self.tensor(p + "attn_v_inp_norm.weight"))
            Qp = x0 @ self.mat(p + "attn_q.weight").T
            K0 = x1 @ self.mat(p + "attn_k.weight").T
            V0 = x2 @ self.mat(p + "attn_v.weight").T
            Rr = x0 @ self.mat(p + "attn_rel.weight").T
            G = x0 @ self.mat(p + "attn_gate.weight").T
            sink = x0 @ self.mat(p + "attn_sink_proj.weight").T                 # [T,24]
            kw = self.tensor(p + "attn_k_conv.weight").reshape(1024, 4)
            vw = self.tensor(p + "attn_v_conv.weight").reshape(1024, 4)
            if swa:
                Kc = conv_causal(K0, kw)
                Vc = conv_causal(V0, vw)
            else:
                dk = x1 @ self.mat(p + "attn_k_conv_proj.weight").T
                dv = x2 @ self.mat(p + "attn_v_conv_proj.weight").T
                Kc = conv_dynamic(K0, kw, dk)
                Vc = conv_dynamic(V0, vw, dv)
            Q = clip_heads(Qp.reshape(T, NH, HD), QK_CLIP, self.tensor(p + "attn_q_clip.weight").reshape(NH, HD))
            K = clip_heads(Kc.reshape(T, NKV, HD), QK_CLIP, None)
            V = rms(Vc.reshape(T, NKV, HD))
            Rc = clip_heads(Rr.reshape(T, NH, NREL), REL_CLIP, self.tensor(p + "attn_rel_clip.weight").reshape(NH, NREL))
            if not swa:
                tau = 1.0 + LOG_ALPHA * torch.log(torch.clamp((torch.arange(T, device=self.dev) + 1.0) / LOG_FLOOR, min=1.0))
                Q = Q * tau[:, None, None]
                Rc = Rc * tau[:, None, None]
            relW = self.tensor(p + "attn_rel_bias.weight").reshape(NSWA, NREL)
            if record is not None and not swa:
                record(il, dict(Q=Q, K=K, V=V, Rc=Rc, sink=sink, relW=relW))
            if attn_full is not None and not swa:
                O = attn_full(il, Q, K, V, Rc, relW, sink).reshape(T, NH * HD)
            else:
                O = TA.attn_tiled(Q, K, V, Rc, relW, sink, swa, qb=(256 if T >= 32768 else 512 if T >= 16384 else 1024)).reshape(T, NH * HD)
            gated = O * torch.sigmoid(G)
            attn_out = gated @ self.mat(p + "attn_output.weight").T
            attn_post = conv_causal(attn_out, self.tensor(p + "attn_post_conv.weight").reshape(E, 4))
            if ip % BLOCK == 0:
                blocks.append(inp_sa.half() if T >= 16384 else inp_sa)     # long contexts: fp16 block states (memory)
                cur = attn_post
            else:
                cur = inp_sa + attn_post
            ffn_inp = cur
            mf = mix_multi(blocks + [cur], self.tensor(p + "ffn_res_query.weight").reshape(1, E))[0]
            if msgs is not None:
                mf = control(mf, msgs[3], loop_mats, 3)
            xf = rms(mf, self.tensor(p + "ffn_norm.weight"))
            logits_r = xf @ self.mat(p + "ffn_gate_inp.weight").T
            probs = torch.sigmoid(logits_r)
            sel = probs + self.tensor(p + "exp_probs_b.bias")[None, :]
            order = torch.argsort(-sel, dim=1, stable=True)[:, :N_USED]
            wv = torch.gather(probs, 1, order)
            wv = wv / (wv.sum(1, keepdim=True) + 1e-20) * W_SCALE
            gu_raw = self.exp_raw[p + "ffn_gate_up_exps.weight"]               # experts dequantized one at a time
            dn_raw = self.exp_raw[p + "ffn_down_exps.weight"]
            gu_per = gu_raw.numel() // N_EXP
            dn_per = dn_raw.numel() // N_EXP
            def gu_e(e):
                return self._deq(gu_raw[e * gu_per:(e + 1) * gu_per].to(self.dev), 2304 * E, self.by_name[p + "ffn_gate_up_exps.weight"]["type"]).reshape(2304, E)
            def dn_e(e):
                return self._deq(dn_raw[e * dn_per:(e + 1) * dn_per].to(self.dev), E * FFN, self.by_name[p + "ffn_down_exps.weight"]["type"]).reshape(E, FFN)
            gu_s = self.tensor(p + "ffn_gate_up_exps.scale") if self.has(p + "ffn_gate_up_exps.scale") else torch.ones(N_EXP, device=self.dev)
            dn_s = self.tensor(p + "ffn_down_exps.scale") if self.has(p + "ffn_down_exps.scale") else torch.ones(N_EXP, device=self.dev)
            moe = torch.zeros(T, E, device=self.dev)
            flat_e = order.reshape(-1)
            flat_t = torch.arange(T, device=self.dev).repeat_interleave(N_USED)
            flat_w = wv.reshape(-1)
            for e in torch.unique(flat_e).tolist():
                sel_pairs = (flat_e == e).nonzero(as_tuple=True)[0]
                tok = flat_t[sel_pairs]
                g_u = (xf[tok] @ gu_e(e).T) * gu_s[e]
                g, up = g_u[:, :FFN], g_u[:, FFN:]
                act = SITU_BETA * torch.tanh(g / SITU_BETA) * torch.sigmoid(g)
                h = act * (SITU_LB * torch.tanh(up / SITU_LB))
                out = (h @ dn_e(e).T) * dn_s[e]
                moe.index_add_(0, tok, flat_w[sel_pairs][:, None] * out)
            ffn_out = conv_causal(moe, self.tensor(p + "ffn_post_conv.weight").reshape(E, 4))
            cur = ffn_inp + ffn_out
            del moe, ffn_out
            if T >= 4096:
                torch.cuda.empty_cache()
        fin = mix_multi(blocks + [cur], self.tensor("output_res_query.weight").reshape(1, E))[0]
        fin = rms(fin, self.tensor("output_norm.weight"))
        if return_hidden:
            return fin
        head = self.mat("output.weight")[:N_VOCAB]
        lg = fin @ head.T
        lg.div_(SOFTCAP).tanh_().mul_(SOFTCAP)          # in place: the full [T, V] tensor is large
        return lg
