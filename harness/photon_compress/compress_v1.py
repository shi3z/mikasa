"""Step 3: learned compression of the older keys/values of the full-attention layers.

For a full layer, a query t attends to
  * exact keys/values j in the window [start(t), t], start(t) = 8 * floor((t - 1024) / 8) (window covers whole chunks),
  * one summary key/value per older chunk c (positions 8c .. 8c+7 with 8c+8 <= start(t)).
A summary is a learned linear map of the chunk's keys (values) per KV head: concat of the 8 positions (8 x 128) -> 128.
Relative bias: exact keys use the layer's relative table (0 beyond 1024, as in the model); summaries carry none.
The sink enters as in the model (bias -sink and an extra logit 0 in the softmax).
"""
import math
import torch
import torch.nn as nn

import os
NH, NKV, HD, NREL, NSWA = 24, 8, 128, 16, 1024
C = int(os.environ.get("PC_C", 8))   # chunk length of the summaries (compression ratio)
WIN = 1024


def window_masks(T, device):
    t = torch.arange(T, device=device)
    start = torch.clamp(C * torch.div(t - WIN, C, rounding_mode="floor"), min=0)  # [T]
    j = torch.arange(T, device=device)
    d = t[:, None] - j[None, :]
    exact_ok = (j[None, :] >= start[:, None]) & (j[None, :] <= t[:, None])        # [T,T]
    nc = T // C
    cend = C * torch.arange(nc, device=device) + C - 1                              # last position of each chunk
    summ_ok = (cend[None, :] < start[:, None])                                      # chunk entirely older than the window
    return d, exact_ok, summ_ok


class ChunkCompressor(nn.Module):
    """per KV head linear map of C consecutive keys (values): [C*HD] -> [HD]; initialised to the mean."""

    def __init__(self):
        super().__init__()
        W = torch.zeros(NKV, C * HD, HD)
        for h in range(NKV):
            for i in range(C):
                W[h, i * HD:(i + 1) * HD] = torch.eye(HD) / C
        self.Wk = nn.Parameter(W.clone())
        self.Wv = nn.Parameter(W.clone())
        self.bk = nn.Parameter(torch.zeros(NKV, HD))
        self.bv = nn.Parameter(torch.zeros(NKV, HD))

    def summarize(self, K, V):
        """K, V [T, NKV, HD] with T % C == 0 -> summary K, V [T//C, NKV, HD]."""
        T = K.shape[0]
        Kc = K.reshape(T // C, C, NKV, HD).permute(0, 2, 1, 3).reshape(T // C, NKV, C * HD)
        Vc = V.reshape(T // C, C, NKV, HD).permute(0, 2, 1, 3).reshape(T // C, NKV, C * HD)
        Ks = torch.einsum("cha,had->chd", Kc, self.Wk) + self.bk
        Vs = torch.einsum("cha,had->chd", Vc, self.Wv) + self.bv
        return Ks, Vs


def attention_compressed(Q, K, V, Rc, relW, sink, comp, group=6):
    """Q [T,NH,HD], K/V [T,NKV,HD], Rc [T,NH,NREL] (already clipped and tau-scaled), sink [T,NH].
    Returns [T,NH,HD] with older chunks replaced by summaries. Heads are processed in groups (memory)."""
    T = Q.shape[0]
    device = Q.device
    rep = NH // NKV
    d, exact_ok, summ_ok = window_masks(T, device)
    Ks, Vs = comp.summarize(K, V)
    outs = []
    for g in range(0, NH, group):
        hs = slice(g, g + group)
        kvs = slice(g // rep, (g + group) // rep)
        Qg, Rg, sg = Q[:, hs], Rc[:, hs], sink[:, hs]
        Kh = K[:, kvs].repeat_interleave(rep, dim=1)
        Vh = V[:, kvs].repeat_interleave(rep, dim=1)
        s = torch.einsum("thd,jhd->htj", Qg, Kh) / math.sqrt(HD)
        relA = torch.einsum("dr,thr->thd", relW, Rg)
        idx = d.clamp(min=0, max=NSWA - 1)
        rel = torch.gather(relA.permute(1, 0, 2), 2, idx[None].expand(group, T, T))
        rel = torch.where((d < NSWA)[None], rel, torch.zeros_like(rel))
        s = s + rel - sg.T[:, :, None]
        s.masked_fill_(~exact_ok[None], float("-inf"))
        del rel
        Ksh = Ks[:, kvs].repeat_interleave(rep, dim=1)
        Vsh = Vs[:, kvs].repeat_interleave(rep, dim=1)
        ss = torch.einsum("thd,chd->htc", Qg, Ksh) / math.sqrt(HD) - sg.T[:, :, None]
        ss.masked_fill_(~summ_ok[None], float("-inf"))
        full = torch.cat([s, ss], dim=-1)
        del s, ss
        zero = torch.zeros(group, T, 1, device=device, dtype=full.dtype)
        p = torch.softmax(torch.cat([full, zero], dim=-1), dim=-1)[..., :-1]
        del full
        pe, ps = p[..., :T], p[..., T:]
        out = torch.einsum("htj,jhd->thd", pe, Vh) + torch.einsum("htc,chd->thd", ps, Vsh)
        outs.append(out)
    return torch.cat(outs, dim=1)


def attention_teacher(Q, K, V, Rc, relW, sink):
    """the model's full causal attention (no window), for the target."""
    T = Q.shape[0]
    rep = NH // NKV
    Kh = K.repeat_interleave(rep, dim=1)
    Vh = V.repeat_interleave(rep, dim=1)
    s = torch.einsum("thd,jhd->htj", Q, Kh) / math.sqrt(HD)
    t = torch.arange(T, device=Q.device)
    d = t[:, None] - t[None, :]
    relA = torch.einsum("dr,thr->thd", relW, Rc)
    idx = d.clamp(min=0, max=NSWA - 1)
    rel = torch.gather(relA.permute(1, 0, 2), 2, idx[None].expand(NH, T, T))
    rel = torch.where((d < NSWA)[None], rel, torch.zeros_like(rel))
    s = s + rel - sink.T[:, :, None]
    s = s.masked_fill((d < 0)[None], float("-inf"))
    zero = torch.zeros(NH, T, 1, device=Q.device, dtype=s.dtype)
    p = torch.softmax(torch.cat([s, zero], dim=-1), dim=-1)[..., :-1]
    return torch.einsum("htj,jhd->thd", p, Vh)
