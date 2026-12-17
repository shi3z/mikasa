"""Query-tiled compressed attention with autograd (for training on long segments).
Same arithmetic as tattn.attn_tiled(comp=...), but differentiable and memory-bounded: each (head group, query block)
is recomputed in the backward pass (activation checkpointing)."""
import math
import torch
from torch.utils.checkpoint import checkpoint
import compress as CP

NH, NKV, HD, NREL, NSWA = CP.NH, CP.NKV, CP.HD, CP.NREL, CP.NSWA
C = CP.C
WIN = CP.WIN


def _block(Qb, Kh, Vh, Ksh, Vsh, relA_blk, sink_blk, t, j, cend, S, group):
    """Qb [Bq,g,HD]; Kh/Vh [Kr,g,HD] (exact keys in range j); Ksh/Vsh [Ns,g,HD] (all summaries up to the block);
    relA_blk [Bq,g,NSWA]; sink_blk [Bq,g]; t [Bq] absolute query positions; j [Kr] absolute key positions;
    cend [Ns] last position of each summary chunk."""
    d = t[:, None] - j[None, :]
    s = torch.einsum("thd,jhd->htj", Qb, Kh) / math.sqrt(HD)
    idx = d.clamp(min=0, max=NSWA - 1)
    rel = torch.gather(relA_blk.permute(1, 0, 2), 2, idx[None].expand(group, -1, -1))
    rel = torch.where((d < NSWA)[None], rel, torch.zeros_like(rel))
    s = s + rel - sink_blk.T[:, :, None]
    start = torch.clamp(C * torch.div(t - WIN, C, rounding_mode="floor"), min=0)
    exact_ok = (d >= 0) & (j[None, :] >= start[:, None])
    s = s.masked_fill(~exact_ok[None], float("-inf"))
    summ_ok = (cend[None, :] < start[:, None])                                   # cend already per summary slot
    ss = torch.einsum("thd,chd->htc", Qb, Ksh) / math.sqrt(HD) - sink_blk.T[:, :, None]
    ss = ss.masked_fill(~summ_ok[None], float("-inf"))
    full = torch.cat([s, ss], dim=-1)
    zero = torch.zeros(group, Qb.shape[0], 1, device=Qb.device, dtype=full.dtype)
    p = torch.softmax(torch.cat([full, zero], dim=-1), dim=-1)[..., :-1]
    pe, ps = p[..., :s.shape[-1]], p[..., s.shape[-1]:]
    return torch.einsum("htj,jhd->thd", pe, Vh) + torch.einsum("htc,chd->thd", ps, Vsh)


def attn_compressed_grad(Q, K, V, Rc, relW, sink, comp, group=6, qb=512):
    T = Q.shape[0]
    dev = Q.device
    rep = NH // NKV
    S = comp.S
    Ks, Vs = comp.summarize(K, V)                    # [Nc*S, NKV, HD], differentiable
    outs = []
    for g in range(0, NH, group):
        hs = slice(g, g + group)
        kvs = slice(g // rep, (g + group) // rep)
        Kexp = K[:, kvs].repeat_interleave(rep, dim=1)
        Vexp = V[:, kvs].repeat_interleave(rep, dim=1)
        Ksx = Ks[:, kvs].repeat_interleave(rep, dim=1)
        Vsx = Vs[:, kvs].repeat_interleave(rep, dim=1)
        relA_all = torch.einsum("dr,thr->thd", relW, Rc[:, hs])                     # [T, g, NSWA]
        blocks = []
        for q0 in range(0, T, qb):
            q1 = min(T, q0 + qb)
            k0 = max(0, int(C * ((q0 - WIN) // C)))
            t = torch.arange(q0, q1, device=dev)
            j = torch.arange(k0, q1, device=dev)
            nc_hi = q1 // C
            cend = C * (torch.arange(nc_hi * S, device=dev) // S) + C - 1      # last position of the chunk of each summary
            args = (Q[q0:q1, hs], Kexp[k0:q1], Vexp[k0:q1], Ksx[:nc_hi * S], Vsx[:nc_hi * S],
                    relA_all[q0:q1], sink[q0:q1, hs], t, j, cend, S, group)
            if torch.is_grad_enabled():
                o = checkpoint(_block, *args, use_reentrant=False)
            else:
                o = _block(*args)
            blocks.append(o)
        outs.append(torch.cat(blocks, dim=0))
    return torch.cat(outs, dim=1)
