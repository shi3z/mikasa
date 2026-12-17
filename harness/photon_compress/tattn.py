"""Query-tiled attention for long contexts (exact: each query row is independent; keys are restricted to the range a
block can see). Two variants:
  attn_tiled(..., comp=None): the model's own attention (full layers: causal; SWA layers: window NSWA)
  attn_tiled(..., comp=ChunkCompressor): full layers with the older chunks replaced by learned summaries
Heads are processed in groups of 6 (2 KV heads), query blocks of qb rows.
"""
import math
import torch
import compress as CP

NH, NKV, HD, NREL, NSWA = CP.NH, CP.NKV, CP.HD, CP.NREL, CP.NSWA
C = CP.C
WIN = CP.WIN


@torch.no_grad()
def attn_tiled(Q, K, V, Rc, relW, sink, swa, comp=None, group=6, qb=1024, drop=False):
    T = Q.shape[0]
    dev = Q.device
    rep = NH // NKV
    out = torch.empty(T, NH, HD, device=dev, dtype=Q.dtype)
    if comp is not None:
        Ks, Vs = comp.summarize(K, V)
        S = comp.S
    for g in range(0, NH, group):
        hs = slice(g, g + group)
        kvs = slice(g // rep, (g + group) // rep)
        Rg_all = Rc[:, hs]
        for q0 in range(0, T, qb):
            q1 = min(T, q0 + qb)
            t = torch.arange(q0, q1, device=dev)
            if comp is not None or drop:
                k0 = max(0, int(C * ((q0 - WIN) // C)))                # exact keys from the window start of the block
            elif swa:
                k0 = max(0, q0 - NSWA + 1)
            else:
                k0 = 0
            j = torch.arange(k0, q1, device=dev)
            d = t[:, None] - j[None, :]                                  # [Bq, Kr]
            Qb = Q[q0:q1, hs]                                            # [Bq, group, HD]
            Kh = K[k0:q1, kvs].repeat_interleave(rep, dim=1)
            Vh = V[k0:q1, kvs].repeat_interleave(rep, dim=1)
            s = torch.einsum("thd,jhd->htj", Qb, Kh) / math.sqrt(HD)
            relA = torch.einsum("dr,thr->thd", relW, Rg_all[q0:q1])      # [Bq, group, NSWA]
            idx = d.clamp(min=0, max=NSWA - 1)
            rel = torch.gather(relA.permute(1, 0, 2), 2, idx[None].expand(group, -1, -1))
            if comp is not None or swa:
                rel_ok = d < NSWA
            else:
                rel_ok = d < NSWA
            rel = torch.where(rel_ok[None], rel, torch.zeros_like(rel))
            s = s + rel - sink[q0:q1, hs].T[:, :, None]
            causal = d >= 0
            if drop:      # exact window only (chunk-aligned start), older tokens dropped
                start = torch.clamp(C * torch.div(t - WIN, C, rounding_mode="floor"), min=0)
                exact_ok = causal & (j[None, :] >= start[:, None])
                s = s.masked_fill(~exact_ok[None], float("-inf"))
                zero = torch.zeros(group, q1 - q0, 1, device=dev, dtype=s.dtype)
                p = torch.softmax(torch.cat([s, zero], dim=-1), dim=-1)[..., :-1]
                o = torch.einsum("htj,jhd->thd", p, Vh)
            elif comp is not None:
                start = torch.clamp(C * torch.div(t - WIN, C, rounding_mode="floor"), min=0)     # [Bq]
                exact_ok = causal & (j[None, :] >= start[:, None])
                s = s.masked_fill(~exact_ok[None], float("-inf"))
                nc_hi = q1 // C
                cend = C * torch.arange(nc_hi, device=dev) + C - 1
                summ_ok = (cend[None, :] < start[:, None]).repeat_interleave(S, dim=1)   # [Bq, nc*S]
                Ksh = Ks[:nc_hi * S, kvs].repeat_interleave(rep, dim=1)
                Vsh = Vs[:nc_hi * S, kvs].repeat_interleave(rep, dim=1)
                ss = torch.einsum("thd,chd->htc", Qb, Ksh) / math.sqrt(HD) - sink[q0:q1, hs].T[:, :, None]
                ss = ss.masked_fill(~summ_ok[None], float("-inf"))
                full = torch.cat([s, ss], dim=-1)
                zero = torch.zeros(group, q1 - q0, 1, device=dev, dtype=full.dtype)
                p = torch.softmax(torch.cat([full, zero], dim=-1), dim=-1)[..., :-1]
                pe, ps = p[..., :s.shape[-1]], p[..., s.shape[-1]:]
                o = torch.einsum("htj,jhd->thd", pe, Vh) + torch.einsum("htc,chd->thd", ps, Vsh)
            else:
                ok = causal
                if swa:
                    ok = ok & (d < NSWA)
                s = s.masked_fill(~ok[None], float("-inf"))
                zero = torch.zeros(group, q1 - q0, 1, device=dev, dtype=s.dtype)
                p = torch.softmax(torch.cat([s, zero], dim=-1), dim=-1)[..., :-1]
                o = torch.einsum("htj,jhd->thd", p, Vh)
            out[q0:q1, hs] = o
    return out
