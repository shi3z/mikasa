"""Upper bound for retrieval-style sparsity: keep the window exactly plus the k old 8-token chunks with the largest
teacher attention mass per (query, head) (oracle selection); all other old tokens are dropped (softmax renormalised over
the kept set). Reports the relative error of the attention output beyond position 1032."""
import glob, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compress as CP
DATA = "/home/shi3z/inkling-harness/photon_compress/data/kv_train/"
LAYERS = [5, 23, 47]
RELW = torch.load(DATA + "relW.pt")
files = sorted(glob.glob(DATA + "seg*.pt"))[-6:]
KS = [0, 4, 16, 64]
C8 = 8
res = {k: [] for k in KS}
for f in files:
    d = torch.load(f)
    for il in LAYERS:
        x = {k: v.cuda().float() for k, v in d[il].items()}
        relW = RELW[il].cuda().float()
        T = x["Q"].shape[0]
        with torch.no_grad():
            Q, K, V, Rc, sink = x["Q"], x["K"], x["V"], x["Rc"], x["sink"]
            rep = CP.NH // CP.NKV
            Kh = K.repeat_interleave(rep, dim=1); Vh = V.repeat_interleave(rep, dim=1)
            t_ = torch.arange(T, device="cuda")
            dd = t_[:, None] - t_[None, :]
            s = torch.einsum("thd,jhd->htj", Q, Kh) / CP.math.sqrt(CP.HD)
            relA = torch.einsum("dr,thr->thd", relW, Rc)
            rel = torch.gather(relA.permute(1, 0, 2), 2, dd.clamp(0, CP.NSWA - 1)[None].expand(CP.NH, T, T))
            rel = torch.where((dd < CP.NSWA)[None], rel, torch.zeros_like(rel))
            s = s + rel - sink.T[:, :, None]
            s = s.masked_fill((dd < 0)[None], float("-inf"))
            zero = torch.zeros(CP.NH, T, 1, device="cuda")
            P = torch.softmax(torch.cat([s, zero], -1), -1)[..., :-1]          # teacher probabilities [H,T,T]
            teach = torch.einsum("htj,jhd->thd", P, Vh)
            start = torch.clamp(C8 * torch.div(t_ - 1024, C8, rounding_mode="floor"), min=0)
            old = (t_[None, :] < start[:, None])                               # [T,T] outside window
            nc = T // C8
            Pold = (P * old[None]).reshape(CP.NH, T, nc, C8)
            mass = Pold.sum(-1)                                                # [H,T,nc]
            for k in KS:
                if k == 0:
                    keep_chunks = torch.zeros_like(mass, dtype=torch.bool)
                else:
                    top = mass.topk(min(k, nc), dim=-1).indices
                    keep_chunks = torch.zeros_like(mass, dtype=torch.bool).scatter_(-1, top, True)
                keep_tok = keep_chunks[..., None].expand(CP.NH, T, nc, C8).reshape(CP.NH, T, T)
                keep = (~old)[None] | (keep_tok & old[None])
                sk = s.masked_fill(~keep, float("-inf"))                      # renormalised over the kept set (as the model would)
                pk = torch.softmax(torch.cat([sk, zero], -1), -1)[..., :-1]
                out = torch.einsum("htj,jhd->thd", pk, Vh)
                s_ = out[1032:].reshape(-1); t2 = teach[1032:].reshape(-1)
                res[k].append(((s_ - t2).norm() / t2.norm()).item())
for k in KS:
    print(f"oracle top-{k} old chunks kept exactly (x8 tokens): mean rel err {sum(res[k]) / len(res[k]):.4f}", flush=True)
