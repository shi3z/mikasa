"""Perplexity at long context: teacher, drop (window only), and the 2:1 / 4:1 / 8:1 compressors.
Env: SEG (segment length), NSEG (number of segments), PC_C (chunk length of the compressor being evaluated)."""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compress as CP
import tattn as TA
import inkling_torch as IT

mode = sys.argv[1]
comp_file = sys.argv[2] if len(sys.argv) > 2 else None
T = int(os.environ.get("SEG", 8192))
NSEG = int(os.environ.get("NSEG", 8))
toks = np.load(os.path.join(HERE, "data", "valid_tokens.npy"))
m = IT.Inkling()
relW_all = torch.load(os.path.join(HERE, "data", "kv_train", "relW.pt"))
attn_full = None
if mode == "comp":
    comps = {}
    for il, s in torch.load(comp_file).items():
        c = CP.ChunkCompressor().cuda()
        c.load_state_dict(s)
        comps[il] = c.eval()
    attn_full = lambda il, Q, K, V, Rc, relW, sink: TA.attn_tiled(Q, K, V, Rc, relW, sink, False, comp=comps[il])
elif mode == "drop":
    attn_full = lambda il, Q, K, V, Rc, relW, sink: TA.attn_tiled(Q, K, V, Rc, relW, sink, False, drop=True)
head = m.mat("output.weight")[:IT.N_VOCAB]
nll, cnt = 0.0, 0
t0 = time.time()
with torch.no_grad():
    for s in range(NSEG):
        seg = torch.tensor(toks[s * T:(s + 1) * T].astype(np.int64), device="cuda")
        fin = m.forward(seg, attn_full=attn_full, return_hidden=True)
        step = 512 if T >= 32768 else 1024
        for i in range(0, T - 1, step):
            hi = min(i + step, T - 1)
            lg = fin[i:hi] @ head.T
            lg.div_(IT.SOFTCAP).tanh_().mul_(IT.SOFTCAP)
            nll += F.cross_entropy(lg, seg[i + 1:hi + 1], reduction="sum").item()
            del lg
        cnt += T - 1
        del fin
        print(f"seg {s} {time.time() - t0:.0f}s", flush=True)
ppl = math.exp(nll / cnt)
res = dict(mode=mode, comp=comp_file, PC_C=os.environ.get("PC_C", ""), seg=T, nseg=NSEG, tokens=cnt, ppl=ppl,
           seconds=round(time.time() - t0))
print("RESULT " + json.dumps(res), flush=True)
with open(os.path.join(HERE, "ppl_results_long.jsonl"), "a") as f:
    f.write(json.dumps(res) + "\n")
