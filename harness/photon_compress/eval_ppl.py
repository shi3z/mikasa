"""Step 4: perplexity of the full model on held-out WikiText tokens with the full-attention layers replaced by
  teacher   : the model as is
  drop      : only the exact window (older tokens dropped)
  comp      : the trained chunk compressors (PC_C = chunk length, set in the environment before the run)
Segments of 2048 tokens; NLL over the 2047 next-token predictions of each segment."""
import json, math, os, sys, time
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "photon2"))
import compress as CP
import inkling_torch as IT

mode = sys.argv[1]
comp_file = sys.argv[2] if len(sys.argv) > 2 else None
NSEG = int(os.environ.get("NSEG", 32))
T = int(os.environ.get("SEG", 2048))
toks = np.load(os.path.join(HERE, "data", "valid_tokens.npy"))
m = IT.Inkling()
comps = None
if mode == "comp":
    comps = {}
    sd = torch.load(comp_file)
    for il, s in sd.items():
        c = CP.ChunkCompressor().cuda()
        c.load_state_dict(s)
        comps[il] = c.eval()
if mode == "drop":
    orig = CP.window_masks
    def wm(Tn, device):
        d_, ex, sm = orig(Tn, device)
        return d_, ex, torch.zeros_like(sm)
    CP.window_masks = wm
    dummy = CP.ChunkCompressor().cuda()
    comps = {il: dummy for il in range(5, 48, 6)}
attn_full = None
if comps is not None:
    relW_all = torch.load(os.path.join(HERE, "data", "kv_train", "relW.pt"))
    def attn_full(il, Q, K, V, Rc, relW, sink):
        return CP.attention_compressed(Q, K, V, Rc, relW, sink, comps[il])
nll, cnt = 0.0, 0
t0 = time.time()
with torch.no_grad():
    for s in range(NSEG):
        seg = torch.tensor(toks[s * T:(s + 1) * T].astype(np.int64), device="cuda")
        lg = m.forward(seg, attn_full=attn_full)                 # [T, V]
        for i in range(0, T - 1, 512):                           # chunked: the full [T, V] float copy does not fit
            nll += torch.nn.functional.cross_entropy(lg[i:min(i + 512, T - 1)].float(), seg[i + 1:min(i + 513, T)],
                                                     reduction="sum").item()
        cnt += T - 1
        del lg
ppl = math.exp(nll / cnt)
res = dict(mode=mode, comp=comp_file, PC_C=os.environ.get("PC_C", ""), seg=T, nseg=NSEG, tokens=cnt, ppl=ppl,
           seconds=round(time.time() - t0))
print("RESULT " + json.dumps(res), flush=True)
with open(os.path.join(HERE, "ppl_results.jsonl"), "a") as f:
    f.write(json.dumps(res) + "\n")
