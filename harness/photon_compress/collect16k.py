"""Step 2: record the full-attention layers' inputs to the attention kernel (queries after clip and tau, keys/values after
conv and norms, relative-bias features, sinks) over consecutive 2048-token segments of the WikiText training tokens.
One file per segment: dict il -> fp16 tensors. Full layers are application indices il % 6 == 5."""
import os, sys, time
import numpy as np
import torch
sys.path.insert(0, "/home/shi3z/inkling-harness/photon_compress")
import inkling_torch as IT

OUT = "/home/shi3z/inkling-harness/photon_compress/data/kv_train16k/"
os.makedirs(OUT, exist_ok=True)
T = int(os.environ.get("SEG", 16384))
NSEG = int(os.environ.get("NSEG", 40))
START = int(os.environ.get("START", 0))
toks = np.load("/home/shi3z/inkling-harness/photon_compress/data/train_tokens.npy")
m = IT.Inkling()
relw_done = False
t0 = time.time()
for s in range(START, min(NSEG, len(toks) // T)):
    seg = torch.tensor(toks[s * T:(s + 1) * T].astype(np.int64), device="cuda")
    rec = {}
    def record(il, d):
        rec[il] = {k: v.half().cpu() for k, v in d.items() if k != "relW"}
        if il not in relw_store:
            relw_store[il] = d["relW"].cpu()
    relw_store = globals().setdefault("relw_store", {})
    with torch.no_grad():
        m.forward(seg, record=record, return_hidden=True)
    torch.save(rec, OUT + f"seg{s:04d}.pt")
    if s % 10 == 0:
        torch.save(relw_store, OUT + "relW.pt")
        print(f"seg {s} done, {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
torch.save(relw_store, OUT + "relW.pt")
print("finished", flush=True)
