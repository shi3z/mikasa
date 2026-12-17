"""Reference error: the same attention with the older tokens simply dropped (no summaries), on held-out segments."""
import glob, sys, os
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compress as CP
DATA = "/home/shi3z/inkling-harness/photon_compress/data/kv_train/"
LAYERS = [5, 11, 17, 23, 29, 35, 41, 47]
RELW = torch.load(DATA + "relW.pt")
files = sorted(glob.glob(DATA + "seg*.pt"))[-40:]
class Zero(torch.nn.Module):   # comp with empty summaries: summary mask forced off by using no summaries
    pass
errs = {il: [] for il in LAYERS}
for f in files:
    d = torch.load(f)
    for il in LAYERS:
        x = {k: v.cuda().float() for k, v in d[il].items()}
        x["relW"] = RELW[il].cuda().float()
        with torch.no_grad():
            teach = CP.attention_teacher(x["Q"], x["K"], x["V"], x["Rc"], x["relW"], x["sink"])
            # drop older tokens: exact window only (summary mask all false)
            orig = CP.window_masks
            def wm(T, device, _o=orig):
                d_, ex, sm = _o(T, device)
                return d_, ex, torch.zeros_like(sm)
            CP.window_masks = wm
            comp = CP.ChunkCompressor().cuda()
            stud = CP.attention_compressed(x["Q"], x["K"], x["V"], x["Rc"], x["relW"], x["sink"], comp)
            CP.window_masks = orig
        s = stud[1032:].reshape(-1); t = teach[1032:].reshape(-1)
        errs[il].append(((s - t).norm() / t.norm()).item())
means = {il: sum(v) / len(v) for il, v in errs.items()}
print("DROP-OLD rel err per layer", {k: round(v, 4) for k, v in means.items()}, "mean %.4f" % (sum(means.values()) / len(means)))
