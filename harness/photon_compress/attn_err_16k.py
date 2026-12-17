"""Attention-output error beyond the window on the last VAL 8K segments: compressors trained on 2048 vs 8K segments."""
import glob, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compress as CP
import tattn as TA
import tattn_grad as TG
DATA = "/home/shi3z/inkling-harness/photon_compress/data/kv_train16k/"
LAYERS = [5, 11, 17, 23, 29, 35, 41, 47]
RELW = torch.load(DATA + "relW.pt")
files = sorted(glob.glob(DATA + "seg*.pt"))[-4:]
T0 = 1032
def run(comp_file=None, drop=False):
    comps = None
    if comp_file:
        comps = {}
        for il, s in torch.load(comp_file).items():
            c = CP.ChunkCompressor().cuda(); c.load_state_dict(s); comps[il] = c
    errs = {il: [] for il in LAYERS}
    with torch.no_grad():
        for f in files:
            d = torch.load(f)
            for il in LAYERS:
                x = {k: d[il][k].cuda().float() for k in ["Q", "K", "V", "Rc", "sink"]}
                relW = RELW[il].cuda().float()
                teach = TA.attn_tiled(x["Q"], x["K"], x["V"], x["Rc"], relW, x["sink"], False, qb=512)
                if drop:
                    stud = TA.attn_tiled(x["Q"], x["K"], x["V"], x["Rc"], relW, x["sink"], False, drop=True, qb=512)
                else:
                    stud = TG.attn_compressed_grad(x["Q"], x["K"], x["V"], x["Rc"], relW, x["sink"], comps[il], qb=512)
                s_, t_ = stud[T0:].reshape(-1), teach[T0:].reshape(-1)
                errs[il].append(((s_ - t_).norm() / t_.norm()).item())
    m = {il: sum(v) / len(v) for il, v in errs.items()}
    return sum(m.values()) / len(m)
if __name__ == "__main__":
    if os.environ.get("ONLY"):
        print(os.environ["ONLY"], round(run(os.environ["ONLY"]), 4), flush=True)
    else:
        print("drop-older", round(run(drop=True), 4), flush=True)
        if len(sys.argv) > 1:
            print(sys.argv[1], round(run(sys.argv[1]), 4), flush=True)
