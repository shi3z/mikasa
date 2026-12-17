"""Step 3: train the chunk compressors of the 8 full-attention layers on the recorded segments.

Layer-local objective: the attention output of the compressed version matches the teacher's full attention output
(query positions t >= 1032, where summaries exist). Inputs are the teacher's recorded Q, K, V, Rc, sink (fp16 -> fp32).
Held out: the last VAL segments.
"""
import glob, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compress as CP

DATA = "/home/shi3z/inkling-harness/photon_compress/data/kv_train/"
LAYERS = [5, 11, 17, 23, 29, 35, 41, 47]
VAL = int(os.environ.get("VAL", 40))
EPOCHS = int(os.environ.get("EPOCHS", 3))
LR = float(os.environ.get("LR", 1e-3))
OUT = os.environ.get("OUT", "/home/shi3z/inkling-harness/photon_compress/comp_layers.pt")
T0 = 1032


def load_seg(path):
    d = torch.load(path)
    rel = RELW
    return {il: dict(Q=d[il]["Q"].cuda().float(), K=d[il]["K"].cuda().float(), V=d[il]["V"].cuda().float(),
                     Rc=d[il]["Rc"].cuda().float(), sink=d[il]["sink"].cuda().float(), relW=rel[il].cuda().float())
            for il in LAYERS}


def rel_err(stud, teach):
    s = stud[T0:].reshape(-1)
    t = teach[T0:].reshape(-1)
    return ((s - t).norm() / t.norm()).item()


if __name__ == "__main__":
    RELW = torch.load(DATA + "relW.pt")
    files = sorted(glob.glob(DATA + "seg*.pt"))
    train_files, val_files = files[:-VAL], files[-VAL:]
    print(f"train segments {len(train_files)}, val segments {len(val_files)}", flush=True)
    comps = {il: CP.ChunkCompressor().cuda() for il in LAYERS}
    params = [p for c in comps.values() for p in c.parameters()]
    opt = torch.optim.Adam(params, lr=LR)
    t0 = time.time()
    step = 0
    for ep in range(EPOCHS):
        perm = torch.randperm(len(train_files)).tolist()
        for k, fi in enumerate(perm):
            data = load_seg(train_files[fi])
            opt.zero_grad(set_to_none=True)
            for il in LAYERS:
                x = data[il]
                with torch.no_grad():
                    teach = CP.attention_teacher(x["Q"], x["K"], x["V"], x["Rc"], x["relW"], x["sink"])
                stud = CP.attention_compressed(x["Q"], x["K"], x["V"], x["Rc"], x["relW"], x["sink"], comps[il])
                loss = ((stud[T0:] - teach[T0:]) ** 2).mean() / len(LAYERS)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            if step % 50 == 0:
                print(f"ep {ep} step {step} loss {loss.item() * len(LAYERS):.5f} {time.time() - t0:.0f}s", flush=True)
        # validation: relative error of the attention output beyond the exact window, per layer
        errs = {il: [] for il in LAYERS}
        with torch.no_grad():
            for fv in val_files:
                data = load_seg(fv)
                for il in LAYERS:
                    x = data[il]
                    teach = CP.attention_teacher(x["Q"], x["K"], x["V"], x["Rc"], x["relW"], x["sink"])
                    stud = CP.attention_compressed(x["Q"], x["K"], x["V"], x["Rc"], x["relW"], x["sink"], comps[il])
                    errs[il].append(rel_err(stud, teach))
        summary = {il: sum(v) / len(v) for il, v in errs.items()}
        print("EPOCH", ep, "val rel err per layer", json.dumps({str(k): round(v, 4) for k, v in summary.items()}),
              f"mean {sum(summary.values()) / len(summary):.4f}", flush=True)
        torch.save({il: c.state_dict() for il, c in comps.items()}, OUT)
    print("saved", OUT, flush=True)
