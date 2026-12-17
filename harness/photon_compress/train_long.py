"""Train the chunk compressors on long segments (8192 tokens) recorded with collect8k.py.
Teacher: the model's full causal attention (tattn, no grad). Student: compressed attention (tattn_grad, checkpointed).
Layer-local objective on query positions t >= 1032; validation = last VAL segments.
Env: PC_MODE, PC_S, PC_C (compressor), EPOCHS, LR, VAL, OUT, DATA."""
import glob, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compress as CP
import tattn as TA
import tattn_grad as TG

DATA = os.environ.get("DATA", "/home/shi3z/inkling-harness/photon_compress/data/kv_train8k/")
LAYERS = [5, 11, 17, 23, 29, 35, 41, 47]
VAL = int(os.environ.get("VAL", 8))
EPOCHS = int(os.environ.get("EPOCHS", 2))
LR = float(os.environ.get("LR", 1e-3))
OUT = os.environ.get("OUT", "/home/shi3z/inkling-harness/photon_compress/comp_long.pt")
T0 = 1032
RELW = torch.load(DATA + "relW.pt")


def load_seg(path):
    d = torch.load(path)
    return {il: {k: (d[il][k].cuda().float() if k != "relW" else RELW[il].cuda().float())
                 for k in ["Q", "K", "V", "Rc", "sink", "relW"]} for il in LAYERS}


def teacher_out(x):
    return TA.attn_tiled(x["Q"], x["K"], x["V"], x["Rc"], x["relW"], x["sink"], False, qb=512)


if __name__ == "__main__":
    files = sorted(glob.glob(DATA + "seg*.pt"))
    train_files, val_files = files[:-VAL], files[-VAL:]
    print(f"train segments {len(train_files)}, val {len(val_files)}, mode {CP.ChunkCompressor().mode} S={CP.ChunkCompressor().S} C={CP.C}", flush=True)
    comps = {il: CP.ChunkCompressor().cuda() for il in LAYERS}
    if os.environ.get("INIT"):                        # warm start (e.g. from the 2048-token training)
        init = torch.load(os.environ["INIT"])
        for il in LAYERS:
            comps[il].load_state_dict(init[il])
        print("warm start from", os.environ["INIT"], flush=True)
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
                    teach = teacher_out(x)
                stud = TG.attn_compressed_grad(x["Q"], x["K"], x["V"], x["Rc"], x["relW"], x["sink"], comps[il], qb=512)
                loss = ((stud[T0:] - teach[T0:]) ** 2).mean() / len(LAYERS)
                loss.backward()
                del stud, teach
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
            if step % 10 == 0:
                print(f"ep {ep} step {step} loss {loss.item() * len(LAYERS):.5f} {time.time() - t0:.0f}s", flush=True)
            del data
        errs = {il: [] for il in LAYERS}
        with torch.no_grad():
            for fv in val_files:
                data = load_seg(fv)
                for il in LAYERS:
                    x = data[il]
                    teach = teacher_out(x)
                    stud = TG.attn_compressed_grad(x["Q"], x["K"], x["V"], x["Rc"], x["relW"], x["sink"], comps[il], qb=512)
                    s_, t_ = stud[T0:].reshape(-1), teach[T0:].reshape(-1)
                    errs[il].append(((s_ - t_).norm() / t_.norm()).item())
                    del stud, teach
                del data
        summary = {il: sum(v) / len(v) for il, v in errs.items()}
        print("EPOCH", ep, "val rel err per layer", json.dumps({str(k): round(v, 4) for k, v in summary.items()}),
              f"mean {sum(summary.values()) / len(summary):.4f}", flush=True)
        torch.save({il: c.state_dict() for il, c in comps.items()}, OUT)
    print("saved", OUT, flush=True)
