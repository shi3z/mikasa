import sys, time, numpy as np, torch
sys.path.insert(0, "/home/shi3z/inkling-harness/engine")
sys.path.insert(0, "/tmp/mikasa_repo/ref")
import full_ref as FR
import layer0_ref as R
import inkling_torch as IT
toks = [371, 151451, 149879, 151194, 149884, 12, 7001, 333]
t0 = time.time()
model = R.Model(R.MODEL)
lout, lg_np = FR.run(model, toks)
print("numpy reference %.1fs" % (time.time() - t0), flush=True)
m = IT.Inkling()
t0 = time.time()
lg = m.forward(torch.tensor(toks, device="cuda")).float().cpu().numpy()
print("torch %.1fs" % (time.time() - t0), flush=True)
np.save("lg_np.npy", lg_np); np.save("lg_torch.npy", lg)
d = np.abs(lg - lg_np)
print("max|d| %.4g  mean|d| %.4g  rel %.3g" % (d.max(), d.mean(), d.max() / np.abs(lg_np).max()))
print("argmax equal per position:", (lg.argmax(-1) == lg_np.argmax(-1)).tolist())
