import sys, time, torch
sys.path.insert(0, "/home/shi3z/.claude/jobs/f3672067/tmp/photon2")
import inkling_torch as IT
m = IT.Inkling()
for T in [1024, 1024]:
    toks = torch.randint(0, 200000, (T,), device="cuda")
    torch.cuda.synchronize(); t0 = time.time()
    lg = m.forward(toks)
    torch.cuda.synchronize()
    print("T=%d forward %.2fs  peak mem %.1f GB" % (T, time.time() - t0, torch.cuda.max_memory_allocated() / 1e9), flush=True)
