"""Plot the perplexity benchmark (held-out WikiText tokens, Inkling 2 Mini) from the evaluation records."""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for fn in ["ppl_results.jsonl", "ppl_results_long.jsonl"]:
    rows += [json.loads(l) for l in open(os.path.join(HERE, fn)) if l.strip()]
rows = [r for r in rows if r.get("seg", 2048) in (4096, 8192, 16384) and r.get("nseg", 0) >= 4]

def label(r):
    if r["mode"] == "drop":
        return "drop older (window only)"
    f = r["comp"]
    if f.startswith("comp_pool"):
        s = int(f.split("S")[-1].split(".")[0])
        return f"attention pooling {8 // s}:1" if False else f"pooling, {s} slot{'s' if s > 1 else ''}/8 tokens (storage 1/{8 // s})"
    r_ = {"comp_C2.pt": 2, "comp_C4.pt": 4, "comp_layers.pt": 8}[f]
    return f"linear, storage 1/{r_}"

def storage(r):
    """storage fraction of the full-attention layers: 1/ratio (drop: window only)"""
    if r["mode"] == "drop":
        return 0.0
    f = r["comp"]
    if f.startswith("comp_pool"):
        s = int(f.split("S")[-1].split(".")[0])
        return s / 8
    return {"comp_C2.pt": 0.5, "comp_C4.pt": 0.25, "comp_layers.pt": 0.125}[f]

teacher = {4096: 6.101224, 8192: 5.824585, 16384: 5.685794}
for r in rows:
    if r["mode"] == "teacher":
        teacher[r["seg"]] = r["ppl"]

series = {}
for r in rows:
    if r["mode"] == "teacher":
        continue
    series.setdefault(label(r), {})[r["seg"]] = 100 * (r["ppl"] / teacher[r["seg"]] - 1)
order = ["drop older (window only)", "linear, storage 1/2", "linear, storage 1/4", "linear, storage 1/8",
         "pooling, 2 slots/8 tokens (storage 1/4)", "pooling, 1 slot/8 tokens (storage 1/8)"]
styles = {"drop older (window only)": ("gray", "x", "--"), "linear, storage 1/2": ("tab:blue", "o", "-"),
          "linear, storage 1/4": ("tab:cyan", "o", "--"), "linear, storage 1/8": ("tab:purple", "o", ":"),
          "pooling, 2 slots/8 tokens (storage 1/4)": ("tab:red", "s", "-"),
          "pooling, 1 slot/8 tokens (storage 1/8)": ("tab:orange", "s", "-")}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
ctx = [4096, 8192, 16384]
for name in order:
    if name not in series:
        continue
    c, m, ls = styles[name]
    xs = [k for k in ctx if k in series[name]]
    ax1.plot([x / 1024 for x in xs], [series[name][k] for k in xs], color=c, marker=m, linestyle=ls, label=name)
ax1.axhline(5, color="black", linewidth=1, linestyle="-.")
ax1.text(4.1, 5.15, "+5% budget", fontsize=9)
ax1.set_xlabel("context length (K tokens)")
ax1.set_ylabel("perplexity increase vs. unmodified model (%)")
ax1.set_title("Perplexity overhead vs. context length")
ax1.set_xticks([4, 8, 16])
ax1.grid(alpha=0.3)
ax1.legend(fontsize=8, loc="upper left")

# right: at 16K, KV kept for the whole model (8 full layers + 40 SWA layers of 1024) vs overhead
T = 16384
base = 8 * T + 40 * 1024
for name in order:
    if name not in series or 16384 not in series[name]:
        continue
    rr = [r for r in rows if r["mode"] != "teacher" and label(r) == name and r["seg"] == 16384][0]
    s = storage(rr)
    full = 1024 + (T - 1024) * s if s > 0 else 1024
    kv = 100 * (8 * full + 40 * 1024) / base
    c, m, _ = styles[name]
    ax2.scatter(kv, series[name][16384], color=c, marker=m, s=90, zorder=3)
    ax2.annotate(name, (kv, series[name][16384]), textcoords="offset points", xytext=(6, 6), fontsize=8)
ax2.axhline(5, color="black", linewidth=1, linestyle="-.")
ax2.set_xlabel("KV cache kept, whole model at 16K (% of full)")
ax2.set_ylabel("perplexity increase at 16K (%)")
ax2.set_title("Memory vs. quality trade-off at 16K")
ax2.invert_xaxis()
ax2.grid(alpha=0.3)
fig.suptitle("Compressed older KV for the full-attention layers (Inkling 2 Mini, WikiText-103 valid, 65K tokens per point)",
             fontsize=10)
fig.tight_layout()
out = os.path.join(HERE, "bench_ppl.png")
fig.savefig(out, dpi=130)
print(out)
