"""Phase 3: adaptive verification width for prompt-lookup speculative decoding (exact greedy).

The draft length k is chosen per step from the measured cost table (feed / vfeed per width, calibrated at the
current context) and the online acceptance estimate alpha:
    E(k)    = sum_{i=0..k} alpha^i            expected tokens advanced by one verify of width k+1
    cost(k) = vfeed(k+1) + (1 - alpha^k) * feed(E(k))  (rejection: restore + recompute the accepted part)
    score(k)= E(k) / cost(k);  plain decoding has score 1 / feed(1)
The largest width not exceeding the available candidate length is used; if plain has the best score, plain is used.
"""
import sys, time
sys.path.insert(0, '/home/shi3z/inkling-harness/spec')
import spec_decode as sd

WIDTHS = [1, 2, 4, 8, 16, 32]          # verify widths (k+1); graphs are captured for these

def calibrate(eng, ctx, reps=3):
    """Cost table at the current context: feed and vfeed per width (min over reps), state restored afterwards."""
    eng.cmd('reset'); eng.feed(ctx)
    table = {}
    base = 1000
    for M in WIDTHS:
        ids = [base + i for i in range(M)]
        eng.feed(ids); eng.cmd('restore 0') if False else None
        tf, tv = [], []
        for _ in range(reps):
            eng.cmd('snap 0'); t = time.time(); eng.feed(ids); tf.append(time.time() - t); eng.cmd('restore 0')
        for _ in range(reps):
            eng.cmd('snap 0'); t = time.time(); eng.vfeed(ids); tv.append(time.time() - t); eng.cmd('restore 0')
        table[M] = (min(tf), min(tv))
    return table

def feed_cost(table, n):
    for M in WIDTHS:
        if M >= n:
            return table[M][0]
    return table[WIDTHS[-1]][0]

def choose_k(table, alpha, avail):
    """Best draft length among the widths (k = M-1) that the candidate supply allows."""
    best_k, best = 0, 1.0 / table[1][0]
    for M in WIDTHS:
        k = M - 1
        if k == 0 or k > avail:
            continue
        E = sum(alpha ** i for i in range(k + 1))
        cost = table[M][1] + (1 - alpha ** k) * feed_cost(table, int(round(E)))
        score = E / cost
        if score > best:
            best_k, best = k, score
    return best_k

def draft_chain(hist, kmax):
    """Prompt-lookup draft extended to kmax tokens by drafting again from the extended history (no model cost)."""
    cand, _ = sd.draft(hist, kmax)
    while cand and len(cand) < kmax:
        more, _ = sd.draft(hist + cand, kmax - len(cand))
        if not more:
            break
        cand = cand + more
    return cand

def adaptive(eng, prompt, n_gen, table, kmax_widths=WIDTHS):
    eng.cmd('reset')
    pend = eng.feed(prompt)
    hist = list(prompt)
    out = []
    a_num, a_den = 1.6, 2.0            # acceptance prior 0.8 (optimistic start so that verification is tried), decayed per verify
    stats = dict(verify=0, plain=0, accepted=0, drafted=0, rejected=0, ks={})
    plain_run = 0
    fails = 0
    while len(out) < n_gen:
        g = pend
        alpha = a_num / a_den
        cand = draft_chain(hist + out + [g], max(WIDTHS) - 1)
        k = choose_k(table, alpha, len(cand)) if cand else 0
        # low recent acceptance: stay on plain decoding; probe a verification only at a growing interval
        probe_gap = 6 if alpha >= 0.3 else min(64, 16 * (2 ** fails))
        if k == 0 and alpha < 0.3 and plain_run < probe_gap:
            k = 0
        elif k == 0 and cand and plain_run >= probe_gap:
            # exploration: plain steps do not update alpha, so probe a verification now and then
            k = max(w - 1 for w in WIDTHS if w - 1 <= len(cand))
        if k == 0:
            out.append(pend); pend = eng.feed([pend]); stats['plain'] += 1; plain_run += 1
            continue
        plain_run = 0
        cand = cand[:k]
        stats['ks'][k] = stats['ks'].get(k, 0) + 1
        eng.snap(0)
        preds = eng.vfeed([g] + cand)
        stats['verify'] += 1
        a = 0
        while a < len(cand) and preds[a] == cand[a]:
            a += 1
        stats['accepted'] += a; stats['drafted'] += len(cand)
        a_num = 0.9 * a_num + a; a_den = 0.9 * a_den + len(cand)
        fails = 0 if a > 0 else min(fails + 1, 4)   # consecutive rejected probes back off the next probe
        emitted = [g] + cand[:a]
        out.extend(emitted)
        if a < len(cand):
            eng.restore(0); stats['rejected'] += 1
            pend = eng.feed(emitted)
        else:
            pend = preds[len(cand)]
    return out[:n_gen], stats

if __name__ == '__main__':
    eng = sd.Engine()
    names = sys.argv[1:] or ['copy_prompt.txt', 'rep_prompt.txt']
    ctx_base = [int(x) for x in open('/home/shi3z/inkling-harness/engine/dbg_tok/standard544.txt').read().split(',')]
    for name in names:
        prompt = [int(x) for x in open(name).read().split(',')]
        table = calibrate(eng, (ctx_base * 8)[:max(len(prompt), 512)])
        t = time.time(); ref = sd.plain(eng, prompt, 256); tp = time.time() - t
        t = time.time(); spec, st = adaptive(eng, prompt, 256, table); ts = time.time() - t
        first = next((i for i, (a, b) in enumerate(zip(ref, spec)) if a != b), min(len(ref), len(spec)))
        print('%-18s plain %5.1f tok/s | adaptive %5.1f tok/s | verify %3d plain-steps %3d accept %.2f rejected %3d ks %s identical %s match %.3f first-diff %d' % (
            name, 256 / tp, 256 / ts, st['verify'], st['plain'], st['accepted'] / max(1, st['drafted']), st['rejected'], st['ks'], ref == spec,
            first / max(1, len(ref)), first))
    eng.close()
