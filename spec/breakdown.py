"""Time breakdown of the adaptive speculative loop on one prompt (standard 544 by default).
Reports verify count, K (draft length) distribution, candidate supply, accepted/committed per verify, and the time
spent in verify (vfeed round trip), snap, restore, feed (recompute and plain steps), and Python (draft, choice).
chain=1 extends a short draft by drafting again from the extended history (prompt lookup chained, no model cost)."""
import sys, time
sys.path.insert(0, '/home/shi3z/inkling-harness/spec')
import spec_decode as sd
from adaptive import calibrate, choose_k, WIDTHS

PREFILL = [0.0]
def run(eng, prompt, n_gen, table, chain):
    T = dict(verify=0.0, snap=0.0, restore=0.0, feed=0.0, py=0.0)
    S = dict(nverify=0, nsnap=0, nrestore=0, nfeed=0, plain=0, drafted=0, accepted=0, committed=0, avail=[], ks=[])
    eng.cmd('reset')
    t0 = time.time(); pend = eng.feed(prompt); PREFILL[0] = time.time() - t0
    hist = list(prompt); out = []
    a_num, a_den = 1.6, 2.0
    t_all = time.time()
    while len(out) < n_gen:
        ts = time.time()
        g = pend; alpha = a_num / a_den
        cand, _ = sd.draft(hist + out + [g], 31)
        if chain:
            ext = list(cand)
            while len(ext) < 31:
                more, _ = sd.draft(hist + out + [g] + ext, 31 - len(ext))
                if not more: break
                ext += more
            cand = ext[:31]
        S['avail'].append(len(cand))
        k = choose_k(table, alpha, len(cand)) if cand else 0
        T['py'] += time.time() - ts
        if k == 0:
            t1 = time.time(); out.append(pend); pend = eng.feed([pend]); T['feed'] += time.time() - t1
            S['plain'] += 1; continue
        cand = cand[:k]; S['ks'].append(k)
        t1 = time.time(); eng.snap(0); T['snap'] += time.time() - t1; S['nsnap'] += 1
        t1 = time.time(); preds = eng.vfeed([g] + cand); T['verify'] += time.time() - t1; S['nverify'] += 1
        a = 0
        while a < len(cand) and preds[a] == cand[a]: a += 1
        S['drafted'] += len(cand); S['accepted'] += a
        a_num = 0.9 * a_num + a; a_den = 0.9 * a_den + len(cand)
        emitted = [g] + cand[:a]; out.extend(emitted); S['committed'] += len(emitted)
        if a < len(cand):
            t1 = time.time(); eng.restore(0); T['restore'] += time.time() - t1; S['nrestore'] += 1
            t1 = time.time(); pend = eng.feed(emitted); T['feed'] += time.time() - t1; S['nfeed'] += 1
        else:
            pend = preds[len(cand)]
    wall = time.time() - t_all
    return out[:n_gen], wall, T, S

if __name__ == '__main__':
    import spec_decode as sdm
    eng = sd.Engine()
    prompt = [int(x) for x in open(sys.argv[1]).read().split(',')]
    chain = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    ctx_base = [int(x) for x in open('/home/shi3z/inkling-harness/engine/dbg_tok/standard544.txt').read().split(',')]
    table = calibrate(eng, (ctx_base * 8)[:max(len(prompt), 512)])
    print('cost table (ms): ' + ', '.join('M%d f%.1f v%.1f' % (M, 1000*table[M][0], 1000*table[M][1]) for M in WIDTHS))
    out, wall, T, S = run(eng, prompt, 256, table, chain)
    import statistics as st
    n = len(out)
    print('chain=%d  tokens %d  wall %.2f s -> %.1f tok/s' % (chain, n, wall, n / wall))
    print('verifies %d  mean K %.2f  mean avail %.1f  max avail %d  K histogram %s' % (
        S['nverify'], st.mean(S['ks']) if S['ks'] else 0, st.mean(S['avail']), max(S['avail']),
        {k: S['ks'].count(k) for k in sorted(set(S['ks']))}))
    print('accept rate %.3f  mean accepted per verify %.2f  mean committed per verify %.2f  plain steps %d  restores %d' % (
        S['accepted'] / max(1, S['drafted']), S['accepted'] / max(1, S['nverify']),
        S['committed'] / max(1, S['nverify']), S['plain'], S['nrestore']))
    tot = wall
    print('prompt prefill (%d tokens) %.2f s, %.2f ms/token; end-to-end with prefill %.1f tok/s' % (len(prompt), PREFILL[0], 1000*PREFILL[0]/len(prompt), n / (wall + PREFILL[0])))
    for k in ['verify', 'snap', 'restore', 'feed', 'py']:
        print('  %-8s %7.2f s  %5.1f%%  (count %s)' % (k, T[k], 100 * T[k] / tot,
              {'verify': S['nverify'], 'snap': S['nsnap'], 'restore': S['nrestore'], 'feed': S['nfeed'] + S['plain'], 'py': '-'}[k]))
    other = tot - sum(T.values())
    print('  %-8s %7.2f s  %5.1f%%  (serve pipe + unaccounted)' % ('other', other, 100 * other / tot))
    eng.close()
