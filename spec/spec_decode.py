"""Prompt-lookup speculative decoding over the serve protocol (exact greedy, chunk-path reference).

Plain: feed one token at a time; the output is the greedy continuation of the chunk path (M=1).
Speculative: a draft from the longest earlier match of the current suffix, verified in one `vfeed`
(per-position argmax, chunk path with M = k+1); the rejected part is rolled back with snap/restore
and the accepted part is recomputed with `feed`. Greedy outputs are compared token by token.
"""
import subprocess, time, sys

ENGINE = '/home/shi3z/inkling-harness/engine/build_serve2'
MODEL = '/home/shi3z/inkling-harness/models/Inkling-2-Mini-UD-Q4_K_XL.gguf'

class Engine:
    def __init__(self):
        self.p = subprocess.Popen([ENGINE, MODEL, '/home/shi3z/inkling-harness/engine/out_spec'],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                  text=True, env={'MIKASA_SERVE': '1', 'PATH': '/usr/bin:/bin'})
        while True:
            l = self.p.stdout.readline()
            if not l or l.strip() == 'ready':
                break
        self.calls = 0
    def cmd(self, c):
        self.calls += 1
        self.p.stdin.write(c + '\n'); self.p.stdin.flush()
        return self.p.stdout.readline().strip()
    def feed(self, ids):
        r = self.cmd('feed ' + ' '.join(map(str, ids))).split()
        assert r[0] == 'pred', r
        return int(r[1])
    def vfeed(self, ids):
        r = self.cmd('vfeed ' + ' '.join(map(str, ids))).split()
        assert r[0] == 'vpred', r
        return [int(x) for x in r[1:]]
    def snap(self, k):
        assert self.cmd('snap %d' % k).startswith('ok'), 'snap'
    def restore(self, k):
        assert self.cmd('restore %d' % k).startswith('ok'), 'restore'
    def close(self):
        self.p.stdin.write('quit\n'); self.p.stdin.flush(); self.p.wait()

def draft(hist, kmax, nmin=2, nmax=4):
    """Prompt lookup: find the latest earlier occurrence of the longest suffix (length nmax..nmin) and copy its continuation."""
    L = len(hist)
    for n in range(min(nmax, L - 1), nmin - 1, -1):
        suf = hist[L - n:]
        # latest occurrence not overlapping the suffix itself
        for j in range(L - n - 1, -1, -1):
            if hist[j:j + n] == suf:
                cont = hist[j + n:j + n + kmax]
                if cont:
                    return cont, n
                break
    return [], 0

def plain(eng, prompt, n_gen):
    """Plain greedy: prefill the prompt, then one token per step (chunk path, M=1)."""
    eng.cmd('reset')
    pend = eng.feed(prompt)
    out = []
    for _ in range(n_gen):
        out.append(pend)
        pend = eng.feed([pend])
    return out

def speculative(eng, prompt, n_gen, kmax=7):
    eng.cmd('reset')
    pend = eng.feed(prompt)           # argmax after the prompt
    hist = list(prompt)
    out = []
    stats = dict(verify=0, accepted=0, drafted=0, emitted=0, rejected=0)
    while len(out) < n_gen:
        g = pend                         # the token that is certainly generated next
        cand, n = draft(hist + out + [g], kmax)   # the suffix includes g: candidates continue after g
        if not cand:
            # plain step
            out.append(pend)
            pend = eng.feed([pend])
            stats['emitted'] += 1
            continue
        inputs = [g] + cand              # verify: argmax after each input predicts the next draft token
        eng.snap(0)
        preds = eng.vfeed(inputs)        # preds[i] = argmax after inputs[i]
        stats['verify'] += 1
        a = 0
        while a < len(cand) and preds[a] == cand[a]:
            a += 1
        stats['drafted'] += len(cand); stats['accepted'] += a
        emitted = [g] + cand[:a]
        out.extend(emitted); stats['emitted'] += len(emitted)
        if a < len(cand):
            # rollback the rejected inputs and recompute the accepted part (exact state)
            eng.restore(0)
            stats['rejected'] += 1
            pend = eng.feed(emitted)     # last argmax after the accepted prefix
        else:
            pend = preds[len(cand)]      # argmax after the last draft token, state already advanced
    return out[:n_gen], stats

if __name__ == '__main__':
    eng = Engine()
    prompt = [int(x) for x in open('/home/shi3z/inkling-harness/engine/dbg_tok/standard544.txt').read().split(',')]
    n_gen = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    t = time.time(); ref = plain(eng, prompt, n_gen); tp = time.time() - t
    t = time.time(); spec, st = speculative(eng, prompt, n_gen); ts = time.time() - t
    print('plain  : %d tok in %.2f s (%.1f tok/s)' % (n_gen, tp, n_gen / tp))
    print('spec   : %d tok in %.2f s (%.1f tok/s)  %s' % (n_gen, ts, n_gen / ts, st))
    print('identical:', ref == spec)
    if ref != spec:
        d = next(i for i, (a, b) in enumerate(zip(ref, spec)) if a != b)
        print('first difference at', d, ref[d], spec[d])
    eng.close()
