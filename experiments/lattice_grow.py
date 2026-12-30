"""Depth-first growth of {3,7} patches in the FCC lattice (sheets may coincide, stars may not cross themselves) that still admit a
one-sided motion w: w_v.n_T >= 1 at every corner, (w_u-w_v).(u-v) = 0 on every edge. Exhausting the tree proves that none reaches the goal.
With ROBUST=1 in the environment a branch is cut only if there is a set Z of vertices such that w_v.n_T >= 0 on Z and the edges inside Z
force w = 0 on Z. That excludes real disjoint copies at every scale (theory/parity_lemma.md, section 5), not only strict motions.
  python lattice_grow.py CLASS SECONDS SEED|-1 [RINGS [BANNED,..]]
Always branches on the star with the fewest completions. BANNED classes may not be used at any star of the patch."""
import os, sys, time, random
import numpy as np
from collections import Counter
from scipy import sparse as sp
from scipy.optimize import linprog
from lattice_stack import stars, V, ADJ, IDX, MS, info
from tiling import Disk

ROBUST = os.environ.get('ROBUST') == '1'
canon = lambda c: min(min(tuple(x[(i + s) % 7] for s in range(7)) for i in range(7)) for x in [tuple(IDX[tuple(int(t) for t in M @ V[a])] for a in c) for M in MS])

def classes():
    seen = {}; reps = []; cls = {}
    for c in stars():
        k = canon(c)
        if k not in seen: seen[k] = len(reps); reps.append(c)
        for i in range(7): cls[tuple(c[(i + s) % 7] for s in range(7))] = seen[k]
    return reps, cls

class Grow:
    def __init__(s, rings, seconds, seed, cls, banned):
        s.cls, s.ban = cls, banned
        D = Disk(rings); s.D = D; s.F = [tuple(int(a) for a in f) for f in D.F]; s.ring = D.ring; s.rng = random.Random(seed) if seed >= 0 else None; s.stop = time.time() + seconds
        nx = [{} for _ in range(D.n)]; s.tri = {}
        for f in s.F:
            for j in range(3): nx[f[j]][f[(j + 1) % 3]] = f[(j + 2) % 3]
        s.order = [v for v in range(D.n) if s.ring[v] < rings]; s.cyc = {}
        for v in s.order:
            c = [next(iter(nx[v]))]
            while len(c) < 7: c.append(nx[v][c[-1]])
            s.cyc[v] = c
        s.pos = {0: np.zeros(3, int)}; s.best = 0; s.lps = 0; s.nodes = Counter(); s.full = True; s.found = None
        s.need = {r: sum(1 for v in s.order if s.ring[v] < r) for r in range(1, rings + 1)}
    def feasible(s, done, w=False):
        T = sorted({tuple(sorted((v, s.cyc[v][i], s.cyc[v][(i + 1) % 7]))): (v, s.cyc[v][i], s.cyc[v][(i + 1) % 7]) for v in done for i in range(7)}.values())
        ids = {}; [ids.setdefault(a, len(ids)) for t in T for a in t]; E = {tuple(sorted((t[i], t[(i + 1) % 3]))) for t in T for i in range(3)}
        r, c, x = [], [], []
        for i, t in enumerate(T):
            p = [s.pos[a] for a in t]; n = np.cross(p[1] - p[0], p[2] - p[0])
            for j in range(3): r += [3 * i + j] * 3; c += [3 * ids[t[j]] + q for q in range(3)]; x += (-n).tolist()
        B = sp.csr_matrix((x, (r, c)), (3 * len(T), 3 * len(ids))); r, c, x = [], [], []
        for i, (a, b) in enumerate(E):
            d = (s.pos[b] - s.pos[a]).tolist(); r += [i] * 6; c += [3 * ids[a] + q for q in range(3)] + [3 * ids[b] + q for q in range(3)]; x += d + [-q for q in d]
        A = sp.csr_matrix((x, (r, c)), (len(E), 3 * len(ids))); s.lps += 1
        z = linprog(np.zeros(3 * len(ids)), B, -np.ones(B.shape[0]), A, np.zeros(len(E)), (None, None), method="highs")
        return z.x.reshape(-1, 3) if w and z.status == 0 else z.status != 2      # only a proven infeasible answer prunes
    def open(s, done):
        """True unless some set Z of vertices is blocked at every scale"""
        T = {tuple(sorted((v, s.cyc[v][i], s.cyc[v][(i + 1) % 7]))): (v, s.cyc[v][i], s.cyc[v][(i + 1) % 7]) for v in done for i in range(7)}.values()
        N = {}
        for t in T:
            p = [s.pos[a] for a in t]; n = np.cross(p[1] - p[0], p[2] - p[0])
            for a in t: N.setdefault(a, []).append(n)
        E = {tuple(sorted((t[i], t[(i + 1) % 3]))) for t in T for i in range(3)}; Z = [a for a in N if np.linalg.matrix_rank(np.array(N[a])) == 3]
        while Z:
            ids = {a: i for i, a in enumerate(Z)}; m = len(Z); r, c, x, b = [], [], [], []; q = 0
            for a in Z:                         # -n.w <= 0;  s_a - sum n.w <= 0
                for n in N[a]: r += [q] * 3; c += [3 * ids[a] + j for j in range(3)]; x += (-n).tolist(); q += 1
                r += [q] * 4; c += [3 * ids[a] + j for j in range(3)] + [3 * m + ids[a]]; x += (-sum(N[a])).tolist() + [1]; q += 1
            B = sp.csr_matrix((x, (r, c)), (q, 4 * m)); In = [(a, b) for a, b in E if a in ids and b in ids]; r, c, x = [], [], []
            for i, (a, b) in enumerate(In):
                d = (s.pos[b] - s.pos[a]).tolist(); r += [i] * 6; c += [3 * ids[a] + j for j in range(3)] + [3 * ids[b] + j for j in range(3)]; x += d + [-j for j in d]
            A = sp.csr_matrix((x, (r, c)), (len(In), 4 * m)) if In else None; s.lps += 1
            z = linprog(np.r_[np.zeros(3 * m), -np.ones(m)], B, np.zeros(q), A, np.zeros(len(In)) if In else None, [(None, None)] * (3 * m) + [(0, 1)] * m, method="highs")
            if z.status != 0: return True
            keep = [a for a in Z if z.x[3 * m + ids[a]] < 1e-7]
            if any(1e-7 <= z.x[3 * m + ids[a]] < 1 - 1e-6 for a in Z): s.odd = getattr(s, "odd", 0) + 1        # cones scale, so 0 or 1 is expected
            if len(keep) == m: s.Z = list(Z); return False
            Z = keep
        return True
    def fill(s, v):                # all ways to complete the star of v
        c, p = s.cyc[v], s.pos[v]; have = [IDX[tuple((s.pos[u] - p).tolist())] if u in s.pos else None for u in c]
        k = next((i for i in range(7) if have[i] is not None and have[i - 1] is None), 0); c = c[k:] + c[:k]; have = have[k:] + have[:k]; out = []
        def go(i, pr):
            if i == 7:
                if pr[0] in ADJ[pr[-1]] and s.cls[tuple(pr)] not in s.ban: out.append(dict(zip(c, pr)))
                return
            for j in ([have[i]] if have[i] is not None else ADJ[pr[-1]]):
                if j not in pr and j in ADJ[pr[-1]] and not (have[i] is None and j in have): go(i + 1, pr + [j])
        if have[0] is not None: go(1, [have[0]])
        return [{u: p + V[j] for u, j in o.items() if u not in s.pos} for o in out]
    def run(s, done, todo):
        """done: stars finished; todo: stars still to fill, all touching the patch or not yet"""
        s.best = max(s.best, len(done))
        if not todo: s.found = dict(s.pos); return True
        if time.time() > s.stop: s.full = False; return True
        best = None
        for v in todo:
            if v not in s.pos: continue
            f = s.fill(v)
            if best is None or len(f) < len(best[1]): best = v, f
            if len(f) <= 1: break
        v, opt = best
        if s.rng: s.rng.shuffle(opt)
        for o in opt:
            s.pos.update(o); s.nodes[len(done) + 1] += 1
            if (s.open(done + [v]) if ROBUST else s.feasible(done + [v])) and s.run(done + [v], [u for u in todo if u != v]): return True
            for u in o: del s.pos[u]
        return False

if __name__ == "__main__":
    k, sec, seed = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]); rings = int(sys.argv[4]) if len(sys.argv) > 4 else 4
    ban = set(map(int, sys.argv[5].split(","))) if len(sys.argv) > 5 else set(); R, cls = classes(); g = Grow(rings, sec, seed, cls, ban); c = R[k]
    g.pos.update({u: V[j].copy() for u, j in zip(g.cyc[0], c)}); g.run([0], g.order[1:])
    print(f"{'ROBUST ' if ROBUST else ''}class {k} rings {rings} banned {sorted(ban)} seed {seed}: most stars completed {g.best} of {len(g.order)} found {g.found is not None} exhausted {g.full and g.found is None} LPs {g.lps} odd {getattr(g, 'odd', 0)} largest levels {dict(sorted(g.nodes.items())[-6:])}", flush=True)
    if g.found: np.save(f"runs/lattice_k{rings}_c{k}_s{seed}.npy", np.array([g.found[v] for v in range(g.D.n)]))
