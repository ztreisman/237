"""lattice_grow.py with shut hinges. Stars: the 22 types that shut_stars.py finds possible. The second copy lies on one side of each triangle;
that side carries over across an open hinge but may switch across a shut one (all choices are tried).
  python lattice_shut.py TYPE SECONDS RINGS [open]     TYPE 0-21; 'open' allows only stars without repeats (comparison with lattice_grow.py)"""
import itertools, json, os, sys, time
from collections import Counter
import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog
from lattice_stack import V, ADJ, IDX, MS
from lattice_grow import Grow
import shut_stars

def types():
    p = "runs/shut_types.json"
    if not os.path.exists(p): json.dump([w for w in sorted(shut_stars.walks()) if str(shut_stars.test(w)) == "sat"], open(p, "w"))
    W = [tuple(w) for w in json.load(open(p))]; W.sort(key=lambda w: (len(set(w)) < 7, w)); T = {}
    sym = [[IDX[tuple(int(t) for t in M @ V[a])] for a in range(12)] for M in MS]
    for k, w in enumerate(W):
        for g in sym:
            for i in range(7): T[tuple(g[w[(i + s) % 7]] for s in range(7))] = k; T[tuple(g[w[(i - s) % 7]] for s in range(7))] = k
    return W, T

class Shut(Grow):
    def __init__(s, rings, seconds, T): super().__init__(rings, seconds, -1, T, set()); s.sg = {}; s.t0 = {}
    tri_ = staticmethod(lambda a, b, c: tuple(sorted((a, b, c))))
    def fill(s, v):
        c, p = s.cyc[v], s.pos[v]; have = [IDX[tuple((s.pos[u] - p).tolist())] if u in s.pos else None for u in c]; k = next(i for i in range(7) if have[i] is not None); c = c[k:] + c[:k]; have = have[k:] + have[:k]; out = []
        def go(pr):
            i = len(pr)
            if i == 7:
                if pr[0] in ADJ[pr[-1]] and tuple(pr) in s.cls: out.append({u: p + V[j] for u, j in zip(c, pr) if u not in s.pos})
                return
            for j in ([have[i]] if have[i] is not None else ADJ[pr[-1]]):
                if j in ADJ[pr[-1]]: go(pr + [j])
        go([have[0]]); return out
    def signs(s, v):            # all side choices for the triangles at v that agree with what is known
        c = s.cyc[v]; t = [s.tri_(v, c[i], c[(i + 1) % 7]) for i in range(7)]; P = lambda u: tuple(s.pos[u].tolist()); out = []
        opn = [P(c[i - 1]) != P(c[(i + 1) % 7]) for i in range(7)]          # hinge v-c_i between t_{i-1} and t_i
        beyond = []
        for i in range(7):       # the triangle across the edge c_i c_{i+1}
            a, b = c[i], c[(i + 1) % 7]; w = s.across.get((b, a)); w = w if w != v else s.across.get((a, b)); q = s.sg.get(s.tri_(a, b, w)) if w is not None else None
            beyond.append(q if q is not None and P(w) != P(v) else None)
        def go(x):
            i = len(x)
            if i == 7:
                if not opn[0] or x[0] == x[6]: out.append({a: b for a, b in zip(t, x) if a not in s.sg})
                return
            for q in (1, -1):
                if s.sg.get(t[i], q) == q and (i == 0 or not opn[i] or x[-1] == q) and beyond[i] in (None, q): go(x + [q])
        go([]); return out
    def blocked(s, done):
        T = {s.tri_(v, s.cyc[v][i], s.cyc[v][(i + 1) % 7]): (v, s.cyc[v][i], s.cyc[v][(i + 1) % 7]) for v in done for i in range(7)}; N = {}
        for k, t in T.items():
            p = [s.pos[a] for a in t]; n = np.cross(p[1] - p[0], p[2] - p[0]) * s.sg[k]
            for a in t: N.setdefault(a, []).append(n)
        E = {tuple(sorted((t[i], t[(i + 1) % 3]))) for t in T.values() for i in range(3)}; Z = [a for a in N if np.linalg.matrix_rank(np.array(N[a])) == 3]
        while Z:
            ids = {a: i for i, a in enumerate(Z)}; m = len(Z); r, c, x = [], [], []; q = 0
            for a in Z:
                for n in N[a]: r += [q] * 3; c += [3 * ids[a] + j for j in range(3)]; x += (-n).tolist(); q += 1
                r += [q] * 4; c += [3 * ids[a] + j for j in range(3)] + [3 * m + ids[a]]; x += (-sum(N[a])).tolist() + [1]; q += 1
            B = sp.csr_matrix((x, (r, c)), (q, 4 * m)); In = [e for e in E if e[0] in ids and e[1] in ids]; r, c, x = [], [], []
            for i, (a, b) in enumerate(In): d = (s.pos[b] - s.pos[a]).tolist(); r += [i] * 6; c += [3 * ids[a] + j for j in range(3)] + [3 * ids[b] + j for j in range(3)]; x += d + [-j for j in d]
            s.lps += 1; z = linprog(np.r_[np.zeros(3 * m), -np.ones(m)], B, np.zeros(q), sp.csr_matrix((x, (r, c)), (len(In), 4 * m)) if In else None, np.zeros(len(In)) if In else None, [(None, None)] * (3 * m) + [(0, 1)] * m, method="highs")
            if z.status != 0: return False
            keep = [a for a in Z if z.x[3 * m + ids[a]] < 1e-7]
            if len(keep) == m: s.Z = list(Z); return True
            Z = keep
        return False
    def run(s, done, todo):
        s.best = max(s.best, len(done))
        if not todo: s.found = dict(s.pos); return True
        if time.time() > s.stop: s.full = False; return True
        best = None
        for v in todo:
            if v in s.pos:
                f = s.fill(v)
                if best is None or len(f) < len(best[1]): best = v, f
                if len(f) <= 1: break
        v, opt = best; rest = [u for u in todo if u != v]
        for o in opt:
            s.pos.update(o)
            for g in s.signs(v):
                s.sg.update(g); s.nodes[len(done) + 1] += 1
                if not s.blocked(done + [v]) and s.run(done + [v], rest): return True
                for t in g: del s.sg[t]
            for u in o: del s.pos[u]
        return False
    def start(s, w):
        s.across = {(f[i], f[(i + 1) % 3]): f[(i + 2) % 3] for f in s.F for i in range(3)}; s.pos.update({u: V[j].copy() for u, j in zip(s.cyc[0], w)}); out = False
        for g in s.signs(0):
            if g[s.tri_(0, s.cyc[0][0], s.cyc[0][1])] != 1: continue           # w -> -w
            s.sg = dict(g)
            if not s.blocked([0]) and s.run([0], s.order[1:]): return
        s.sg = {}

if __name__ == "__main__":
    k, sec, rings = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]); W, T = types()
    if len(sys.argv) > 4: T = {w: q for w, q in T.items() if len(set(w)) == 7}
    g = Shut(rings, sec, T); g.start(W[k])
    print(f"type {k} {W[k]} rings {rings}{' open only' if len(sys.argv) > 4 else ''}: most stars {g.best} of {len(g.order)} found {g.found is not None} exhausted {g.full and g.found is None} LPs {g.lps} last levels {dict(sorted(g.nodes.items())[-4:])}", flush=True)
