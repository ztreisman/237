"""lattice_shut.py plus: the sheet itself must open up without crossing. One small displacement u of all vertices, (u_a - u_b).(a - b) = 0 on
edges, must uncross every star (rules of shut_stars.py) and order every pair of coincident triangles. First order only (z3, exact).
  python lattice_layer.py TYPE SECONDS RINGS [self]      'self': only ask whether one sheet exists, no second copy
SEED=n in the environment tries the completions in random order."""
import functools, itertools, os, random, sys
import numpy as np
import z3
from lattice_stack import V, ADJ, IDX
from lattice_shut import Shut, types
from shut_stars import FR

class Layer(Shut):
    alone = False; zcuts = 0; rnd = random.Random(int(os.environ['SEED'])) if os.environ.get('SEED') else None
    def setup(s):
        s.z = z3.SolverFor("QF_LRA"); s.u = [[z3.Real(f"u{v}_{i}") for i in range(3)] for v in range(s.D.n)]; s.z.add([x == 0 for x in s.u[0]]); s.cl = []
    def pos_any(s, alts):
        """alts: alternatives [(a, b, d), ...] meaning (u_a - u_b).d > 0 for all listed"""
        s.cl.append(alts); s.z.add(z3.Or([z3.And([s.dot(a, b, d) > 0 for a, b, d in alt]) for alt in alts]))
    def dot(s, a, b, d): return sum(int(d[i]) * (s.u[a][i] - s.u[b][i]) for i in range(3) if d[i])
    @staticmethod
    @functools.lru_cache(None)
    def facets(A, B):
        """normals m of the cone spanned by A and -B (A, B: pairs of edge directions at a common corner). Shifting B by D separates the two
        triangles there iff m.D < 0 for some m. Empty if the cone has no interior (coplanar triangles that do not overlap)."""
        G = np.array([*A, *(tuple(-x for x in b) for b in B)]); out = set()
        if np.linalg.matrix_rank(G) < 3: return ()
        for i, j in itertools.combinations(range(4), 2):
            n = np.cross(G[i], G[j])
            for m in (n, -n):
                if m.any() and (G @ m >= 0).all(): out.add(tuple(int(x) for x in m // np.gcd.reduce(m)))
        return tuple(sorted(out))
    def add(s, v):
        """constraints of the star of v against everything placed so far; returns the triangles that are new"""
        c = s.cyc[v]; Z = s.z; new = []
        for i in range(7):
            Z.add(s.dot(c[i], v, s.pos[c[i]] - s.pos[v]) == 0); j = (i + 1) % 7; Z.add(s.dot(c[i], c[j], s.pos[c[i]] - s.pos[c[j]]) == 0)
        for i in range(7):
            t = (v, c[i], c[(i + 1) % 7]); k = s.tri_(*t)
            if k in s.have: continue
            P = {tuple(s.pos[a].tolist()): a for a in t}
            near = {q for p in P for q in s.lay.get(p, ())}
            for q in near:
                Q = s.where[q]; com = [p for p in P if p in Q]; dif = [p for p in com if P[p] != Q[p]]
                if not dif: continue
                if len(com) == 3:
                    x = sorted(P); n = np.cross(np.subtract(x[1], x[0]), np.subtract(x[2], x[0])); s.pos_any([[(P[p], Q[p], n) for p in dif], [(Q[p], P[p], n) for p in dif]]); continue
                rel = lambda R, p: tuple(sorted(tuple(int(b - a) for a, b in zip(p, r)) for r in R if r != p)); fs = [set(s.facets(rel(P, p), rel(Q, p))) for p in dif]
                if len(com) == 2:                    # common edge: the same separating plane at both ends (sufficient, slightly stricter than necessary)
                    f = set.intersection(*fs) if len(fs) > 1 else fs[0]
                    alts = [[(P[p], Q[p], m) for p in dif] for m in f]
                    if not f:                        # coplanar, on opposite sides of the edge: apart in the plane, or one above the other
                        p, q_ = com; x = next(r for r in P if r not in com); e = np.subtract(q_, p); n = np.cross(e, np.subtract(x, p)); m = np.cross(n, e)      # m points into P's side
                        alts = [[(P[p], Q[p], m) for p in dif], [(P[p], Q[p], n) for p in dif], [(Q[p], P[p], n) for p in dif]]
                    s.pos_any(alts)
                elif fs[0]: s.pos_any([[(P[dif[0]], Q[dif[0]], m)] for m in fs[0]])
            s.have.add(k); new.append(k); s.where[k] = P
            for p in P: s.lay.setdefault(p, []).append(k)
        return new
    def drop(s, new):
        for k in reversed(new):
            s.have.discard(k)
            for p in s.where.pop(k): s.lay[p].pop()
    def roomy(s):
        """keep the choices of the solver's model and maximise the smallest gap with |u| <= 1"""
        from scipy.optimize import linprog; from scipy import sparse as sp
        s.z.check(); m = s.z.model(); f = lambda x: (lambda q: q.numerator_as_long() / q.denominator_as_long())(m.eval(x, model_completion=True)); U = np.array([[f(x) for x in r] for r in s.u]); n = len(U); r, c, x = [], [], []; k = 0
        for alts in s.cl:
            best = max(alts, key=lambda alt: min((U[a] - U[b]) @ np.asarray(d) / np.linalg.norm(d) for a, b, d in alt))
            for a, b, d in best:
                d = np.asarray(d) / np.linalg.norm(d); r += [k] * 7; c += [3 * a, 3 * a + 1, 3 * a + 2, 3 * b, 3 * b + 1, 3 * b + 2, 3 * n]; x += [*(-d), *d, 1]; k += 1
        A = sp.csr_matrix((x, (r, c)), (k, 3 * n + 1)); r, c, x = [], [], []; E = s.D.E
        for i, (a, b) in enumerate(E): d = (s.pos[int(a)] - s.pos[int(b)]).tolist(); r += [i] * 6; c += [3 * int(a) + j for j in range(3)] + [3 * int(b) + j for j in range(3)]; x += d + [-j for j in d]
        z = linprog(np.r_[np.zeros(3 * n), -1], A, np.zeros(k), sp.csr_matrix((x, (r, c)), (len(E), 3 * n + 1)), np.zeros(len(E)), [(-1, 1)] * (3 * n) + [(0, None)], method="highs")
        return (z.x[:-1].reshape(n, 3), -z.fun) if z.status == 0 else (U, 0)
    def signs(s, v): return [{}] if s.alone else super().signs(v)
    def blocked(s, done): return False if s.alone else super().blocked(done)
    def run(s, done, todo):
        import time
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
        if s.rnd: s.rnd.shuffle(opt)
        for o in opt:
            s.pos.update(o); s.z.push(); ncl = len(s.cl); new = s.add(v); s.nodes[len(done) + 1] += 1
            if s.z.check() == z3.unsat: s.zcuts += 1
            else:
                for g in s.signs(v):
                    s.sg.update(g)
                    if not s.blocked(done + [v]) and s.run(done + [v], rest): return True
                    for t in g: del s.sg[t]
            s.drop(new); s.z.pop(); del s.cl[ncl:]
            for u in o: del s.pos[u]
        return False
    def go(s, w):
        s.have = set(); s.lay = {}; s.where = {}; s.setup(); s.across = {(f[i], f[(i + 1) % 3]): f[(i + 2) % 3] for f in s.F for i in range(3)}
        s.pos.update({u: V[j].copy() for u, j in zip(s.cyc[0], w)}); s.add(0)
        if s.z.check() == z3.unsat: return
        for g in s.signs(0):
            if g and g[s.tri_(0, s.cyc[0][0], s.cyc[0][1])] != 1: continue
            s.sg = dict(g)
            if not s.blocked([0]) and s.run([0], s.order[1:]): return

if __name__ == "__main__":
    k, sec, rings = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]); W, T = types(); g = Layer(rings, sec, T); g.alone = len(sys.argv) > 4; g.go(W[k])
    print(f"type {k} {W[k]} rings {rings}{' one sheet' if g.alone else ' two sheets'}: most stars {g.best} of {len(g.order)} found {g.found is not None} exhausted {g.full and g.found is None} LPs {g.lps} layer cuts {g.zcuts}", flush=True)
    if g.found:
        U, t = g.roomy(); print("   smallest first-order gap", "%.2g" % t, "conditions", len(g.cl), flush=True)
        np.savez(f"runs/layer_k{rings}_t{k}{'_one' if g.alone else ''}.npz", X0=np.array([g.found[v] for v in range(g.D.n)]) / 2 ** .5, U=U)
