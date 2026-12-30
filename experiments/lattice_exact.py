"""Exact check of the pruning in lattice_grow.py: every time a branch is cut, rebuild a certificate in rational arithmetic.
A set Z is blocked if integer-exact edge forces f and pushes m >= 1 (all of them) balance at every vertex of Z:
sum_u f_uv (u - v) + sum_T m_vT n_T = 0. Pushes that are all positive lie strictly inside the cone of normals.
  ROBUST=1 python lattice_exact.py CLASS SECONDS RINGS [BANNED]"""
import sys, time
from fractions import Fraction
import numpy as np
from scipy.optimize import linprog
import lattice_grow as L

def solve_exact(A, b):          # one rational solution of A x = b, free variables 0; None if inconsistent
    M = [[Fraction(int(v)) for v in r] + [Fraction(int(c)) if isinstance(c, (int, np.integer)) else c] for r, c in zip(A, b)]; n = len(M[0]) - 1; piv = []; r = 0
    for c in range(n):
        p = next((i for i in range(r, len(M)) if M[i][c] != 0), None)
        if p is None: continue
        M[r], M[p] = M[p], M[r]; q = M[r][c]; M[r] = [v / q for v in M[r]]
        for i in range(len(M)):
            if i != r and M[i][c] != 0: k = M[i][c]; M[i] = [a - k * d for a, d in zip(M[i], M[r])]
        piv.append(c); r += 1
        if r == len(M): break
    if any(all(v == 0 for v in row[:-1]) and row[-1] != 0 for row in M): return None
    x = [Fraction(0)] * n
    for i, c in enumerate(piv): x[c] = M[i][-1]
    return x

class Exact(L.Grow):
    cuts = good = 0
    def open(s, done):
        s.Z = None; ok = s._open(done)
        if not ok:
            s.cuts += 1; s.good += s.certify(done, s.Z)
        return ok
    def _open(s, done):
        r = L.Grow.open(s, done)
        return r
    def certify(s, done, Z):
        T = {tuple(sorted((v, s.cyc[v][i], s.cyc[v][(i + 1) % 7]))): (v, s.cyc[v][i], s.cyc[v][(i + 1) % 7]) for v in done for i in range(7)}.values(); ids = {a: i for i, a in enumerate(Z)}
        cols = []; push = []
        for t in T:
            p = [s.pos[a] for a in t]; n = np.cross(p[1] - p[0], p[2] - p[0])
            for a in t:
                if a in ids: c = np.zeros(3 * len(Z), int); c[3 * ids[a]:3 * ids[a] + 3] = n; cols.append(c); push.append(1)
        for a, b in {tuple(sorted((t[i], t[(i + 1) % 3]))) for t in T for i in range(3)}:
            if a in ids and b in ids: c = np.zeros(3 * len(Z), int); d = s.pos[b] - s.pos[a]; c[3 * ids[a]:3 * ids[a] + 3] = d; c[3 * ids[b]:3 * ids[b] + 3] = -d; cols.append(c); push.append(0)
        A = np.array(cols).T; push = np.array(push)
        z = linprog(np.r_[push.astype(float)], A_eq=A, b_eq=np.zeros(len(A)), bounds=[(1, None) if q else (None, None) for q in push], method="highs-ds")
        if z.status != 0: return False
        # round to a nearby rational point, then correct exactly on the basic columns
        x = [Fraction(float(v)).limit_denominator(720) for v in z.x]; res = [-sum(int(A[i, j]) * x[j] for j in range(len(x)) if A[i, j]) for i in range(len(A))]
        if any(res):
            basic = [j for j in range(len(x)) if not push[j] or z.x[j] > 1 + 1e-9]; y = solve_exact(A[:, basic], res)
            if y is None: return False
            for j, v in zip(basic, y): x[j] += v
        return all(v > 0 for v, q in zip(x, push) if q) and all(sum(int(A[i, j]) * x[j] for j in range(len(x)) if A[i, j]) == 0 for i in range(len(A)))

if __name__ == "__main__":
    k, sec, rings = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]); ban = set(map(int, sys.argv[4].split(","))) if len(sys.argv) > 4 else set()
    R, cls = L.classes(); g = Exact(rings, sec, -1, cls, ban); g.pos.update({u: L.V[j].copy() for u, j in zip(g.cyc[0], R[k])}); g.run([0], g.order[1:])
    print(f"class {k} rings {rings} banned {sorted(ban)}: exhausted {g.full and g.found is None}, cuts {g.cuts}, with an exact certificate {g.good}", flush=True)
