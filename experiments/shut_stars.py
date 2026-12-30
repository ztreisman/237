"""Which stars with shut hinges are limits of embedded stars?  Exhaustive over closed 7-walks (steps of 60 degrees, repeats allowed) on the
12 directions of the FCC lattice. The link of the star is a curve on the sphere; displace each corner by a small tangent vector t_i.
Edge lengths to first order: t_i.x_j + t_j.x_i = 0 for consecutive corners. Two passes of the curve near the same corner or along the same
arc must not cross. Exact linear arithmetic (z3); strict inequalities, so the answer is about generic first-order displacements.
  python shut_stars.py PART PARTS"""
import itertools, sys, time
from collections import Counter
import numpy as np
import z3
from lattice_stack import V, ADJ, IDX, MS

def walks():
    out = {}; sym = [[IDX[tuple(int(t) for t in M @ V[a])] for a in range(12)] for M in MS]
    def canon(w): return min(min(min(tuple(g[w[(i + s) % 7]] for s in range(7)), tuple(g[w[(i - s) % 7]] for s in range(7))) for i in range(7)) for g in sym)
    def go(w):
        if len(w) == 7:
            if w[0] in ADJ[w[-1]]: k = canon(w); out[k] = out.get(k, 0) + 1
            return
        for j in ADJ[w[-1]]: go(w + [j])
    go([0]); return out

def frame(a):                           # two integer tangent directions at V[a]
    b = ADJ[a][0]; t = 2 * V[b] - V[a]; return t, np.cross(V[a], t)

FR = [frame(a) for a in range(12)]
TAN = {(a, b): tuple(int(x) for x in ((2 * V[b] - V[a]) @ FR[a][0], (2 * V[b] - V[a]) @ FR[a][1])) for a in range(12) for b in ADJ[a]}   # not normalised: see scale
def tan2(a, b):                         # direction of the arc a->b in an orthonormal-up-to-common-scale frame; |FR0|^2 = 6, |FR1|^2 = 12
    t = 2 * V[b] - V[a]; return int(t @ FR[a][0]) * 2, int(t @ FR[a][1])     # coefficients of t in the basis FR (times 12)

def test(w):
    s = z3.SolverFor("QF_LRA"); q = [(z3.Real(f"p{i}"), z3.Real(f"q{i}")) for i in range(7)]         # t_i = p FR0 + q FR1
    dot = lambda i, d: q[i][0] * int(FR[w[i]][0] @ d) + q[i][1] * int(FR[w[i]][1] @ d)
    for i in range(7): j = (i + 1) % 7; s.add(dot(i, V[w[j]]) + dot(j, V[w[i]]) == 0)
    # signed distance of corner i from the arc plane through corner a, b (oriented by a < b)
    off = lambda i, a, b: dot(i, np.cross(V[min(a, b)], V[max(a, b)]))
    arcs = [(i, (i + 1) % 7) for i in range(7)]
    for (i, j), (k, l) in itertools.combinations(arcs, 2):
        if {w[i], w[j]} != {w[k], w[l]}: continue
        if w[i] != w[k]: k, l = l, k
        a, b = w[i], w[j]; up = []; dn = []
        for x, y in ((i, k), (j, l)):
            if x != y: up.append(off(x, a, b) > off(y, a, b)); dn.append(off(x, a, b) < off(y, a, b))
        s.add(z3.Or(z3.And(up), z3.And(dn)))
    for i, k in itertools.combinations(range(7), 2):          # two passes of the same corner: rays d from i and e from k must not cross
        if w[i] != w[k]: continue
        a = w[i]; D = (q[k][0] - q[i][0], q[k][1] - q[i][1])
        for x in ((i - 1) % 7, (i + 1) % 7):
            for y in ((k - 1) % 7, (k + 1) % 7):
                d, e = tan2(a, w[x]), tan2(a, w[y]); c = d[0] * e[1] - d[1] * e[0]
                if c == 0: continue
                # D = s d - t e with s, t > 0  <=>  s = det(D, e)/det(d, e) > 0, t = det(D, d)/det(d, e) > 0
                S_, T_ = D[0] * e[1] - D[1] * e[0], D[0] * d[1] - D[1] * d[0]
                if c < 0: S_, T_ = -S_, -T_
                s.add(z3.Not(z3.And(S_ >= 0, T_ >= 0)))
    return s.check()

if __name__ == "__main__":
    part, parts = int(sys.argv[1]), int(sys.argv[2]); t0 = time.time(); W = sorted(walks().items()); tot = Counter(); ok = []
    for i, (w, m) in enumerate(W):
        if i % parts != part: continue
        r = str(test(w)); simple = len(set(w)) == 7; shut = sum(w[j - 1] == w[(j + 1) % 7] for j in range(7)); tot["simple" if simple else f"{shut} shut", r] += 1
        if r == "sat" and not simple: ok.append((w, shut))
    print(f"part {part}: of {len(W)} types, results {dict(tot)} t {time.time() - t0:.0f}", flush=True)
    for w, shut in ok: print("  possible:", w, "shut hinges", shut, "corner visits", sorted(Counter(w).values(), reverse=True))
