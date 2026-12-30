"""Fold the K-ring disk onto one unit tetrahedron (vertices 4-coloured, colour c at corner p_c) and look for a layering without crossings.
A small displacement u keeps edge lengths to first order iff K(x, cd) = u_x.(p_d - p_c) agrees at both ends of every edge of colours c, d.
Triangles on the same face must be ordered (one above the other at all corners), and sheets bending round the same tetrahedron edge
must not cross.   python tetra.py K SEED SECONDS"""
import itertools, sys, time
import numpy as np
import z3
from tiling import Disk

PT = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / 8 ** .5; PAIRS = list(itertools.combinations(range(4), 2))

def build(k, seed, ms):
    D = Disk(k); F = [tuple(int(a) for a in f) for f in D.F]; E = [tuple(map(int, e)) for e in D.E]; n = D.n; s = z3.SolverFor("QF_LRA"); s.set("random_seed", seed); s.set("timeout", ms)
    col = [[z3.Bool(f"c{v}_{c}") for c in range(4)] for v in range(n)]; K = [{p: z3.Real(f"k{v}_{p[0]}{p[1]}") for p in PAIRS} for v in range(n)]
    for v in range(n): s.add(z3.PbEq([(b, 1) for b in col[v]], 1))
    f0 = F[0]; [s.add(col[f0[i]][i]) for i in range(3)]
    for a, b in E:
        for c in range(4): s.add(z3.Not(z3.And(col[a][c], col[b][c])))
        for c, d in PAIRS: s.add(z3.Implies(z3.Or(z3.And(col[a][c], col[b][d]), z3.And(col[a][d], col[b][c])), K[a][c, d] == K[b][c, d]))
    dirK = lambda v, c, d: K[v][c, d] if c < d else -K[v][d, c]        # u_v.(p_d - p_c)
    H = [[None] * 4 for _ in range(n)]                                   # inward height of v over the face without corner f (colour of v is not f)
    for v in range(n):
        for f in range(4):
            H[v][f] = z3.Real(f"h{v}_{f}")
            for c in range(4):
                if c != f: d, e = [x for x in range(4) if x not in (c, f)]; s.add(z3.Implies(col[v][c], H[v][f] == 3 * dirK(v, c, f) - dirK(v, c, d) - dirK(v, c, e)))
    miss = [[z3.And([z3.Not(col[a][f]) for a in t]) for f in range(4)] for t in F]
    for i, j in itertools.combinations(range(len(F)), 2):               # two triangles on the same face
        A, B = F[i], F[j]; sh = set(A) & set(B)
        for f in range(4):
            up, dn = [], []
            for a in A:
                for b in B:
                    if a in sh and a == b: continue
                    same = z3.Or([z3.And(col[a][c], col[b][c]) for c in range(4) if c != f]) if a != b else True
                    up.append(z3.Implies(same, H[a][f] >= H[b][f] + 1)); dn.append(z3.Implies(same, H[a][f] <= H[b][f] - 1))
            s.add(z3.Implies(z3.And(miss[i][f], miss[j][f]), z3.Or(z3.And(up), z3.And(dn))))
    side = {}
    for i, t in enumerate(F):
        for q in range(3): side.setdefault(frozenset((t[q], t[(q + 1) % 3])), []).append((i, t[(q + 2) % 3]))
    for (a, b), (x, y) in itertools.combinations(E, 2):                 # two edges on the same tetrahedron edge
        for x, y in ((x, y), (y, x)):
            for c, d in itertools.permutations(range(4), 2):
                same = [col[a][c], col[b][d], col[x][c], col[y][d]]; e, f = [q for q in range(4) if q not in (c, d)]
                if a == x and b == y: continue
                for e, f in ((e, f), (f, e)):
                    # sheet 1 has a triangle on the face without f (third corner e), sheet 2 one on the face without e
                    r1 = z3.Or([col[w][e] for _, w in side[frozenset((a, b))]]); r2 = z3.Or([col[w][f] for _, w in side[frozenset((x, y))]])
                    for p, q in ((a, x), (b, y)):
                        if p != q: s.add(z3.Implies(z3.And(*same, r1, r2), z3.Not(z3.And(H[p][e] < H[q][e], H[p][f] > H[q][f]))))
    return D, s, col, K

if __name__ == "__main__":
    k, seed, sec = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]); t0 = time.time(); D, s, col, K = build(k, seed, int(sec * 1000)); t1 = time.time(); r = s.check()
    print(f"tetrahedron, {k} rings, seed {seed}: {r} build {t1 - t0:.0f}s solve {time.time() - t1:.0f}s", flush=True)
    if r == z3.sat:
        m = s.model(); val = lambda x: (lambda q: q.numerator_as_long() / q.denominator_as_long())(m.eval(x, model_completion=True)); c = np.array([[z3.is_true(m.eval(b)) for b in row].index(True) for row in col]); U = np.zeros((D.n, 3))
        for v in range(D.n):
            o = [d for d in range(4) if d != c[v]]; U[v] = np.linalg.solve(np.array([PT[d] - PT[c[v]] for d in o]), [val(K[v][min(c[v], d), max(c[v], d)]) * (1 if c[v] < d else -1) for d in o])
        np.savez(f"runs/tetra_k{k}_s{seed}.npz", X0=PT[c], U=U, col=c)
        from barrier import newton_polish; from check import check
        E, F = np.array(D.E), np.array(D.F); U /= abs(U).max()
        for h in (.05, .01, .002, 4e-4):
            Z = newton_polish(PT[c] + h * U, E); q = check(Z, E, F, .05); print("   real surface at size", h, {a: q[a] for a in ("edge_err", "crossings", "gap", "embedded")}, "moved %.3g" % np.linalg.norm(Z - PT[c], axis=1).max(), flush=True)
