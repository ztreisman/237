"""The algebra of FCC foldings. Lattice directions are e_i - e_j (i != j in 1..4). Every lattice triangle is a face of exactly one tetrahedron,
which points up (corners x + e_i) or down (x - e_i). Around a vertex an up triangle changes one index and a down triangle the other.
  python updown.py     star types by number of up/down triangles, and the same count over the layered foldings in runs/"""
import glob, itertools
from collections import Counter
import numpy as np
from lattice_stack import V, ADJ, IDX
import shut_stars
from tiling import Disk

H = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])       # e_i as half diagonals: V[a] = (H[i] - H[j]) / 2
LAB = {}
for i, j in itertools.permutations(range(4), 2): LAB[IDX[tuple(int(t) for t in (H[i] - H[j]) // 2)]] = (i, j)
def up(a, b): (i, j), (k, l) = LAB[a], LAB[b]; assert (i == k) != (j == l); return j == l       # source changes, target kept
def ups(w): return [up(w[i], w[(i + 1) % 7]) for i in range(7)]
def turns(x): return sum(x[i] != x[i - 1] for i in range(7))

if __name__ == "__main__":
    assert len(LAB) == 12
    ok, bad = Counter(), Counter()
    for w in shut_stars.walks():
        x = ups(w); q = (min(sum(x), 7 - sum(x)), turns(x)); (ok if str(shut_stars.test(w)) == "sat" else bad)[q] += 1
    print("(fewer kind, up/down changes): can open", dict(sorted(ok.items()))); print("                               cannot  ", dict(sorted(bad.items())))
    for f in sorted(glob.glob("runs/layer_k*_one.npz")):
        X = np.rint(np.load(f)["X0"] * 2 ** .5).astype(int); k = next(r for r in range(1, 9) if Disk(r).n == len(X)); D = Disk(k); U = {}
        for t in D.F:
            a, b, c = map(int, t); U[a, b, c] = up(IDX[tuple((X[b] - X[a]).tolist())], IDX[tuple((X[c] - X[a]).tolist())])
            assert U[a, b, c] == up(IDX[tuple((X[c] - X[b]).tolist())], IDX[tuple((X[a] - X[b]).tolist())])
        E = {}; [E.setdefault(tuple(sorted((t[i], t[(i + 1) % 3]))), []).append(t) for t in U for i in range(3)]
        par = {t: t for t in U}
        def root(t):
            while par[t] != t: t = par[t]
            return t
        kinds = Counter()
        for e, T in E.items():
            if len(T) == 2:
                s, t = T; y = [next(v for v in q if v not in e) for q in T]; same = U[s] == U[t]; d = int(((X[y[0]] - X[y[1]]) ** 2).sum()) // 2
                kinds[{(True, 0): "shut", (True, 1): "tetra", (False, 2): "octa", (False, 3): "flat"}[same, d]] += 1
                if same: par[root(s)] = root(t)
        print(f, "up", sum(U.values()), "of", len(U), "hinges", dict(kinds), "region sizes", dict(sorted(Counter(Counter(map(root, U)).values()).items())))
