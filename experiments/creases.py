"""Do nearly shut folds continue into long creases? python creases.py RINGS a.npy b.npy ...

At a vertex of degree 7 the edges are numbered cyclically; a fold continues as straight as it can through offset 3.
Baseline: the same number of shut folds shuffled among edges of the same type (rings and degrees of both ends)."""
import sys
import numpy as np
from tiling import Disk

SHUFFLES = 200


class Creases:
    def __init__(self, r):
        D = Disk(r); op, nxt = {}, {}
        for t in D.faces:
            for i in range(3):
                a, b, c = t[i], t[(i + 1) % 3], t[(i + 2) % 3]
                op.setdefault((min(a, b), max(a, b)), []).append(c); nxt.setdefault(a, {})[b] = c
        keys = [k for k, v in op.items() if len(v) == 2]; idx = {k: i for i, k in enumerate(keys)}
        self.D, self.E, self.H = D, np.array(keys), np.array([op[k] for k in keys])
        deg = np.bincount(D.E.ravel()); ring = np.array(D.ring)
        self.ring = ring[self.E].max(1)
        self.type = np.unique(np.c_[ring[self.E], np.sort(deg[self.E], 1), ring[self.H].sum(1)], axis=0, return_inverse=True)[1].ravel()
        self.pairs = {1: [], 2: [], 3: []}          # pairs of hinges at a common interior vertex, by offset
        for v in range(D.n):
            if ring[v] == r: continue
            c = [next(iter(nxt[v]))]
            while len(c) < 7: c.append(nxt[v][c[-1]])
            h = [idx[min(v, w), max(v, w)] for w in c]
            for o in (1, 2, 3): self.pairs[o] += [(h[i], h[(i + o) % 7]) for i in range(7)]
        self.pairs = {o: np.array(p) for o, p in self.pairs.items()}
        self.groups = [np.nonzero(self.type == t)[0] for t in range(self.type.max() + 1)]

    def angles(self, P):
        d = np.linalg.norm(P[self.H[:, 0]] - P[self.H[:, 1]], axis=1)
        return np.degrees(2 * np.arcsin(np.minimum(1, d / np.sqrt(3))))

    def shuffle(self, s, rng):
        s = s.copy()
        for g in self.groups: s[g] = s[rng.permutation(g)]
        return s

    def stats(self, s):
        """number of shut pairs at offsets 1, 2, 3; then the number of chains (linked at offset 3) with 1, 2, 3, 4, 5+ folds"""
        out = [int((s[p[:, 0]] & s[p[:, 1]]).sum()) for p in self.pairs.values()]
        p = self.pairs[3]; p = p[s[p[:, 0]] & s[p[:, 1]]]; root = {int(i): int(i) for i in np.nonzero(s)[0]}
        def find(x):
            while root[x] != x: x = root[x]
            return x
        for a, b in p.tolist(): root[find(a)] = find(b)
        n = np.bincount(np.unique([find(x) for x in root], return_counts=True)[1], minlength=6) if root else np.zeros(6, int)
        return np.array(out + [n[1], n[2], n[3], n[4], n[5:].sum(), np.nonzero(n)[0].max(initial=0)])


if __name__ == "__main__":
    C = Creases(int(sys.argv[1])); rng = np.random.default_rng(0); np.set_printoptions(precision=2, suppress=True, linewidth=150)
    A = [C.angles(np.load(f)) for f in sys.argv[2:]]
    for lim in (10, 20, 40):
        for name, keep in (("all", C.ring > 0), ("inner", C.ring < C.D.r)):
            obs, null = [], []
            for a in A:
                s = (a < lim) & keep; obs.append(C.stats(s)); null.append([C.stats(C.shuffle(s, rng)) for _ in range(SHUFFLES)])
            obs, null = np.array(obs), np.array(null); o, m = obs.mean(0), null.mean((0, 1))
            z = (o - m) / np.maximum(null.mean(0).std(0), 1e-9)      # spread of an 8-embedding average under shuffling
            print(f"< {lim} deg, {name}: {((np.array(A) < lim) & keep).sum(1).mean():.0f} shut folds per embedding")
            print("   columns: shut pairs at offset 1 2 3 | chains of 1 2 3 4 5+ folds | longest")
            print("   found   ", o); print("   shuffled", m); print("   z       ", z)
