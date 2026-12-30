"""Can sheets be stacked on a {3,7} surface made of triangles of the tetrahedron-octahedron (FCC) lattice?  Exhaustive, integer arithmetic.
Stars: simple closed 7-walks on the 12 lattice directions, steps of 60 degrees. A star is free if some w has n.w > 0 on all 7 triangles.
Then repeatedly delete every star that has an edge along which no surviving partner star is compatible (same two triangles at the
edge, and not a one-edge pattern)."""
import itertools
import numpy as np
from collections import Counter, defaultdict

DIR = [d for d in itertools.product((-1, 0, 1), repeat=3) if sum(map(abs, d)) == 2]; V = np.array(DIR); G = V @ V.T
ADJ = [[j for j in range(12) if G[i, j] == 1] for i in range(12)]; NEG = [DIR.index(tuple(-x for x in d)) for d in DIR]; IDX = {d: i for i, d in enumerate(DIR)}

MS = [np.array([[s[i] if p[i] == j else 0 for j in range(3)] for i in range(3)]) for p in itertools.permutations(range(3)) for s in itertools.product((1, -1), repeat=3)]

def stars():
    out = []
    def go(c):
        if len(c) == 7:
            if c[0] in ADJ[c[-1]]: out.append(tuple(c))
            return
        for j in ADJ[c[-1]]:
            if j > c[0] and j not in c: go(c + [j])
    for i in range(12): go([i])
    return out                      # each cyclic order once, both orientations

def rays(N):                        # extreme rays of {w: N w >= 0}, integers
    R = set()
    for a, b in itertools.combinations(range(len(N)), 2):
        r = np.cross(N[a], N[b])
        if not r.any(): continue
        r = r // np.gcd.reduce(r)
        for s in (r, -r):
            if (N @ s >= 0).all(): R.add(tuple(int(x) for x in s))
    return np.array(sorted(R)).reshape(-1, 3)

def info(c):
    N = np.array([np.cross(V[c[i]], V[c[(i + 1) % 7]]) for i in range(7)]); R = rays(N)
    if len(R) == 0 or not (N @ R.sum(0) > 0).all(): return None
    q = R @ V[list(c)].T            # sign of w.e for motions strictly inside the cone
    return N, R, [1 if (q[:, i] >= 0).all() and q[:, i].any() else -1 if (q[:, i] <= 0).all() and q[:, i].any() else 0 for i in range(7)]

if __name__ == "__main__":
    A = stars(); I = [info(c) for c in A]; free = [i for i in range(len(A)) if I[i]]
    canon = lambda c: min(min(tuple(x[(i + k) % 7] for k in range(7)) for i in range(7)) for x in ([tuple(IDX[tuple(int(t) for t in M @ V[a])] for a in c) for M in MS]))
    print("stars", len(A), "free", len(free), "classes", len({canon(c) for c in A}), "free classes", len({canon(A[i]) for i in free}))
    # edge data: at v along e=c[i], neighbours before and after; seen from u=v+e the same triangles have third corners prev-e, next-e in swapped order
    key = lambda c, i: (c[i], c[i - 1], c[(i + 1) % 7])
    def mate(c, i):
        e = V[c[i]]; return NEG[c[i]], IDX[tuple(int(t) for t in V[c[(i + 1) % 7]] - e)], IDX[tuple(int(t) for t in V[c[i - 1]] - e)]
    alive = set(free); rnd = 0
    for strict in (False, True):
        alive = set(range(len(A))) if not strict else set(free)
        while True:
            at = defaultdict(set)
            for s in alive:
                for i in range(7): at[key(A[s], i)].add(I[s][2][i] if I[s] else 0)
            dead = set()
            for s in alive:
                for i in range(7):
                    # partner's sign is measured along -e: motion consistent unless both are strictly inwards or both strictly outwards
                    mine = I[s][2][i] if strict else 0; ok = [t for t in at.get(mate(A[s], i), ()) if not strict or mine * t != 1]
                    if not ok: dead.add(s); break
            if not dead: break
            alive -= dead; rnd += 1
        print("with pattern tests" if strict else "surfaces only", "surviving stars", len(alive), "classes", len({canon(A[s]) for s in alive}))
