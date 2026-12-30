"""Smallest force patterns that stop a patch from having a thin parallel copy (theory/parity_lemma.md, section 4).
A pattern: pushes m >= 0 along the triangle normals at the corners, and forces along edges, balancing at every vertex.
  python forces.py edges FILE.npy            # patterns using no edge or a single edge
  python forces.py fewest FILE.npy K PART PARTS [LIMIT]  # fewest loaded edges in each K-ring patch"""
import sys, time
import numpy as np
from collections import Counter
from scipy.optimize import linprog, milp, LinearConstraint, Bounds
from stack import normals, margin
from tiling import Disk


def load(path):
    X = np.load(path); r = next(r for r in range(1, 12) if Disk(r).n == len(X)); D = Disk(r)
    F, E = np.array(D.F), np.array(D.E); at = [[] for _ in range(D.n)]; nb = [set() for _ in range(D.n)]
    for i, f in enumerate(F):
        for v in f: at[v].append(i)
    for a, b in E: nb[a].add(b); nb[b].add(a)
    return X, D, F, E, at, nb, np.array(D.ring), r


def inner(N):
    """direction with the largest smallest n.w, and that value (> 0: the star can move to one side)"""
    s = linprog(np.r_[0, 0, 0, -1], np.c_[-N, np.ones(len(N))], np.zeros(len(N)), bounds=[(-1, 1)] * 3 + [(None, 1)], method="highs")
    return s.x[:3], -s.fun


def sign(N, e):
    """+1 / -1 if every one-sided motion w has w.e > 0 / < 0, else 0, from the extreme rays of {w: N w >= 0}"""
    i, j = np.triu_indices(len(N), 1); R = np.cross(N[i], N[j]); R = np.vstack([R, -R]); l = np.linalg.norm(R, axis=1); R = R[l > 1e-9] / l[l > 1e-9, None]
    R = R[(R @ N.T).min(1) > -1e-9]; d = R @ e
    return 1 if d.min() > -1e-9 else -1 if d.max() < 1e-9 else 0


def edges(path):
    X, D, F, E, at, nb, ring, r = load(path); N = normals(X, F); inn = ring < r
    # the lone star first
    free = np.array([inn[v] and inner(N[at[v]])[1] > 1e-9 for v in range(D.n)]); pinned = inn & ~free
    print(f"{path}: interior vertices {inn.sum()}, star alone pinned {pinned.sum()} ({pinned.sum() / inn.sum():.1%})")
    cnt = Counter(); conf = []; ang = {True: [], False: []}
    for a, b in E:
        if not (free[a] and free[b]): continue
        e = X[b] - X[a]; s, t = sign(N[at[a]], e), sign(N[at[b]], e); cnt[tuple(sorted((s, -t)))] += 1
        c = s * t < 0
        f, g = sorted(set(at[a]) & set(at[b])); fold = np.degrees(np.arccos(np.clip(N[f] @ N[g], -1, 1))); ang[c].append(fold)
        if c: conf.append((a, b, s))
    print("  edges with both stars free", sum(cnt.values()), "conflicts", len(conf), "end states (+1 = end is forced inwards along the edge)", dict(cnt))
    print("  conflicts: ends forced together", sum(c[2] > 0 for c in conf), "forced apart", sum(c[2] < 0 for c in conf))
    print("  fold at conflicts, quartiles", np.percentile(ang[True], [0, 25, 50, 75, 100]).round() if conf else None, "other edges", np.percentile(ang[False], [0, 25, 50, 75, 100]).round())
    blocked = pinned.copy()
    for a, b, _ in conf: blocked[a] = blocked[b] = True
    for k in range(2, 6):
        c = np.nonzero(ring <= r - k)[0]; ok = 0
        for v in c:
            Q = {v}
            for _ in range(k - 2): Q |= set().union(*(nb[u] for u in Q))
            # interior vertices of the k-ring patch are those within k-1 steps
            Q |= set().union(*(nb[u] for u in Q)); q = np.array(list(Q)); ok += pinned[q].any() or any(a in Q and b in Q for a, b, _ in conf)
        if len(c): print(f"  {k}-ring patches containing such a pattern: {ok} of {len(c)}", flush=True)


def patch(X, F, at, nb, v, k):
    S = {v}
    for _ in range(k - 1): S |= set().union(*(nb[u] for u in S))
    ids, G = np.unique(F[sorted(set().union(*(at[u] for u in S)))], return_inverse=True); G = G.reshape(-1, 3)
    return ids, G, np.unique(np.sort(np.vstack([G[:, [0, 1]], G[:, [1, 2]], G[:, [2, 0]]]), 1), axis=0)


def fewest(path, k, part, parts, limit=55, M=20.):
    X, D, F, E, at, nb, ring, r = load(path); c = np.random.default_rng(0).permutation(np.nonzero(ring <= r - k)[0])[part::parts]; t0 = time.time(); out = Counter(); shapes = Counter(); done = 0
    for v in c:
        if time.time() > t0 + limit: break
        ids, G, L = patch(X, F, at, nb, v, k); Y = X[ids]; N = normals(Y, G); n, m = len(Y), len(L); q = 3 * len(G); done += 1
        A = np.zeros((3 * n + 1, q + 2 * m)); u = (Y[L[:, 1]] - Y[L[:, 0]])
        for i, f in enumerate(G):
            for j, a in enumerate(f): A[3 * a:3 * a + 3, 3 * i + j] = N[i]
        for i, (a, b) in enumerate(L): A[3 * a:3 * a + 3, q + i] = u[i]; A[3 * b:3 * b + 3, q + i] = -u[i]
        A[-1, :q] = 1; rhs = np.zeros(3 * n + 1); rhs[-1] = 1
        if linprog(np.zeros(q + m), A_eq=A[:, :q + m], b_eq=rhs, bounds=[(0, None)] * q + [(None, None)] * m, method="highs").status == 2: out["stackable"] += 1; continue
        big = np.zeros((2 * m, q + 2 * m)); i = np.arange(m)
        big[i, q + i] = 1; big[i, q + m + i] = -M; big[m + i, q + i] = -1; big[m + i, q + m + i] = -M
        s = milp(np.r_[np.zeros(q + m), np.ones(m)], integrality=np.r_[np.zeros(q + m), np.ones(m)], bounds=Bounds(np.r_[np.zeros(q), -M * np.ones(m), np.zeros(m)], np.r_[np.ones(q), M * np.ones(m), np.ones(m)]),
                 constraints=[LinearConstraint(A, rhs, rhs), LinearConstraint(big, -np.inf, 0)], options=dict(time_limit=15))
        if s.x is None: out["none found"] += 1; continue
        on = s.x[q + m:] > .5
        # recheck without the size limit, on the chosen edges only
        z = linprog(np.zeros(q + on.sum()), A_eq=A[:, np.r_[np.ones(q, bool), on, np.zeros(m, bool)]], b_eq=rhs, bounds=[(0, None)] * q + [(None, None)] * int(on.sum()), method="highs")
        key = f"{on.sum()}{'' if s.status == 0 else ' or fewer'}{'' if z.status == 0 else ' UNCONFIRMED'}"; out[key] += 1
        deg = Counter(L[on].ravel().tolist()); shapes[(int(on.sum()), tuple(sorted(deg.values(), reverse=True)))] += 1
    print(f"{path} {k}-ring part {part}: {done} of {len(c)} fewest loaded edges {dict(sorted(out.items()))} shapes (edges, degrees) {dict(shapes)}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "edges": edges(sys.argv[2])
    else: fewest(sys.argv[2], *map(int, sys.argv[3:6]), *map(float, sys.argv[6:7]))
