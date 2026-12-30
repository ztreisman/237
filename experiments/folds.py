"""Signed fold angles as edge forces (theory/parity_lemma.md, section 6): the net force k_v = sum_u theta_uv (u - v) at a vertex is twice
the vector area of its Gauss image. Is k_v . w < 0 for every one-sided motion w (n_T . w >= 0)?   python folds.py FILES"""
import sys
import numpy as np
from collections import Counter
from stack import normals, margin
from tiling import Disk

def setup(p):
    z = np.load(p)
    if p.endswith("npz"): X, E, F = z["X"], z["E"], z["F"]
    else: X = z; D = Disk(next(r for r in range(1, 12) if Disk(r).n == len(X))); E, F = np.array(D.E), np.array(D.F)
    N = normals(X, F); at = [[] for _ in X]; side = {}
    for i, f in enumerate(F):
        for j in range(3): at[f[j]].append(i); side[f[j], f[(j + 1) % 3]] = i
    th = np.zeros(len(E))
    for i, (a, b) in enumerate(E):
        if (a, b) in side and (b, a) in side:
            m, n = N[side[a, b]], N[side[b, a]]; e = X[b] - X[a]; th[i] = np.arctan2(np.cross(n, m) @ e, m @ n)
    k = np.zeros((len(X), 3)); d = X[E[:, 1]] - X[E[:, 0]]; np.add.at(k, E[:, 0], th[:, None] * d); np.add.at(k, E[:, 1], -th[:, None] * d)
    return X, E, F, N, at, th, k

def rays(N):
    i, j = np.triu_indices(len(N), 1); R = np.cross(N[i], N[j]); R = np.vstack([R, -R]); l = np.linalg.norm(R, axis=1); R = R[l > 1e-9] / l[l > 1e-9, None]
    return R[(R @ N.T).min(1) > -1e-9]

if __name__ == "__main__":
    for p in sys.argv[1:]:
        X, E, F, N, at, th, k = setup(p); inn = [v for v in range(len(X)) if len(at[v]) == 7]; out = Counter(); worst = []
        for v in inn:
            R = rays(N[at[v]])
            if len(R) == 0: out["lone star"] += 1; continue
            q = R @ k[v]; out["resists every motion" if q.max() < 0 else "mixed" if q.min() < 0 else "helps every motion"] += 1; worst.append(q.max())
        s = Counter()      # is the star in a half space (some plane through v supports it)?
        print(p, len(inn), dict(out), "quartiles of the weakest resistance", np.percentile(worst, [0, 25, 50, 75, 100]).round(2))
        if p.endswith("npz"):
            w = margin(X, E, F, True)
            if w is not None and margin(X, E, F) > 1e-9:
                d = X[E[:, 1]] - X[E[:, 0]]; I = np.zeros(len(X), bool); I[inn] = True; kw = (k * w).sum(1)
                print("   motion w: sum over all k.w = %.1e, inside %.4f, rim %.4f; inner stars pushed back %d of %d" % (kw.sum(), kw[I].sum(), kw[~I].sum(), (kw[I] < 0).sum(), I.sum()))
