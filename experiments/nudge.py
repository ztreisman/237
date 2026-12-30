"""Nudge one vertex of an exact embedding and let the rest follow with the least total motion that keeps every edge rigid
(first order, contacts ignored). How does the motion fall off with graph distance?   python nudge.py file.npy"""
import sys
import numpy as np
from scipy import sparse as sp
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu
from tiling import Disk

X = np.load(sys.argv[1]); r = next(r for r in range(1, 12) if Disk(r).n == len(X)); D = Disk(r); E, n, m = D.E, D.n, len(D.E); ring = np.array(D.ring)
d = X[E[:, 0]] - X[E[:, 1]]; q = np.repeat(np.arange(m), 3); c = np.arange(3)
R = sp.csr_matrix((np.r_[d.ravel(), -d.ravel()], (np.r_[q, q], np.r_[(3 * E[:, :1] + c).ravel(), (3 * E[:, 1:] + c).ravel()])), (m, 3 * n))
lu = splu((R @ R.T).tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True)); A = sp.csr_matrix((np.ones(m), E.T), (n, n)); rng = np.random.default_rng(0)
T = np.zeros((3 * n, 6)); Y = X - X.mean(0)                    # rigid motions are taken out
for i in range(3): T[i::3, i] = 1; e = np.eye(3)[i]; T[:, 3 + i] = np.cross(e, Y).ravel()
T = np.linalg.qr(T)[0]
for name, src in (("centre", [0]), ("ring 2", np.nonzero(ring == 2)[0]), (f"ring {r-2}", np.nonzero(ring == r - 2)[0]), (f"ring {r}", np.nonzero(ring == r)[0])):
    src = rng.permutation(src)[:12]; tot = []; free = []; per = []
    for v in src:
        g = dijkstra(A, directed=False, indices=v, unweighted=True).astype(int); W = np.zeros(2 * r + 1); M = np.full(2 * r + 1, np.nan)
        for i in range(3):
            f = np.zeros(3 * n); f[3 * v + i] = 1; f -= T @ (T.T @ f); u = f - R.T @ lu.solve(R @ f); w = (u.reshape(n, 3) ** 2).sum(1); W += np.bincount(g, w, 2 * r + 1)
        k = np.bincount(g, minlength=2 * r + 1); free.append(W.sum() / 3); tot.append(np.cumsum(W) / W.sum()); per.append(np.sqrt(W / np.maximum(k, 1) / W[0]))
    print(f"{sys.argv[1][-22:]} {name:7s} freedom {np.mean(free):.4f} | rms move relative to nudged vertex at d=0..8", np.round(np.nanmean(per, 0)[:9], 3), "| half the motion within d =", int(np.argmax(np.mean(tot, 0) >= .5)), "90%:", int(np.argmax(np.mean(tot, 0) >= .9)), flush=True)
