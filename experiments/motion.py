"""How far does motion spread along the surface while a new ring relaxes? Uses the runs recorded by growth.py.
  python motion.py SEED K      # relaxation of ring K, looking at the older rings 0..K-1 only"""
import sys
import numpy as np
from scipy import sparse as sp
from scipy.sparse.csgraph import shortest_path
from tiling import Disk


def align(A, B):
    """B moved rigidly onto A"""
    a, b = A.mean(0), B.mean(0); U, _, V = np.linalg.svd((B - b).T @ (A - a)); d = np.diag([1, 1, np.sign(np.linalg.det(U @ V))])
    return (B - b) @ U @ d @ V + a


def corr(u, G, dmax, rng):
    """correlation of displacement vectors by graph distance"""
    u = u - u.mean(0); C = u @ u.T / (u ** 2).sum(1).mean()
    return [C[G == d].mean() for d in range(1, dmax + 1)]


if __name__ == "__main__":
    s, k = int(sys.argv[1]), int(sys.argv[2]); S = np.load(f"runs/growth_s{s}_r{k}.npz")["S"].astype(float)
    D = Disk(k - 1); n = D.n; ring = np.array(D.ring); S = S[:, :n]; rng = np.random.default_rng(0)
    G = shortest_path(sp.csr_matrix((np.ones(len(D.E)), D.E.T), (n, n)), unweighted=True, directed=False).astype(np.int8); dm = min(12, 2 * (k - 1))
    T = [S[0]]
    for X in S[1:]: T.append(align(T[-1], X))
    T = np.array(T); u = align(T[0], T[-1]) - T[0]
    print(f"seed {s} ring {k}: rms net move of older rings %.3f; by ring" % np.sqrt((u ** 2).sum(1).mean()), np.round([np.sqrt((u[ring == r] ** 2).sum(1).mean()) for r in range(k)], 2))
    print("   correlation of net move by graph distance 1..", np.round(corr(u, G, dm, rng), 2))
    step = np.sqrt(((T[1:] - T[:-1]) ** 2).sum(2).mean(1)); c = np.r_[0, np.cumsum(step)] / step.sum()
    for a, b in ((0, .25), (.25, .5), (.5, .75), (.75, 1)):      # quarters of the path travelled
        i, j = np.searchsorted(c, a), min(np.searchsorted(c, b), len(T) - 1)
        if j <= i: continue
        v = align(T[i], T[j]) - T[i]; w = (v ** 2).sum(1)
        print("   quarter %.2f-%.2f states %d-%d move %.3f taking part %.2f corr" % (a, b, i, j, np.sqrt(w.mean()), w.sum() ** 2 / (w ** 2).sum() / n), np.round(corr(v, G, min(dm, 8), rng), 2))
