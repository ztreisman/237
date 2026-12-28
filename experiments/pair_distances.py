"""Pair-distance statistics of stored vertex-centred embeddings.
python pair_distances.py RINGS out.npz a.npy b.npy ...

g(r) = pairs at distance r / pairs expected if every vertex kept its distance from the centre but had a random direction.
Pairs are split by graph distance k along the surface (k = 1 is an edge), because small k forces distances by itself."""
import sys
import numpy as np
from scipy.sparse import coo_matrix
from tiling import Disk

BINS = np.arange(0, 5.0001, .02); K = 7      # classes k = 1..K-1 and "K or more"


def graph_distance(D):
    """matrix of graph distances, with everything at K or beyond set to K"""
    e = np.r_[D.E, D.E[:, ::-1]]; A = coo_matrix((np.ones(len(e), np.float32), e.T), shape=(D.n, D.n)).tocsr()
    G = np.full((D.n, D.n), K); R = np.eye(D.n, dtype=np.float32); np.fill_diagonal(G, 0)
    for k in range(1, K):
        R = ((A @ R + R) > 0).astype(np.float32); G[(G == K) & (R > 0)] = k
    return G


def histogram(P, G):
    H = np.zeros((K + 1, len(BINS) - 1))
    for i in range(0, len(P), 500):
        d = np.sqrt(np.maximum(0, ((P[i:i + 500, None] - P[None]) ** 2).sum(2)))
        b = (d / .02 + 1e-9).astype(int); ok = b < H.shape[1]
        H += np.bincount(G[i:i + 500][ok] * H.shape[1] + b[ok], minlength=H.size).reshape(H.shape)
    H[0] = 0; return H / 2


if __name__ == "__main__":
    r, out, files = int(sys.argv[1]), sys.argv[2], sys.argv[3:]
    D = Disk(r); G = graph_distance(D); rng = np.random.default_rng(0); hs, ns = [], []
    for f in files:
        P = np.load(f); P = P - P.mean(0); hs.append(histogram(P, G))
        null = 0
        for _ in range(4):
            u = rng.normal(size=P.shape); u *= (np.linalg.norm(P, axis=1) / np.linalg.norm(u, axis=1))[:, None]
            null = null + histogram(u, G).sum(0) / 4
        ns.append(null)
    np.savez(out, bins=BINS, hist=np.array(hs), null=np.array(ns))
