"""Make a folding that opens to first order into a real sheet: a tiny opening X0 + h U, moved back onto unit edge lengths by Newton steps. When the
edge equations are independent at X0 (full rank) the move is of order h^2 while the gaps are of order h, so this works for every small enough h.
python fold_small.py IN.npz OUT.npy"""
import sys
import numpy as np
from barrier import crossing_pairs
from check import check
from tiling import Disk
z = np.load(sys.argv[1]); X0, U = z["X0"], z["U"].astype(float); n = len(X0); D = Disk(next(r for r in range(1, 9) if Disk(r).n == n)); E, F = np.array(D.E), np.array(D.F)
d = X0[E[:, 0]] - X0[E[:, 1]]; A = np.zeros((len(E), 3 * n)); i = np.arange(len(E))
for k in range(3): A[i, 3 * E[:, 0] + k] = d[:, k]; A[i, 3 * E[:, 1] + k] = -d[:, k]
s = np.linalg.svd(A, compute_uv=False); P = np.linalg.pinv(A, rcond=1e-9); print(n, "vertices,", len(E), "edges, rank", int((s > 1e-9).sum()), "smallest singular value %.3g" % s[-1])
U -= U.mean(0); U /= np.linalg.norm(U, axis=1).max(); best = 0
for h in 10. ** -np.arange(2, 6.1, .25):
    X = X0 + h * U
    for _ in range(6): X = X - (P @ (((X[E[:, 0]] - X[E[:, 1]]) ** 2).sum(1) - 1) / 2).reshape(-1, 3)
    e = abs(np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1) - 1).max()
    if e < 1e-9 and not len(crossing_pairs(X, E, F)):
        g = check(X, E, F, .01)["gap"]
        if g > best: best = g; np.save(sys.argv[2], X); print(f"size {h:.2g}: no crossings, gap {g:.3g}, edge error {e:.1g}", flush=True)
