"""Is a jammed state a flat region of the energy? In the terms of singular learning theory (see ../../arc-llc).
  python flat.py rank FILE ...         # finished surfaces: rank of the edge map, so the learning coefficient of K = sum (length - 1)^2 / 2
  python flat.py find SEED K           # which repulsion range each recorded state was made with, by the size of the gradient
  python flat.py hess SEED K STATE NEXT RANGE     # exact Hessian of energy at a recorded state, and curvature along the move to NEXT"""
import json, sys
import numpy as np
from scipy import sparse as sp
from scipy.linalg import eigvalsh
import ipctk
from barrier import Solver
from motion import align
from tiling import Disk

ipctk.set_logger_level(ipctk.LoggerLevel.error)


def edge_map(X, D):
    E, m = D.E, len(D.E); d = X[E[:, 0]] - X[E[:, 1]]; d = d / np.linalg.norm(d, axis=1)[:, None]; q = np.repeat(np.arange(m), 3); c = np.arange(3)
    return sp.csr_matrix((np.r_[d.ravel(), -d.ravel()], (np.r_[q, q], np.r_[(3 * E[:, :1] + c).ravel(), (3 * E[:, 1:] + c).ravel()])), (m, 3 * D.n))


def grad(S, X):
    E = S.D.E; d = X[E[:, 0]] - X[E[:, 1]]; l = np.linalg.norm(d, axis=1); f = ((l - 1) / l)[:, None] * d; g = np.zeros_like(X)
    np.add.at(g, E[:, 0], f); np.add.at(g, E[:, 1], -f)
    return g.ravel() + ipctk.BarrierPotential(S.dhat, S.kappa).gradient(S.coll(X), S.mesh, X)


def hessian(S, X):
    E = S.D.E; d = X[E[:, 0]] - X[E[:, 1]]; l = np.linalg.norm(d, axis=1); u = d / l[:, None]; c = 1 - 1 / l       # no clamping: true curvature
    h = ((u[:, :, None] * u[:, None, :]) * (1 - c)[:, None, None] + c[:, None, None] * np.eye(3)).ravel()
    return sp.csc_matrix((np.concatenate([h, h, -h, -h]), (S.I, S.J)), shape=(3 * S.D.n,) * 2) + ipctk.BarrierPotential(S.dhat, S.kappa).hessian(S.coll(X), S.mesh, X, ipctk.PSDProjectionMethod.NONE)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "rank":
        for f in sys.argv[2:]:
            X = np.array(json.load(open(f)), float) / 2 ** .5 if f.endswith("json") else np.load(f); r = next(r for r in range(1, 12) if Disk(r).n == len(X)); D = Disk(r); R = edge_map(X, D); m = len(D.E)
            w = eigvalsh((R @ R.T).toarray(), subset_by_index=(0, min(m, 40) - 1)); k = int((w < 1e-10).sum())
            print(f"{f} rings {r} parameters {3*D.n} edges {m} smallest squared singular values {w[:3]} rank deficit {k}{'+' if k == 40 else ''} lambda = {(m-k)/2 if not k else 'not regular'} (d/2 = {1.5*D.n})", flush=True)
    else:
        s, k = int(sys.argv[2]), int(sys.argv[3]); D = Disk(k); S = np.load(f"runs/growth_s{s}_r{k}.npz")["S"]; at = lambda i: np.asfortranarray(S[i].astype(float))
        if mode == "find":
            sol = {h: Solver(D, h, .01 / h ** 4) for h in (.2, .1, .05)}
            for i in np.unique(np.linspace(1, len(S) - 2, 45).astype(int)): print(i, *("%g: E %.4g |g| %.2g;" % (h, q.energy(at(i)), np.linalg.norm(grad(q, at(i)))) for h, q in sol.items()), flush=True)
        else:
            i, j, h = int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6]); X = at(i); q = Solver(D, h, .01 / h ** 4); H = hessian(q, X); g = grad(q, X)
            u = (align(X, at(j)) - X).ravel(); A = H.toarray(); A = (A + A.T) / 2; w = eigvalsh(A, overwrite_a=True, check_finite=False); n = len(w)
            print(f"seed {s} ring {k} state {i} range {h}: energy {q.energy(X):.4g} |grad| {np.linalg.norm(g):.3g} parameters {n}, edges {len(D.E)}")
            print("  curvatures: below -1e-3: %d, -1e-3..-1e-6: %d, |.|<1e-6: %d, 1e-6..1e-3: %d, 1e-3..1e-1: %d, above 1e-1: %d; min %.3g max %.3g" % tuple([(w < -1e-3).sum(), ((w >= -1e-3) & (w < -1e-6)).sum(), (abs(w) <= 1e-6).sum(), ((w > 1e-6) & (w <= 1e-3)).sum(), ((w > 1e-3) & (w <= .1)).sum(), (w > .1).sum(), w[0], w[-1]]))
            print("  curvature along the next move %.3g (median curvature %.3g)" % (u @ (H @ u) / (u @ u), np.median(w)))
            print("  effective lambda at temperature t, 1/2 sum h/(h+t):", {t: round(float(.5 * (np.maximum(w, 0) / (np.maximum(w, 0) + t)).sum())) for t in (1e-1, 1e-2, 1e-3, 1e-4, 1e-6)}, "d/2", n / 2, "E/2", len(D.E) / 2, flush=True)
