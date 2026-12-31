"""Computer-assisted proof that a stored configuration is near an exact unit-edge embedding.

  python certify.py ring center file.npy

1. Existence. Let g(x) = (|x_a-x_b|^2 - 1)_edges, J = g', B a float matrix with J(P) B ~ I.
   For x = P + B y the map y -> y - g(P + B y) is a contraction on |y| <= rho as soon as
   q = |I - J(P)B| + sqrt(112) |B|^2 rho < 1 and |g(P)| <= (1-q) rho. Hence an exact solution
   exists with every vertex within tau = |B| rho of P. (Lipschitz constant: rows of J change by
   2(da-db), at most 7 edges per vertex, so |J(x)-J(P)|_F <= sqrt(8*14)|x-P|.)
2. Separation. Each pair of faces gets a functional n separating it with margin > 2*tau:
   disjoint pairs strictly; pairs sharing v strictly away from v; pairs sharing an edge meet
   only there because both apexes lie on one circle about it and are > 2*tau apart.
g(P) is evaluated in exact rational arithmetic; the rest is floating point with a priori
rounding bounds (standard model, IEEE double, no underflow issues at these magnitudes)."""
import sys
from fractions import Fraction
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import nnls
from tiling import Disk

U = 2.0 ** -53


def existence(P, E):
    m, n = len(E), 3 * len(P)
    X = [[Fraction(float(c)) for c in p] for p in P]
    g2 = sum((sum((X[a][k] - X[b][k]) ** 2 for k in range(3)) - 1) ** 2 for a, b in E.tolist())
    g = float(np.sqrt(float(g2))) * (1 + 1e-10) + 1e-300
    J = np.zeros((m, n)); d = 2 * (P[E[:, 0]] - P[E[:, 1]]); i = np.arange(m)
    for k in range(3): J[i, 3 * E[:, 0] + k] = d[:, k]; J[i, 3 * E[:, 1] + k] = -d[:, k]
    B = cho_solve(cho_factor(J @ J.T), J).T            # any float matrix is allowed here
    nJ, nB = np.linalg.norm(J) * (1 + 1e-9), np.linalg.norm(B) * (1 + 1e-9)
    R = J @ B; R[i, i] -= 1
    # |computed - exact|: matrix product, J's own rounding, final subtraction, norm evaluation
    defect = np.linalg.norm(R) * (1 + 1e-9) + 2 * (n + 4) * U * nJ * nB
    rho = 2 * g; q = defect + np.sqrt(112) * nB ** 2 * rho * (1 + 1e-9)
    ok = q < .5 * (1 - 1e-9)
    return ok, dict(residual=g, B_norm=nB, defect=defect, q=q, tau=nB * rho * (1 + 1e-9))


def fine(Q, chunk=4000):
    """Q: many small point sets (N, m, 3). For each a direction n and min(Q.n)/|n|, by trying the point nearest to 0 on the line or plane through every
    1, 2 or 3 of the points; the best n is always among these. Extended precision for n only; any n is a valid choice, the margin is what counts"""
    from itertools import combinations
    out = []
    for c in range(0, len(Q), chunk):
        q = Q[c:c + chunk].astype(np.longdouble); best = np.full(len(q), -np.inf); m = q.shape[1]
        for k in (1, 2, 3):
            for s in combinations(range(m), k):
                a = q[:, s[0]]
                if k == 1: n = a
                elif k == 2: d = q[:, s[1]] - a; l = (d * d).sum(1); n = a - ((a * d).sum(1) / np.where(l > 0, l, 1))[:, None] * d
                else: d = np.cross(q[:, s[1]] - a, q[:, s[2]] - a); l = (d * d).sum(1); n = ((a * d).sum(1) / np.where(l > 0, l, 1))[:, None] * d
                l = np.sqrt((n * n).sum(1)); n = np.where(l[:, None] > 0, n / np.where(l > 0, l, 1)[:, None], 0).astype(float); g = np.where(l > 0, np.einsum("ijk,ik->ij", Q[c:c + chunk], n).min(1), -np.inf)
                best = np.maximum(best, g)
        out.append(best)
    return np.concatenate(out) if out else np.zeros(0)

def separation(P, F, tau):
    """smallest certified margin per kind of pair (<= 2 tau, or negative, means failure)"""
    nF = len(F); M = np.zeros((nF, len(P)), np.int32); M[np.arange(nF)[:, None], F] = 1
    S = np.triu(M @ M.T, 1); I, K = np.triu_indices(nF, 1); s = S[I, K]
    rnd = 64 * U * (1 + np.abs(P).max())            # bound for 3-term dots, differences, |n|<=1+4U
    T = P[F]; lo, hi = T.min(1), T.max(1); out = {}
    i, j = I[s == 0], K[s == 0]
    best = np.maximum(lo[i] - hi[j], lo[j] - hi[i]).max(1)     # coordinate axes
    w = np.nonzero(best < .05)[0]
    for c in range(0, len(w), 50000):
        k = w[c:c + 50000]; A, C = T[i[k]], T[j[k]]
        ea, ec = np.roll(A, -1, 1) - A, np.roll(C, -1, 1) - C
        ax = [np.cross(ea[:, 0], ea[:, 1]), np.cross(ec[:, 0], ec[:, 1])] + [np.cross(ea[:, x], ec[:, y]) for x in range(3) for y in range(3)] + [A[:, x] - C[:, y] for x in range(3) for y in range(3)]
        for n in ax:
            l = np.linalg.norm(n, axis=1); n = np.where(l[:, None] > 1e-6, n / np.maximum(l, 1e-6)[:, None], 0)
            a, b = np.einsum("ijk,ik->ij", A, n), np.einsum("ijk,ik->ij", C, n)
            best[k] = np.maximum(best[k], np.maximum(a.min(1) - b.max(1), b.min(1) - a.max(1)))
    k = np.nonzero(best < 1e-5)[0]                             # very close pairs: P_x - P_y is rounded once, which rnd covers
    if len(k): best[k] = np.maximum(best[k], fine((T[i[k]][:, :, None] - T[j[k]][:, None]).reshape(len(k), 9, 3)))
    out["disjoint"] = (len(i), float(best.min() - rnd))
    mg, close = [], []
    for a, b in zip(I[s == 1], K[s == 1]):
        v = (set(F[a]) & set(F[b])).pop()
        Q = np.array([P[x] - P[v] for x in F[a] if x != v] + [P[v] - P[x] for x in F[b] if x != v])
        lam, _ = nnls(np.vstack([Q.T, 10 * np.ones(4)]), np.array([0, 0, 0, 10.])); n = lam @ Q
        g = (Q @ n).min() / max(np.linalg.norm(n), 1e-12)
        if g < 1e-5: close.append(Q)
        else: mg.append(g)
    mg += list(fine(np.array(close))) if close else []
    out["share vertex"] = (len(mg), float(min(mg) - rnd))
    mg = [np.linalg.norm(P[(set(F[a]) - set(F[b])).pop()] - P[(set(F[b]) - set(F[a])).pop()]) for a, b in zip(I[s == 2], K[s == 2])]
    out["share edge"] = (len(mg), float(min(mg) - rnd))
    assert s.max() == 2
    return min(v[1] for v in out.values()) > 2 * tau * (1 + 1e-9), out


if __name__ == "__main__":
    r, center = int(sys.argv[1]), sys.argv[2]
    for f in sys.argv[3:]:
        D, P = Disk(r, center), np.load(f)
        ok1, a = existence(P, D.E); ok2, b = separation(P, D.F, a["tau"])
        print(f"{f.split('/')[-1]}: V={D.n} F={len(D.F)} CERTIFIED={bool(ok1 and ok2)}\n   existence {bool(ok1)}", {k: f"{v:.2e}" for k, v in a.items()}, f"\n   separation {bool(ok2)} (pairs, margin)", {k: (n, float(f"{m:.3g}")) for k, (n, m) in b.items()}, flush=True)
