"""Crossings allowed: how deep can a patch with a one-sided motion be?  python deep.py K SEED SECONDS [START.npz]
Sparse Gauss-Newton on edge lengths, w.n >= t0 at every corner, and (w_u-w_v).(u-v) = 0. Grows ring by ring from START (a solution)."""
import sys, time
import numpy as np
from scipy import sparse as sp
from barrier import newton_polish, solve_spd
from stack import margin, flat_start
from tiling import Disk

LOG = .1

def system(E, F, n):
    q, t = F.ravel(), np.repeat(np.arange(len(F)), 3); c = np.arange(3); I = lambda v: 3 * np.asarray(v)[:, None] + c; m, h, N = len(E), len(q), 3 * n
    r = lambda a, k: np.repeat(np.arange(a, a + k), 3)
    def f(x, t0, W, jac=True):
        X, A = x[:N].reshape(n, 3), x[N:].reshape(n, 3); w = W ** .5; d = X[E[:, 0]] - X[E[:, 1]]; a = X[F[t, 0]]; p, s = X[F[t, 1]] - a, X[F[t, 2]] - a; cr = np.cross(p, s) * 1.1547005; b = A[q]
        y0 = (cr * b).sum(1)
        if y0.min() <= 0: return None          # a triangle tipped past its motion: the number of turns could change
        z = -np.log(y0 / t0) * LOG; on = (z > 0)[:, None] * (LOG / y0)[:, None]; dw = A[E[:, 0]] - A[E[:, 1]]; o = (A * A).sum(1) - 1; oo = (o > 0)[:, None]
        R = np.r_[(d * d).sum(1) - 1, w * np.maximum(0, z), w * (dw * d).sum(1), w * np.maximum(0, o)]
        if not jac: return R
        g1, g2 = -1.1547005 * w * np.cross(s, b) * on, -1.1547005 * w * np.cross(b, p) * on
        V = [2 * d, -2 * d, g1, g2, -g1 - g2, -w * cr * on, w * dw, -w * dw, w * d, -w * d, 2 * w * A * oo]
        C = [I(E[:, 0]), I(E[:, 1]), I(F[t, 1]), I(F[t, 2]), I(F[t, 0]), N + I(q), I(E[:, 0]), I(E[:, 1]), N + I(E[:, 0]), N + I(E[:, 1]), N + I(np.arange(n))]
        K = [r(0, m)] * 2 + [r(m, h)] * 4 + [r(m + h, m)] * 4 + [r(2 * m + h, n)]
        return R, sp.csr_matrix((np.concatenate([v.ravel() for v in V]), (np.concatenate(K), np.concatenate([v.ravel() for v in C]))), (len(R), 2 * N))
    return f

def solve(f, x, t0, W, stop, its=3000):
    lam = 1e-2; R, J = f(x, t0, W); e = .5 * R @ R; hist = []; I = sp.eye(len(x), format="csr")
    while time.time() < stop and e > 1e-20 and len(hist) < its:
        d = -solve_spd((J.T @ J + lam * I).tocsr(), J.T @ R); s = abs(d).max(); d *= min(1, .3 / s); r1 = f(x + d, t0, W, False); e1 = np.inf if r1 is None else .5 * r1 @ r1
        if e1 < e: x = x + d; lam = max(lam / 4, 1e-10); R, J = f(x, t0, W); e = .5 * R @ R; hist.append(e)
        else:
            lam *= 4
            if lam > 1e8: break
        if len(hist) > 80 and hist[-81] - e < 1e-3 * e: break
    return x, e

def test(x, E, F, n):
    Z = newton_polish(x[:3 * n].reshape(n, 3), E); l = abs(np.linalg.norm(Z[E[:, 0]] - Z[E[:, 1]], axis=1) - 1).max(); w = margin(Z, E, F, True) if l < 1e-8 else None
    if w is None: return Z, None, 0, None
    N = np.cross(Z[F[:, 1]] - Z[F[:, 0]], Z[F[:, 2]] - Z[F[:, 0]]) * 1.1547005; mg = min((N * w[F[:, j]]).sum(1).min() for j in range(3)); tot = np.zeros(n)
    u = w / np.maximum(1e-300, np.linalg.norm(w, axis=1))[:, None]
    for j in range(3):
        v = F[:, j]; a, b = Z[F[:, (j + 1) % 3]] - Z[v], Z[F[:, (j + 2) % 3]] - Z[v]; y = u[v]
        np.add.at(tot, v, np.arctan2((np.cross(a, b) * y).sum(1), (a * b).sum(1) - (a * y).sum(1) * (b * y).sum(1)))
    full = np.bincount(F.ravel(), minlength=n) == 7; return Z, w, mg, np.bincount(np.round(tot[full] / 2 / np.pi).astype(int))

def main(K, seed, seconds, sizes=None):
    """from a flat drawing, all motions up"""
    rng = np.random.default_rng(seed); t1 = time.time(); stop = t1 + seconds; D = Disk(K); E, F, n = np.array(D.E), np.array(D.F), D.n; f = system(E, F, n); T = flat_start(D); tr = 0
    while time.time() < stop:
        X = np.c_[T * K * rng.uniform(.5, 1), rng.normal(size=n) * rng.uniform(.1, .6)]
        up = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])[:, 2]
        if up.sum() < 0: X[:, 0] *= -1
        y = np.r_[X.ravel(), np.tile([0, 0, .9], n)]; g = []
        for t0, W in ((.1, .1), (.05, .3), (.02, 1.), (.01, 1.), (.003, 1.), (.001, 1.), (1e-4, 1.), (1e-5, 1.)):
            y, e = solve(f, y, t0, W, stop); g.append(f"{e:.2g}")
            if e < 1e-16: break
        try: Z, w, mg, turns = test(y, E, F, n)
        except Exception as err: Z, w, mg, turns = None, None, 0, repr(err)[:40]
        R = np.linalg.norm(y[:3 * n].reshape(n, 3)[E[:, 0]] - y[:3 * n].reshape(n, 3)[E[:, 1]], axis=1); A = y[3 * n:].reshape(n, 3)
        print(f"k {K} seed {seed} try {tr} range {t0} losses {g} worst edge {abs(R - 1).max():.2g} |w| {np.linalg.norm(A, axis=1).min():.2g}..{np.linalg.norm(A, axis=1).max():.2g} margin {mg:.3g} turns {turns} t {time.time() - t1:.0f}", flush=True); tr += 1
        if mg > 1e-9 and len(turns) == 2: np.savez(f"runs/once_k{K}_s{seed}.npz", X=Z, w=w, E=E, F=F, k=K); break

if __name__ == "__main__": main(int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]))
