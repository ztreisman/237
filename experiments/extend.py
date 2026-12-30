"""Extend a patch whose stars all turn once around a one-sided motion by one ring, crossings allowed, inner part free to move.
python extend.py START.npz SEED SECONDS     (START: X, E, F; the motion comes from the linear program)
New triangles start tipped wrongly and are pushed over by a hinge; only a result with every star turning once counts."""
import sys, time
import numpy as np
import deep
from deep import test
from stack import margin
from tiling import Disk
from barrier import solve_spd
from scipy import sparse as sp

def turns(X, w, F, n):
    u = w / np.linalg.norm(w, axis=1)[:, None]; tot = np.zeros(n)
    for j in range(3):
        v = F[:, j]; a, b = X[F[:, (j + 1) % 3]] - X[v], X[F[:, (j + 2) % 3]] - X[v]; y = u[v]
        np.add.at(tot, v, np.arctan2((np.cross(a, b) * y).sum(1), (a * b).sum(1) - (a * y).sum(1) * (b * y).sum(1)))
    return tot / 2 / np.pi

def hinge(E, F, n):        # the same residuals as deep.system, but allowed to start on the wrong side
    g = deep.system(E, F, n); q, t = F.ravel(), np.repeat(np.arange(len(F)), 3); N = 3 * n; m, h = len(E), len(q); c = np.arange(3); I = lambda v: 3 * np.asarray(v)[:, None] + c; r = lambda a, k: np.repeat(np.arange(a, a + k), 3)
    def f(x, t0, W, jac=True):
        X, A = x[:N].reshape(n, 3), x[N:].reshape(n, 3); w = W ** .5; d = X[E[:, 0]] - X[E[:, 1]]; a = X[F[t, 0]]; p, s = X[F[t, 1]] - a, X[F[t, 2]] - a; cr = np.cross(p, s) * 1.1547005; b = A[q]
        z = t0 - (cr * b).sum(1); on = (z > 0)[:, None]; dw = A[E[:, 0]] - A[E[:, 1]]; o = (A * A).sum(1) - 1; oo = (o > 0)[:, None]
        R = np.r_[(d * d).sum(1) - 1, w * np.maximum(0, z), w * (dw * d).sum(1), w * np.maximum(0, o)]
        if not jac: return R
        g1, g2 = -1.1547005 * w * np.cross(s, b) * on, -1.1547005 * w * np.cross(b, p) * on
        V = [2 * d, -2 * d, g1, g2, -g1 - g2, -w * cr * on, w * dw, -w * dw, w * d, -w * d, 2 * w * A * oo]
        C = [I(E[:, 0]), I(E[:, 1]), I(F[t, 1]), I(F[t, 2]), I(F[t, 0]), N + I(q), I(E[:, 0]), I(E[:, 1]), N + I(E[:, 0]), N + I(E[:, 1]), N + I(np.arange(n))]
        K = [r(0, m)] * 2 + [r(m, h)] * 4 + [r(m + h, m)] * 4 + [r(2 * m + h, n)]
        return R, sp.csr_matrix((np.concatenate([v.ravel() for v in V]), (np.concatenate(K), np.concatenate([v.ravel() for v in C]))), (len(R), 2 * N))
    return f

def main(start, seed, seconds):
    z = np.load(start); X, E0, F0 = z["X"], z["E"], z["F"]; w = margin(X, E0, F0, True); m = len(X); k = next(k for k in range(2, 9) if Disk(k).n == m) + 1
    D = Disk(k); E, F, n = np.array(D.E), np.array(D.F), D.n; f = hinge(E, F, n); rng = np.random.default_rng(seed); t1 = time.time(); stop = t1 + seconds; tr = 0; best = None
    A = w / np.linalg.norm(w, axis=1)[:, None]; full = np.bincount(F.ravel(), minlength=n) == 7
    scale = w / np.linalg.norm(w, axis=1).max(); out = X - X.mean(0)
    # place new vertices along the boundary: each boundary star gets its missing fan spread around its motion direction
    bd = list(D.bdry); par = [[] for _ in range(n)]
    for a, b in E:
        if a < m <= b: par[b].append(a)
    fan = {}
    for t in F[(F >= m).any(1)]:
        for j in range(3): fan.setdefault(t[j], {})[t[(j + 1) % 3]] = t[(j + 2) % 3]
    while time.time() < stop:
        Y = np.zeros((n, 3)); c = np.zeros(n); Y[:m] = X
        for v in set(np.concatenate([p for p in map(np.array, par) if len(p)]).tolist()):
            nx = fan[v]; a = next(x for x in nx if x not in nx.values()); ch = [a]
            while ch[-1] in nx: ch.append(nx[ch[-1]])
            u = A[v]; e1 = X[ch[0]] - X[v]; h0 = e1 @ u; e1 = e1 - h0 * u; e1 /= np.linalg.norm(e1) + 1e-12; e2 = np.cross(u, e1); d = X[ch[-1]] - X[v]; h1 = d @ u; ang = np.arctan2(d @ e2, d @ e1) % (2 * np.pi)
            for i, x in enumerate(ch[1:-1], 1):
                s = i / (len(ch) - 1); hh = np.clip((1 - s) * h0 + s * h1 + rng.normal() * .5, -.9, .9); p = ang * s; Y[x] += X[v] + hh * u + (1 - hh * hh) ** .5 * (np.cos(p) * e1 + np.sin(p) * e2); c[x] += 1
        Y[m:] /= c[m:, None]; B = np.zeros((n, 3)); B[:m] = scale
        for x in range(m, n): B[x] = np.mean([scale[v] for v in par[x]], 0)
        y = np.r_[Y.ravel(), (B * .9).ravel()]; g = []
        for t0, W in ((.05, .1), (.02, 1.), (.005, 1.), (.001, 3.)):
            y, e = deep.solve(f, y, t0, W, stop); g.append(f"{e:.2g}")
            if e < 1e-16: break
        try: Z, ww, mg, tn = test(y, E, F, n)
        except Exception as err: Z, ww, mg, tn = None, None, 0, repr(err)[:40]
        T = turns(y[:3 * n].reshape(n, 3), y[3 * n:].reshape(n, 3), F, n)
        key = (e, int((T[full] > 1.5).sum())); best = min(best or key, key); tr += 1
        if tr < 4 or mg > 1e-9: print(f"k {k} seed {seed} try {tr} range {t0} losses {g} margin {mg:.3g} turns before polish {np.bincount(np.round(np.maximum(0, T[full])).astype(int))} t {time.time() - t1:.0f}", flush=True)
        if mg > 1e-9 and len(tn) == 2: np.savez(f"runs/once_k{k}_s{seed}.npz", X=Z, w=ww, E=E, F=F, k=k); print("FOUND all stars once", flush=True); break
    print(f"k {k} seed {seed} tries {tr} best {best}", flush=True)

if __name__ == "__main__": main(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]))
