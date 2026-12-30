"""How large can a patch be and still have thin parallel copies of itself?
A patch X has arbitrarily many disjoint, exactly rigid copies next to it if some motion w keeps every edge length to first
order and moves every corner of every triangle to the same side: w_v . n_f >= t > 0. That is a linear program.
  python stack.py measure data/vertex_r7.npy K     # share of the K-ring patches inside an embedding that can be stacked
  python stack.py search K SEEDS                   # look for a stackable K-ring patch with every triangle facing up
  python stack.py safe K SEED SECONDS              # the same, but every step keeps the patch crossing-free and facing up"""
import sys, time
import numpy as np
from scipy import sparse as sp
from scipy.optimize import linprog, minimize
import ipctk
from barrier import Solver, newton_polish, solve_spd
from check import check
from tiling import Disk


def normals(X, F):
    n = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]]); return n / np.linalg.norm(n, axis=1)[:, None]


def margin(X, E, F, motion=False):
    """largest t with |w| <= 1 in each coordinate; > 0 means stackable"""
    n, m, k = len(X), len(E), len(F); N = normals(X, F); c3 = np.arange(3)
    d = X[E[:, 0]] - X[E[:, 1]]; r = np.repeat(np.arange(m), 3)
    A = sp.csr_matrix((np.r_[d.ravel(), -d.ravel()], (np.r_[r, r], np.r_[(3 * E[:, :1] + c3).ravel(), (3 * E[:, 1:] + c3).ravel()])), (m, 3 * n + 1))
    v = F.ravel(); f = np.repeat(np.arange(k), 3); r = np.arange(3 * k)
    B = sp.csr_matrix((np.r_[-N[f].ravel(), np.ones(3 * k)], (np.r_[np.repeat(r, 3), r], np.r_[(3 * v[:, None] + c3).ravel(), np.full(3 * k, 3 * n)])), (3 * k, 3 * n + 1))
    s = linprog(np.r_[np.zeros(3 * n), -1], B, np.zeros(3 * k), A, np.zeros(m), [(-1, 1)] * 3 * n + [(0, 1)], method="highs")
    if motion: return s.x[:-1].reshape(n, 3)
    return -s.fun if s.status == 0 else float("nan")


def measure(path, k, limit=50):
    X = np.load(path); r = next(r for r in range(1, 12) if Disk(r).n == len(X)); D = Disk(r); ring = np.array(D.ring)
    nb = [set() for _ in range(D.n)]
    for a, b in D.E: nb[a].add(b); nb[b].add(a)
    at = [[] for _ in range(D.n)]
    for i, f in enumerate(D.F):
        for v in f: at[v].append(i)
    c = np.random.default_rng(0).permutation(np.nonzero(ring <= r - k)[0]); t0 = time.time(); out = []
    for v in c:
        if time.time() > t0 + limit: break
        S = {v}
        for _ in range(k - 1): S |= set().union(*(nb[u] for u in S))
        F = D.F[sorted(set().union(*(at[u] for u in S)))]; ids, F = np.unique(F, return_inverse=True); F = F.reshape(-1, 3)
        E = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0); out.append(margin(X[ids], E, F))
    out = np.array(out); print(f"{path} {k}-ring patches: {len(out)} of {len(c)} tested, stackable {np.mean(out > 1e-7):.4f}, best margin {np.nanmax(out):.3g}, failed {np.isnan(out).sum()}", flush=True)


def search(k, seeds, limit=50):
    D = Disk(k); E, F = D.E, D.F; ring = np.array(D.ring); t0 = time.time()
    flat = flat_start(D); best = None
    for seed in seeds:
        if time.time() > t0 + limit: break
        rng = np.random.default_rng(seed); X = np.c_[flat * k * rng.uniform(.6, 1), rng.normal(size=D.n) * rng.uniform(.1, .5)]
        for low in (.03, .01, .003):
            def fun(x):
                P = x.reshape(-1, 3); d = P[E[:, 0]] - P[E[:, 1]]; l = (d ** 2).sum(1) - 1; g = np.zeros_like(P)
                np.add.at(g, E[:, 0], 2 * l[:, None] * d); np.add.at(g, E[:, 1], -2 * l[:, None] * d)
                a, b, c = (P[F[:, i], :2] for i in range(3)); z = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
                h = np.minimum(0, z - low); W = 20.
                for i, (p, q) in enumerate(((b, c), (c, a), (a, b))):
                    np.add.at(g[:, 0], F[:, i], 2 * W * h * (p[:, 1] - q[:, 1])); np.add.at(g[:, 1], F[:, i], 2 * W * h * (q[:, 0] - p[:, 0]))
                return .5 * (l ** 2).sum() + W * (h ** 2).sum(), g.ravel()
            s = minimize(fun, X.ravel(), jac=True, method="L-BFGS-B", options=dict(maxiter=4000, maxfun=5000, ftol=1e-15, gtol=1e-9)); X = s.x.reshape(-1, 3)
            Z = newton_polish(X, E); c = check(Z, E, F, .05); up = normals(Z, F)[:, 2].min()
            if up > 0 and c["embedded"]: break
        t = margin(Z, E, F) if up > 0 and c["embedded"] else 0
        if best is None or (t, up, -s.fun) > best[:3]: best = (t, up, -s.fun, seed, c["crossings"]); keep = Z
        if t > 1e-6: break
    print(f"{k} rings, seeds from {seeds[0]}: best margin %.3g, lowest normal height %.3g, misfit %.3g, seed %d, crossings %d" % (best[0], best[1], -best[2], best[3], best[4]), "time %.0f" % (time.time() - t0), flush=True)
    if best[0] > 1e-6: np.save(f"runs/stack_k{k}.npy", keep)


def flat_start(D):
    """flat drawing without crossings, all triangles the same way up (Tutte)"""
    L = sp.lil_matrix((D.n, D.n)); b = np.zeros((D.n, 2)); q = D.bdry; an = 2 * np.pi * np.arange(len(q)) / len(q)
    for u, v in D.E: L[u, v] = L[v, u] = -1
    L.setdiag(-np.asarray(L.sum(1)).ravel())
    for v, x in zip(q, an): L.rows[v], L.data[v] = [v], [1.]; b[v] = np.cos(x), np.sin(x)
    return sp.linalg.spsolve(L.tocsc(), b)


def safe(k, seed, seconds):
    """springs + contact barrier + a barrier that keeps the upward area z of every triangle positive"""
    ipctk.set_num_threads(1); ipctk.set_logger_level(ipctk.LoggerLevel.error)
    D = Disk(k); E, F, n = D.E, D.F, D.n; rng = np.random.default_rng(seed); t0 = time.time(); ring = np.array(D.ring)
    X = np.asfortranarray(np.c_[flat_start(D) * k * rng.uniform(.7, 1.1), rng.normal(size=n) * rng.uniform(.05, .4)]); w = np.arange(3)
    ix = np.c_[3 * F[:, :1] + w[:2], 3 * F[:, 1:2] + w[:2], 3 * F[:, 2:] + w[:2]]        # x, y of the three corners
    def up(X):
        a, b, c = (X[F[:, i], :2] for i in range(3))
        z = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        return z, np.concatenate([np.c_[p[:, 1] - q[:, 1], q[:, 0] - p[:, 0]] for p, q in ((b, c), (c, a), (a, b))], 1)
    for dhat, z0 in ((.1, .1), (.05, .05), (.02, .02), (.01, .01), (.005, .005), (.002, .002)):
        S = Solver(D, dhat, .01 / dhat ** 4); mu = .01 / z0 ** 2; lam = 1e-4; hist = []
        def energy(X):
            z = up(X)[0]
            if z.min() <= 0: return np.inf
            m = z < z0; return S.energy(X) - mu * ((z[m] - z0) ** 2 * np.log(z[m] / z0)).sum()
        e0 = energy(X)
        for it in range(3000):
            d = X[E[:, 0]] - X[E[:, 1]]; l = np.linalg.norm(d, axis=1); u = d / l[:, None]
            if abs(l - 1).max() < 1e-6 or time.time() > t0 + seconds: break
            g = np.zeros((n, 3)); f = (l - 1)[:, None] * u; np.add.at(g, E[:, 0], f); np.add.at(g, E[:, 1], -f); g = g.ravel()
            c = np.maximum(0, 1 - 1 / l); h = ((u[:, :, None] * u[:, None, :]) * (1 - c)[:, None, None] + c[:, None, None] * np.eye(3)).ravel()
            H = sp.csc_matrix((np.concatenate([h, h, -h, -h]), (S.I, S.J)), shape=(3 * n, 3 * n))
            cs = S.coll(X); B = ipctk.BarrierPotential(S.dhat, S.kappa); g += B.gradient(cs, S.mesh, X)
            H = H + B.hessian(cs, S.mesh, X, ipctk.PSDProjectionMethod.CLAMP) + 1e-6 * sp.eye(3 * n)
            z, dz = up(X); m = z < z0; zz = z[m]; r = np.log(zz / z0); J = dz[m]; I = ix[m]
            d1 = -mu * (2 * (zz - z0) * r + (zz - z0) ** 2 / zz); d2 = mu * (-2 * r - 4 * (zz - z0) / zz + (zz - z0) ** 2 / zz ** 2)
            np.add.at(g, I.ravel(), (d1[:, None] * J).ravel())
            H = H + sp.csc_matrix(((d2[:, None, None] * J[:, :, None] * J[:, None, :]).ravel(), (np.repeat(I, 6, 1).ravel(), np.tile(I, (1, 6)).ravel())), shape=(3 * n, 3 * n))
            b = np.repeat(S.safe_radius(X), 3); Bd = sp.diags(b); HB = (Bd @ H @ Bd).tocsr(); gb = b * g
            for _ in range(8):
                y = -solve_spd(HB + lam * sp.eye(3 * n), gb); q = np.linalg.norm(y.reshape(n, 3), axis=1).max()
                if q <= 3: break
                lam *= max(2, q / 2)
            if q < 1: lam = max(lam / 4, 1e-9)
            dx = (b * y).reshape(n, 3); sl = g @ dx.ravel(); a = min(1, 1 / q)
            while a > 1e-7:
                Y = np.asfortranarray(X + a * dx); e1 = energy(Y)
                if e1 <= e0 + 1e-4 * a * sl: break
                a /= 2
            else: break
            X, e0 = Y, e1; hist.append(e0)
            if len(hist) > 40 and hist[-41] - e0 < 1e-3 * e0: break
        l = np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1) - 1
        print(f"k {k} seed {seed} range {dhat} it {it} energy {e0:.3g} stretch {.5 * (l ** 2).sum():.3g} worst {abs(l).max():.2g} t {time.time() - t0:.0f}", flush=True)
        if abs(l).max() < 1e-4 or time.time() > t0 + seconds: break
    Z = newton_polish(X, E); c = check(Z, E, F, .05); t = margin(Z, E, F) if c["embedded"] else 0
    print(f"k {k} seed {seed} RESULT embedded {c['embedded']} gap {c['gap']:.3g} lowest normal {normals(Z, F)[:, 2].min():.3g} stack margin {t:.3g} STACKABLE={t > 1e-6}", flush=True)
    if t > 1e-6: np.save(f"runs/stack_k{k}.npy", Z)


if __name__ == "__main__":
    if sys.argv[1] == "safe": safe(int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]))
    elif sys.argv[1] == "measure": measure(sys.argv[2], int(sys.argv[3]))
    else:
        lo, hi = map(int, sys.argv[3].split("-")); search(int(sys.argv[2]), range(lo, hi + 1))
