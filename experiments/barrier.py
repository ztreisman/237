"""Grow {3,7} disks with an incremental-potential-contact barrier: every accepted step is
crossing-free by continuous collision detection. The barrier acts only below distance dhat,
so nothing keeps vertices apart beyond that; annealing dhat -> 0 probes the eps -> 0 limit.

  python barrier.py --rings 5 --seeds 0-11 --budget 50 --out runs"""
import argparse, json, os, time
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu
import ipctk
from tiling import Disk
from check import check


def newton_polish(P, E, it=40, tol=1e-14):
    """minimum-norm Newton onto |edge| = 1"""
    P = P.copy(); m, n = len(E), len(P); r = np.repeat(np.arange(m), 3)
    ix = np.concatenate([(3 * E[:, :1] + np.arange(3)).ravel(), (3 * E[:, 1:] + np.arange(3)).ravel()])
    for _ in range(it):
        D = P[E[:, 0]] - P[E[:, 1]]; g = (D ** 2).sum(1) - 1
        if abs(g).max() < tol: break
        A = sp.csr_matrix((np.concatenate([2 * D.ravel(), -2 * D.ravel()]), (np.concatenate([r, r]), ix)), shape=(m, 3 * n))
        dx = A.T @ splu((A @ A.T + 1e-13 * sp.eye(m)).tocsc()).solve(g)
        P -= min(1, .1 / abs(dx).max()) * dx.reshape(-1, 3)
    return P


class Solver:
    def __init__(self, D, dhat, kappa):
        self.D, self.dhat, self.kappa = D, dhat, kappa
        self.mesh = ipctk.CollisionMesh(np.zeros((D.n, 3)) + np.arange(D.n)[:, None], D.E, D.F)
        E = D.E; r = np.arange(3)
        a, b = 3 * E[:, :1] + r, 3 * E[:, 1:] + r
        blk = lambda x, y: (np.repeat(x, 3, 1).ravel(), np.tile(y, (1, 3)).ravel())
        q = [blk(a, a), blk(b, b), blk(a, b), blk(b, a)]
        self.I, self.J = np.concatenate([x[0] for x in q]), np.concatenate([x[1] for x in q])

    def coll(self, X):
        c = ipctk.NormalCollisions(); c.build(self.mesh, X, self.dhat); return c

    def energy(self, X):
        d = X[self.D.E[:, 0]] - X[self.D.E[:, 1]]; l = np.linalg.norm(d, axis=1)
        return .5 * ((l - 1) ** 2).sum() + ipctk.BarrierPotential(self.dhat, self.kappa)(self.coll(X), self.mesh, X)

    def minimize(self, X, t_end, reg=1e-4, tol=1e-3, window=25, max_it=5000):
        """projected Newton; stops when edges are exact or the energy drops < tol (relative) per window"""
        X = np.asfortranarray(X); E, n = self.D.E, self.D.n; e0 = self.energy(X); hist = [e0]
        for it in range(max_it):
            if time.time() > t_end: return X, it, "time"
            d = X[E[:, 0]] - X[E[:, 1]]; l = np.linalg.norm(d, axis=1); u = d / l[:, None]
            if abs(l - 1).max() < 1e-6: return X, it, "exact"
            g = np.zeros((n, 3)); f = (l - 1)[:, None] * u
            np.add.at(g, E[:, 0], f); np.add.at(g, E[:, 1], -f)
            c = np.maximum(0, 1 - 1 / l); uu = u[:, :, None] * u[:, None, :]
            h = (uu * (1 - c)[:, None, None] + c[:, None, None] * np.eye(3)).ravel()
            H = sp.csc_matrix((np.concatenate([h, h, -h, -h]), (self.I, self.J)), shape=(3 * n, 3 * n))
            cs = self.coll(X); B = ipctk.BarrierPotential(self.dhat, self.kappa)
            g = g.ravel() + B.gradient(cs, self.mesh, X)
            H = H + B.hessian(cs, self.mesh, X, ipctk.PSDProjectionMethod.CLAMP) + reg * sp.eye(3 * n)
            dx = -splu(H.tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True)).solve(g).reshape(n, 3)
            m = abs(dx).max()
            if m > .3: dx *= .3 / m
            a = ipctk.compute_collision_free_stepsize(self.mesh, X, np.asfortranarray(X + dx))
            if a < 1: a *= .9
            slope = g @ dx.ravel()
            while a > 1e-10:
                Y = np.asfortranarray(X + a * dx); e1 = self.energy(Y)
                if e1 <= e0 + 1e-4 * a * slope: break
                a /= 2
            else: return X, it, "stall"
            X, e0 = Y, e1; hist.append(e0)
            if len(hist) > window and hist[-window - 1] - e0 < tol * e0: return X, it, "converged"
        return X, max_it, "maxit"


def attach_ring(P, D0, D1, rng, tries=60):
    """thin crossing-free collar carrying the next ring; None if no collar is found"""
    B = D0.bdry; n = len(B); nb = {v: [] for v in B}
    for a, b in D0.E:
        if a in nb: nb[a].append(b)
        if b in nb: nb[b].append(a)
    unit = lambda x: x / np.linalg.norm(x)
    for t in range(tries):
        delta = .08 * .8 ** t; Q = np.vstack([P, np.zeros((D1.n - D0.n, 3))])
        out = {v: unit(-sum(unit(P[w] - P[v]) for w in nb[v]) + (.1 + .02 * t) * rng.normal(size=3)) for v in B}
        for i, v in enumerate(B):
            w = B[(i + 1) % n]; Q[D1.fans[v][-1]] = (P[v] + P[w]) / 2 + delta * unit(out[v] + out[w])
        for i, v in enumerate(B):
            fan = D1.fans[v]; k = len(fan) - 1
            a, b = unit(Q[fan[0]] - P[v]), unit(Q[fan[-1]] - P[v])
            for j, x in enumerate(fan[1:-1], 1):
                s = 2 * j / k; q = (1 - s) * a + s * out[v] if s <= 1 else (2 - s) * out[v] + (s - 1) * b
                Q[x] = P[v] + delta * unit(q)
        c = check(Q, D1.E, D1.F, pad=1e-3)
        if c["crossings"] == 0 and c["gap"] > 1e-7: return Q
    return None


SCHEDULE = ((.4, 1.), (.1, 1.), (.03, 1.), (.01, 1.), (.003, 1.))


def relax(P, D, t_end, schedule=SCHEDULE, verbose=False):
    for dh, kappa in schedule:
        P, it, why = Solver(D, dh, kappa).minimize(P, t_end)
        if verbose: print("   dhat", dh, "it", it, why, check(P, D.E, D.F, .05), flush=True)
        if why in ("exact", "time"): break
    return P


def run(a):
    seed, rings, center, budget, out, resume = a
    ipctk.set_num_threads(1); ipctk.set_logger_level(ipctk.LoggerLevel.error)
    rng = np.random.default_rng(seed); t0 = time.time(); t_end = t0 + budget
    r = 1 if center == "vertex" else 0
    D = Disk(r, center); k = len(D.bdry)
    ang = 2 * np.pi * np.arange(k) / k
    C = np.c_[np.cos(ang), np.sin(ang), .2 * rng.normal(size=k)]
    P = np.vstack([np.zeros((1, 3)), C]) if center == "vertex" else C / np.sqrt(3)
    log = []
    if resume:      # continue from a saved embedding (or unfinished state) of ring `resume`
        r = resume; D, P = Disk(r, center), np.load(f"{out}/{center}_s{seed}_r{r}.npy")
    while True:
        P = relax(P, D, t_end); Z = newton_polish(P, D.E); c = check(Z, D.E, D.F, .1)
        log.append(dict(seed=seed, center=center, ring=r, raw=check(P, D.E, D.F, .1), polished=c, t=round(time.time() - t0, 1)))
        np.save(f"{out}/{center}_s{seed}_r{r}.npy", Z if c["embedded"] else P)
        if r == rings or time.time() > t_end: break
        if c["embedded"]: P = Z
        D1 = Disk(r + 1, center); Q = attach_ring(P, D, D1, rng)
        if Q is None: log.append(dict(seed=seed, ring=r + 1, error="no collar")); break
        P, D, r = Q, D1, r + 1
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rings", type=int, default=5); ap.add_argument("--center", default="vertex")
    ap.add_argument("--seeds", default="0-11"); ap.add_argument("--budget", type=float, default=50)
    ap.add_argument("--jobs", type=int, default=12); ap.add_argument("--out", default="runs")
    ap.add_argument("--resume", type=int, default=0, help="ring index of saved state to continue from")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    lo, _, hi = a.seeds.partition("-"); S = range(int(lo), int(hi or lo) + 1)
    from multiprocessing import get_context
    with get_context("spawn").Pool(a.jobs) as p, open(f"{a.out}/log.jsonl", "a") as f:
        for log in p.imap_unordered(run, [(s, a.rings, a.center, a.budget, a.out, a.resume) for s in S]):
            for l in log:
                f.write(json.dumps(l) + "\n"); f.flush()
                if "error" in l: print(l); continue
                q, w = l["polished"], l["raw"]
                print(f"s{l['seed']} r{l['ring']} t{l['t']} raw err {w['edge_err']:.3f} X{w['crossings']} gap {w['gap']:.4f} | polished err {q['edge_err']:.0e} X{q['crossings']} gap {q['gap']:.4f} EMBEDDED={q['embedded']}", flush=True)
