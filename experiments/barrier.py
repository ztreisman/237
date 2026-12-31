"""Grow {3,7} disks with an incremental-potential-contact barrier: every accepted step is
crossing-free because no vertex moves further than its share of the nearest gap. The barrier acts only below distance dhat,
so nothing keeps vertices apart beyond that; annealing dhat -> 0 probes the eps -> 0 limit.

  python barrier.py --rings 7 --seeds 0-6 --jobs 7 --budget 1200 --out runs"""
import argparse, json, os, time
import numpy as np
from scipy import sparse as sp
from scipy.sparse.linalg import splu
import ipctk
from tiling import Disk
from check import check, crosses, near_pairs, point_triangle, segment_segment


try:                    # MKL Pardiso: about 75x faster than SuperLU here at ring 7 with dhat = 0.4
    import pypardiso
    _pardiso = pypardiso.PyPardisoSolver(mtype=2)
except ImportError:
    _pardiso = None


def solve_spd(H, g):
    if _pardiso is None:
        return splu(H.tocsc(), permc_spec="MMD_AT_PLUS_A", options=dict(SymmetricMode=True)).solve(g)
    A = sp.triu(H, format="csr"); A.sort_indices(); _pardiso.factorize(A)
    return _pardiso.solve(A, g)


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


def rest_positions(D):
    """Reference positions with every edge of length 1 or sqrt 2 (greedy colouring by the corners of an octahedron).
    ipctk scales its edge-edge mollifier by the reference edge lengths: with long ones it switches off nearly all
    edge-edge repulsion, not only that of almost parallel edges."""
    nb = [[] for _ in range(D.n)]
    for a, b in D.E: nb[max(a, b)].append(min(a, b))
    c = np.zeros(D.n, int)
    for v in range(D.n): c[v] = min(set(range(6)) - {c[u] for u in nb[v]})
    return np.vstack([np.eye(3), -np.eye(3)])[c] / np.sqrt(2)


class Solver:
    def __init__(self, D, dhat, kappa, weight=None, rest=None):
        self.D, self.dhat, self.kappa = D, dhat, kappa
        self.w = np.ones(len(D.E)) if weight is None else weight     # spring stiffness per edge
        self.rest = np.ones(len(D.E)) if rest is None else rest      # wanted length per edge
        self.mesh = ipctk.CollisionMesh(rest_positions(D), D.E, D.F)
        E = D.E; r = np.arange(3)
        a, b = 3 * E[:, :1] + r, 3 * E[:, 1:] + r
        blk = lambda x, y: (np.repeat(x, 3, 1).ravel(), np.tile(y, (1, 3)).ravel())
        q = [blk(a, a), blk(b, b), blk(a, b), blk(b, a)]
        self.I, self.J = np.concatenate([x[0] for x in q]), np.concatenate([x[1] for x in q])

    def coll(self, X):
        c = ipctk.NormalCollisions(); c.build(self.mesh, X, self.dhat); return c

    def energy(self, X):
        d = X[self.D.E[:, 0]] - X[self.D.E[:, 1]]; l = np.linalg.norm(d, axis=1)
        return .5 * (self.w * (l - self.rest) ** 2).sum() + ipctk.BarrierPotential(self.dhat, self.kappa)(self.coll(X), self.mesh, X)

    def safe_radius(self, X, q=.3):
        """Per-vertex distance that is always safe to move: a pair of features at distance d cannot touch while
        each of its vertices moves less than d/2. Pairs further apart than q are not listed, hence the cap."""
        c = ipctk.Candidates(); c.build(self.mesh, X, q / 2 * 1.01)
        E, F = self.D.E, self.D.F; b = np.full(self.D.n, q)
        if len(c.fv_candidates):
            f, v = np.array([(k.face_id, k.vertex_id) for k in c.fv_candidates]).T
            d = point_triangle(X[v], *(X[F[f, m]] for m in range(3)))
            np.minimum.at(b, v, d)
            for m in range(3): np.minimum.at(b, F[f, m], d)
        if len(c.ee_candidates):
            i, j = np.array([(k.edge0_id, k.edge1_id) for k in c.ee_candidates]).T
            d = segment_segment(X[E[i, 0]], X[E[i, 1]], X[E[j, 0]], X[E[j, 1]])
            for m in range(2): np.minimum.at(b, E[i, m], d); np.minimum.at(b, E[j, m], d)
        return .45 * b

    def minimize(self, X, t_end, reg=1e-4, tol=1e-3, window=25, max_it=5000, exact=1e-6, save=None, trace=None):
        """projected Newton; stops when edges are exact or the energy drops < tol (relative) per window.
        save: file that gets the current state every five minutes, with a progress line. trace: called with every accepted state"""
        X = np.asfortranarray(X); E, n = self.D.E, self.D.n; e0 = self.energy(X); hist = [e0]; lam = 1e-4; saved = time.time()
        for it in range(max_it):
            if time.time() > t_end: return X, it, "time"
            d = X[E[:, 0]] - X[E[:, 1]]; l = np.linalg.norm(d, axis=1); u = d / l[:, None]
            if abs(l - self.rest)[self.w > 0].max() < exact: return X, it, "exact"
            if save and time.time() > saved + 300:
                np.save(save, X); saved = time.time()
                print(time.strftime("%H:%M"), save, "dhat", self.dhat, "it", it, "energy %.4g worst edge error %.2g" % (e0, abs(l - self.rest)[self.w > 0].max()), flush=True)
            g = np.zeros((n, 3)); f = (self.w * (l - self.rest))[:, None] * u
            np.add.at(g, E[:, 0], f); np.add.at(g, E[:, 1], -f)
            c = np.maximum(0, 1 - self.rest / l); uu = u[:, :, None] * u[:, None, :]
            h = (self.w[:, None, None] * (uu * (1 - c)[:, None, None] + c[:, None, None] * np.eye(3))).ravel()
            H = sp.csc_matrix((np.concatenate([h, h, -h, -h]), (self.I, self.J)), shape=(3 * n, 3 * n))
            cs = self.coll(X); B = ipctk.BarrierPotential(self.dhat, self.kappa)
            g = g.ravel() + B.gradient(cs, self.mesh, X)
            H = H + B.hessian(cs, self.mesh, X, ipctk.PSDProjectionMethod.CLAMP) + reg * sp.eye(3 * n)
            # Solve in units of each vertex's safe distance b, so that one pinched pair does not shorten everyone's step:
            # dx = b y with (B H B + lam) y = -B g, a descent direction; lam keeps |y| near 1. Steps with |y| <= 1 cannot cross.
            b = self.safe_radius(X); B3 = sp.diags(np.repeat(b, 3)); HB = (B3 @ H @ B3).tocsr(); gb = B3 @ g
            for _ in range(6):
                y = -solve_spd(HB + lam * sp.eye(3 * n), gb); ratio = np.linalg.norm(y.reshape(n, 3), axis=1).max()
                if ratio <= 3: break
                lam *= max(2, ratio / 2)
            if ratio < 1: lam = max(lam / 4, 1e-9)
            dx = (B3 @ y).reshape(n, 3); slope = g @ dx.ravel(); a = min(1, 1 / ratio)
            while a > 1e-6:
                Y = np.asfortranarray(X + a * dx); e1 = self.energy(Y)
                if e1 <= e0 + 1e-4 * a * slope: break
                a /= 2
            else: return X, it, "stall"
            X, e0 = Y, e1; hist.append(e0)
            if trace: trace(X)
            if len(hist) > window and hist[-window - 1] - e0 <= tol * e0: return X, it, "converged"
        return X, max_it, "maxit"


def crossing_pairs(Q, E, F, moved=None):
    """(edge, face) index pairs that cross; with `moved` (a vertex mask), only pairs that contain a moved vertex"""
    if moved is not None:
        e, f = moved[E].any(1), moved[F].any(1); ie, jf, ke = np.nonzero(e)[0], np.nonzero(f)[0], np.nonzero(~e)[0]
        a, b = crossing_pairs(Q, E[ie], F), crossing_pairs(Q, E[ke], F[jf])
        return np.vstack([np.c_[ie[a[:, 0]], a[:, 1]], np.c_[ke[b[:, 0]], jf[b[:, 1]]]])
    el, eh, fl, fh = Q[E].min(1), Q[E].max(1), Q[F].min(1), Q[F].max(1); out = []
    for i, j in near_pairs(el, eh, fl, fh, 0):
        k = ~(E[i][:, :, None] == F[j][:, None, :]).any((1, 2)); i, j = i[k], j[k]
        k = crosses(Q[E[i, 0]], Q[E[i, 1]], *(Q[F[j, m]] for m in range(3))); out.append(np.c_[i[k], j[k]])
    return np.vstack(out + [np.zeros((0, 2), int)])


def attach_ring(P, D0, D1, rng, tries=2000):
    """thin crossing-free collar carrying the next ring; None if no collar is found.
    Each boundary vertex gets a direction for its new fan; only those involved in a crossing are drawn again."""
    B = D0.bdry; n = len(B); nb = {v: [] for v in B}; at = {v: i for i, v in enumerate(B)}
    for a, b in D0.E:
        if a in nb: nb[a].append(b)
        if b in nb: nb[b].append(a)
    unit = lambda x: x / np.linalg.norm(x)
    owner = {}                                      # new vertex -> boundary vertices whose fans contain it
    for v in B:
        for x in D1.fans[v]: owner.setdefault(x, set()).add(v)
    away = {v: unit(-sum(unit(P[w] - P[v]) for w in nb[v])) for v in B}
    out = {v: unit(away[v] + .1 * rng.normal(size=3)) for v in B}
    delta = dict.fromkeys(B, .05); count = dict.fromkeys(B, 0)
    old = None
    for t in range(tries):
        Q = np.vstack([P, np.zeros((D1.n - D0.n, 3))])
        for i, v in enumerate(B):
            w = B[(i + 1) % n]; Q[D1.fans[v][-1]] = (P[v] + P[w]) / 2 + min(delta[v], delta[w]) * unit(out[v] + out[w])
        for v in B:
            fan = D1.fans[v]; k = len(fan) - 1
            a, b = unit(Q[fan[0]] - P[v]), unit(Q[fan[-1]] - P[v])
            for j, x in enumerate(fan[1:-1], 1):
                s = 2 * j / k; q = (1 - s) * a + s * out[v] if s <= 1 else (2 - s) * out[v] + (s - 1) * b
                Q[x] = P[v] + delta[v] * unit(q)
        # P itself has no crossings and every new vertex in a crossing is drawn again, so all remaining crossings involve a move
        c = crossing_pairs(Q, D1.E, D1.F, None if old is None else (Q != old).any(1)); old = Q
        if not len(c):
            c = check(Q, D1.E, D1.F, pad=1e-3)      # the whole mesh again
            return Q if c["crossings"] == 0 and c["gap"] > 1e-9 else None
        bad = set()
        for x in np.r_[D1.E[c[:, 0]].ravel(), D1.F[c[:, 1]].ravel()].tolist():
            bad |= owner.get(x, set()) if x >= D0.n else ({x} & at.keys())
        for v in bad:
            count[v] += 1; delta[v] = max(.002, delta[v] * .9)
            out[v] = unit(away[v] + min(3, .15 * count[v]) * rng.normal(size=3))
    return None


# (dhat, kappa). kappa ~ dhat^-4 keeps the repulsion equally strong at every range. "exact" means the edges have length 1
# with no contact force left, so the smallest gap is then about dhat or more.
SCHEDULE = tuple((d, .01 / d ** 4) for d in (.2, .1, .05, .02, .01))


def relax(P, D, t_end, schedule=SCHEDULE, verbose=False, save=None, trace=None):
    for dh, kappa in schedule:
        P, it, why = Solver(D, dh, kappa).minimize(P, t_end, save=save, trace=trace)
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
        P = relax(P, D, t_end, save=f"{out}/{center}_s{seed}_r{r}.npy"); Z = newton_polish(P, D.E); c = check(Z, D.E, D.F, .1)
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
