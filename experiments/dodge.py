"""Look for a K-ring patch with neither a lone star nor a one-edge pattern (theory/parity_lemma.md, section 5).
Edge (u, v) is free of patterns when some a, b have n.a >= t at the star of u, n.b >= t at the star of v and a.e = b.e, t > 0.
  python dodge.py periodic               # the icosahedron-octahedron surface
  python dodge.py free K SEED SECONDS [flat|noise|r7]   # unit edges, crossings ignored
  python dodge.py stack K SEED SECONDS [flat|noise|r7]  # one motion for the whole patch: no force pattern of any size
  python dodge.py safe K SEED SECONDS                   # the same, from embedded patches and never crossing"""
import sys, time
import numpy as np
from collections import Counter
from scipy.optimize import minimize
from barrier import newton_polish
from check import check
from forces import inner, sign, load, patch
from stack import normals, flat_start, margin
from tiling import Disk


def patterns(X, F, E, inn):
    N = normals(X, F); at = [[] for _ in X]
    for i, f in enumerate(F):
        for v in f: at[v].append(i)
    free = {v: inner(N[at[v]])[1] > 1e-7 for v in inn}; bad = 0
    for a, b in E:
        if free.get(a) and free.get(b):
            e = X[b] - X[a]; bad += sign(N[at[a]], e) * sign(N[at[b]], e) < 0
    return sum(not x for x in free.values()), bad


class Loss:
    def __init__(s, E, F, inn, n, whole=False):
        s.E, s.F, s.n = E, F, n; I = np.zeros(n, bool); I[inn] = True; s.L = E[I[E[:, 0]] & I[E[:, 1]]]; m = s.m = len(s.L)
        at = [[] for _ in range(n)]
        for i, f in enumerate(F):
            for v in f: at[v].append(i)
        q = [(i + j * m, t) for j in (0, 1) for i in range(m) for t in at[s.L[i, j]]]; s.q, s.t = np.array(q).T; s.na = 2 * m; s.ia, s.ib = np.arange(m), np.arange(m, 2 * m)
        if whole: s.L = E; s.na = n; s.ia, s.ib = E.T; s.q = F.ravel(); s.t = np.repeat(np.arange(len(F)), 3)
    def __call__(s, x, t0, W):
        n, E, F, L, m = s.n, s.E, s.F, s.L, s.na; X = x[:3 * n].reshape(n, 3); A = x[3 * n:].reshape(m, 3); g = np.zeros((n, 3)); h = np.zeros((m, 3))
        d = X[E[:, 0]] - X[E[:, 1]]; l = (d * d).sum(1) - 1; f = .5 * (l @ l); np.add.at(g, E[:, 0], 2 * l[:, None] * d); np.add.at(g, E[:, 1], -2 * l[:, None] * d)
        f0 = f; a = X[F[s.t, 0]]; p, r = X[F[s.t, 1]] - a, X[F[s.t, 2]] - a; c = np.cross(p, r) * 1.1547005; w = A[s.q]
        z = np.maximum(0, t0 - (c * w).sum(1)); f += .5 * W * z @ z; k = -W * z[:, None]
        np.add.at(h, s.q, k * c); g1 = 1.1547005 * k * np.cross(r, w); g2 = 1.1547005 * k * np.cross(w, p)
        np.add.at(g, F[s.t, 1], g1); np.add.at(g, F[s.t, 2], g2); np.add.at(g, F[s.t, 0], -g1 - g2)
        u, v = L.T; e = X[v] - X[u]; dw = A[s.ia] - A[s.ib]; y = (dw * e).sum(1); f += .5 * W * y @ y; k = (W * y)[:, None]
        np.add.at(h, s.ia, k * e); np.add.at(h, s.ib, -k * e); np.add.at(g, v, k * dw); np.add.at(g, u, -k * dw)
        o = np.maximum(0, (A * A).sum(1) - 1); f += .5 * W * o @ o; h += 2 * W * o[:, None] * A
        s.parts = f0, f - f0; return f, np.r_[g.ravel(), h.ravel()]


def free(k, seed, seconds, how, whole=False):
    t1 = time.time(); D = Disk(k); E, F = np.array(D.E), np.array(D.F); ring = np.array(D.ring); inn = np.nonzero(ring < k)[0]; n = D.n; best = None; res = Counter(); i = 0
    if how == "r7": R = load("data/vertex_r7.npy"); cs = np.nonzero(R[6] <= 7 - k)[0]
    while time.time() < t1 + seconds:
        rng = np.random.default_rng([seed, i]); i += 1
        if how == "r7":
            ids, F, E = patch(R[0], R[2], R[4], R[5], rng.choice(cs), k); X = R[0][ids] + rng.normal(size=(n, 3)) * rng.uniform(0, .1)
            c = np.bincount(F.ravel(), minlength=n); inn = np.nonzero(c == 7)[0]
        elif how == "flat": X = np.c_[flat_start(D) * k * rng.uniform(.6, 1), rng.normal(size=n) * rng.uniform(.1, .6)]
        else: X = rng.normal(size=(n, 3)) * rng.uniform(.3, 1) + np.c_[flat_start(D) * k, np.zeros(n)] * rng.uniform(0, 1)
        S = Loss(E, F, inn, n, whole); N = normals(X, F); W0 = np.zeros((n, 3)); [np.add.at(W0, F[:, j], N) for j in range(3)]; W0 /= np.linalg.norm(W0, axis=1)[:, None]
        x = np.r_[X.ravel(), W0.ravel()] if whole else np.r_[X.ravel(), W0[S.L[:, 0]].ravel(), W0[S.L[:, 1]].ravel()]
        for t0, W in ((.1, .1), (.05, .3), (.03, 1.)):
            r = minimize(S, x, (t0, W), jac=True, method="L-BFGS-B", options=dict(maxiter=6000, maxfun=8000, maxcor=20, ftol=1e-15, gtol=1e-10)); x = r.x
            if time.time() > t1 + seconds + 15: break
        try: Z = newton_polish(x[:3 * n].reshape(n, 3), E)
        except Exception: res["polish failed"] += 1; continue
        l = abs(np.linalg.norm(Z[E[:, 0]] - Z[E[:, 1]], axis=1) - 1).max()
        if not l < 1e-9: res["edges not unit"] += 1; continue
        p = (int(not margin(Z, E, F) > 1e-7), 0) if whole else patterns(Z, F, E, inn); c = check(Z, E, F, .05); cr = c["crossings"]; res["no pattern" if sum(p) == 0 else "pattern"] += 1; res["no pattern, no crossing"] += sum(p) == 0 and c["embedded"]
        key = (sum(p), cr)
        if best is None or key < best[0]: best = key, p, r.fun, S.parts; np.savez(f"runs/dodge_{"stack" if whole else "free"}_k{k}_{how}_s{seed}.npz", X=Z, E=E, F=F, inn=inn)
    print(f"{"stack" if whole else "free"} k {k} {how} seed {seed}: tries {i} {dict(res)} best (lone, edge) {best and best[1]} crossings {best and best[0][1]} loss {best and best[2]:.3g} t {time.time() - t1:.0f}", flush=True)


def relabel(D, F, c, u):
    """vertex of the big surface for each vertex of the disk D, centre at c, first neighbour u"""
    nxt = {(f[i], f[(i + 1) % 3]): f[(i + 2) % 3] for f in F.tolist() for i in range(3)}
    G = np.array(D.F).tolist(); own = {(f[i], f[(i + 1) % 3]): f[(i + 2) % 3] for f in G for i in range(3)}
    m = {0: c, 1: u}; todo = [(0, 1), (1, 0)]; seen = set()
    while todo:
        a, b = todo.pop()
        if (a, b) not in own or (a, b) in seen: continue
        x = own[a, b]; y = nxt[m[a], m[b]]; assert m.get(x, y) == y
        m[x] = y; seen |= {(a, b), (b, x), (x, a)}; todo += [(b, a), (x, b), (a, x)]
    return np.array([m[i] for i in range(D.n)])


def safe(k, seed, seconds):
    """springs + pattern terms + contact barrier, Gauss-Newton, every step crossing-free"""
    import ipctk; from barrier import Solver
    ipctk.set_num_threads(1); ipctk.set_logger_level(ipctk.LoggerLevel.error); t1 = time.time(); rng = np.random.default_rng(seed)
    B, _, FB, _, _, nb, ring, _ = load("data/vertex_r7.npy"); D = Disk(k); E, F, n = np.array(D.E), np.array(D.F), D.n; N3 = 3 * n; c3 = np.arange(3)
    cs = np.nonzero(ring <= 7 - k)[0]; c = 0 if seed == 0 else rng.choice(cs); X = np.asfortranarray(B[relabel(D, FB, c, rng.choice(sorted(nb[c])))])
    N = normals(X, F); A = np.zeros((n, 3)); [np.add.at(A, F[:, j], N) for j in range(3)]; A *= .7 / np.linalg.norm(A, axis=1)[:, None]
    q, t = F.ravel(), np.repeat(np.arange(len(F)), 3); I = lambda v: 3 * np.asarray(v)[:, None] + c3
    def resid(X, A, t0, W, jac):
        w = W ** .5; d = X[E[:, 0]] - X[E[:, 1]]; a = X[F[t, 0]]; p, r = X[F[t, 1]] - a, X[F[t, 2]] - a; cr = np.cross(p, r) * 1.1547005; b = A[q]
        z = t0 - (cr * b).sum(1); on = z > 0; dw = A[E[:, 0]] - A[E[:, 1]]; o = (A * A).sum(1) - 1; oo = o > 0; R = np.r_[(d * d).sum(1) - 1, w * np.maximum(0, z), w * (dw * d).sum(1), w * np.maximum(0, o)]
        if not jac: return R
        m, h = len(E), len(q); J = np.zeros((len(R), 2 * N3)); i = np.arange(m)[:, None]
        J[i, I(E[:, 0])] = 2 * d; J[i, I(E[:, 1])] = -2 * d; g1 = -1.1547005 * w * np.cross(r, b) * on[:, None]; g2 = -1.1547005 * w * np.cross(b, p) * on[:, None]; j = m + np.arange(h)[:, None]
        J[j, I(F[t, 1])] = g1; J[j, I(F[t, 2])] = g2; J[j, I(F[t, 0])] = -g1 - g2; J[j, N3 + I(q)] = -w * cr * on[:, None]
        i = i + m + h; J[i, I(E[:, 0])] = w * dw; J[i, I(E[:, 1])] = -w * dw; J[i, N3 + I(E[:, 0])] = w * d; J[i, N3 + I(E[:, 1])] = -w * d
        i = 2 * m + h + np.arange(n)[:, None]; J[i, N3 + I(np.arange(n))] = 2 * w * A * oo[:, None]; return R, J
    for dhat in (.05, .02, .01, .005):
        V = Solver(D, dhat, .01 / dhat ** 4); BP = ipctk.BarrierPotential(V.dhat, V.kappa); W, t0, lam, hist = 1., .03, 1e-3, []
        en = lambda X, A: .5 * (resid(X, A, t0, W, False) ** 2).sum() + BP(V.coll(X), V.mesh, X)
        e0 = en(X, A)
        for it in range(4000):
            R, J = resid(X, A, t0, W, True); cs_ = V.coll(X); g = J.T @ R; H = J.T @ J; g[:N3] += BP.gradient(cs_, V.mesh, X); H[:N3, :N3] += BP.hessian(cs_, V.mesh, X, ipctk.PSDProjectionMethod.CLAMP).toarray()
            b = np.r_[np.repeat(V.safe_radius(X), 3), np.full(N3, .3)]; HB = b[:, None] * H * b; gb = b * g
            for _ in range(12):
                HB[np.diag_indices(2 * N3)] += lam; y = -np.linalg.solve(HB, gb); HB[np.diag_indices(2 * N3)] -= lam; s = np.linalg.norm(y.reshape(-1, 3), axis=1).max()
                if s <= 3: break
                lam *= max(2, s / 2)
            if s < 1: lam = max(lam / 4, 1e-9)
            dx = (b * y).reshape(-1, 3); sl = g @ dx.ravel(); a = min(1, 1 / s)
            while a > 1e-7:
                Y, C = np.asfortranarray(X + a * dx[:n]), A + a * dx[n:]; e1 = en(Y, C)
                if e1 <= e0 + 1e-4 * a * sl: break
                a /= 2
            else: break
            X, A, e0 = Y, C, e1; hist.append(e0)
            if e0 < 1e-13 or time.time() > t1 + seconds or len(hist) > 60 and hist[-61] - e0 < 1e-3 * e0: break
        loss = .5 * (resid(X, A, t0, W, False) ** 2).sum()
        if loss < 1e-11 or time.time() > t1 + seconds: break
    Z = newton_polish(X, E); ck = check(Z, E, F, .05); m = margin(Z, E, F) if ck["embedded"] else float("nan"); ok = m > 1e-7
    print(f"safe k {k} seed {seed} centre ring {ring[c]} range {dhat} it {it} loss {loss:.3g} (springs {.5 * (resid(X, A, t0, W, False)[:len(E)] ** 2).sum():.3g}) embedded {ck['embedded']} margin {m:.3g} lone/edge patterns {patterns(Z, F, E, np.nonzero(np.array(D.ring) < k)[0]) if ck['embedded'] else None} STACKABLE={ok} t {time.time() - t1:.0f}", flush=True)
    np.savez(f"runs/dodge_safe_k{k}_s{seed}{'_yes' if ok else ''}.npz", X=Z if ok else X, A=A, E=E, F=F)


def periodic():
    g = (1 + 5 ** .5) / 2; V = np.array([v for a in (-1, 1) for b in (-g, g) for v in ((0, a, b), (a, b, 0), (b, 0, a))]) / 2; pts = [v for v in V]; T = []
    d = np.linalg.norm(V[:, None] - V[None], axis=2); nn = abs(d - 1) < 1e-9
    f = [(i, j, k) for i in range(12) for j in range(i) for k in range(j) if nn[i, j] and nn[j, k] and nn[i, k]]
    C = np.array([V[list(t)].mean(0) for t in f]); q = [i for i in range(20) if np.ptp(abs(C[i])) < 1e-9 and np.prod(np.sign(C[i])) > 0]
    def ico(c, s, skip):       # icosahedron s*V + c
        for i, t in enumerate(f):
            if i not in skip: P = c + s * V[list(t)]; T.append(P if np.linalg.det(P - c) > 0 else P[::-1])
    ico(np.zeros(3), 1, q)
    for i in q:
        n = C[i] / np.linalg.norm(C[i]); c = C[i] + n * (2 / 3) ** .5 / 2; A = V[list(f[i])]; B = 2 * c - A       # octahedron = A and its image through c
        ico(2 * c, -1, q)
        for a in range(3):
            for b in range(3):
                if a != b:
                    o = 3 - a - b
                    for P in ([A[a], A[b], B[o]],) if a < b else ([B[a], B[b], A[o]],): P = np.array(P); T.append(P if np.linalg.det(P - c) > 0 else P[::-1])
    P = np.vstack(T); X, F = np.unique(P.round(7), axis=0, return_inverse=True); F = F.reshape(-1, 3); X = np.array([P[F.ravel() == i].mean(0) for i in range(len(X))])
    E, c = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), 1), axis=0, return_counts=True); deg = np.bincount(F.ravel()); N = normals(X, F)
    print("edge lengths", np.ptp(np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1)), "triangles per edge", Counter(c.tolist()), "per vertex", Counter(deg.tolist()))
    core = [i for i in range(len(X)) if np.linalg.norm(X[i]) < 1 and deg[i] == 7]; print("core vertices", len(core), "one-sided margins", {round(inner(N[(F == v).any(1)])[1], 4) for v in core})
    full = np.nonzero(deg == 7)[0]; kinds = Counter()
    for a, b in E:
        if a in core and b in full: e = X[b] - X[a]; kinds[(sign(N[(F == a).any(1)], e), -sign(N[(F == b).any(1)], e))] += 1
    print("edge end states (+1 forced inwards)", dict(kinds))


if __name__ == "__main__":
    if sys.argv[1] == "periodic": periodic()
    elif sys.argv[1] == "safe": safe(int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]))
    else: free(int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5] if len(sys.argv) > 5 else "flat", sys.argv[1] == "stack")
