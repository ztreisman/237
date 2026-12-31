"""Two sheets running side by side: where does the force of the fold angles flow, and how fast does the gap grow?  (../theory/parity_lemma.md, section 16)
A pair is a patch of unit triangles with a motion w that keeps all edge lengths to first order, points to one side of every triangle, and around which
every inner star turns once. It is described without coordinates by r_v = |w_v| and one number per edge, m_vu = w_v.(u - v) = -m_uv:
at a corner with edges 1, 2 put c_i = m_i / r and nu = sqrt(1 - (4/3)(c1^2 + c2^2 - c1 c2)), the cosine between w and the normal. The corner takes the angle
beta = atan2(sqrt(3)/2 nu, 1/2 - c1 c2) around w, and its triangle makes the angle gamma_1 = atan2(nu, (2 c2 - c1)/sqrt 3) with w at edge 1.
Equations: the betas at an inner vertex add up to 2 pi; the two gammas at an inner edge have the same sum (the dihedral angle) at both ends.
The flow along the edge from v to u is (1/2) theta m_vu, theta the fold angle; a vertex absorbs what flows in (proved for every star, up to gifts between
the corners of a triangle: absorb.py).
  python side_by_side.py flow SHAPE J SECONDS SEED      largest flow from layer J to layer J + 1, outwards, per |w| on layer J
  python side_by_side.py layer SHAPE J SECONDS SEED     largest sum of the flows out of the vertices of layer J, per |w| on layer J
  python side_by_side.py total SHAPE K J SECONDS SEED   smallest total of |w| on layer K, per |w| on layer J
SHAPE: disk (rings around a vertex), triangle (rings around a triangle, with a threefold rotation), or the numbers of outward edges along layer 0 of a pattern
that repeats up to a screw motion: 4 (outside a ring), 23 (outside a straight line), 44 (4, repeating after two vertices), ...; layer 0 has only its outer triangles.
nu >= NU everywhere (environment, default 0.02), |w| changes by at most exp(8) along an edge. Searches are random, so the values are one-sided estimates.
Solutions are kept in runs/pairs and improved by disturbing the best ones. Needs casadi."""
import glob, os, sys, time
import numpy as np
from tiling import Disk

H, R3, NU, STEP = .75 ** .5, 3 ** .5, float(os.environ.get("NU", .02)), 8.

def threefold(K):
    """the disk around a triangle up to its rotation: a triangle is a triple (vertex, power of the rotation)"""
    D = Disk(K, "face"); nb = {}
    for f in D.F.tolist():
        for i in range(3): nb.setdefault(f[i], {})[f[(i + 1) % 3]] = f[(i + 2) % 3]
    rot, todo, seen = {0: 1, 1: 2}, [(0, 1), (1, 0)], set()
    while todo:
        a, b = todo.pop()
        if (a, b) in seen: continue
        seen.add((a, b)); c = nb[a].get(b)
        if c is not None: rot[c] = nb[rot[a]][rot[b]]; todo += [(a, c), (c, a), (b, c), (c, b), (b, a)]
    rep, at, T = [], {}, set()
    for v in range(D.n):
        if v in at: continue
        rep.append(v); x = v
        for i in range(3): at[x] = (len(rep) - 1, i); x = rot[x]
    for f in D.F.tolist(): a = [at[v] for v in f]; T.add(min(tuple((v, (k - a[i][1] + 1) % 3 - 1) for v, k in a[i:] + a[:i]) for i in range(3)))
    return len(rep), sorted(T), np.array(D.ring)[rep], 3
def layers(outs, K):
    """K layers outside a periodic path with these numbers of outward edges: a triangle is a triple (vertex, number of the period)"""
    n = len(outs); ring, T, cur, out = [0] * n, [], list(range(n)), list(outs)
    for j in range(K):
        start, kids, more, p = [], [], [], len(cur)
        for i in range(p): start.append(len(kids)); kids += [n + len(kids) + a for a in range(out[i] - 1)]; more += [3] + [4] * (out[i] - 2)
        for i in range(p):
            c = [(kids[(start[i] + a) % len(kids)], (start[i] + a) // len(kids)) for a in range(out[i])]                # the first is shared with the vertex before, the last with the next
            T += [((cur[i], 0), c[a + 1], c[a]) for a in range(out[i] - 1)] + [((cur[i], 0), (cur[(i + 1) % p], (i + 1) // p), c[-1])]
        n += len(kids); ring += [j + 1] * len(kids); cur, out = kids, more
    return n, [min(tuple((v, k - t[i][1]) for v, k in t[i:] + t[:i]) for i in range(3)) for t in T], np.array(ring), 0

class Pairs:
    def __init__(s, name, K):
        if name == "disk": D = Disk(K); s.n, s.faces, s.ring, s.mod = D.n, [tuple((v, 0) for v in f) for f in D.F.tolist()], np.array(D.ring), 0
        else: s.n, s.faces, s.ring, s.mod = threefold(K) if name == "triangle" else layers([int(c) for c in name], K)
        s.name, s.K, s.number, C, s.ends = name, K, {}, [], {}
        for f in s.faces:
            for i in range(1 if f[0][0] == f[1][0] == f[2][0] else 3): (v, k), (b, kb), (c, kc) = f[i:] + f[:i]; C.append((v, *s.edge(v, b, kb - k), b, *s.edge(v, c, kc - k), c))
        s.C = np.array(C); s.E = list(s.number); s.m = len(s.E)                                                          # corner: v, edge, sign, b, edge, sign, c
        for j, (v, e1, s1, b, e2, s2, c) in enumerate(C): s.ends.setdefault((e1, s1), []).append((j, 0)); s.ends.setdefault((e2, s2), []).append((j, 1))
        s.inner = [e for e in range(s.m) if len(s.ends.get((e, 1), ())) == len(s.ends.get((e, -1), ())) == 2]; full = lambda c: len(c) == 7 and set(map(tuple, c[:, 1:3].tolist())) == set(map(tuple, c[:, 4:6].tolist()))
        s.full = [v for v in range(s.n) if full(s.C[s.C[:, 0] == v])]
    def red(s, k): return (k + 1) % 3 - 1 if s.mod else k
    def edge(s, a, b, k): x, y = (a, b, s.red(k)), (b, a, s.red(-k)); return s.number.setdefault(min(x, y), len(s.number)), 1 if x <= y else -1
    def cosines(s, x, L): C = s.C; return C[:, 2] * x[C[:, 1]] * np.exp((L[C[:, 3]] - L[C[:, 0]]) / 2), C[:, 5] * x[C[:, 4]] * np.exp((L[C[:, 6]] - L[C[:, 0]]) / 2)
    def nu2(s, x, L): p, q = s.cosines(x, L); return 1 - 4 / 3 * (p * p + q * q - p * q)
    def solver(s, per, goal, seconds):
        """unknowns x (per edge, m = +-x sqrt(r_v r_u)), L = log r, nu (per corner), t; sum of per[v] r_v is 1. goal None: any solution; an array: smallest sum of goal[v] r_v;
        a list of (weight, edge, sign): largest sum of weight times the flow along the edge, seen from the end with this sign"""
        import casadi as ca
        x, L, N, t = ca.SX.sym("x", s.m), ca.SX.sym("L", s.n), ca.SX.sym("N", len(s.C)), ca.SX.sym("t"); g, lo, hi, be, ga = [], [], [], [], []
        def add(e, l, u): g.append(e); lo.append(l); hi.append(u)
        for j, (v, e1, s1, b, e2, s2, c) in enumerate(s.C.tolist()): p = s1 * x[e1] * ca.exp((L[b] - L[v]) / 2); q = s2 * x[e2] * ca.exp((L[c] - L[v]) / 2); add(N[j] ** 2 - 1 + 4 / 3 * (p * p + q * q - p * q), 0, 0); be.append(ca.atan2(H * N[j], .5 - p * q)); ga.append((ca.atan2(N[j], (2 * q - p) / R3), ca.atan2(N[j], (2 * p - q) / R3)))
        gammas = lambda e, sg: sum(ga[j][i] for j, i in s.ends[e, sg])
        for v in s.full: add(sum(be[j] for j in np.nonzero(s.C[:, 0] == v)[0]) - 2 * np.pi, 0, 0)
        for e in s.inner: add(gammas(e, 1) - gammas(e, -1), 0, 0)
        for a, b in sorted({(a, b) for a, b, _ in s.E if a != b}): add(L[a] - L[b], -STEP, STEP)
        lb = np.r_[np.full(s.m, -np.inf), np.full(s.n, -80.), np.full(len(s.C), NU), -80.]; ub = np.r_[np.full(s.m, np.inf), np.full(s.n, 80.), np.ones(len(s.C)), 80.]; total = lambda c: sum(float(c[v]) * ca.exp(L[int(v)]) for v in np.nonzero(c)[0])
        if goal is None: f = 1e-2 * ca.dot(x, x) + 1e-4 * ca.dot(L, L); lb[s.m] = ub[s.m] = lb[-1] = ub[-1] = 0
        else: add(total(per) - 1, 0, 0)
        if isinstance(goal, np.ndarray): add(t - ca.log(total(goal)), 0, ca.inf); f = t
        if isinstance(goal, list): f = -sum(w * .5 * (np.pi - gammas(e, sg)) * sg * x[e] * ca.exp((L[s.E[e][0]] + L[s.E[e][1]]) / 2) for w, e, sg in goal); lb[-1] = ub[-1] = 0
        S = ca.nlpsol("S", "ipopt", dict(x=ca.veccat(x, L, N, t), f=f, g=ca.vertcat(*g)), {"ipopt.print_level": 0, "print_time": 0, "ipopt.sb": "yes", "ipopt.max_iter": 1500, "ipopt.tol": 1e-4 if goal is None else 1e-7, "ipopt.max_cpu_time": seconds, "ipopt.mu_strategy": "adaptive"})
        def run(z0): r = S(x0=z0, lbx=lb, ubx=ub, lbg=lo, ubg=hi); return np.array(r["x"]).ravel(), float(r["f"]), S.stats()["success"]
        return run
    def pack(s, x, L, per=None, goal=None):
        for _ in range(200):
            if (s.nu2(x, L) > .04 * NU).all(): break
            x = x * .95
        if per is not None: L = L - np.log(per @ np.exp(L))
        return np.r_[x, L, np.sqrt(s.nu2(x, L)), np.log(goal @ np.exp(L)) + .1 if isinstance(goal, np.ndarray) else 0]
    def rebuild(s, z, reach=1):
        """coordinates and motion from the unknowns, up to this many periods away, and all conditions checked on them: largest error, least w.n / |w|, largest error of a turning number"""
        x, L = z[:s.m], z[s.m:s.m + s.n]; p, q = s.cosines(x, L); nu = np.sqrt(np.maximum(s.nu2(x, L), 0)); g = np.arctan2(nu, (2 * q - p) / R3), np.arctan2(nu, (2 * p - q) / R3); third = {}
        for f in s.faces:
            for i in range(3): (a, ka), (b, kb), (c, kc) = f[i:] + f[:i]; third[a, b, s.red(kb - ka)] = (c, kc - ka)
        dih = lambda a, b, k: sum(g[i][j] for j, i in s.ends[s.edge(a, b, k)]); f = s.faces[0]; X = dict(zip(f, np.array([[0, 0, 0], [1, 0, 0], [.5, H, 0]]))); todo, done, err = [f], {frozenset(f)}, 0.
        while todo:
            t = todo.pop(0)
            for i in range(3):
                a, b, c = t[i:] + t[:i]; k = s.red(b[1] - a[1]); d = third.get((b[0], a[0], s.red(-k)))
                if d is None or len(s.ends[s.edge(a[0], b[0], k)]) < 2: continue
                d = (d[0], s.red(b[1] + d[1])); u = (b, a, d)
                if frozenset(u) in done or abs(d[1]) > reach: continue
                mid, th = (X[a] + X[b]) / 2, dih(a[0], b[0], k); Y = mid + np.cos(th) * (X[c] - mid) + np.sin(th) * np.cross(X[b] - X[a], X[c] - X[a]); done.add(frozenset(u)); todo.append(u); err = max(err, np.abs(X.setdefault(d, Y) - Y).max())
        W, turn, low = {}, {}, 9.; corner = {(v, e1, s1): j for j, (v, e1, s1, *_) in enumerate(s.C.tolist())}
        for u in {min((t[i:] + t[:i] for i in range(3))) for t in map(lambda h: s.oriented(h, third), done)}:
            for i in range(3):
                v, b, c = u[i:] + u[:i]; j = corner[(v[0], *s.edge(v[0], b[0], b[1] - v[1]))]; e, h = X[b] - X[v], X[c] - X[v]; w = nu[j] * np.cross(e, h) / H + (4 * p[j] - 2 * q[j]) / 3 * e + (4 * q[j] - 2 * p[j]) / 3 * h
                o = W.setdefault(v, w); err = max(err, np.abs(o - w).max(), abs(e @ e - 1)); low = min(low, o @ np.cross(e, h) / H); turn.setdefault(v, []).append(np.arctan2(o @ np.cross(e, h), e @ h - (e @ o) * (h @ o)))
        for a in W:
            for b in W:
                if (a[0], b[0], s.red(b[1] - a[1])) in s.number: err = max(err, abs((np.exp(L[a[0]]) * W[a] - np.exp(L[b[0]]) * W[b]) @ (X[a] - X[b])) / (np.exp(L[a[0]]) + np.exp(L[b[0]])))
        return X, W, err, low, max(abs(sum(turn[v]) / 2 / np.pi - 1) for v in turn if v[0] in s.full and len(turn[v]) == 7)
    def oriented(s, h, third): a, b, c = h; return (a, b, c) if third.get((a[0], b[0], s.red(b[1] - a[1])), (None, 0))[0] == c[0] and s.red(third[a[0], b[0], s.red(b[1] - a[1])][1] + a[1]) == s.red(c[1]) else (a, c, b)

def search(P, per, goal, tag, seconds, seed, show):
    """best value found of a goal of Pairs.solver; flows are maximised, totals minimised"""
    up = isinstance(goal, list); rng = np.random.default_rng(seed); first, best_of = P.solver(None, None, max(3., seconds / 5)), P.solver(per, goal, max(5., seconds / 2)); os.makedirs("runs/pairs", exist_ok=True); tag = f"runs/pairs/{tag}_nu{NU:g}"; val = lambda g: float(g.split("_f")[-1][:-4]); t0 = time.time(); res = []
    print(f"{P.n} vertices, layers {np.bincount(P.ring).tolist()}, {P.m + P.n} unknowns, {len(P.full) + len(P.inner)} equations, nu >= {NU:g}", flush=True)
    while time.time() < t0 + seconds:
        pool = sorted(glob.glob(tag + "_*.npz"), key=val)
        if pool and rng.random() < .6:                            # disturb one of the best solutions
            z = np.load(pool[int(len(pool) * rng.random() ** 3)])["z"]; a = 10 ** rng.uniform(-1.5, .3); x = z[:P.m] + a * rng.normal(size=P.m) * (rng.random(P.m) < rng.choice([.1, .3, 1.])); L = z[P.m:P.m + P.n] + a * rng.normal(size=P.n) * (rng.random(P.n) < .3)
        else:
            z, _, ok = first(P.pack(rng.normal(size=P.m) * .5, rng.uniform(-1.5, 1) * P.ring + rng.normal(size=P.n) * rng.choice([.3, 1.]))); x, L = z[:P.m], z[P.m:P.m + P.n]
            if not ok: continue
        z, f, ok = best_of(P.pack(x, L, per, goal))
        if not ok: continue
        r = np.exp(z[P.m:P.m + P.n]); v = -f if up else np.exp(f)
        if not res or f < min(res) - 1e-5: print(f"  {show} {v:.4f}, |w| by layer {[round(float(r[P.ring == j].sum() / (per > 0).sum()), 4) for j in range(P.K + 1)]}, {time.time() - t0:.0f} s", flush=True)
        res.append(f)
        if all(abs(val(g) - f) > 1e-4 for g in pool) and (len(pool) < 40 or f < val(pool[-1])): np.savez(f"{tag}_s{seed}_{len(res)}_f{f:.5f}.npz", z=z)
        for g in pool[40:]: os.path.exists(g) and os.remove(g)
    val2 = [-f if up else np.exp(f) for f in sorted(res)[:6]]; print(f"{tag[11:]}: {len(res)} solutions, best {np.round(val2, 4).tolist()}")
    if res: _, _, err, low, turn = P.rebuild(np.load(min(glob.glob(tag + "_*.npz"), key=val))["z"]); print(f"rebuilt with coordinates: largest error {err:.1e}, least normal component {low:.4f}, turning numbers differ from 1 by {turn:.1e}")
if __name__ == "__main__":
    what, *arg = sys.argv[1:]; sec, seed = float(arg[-2]), int(arg[-1])
    if what == "flow":
        J = int(arg[1]); P = Pairs(arg[0], J + 1); goal = [(1., e, 1 if P.ring[a] == J else -1) for e, (a, b, _) in enumerate(P.E) if {P.ring[a], P.ring[b]} == {J, J + 1}]
        per = (P.ring == J) * 1.; k = per.sum(); search(P, per / k, [(w / k, e, sg) for w, e, sg in goal], f"flow_{arg[0]}_{J}", sec, seed, f"flow {J} -> {J + 1}")
    if what == "layer":
        J = int(arg[1]); P = Pairs(arg[0], J + 1); per = (P.ring == J) * 1.; per /= per.sum(); search(P, per, [(per[v], e, sg) for (e, sg), c in P.ends.items() for v in {P.C[c[0][0], 0]} if per[v]], f"layer_{arg[0]}_{J}", sec, seed, "flow out")
    if what == "total": K, J = int(arg[1]), int(arg[2]); P = Pairs(arg[0], K); per = (P.ring == J) * 1.; search(P, per / per.sum(), (P.ring == K) / per.sum(), f"total_{arg[0]}_{K}_{J}", sec, seed, f"total on layer {K}")
