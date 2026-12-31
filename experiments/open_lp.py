"""Widen the smallest gap of an exact embedding by linear programs: in every step each vertex moves at most `r`, the edges keep their length to
first order and the smallest linearised gap is maximised; Newton steps then restore exact edges. A step counts only if the sheet has no crossing
and its gap grew. Meant for sheets almost flat on the lattice, where the contact solver is slow.   python open_lp.py IN.npy OUT.npy SECONDS [GOAL]"""
import sys, time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, eye, hstack, vstack
from barrier import newton_polish
from check import check, near_pairs, crosses
from tiling import Disk

dot = lambda a, b: np.einsum("ij,ij->i", a, b)

def closest(p, a, b, c):
    """barycentric weights of the point of triangle abc closest to p"""
    n = np.cross(b - a, c - a); nn = dot(n, n); w = np.c_[dot(np.cross(c - b, p - b), n), dot(np.cross(a - c, p - c), n), dot(np.cross(b - a, p - a), n)] / nn[:, None]
    out, best = w.copy(), np.where((w >= 0).all(1), 0, np.inf); V = (a, b, c)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        u = V[j] - V[i]; t = np.clip(dot(p - V[i], u) / dot(u, u), 0, 1); d = np.linalg.norm(p - V[i] - t[:, None] * u, axis=1); k = d < best; best = np.where(k, d, best)
        q = np.zeros_like(w); q[:, i], q[:, j] = 1 - t, t; out[k] = q[k]
    return out

def contacts(X, E, F, cut):
    """rows (four vertices, four weights) whose weighted sum of positions is the shortest vector between two near features"""
    ix, wt = [], []
    el, eh, fl, fh = X[E].min(1), X[E].max(1), X[F].min(1), X[F].max(1)
    for i, j in near_pairs(X, X, fl, fh, cut):
        k = ~(F[j] == i[:, None]).any(1); i, j = i[k], j[k]; b = closest(X[i], *(X[F[j, m]] for m in range(3))); ix.append(np.c_[i, F[j]]); wt.append(np.c_[np.ones(len(i)), -b])
    for i, j in near_pairs(X, X, el, eh, cut):                      # a vertex beside an edge
        k = ~(E[j] == i[:, None]).any(1); i, j = i[k], j[k]; a, b = X[E[j, 0]], X[E[j, 1]]; t = np.clip(dot(X[i] - a, b - a) / dot(b - a, b - a), 0, 1); ix.append(np.c_[i, E[j], E[j, 0]]); wt.append(np.c_[np.ones(len(i)), t - 1, -t, np.zeros(len(i))])
    for i, j in near_pairs(el, eh, el, eh, cut):
        k = (i < j) & ~(E[i][:, :, None] == E[j][:, None, :]).any((1, 2)); i, j = i[k], j[k]; a, b, c, d = X[E[i, 0]], X[E[i, 1]], X[E[j, 0]], X[E[j, 1]]; u, v, w = b - a, d - c, a - c
        A, B, C, G, H = dot(u, u), dot(u, v), dot(v, v), dot(u, w), dot(v, w); den = A * C - B * B; ok = den > 1e-12; q = np.where(ok, den, 1); s, t = (B * H - C * G) / q, (A * H - B * G) / q
        ok &= (s > 0) & (s < 1) & (t > 0) & (t < 1); i, j, s, t = i[ok], j[ok], s[ok], t[ok]; ix.append(np.c_[E[i], E[j]]); wt.append(np.c_[1 - s, s, t - 1, -t])
    ix, wt = np.vstack(ix), np.vstack(wt); v = np.einsum("ij,ijk->ik", wt, X[ix]); d = np.linalg.norm(v, axis=1); k = d < cut
    return ix[k], wt[k], v[k] / d[k][:, None], d[k]

def widen(X, E, F, r, g0, calm=False):
    """calm: among the moves that reach 80% of the best gap, the one with the smallest total move"""
    n = len(X); ix, wt, nm, d = contacts(X, E, F, g0 + 4 * r); m = len(ix); row = np.repeat(np.arange(m), 12)
    A = coo_matrix((np.r_[-(wt[:, :, None] * nm[:, None, :]).ravel(), np.ones(m)], (np.r_[row, np.arange(m)], np.r_[(3 * ix[:, :, None] + np.arange(3)).ravel(), np.full(m, 3 * n)])), (m, 3 * n + 1)).tocsr()
    D = X[E[:, 0]] - X[E[:, 1]]; e = np.repeat(np.arange(len(E)), 3); c3 = np.arange(3)
    B = csr_matrix((np.r_[D.ravel(), -D.ravel()], (np.r_[e, e], np.r_[(3 * E[:, :1] + c3).ravel(), (3 * E[:, 1:] + c3).ravel()])), (len(E), 3 * n + 1))
    s = linprog(np.r_[np.zeros(3 * n), -1], A, d, B, np.zeros(len(E)), [(-r, r)] * (3 * n) + [(None, None)], method="highs")
    if s.status: return None, 0, m
    if calm:
        I = eye(3 * n); w = g + .8 * (-s.fun - g) if (g := d.min()) < -s.fun else -s.fun
        q = linprog(np.r_[np.zeros(3 * n), np.ones(3 * n)], vstack([hstack([A[:, :-1], csr_matrix((m, 3 * n))]), hstack([I, -I]), hstack([-I, -I])]), np.r_[d - w, np.zeros(6 * n)], hstack([B[:, :-1], csr_matrix((len(E), 3 * n))]), np.zeros(len(E)), [(-r, r)] * (3 * n) + [(0, r)] * (3 * n), method="highs")
        if q.status == 0: return q.x[:3 * n].reshape(n, 3), w, m
    return s.x[:-1].reshape(n, 3), -s.fun, m

def open_up(X, E, F, seconds, goal, log=print, save=None, calm=False, big=np.inf):
    """list of ever wider embeddings, the first one X; no vertex moves more than `big` per step and direction"""
    t0 = time.time(); g = check(X, E, F, .6)["gap"]; out = [(X, g)]; r = min(big, max(g, 1e-9) ** .5)
    while time.time() - t0 < seconds and g < goal and r > g / 8:
        dX, want, m = widen(X, E, F, r, g, calm); ok = False
        if dX is not None:
            for a in (1., .5, .25):
                Z = newton_polish(X + a * dX, E); c = check(Z, E, F, max(.05, 2 * g))
                if c["embedded"] and c["edge_err"] < 1e-9 and c["gap"] > 1.02 * g: ok = True; break
        log(f"step {r:.2g} contacts {m} planned {want:.3g} got {c['gap'] if ok else 0:.3g} at {a if ok else 0} t {time.time() - t0:.0f}")
        if ok:
            X, g = Z, c["gap"]; out.append((X, g)); r = min(big, r * (1.6 if a == 1 else .8 if a == .5 else .4))
            if save: save(X)
        else: r /= 6
    return out

if __name__ == "__main__":
    X = np.load(sys.argv[1]); D = Disk(next(r for r in range(1, 9) if Disk(r).n == len(X))); X = X - X.mean(0)
    open_up(X, np.array(D.E), np.array(D.F), float(sys.argv[3]), float(sys.argv[4]) if len(sys.argv) > 4 else .02, lambda s: print(s, flush=True), lambda X: np.save(sys.argv[2], X))
