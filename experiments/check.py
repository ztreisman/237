"""Shared embedding checker. A disk is embedded iff no edge crosses a face it shares no
vertex with, and every non-incident vertex/face and edge/edge pair has positive distance.
Unlike has_collision in python/, this includes faces sharing a vertex or an edge.
Floating point: `gap` far above rounding error is strong evidence, not a certificate."""
import numpy as np


def _dot(a, b): return np.einsum("ij,ij->i", a, b)


def point_triangle(p, a, b, c):
    """distance from points to triangles (vectorised: plane projection if inside, else edges)"""
    n = np.cross(b - a, c - a); nn = _dot(n, n)
    ok = nn > 1e-24; nn = np.where(ok, nn, 1)
    in_ = ok.copy()
    for x, y in ((a, b), (b, c), (c, a)):
        in_ &= _dot(np.cross(y - x, p - x), n) >= 0
    d = np.minimum(np.minimum(point_segment(p, a, b), point_segment(p, b, c)), point_segment(p, c, a))
    return np.where(in_, np.abs(_dot(p - a, n)) / np.sqrt(nn), d)


def point_segment(p, a, b):
    u = b - a; t = np.clip(_dot(p - a, u) / np.maximum(_dot(u, u), 1e-300), 0, 1)
    return np.linalg.norm(p - a - t[:, None] * u, axis=1)


def segment_segment(a, b, c, d):
    out = np.minimum.reduce([point_segment(a, c, d), point_segment(b, c, d), point_segment(c, a, b), point_segment(d, a, b)])
    u, v, w = b - a, d - c, a - c
    A, B, C, D, E = _dot(u, u), _dot(u, v), _dot(v, v), _dot(u, w), _dot(v, w)
    den = A * C - B * B; ok = den > 1e-14; q = np.where(ok, den, 1)
    s, t = (B * E - C * D) / q, (A * E - B * D) / q
    ok &= (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    return np.where(ok, np.linalg.norm(w + s[:, None] * u - t[:, None] * v, axis=1), out)


def crosses(p, q, a, b, c):
    """open segment pq meets closed triangle abc transversally"""
    vol = lambda x, y, z, w: _dot(np.cross(y - x, z - x), w - x)
    s1, s2 = vol(a, b, c, p), vol(a, b, c, q)
    t1, t2, t3 = vol(p, q, a, b), vol(p, q, b, c), vol(p, q, c, a)
    return (s1 * s2 < 0) & (((t1 >= 0) & (t2 >= 0) & (t3 >= 0)) | ((t1 <= 0) & (t2 <= 0) & (t3 <= 0)))


def near_pairs(la, ha, lb, hb, pad, chunk=400):
    for i in range(0, len(la), chunk):
        m = np.all((la[i:i + chunk, None] - pad <= hb[None]) & (lb[None] <= ha[i:i + chunk, None] + pad), axis=2)
        x, y = np.nonzero(m); yield x + i, y


def check(P, E, F, pad=0.3):
    """dict: worst edge error, number of edge/face crossings, smallest gap (capped at pad)"""
    P, E, F = np.asarray(P, float), np.asarray(E), np.asarray(F)
    err = np.abs(np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1) - 1).max()
    el, eh, fl, fh = P[E].min(1), P[E].max(1), P[F].min(1), P[F].max(1)
    ncross, gap = 0, pad
    for i, j in near_pairs(el, eh, fl, fh, 0):
        k = ~(E[i][:, :, None] == F[j][:, None, :]).any((1, 2)); i, j = i[k], j[k]
        ncross += int(crosses(P[E[i, 0]], P[E[i, 1]], *(P[F[j, m]] for m in range(3))).sum())
    for i, j in near_pairs(P, P, fl, fh, pad):
        k = ~(F[j] == i[:, None]).any(1); i, j = i[k], j[k]
        if len(i): gap = min(gap, point_triangle(P[i], *(P[F[j, m]] for m in range(3))).min())
    for i, j in near_pairs(el, eh, el, eh, pad):
        k = (i < j) & ~(E[i][:, :, None] == E[j][:, None, :]).any((1, 2)); i, j = i[k], j[k]
        if len(i): gap = min(gap, segment_segment(P[E[i, 0]], P[E[i, 1]], P[E[j, 0]], P[E[j, 1]]).min())
    return dict(edge_err=float(err), crossings=ncross, gap=float(gap), embedded=bool(ncross == 0 and gap > 1e-9))
