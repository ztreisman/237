"""Every star absorbs (../theory/parity_lemma.md, section 16): the inequality in two variables behind it, proved for all directions.
A corner of a unit triangle has edges e1, e2, normal n and medians b1 (from this corner), b2, b3 (unit vectors). For a unit vector w with w.n >= 0 let
beta be the angle of the corner around w, gamma_i the angle between triangle and w at the edge e_i, and
  E = beta / 2 - (pi/2 - gamma_1) (w.e1) / 2 - (pi/2 - gamma_2) (w.e2) / 2      = half the integral of |N.w| over the unit vectors N with N.e1 > 0 > N.e2,
  g = (|w.b2| + |w.b3|) / 2 - |w.b1|.
Claim:  E + (LAM - 1/2) beta - MU g >= (2 pi LAM + C) / 7.  Summed over the seven corners of a star that turns once around w it says  flow + MU (sum of g) <= -C |w|.
  python absorb.py                  proves the claim: cells of the hemisphere are halved until a Lipschitz bound settles each of them (seconds)
  python absorb.py stars N SEED     the same quantities on N random stars, computed from coordinates"""
import sys
import numpy as np

LAM, MU, C, R3 = .558, .276, .07, 3 ** .5

def corner(x, y, nu):
    """beta, E, g for w = (x, y, nu), e1 and e2 at -30 and 30 degrees, b1 = (1, 0, 0)"""
    c1, c2 = R3 / 2 * x - y / 2, R3 / 2 * x + y / 2; be = np.arctan2(R3 / 2 * nu, .5 - c1 * c2); g1, g2 = np.arctan2(nu, (2 * c2 - c1) / R3), np.arctan2(nu, (2 * c1 - c2) / R3)
    return be, be / 2 - (np.pi / 2 - g1) * c1 / 2 - (np.pi / 2 - g2) * c2 / 2, (np.abs(x / 2 + R3 / 2 * y) + np.abs(x / 2 - R3 / 2 * y)) / 2 - np.abs(x), c1, c2

def prove():
    """w = (sin t cos p, sin t sin p, cos t). Reflections in b1 and in the triangle (with w -> -w) change nothing, so t and p run over [0, 90] degrees.
    Lipschitz constants: E pi/3 (half the area of the lune), g 2, beta 1/sin d1 + 1/sin d2 with d_i the angle between w and the line of e_i; beta >= 0."""
    t0, p0 = [a.ravel() for a in np.meshgrid(np.arange(32), np.arange(32), indexing="ij")]; s = np.pi / 64; t0, p0 = t0 * s, p0 * s; cells, least = 0, 9.
    for depth in range(20):
        t, p = t0 + s / 2, p0 + s / 2; h = s / 2 * (1 + np.sin(t0 + s)); be, E, g, c1, c2 = corner(np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)); goal = (2 * np.pi * LAM + C) / 7
        d = np.minimum(np.arccos(np.minimum(np.abs(c1), 1)), np.arccos(np.minimum(np.abs(c2), 1))) - h; other = np.maximum(np.arccos(np.minimum(np.abs(c1), 1)), np.arccos(np.minimum(np.abs(c2), 1))) - h
        low = np.where(d > 0, be - h * (1 / np.sin(np.maximum(d, 1e-9)) + 1 / np.sin(np.maximum(other, 1e-9))), 0); value = E + (LAM - .5) * be - MU * g - goal; bound = E - np.pi / 3 * h + (LAM - .5) * np.maximum(low, 0) - MU * (g + 2 * h) - goal
        cells += len(t); least = min(least, value.min()); bad = bound < 1e-9; print(f"cells of {np.degrees(s):.4f} degrees: {len(t)}, open {bad.sum()}, least value {value.min():.5f}")
        if not bad.any(): print(f"PROVED: flow + {MU} (sum of g) <= -{C} |w| for every star that turns once around w ({cells} cells, least difference {least:.5f})"); return True
        if value.min() < 0: print("FALSE at", np.degrees(t[value.argmin()]), np.degrees(p[value.argmin()])); return False
        s /= 2; t0, p0 = np.concatenate([t0[bad] + a * s for a in (0, 1) for b in (0, 1)]), np.concatenate([p0[bad] + b * s for a in (0, 1) for b in (0, 1)])
    return False

def stars(n, seed):
    """random stars turning once around w = (0, 0, 1), drawn by the heights of their edges; everything else from the edge vectors (theta > 0: valley seen from w)"""
    rng = np.random.default_rng(seed); most, wrong, m, flow_max = -9., 0., 0, -9.; ang = lambda a, b: np.arctan2(R3 / 2 * np.sqrt(np.maximum(1 - 4 / 3 * (a * a + b * b - a * b), 0)), .5 - a * b)
    while m < n:
        c = rng.normal(size=(20000, 7)) + rng.normal(size=(20000, 1)) * rng.choice([0, 1, 2], size=(20000, 1)); e = np.roll(c, -1, 1); c /= np.sqrt(4 / 3 * (c * c + e * e - c * e).max(1, keepdims=True)) * (1 + 1e-9); f = lambda s: ang(c * s, np.roll(c, -1, 1) * s).sum(1) - 2 * np.pi
        lo, hi = np.zeros((len(c), 1)), np.ones((len(c), 1)); ok = f(hi) < 0                       # flat stars turn too far: scale the heights
        for _ in range(60): mid = (lo + hi) / 2; up = (f(mid) > 0)[:, None]; lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
        c = (c * lo)[ok]; az = np.cumsum(ang(c, np.roll(c, -1, 1)), 1); az = np.roll(az, 1, 1); az[:, 0] = 0; s = np.sqrt(1 - c * c); V = np.stack([s * np.cos(az), s * np.sin(az), c], 2); W = np.roll(V, -1, 1); N = np.cross(V, W) / (R3 / 2); P = np.roll(N, 1, 1)
        theta = np.arctan2((np.cross(P, N) * V).sum(2), (P * N).sum(2)); flow = (theta * c).sum(1) / 2; b = [(V + W) / R3, (2 * V - W) / R3, (2 * W - V) / R3]; g = (np.abs(b[1][..., 2]) + np.abs(b[2][..., 2])) / 2 - np.abs(b[0][..., 2])
        x, nu = b[0][..., 2], N[..., 2]; y = (W - V)[..., 2]; E = corner(x, y, nu)[1].sum(1); wrong = max(wrong, np.abs((V * W).sum(2) - .5).max(), np.abs(flow - (np.pi - E)).max(), np.abs(corner(x, y, nu)[2] - g).max()); most = max(most, (flow + MU * g.sum(1)).max()); flow_max = max(flow_max, flow.max()); m += len(c)
    print(f"{m} stars: flow = pi - sum of E up to {wrong:.1e}; largest flow {flow_max:.4f}, largest flow + {MU} (sum of g) {most:.4f}")

if __name__ == "__main__": stars(int(sys.argv[2]), int(sys.argv[3])) if sys.argv[1:2] == ["stars"] else sys.exit(not prove())
