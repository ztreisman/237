"""Folding {3,7} onto a target that is not a lattice: the surface of an icosahedron. A star must go once around a corner (5 triangles) and has
two triangles left, so it has exactly one pleat: two consecutive shut hinges. Same search as lattice_learn.py, with hinge types 0 (shut) and
3 (on to the next face). Corners are rounded to integers and slightly irregular, so the arithmetic is exact for a nearby icosahedron only: evidence, not proof.
  [SIZE=400 WOBBLE=6 SHAPE=5] python ico_fold.py RINGS SECONDS SEED"""
import itertools, os, sys, time
import numpy as np
import lattice_learn as LL
N = int(os.environ.get("SIZE", 400)); WOBBLE = float(os.environ.get("WOBBLE", 6)); g = (1 + 5 ** .5) / 2; rng = np.random.default_rng(int(os.environ.get("SHAPE", 5)))
P = np.array([p for a in (1, -1) for b in (g, -g) for p in ((0, a, b), (a, b, 0), (b, 0, a))]); near = lambda i, j: abs(np.linalg.norm(P[i] - P[j]) - 2) < 1e-6
FACES = [f for f in itertools.combinations(range(12), 3) if all(near(i, j) for i, j in itertools.combinations(f, 2))]
K = np.rint(P * N + rng.uniform(-WOBBLE, WOBBLE, P.shape)).astype(int); assert len(FACES) == 20
tip = {}
for f in FACES:
    for i in range(3): tip.setdefault((f[i - 2], f[i - 1]), []).append(f[i]); tip.setdefault((f[i - 1], f[i - 2]), []).append(f[i])
class Ico:                              # stands in for the table TIP: positions are kept relative to the first corner
    def __getitem__(s, key):
        d, t, ty = key; a, b, c = where[d, t]; o = c if ty == 0 else next(x for x in tip[a, b] if x != c); return tuple(int(x) for x in K[o] - K[a])
where = {(tuple(int(x) for x in K[b] - K[a]), tuple(int(x) for x in K[c] - K[a])): (a, b, c) for (a, b), t in tip.items() for c in t}
f0 = FACES[0]; LL.TIP = Ico(); LL.VT = {0: tuple(int(x) for x in K[f0[1]] - K[f0[0]]), 1: tuple(int(x) for x in K[f0[2]] - K[f0[0]])}; LL.ADJ = {0: [1]}
def star_words():
    T = LL.Tiling(1); c = T.cyc[0]; out = []
    for i in range(7):
        w = tuple(0 if j in (i, (i + 1) % 7) else 3 for j in range(7)); h = {(0, c[j]): w[j] for j in range(7)}
        pos, _, ok = LL.unfold(T, h, T.F); cd = LL.conditions(T, sorted(T.F), pos); r = LL.opens(T, sorted(T.F), pos, conds=cd)[0]; out.append((w, r))
    return out
if __name__ == "__main__":
    W = star_words(); print("one star with one pleat, seven places of the pleat: opens", [r for _, r in W], flush=True)
    if not any(r for _, r in W): sys.exit()
    LL.words = lambda: [w for w, r in W]
    rings, sec, seed = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]); t0 = time.time(); G = LL.Learn(rings, seed); T = G.T; G.fine, G.re, G.level = set(), {}, {}; r = found = 0; last = 0
    while time.time() - t0 < sec:
        h = G.propose(); r += 1
        if h is None: print(f"EXHAUSTED at {rings} rings: {len(G.pat)} patterns, sizes {sorted(len(p) + 1 for p in G.pat)}, rounds {r}, t {time.time() - t0:.0f}"); break
        got, pos = G.check(h, t0 + sec)
        if not got and time.time() - t0 < sec:
            found += 1; print(f"FOUND {rings} rings, round {r}, patterns {len(G.pat)}, t {time.time() - t0:.0f}", flush=True)
            np.savez(f"runs/ico_r{rings}_s{seed}.npz", X0=np.array([pos[v] for v in range(T.D.n)]) / (2 * N), U=np.array([G.u[v] for v in range(T.D.n)])); break
        if time.time() - last > 20: last = time.time(); print(f"  round {r} patterns {len(G.pat)} sizes {[x[0] for x in got][:8]} levels {G.level} t {time.time() - t0:.0f}", flush=True)
