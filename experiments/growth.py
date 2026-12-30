"""Record one growth run, ring by ring, and export it for ../examples/growth.html.
python growth.py record 7 SEED                      # writes runs/growth_s<SEED>_r<K>.npz, one file per ring, every accepted state
python growth.py next SEED 8 HOURS                  # try one more ring; writes runs/trace_s<SEED>_r8.npz whether or not it embeds
python growth.py export SEED ../examples/growth_data.js [FRAMES]
Moving straight from one accepted state to the next never crosses (see Solver.safe_radius). The export keeps only some of
the states, so it checks the straight moves between those too, and adds states where triangles would cross."""
import base64, json, os, sys, time
from multiprocessing import get_context
import numpy as np
import ipctk
from barrier import SCHEDULE, attach_ring, crossing_pairs, newton_polish, relax
from check import check
from tiling import Disk


def record(rings, seed, budget=5400):
    ipctk.set_num_threads(1); ipctk.set_logger_level(ipctk.LoggerLevel.error)
    rng = np.random.default_rng(seed); t0 = time.time()
    D = Disk(1); a = 2 * np.pi * np.arange(7) / 7       # seven triangles squeezed into an almost flat disk
    P = np.vstack([np.zeros((1, 3)), np.c_[np.cos(a), np.sin(a), .01 * rng.normal(size=7)]])
    for r in range(1, rings + 1):
        S = [P.astype(np.float32)]
        P = relax(P, D, t0 + budget, trace=lambda X: S.append(X.astype(np.float32)))
        Z = newton_polish(P, D.E); c = check(Z, D.E, D.F, .1)
        print(seed, "ring", r, "states", len(S), "t %.0f" % (time.time() - t0), c, flush=True)
        if not c["embedded"]: return
        S.append(Z.astype(np.float32)); np.savez(f"runs/growth_s{seed}_r{r}.npz", S=np.array(S), Z=Z)
        P = Z
        if r < rings:
            D1 = Disk(r + 1); P = attach_ring(P, D, D1, rng); D = D1
            if P is None: print(seed, "no collar"); return


def record_next(seed, r, hours):
    """Try ring r on top of a recorded run, noting where each repulsion range starts, and keep the states even if it gets stuck"""
    ipctk.set_num_threads(1); ipctk.set_logger_level(ipctk.LoggerLevel.error)
    rng = np.random.default_rng(1000 + seed); D0, D = Disk(r - 1), Disk(r); end = time.time() + 3600 * hours
    P = attach_ring(np.load(f"runs/growth_s{seed}_r{r - 1}.npz")["Z"], D0, D, rng)
    if P is None: print(seed, "no collar"); return
    S, marks = [P.astype(np.float32)], []
    for step in SCHEDULE:
        marks.append((step[0], len(S) - 1))
        P = relax(P, D, end, (step,), trace=lambda X: S.append(X.astype(np.float32)))
        l = np.linalg.norm(P[D.E[:, 0]] - P[D.E[:, 1]], axis=1) - 1
        print(time.strftime("%H:%M"), seed, "ring", r, "range", step[0], "states", len(S), "stretch %.4g worst %.3g" % (.5 * (l ** 2).sum(), abs(l).max()), flush=True)
        if abs(l).max() < 1e-6 or time.time() > end: break
    np.savez(f"runs/trace_s{seed}_r{r}.npz", S=np.array(S), marks=np.array(marks))


def crosses_between(a):
    """whether triangles cross on the straight way from A to B, looked at in four places"""
    A, B, E, F = a
    return any(len(crossing_pairs(A + t * (B - A), E, F)) for t in (1, .5, .25, .75))


def pick(S, D, want, unit):
    """indices of about `want` states, evenly spaced by a mix of distance moved and drop in log energy, then refined"""
    E = D.E
    e = np.array([.5 * ((np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1) - 1) ** 2).sum() for X in S.astype(float)])
    move = np.sqrt(((S[1:] - S[:-1]) ** 2).sum(2).mean(1)); drop = abs(np.diff(np.log(e + 1e-3)))
    s = np.r_[0, np.cumsum(move / move.sum() + .5 * drop / drop.sum())]
    ix = sorted(set(np.searchsorted(s, np.linspace(0, s[-1], want)).tolist()) | {0, len(S) - 1})
    ok, todo, bad = [], list(zip(ix, ix[1:])), {}
    with get_context("fork").Pool(5) as p:
        while todo:             # halve every interval in which triangles cross, until none is left
            res = p.map(crosses_between, [(np.round(S[i] / unit) * unit, np.round(S[j] / unit) * unit, E, D.F) for i, j in todo], 1)
            again = []
            for (i, j), x in zip(todo, res):
                if x and j - i > 1: again += [(i, (i + j) // 2), ((i + j) // 2, j)]; continue
                if x: bad[j] = x
                ok.append((i, j))
            todo = again
    out = [0] + sorted(j for _, j in ok)
    return out, bad, e[out]


def export(seed, path, want):
    r = 1; stages = []
    while os.path.exists(f"runs/growth_s{seed}_r{r}.npz"):
        D = Disk(r); S = np.load(f"runs/growth_s{seed}_r{r}.npz")["S"]; S = S - S[:, :1]
        unit = float(abs(S).max()) / 32767
        ix, bad, e = pick(S, D, want, unit)
        print("ring", r, "states", len(S), "kept", len(ix), "intervals that still cross:", bad, "energy %.3g -> %.3g" % (e[0], e[-1]), flush=True)
        q = np.round(S[ix] / unit).astype("<i2")
        stages.append(dict(unit=unit, frames=len(ix), pos=base64.b64encode(q.tobytes()).decode())); r += 1
    D = Disk(r - 1); ring = np.array(D.ring)
    data = dict(rings=r - 1, start=[int(np.argmax(ring == k)) for k in range(r)] + [D.n], faces=D.F.ravel().tolist(), stages=stages)
    with open(path, "w") as f:
        f.write("// Generated by experiments/growth.py. stages[k-1] is the relaxation of ring k: `frames` states of the solver, each with\n"
                "// 3 little-endian int16 per vertex, in units of `unit`. Ring k is vertices start[k] .. start[k+1]-1.\n")
        f.write("const GROWTH = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(path, os.path.getsize(path) // 1024, "KB")


if __name__ == "__main__":
    if sys.argv[1] == "record": record(int(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "next": record_next(int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]))
    else: export(int(sys.argv[2]), sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 40)
