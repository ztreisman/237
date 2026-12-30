"""Does the centre hold ring 8 back? Restart a recorded ring-8 run from the end of range 0.1 with the springs of a small patch
switched off (its triangles stretch freely but still may not cross anything), and see whether the rest reaches unit edges.
  python freecore.py SEED M WHERE HOURS      # WHERE: 'centre' or 'side' (same patch around a ring-5 vertex, as a control)"""
import sys, time
import numpy as np
import ipctk
from barrier import Solver
from check import check
from tiling import Disk


def distances(D, v):
    nb = [[] for _ in range(D.n)]
    for a, b in D.E: nb[a].append(b); nb[b].append(a)
    d = np.full(D.n, 99); d[v] = 0; q = [v]
    for x in q:
        for y in nb[x]:
            if d[y] == 99: d[y] = d[x] + 1; q.append(y)
    return d


if __name__ == "__main__":
    seed, m, where, hours = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], float(sys.argv[4])
    ipctk.set_num_threads(1); ipctk.set_logger_level(ipctk.LoggerLevel.error)
    D = Disk(8); f = np.load(f"runs/trace_s{seed}_r8.npz"); at = int(f["marks"][2, 1]); P = f["S"][at].astype(float); del f
    ring = np.array(D.ring); v = 0 if where == "centre" else int(np.where(ring == 5)[0][0]); d = distances(D, v)
    free = (d[D.E] <= m).all(1); w = np.where(free, 0., 1.); end = time.time() + 3600 * hours
    print("start state", at, "free edges", int(free.sum()), "of", len(D.E), "crossings", check(P, D.E, D.F, .02)["crossings"], flush=True)
    for h in (.05, .02, .01):
        t = time.time(); P, it, why = Solver(D, h, .01 / h ** 4, w).minimize(P, end)
        l = np.linalg.norm(P[D.E[:, 0]] - P[D.E[:, 1]], axis=1) - 1; k = l[~free]
        print(f"range {h} steps {it} {why} energy {.5 * (k ** 2).sum():.4g} worst {abs(k).max():.3g} free edges {l[free].min() + 1:.2f}-{l[free].max() + 1:.2f} mean {l[free].mean() + 1:.2f}",
              "crossings", check(P, D.E, D.F, .02)["crossings"], f"minutes {(time.time() - t) / 60:.0f}", flush=True)
        np.save(f"runs/free_s{seed}_{where}{m}.npy", P)
        if why == "time": break
