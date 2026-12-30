"""How small can the centre be? The edges of the inner M rings all get the same wanted length L, every other edge has length 1.
L comes down from 2.2 to 1; at each L the surface relaxes at ever shorter repulsion ranges until all lengths are exact or it is stuck.
  python shrinkcore.py SEED RINGS M HOURS [START.npy [L,L,...]]     # own list of lengths; without START: grow the last ring first, with the centre's springs off"""
import sys, time
import numpy as np
import ipctk
from barrier import SCHEDULE, Solver, attach_ring, newton_polish
from check import check
from tiling import Disk

LENGTHS = (2.2, 2, 1.8, 1.6, 1.5, 1.4, 1.3, 1.25, 1.2, 1.15, 1.1, 1.05, 1)


def main(seed, r, m, hours, start=None, lengths=LENGTHS, tag=""):
    ipctk.set_num_threads(1); ipctk.set_logger_level(ipctk.LoggerLevel.error)
    D = Disk(r); E = D.E; core = (np.array(D.ring)[E] <= m).all(1); end = time.time() + 3600 * hours; name = f"runs/core_s{seed}_r{r}_m{m}{tag}"
    def solve(P, h, w, L):
        t = time.time(); rest = np.where(core, L, 1.)
        P, it, why = Solver(D, h, .01 / h ** 4, w, rest).minimize(P, end)
        e = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1) - rest; e0 = e[w > 0]
        c = check(P, E, D.F, .02)
        print(time.strftime("%H:%M"), f"L {L} range {h} steps {it} {why} energy {.5 * (e0 ** 2).sum():.4g} worst {abs(e0).max():.3g} core error {e[core].mean():+.3f}",
              f"crossings {c['crossings']} gap {c['gap']:.3g} minutes {(time.time() - t) / 60:.1f}", flush=True)
        return P, why
    if start: P = np.load(start); P = np.array(P["Z"] if start.endswith(".npz") else P, float)
    else:
        P = attach_ring(np.load(f"runs/growth_s{seed}_r{r - 1}.npz")["Z"], Disk(r - 1), D, np.random.default_rng(1000 + seed))
        if P is None: print("no collar"); return
        for h, _ in SCHEDULE:
            P, why = solve(P, h, np.where(core, 0., 1.), 1); np.save(f"{name}_free.npy", P)
            if why in ("exact", "time"): break
        if why != "exact": print("the free-centre stage did not finish exactly", flush=True)
    for L in lengths:
        for h in (.05, .02, .01) if L < 1.6 else (.05,):       # the longest range is enough while the centre is still large
            P, why = solve(P, h, np.ones(len(E)), L)
            if why in ("exact", "time"): break
        np.save(f"{name}_L{L}.npy", P)
        if why == "time": return
    if L != 1: return
    Z = newton_polish(P, E); print("polished:", check(Z, E, D.F, .1), flush=True); np.save(f"{name}_polished.npy", Z)


if __name__ == "__main__":
    a = sys.argv; main(int(a[1]), int(a[2]), int(a[3]), float(a[4]), a[5] if len(a) > 5 else None,
                                *((tuple(map(float, a[6].split(","))), "_jump" + a[6]) if len(a) > 6 else ()))
