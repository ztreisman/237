"""Does the last ring fit if the rings before it are kept roomy? Grows to ring TARGET with fresh seeds in two ways:
  wide  rings TARGET-2 and TARGET-1 are exact embeddings with as large a gap as the solver finds
  soft  rings TARGET-2 and TARGET-1 stay inflated by a wide repulsion range, with edges not yet of length 1
Ring TARGET itself is relaxed with the usual SCHEDULE, so its energies compare with barrier.py.
  python roomy.py 8 wide:20-22,soft:30-32 --hours 9 --out runs/roomy"""
import argparse, json, os, time
import numpy as np
import ipctk
from barrier import SCHEDULE, attach_ring, newton_polish, relax
from check import check
from tiling import Disk

steps = lambda *d: tuple((x, .01 / x ** 4) for x in d)
WIDE = steps(.4, .3, .2, .16, .13, .1, .085, .07, .06, .05, .035, .02, .01)


def grow(a):
    arm, seed, target, hours, out = a
    ipctk.set_num_threads(1); ipctk.set_logger_level(ipctk.LoggerLevel.error)
    rng = np.random.default_rng(seed); t0 = time.time(); t_end = t0 + 3600 * hours; D = Disk(1)
    ang = 2 * np.pi * np.arange(7) / 7
    P = np.vstack([np.zeros((1, 3)), np.c_[np.cos(ang), np.sin(ang), .2 * rng.normal(size=7)]]); log = []
    for r in range(1, target + 1):
        f = f"{out}/{arm}_s{seed}_r{r}.npy"; near = target - 2 <= r < target
        sched = SCHEDULE if not near else WIDE if arm == "wide" else steps(.4)
        # a soft ring only has to be crossing-free, so it gets limited time
        P = relax(P, D, min(t_end, time.time() + 2400) if near and arm == "soft" else t_end, sched, save=f)
        l = np.linalg.norm(P[D.E[:, 0]] - P[D.E[:, 1]], axis=1) - 1; Z = newton_polish(P, D.E); c = check(Z, D.E, D.F, .5)
        log.append(dict(arm=arm, seed=seed, ring=r, stretch=.5 * float((l ** 2).sum()), radius=float(np.linalg.norm(P - P[0], axis=1).max()),
                        raw=check(P, D.E, D.F, .5), polished=c, t=round(time.time() - t0)))
        print(time.strftime("%H:%M"), json.dumps(log[-1]), flush=True)
        if c["embedded"] and not (near and arm == "soft"): P = Z
        np.save(f, P)
        if r == target or time.time() > t_end or not (c["embedded"] or near and arm == "soft"): break
        D1 = Disk(r + 1); P = attach_ring(P, D, D1, rng); D = D1
        if P is None: print(arm, seed, "no collar for ring", r + 1, flush=True); break
    return log


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("target", type=int); ap.add_argument("arms")
    ap.add_argument("--hours", type=float, default=9); ap.add_argument("--out", default="runs/roomy")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); jobs = []
    for x in a.arms.split(","):
        arm, s = x.split(":"); lo, _, hi = s.partition("-")
        jobs += [(arm, i, a.target, a.hours, a.out) for i in range(int(lo), int(hi or lo) + 1)]
    from multiprocessing import get_context
    with get_context("spawn").Pool(len(jobs)) as p, open(f"{a.out}/log.jsonl", "a") as f:
        for log in p.imap_unordered(grow, jobs, 1):
            f.writelines(json.dumps(l) + "\n" for l in log); f.flush()
    print("all finished", flush=True)
