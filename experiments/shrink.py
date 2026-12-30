"""Continue stuck states to ever shorter repulsion ranges: does the energy level off above zero?
  python shrink.py OUT HOURS file.npy ...        # one process per file"""
import json, os, sys, time
import numpy as np
import ipctk
from barrier import relax
from check import check
from tiling import Disk


def go(a):
    f, out, hours = a
    ipctk.set_num_threads(1); ipctk.set_logger_level(ipctk.LoggerLevel.error)
    P = np.load(f); r = next(r for r in range(1, 12) if Disk(r).n == len(P)); D = Disk(r); end = time.time() + 3600 * hours
    name = os.path.basename(f)[:-4]
    for d in (.01, .005, .002, .001):
        t = time.time(); P = relax(P, D, end, ((d, .01 / d ** 4),), save=f"{out}/{name}_d{d}.npy"); np.save(f"{out}/{name}_d{d}.npy", P)
        l = np.linalg.norm(P[D.E[:, 0]] - P[D.E[:, 1]], axis=1) - 1; c = check(P, D.E, D.F, .02)
        print(json.dumps(dict(file=name, dhat=d, stretch=.5 * float((l ** 2).sum()), worst=float(abs(l).max()), crossings=c["crossings"],
                              gap=c["gap"], minutes=round((time.time() - t) / 60, 1), timed_out=time.time() > end)), flush=True)
        if time.time() > end: break


if __name__ == "__main__":
    from multiprocessing import get_context
    out, hours, files = sys.argv[1], float(sys.argv[2]), sys.argv[3:]; os.makedirs(out, exist_ok=True)
    with get_context("spawn").Pool(len(files)) as p: list(p.imap_unordered(go, [(f, out, hours) for f in files], 1))
