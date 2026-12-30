"""Layered first-order sheet -> real embedding: start from X0 + h U (no crossings, edges slightly long or short) and relax with the contact
barrier, which never lets sheets cross.   python fold_real.py FILE SECONDS"""
import sys, time
import numpy as np
from barrier import Solver, newton_polish, crossing_pairs
from check import check
from tiling import Disk
import ipctk
ipctk.set_num_threads(1); ipctk.set_logger_level(ipctk.LoggerLevel.error)
z = np.load(sys.argv[1]); X0, U = z["X0"], z["U"]; k = next(r for r in range(1, 9) if Disk(r).n == len(X0)); D = Disk(k); E, F = np.array(D.E), np.array(D.F); t1 = time.time(); stop = t1 + float(sys.argv[2])
U = U - U.mean(0); U /= np.linalg.norm(U, axis=1).max(); L = lambda Z: abs(np.linalg.norm(Z[E[:, 0]] - Z[E[:, 1]], axis=1) - 1).max()
for h in (.3, .2, .1, .05, .02, .01, .003):
    X = X0 + h * U; n = len(crossing_pairs(X, E, F))
    if n: print(f"  size {h}: {n} crossings at the start", flush=True); continue
    g = check(X, E, F, .05)["gap"]; print(f"  size {h}: starts crossing-free, gap {g:.2g}, worst edge error {L(X):.2g}", flush=True); ok = False
    for dh in [d for d in (.05, .02, .01, .005, .002, .001, 5e-4, 2e-4) if d <= 4 * g + 2e-4]:
        S = Solver(D, dh, .01 / dh ** 4); r = S.minimize(np.asfortranarray(X), stop); X = np.array(r[0] if isinstance(r, tuple) else r)
        print(f"    range {dh}: worst edge error {L(X):.2g} t {time.time() - t1:.0f}", flush=True)
        if L(X) < 2e-5: ok = True; break
        if time.time() > stop: break
    if ok:
        Z = newton_polish(X, E); c = check(Z, E, F, .05); mv = np.linalg.norm(Z - Z.mean(0) - X0 + X0.mean(0), axis=1).max()
        print(sys.argv[1][5:], "REAL embedded", bool(c["embedded"]), "gap %.3g" % c["gap"], "edge error %.1e" % c["edge_err"], "largest move from the lattice %.2g" % mv, "lattice points used", len({tuple(q) for q in X0.round(6).tolist()}), "of", len(X0), flush=True); np.save(sys.argv[1].replace(".npz", "_real.npy"), Z)
    break
