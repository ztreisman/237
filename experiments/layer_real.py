"""Turn first-order layered sheets (lattice_layer.py) into real unit-edge surfaces and check them: python layer_real.py FILES"""
import sys
import numpy as np
from barrier import newton_polish
from check import check
from stack import normals
from tiling import Disk
for p in sys.argv[1:]:
    z = np.load(p); X0, U = z["X0"], z["U"]; D = Disk(next(r for r in range(1, 9) if Disk(r).n == len(X0))); E, F = np.array(D.E), np.array(D.F); U = U / np.linalg.norm(U, axis=1).max(); out = []
    for h in (.1, .03, .01, .003, .001, 3e-4):
        Z = newton_polish(X0 + h * U, E); c = check(Z, E, F, .05); mv = np.linalg.norm(Z - X0, axis=1).max(); out.append((h, c["crossings"], float("%.2g" % c["gap"]), float("%.2g" % mv)))
        if c["embedded"]: break
    N = normals(Z, F); side = {}
    for i, f in enumerate(F):
        for j in range(3): side.setdefault(frozenset((f[j], f[(j + 1) % 3])), []).append(i)
    op = [180 - np.degrees(np.arccos(np.clip(N[a[0]] @ N[a[1]], -1, 1))) for a in side.values() if len(a) == 2]
    print(p[5:], "places used", len({tuple(q) for q in X0.round(6).tolist()}), "of", len(X0), "embedded", bool(c["embedded"]), "tightest hinge %.3g deg" % min(op), "(size, crossings, gap, moved)", out[-1] if c["embedded"] else out, flush=True)
