"""Put real, exactly rigid copies next to a stackable patch and check the whole stack: python twin.py FILE.npz [COPIES]"""
import sys
import numpy as np
from barrier import newton_polish
from check import check
from stack import margin
z = np.load(sys.argv[1]); X, E, F = z["X"], z["E"], z["F"]; m = int(sys.argv[2]) if len(sys.argv) > 2 else 2; w = margin(X, E, F, True); n = len(X)
for s in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4):
    Y = [X] + [newton_polish(X + s * i * w, E) for i in range(1, m)]
    A = np.vstack(Y); EE = np.vstack([E + i * n for i in range(m)]); FF = np.vstack([F + i * n for i in range(m)]); c = check(A, EE, FF, .05)
    d = np.linalg.norm(Y[1] - X, axis=1); alone = check(X, E, F, .05)
    print(sys.argv[1], "shift", s, "copies", m, {k: c[k] for k in ("edge_err", "crossings", "gap", "embedded")}, "displacement min %.2g max %.2g" % (d.min(), d.max()), "gap alone %.3g" % alone["gap"], flush=True)
