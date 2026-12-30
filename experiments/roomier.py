"""Give a folding that opens to first order the roomiest opening with the same layer order: maximise the smallest gap speed when no vertex
moves faster than 1.   python roomier.py IN.npz OUT.npz [ROUNDS]"""
import sys, time
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from lattice_learn import Tiling, conditions, sub
from tiling import Disk
z = np.load(sys.argv[1]); X0, U = z["X0"], z["U"].astype(float); n = len(X0); T = Tiling(next(r for r in range(1, 10) if Disk(r).n == n))
pos = {i: tuple(int(x) for x in v) for i, v in enumerate(np.rint(X0 * 2 ** .5))}; C = conditions(T, T.F, pos); U = U - U.mean(0); U /= abs(U).max(); last = -1; t0 = time.time()
speed = lambda c: (lambda a, b, d: float(np.dot(d, U[a] - U[b])) / float(np.dot(d, d)) ** .5)(*c)
E = [(a, b, sub(pos[a], pos[b])) for a, b in T.on]; er, ec, ev = [], [], []
for i, (a, b, d) in enumerate(E):
    for k in range(3): er += [i, i]; ec += [3 * a + k, 3 * b + k]; ev += [d[k], -d[k]]
Aeq = coo_matrix((ev, (er, ec)), (len(E), 3 * n + 1)).tocsr()
for r in range(int(sys.argv[3]) if len(sys.argv) > 3 else 6):
    pick = {(a, b, tuple(d)) for t, q, alts in C for a, b, d in max(alts, key=lambda alt: min(map(speed, alt)))}      # the side on which each pair is most open now
    R, K, W = [], [], []
    for i, (a, b, d) in enumerate(pick):
        s = float(np.dot(d, d)) ** .5; R.append(i); K.append(3 * n); W.append(1.)
        for k in range(3):
            if d[k]: R += [i, i]; K += [3 * a + k, 3 * b + k]; W += [-d[k] / s, d[k] / s]
    A = coo_matrix((W, (R, K)), (len(pick), 3 * n + 1)).tocsr(); c = np.zeros(3 * n + 1); c[-1] = -1
    s = linprog(c, A_ub=A, b_ub=np.zeros(len(pick)), A_eq=Aeq, b_eq=np.zeros(len(E)), bounds=[(-1, 1)] * (3 * n) + [(0, 1)], method="highs"); g = -s.fun
    if s.status: print(s.message); break
    U = s.x[:-1].reshape(n, 3); print(f"round {r}: smallest gap speed {g:.4g}, {len(pick)} one-sided contacts, t {time.time() - t0:.0f}", flush=True)
    if g < last * 1.01: break
    last = g
np.savez(sys.argv[2], X0=X0, U=U)
