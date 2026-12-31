"""Open folded sheets step by step: exact unit edges and no crossings at every stored frame. Writes the data of ../examples/folding.html.
Input: npz files with X0 (lattice folding, frame 0) and either `real` (an embedding close to it, or a chain of them) or U (an opening to first order).
A tiny opening is made exact first, linear programs widen it (open_lp.py), and the contact solver opens it the rest of the way.
  python fold_open.py open SECONDS JOBS OUTDIR FILES     # one npz of frames per folding
  python fold_open.py verify OUTDIR/*.npz                # exact edges, no crossings in any frame, and none in the straight blends between them
  python fold_open.py pack OUTDIR/*.npz                  # ../examples/folding_data.js"""
import base64, json, multiprocessing, os, sys, time
import numpy as np
from barrier import Solver, newton_polish, crossing_pairs
from check import check
from lattice_stack import IDX
from open_lp import open_up
from tiling import Disk
import ipctk

GOAL = .45
disk = lambda n: Disk(next(k for k in range(1, 9) if Disk(k).n == n))
def fit(A, B):
    A = A - A.mean(0); B0 = B.mean(0); U, _, V = np.linalg.svd(A.T @ (B - B0)); d = np.sign(np.linalg.det(U @ V)); return A @ (U * [1, 1, d] @ V) + B0

def first(X0, U, E, F, stop):
    """exact embeddings close to the folding, from the tightest to the one with the widest gap"""
    U = U - U.mean(0); U = U / np.linalg.norm(U, axis=1).max(); out = []
    for h in np.geomspace(1e-6, .3, 34):
        try: Z = newton_polish(X0 + h * U, E)
        except Exception: continue
        c = check(Z, E, F, .05)
        if c["embedded"] and c["edge_err"] < 1e-9 and c["gap"] > (out[-1][1] if out else 0): out.append((Z, c["gap"]))
        elif out and c["gap"] < out[-1][1] / 2: break
    if out: return out
    D = disk(len(X0))                                     # over-braced foldings: let the contact solver find exact edges
    for h in (.1, .05, .02, .01, .003):
        X = X0 + h * U
        if len(crossing_pairs(X, E, F)): continue
        g = check(X, E, F, .05)["gap"]
        for dh in [d for d in (.05, .02, .01, .005, .002, .001, 5e-4, 2e-4) if d <= 4 * g + 2e-4]:
            X = np.array(Solver(D, dh, .01 / dh ** 4).minimize(np.asfortranarray(X), stop)[0])
            if abs(np.linalg.norm(X[E[:, 0]] - X[E[:, 1]], axis=1) - 1).max() < 2e-5:
                Z = newton_polish(X, E); c = check(Z, E, F, .05)
                if c["embedded"]: return [(Z, c["gap"])]
            if time.time() > stop: return []
    return []

def blend(a, b, E, F, first=False):
    """largest edge error of the straight blends between two frames, infinite if one crosses itself. first: a is the exact folding, so look closer to it too"""
    err = 0
    for s in (.02, .05, .1, .2, .4, .6, .8) if first else (.2, .4, .6, .8):
        Y = a + s * (b - a)
        if len(crossing_pairs(Y, E, F)): return np.inf
        err = max(err, abs(np.linalg.norm(Y[E[:, 0]] - Y[E[:, 1]], axis=1) - 1).max())
    return err

def thin(S, E, F, name=""):
    """numbers of the frames to keep: as few as possible such that no blend crosses itself and the blends still have nearly unit edges"""
    keep, i, worst = [0], 0, 0
    while i < len(S) - 1:
        j = i + 1; e = blend(S[i][0], S[j][0], E, F, i == 0)
        if not e < .02: print(name, "blend", i, j, "error", e, "gaps", S[i][1], S[j][1], flush=True); break
        while j + 1 < len(S) and (e1 := blend(S[i][0], S[j + 1][0], E, F, i == 0)) < .004: j, e = j + 1, e1
        keep.append(j); worst = max(worst, e); i = j
    return keep, worst

def sheet(a):
    f, sec, out = a; ipctk.set_num_threads(1); ipctk.set_logger_level(ipctk.LoggerLevel.error); name = os.path.basename(f)[:-4]; t0 = time.time(); stop = t0 + sec
    z = np.load(f); X0 = z["X0"]; X0 = X0 - X0.mean(0); D = disk(len(X0)); E, F = np.array(D.E), np.array(D.F)
    S = [(x, check(x, E, F, .5)["gap"]) for x in z["real"].reshape(-1, D.n, 3)] if "real" in z.files else first(X0, z["U"].astype(float)[:len(X0)], E, F, t0 + sec / 3)
    if not S: print(name, "no exact embedding found", "t %.0f" % (time.time() - t0), flush=True); return
    small = D.r < 3                                       # small sheets: linear programs all the way; the contact solver never quite settles on them
    for _ in range(3):                                    # restarted with longer steps when it stalls
        if small or S[-1][1] < .02: S += open_up(S[-1][0], E, F, sec / (1 if small else 6), GOAL if small else .02, lambda s: None, calm=small, big=.04 if small else np.inf)[1:]
        if small: break
    X = X0
    for k, (Z, g) in enumerate(S): X = fit(Z, X); c = check(X, E, F, 1.); assert c["embedded"] and c["edge_err"] < 1e-9; S[k] = X, float(c["gap"])
    g0 = S[0][1]
    for dh in [] if small else np.geomspace(max(.004, 1.3 * S[-1][1]), GOAL, 48 if S[-1][1] < .02 else 36):
        if time.time() > stop: break
        try: q = Solver(D, dh, 1e-4 / dh ** 4).minimize(np.asfortranarray(S[-1][0]), min(stop, time.time() + sec / 12), exact=0, tol=1e-2); Z = newton_polish(np.array(q[0]), E)      # exact=0: the push goes on after the edges are exact
        except Exception as e: print(name, "solver", repr(e)[:80], flush=True); continue
        c = check(Z, E, F, 1.)
        if c["embedded"] and c["edge_err"] < 1e-9 and c["gap"] > S[-1][1]: S.append((fit(Z, S[-1][0]), float(c["gap"])))
    S = [(X0, 0.)] + S; keep, worst = thin(S, E, F, name); X, g = np.array([S[k][0] for k in keep]), np.array([S[k][1] for k in keep])
    print(name, "rings", D.r, "points", len({tuple(q) for q in X0.round(6).tolist()}), "frames", len(g), "of", len(S), "gaps %.2g to %.2g" % (g0, g[-1]), "largest edge error between frames %.1e" % worst, "t %.0f" % (time.time() - t0), flush=True)
    np.savez_compressed(f"{out}/{name}.npz", X=X, gaps=g)

def verify(f):
    """largest edge error at a frame and in a blend, smallest gap; the blend from the exact folding to frame 1 is tried from 1/50 of the way on"""
    z = np.load(f); X, g = z["X"], z["gaps"]; D = disk(X.shape[1]); E, F = np.array(D.E), np.array(D.F); I = np.rint((X[0] - X[0][0]) * 2 ** .5); bad = []
    if abs(X[0] - X[0][0] - I / 2 ** .5).max() > 1e-9: bad.append("frame 0 is not on the lattice")
    edge = max(abs(np.linalg.norm(x[E[:, 0]] - x[E[:, 1]], axis=1) - 1).max() for x in X); worst = 0
    for k in range(1, len(X)):
        c = check(X[k], E, F, max(.02, 1.5 * g[k]))
        if not c["embedded"]: bad.append(f"frame {k} crosses itself")
        if abs(c["gap"] - g[k]) > 1e-6 + .01 * g[k]: bad.append(f"frame {k}: gap {c['gap']:.3g}, stored {g[k]:.3g}")
        worst = max(worst, blend(X[k - 1], X[k], E, F, k == 1))
    if edge > 1e-9 or not worst < .02: bad.append("edges" if edge > 1e-9 else "a blend crosses itself or stretches")
    print(os.path.basename(f), "rings", D.r, "frames", len(X), "edges %.0e" % edge, "blends %.1e" % worst, "gaps %.2g to %.2g" % (g[1], g[-1]), "; ".join(bad) or "fine", flush=True); return not bad

def pack(files):
    from updown import up
    b64 = lambda a: base64.b64encode(a.tobytes()).decode(); T, out = {}, []
    for f in files:
        z = np.load(f); X, g = z["X"], z["gaps"]; D = disk(X.shape[1]); F = np.array(D.F); I = np.rint((X[0] - X[0][0]) * 2 ** .5).astype(int)
        T[D.r] = dict(start=[int(np.argmax(np.array(D.ring) == k)) for k in range(D.r + 1)] + [D.n], faces=F.ravel().tolist())
        # each frame is stored as its difference from the frame before, in 16-bit steps of its own size; rounding errors do not add up
        cur, steps, scale = np.zeros_like(X[0]), [], []
        for Y in X: s = max(abs(Y - cur).max() / 32767, 1e-12); q = np.rint((Y - cur) / s).astype("<i2"); steps.append(q); scale.append(float("%.8g" % s)); cur = cur + q * scale[-1]
        assert abs(cur - X[-1]).max() < 1e-4
        out.append(dict(rings=D.r, points=len(set(map(tuple, I.tolist()))), gaps=[float("%.3g" % x) for x in g], scale=scale, data=b64(np.array(steps)),
                        up="".join(str(int(up(IDX[tuple((I[b] - I[a]).tolist())], IDX[tuple((I[c] - I[a]).tolist())]))) for a, b, c in F)))
    out.sort(key=lambda s: (s["rings"], s["points"]))
    open("../examples/folding_data.js", "w").write("// Generated by experiments/fold_open.py. data: coordinates of all frames, each as 16-bit differences from the frame before, times scale. Frame 0 is the exact\n"
        "// lattice folding, the others are embeddings with unit edges and the smallest distances in gaps. up: kind of tetrahedron of each triangle.\n"
        f"const TILING = {json.dumps(T, separators=(',', ':'))};\nconst FOLDS = {json.dumps(out, separators=(',', ':'))};\n")
    print(len(out), "foldings", {r: sum(s["rings"] == r for s in out) for r in T}, os.path.getsize("../examples/folding_data.js"), "bytes")

if __name__ == "__main__":
    if sys.argv[1] == "pack": pack(sys.argv[2:])
    elif sys.argv[1] == "verify": sys.exit(not all([verify(f) for f in sys.argv[2:]]))
    else:
        os.makedirs(sys.argv[4], exist_ok=True)
        with multiprocessing.Pool(int(sys.argv[3])) as p: list(p.imap_unordered(sheet, [(f, float(sys.argv[2]), sys.argv[4]) for f in sys.argv[5:]], 1))
