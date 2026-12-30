"""Which part of the newest ring moves, and when? Heat maps: position around the ring against slider position, for the frames
of ../examples/growth_data.js.   python around.py ../examples/growth_data.js OUT.png"""
import base64, json, sys
import numpy as np
from motion import align

J = json.loads(open(sys.argv[1]).read().split("const GROWTH = ")[1].rstrip().rstrip(";")); start = J["start"]; fig = []
BINS = 84
for k in range(3, J["rings"] + 1):
    s = J["stages"][k - 1]; X = np.frombuffer(base64.b64decode(s["pos"]), "<i2").reshape(s["frames"], -1, 3) * s["unit"]
    a, b = start[k], start[k + 1]; n = b - a; M = []
    for i in range(len(X) - 1): M.append(((align(X[i], X[i + 1]) - X[i])[a:b]))
    M = np.array(M); m2 = (M ** 2).sum(2); f = len(M)            # frame, vertex
    rms = np.sqrt(m2.mean(1))
    share = np.array([(np.sort(x)[::-1].cumsum() < .5 * x.sum()).sum() + 1 for x in m2]) / n         # part of the ring that carries half the motion
    hot = []                                                     # coarse: 21 equal arcs, share of motion in the busiest 3
    arcs = np.array([np.add.reduceat(x, (np.arange(21) * n / 21).astype(int)) for x in m2]); arcs = np.sort(arcs / arcs.sum(1)[:, None], 1)[:, -3:].sum(1)
    lag = [1, 2, 3, 5, 8, 13, 21, 34, 55]; c = []
    for L in lag:
        if L > n // 3: break
        c.append(np.mean([(M[t] * np.roll(M[t], L, 0)).sum() / m2[t].sum() for t in range(f)]))
    act = []                                                     # correlation of the amount of motion (not direction) along the ring
    z = np.sqrt(m2); z = (z - z.mean(1, keepdims=True)) / z.std(1, keepdims=True)
    for L in lag[:len(c)]: act.append((z * np.roll(z, L, 1)).mean())
    q = np.array_split(np.arange(f), 4); g = lambda v: np.round([v[i].mean() for i in q], 2)
    print(f"ring {k} ({n} vertices): by quarter of the slider: move per frame {np.round([rms[i].mean() for i in q], 3)} part carrying half {g(share)} busiest 3/21 arcs hold {g(arcs)} (even: 0.14)")
    print("    lag along ring", lag[:len(c)], "direction corr", np.round(c, 2), "activity corr", np.round(act, 2))
    e = (np.arange(BINS + 1) * n / BINS); idx = np.minimum((np.arange(n) * BINS // n), BINS - 1)
    H = np.array([np.bincount(idx, x, BINS) / np.maximum(np.bincount(idx, minlength=BINS), 1) for x in m2]); fig.append((k, np.sqrt(H) / rms[:, None]))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
F, ax = plt.subplots(1, len(fig), figsize=(3.1 * len(fig), 3.9), sharey=True)
for A, (k, H) in zip(ax, fig):
    im = A.imshow(H, aspect="auto", origin="lower", extent=(0, 360, 0, 100), cmap="Blues", vmin=0, vmax=2.5, interpolation="nearest"); A.set_title(f"ring {k}"); A.set_xlabel("position around the ring (°)"); A.set_xticks([0, 180, 360])
ax[0].set_ylabel("slider position (%)"); F.colorbar(im, ax=ax, label="movement ÷ ring average"); F.savefig(sys.argv[2], dpi=110, bbox_inches="tight")
