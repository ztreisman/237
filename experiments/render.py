"""Render a stored embedding, coloured by ring: python render.py ring file.npy out.png  (needs pyvista)"""
import sys
import numpy as np, pyvista as pv
from tiling import Disk
r, f, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
D, P = Disk(r), np.load(f); P = P - P[0]; ring = np.array(D.ring)[D.F].max(1)
cols = ["#fff3b0", "#f9c74f", "#f3722c", "#d1495b", "#7b4fa3", "#2f6db5"]
cen = P[D.F].mean(1)
p = pv.Plotter(off_screen=True, shape=(1, 3), window_size=(2700, 1080), border=False)
views = [("All %d rings (%d triangles)" % (r, len(D.F)), np.ones(len(D.F), bool)),
         ("Cut in half", cen[:, 1] > 0), ("Inner %d rings only" % (r - 2), ring <= r - 2)]
for i, (title, keep) in enumerate(views):
    p.subplot(0, i); p.set_background("white")
    for k in range(1, r + 1):
        F = D.F[keep & (ring == k)]
        if len(F):
            p.add_mesh(pv.PolyData(P, np.c_[np.full(len(F), 3), F].ravel()), color=cols[k - 1], show_edges=True, edge_color="#222222",
                       line_width=1.5, ambient=.35, diffuse=.7)
    p.add_text(title, font_size=15, color="black", position="upper_edge")
    if i == 0: p.add_legend([["ring %d" % k, cols[k - 1]] for k in range(1, r + 1)], bcolor="white", size=(.17, .17), loc="lower left", face="rectangle", background_opacity=0)
    p.camera_position = [(3, -22, 7), (0, 0, .3), (0, 0, 1)]; p.camera.zoom(.88 if i < 2 else 1.15)
p.screenshot(out)
