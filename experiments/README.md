# experiments

Decides how many rings of {3,7} embed in R³ with unit equilateral triangles.

| File | Purpose |
|---|---|
| `tiling.py` | Combinatorial disks, centred on a vertex or on a triangle |
| `check.py` | Full collision check, including faces that share a vertex or an edge |
| `barrier.py` | Grows disks with a contact barrier; no accepted step ever crosses |
| `certify.py` | Proves an exact embedding exists near stored coordinates (contraction argument + separating directions) |
| `fcc_search.py` | SAT search for injective maps into the FCC lattice, which are exact embeddings |
| `gen_lean.py` | Exports the ring-4 FCC map to `../lean/Hyp237/FCCData.lean` |
| `lattice_separation.py` | First-order test of whether sheets wrapped on the periodic lattice surface can separate |
| `render.py` | Renders a stored embedding, coloured by ring (also needs `pyvista`) |
| `export_web.py` | Writes an embedding and its Poincaré-disk layout to `../examples/ring6_data.js` for the interactive pages |
| `data/` | Certified ring-5 and ring-6 coordinates, integer FCC maps for rings 1–4 |

    pip install -r requirements.txt
    python certify.py 6 vertex data/vertex_r6.npy
    python barrier.py --rings 5 --seeds 0-6 --jobs 7 --budget 65

Ring 6 needed continued runs from ring-5 states; 1 of 7 seeds got there (about 8 minutes of
solver time, the last stage with `dhat=0.1, kappa=1`). `data/vertex_r6.npy` was then relaxed
further to widen its smallest gap.
