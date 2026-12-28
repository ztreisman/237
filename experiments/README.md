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
| `export_web.py` | Writes an embedding and its Poincaré-disk layout for the interactive pages. Run it without arguments after adding a larger `data/vertex_r<N>.npy`: the racing page then shows that one |
| `data/` | Certified coordinates for rings 5, 6 and 7, integer FCC maps for rings 1–4 |

    pip install -r requirements.txt
    python certify.py 7 vertex data/vertex_r7.npy        # about 3 minutes, several GB of memory
    python barrier.py --rings 6 --seeds 0-6 --jobs 7 --budget 300 --out runs
    python barrier.py --rings 7 --resume 6 --seeds 0-6 --jobs 7 --budget 2400 --out runs

With these commands all 7 seeds embed: rings 1-6 in about 2 minutes, ring 7 in 20-30 more. The smallest
gaps are 0.1 and 0.05. `data/vertex_r7.npy` came from an earlier run of the same solver;
`data/vertex_r6_wide.npy` has a gap of 0.2.

`data/vertex_r6.npy`, which `ring6_viewer.html` shows, has a gap of only 7e-4. It was made before a setup error
was fixed: `ipctk` got reference positions with very long edges, which switched off almost all edge-edge
repulsion (see `rest_positions` in `barrier.py`). It is still a valid, certified embedding, but its small gap and the
low success rate at that time (1 of 7 seeds) say nothing about the geometry.
