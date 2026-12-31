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
| `pair_distances.py` | Histograms of vertex distances, split by distance along the surface, against a random baseline |
| `creases.py` | Tests whether nearly shut folds continue into long creases, against shuffled folds |
| `accordions.py` | Shapes made by nearly shut hinges: stacks of triangles, Z folds, and the corners they leave |
| `render.py` | Renders a stored embedding, coloured by ring (also needs `pyvista`) |
| `export_web.py` | Writes an embedding and its Poincaré-disk layout for the interactive pages. Run it without arguments after adding a larger `data/vertex_r<N>.npy`: the racing page then shows that one |
| `growth.py` | Records every accepted state of one growth run and exports a crossing-checked selection for `../examples/growth.html` |
| `data/` | Certified coordinates for rings 5, 6 and 7, integer FCC maps for rings 1–4, layered lattice foldings (`fold_r*.npz`), patterns that cannot open (`*_patterns.json`) |

Scripts behind sections 13–16 of `../theory/parity_lemma.md`, on layered foldings and sheets side by side:

| File | Purpose |
|---|---|
| `lattice_learn.py` | Searches for layered foldings onto the FCC lattice that open: SAT solver plus learned patterns that cannot open |
| `lattice_closed.py`, `closed.py` | The same for foldings of the whole tiling that repeat, on closed surfaces with seven triangles at every vertex |
| `layer_order.py` | Decides whether folded sheets have a layer order that opens them; "impossible" is checked in exact arithmetic |
| `stack_facts.py` | The finite facts behind the bound for lattice foldings (37 rings), in exact arithmetic |
| `fold_small.py`, `open_lp.py`, `fold_open.py` | Turn a folding into an exact sheet, widen its gaps, and open it all the way for `../examples/folding.html` |
| `absorb.py` | Proves the inequality in two variables behind "the gap between two sheets grows at least by 2% per ring" |
| `side_by_side.py` | Searches for extreme pairs of sheets side by side: the flow of the fold angles through a layer, and the growth of the gap |

    python absorb.py                                     # a second
    YICES=path/to/yices-smt2 python stack_facts.py       # a few minutes; without Yices it uses z3 and takes longer
    python side_by_side.py flow 23 2 90 1                # largest flow found outside a straight line, two complete layers

`stack_facts.py` reads the patterns from `data/`. Each of them is checked again there; the longer search that found them is not part of the repository.

    pip install -r requirements.txt
    python certify.py 7 vertex data/vertex_r7.npy        # about 3 minutes, several GB of memory
    python barrier.py --rings 6 --seeds 0-6 --jobs 7 --budget 300 --out runs
    python barrier.py --rings 7 --resume 6 --seeds 0-6 --jobs 7 --budget 2400 --out runs

With these commands all 7 seeds embed: rings 1-6 in about 2 minutes, ring 7 in 20-30 more. The smallest
gaps are 0.1 and 0.05. `data/vertex_r7.npy` came from an earlier run of the same solver;
`data/vertex_r6_wide.npy` has a gap of 0.2.

`data/vertex_r6.npy` has a gap of only 7e-4. It was made before a setup error
was fixed: `ipctk` got reference positions with very long edges, which switched off almost all edge-edge
repulsion (see `rest_positions` in `barrier.py`). It is still a valid, certified embedding, but its small gap and the
low success rate at that time (1 of 7 seeds) say nothing about the geometry.

## Pair distances at ring 7

![vertex distances and hinge angles](../examples/ring7_distances.png)

Averages over 8 ring-7 embeddings. The baseline keeps each vertex at its distance from the centre and gives it a random
direction. Besides the edges, the peaks are contact (below 0.2), 1.04 (a vertex beside a neighbour of the other one),
√3 (flat hinges) and 2 (straight pairs of edges). Sheets further apart along the surface have no peak above 0.2, and nothing stands
out at √2 or φ. The short-distance peak starts where the solver's repulsion ends, so its position is not geometric.

Shut folds do not form long creases. With "shut" meaning a hinge under 20°, a shut fold continues through a vertex to
another shut fold 24 times per embedding, against 40 when the shut folds are shuffled among edges of the same type. The longest
crease in any of the 8 embeddings has 3 folds.

## Shapes made by shut folds at ring 7

![corners and stacks from real embeddings](../examples/ring7_accordions.png)

- Stacks stay small: per embedding about 384 of two layers, 47 of three and 3 of four or more; the largest seen has 6.
- Every accordion is a Z. A roll, with both neighbours of a triangle folded onto its same side, makes them cross when both
  hinge angles are under arccos(1/3) = 70.53° (proved in `../theory/link_lemma.md` and `../lean/Hyp237/NoRoll.lean`).
- Closing shut folds removes triangles from a corner in pairs, so its 7 triangles become effectively 5 (31% of interior
  vertices) or 3 (2%), never 4 or 6. A random non-crossing vertex gives 33% and 5%.
- The five-sided corners are mostly dented or irregular, and the convex ones do not cluster into icosahedral patches.
