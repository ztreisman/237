"""Injective homomorphisms from the {3,7} disk graph into the FCC contact graph.
Unit triangles of FCC belong to the tetrahedral-octahedral honeycomb, so they meet only in
common faces: an injective map IS an embedding with unit equilateral triangles.
FCC balls of graph radius r have 1,13,55,147,309,561 points, so r=5 (617 vertices) is impossible.

  python fcc_search.py ring seed   -> data/fcc_r{ring}.json (integer points, x+y+z even, edge^2 = 2)"""
import itertools, json, random, sys
from pysat.solvers import Cadical153
from pysat.card import CardEnc, EncType
from tiling import Disk

NB = [d for d in itertools.product((-1, 0, 1), repeat=3) if sum(map(abs, d)) == 2]


def balls(r):
    B, seen = [[(0, 0, 0)]], {(0, 0, 0)}
    for _ in range(r):
        new = {tuple(a + b for a, b in zip(p, d)) for p in B[-1] for d in NB} - seen
        seen |= new; B.append(sorted(new))
    return B


def search(r, seed=0):
    D = Disk(r); B = balls(r); rng = random.Random(seed)
    dom = [[p for b in B[:D.ring[v] + 1] for p in b if v == 0 or p != (0, 0, 0)] for v in range(D.n)]
    dom[0] = [(0, 0, 0)]; dom[1] = [(1, 1, 0)]                      # break symmetry
    pairs = [(v, p) for v in range(D.n) for p in dom[v]]; rng.shuffle(pairs)
    var = {k: i + 1 for i, k in enumerate(pairs)}; top = len(pairs); s = Cadical153()

    def amo(lits):
        nonlocal top
        if len(lits) < 2: return
        c = CardEnc.atmost(lits, 1, top_id=top, encoding=EncType.seqcounter if len(lits) > 5 else EncType.pairwise)
        top = max(top, c.nv)
        for cl in c.clauses: s.add_clause(cl)
    for v in range(D.n):
        l = [var[v, p] for p in dom[v]]; s.add_clause(l); amo(l)
    at = {}
    for (v, p), x in var.items(): at.setdefault(p, []).append(x)
    for l in at.values(): amo(l)
    for a, b in D.E.tolist():
        for u, w in ((a, b), (b, a)):
            for p in dom[u]:
                s.add_clause([-var[u, p]] + [var[w, q] for q in (tuple(x + y for x, y in zip(p, d)) for d in NB) if (w, q) in var])
    if not s.solve(): return D, None
    m = set(x for x in s.get_model() if x > 0); P = [None] * D.n
    for (v, p), x in var.items():
        if x in m: P[v] = p
    assert len(set(P)) == D.n and all(sum((x - y) ** 2 for x, y in zip(P[a], P[b])) == 2 for a, b in D.E.tolist())
    return D, P


if __name__ == "__main__":
    r, seed = int(sys.argv[1]), int(sys.argv[2])
    D, P = search(r, seed)
    print("ring", r, "seed", seed, "FOUND" if P else "UNSAT", flush=True)
    if P: json.dump(P, open(f"data/fcc_r{r}.json", "w"))
