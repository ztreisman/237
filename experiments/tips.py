"""A shut hinge folds triangle w a b onto w' a b, so w and w' lie over the same lattice point and, edges being rigid, their gap is exactly normal
to the face (step 3 of the icosahedron proof, any target). Which pairs of the 22 openable star types can sit at w and w'?
Necessary condition at the common point only: moving one star along the normal n must take each of its triangles off every triangle of the other,
or leave the pair undecided (sliding along a face: decided by second order, counted as allowed).   python tips.py"""
import numpy as np
from collections import Counter
from lattice_shut import types
from lattice_stack import V, ADJ
from lattice_layer import Layer
W, T = types(); VT = [tuple(int(x) for x in v) for v in V]
a, b = 0, ADJ[0][0]; n = np.cross(V[a], V[b]); S = sorted(w for w in T if (w[0], w[1]) == (a, b))            # stars with the triangle (a, b) in first place
tri = lambda w: {frozenset((w[i], w[(i + 1) % 7])) for i in range(7)}
def fits(A, B, d):
    """can the star B sit at the same point as A, shifted by d (first order)? 1 strictly, 0 undecided for some pair, None no"""
    r = 1
    for s in tri(A):
        for t in tri(B):
            if s == t: m = np.cross(*(V[i] for i in sorted(s))); q = abs(int(m @ d)); r = r if q else 0; continue
            f = Layer.facets(tuple(sorted(VT[i] for i in s)), tuple(sorted(VT[i] for i in t)))
            if not f: continue           # flat next to each other
            v = max(-int(np.dot(m, d)) for m in f)
            if v < 0: return None
            if v == 0: r = 0
    return r
if __name__ == "__main__":
    M = {}; C = Counter()
    for i, A in enumerate(S):
        for B in S:
            for s in (1, -1): M[A, B, s] = fits(A, B, s * n)
    for v in M.values(): C[v] += 1
    print(len(S), "stars through a given triangle;", "pairs with sign:", len(M), "strict", C[1], "undecided", C[0], "impossible", C[None])
    K = lambda w: T[w]; k = {}
    for (A, B, s), v in M.items(): k.setdefault(K(A), Counter())[v] += 1
    for t in sorted(k): print("type", t, "distinct directions", len(set(W[t])), dict(k[t]))
    com = Counter(len(set(A) & set(B)) for (A, B, s), v in M.items() if v is not None); print("common directions of allowed pairs", sorted(com.items()))
