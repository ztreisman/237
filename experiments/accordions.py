"""Shapes made by nearly shut hinges. python accordions.py RINGS a.npy b.npy ...

Stack: triangles joined by shut hinges; they lie almost on top of each other. Two shut hinges on one triangle form a
Z (its neighbours lie on opposite sides) or a roll (same side).
Corner: a run of m shut hinges at a vertex cancels 2*ceil(m/2) of its 7 triangles, which leaves an effective degree."""
import sys
from collections import Counter
import numpy as np
from creases import Creases

LIM = 20


def geometry(C, P):
    """angle of every hinge and its side: +1 if the two triangles close over the oriented front of the surface"""
    a, b = P[C.E].transpose(1, 0, 2); c, d = P[C.H].transpose(1, 0, 2)
    v = ((np.cross(b - a, c - a)) * (d - a)).sum(1) * C.flip
    return C.angles(P), np.where(v > 0, 1, -1)


def setup(r):
    C = Creases(r); F = {}
    for i, t in enumerate(C.D.faces):
        for k in range(3): F[t[k], t[(k + 1) % 3]] = (i, t[(k + 2) % 3])
    C.flip = np.array([1 if F[a, b][1] == c else -1 for (a, b), (c, _) in zip(C.E.tolist(), C.H.tolist())])
    C.tri = np.array([(F[a, b][0], F[b, a][0]) for a, b in C.E.tolist()])
    C.star = C.pairs[1][:, 0].reshape(-1, 7)       # the 7 hinges around each interior vertex, in cyclic order
    C.vert = np.array([v for v in range(C.D.n) if C.D.ring[v] < r])
    return C


def runs(s):
    """cyclic runs of shut hinges around a vertex: list of (start, length)"""
    if s.all(): return [(0, 7)]
    return [(i, next(m for m in range(1, 8) if not s[(i + m) % 7])) for i in range(7) if s[i] and not s[i - 1]]


def corner(s, side):
    """effective degree, and whether the remaining hinges all bend the same way (a convex cap)"""
    gone = set(); left = 7
    for i, m in runs(s):
        k = 2 * ((m + 1) // 2); left -= k; gone |= {(i + j) % 7 for j in range(-(m % 2), k)}
    # an odd run also merges the edges on both sides of it; the hinge there is left out
    rest = [side[i] for i in range(7) if i not in gone]
    return left, len(rest) > 0 and abs(sum(rest)) == len(rest)


def stacks(C, s):
    """faces in each stack of two or more triangles"""
    root = {}
    def find(x):
        while root.setdefault(x, x) != x: x = root[x]
        return x
    for a, b in C.tri[s].tolist(): root[find(a)] = find(b)
    out = {}
    for x in list(root): out.setdefault(find(x), []).append(x)
    return list(out.values())


def shape(C, faces):
    """fan: all triangles share a vertex; strip: a path that turns about more than one vertex; branched: neither"""
    T = [set(C.D.faces[f]) for f in faces]
    if len(faces) == 2: return "pair"
    if set.intersection(*T): return "fan"
    return "branched" if any(sum(len(a & b) == 2 for b in T if b is not a) == 3 for a in T) else "strip"


def summary(C, s, side):
    st = stacks(C, s); c = Counter()
    for f in st: c["size", min(len(f), 7)] += 1; c["shape", shape(C, f)] += 1
    p = C.pairs[1]; p = p[s[p[:, 0]] & s[p[:, 1]]]
    c["Z"] = int((side[p[:, 0]] != side[p[:, 1]]).sum()); c["roll"] = len(p) - c["Z"]
    for h in C.star:
        d, convex = corner(s[h], side[h]); c["degree", d] += 1
        if d == 5: c["degree 5 convex"] += convex
        for _, m in runs(s[h]): c["run", m] += 1
    return c


if __name__ == "__main__":
    C = setup(int(sys.argv[1])); rng = np.random.default_rng(0); A, B = Counter(), Counter(); n = len(sys.argv) - 2
    for f in sys.argv[2:]:
        th, side = geometry(C, np.load(f)); s = th < LIM; A += summary(C, s, side)
        for _ in range(20): B += summary(C, C.shuffle(s, rng), side)
    print(f"per embedding, hinges under {LIM} degrees: found, shuffled")
    for k in sorted(set(A) | set(B), key=str): print(f"{str(k):24s}{A[k] / n:9.2f}{B[k] / n / 20:9.2f}")
