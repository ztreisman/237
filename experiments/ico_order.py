"""Layered foldings of the {3,7} disk onto an icosahedron: the combinatorial side, no displacements.
Folding = a labelling of the vertices by the 12 corners, triangles to faces, every interior star once around its corner with one pleat.
Stacking rules, for triangles over the same face with an order (above/below):
  1 the order is transitive;
  2 two sheets crossing the same edge of the icosahedron keep their order across it;
  3 a sheet crossing an edge does not pass between two triangles joined by a shut hinge there;
  4 two shut hinges over the same edge, on the same face, are nested or apart, not interleaved.
All 3-ring foldings satisfy these rules, so the proof that none is a limit of embeddings (theory/parity_lemma.md, section 11) needs the rigid edges.
  python ico_order.py RINGS          count the foldings and those the rules allow
  python ico_order.py RINGS proof    check on every folding the facts used in the proof"""
import itertools, sys, time
from collections import Counter
from pysat.solvers import Solver
from tiling import Disk
g = (1 + 5 ** .5) / 2; P = [p for a in (1, -1) for b in (g, -g) for p in ((0, a, b), (a, b, 0), (b, 0, a))]
near = lambda i, j: abs(sum((x - y) ** 2 for x, y in zip(P[i], P[j])) - 4) < 1e-9
FACES = [f for f in itertools.combinations(range(12), 3) if all(near(i, j) for i, j in itertools.combinations(f, 2))]
TIPS = {}
for f in FACES:
    for i in range(3): TIPS.setdefault(frozenset(f) - {f[i]}, []).append(f[i])

class Sheet:
    def __init__(s, rings):
        D = s.D = Disk(rings); s.F = [tuple(map(int, f)) for f in D.F]; s.on = {}
        for t, f in enumerate(s.F):
            for i in range(3): s.on.setdefault(frozenset((f[i], f[i - 1])), []).append((t, f[i - 2]))
        s.inner = {e: q for e, q in s.on.items() if len(q) == 2}; nx = [{} for _ in range(D.n)]
        for f in s.F:
            for j in range(3): nx[f[j]][f[(j + 1) % 3]] = f[(j + 2) % 3]
        s.cyc = {}
        for v in range(D.n):
            if D.ring[v] < rings:
                c = [next(iter(nx[v]))]
                while len(c) < 7: c.append(nx[v][c[-1]])
                s.cyc[v] = c
    def foldings(s, first=None):
        """all sets of shut hinges: two consecutive ones at every interior vertex, never all three of a triangle"""
        E = {e: i + 1 for i, e in enumerate(s.inner)}; S = Solver(name="cadical153"); n = len(E)
        for v, c in s.cyc.items():
            p = list(range(n + 1, n + 8)); n += 7; S.add_clause(p)
            for i in range(7):
                for j in range(7): x = E[frozenset((v, c[j]))]; S.add_clause([-p[i], x if j in (i, (i + 1) % 7) else -x])
        for f in s.F:
            e = [frozenset((f[i], f[i - 1])) for i in range(3)]
            if all(x in E for x in e): S.add_clause([-E[x] for x in e])
        if first is not None: c = s.cyc[0]; [S.add_clause([E[frozenset((0, c[(first + k) % 7]))]]) for k in (0, 1)]
        while S.solve():
            m = S.get_model(); yield {e for e, x in E.items() if m[x - 1] > 0}; S.add_clause([-x if m[x - 1] > 0 else x for x in E.values()])
    def place(s, shut):
        f = s.F[0]; at = dict(zip(f, FACES[0])); todo = [0]; seen = {0}
        while todo:
            t = todo.pop()
            for i in range(3):
                e = frozenset((s.F[t][i], s.F[t][i - 1])); q = s.on[e]
                if len(q) < 2: continue
                (t2, w), = [x for x in q if x[0] != t]; a = at[s.F[t][i - 2]]; T = TIPS[frozenset(at[v] for v in e)]; b = a if e in shut else T[0] if T[1] == a else T[1]
                assert at.setdefault(w, b) == b
                if t2 not in seen: seen.add(t2); todo.append(t2)
        return at
    def rules(s, shut, at):
        """clauses with the reason for each; variable (t, q), t < q: t is outside q"""
        n = {}; over = {}
        for t, f in enumerate(s.F): over.setdefault(frozenset(at[v] for v in f), []).append(t)
        def x(t, q): return n.setdefault((t, q), len(n) + 1) if t < q else -n.setdefault((q, t), len(n) + 1)
        out = []; cross = {}; tuck = {}
        for L in over.values():
            for a, b, c in itertools.permutations(L, 3): out.append(([-x(a, b), -x(b, c), x(a, c)], ("order", a, b, c)))
        for e, ((t, _), (q, _)) in s.inner.items():
            k = frozenset(at[v] for v in e)
            if e in shut: tuck.setdefault((k, frozenset(at[v] for v in s.F[t])), []).append((t, q))
            else: cross.setdefault(k, []).append((t, q))
        fc = lambda t: frozenset(at[v] for v in s.F[t])
        for k, L in cross.items():
            for (a, b), (c, d) in itertools.combinations(L, 2):
                if fc(a) != fc(c): c, d = d, c
                out += [([-x(a, c), x(b, d)], ("cross", a, b, c, d)), ([x(a, c), -x(b, d)], ("cross", a, b, c, d))]
        for (k, f), L in tuck.items():
            for a, b in L:
                for y in cross.get(k, []):
                    c = y[0] if fc(y[0]) == f else y[1]; out += [([-x(a, c), x(b, c)], ("between", a, b, c)), ([x(a, c), -x(b, c)], ("between", a, b, c))]
            for (a, b), (c, d) in itertools.combinations(L, 2):
                for a, b, c, d in ((a, b, c, d), (a, b, d, c), (b, a, c, d), (b, a, d, c)): out.append(([-x(a, c), -x(c, b), -x(b, d)], ("nest", a, b, c, d)))
        return out, n
    def layered(s, shut):
        R, n = s.rules(shut, s.place(shut)); S = Solver(name="cadical153", bootstrap_with=[c for c, _ in R]); r = S.solve(); S.delete(); return r

def proof_facts(s, shut):
    """the path v0..v7 through the centre and the fans x, y, z of v2 and v5 (section 11); raises if any claim fails"""
    at = s.place(shut); nb = {}; ring = s.D.ring
    for e in shut:
        for a in e: nb.setdefault(a, set()).update(e - {a})
    for f in s.F:
        if max(ring[v] for v in f) < max(ring): assert sum(frozenset((f[i], f[i - 1])) in shut for i in range(3)) != 3
    for start in nb[0]:                              # both directions along the path
        path = [0, start]
        while len(path) < 5: n, = nb[path[-1]] - {path[-2]}; path.append(n)
        back = [start, 0]
        while len(back) < 5: n, = nb[back[-1]] - {back[-2]}; back.append(n)
        v = back[:1:-1] + path                       # centre = v[3]
        assert len(v) == 8 and v[3] == 0 and len(set(v)) == 8 and all(ring[w] <= 2 for w in v) and all(at[v[i]] == at[v[i + 3]] for i in range(5))
        fan = lambda c, a, b: next(q[1:-1] for k in range(7) for r in (s.cyc[c], s.cyc[c][::-1]) for q in [[r[(k + i) % 7] for i in range(5)]] if q[0] == a and q[-1] == b)
        A, B = fan(v[2], v[0], v[4]), fan(v[5], v[3], v[7])
        assert [at[w] for w in A] == [at[w] for w in B] and not set(A) & set(B) and all(ring[w] <= 2 for w in A + B)
        for c, L in ((v[2], [v[0], *A, v[4]]), (v[5], [v[3], *B, v[7]])):
            for p, q in zip(L, L[1:]): assert frozenset((p, q)) in s.inner and frozenset((p, q)) not in shut
            for p in L: assert frozenset((p, c)) in s.inner and frozenset((p, c)) not in shut
        assert len({at[w] for w in [v[0], *A, v[4], v[2]]}) == 6

def corner_numbers():
    """w = (x - a) + (x - y) for non-adjacent neighbours a, y of a corner x: smallest w.(x - q) over all neighbours q (unit edges)"""
    d = lambda x, a, b: sum((P[x][i] - P[a][i]) * (P[x][i] - P[b][i]) for i in range(3)) / 4
    N = {x: [q for q in range(12) if near(x, q)] for x in range(12)}
    return min(d(x, a, q) + d(x, y, q) for x in N for a in N[x] for y in N[x] if a != y and not near(a, y) for q in N[x])

if __name__ == "__main__":
    if "proof" in sys.argv:
        s = Sheet(int(sys.argv[1])); n = 0
        for h in s.foldings(0): proof_facts(s, h); n += 1
        print(f"all facts hold on {n} foldings (times 7); corner constant {corner_numbers():.6f}, (3 - sqrt 5)/4 = {(3 - 5 ** .5) / 4:.6f}"); sys.exit()
    s = Sheet(int(sys.argv[1])); t0 = time.time(); R = Counter(s.layered(h) for h in s.foldings(0))
    print(f"{s.D.n} vertices, pleat of the centre fixed (times 7 by symmetry): {sum(R.values())} foldings, layered {R[True]}, impossible {R[False]}, t {time.time() - t0:.0f}")
