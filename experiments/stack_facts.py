"""The finite facts behind the bound for lattice foldings (../theory/parity_lemma.md, section 15), in exact arithmetic.
  python stack_facts.py [facts]      facts: any of stars, flat, strips, overlap, ball, again, count (default: all; two minutes with Yices, YICES=path/to/yices-smt2)
A folding opens if a displacement u, with (u_a - u_b).(X_a - X_b) = 0 on the edges, makes all gaps of X + h u of order h. For two different points of the
patch with the same image x, in triangles t and t', this means: w(x) = u - u' is not in K = cone(t' - x) - cone(t - x). The programs ask this only at corners
and in the middle of common edges. So 'does not open' is proved for every opening, whatever happens elsewhere."""
import collections, functools, itertools, json, multiprocessing, os, shutil, subprocess, sys, time
from math import gcd
from pysat.solvers import Solver
import lattice_learn as L

YICES = os.environ.get("YICES") or shutil.which("yices-smt2")
STARS = {"A": (1, 2, 1, 2, 1, 3, 3), "B": (1, 2, 2, 3, 3, 2, 2), "C": (1, 2, 3, 2, 3, 3, 3), "D": (1, 2, 3, 3, 3, 3, 2), "P": (0, 0, 2, 3, 1, 3, 2), "Q": (0, 0, 1, 3, 2, 2, 3), "R": (0, 0, 2, 2, 3, 1, 3)}      # hinges around the vertex: 0 shut, 1 70.5 degrees, 2 109.5, 3 flat
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def neg(a): return tuple(-x for x in a)
def prim(a): g = functools.reduce(gcd, map(abs, a)); return tuple(x // g for x in a)
turns = lambda w: sorted({tuple(y[(i + s) % 7] for i in range(7)) for y in (w, w[::-1]) for s in range(7)})
canon = lambda w: turns(w)[0]
edge = lambda a, b: (a, b) if a < b else (b, a)

@functools.lru_cache(None)
def outside(gens):
    """vectors m such that x is outside the closed cone spanned by gens exactly when m.x > 0 for one of them; None if the cone is everything"""
    out = set()
    for a, b in itertools.combinations(gens, 2):
        n = L.cross(a, b)
        if any(n): out |= {prim(m) for m in (n, neg(n)) if all(dot(m, g) <= 0 for g in gens)}
    for n in [m for m in out if all(dot(m, g) == 0 for g in gens)][:1]:          # a flat cone: also its sides within the plane
        out |= {prim(m) for g in gens for m in (L.cross(n, g), neg(L.cross(n, g))) if all(dot(m, h) <= 0 for h in gens)}
    return tuple(sorted(out)) or None

def conditions(tris, pos, copies):
    """[(t, copy, t', copy', name, alternatives)]; an alternative is a list of linear forms [(vertex of a copy, vector), ...] that must all be > 0"""
    T = [(t, c) for c in range(copies) for t in tris]; at = {}; out = []
    for i, (t, c) in enumerate(T):
        P = {pos[a]: a for a in t}
        for j in sorted({j for p in P for j in at.get(p, ())}):
            q, d = T[j]; Q = {pos[a]: a for a in q}; com = sorted(p for p in P if p in Q); dif = [p for p in com if (P[p], c) != (Q[p], d)]
            if not dif: continue
            w = lambda p, m: [((P[p], c), m), ((Q[p], d), neg(m))]
            if len(com) == 3: n = L.cross(L.sub(com[1], com[0]), L.sub(com[2], com[0])); out.append((t, c, q, d, "same place", [[w(p, n) for p in dif], [w(p, neg(n)) for p in dif]])); continue
            K = lambda p: outside(tuple(sorted({L.sub(r, p) for r in Q if r != p} | {L.sub(p, r) for r in P if r != p}))) or ()
            out += [(t, c, q, d, p, [[w(p, m)] for m in K(p)]) for p in dif]
            if len(com) == 2 == len(dif): p, r = com; assert set(K(p)) == set(K(r)); out.append((t, c, q, d, "middle", [[w(p, m) + w(r, m)] for m in K(p)]))
        for p in P: at.setdefault(p, []).append(i)
    return out

def opens(tris, pos, copies=1, alike=False):
    """do that many disjoint copies of the patch, all in the same place, open together? alike: every copy is layered in the same way inside itself"""
    tris = sorted(tris); vs = sorted({(a, c) for t in tris for a in t for c in range(copies)}); name = lambda v, i: "u%d_%d_%d" % (*v, i); k = 0; choice = {}
    lin = lambda form: "(+ 0 %s)" % " ".join("(* %s %s)" % (x if x >= 0 else "(- %d)" % -x, name(v, i)) for v, m in form for i, x in enumerate(m) if x); w = ["(declare-const %s Real)" % name(v, i) for v in vs for i in range(3)]
    for a, b in {e for t in tris for e in itertools.combinations(t, 2)}: d = L.sub(pos[a], pos[b]); w += ["(assert (= %s 0))" % lin([((a, c), d), ((b, c), neg(d))]) for c in range(copies)]
    for t, c, q, d, key, alts in conditions(tris, pos, copies):
        A = ["(and %s)" % " ".join("(> %s 0)" % lin(f) for f in x) for x in alts]
        if not A: return False
        if alike and c == d and copies > 1:
            if (t, q, key) not in choice: z = choice[t, q, key] = ["b%d_%d" % (k, i) for i in range(len(A))]; k += 1; w += ["(declare-const %s Bool)" % x for x in z] + ["(assert (or %s))" % " ".join(z)]
            w += ["(assert (=> %s %s))" % x for x in zip(choice[t, q, key], A)]
        else: w.append("(assert (or %s))" % " ".join(A))
    text = "(set-logic QF_LRA)\n" + "\n".join(w)
    if YICES: r = subprocess.run([YICES], input=text + "\n(check-sat)\n", capture_output=True, text=True).stdout.strip()
    else: import z3; z = z3.SolverFor("QF_LRA"); z.from_string(text); r = str(z.check())
    if r not in ("sat", "unsat"): raise RuntimeError(r[:300])
    return r == "sat"

def lay(T, h, tris):
    """positions from the hinges h (only some edges need one)"""
    g = min(tris); pos = {g[0]: (0, 0, 0), g[1]: L.VT[0], g[2]: L.VT[L.ADJ[0][0]]}; fl = [g]; seen = {g}
    for g in fl:
        for c in range(3):
            q = T.step(g, c)
            if q is None or T.edge(g, c) not in h or tuple(sorted(q)) not in tris or tuple(sorted(q)) in seen: continue
            a, b = pos[g[c - 2]], pos[g[c - 1]]; pos[q[c]] = tuple(x + y for x, y in zip(a, L.TIP[L.sub(b, a), L.sub(pos[g[c]], a), h[T.edge(g, c)]])); seen.add(tuple(sorted(q))); fl.append(q)
    assert len(seen) == len(tris); return pos
def data(name): return json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", name)))
def flags(T, p, g):
    """the pattern p, a list of steps (from which flag, across the edge opposite which corner, hinge there), starting with the flag g"""
    fl = [g]
    for i, c, _ in p: fl.append(T.step(fl[i], c)); assert fl[-1], "the tiling is too small"
    return fl
def patch(T, p):
    fl = flags(T, p, min(g for g in T.flags if 0 in g)); X = {tuple(sorted(g)) for g in fl}; return X, lay(T, {T.edge(fl[i], c): ty for i, c, ty in p}, X), fl
def steps(T, h, tris):
    """the inverse of patch"""
    fl = [min(tris)]; seen = {fl[0]}; p = []
    for i, g in enumerate(fl):
        for c in range(3):
            q = T.step(g, c)
            if q and T.edge(g, c) in h and tuple(sorted(q)) in tris - seen: seen.add(tuple(sorted(q))); fl.append(q); p.append((i, c, h[T.edge(g, c)]))
    return tuple(p)
def excluded(T, stars, pats):
    """does every folding of T with these stars contain one of the patterns?"""
    W = [w for x in stars for w in turns(STARS[x])]; s = Solver(name="cadical153"); nv = 4 * len(T.inner)
    for e in T.inner: x = [T.var(e, ty) for ty in range(4)]; s.add_clause(x); [s.add_clause([-x[i], -x[j]]) for i in range(4) for j in range(i)]
    for v, c in T.cyc.items():
        sel = list(range(nv + 1, nv + 1 + len(W))); nv += len(W); s.add_clause(sel); [s.add_clause([-z, T.var(edge(v, c[i]), w[i])]) for z, w in zip(sel, W) for i in range(7)]
    some = s.solve(); [s.add_clause(list(c)) for p in pats for c in L.places(T, p)]; return some and not s.solve()
def star(T, *vs): return {tuple(sorted((v, T.cyc[v][i - 1], T.cyc[v][i]))) for v in vs for i in range(7)}
def walks():
    """closed walks of seven steps of 60 degrees: all foldings of a star, up to turning and reversing the labels"""
    out = collections.defaultdict(set)
    def go(w):
        if len(w) < 7: [go(w + (x,)) for x in L.ADJ[w[-1]]]
        elif w[0] in L.ADJ[w[6]]: out[canon(tuple(sum(x * x for x in L.sub(L.VT[w[i - 1]], L.VT[w[(i + 1) % 7]])) // 2 for i in range(7)))].add(turns(w)[0])
    [go((a,)) for a in range(12)]; return out

def stars():
    """F1: the star types that open, and those of which two copies open together"""
    T = L.Tiling(1); c = T.cyc[0]; F = star(T, 0); one, two = [], []; W = walks()
    for w in sorted(W):
        pos = lay(T, {edge(0, c[i]): w[i] for i in range(7)}, F)
        if opens(F, pos): one.append(w); two += [w] if opens(F, pos, 2) else []; three = opens(F, pos, 3, True) if two[-1:] == [w] else None; n = len({frozenset(pos[a] for a in t) for t in F})
        if two[-1:] == [w]: print("   type", {canon(y): x for x, y in STARS.items()}[w], w, "different places", n, "three alike copies", three)
    assert set(two) == {canon(w) for w in STARS.values()}; print(f"F1: {len(W)} foldings of a star, {len(one)} open, two copies of any kind only for {len(two)}", flush=True); return one

def flat():
    """F2: every folding of three rings with stars A, B, C, D only contains one of 42 patterns of which no two copies open together"""
    pats = data("stack_patterns.json"); D = L.Tiling(6); assert excluded(L.Tiling(3), "ABCD", pats) and not any(opens(*patch(D, p)[:2], 2) for p in pats)
    print(f"F2: foldings of three rings without a pleat all contain one of {len(pats)} patterns of {min(map(len, pats)) + 1} to {max(map(len, pats)) + 1} triangles; none of these opens twice in one place", flush=True)

def strips():
    """F3: pleated stars in a row along a pleat; which rows open, and which open twice. A pleat goes on in a zigzag, because a triangle with three shut hinges does not open"""
    assert not opens(*patch(L.Tiling(3), ((0, 0, 0), (0, 1, 0), (0, 2, 0)))[:2])
    T = L.Tiling(4); v = [0, T.cyc[0][0], T.cyc[0][1]]
    while len(v) < 6: a, b, d = v[-3:]; t = T.on[edge(b, d)]; v.append(t[0] if t[1] == a else t[1])
    kinds = [(x + s, w) for x in "PQR" for s, w in (("", STARS[x]), ("'", (0, 0) + STARS[x][:1:-1])) if not (s and w == STARS[x])]
    for k in (2, 3, 4):
        F = star(T, *v[1:k + 1]); one, two, bad = [], [], []
        for row in itertools.product(kinds, repeat=k):
            h = {}; ok = True
            for x, a, b, (_, w) in zip(v[1:], v, v[2:], row):
                c = T.cyc[x]; i = c.index(a); d = 1 if c[(i + 1) % 7] == b else -1
                for q in range(7): ok &= h.setdefault(edge(x, c[(i + d * q) % 7]), w[q]) == w[q]
            if not ok: continue
            pos = lay(T, h, F)
            if opens(F, pos): one.append(row); (two if opens(F, pos, 2) else bad).append(row if opens(F, pos, 2) else steps(T, h, F))
            if k == 3 and row[1][0] != "P": assert not opens(F, pos, 2)
        rows = bad if k == 3 else [] if k == 2 else rows
        print(f"F3: {k} pleated stars in a row: {len(one)} foldings open, twice only", " ".join("-".join(n for n, _ in r) for r in two), flush=True)
        if k > 2: assert [[n for n, _ in r] for r in two] == [["P"] * k]
    return rows

def overlap(one):
    """F4: two stars of a type outside F1 with the same image are disjoint (their centres are at distance 2 otherwise)"""
    T = L.Tiling(4); nb = set(T.cyc[0]); far = sorted({y for a in nb for y in T.cyc[a]} - {0} - nb); com = {w: nb & set(T.cyc[w]) for w in far}; first = {n: min(min(c) for c in com.values() if len(c) == n) for n in (1, 2)}; tried = 0
    for k in one:
        if k in {canon(w) for w in STARS.values()}: continue
        for w in far:
            if min(com[w]) != first[len(com[w])]: continue                       # the others are turned copies
            for a in turns(k):
                pos = lay(T, {edge(0, T.cyc[0][i]): a[i] for i in range(7)}, star(T, 0)); im = [pos[x] for x in T.cyc[0]]
                for r, d in itertools.product(range(7), (1, -1)):
                    P = {**pos, w: pos[0]}
                    if any(P.setdefault(x, im[(r + d * i) % 7]) != im[(r + d * i) % 7] for i, x in enumerate(T.cyc[w])): continue
                    tried += 1; assert not opens(star(T, 0, w), P)
    print(f"F4: {tried} ways for two such stars with one image to overlap, none opens", flush=True)

def ball():
    """F5: every folding of seven rings with stars P, A, B, C, D only contains one of these patterns, and none of them opens twice in one place"""
    pats = data("ball_patterns.json"); D = L.Tiling(8); two = []
    for p in pats:
        X, pos, _ = patch(D, p)
        if opens(X, pos): assert not opens(X, pos, 2); two.append(p)
    assert excluded(L.Tiling(7), "PABCD", pats); print(f"F5: foldings of seven rings with stars P, A, B, C, D only all contain one of {len(pats)} patterns of up to {max(map(len, pats)) + 1} triangles; {len(pats) - len(two)} of these do not open, the other {len(two)} do not open twice in one place", flush=True); return two

def overlaps(D, p):
    """unions of two different placements of a pattern that have the same image and share a vertex, which is put at the centre: [(triangles, positions)]"""
    X, pos, fl = patch(D, p); back = {i + 1: (a, c) for i, (a, c, _) in enumerate(p)}; where = {}; out = []; [where.setdefault(g[k], (i, k)) for i, g in enumerate(fl) for k in range(3)]; names = list(where); num = {v: n for n, v in enumerate(names)}
    def place(n, g):
        """vertices, in the order of names, when vertex n sits where g has it"""
        i = where[names[n]][0]
        while i: i, c = back[i]; g = D.step(g, c); assert g, "the tiling is too small"
        at = {}; gl = flags(D, p, g); [at.setdefault(num[v], w) for f, h in zip(fl, gl) for v, w in zip(f, h)]; return gl, [at[m] for m in range(len(names))]
    def around(k):
        c = D.cyc[0]; out = []
        for a, b in [(c[i - 1], c[i]) for i in range(7)] + [(c[i], c[i - 1]) for i in range(7)]: g = [a, b]; g.insert(k, 0); out.append(tuple(g))
        return out
    for y, v in enumerate(names):
        gl, at = place(y, around(where[v][1])[0]); P = dict(zip(at, (pos[n] for n in names))); Y = {tuple(sorted(g)) for g in gl}
        for x, w in enumerate(names):
            if pos[w] != pos[v]: continue
            for g in around(where[w][1]):
                hl, bt = place(x, g); Z = {tuple(sorted(h)) for h in hl}; Q = dict(zip(bt, (pos[n] for n in names)))
                if Z != Y and all(P.get(a, q) == q for a, q in Q.items()) and min(m for m, a in enumerate(at) if a in Q) == y: out.append((Y | Z, {**P, **Q}))
    return out
def fits(p): U = overlaps(fits.D, p); return len(U), sum(opens(X, pos) for X, pos in U)
def again(pats):
    """F6: two different placements with the same image do not open either if they overlap. So every image is used at most once in an opening."""
    fits.D = L.Tiling(9)
    with multiprocessing.get_context("fork").Pool(min(8, os.cpu_count())) as pool: r = pool.map(fits, pats, 1)
    assert not any(b for _, b in r); print(f"F6: {sum(a for a, _ in r)} ways for two placements of one of these {len(pats)} patterns (the two rows of F3 among them) to overlap with the same image, none opens", flush=True)

def count(pats=61):
    """how large must n be for a ball of R rings with stars of the types of F1 only, and for one without the patterns?"""
    W = walks(); good = {canon(w) for w in STARS.values()}; one = {w for w in W if w in good} | set(stars()); bad = sum(len(W[w]) for w in one - good); P = lambda n: (10 * n ** 3 + 15 * n ** 2 + 11 * n + 3) // 3; dist = {(0, 0, 0)}
    for k in range(1, 7): dist |= {tuple(x + y for x, y in zip(p, g)) for p in dist for g in L.VT}; assert len(dist) == P(k)
    s = [1, 7, 21]; [s.append(3 * s[-1] - s[-2]) for _ in range(60)]; V = list(itertools.accumulate(s)); assert V[:8] == [1, 8, 29, 85, 232, 617, 1625, 4264]
    print(f"Count: {bad} images of the other types at a lattice point, each used at most once. Every opening of n rings contains a ball of R rings with stars of the seven types only:", ", ".join(f"R={R} for n>={next(n for n in range(R + 1, 60) if V[n - R] > bad * P(n - 1) * V[R - 1])}" for R in range(3, 11)))
    N = next(n for n in range(9, 60) if V[n - 8] > bad * P(n - 1) * V[7] + 48 * pats * P(n) * V[8]); print(f"    For n >= {N} also a ball of 8 rings with none of the {pats} patterns. Its inner 7 rings have stars P, A, B, C, D only (F3), which F5 excludes. So no folding of {N} rings opens.", flush=True)

if __name__ == "__main__":
    t0 = time.time(); ask = sys.argv[1:] or ["stars", "flat", "strips", "overlap", "ball", "again", "count"]; one = stars() if {"stars", "overlap"} & set(ask) else None; rows = strips() if {"strips", "again"} & set(ask) else []; two = ball() if {"ball", "again"} & set(ask) else []
    if "flat" in ask: flat()
    if "overlap" in ask: overlap(one)
    if "again" in ask: again(rows + two)
    if "count" in ask: count(*([len(rows + two)] if "again" in ask else []))
    print(f"all confirmed in {time.time() - t0:.0f} s")
