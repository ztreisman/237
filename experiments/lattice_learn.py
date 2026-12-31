"""Layered FCC foldings of the {3,7} disk by learning forbidden patterns.
A folding is a hinge type on every inner edge: 0 shut, 1 tetra (70.5), 2 octa (109.5), 3 flat (= squared distance of the two tips).
SAT solver: every star is one of the 22 types that can open. Each proposed folding is checked for a first-order opening (z3, exact, the rules
of lattice_layer.py). If a set of triangles cannot open, it is shrunk to a minimal connected one, and that pattern is forbidden at every
place of the tiling. UNSAT = no folding with that many rings opens to first order.
  python lattice_learn.py RINGS SECONDS SEED [first] [START.npz]     START: a folding of fewer rings to begin from; 'first' stops at the first find
Environment COPIES=m: m disjoint sheets with the same folding, lying over the same place. EXHAUSTED then means: no folding holds m such sheets."""
import json, os, random, re, shutil, subprocess, sys, time
from collections import deque
import numpy as np
import z3
from pysat.solvers import Solver
from lattice_stack import V, ADJ, IDX
from lattice_layer import Layer
from lattice_shut import types
from tiling import Disk

def sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
def cross(a, b): return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])
VT = [tuple(int(x) for x in v) for v in V]; TIP = {}
for i in range(12):
    for j in ADJ[i]:
        for k in ADJ[j]:
            if i in ADJ[j]: TIP[VT[j], VT[i], sum(x * x for x in sub(VT[i], VT[k])) // 2] = VT[k]     # edge direction, old tip, type -> new tip

class Tiling:
    def __init__(s, rings):
        D = s.D = Disk(rings); s.F = [tuple(sorted(map(int, f))) for f in D.F]; s.on = {}
        for f in s.F:
            for i in range(3): s.on.setdefault((f[(i + 1) % 3], f[(i + 2) % 3]) if f[(i + 1) % 3] < f[(i + 2) % 3] else (f[(i + 2) % 3], f[(i + 1) % 3]), []).append(f[i])
        s.inner = {e: k for k, e in enumerate(sorted(e for e, t in s.on.items() if len(t) == 2))}
        nx = [{} for _ in range(D.n)]
        for f in D.F:
            for j in range(3): nx[int(f[j])][int(f[(j + 1) % 3])] = int(f[(j + 2) % 3])
        s.cyc = {}
        for v in range(D.n):
            if D.ring[v] < rings:
                c = [next(iter(nx[v]))]
                while len(c) < 7: c.append(nx[v][c[-1]])
                s.cyc[v] = c
        s.flags = [p for f in s.F for p in ((f[0], f[1], f[2]), (f[0], f[2], f[1]), (f[1], f[0], f[2]), (f[1], f[2], f[0]), (f[2], f[0], f[1]), (f[2], f[1], f[0]))]
    def edge(s, g, i): a, b = g[i - 2], g[i - 1]; return (a, b) if a < b else (b, a)
    def step(s, g, i):                       # flag across the edge opposite corner i
        t = s.on[s.edge(g, i)]
        if len(t) < 2: return None
        w = t[0] if t[1] == g[i] else t[1]; return (w, g[1], g[2]) if i == 0 else (g[0], w, g[2]) if i == 1 else (g[0], g[1], w)
    def var(s, e, ty): return 4 * s.inner[e] + ty + 1

def unfold(T, hinge, tris):
    """positions of the vertices of a connected set of triangles, and the tree used: [(parent, corner, type)], with flags"""
    tris = set(tris); g = min(tris); pos = {g[0]: (0, 0, 0), g[1]: VT[0], g[2]: VT[ADJ[0][0]]}; fl = [g]; tree = []; seen = {g}; i = 0
    while i < len(fl):
        g = fl[i]
        for c in range(3):
            h = T.step(g, c)
            if h is None: continue
            k = tuple(sorted(h))
            if k not in tris or k in seen: continue
            ty = hinge[T.edge(g, c)]; a, b = pos[g[c - 2]], pos[g[c - 1]]; t = TIP[sub(b, a), sub(pos[g[c]], a), ty]; pos[h[c]] = (a[0] + t[0], a[1] + t[1], a[2] + t[2])
            seen.add(k); fl.append(h); tree.append((i, c, ty))
        i += 1
    return pos, tree, len(seen) == len(tris)

COPIES = int(os.environ.get("COPIES", 1))        # >1: that many disjoint sheets with the same folding in the same place; vertex a of sheet c is a + c * (number of vertices)
ALIKE = "ALIKE" in os.environ                    # any two of them layered in the same way: enough to exclude, since this can be arranged by choosing among many copies
def conditions(T, tris, pos):
    """pairs of triangles with their alternatives, over all copies; the triangles are named as in the first copy"""
    if COPIES == 1: return pairs(tris, pos)
    n = T.D.n; up = [(a + n * c, b + n * c, d + n * c) for c in range(COPIES) for a, b, d in tris]; P = {a + n * c: p for a, p in pos.items() for c in range(COPIES)}
    if not ALIKE: return [(tuple(a % n for a in t), tuple(a % n for a in q), alts) for t, q, alts in pairs(up, P)]
    both = {}                       # same alternative for every two copies i < j, and for every copy with itself (Ramsey)
    for t, q, alts in pairs(up, P):  # the later copy comes first, and the alternatives of a pair are listed in an order that depends on the places only
        k = (tuple(a % n for a in t), tuple(a % n for a in q), t[0] // n > q[0] // n)
        both[k] = [x + y for x, y in zip(both[k], alts, strict=True)] if k in both else alts
    return [(t, q, alts) for (t, q, _), alts in both.items()]
def pairs(tris, pos):
    """pairs of triangles with their alternatives (rules of lattice_layer.py)"""
    lay = {}; out = []
    for t in tris:
        P = {pos[a]: a for a in t}; near = {q for p in P for q in lay.get(p, ())}
        for q in near:
            Q = {pos[a]: a for a in q}; com = [p for p in P if p in Q]; dif = [p for p in com if P[p] != Q[p]]
            if not dif: continue
            if len(com) == 3:
                x = sorted(P); n = cross(sub(x[1], x[0]), sub(x[2], x[0])); alts = [[(P[p], Q[p], n) for p in dif], [(Q[p], P[p], n) for p in dif]]
            else:
                rel = lambda R, p: tuple(sorted(sub(r, p) for r in R if r != p)); fs = [set(Layer.facets(rel(P, p), rel(Q, p))) for p in dif]
                if len(com) == 2:
                    f = set.intersection(*fs); alts = [[(P[p], Q[p], m) for p in dif] for m in sorted(f)]
                    if not f:
                        p, q_ = com; x = next(r for r in P if r not in com); e = sub(q_, p); n = cross(e, sub(x, p)); m = cross(n, e)
                        alts = [[(P[p], Q[p], m) for p in dif], [(P[p], Q[p], n) for p in dif], [(Q[p], P[p], n) for p in dif]]
                elif fs[0]: alts = [[(P[dif[0]], Q[dif[0]], m)] for m in sorted(fs[0])]
                else: continue
            out.append((t, q, alts))
        for p in P: lay.setdefault(p, []).append(t)
    return out

def opens(T, tris, pos, core=False, conds=None, tries=60):
    """can these triangles open to first order? With core=True an unsat answer comes with the set of triangles responsible.
    (None, None): undecided after so many tries"""
    if conds is None: conds = conditions(T, tris, pos)
    vs = sorted({a + T.D.n * c for t in tris for a in t for c in range(COPIES)}); nm = lambda t: "t%d_%d_%d" % t; w = ["(declare-const u%d_%d Real)" % (a, i) for a in vs for i in range(3)]; E = {}      # SMT-LIB text: far faster than building terms in Python
    if core: w += ["(declare-const %s Bool)" % nm(t) for t in tris]
    for t in tris:
        for e in ((t[0], t[1]), (t[0], t[2]), (t[1], t[2])): E.setdefault(e, []).append(t)
    for (a, b), q in E.items():
        
        for k in range(COPIES): c = "(= %s 0)" % linear(a + T.D.n * k, b + T.D.n * k, sub(pos[a], pos[b])); w.append("(assert (=> (or %s) %s))" % (" ".join(map(nm, q)), c) if core else "(assert %s)" % c)
    if ORDER: w += order(T, tris, pos, conds, nm, core)
    for t, q, alts in conds:
        c = "(or %s)" % " ".join("(and %s)" % " ".join("(> %s 0)" % linear(a, b, d) for a, b, d in alt) for alt in alts) if alts else "false"
        w.append("(assert (=> (and %s %s) %s))" % (nm(t), nm(q), c) if core else "(assert %s)" % c)
    if DUMP: q0 = "\n".join(w)
    for k in range(tries):                    # both solvers now and then get lost for hours: restart in a new order, with growing limits
        lim = 8 * 1.35 ** k      # Yices with the statements in their own order is by far the best on large patches: every other try, always first
        if DUMP and k == 5: open(f"runs/hard_{int(time.time() * 1000)}_{'core' if core else 'plain'}_{len(tris)}.smt2", "w").write(q0 + "\n; ask " + " ".join(map(nm, tris)))
        if YICES and (k % 4 != 3 or COPIES * len(tris) > 60):
            a = yices(w, [nm(t) for t in tris] if core else [], vs, tris, lim, k if k % 2 else 0)
            if a: break
        else:
            a = None; Z = z3.SolverFor("QF_LRA"); Z.set("timeout", int(1000 * lim), "random_seed", k); Z.from_string("\n".join(w)); r = Z.check([z3.Bool(nm(t)) for t in tris] if core else [])
            if r != z3.unknown: break
    else: return None, None
    if k > SLOW[0]: print(f"    slow: {len(tris)} triangles {len(conds)} pairs {'core' if core else 'plain'} tries {k + 1}, {a[0] if a else r}", flush=True)
    if a: return a
    if r == z3.sat: m = Z.model(); q = lambda x: (lambda y: y.numerator_as_long() / y.denominator_as_long())(m.eval(x, model_completion=True)); return True, {a: [q(z3.Real("u%d_%d" % (a, i))) for i in range(3)] for a in vs}
    if r != z3.unsat: raise RuntimeError("z3 unknown")
    if not core: return False, None
    names = {nm(t): t for t in tris}; return False, {names[str(x)] for x in Z.unsat_core()}

ORDER, DUMP = int(os.environ.get("ORDER", 1)), "DUMP" in os.environ
def order(T, tris, pos, conds, nm, core):
    """extra clauses that follow from the rest: 'above' is transitive among triangles in the same place. Booleans b: the first alternative holds"""
    n = T.D.n; w = []; b = {}; at = {}
    for j, (t, q, alts) in enumerate(conds):
        if len(alts) != 2 or {pos[a] for a in t} != {pos[a] for a in q}: continue
        g = "(=> (and %s %s) " % (nm(t), nm(q)) if core else "(=> true "; w.append("(declare-const b%d Bool)" % j)
        for alt, l in zip(alts, ("b%d" % j, "(not b%d)" % j)): w.append("(assert %s(=> %s (and %s))))" % (g, l, " ".join("(> %s 0)" % linear(x, y, d) for x, y, d in alt)))
        for i in range(0, len(alts[0]), 3):
            x, y, _ = alts[0][i]; P, Q = (t, x // n), (q, y // n); b[P, Q] = "b%d" % j; b[Q, P] = "(not b%d)" % j; at.setdefault(frozenset(pos[a] for a in t), set()).update((P, Q))
    seen = set()
    for L in at.values():
        L = sorted(L)
        for x in L:
            for y in L:
                for z in L:
                    if x < y and x < z and y != z and (x, y) in b and (y, z) in b and (z, x) in b:      # no cycle x > y > z > x
                        c = frozenset((b[x, y], b[y, z], b[z, x])); k = (c, frozenset((x[0], y[0], z[0])) if core else 0)
                        if k in seen: continue
                        seen.add(k); f = "(not (and %s))" % " ".join(sorted(c)); w.append("(assert (=> (and %s) %s))" % (" ".join(map(nm, sorted(k[1]))), f) if core else "(assert %s)" % f)
    return w
HURRY = int(os.environ.get("HURRY", 0))       # give up on a folding after so many tries, to look for examples only
def layers(T, tris, pos, conds):
    """layer_order.py on large patches; None (then Yices takes over) if it is not installed or gives up"""
    try: import layer_order
    except ImportError: return None
    r = layer_order.stack_order(sys.modules[__name__], T, tris, pos, conds, limit=LAYER_TIME, lazy=True); TIMES.append(r[0]); return r if r[0] is not None else None
LAYER_TIME, TIMES = int(os.environ.get("LAYER_TIME", 120)), []
YICES = os.environ.get("YICES") or shutil.which("yices-smt2")      # exact as well, and far faster than z3 on large patches
SLOW = [3]
def yices(w, names, vs, tris, lim, k):
    if k: w = [x for x in w if x.startswith("(d")] + random.Random(k).sample([x for x in w if x.startswith("(a")], sum(x.startswith("(a") for x in w))
    head = "(set-option :produce-unsat-assumptions true)\n" if names else ""
    ask = "(check-sat-assuming (%s))" % " ".join(names) if names else "(check-sat)"
    def run(tail): return subprocess.run([YICES], input=head + "(set-logic QF_LRA)\n" + "\n".join(w) + "\n" + ask + tail, capture_output=True, text=True, timeout=lim).stdout
    try: out = run("\n(get-unsat-assumptions)\n" if names else "\n(get-value (%s))\n" % " ".join("u%d_%d" % (a, i) for a in vs for i in range(3)))
    except subprocess.TimeoutExpired: return None
    r = out.split(None, 1)[0] if out.strip() else ""
    if r == "unsat": return False, {t for t, n in zip(tris, names) if n in set(out.replace("(", " ").replace(")", " ").split())} if names else None
    if r != "sat": raise RuntimeError("yices: " + out[:300])
    if names: return True, None
    val = {}                        # values look like 3, (- 3), (/ 1 2), (- (/ 1 2)) or (/ (- 1) 2)
    for m in re.finditer(r"\((u\d+_\d+)\s+((?:[^()]|\((?:[^()]|\([^()]*\))*\))+)\)", out): n = [int(x) for x in re.findall(r"\d+", m[2])]; val[m[1]] = (-1) ** m[2].count("-") * n[0] / (n[1] if len(n) > 1 else 1)
    return True, {a: [val["u%d_%d" % (a, i)] for i in range(3)] for a in vs}

def linear(a, b, d):
    """d . (u_a - u_b)"""
    out = []
    for i in range(3):
        k = d[i]
        if k: x = "(- u%d_%d u%d_%d)" % ((a, i, b, i) if k > 0 else (b, i, a, i)); out.append(x if abs(k) == 1 else "(* %d %s)" % (abs(k), x))
    return "(+ %s 0)" % " ".join(out)

def nbr(T, t): return [tuple(sorted(h)) for h in (T.step(t, c) for c in range(3)) if h]
def connect(T, core, tris):
    """a small connected subset of tris containing core"""
    core = set(core); S = {min(core)}
    while not core <= S:
        q = deque(S); par = {t: None for t in S}
        while q:
            t = q.popleft()
            if t in core and t not in S: break
            for h in nbr(T, t):
                if h in tris and h not in par: par[h] = t; q.append(h)
        while t is not None: S.add(t); t = par[t]
    return S
def shrink(T, S, hinge, rnd, stack=False):
    """remove triangles one by one while the set stays connected and cannot open"""
    S = set(S); again = True
    while again:
        again = False; L = list(S); rnd.shuffle(L)
        for t in L:
            R = S - {t}
            if sum(h in R for h in nbr(T, t)) > 1 and not joined(T, R): continue
            pos, _, _ = unfold(T, hinge, R); tr = sorted(R); cond = conditions(T, tr, pos)
            if stack: cond = [x for x in cond if len(x[2]) == 2]
            if not cond: continue
            ok, c = opens(T, tr, pos, core=True, conds=cond)
            if not ok: S = connect(T, c, R); again = True; break
    return S
def joined(T, R):
    s = [min(R)]; seen = set(s)
    while s:
        for h in nbr(T, s.pop()):
            if h in R and h not in seen: seen.add(h); s.append(h)
    return len(seen) == len(R)

def tables(T):
    """over flags: the flag across the edge opposite corner c, and the index of that edge"""
    if not hasattr(T, "nxt"):
        ix = {g: i for i, g in enumerate(T.flags)}; n = len(ix); T.nxt = np.full((3, n + 1), n, np.int32); T.ei = np.full((3, n + 1), len(T.inner), np.int32)
        for g, i in ix.items():
            for c in range(3):
                h = T.step(g, c)
                if h: T.nxt[c, i] = ix[h]; T.ei[c, i] = T.inner[T.edge(g, c)]
    return len(T.flags)
def places(T, tree):
    """clauses forbidding the pattern at every place of the disk"""
    n = tables(T); fl = [np.arange(n)]; cl = []
    for i, c, ty in tree: cl.append(4 * T.ei[c][fl[i]] + ty + 1); fl.append(T.nxt[c][fl[i]])
    ok = np.all([f < n for f in fl], 0); return {tuple(x) for x in np.unique(np.sort(-np.array(cl).T[ok], 1), axis=0).tolist()} if ok.any() else set()
def broken(T, trie, hinge):
    """numbers of the waiting patterns that this folding contains. trie: patterns by their steps (parent, corner, type), number at the end"""
    n = tables(T); h = np.full(len(T.inner) + 1, 9, np.int8); out = set()
    for e, k in T.inner.items(): h[k] = hinge[e]
    def go(node, fl):
        if node.get(None, -1) >= 0: out.add(node[None])
        by = {}
        for st in node:
            if st is not None: by.setdefault(st[:2], []).append(st)
        for (i, c), sts in by.items():
            k = T.ei[c][fl[i]]; hk = h[k]
            for st in sts:
                m = np.nonzero(hk == st[2])[0]
                if len(m): f = [x[m] for x in fl]; go(node[st], f + [T.nxt[c][f[i]]])
    go(trie, [np.arange(n)]); return out

def words():
    W, _ = types(); out = set()
    for w in W:
        x = [int(((V[w[i - 1]] - V[w[(i + 1) % 7]]) ** 2).sum()) // 2 for i in range(7)]
        for y in (x, x[::-1]): out |= {tuple(y[(i + s) % 7] for i in range(7)) for s in range(7)}
    return sorted(out)

class Learn:
    def __init__(s, rings, seed, solver="glucose4"):
        s.T = T = Tiling(rings); s.rnd = random.Random(seed); s.sat = Solver(name=solver); s.nv = 4 * len(T.inner); W = words(); s.trie = {}; s.pat = []; s.nc = s.act = s.inner_rounds = 0
        for e in T.inner:
            x = [T.var(e, ty) for ty in range(4)]; s.sat.add_clause(x); [s.sat.add_clause([-x[i], -x[j]]) for i in range(4) for j in range(i)]
        s.sel = {}
        for v, c in T.cyc.items():
            sel = s.sel[v] = list(range(s.nv + 1, s.nv + 1 + len(W))); s.nv += len(W); s.sat.add_clause(sel); e = [(min(v, a), max(v, a)) for a in c]
            for z, w in zip(sel, W): [s.sat.add_clause([-z, T.var(e[i], w[i])]) for i in range(7)]
            for i in range(7):
                for ty in range(4): s.sat.add_clause([-T.var(e[i], ty)] + [z for z, w in zip(sel, W) if w[i] == ty])
    def tips(s):
        """stars that cannot sit at the two tips of a shut hinge (tips.py), as clauses; one more variable per hinge: which tip is outside"""
        import tips
        T = s.T; W = {w: i for i, w in enumerate(words())}; A = tips.S; n = tips.n
        wd = [tuple(int(((tips.V[x[i - 1]] - tips.V[x[(i + 1) % 7]]) ** 2).sum()) // 2 for i in range(7)) for x in A]
        ok = {g: [[j for j, B in enumerate(A) if tips.fits(x, B, g * n) is not None] for x in A] for g in (1, -1)}
        def lit(v, a, b, j):                    # the selector at v for star j, whose places 0, 1 are the vertices a, b
            c = T.cyc[v]; i, k = c.index(a), c.index(b); d = 1 if (k - i) % 7 == 1 else -1; w = [0] * 7
            for q in range(7): w[(i + d * q) % 7] = wd[j][q]
            return s.sel[v][W[tuple(w)]]
        for (a, b), k in T.inner.items():
            u, v = T.on[a, b]
            if u not in T.cyc or v not in T.cyc: continue
            s.nv += 1; g = s.nv; shut = T.var((a, b), 0); L = [lit(v, a, b, j) for j in range(len(A))]
            for i in range(len(A)): x = lit(u, a, b, i); s.sat.add_clause([-shut, -g, -x] + [L[j] for j in ok[1][i]]); s.sat.add_clause([-shut, g, -x] + [L[j] for j in ok[-1][i]])
    def forbid(s, tree):
        """remember a pattern. It reaches the solver, at all places, when a proposed folding first contains it: this keeps memory small"""
        node = s.trie
        for st in map(tuple, tree): node = node.setdefault(st, {})
        if None in node: return 0
        node[None] = len(s.pat); s.pat.append(tree); return 1
    def propose(s):
        """a folding without any known forbidden pattern"""
        keep = s.prev if s.bad else None
        while True:
            h = s.model()
            if h is None: return None
            s.prev = keep if keep else h                    # stay near the last checked folding until the known patterns are gone
            new = broken(s.T, s.trie, h)
            if not new: s.prev = h; return h
            s.inner_rounds += 1
            for q in new:
                node = s.trie
                for st in map(tuple, s.pat[q]): node = node[st]
                node[None] = -1; s.act += 1
                for c in places(s.T, s.pat[q]): s.sat.add_clause(c); s.nc += 1
    def model(s):
        """local repair: stay as close to the previous folding as the solver's preferred values allow"""
        if s.prev: s.sat.set_phases([(1 if s.prev.get(e) == ty else -1) * T.var(e, ty) for T in [s.T] for e in T.inner for ty in range(4)])
        S = s.bad; base = s.prev
        while S:                # change only hinges near the triangles that could not open; widen if that is impossible
            for _ in range(1 + s.rnd.randrange(2 + min(s.stall // 15, 4))): S = S | {h for t in S for h in nbr(s.T, t)}
            if len(S) > .6 * len(s.T.F): break
            free = {e for f in S for e in ((f[0], f[1]), (f[0], f[2]), (f[1], f[2]))}
            if s.sat.solve(assumptions=[s.T.var(e, base[e]) for e in s.T.inner if e not in free]): break
        else: S = None
        if not S or len(S) > .6 * len(s.T.F):
            s.wide += 1
            if not s.sat.solve(): return None
        m = s.sat.get_model(); s.prev = {e: next(ty for ty in range(4) if m[4 * k + ty] > 0) for e, k in s.T.inner.items()}; return s.prev
    prev = None; bad = None; wide = big = stall = 0        # stall: rounds in a row that failed only on the whole sheet; repairs widen with it
    def regions(s):
        """patches to test, small first: pairs of neighbouring stars, then 2-ring and 3-ring disks around every vertex, then everything"""
        if hasattr(s, "reg"): return s.reg
        T = s.T; at = {}; [at.setdefault(v, set()).add(f) for f in T.F for v in f]; grow = lambda R: set().union(*(at[v] for f in R for v in f if v in T.cyc)); n = {}
        one = [frozenset(at[a] | at[b]) for a, b in T.inner if a in T.cyc and b in T.cyc]; d1 = {v: at[v] for v in T.cyc}; s.reg = [one]; R = d1
        for r in range(2, max(3, int(max(T.D.ring)))):
            R = {v: grow(R[v]) for v in R}; L = sorted(set(map(frozenset, R.values())), key=len); s.reg.append([x for x in L if not any(x < y for y in L)] if len(L) < 700 else L)
        if s.reg[-1] != [frozenset(T.F)]: s.reg.append([frozenset(T.F)])
        return s.reg
    def check(s, hinge, stop):
        """one sheet first, then two, then all: what fails for few sheets fails for more, and is much quicker to find"""
        global COPIES
        top = COPIES
        try:
            for COPIES in sorted({1, min(2, top), top}):
                got, pos = s.check1(hinge, stop)
                if got: break
        finally: COPIES = top
        return got, pos
    def check1(s, hinge, stop):
        """learn patterns from this folding; [] if it opens as a whole. Larger patches are tested only when all smaller ones open."""
        T = s.T; got = []; s.bad = None; pos, _, ok = unfold(T, hinge, T.F); assert ok
        assert sum(x * x for x in VT[0]) != 2 or all(sum(x * x for x in sub(pos[a], pos[b])) == 2 for a, b in T.on)       # on the FCC lattice
        cond = conditions(T, sorted(T.F), pos)
        two = [x for x in cond if len(x[2]) == 2]           # first the layer order of triangles folded exactly onto each other (most contradictions are of this kind), then all rules
        for stack, level, L in [(True, i, L) for i, L in enumerate(s.regions())] + [(False, i, L) for i, L in enumerate(s.regions())]:
            L = list(L); s.rnd.shuffle(L); used = set(); al = two if stack else cond
            while L:
                if time.time() > stop: return got, pos
                R = L.pop()
                if R & used and len(R) < len(T.F): continue
                key = hash((COPIES, stack, level, tuple(hinge[e] for e in s.redges(R)), min(R)))
                if key in s.fine: continue
                cd = [x for x in al if x[0] in R and x[1] in R and x[0] not in used and x[1] not in used]; tr = sorted(R); fast = layers(T, tr, pos, cd) if COPIES * len(R) > (250 if stack else 100) else None; ok, c = opens(T, tr, pos, conds=cd, tries=3 if used & R else HURRY or 60) if fast is None else fast
                if ok is None:
                    if used & R or used: continue       # only a search for further contradictions: not needed
                    return s.skip(R, hinge), pos
                if ok:
                    if not used & R: s.fine.add(key); s.u = c
                    continue
                ok, c = fast if fast is not None else opens(T, tr, pos, core=True, conds=cd, tries=3 if used & R else HURRY or 60)
                if ok is None:
                    if used: continue
                    return s.skip(R, hinge), pos
                S = connect(T, c, R); S = shrink(T, S, hinge, s.rnd, stack) if len(S) <= (100 if stack else 45) else S; _, tree, _ = unfold(T, hinge, S)
                if len(S) > 30: s.big += 1; t0 = s.rnd.choice(sorted(S)); W = {t0}; [W.update({x for t in W for x in nbr(T, t)}) for _ in range(3)]; s.bad = (s.bad or set()) | W      # no small cause: change something in it
                else: s.bad = (s.bad or set()) | S | s.also(tree, hinge)
                n = f"{COPIES}{'s' if stack else 'f'}{level}"; got.append((len(S), s.forbid(tree))); used |= S; s.level[n] = s.level.get(n, 0) + 1
                if len(R) == len(T.F) and len(got) < 8: L.append(R)          # the whole sheet: look for more contradictions away from this one
            if got: s.stall = s.stall + 1 if level == len(s.regions()) - 1 else s.stall; break
        return got, pos
    skipped = 0; skips = {}
    def skip(s, R, hinge):
        """undecided for too long (HURRY): never propose this patch here again, and give up the claim of exhaustion"""
        s.skipped += 1; s.sat.add_clause([-s.T.var(e, hinge[e]) for e in s.redges(R)]); t0 = s.rnd.choice(sorted(R)); W = {t0}
        for _ in range(4): W |= {x for t in W for x in nbr(s.T, t)}
        s.skips[COPIES, len(R)] = s.skips.get((COPIES, len(R)), 0) + 1
        s.bad = W if s.rnd.random() < .5 else None; return [(0, 0)]         # half of the time go somewhere else altogether
    def also(s, tree, hinge):
        """triangles of all other places where this folding contains the pattern"""
        on = {s.T.var(e, ty) for e, ty in hinge.items()}; out = set(); inv = list(s.T.inner)
        for c in places(s.T, tree):
            if all(-x in on for x in c): out |= {tuple(sorted((*inv[(-x - 1) // 4], t))) for x in c for t in s.T.on[inv[(-x - 1) // 4]]}
        return out
    def redges(s, R):
        if R not in s.re: c = {}; [c.__setitem__(e, c.get(e, 0) + 1) for f in R for e in ((f[0], f[1]), (f[0], f[2]), (f[1], f[2]))]; s.re[R] = sorted(e for e in c if c[e] == 2)
        return s.re[R]

def pool(G, tag, sent, seen):
    """share patterns between processes through files in runs/pool"""
    os.makedirs("runs/pool", exist_ok=True)
    if len(G.pat) > sent:
        f = f"runs/pool/{tag}_{sent}.json"; json.dump(G.pat[sent:], open(f + ".tmp", "w")); os.replace(f + ".tmp", f); seen.add(os.path.basename(f))
    n = 0
    for f in sorted(os.listdir("runs/pool")):
        if f.endswith(".json") and f not in seen:
            seen.add(f)
            for tree in json.load(open("runs/pool/" + f)):
                tree = [tuple(x) for x in tree]
                if len(tree) <= G.maxlen: n += G.forbid(tree) > 0
    return len(G.pat), n

if __name__ == "__main__":
    rings, sec, seed = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]); t0 = time.time(); G = Learn(rings, seed); T = G.T; r = 0; tag = f"r{rings}_s{seed}"; f = f"runs/learn_{tag}"; last = 0
    G.tips() if "notips" not in sys.argv else None; G.fine, G.re, G.level, G.maxlen, seen, found = set(), {}, {}, 60, set(), 0; sent, n = pool(G, tag, 0, seen); tp = time.time()
    print(f"rings {rings}: {len(T.F)} triangles, {len(T.inner)} hinges, {len(T.cyc)} stars, {n} patterns loaded, t {time.time() - t0:.0f}", flush=True); ts = tc = 0
    for p in sys.argv[4:]:
        if p.endswith(".npz"):
            X = np.rint(np.load(p)["X0"] * 2 ** .5).astype(int); G.prev = {e: int(((X[t[0]] - X[t[1]]) ** 2).sum()) // 2 for e, t in T.on.items() if len(t) == 2 and max(*e, *t) < len(X)}
    if not G.prev: G.prev = {e: G.rnd.randrange(4) for e in T.inner}
    while time.time() - t0 < sec:
        q = time.time(); old = G.prev; h = G.propose(); ts += time.time() - q; r += 1
        if h is None and G.skipped: print("nothing left, but", G.skipped, "foldings were skipped: no conclusion", flush=True); break
        if h is None: print(f"EXHAUSTED: no folding with {rings} rings opens to first order; {len(G.pat)} patterns, round {r}, t {time.time() - t0:.0f}", flush=True); break
        ch = sum(h[e] != old.get(e) for e in h); q = time.time(); got, pos = G.check(h, t0 + sec); tc += time.time() - q
        if not got and time.time() - t0 < sec:
            n = T.D.n; found += 1
            if found == 1: print(f"FOUND a folding with {rings} rings that opens to first order; {len(G.pat)} patterns, round {r}, t {time.time() - t0:.0f}", flush=True)
            if found <= 20: np.savez(f"{f}_f{found}.npz", X0=np.array([pos[v] for v in range(n)]) / 2 ** .5, U=np.array([G.u[v] for v in range(n * COPIES)]))
            G.sat.add_clause([-T.var(e, ty) for e, ty in h.items()])
            if "first" in sys.argv: break
        if time.time() - tp > 15: tp = time.time(); sent, n = pool(G, tag, sent, seen)
        if time.time() - last > 30: last = time.time(); print(f"  round {r}: changed {ch} of {len(h)}, new sizes {sorted(x[0] for x in got)[:10]}, patterns {len(G.pat)}, in use {G.act} as {G.nc} clauses, found {found}, levels {G.level}, wide {G.wide}, big {G.big}, skipped {G.skips}, order solver {TIMES.count(True)}/{TIMES.count(False)}/{TIMES.count(None)}, sat {ts:.0f}s check {tc:.0f}s, t {time.time() - t0:.0f}", flush=True)
    pool(G, tag, sent, seen); print("patterns", len(G.pat), "found", found, "end t %.0f" % (time.time() - t0), flush=True)
