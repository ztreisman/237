"""Layered FCC foldings of the {3,7} disk by learning forbidden patterns.
A folding is a hinge type on every inner edge: 0 shut, 1 tetra (70.5), 2 octa (109.5), 3 flat (= squared distance of the two tips).
SAT solver: every star is one of the 22 types that can open. Each proposed folding is checked for a first-order opening (z3, exact, the rules
of lattice_layer.py). If a set of triangles cannot open, it is shrunk to a minimal connected one, and that pattern is forbidden at every
place of the tiling. UNSAT = no folding with that many rings opens to first order.
  python lattice_learn.py RINGS SECONDS SEED"""
import json, os, random, sys, time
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

def conditions(T, tris, pos):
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

def opens(T, tris, pos, core=False, conds=None):
    """can these triangles open to first order? With core=True an unsat answer comes with the set of triangles responsible"""
    Z = z3.SolverFor("QF_LRA"); u = {}; U = lambda a: u.setdefault(a, [z3.Real(f"u{a}_{i}") for i in range(3)])
    dot = lambda a, b, d: z3.Sum([d[i] * (U(a)[i] - U(b)[i]) for i in range(3) if d[i]]); L = {t: z3.Bool("t%d_%d_%d" % t) for t in tris} if core else None
    E = {}
    for t in tris:
        for i in range(3): E.setdefault((t[0], t[1]) if i == 0 else (t[0], t[2]) if i == 1 else (t[1], t[2]), []).append(t)
    for (a, b), q in E.items():
        c = dot(a, b, sub(pos[a], pos[b])) == 0
        if core: Z.add(z3.Implies(z3.Or([L[t] for t in q]), c))
        else: Z.add(c)
    if conds is None: conds = conditions(T, tris, pos)
    for t, q, alts in conds:
        c = z3.Or([z3.And([dot(a, b, d) > 0 for a, b, d in alt]) for alt in alts])
        Z.add(z3.Implies(z3.And(L[t], L[q]), c) if core else c)
    r = Z.check([L[t] for t in tris] if core else [])
    if r == z3.sat: return True, (Z.model(), u)
    if r != z3.unsat: raise RuntimeError("z3 unknown")
    if not core: return False, None
    names = {str(L[t]): t for t in tris}; return False, {names[str(x)] for x in Z.unsat_core()}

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
def shrink(T, S, hinge, rnd):
    """remove triangles one by one while the set stays connected and cannot open"""
    S = set(S); again = True
    while again:
        again = False; L = list(S); rnd.shuffle(L)
        for t in L:
            R = S - {t}
            if sum(h in R for h in nbr(T, t)) > 1 and not joined(T, R): continue
            pos, _, _ = unfold(T, hinge, R); tr = sorted(R); cond = conditions(T, tr, pos)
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

def places(T, tree):
    """clauses forbidding the pattern at every place of the disk"""
    out = set()
    for g in T.flags:
        fl = [g]; cl = []
        for i, c, ty in tree:
            h = T.step(fl[i], c)
            if h is None: break
            cl.append(-T.var(T.edge(fl[i], c), ty)); fl.append(h)
        else: out.add(tuple(sorted(cl)))
    return out

def words():
    W, _ = types(); out = set()
    for w in W:
        x = [int(((V[w[i - 1]] - V[w[(i + 1) % 7]]) ** 2).sum()) // 2 for i in range(7)]
        for y in (x, x[::-1]): out |= {tuple(y[(i + s) % 7] for i in range(7)) for s in range(7)}
    return sorted(out)

class Learn:
    def __init__(s, rings, seed, solver="cadical195"):
        s.T = T = Tiling(rings); s.rnd = random.Random(seed); s.sat = Solver(name=solver); s.nv = 4 * len(T.inner); W = words(); s.clauses = set(); s.pat = []
        for e in T.inner:
            x = [T.var(e, ty) for ty in range(4)]; s.sat.add_clause(x); [s.sat.add_clause([-x[i], -x[j]]) for i in range(4) for j in range(i)]
        for v, c in T.cyc.items():
            sel = list(range(s.nv + 1, s.nv + 1 + len(W))); s.nv += len(W); s.sat.add_clause(sel); e = [(min(v, a), max(v, a)) for a in c]
            for z, w in zip(sel, W): [s.sat.add_clause([-z, T.var(e[i], w[i])]) for i in range(7)]
            for i in range(7):
                for ty in range(4): s.sat.add_clause([-T.var(e[i], ty)] + [z for z, w in zip(sel, W) if w[i] == ty])
    def forbid(s, tree):
        new = places(s.T, tree) - s.clauses; s.clauses |= new
        for c in new: s.sat.add_clause(list(c))
        s.pat.append(tree); return len(new)
    def model(s):
        s.sat.set_phases([v if s.rnd.random() < .25 else -v for v in range(1, 4 * len(s.T.inner) + 1)]) if hasattr(s.sat, "set_phases") and s.sat_phase else None
        if not s.sat.solve(): return None
        m = s.sat.get_model(); return {e: next(ty for ty in range(4) if m[4 * k + ty] > 0) for e, k in s.T.inner.items()}
    sat_phase = False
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
        """learn patterns from this folding; [] if it opens as a whole. Larger patches are tested only when all smaller ones open."""
        T = s.T; got = []; pos, _, ok = unfold(T, hinge, T.F); assert ok
        assert all(sum(x * x for x in sub(pos[a], pos[b])) == 2 for a, b in T.on)
        cond = conditions(T, sorted(T.F), pos)
        for level, L in enumerate(s.regions()):
            L = list(L); s.rnd.shuffle(L); used = set()
            for R in L:
                if time.time() > stop: return got, pos
                if R & used: continue
                key = (level, tuple(hinge[e] for e in s.redges(R)), min(R)); 
                if key in s.fine: continue
                cd = [x for x in cond if x[0] in R and x[1] in R]; tr = sorted(R); ok, c = opens(T, tr, pos, conds=cd)
                if ok: s.fine.add(key); s.u = c; continue
                _, c = opens(T, tr, pos, core=True, conds=cd); S = shrink(T, connect(T, c, R), hinge, s.rnd); _, tree, _ = unfold(T, hinge, S)
                got.append((len(S), s.forbid(tree))); used |= S; s.level[level] = s.level.get(level, 0) + 1
            if got: break
        return got, pos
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
    G.fine, G.re, G.level, G.maxlen, G.sat_phase, seen, found = set(), {}, {}, 60, True, set(), 0; sent, n = pool(G, tag, 0, seen); tp = time.time()
    print(f"rings {rings}: {len(T.F)} triangles, {len(T.inner)} hinges, {len(T.cyc)} stars, {n} patterns loaded, {len(G.clauses)} clauses, t {time.time() - t0:.0f}", flush=True); ts = tc = 0
    while time.time() - t0 < sec:
        q = time.time(); h = G.model(); ts += time.time() - q; r += 1
        if h is None: print(f"EXHAUSTED: no folding with {rings} rings opens to first order; {len(G.pat)} patterns, round {r}, t {time.time() - t0:.0f}", flush=True); break
        q = time.time(); got, pos = G.check(h, t0 + sec); tc += time.time() - q
        if not got and time.time() - t0 < sec:
            m, u = G.u; q = lambda x: (lambda y: y.numerator_as_long() / y.denominator_as_long())(m.eval(x, model_completion=True)); n = T.D.n; found += 1
            if found == 1: print(f"FOUND a folding with {rings} rings that opens to first order; {len(G.pat)} patterns, round {r}, t {time.time() - t0:.0f}", flush=True)
            if found <= 20: np.savez(f"{f}_f{found}.npz", X0=np.array([pos[v] for v in range(n)]) / 2 ** .5, U=np.array([[q(x) for x in u[v]] for v in range(n)]))
            G.sat.add_clause([-T.var(e, ty) for e, ty in h.items()])
            if "first" in sys.argv: break
        if time.time() - tp > 15: tp = time.time(); sent, n = pool(G, tag, sent, seen)
        if time.time() - last > 30: last = time.time(); print(f"  round {r}: new sizes {sorted(x[0] for x in got)[:10]}, patterns {len(G.pat)}, clauses {len(G.clauses)}, found {found}, levels {G.level}, sat {ts:.0f}s check {tc:.0f}s, t {time.time() - t0:.0f}", flush=True)
    pool(G, tag, sent, seen); print("patterns", len(G.pat), "found", found, "end t %.0f" % (time.time() - t0), flush=True)
