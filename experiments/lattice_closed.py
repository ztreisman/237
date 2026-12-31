"""Foldings of the whole {3,7} tiling onto the FCC lattice that repeat: hinge types on a closed surface with seven triangles at every vertex
(closed.py), unrolled over the tiling. Same learning as lattice_learn.py, with the same patterns: a proposal is tested on the disks of 2, 3, ...
RINGS rings around every vertex; what cannot open is shrunk to a pattern and forbidden everywhere.
NONE: this surface has no folding whose disks open. FOUND: all disks up to RINGS rings open.
  python lattice_closed.py GENUS SEED RINGS SECONDS [COVERS]      COVERS: number of times the surface is doubled by a random cover"""
import json, os, random, sys, time
import numpy as np
from pysat.solvers import Solver
import lattice_learn as L
from closed import Closed, surface

class Q:                                    # what places() and broken() need of a tiling
    def __init__(s, C): s.nxt, s.ei, s.flags, s.inner = C.nxt, C.ei, range(C.nf), {e: e for e in range(C.m)}

def double(C, seed):
    """a connected two-sheeted cover: a random cocycle mod 2 that vanishes around every vertex"""
    rnd = random.Random(seed); rows = []
    for v in C.vert:
        r = 0
        for e in C.star(v[0]): r ^= 1 << e
        rows.append(r)
    piv = {}
    for r in rows:
        while r:
            b = r.bit_length() - 1
            if b not in piv: piv[b] = r; break
            r ^= piv[b]
    while True:
        x = [0] * C.m
        for e in range(C.m):
            if e not in piv: x[e] = rnd.randrange(2)
            else: r = piv[e] ^ (1 << e); x[e] = sum(x[i] for i in range(e) if r >> i & 1) % 2
        n = len(C.glue); g = [[None] * 3 for _ in range(2 * n)]
        for t in range(n):
            for i in range(3): u, k = C.glue[t][i]; [g[t + n * h].__setitem__(i, (u + n * (h ^ x[C.edge[t][i]]), k)) for h in (0, 1)]
        seen = {0}; todo = [0]
        while todo:
            for u, _ in g[todo.pop()]:
                if u not in seen: seen.add(u); todo.append(u)
        if len(seen) == 2 * n: return Closed(g)

class Search:
    forbid = L.Learn.forbid
    def __init__(s, C, rings, seed):
        s.C, s.q, s.rnd = C, Q(C), random.Random(seed); s.T = T = L.Tiling(rings); s.trie, s.pat, s.nc, s.act, s.maxlen, s.re = {}, [], 0, 0, 60, {}
        s.sat = Solver(name=os.environ.get("SAT", "glucose4")); W = L.words(); s.nv = 4 * C.m; s.sel = []; at = [[] for _ in C.vert]
        for e in range(C.m): x = [4 * e + k + 1 for k in range(4)]; s.sat.add_clause(x); [s.sat.add_clause([-x[i], -x[j]]) for i in range(4) for j in range(i)]
        for v in range(C.nv):
            sel = list(range(s.nv + 1, s.nv + 1 + len(W))); s.nv += len(W); s.sel.append(sel); s.sat.add_clause(sel); e = C.star(C.vert[v][0])
            for z, w in zip(sel, W): [s.sat.add_clause([-z, 4 * e[i] + w[i] + 1]) for i in range(7)]
            for i in range(7): [s.sat.add_clause([-(4 * e[i] + k + 1)] + [z for z, w in zip(sel, W) if w[i] == k]) for k in range(4)]
        # the disk around each vertex: which edge of the surface lies under each inner edge
        F0 = [int(x) for x in T.D.F[0]]; g = tuple(F0); fl = [g]; par = []; seen = {tuple(sorted(g))}; i = 0; own = {}
        while i < len(fl):
            for c in range(3):
                h = T.step(fl[i], c); e = T.edge(fl[i], c)
                if h is None: continue
                own.setdefault(e, (i, c)); k = tuple(sorted(h))
                if k not in seen: seen.add(k); fl.append(h); par.append((i, c))
            i += 1
        s.edges = list(own); s.maps = []; oi, oc = np.array([own[e] for e in s.edges]).T
        for v in C.vert:
            t, i = v[0]; f = [C.flag(t, (i, (i + 1) % 3, (i + 2) % 3))]
            for j, c in par: f.append(int(C.nxt[c, f[j]]))
            s.maps.append(C.ei[oc, np.array(f)[oi]])
        ring = T.D.ring; s.reg = {r: frozenset(f for f in T.F if max(ring[a] for a in f) <= r) for r in range(2, rings + 1)}; s.red = {r: np.array([k for k, e in enumerate(s.edges) if all(t in s.reg[r] for t in (tuple(sorted((*e, x))) for x in T.on[e]))]) for r in s.reg}; s.fine = set(); s.level = {}
    def tips(s):
        """as in lattice_learn.py: two stars at the tips of a shut hinge must fit"""
        import tips
        C = s.C; W = {w: i for i, w in enumerate(L.words())}; A = tips.S; n = tips.n; wd = [tuple(int(((tips.V[x[i - 1]] - tips.V[x[(i + 1) % 7]]) ** 2).sum()) // 2 for i in range(7)) for x in A]
        if os.path.exists("runs/tips.json"): ok = {int(k): x for k, x in json.load(open("runs/tips.json")).items()}
        else: ok = {g: [[j for j, B in enumerate(A) if tips.fits(x, B, g * n) is not None] for x in A] for g in (1, -1)}; json.dump(ok, open("runs/tips.json", "w"))
        def lits(c, swap):                  # selectors of the star at corner c, whose places 0, 1 are the next two corners of the triangle (swapped if asked)
            v = C.at[c]; k = C.vert[v].index(c); out = []
            for j in range(len(A)):
                w = [0] * 7
                for q in range(7): w[(k + 1 - q if swap else k + q) % 7] = wd[j][q]
                out.append(s.sel[v][W[tuple(w)]])
            return out
        for t in range(len(C.glue)):
            for i in range(3):
                u, k = C.glue[t][i]
                if (t, i) > (u, k): continue
                s.nv += 1; g = s.nv; shut = 4 * C.edge[t][i] + 1; X, Y = lits((t, i), False), lits((u, k), True)
                for j in range(len(A)): s.sat.add_clause([-shut, -g, -X[j]] + [Y[q] for q in ok[1][j]]); s.sat.add_clause([-shut, g, -X[j]] + [Y[q] for q in ok[-1][j]])
    prev = None; talk = 0
    def propose(s):
        t0 = t1 = time.time(); n = 0
        while True:
            n += 1
            if time.time() - t1 > 30: t1 = time.time(); print(f"    proposing: {n} solves, {s.act} patterns in use as {s.nc} clauses, {t1 - t0:.0f} s", flush=True)
            if s.prev is not None: s.sat.set_phases([(1 if s.prev[e] == k else -1) * (4 * e + k + 1) for e in range(s.C.m) for k in range(4)])
            if not s.sat.solve(): return None
            m = s.sat.get_model(); s.prev = [next(k for k in range(4) if m[4 * e + k] > 0) for e in range(s.C.m)]; new = L.broken(s.q, s.trie, s.prev)
            if not new: return s.prev
            for q in new:
                node = s.trie
                for st in map(tuple, s.pat[q]): node = node[st]
                node[None] = -1; s.act += 1
                for c in L.places(s.q, s.pat[q]): s.sat.add_clause(sorted(set(c))); s.nc += 1
    def check(s, h, stop):
        """[] if every disk opens; otherwise new patterns from the smallest disks that do not"""
        T = s.T; h = np.array(h)
        for r in s.reg:
            for stack in (True, False):
                got = []; vs = list(range(s.C.nv)); s.rnd.shuffle(vs)
                for v in vs:
                    if time.time() > stop: return got, r
                    hv = h[s.maps[v]]; key = (r, stack, hv[s.red[r]].tobytes())
                    if key in s.fine: continue
                    hinge = dict(zip(s.edges, hv.tolist())); R = s.reg[r]; pos, _, _ = L.unfold(T, hinge, R); cd = L.conditions(T, sorted(R), pos)
                    if stack: cd = [x for x in cd if len(x[2]) == 2]
                    tr = sorted(R); fast = L.layers(T, tr, pos, cd) if len(R) > (250 if stack else 100) else None; ok, c = L.opens(T, tr, pos, core=True, conds=cd) if fast is None else fast
                    if ok is None: print("    undecided: disk of", r, "rings", flush=True); s.skip = getattr(s, "skip", 0) + 1; s.fine.add(key); continue
                    if ok: s.fine.add(key); continue
                    S = L.connect(T, c, R); S = L.shrink(T, S, hinge, s.rnd, stack) if len(S) <= (100 if stack else 45) else S; _, tree, _ = L.unfold(T, hinge, S)
                    got.append((len(S), s.forbid(tree))); n = f"{'s' if stack else 'f'}{r}"; s.level[n] = s.level.get(n, 0) + 1
                    if not got[-1][1]: s.sat.add_clause([-(4 * e + k + 1) for e, k in enumerate(h.tolist())])       # cannot happen; keeps the loop finite
                    if len(got) >= 6: break
                if got: return got, r
        return [], r

if __name__ == "__main__":
    genus, seed, rings, sec = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); t0 = time.time(); k = 0
    while (C := surface(genus, 1000 * seed + k)) is None: k += 1
    for d in range(int(sys.argv[5]) if len(sys.argv) > 5 else 0): C = double(C, seed + d)
    s = Search(C, rings, seed); tag = f"c{C.nv}_s{seed}"; seen = set()
    if os.environ.get("TIPS"): s.tips()     # a stronger start, but the solver becomes slow on more than 12 vertices; without it these conditions are learned
    sent, n = L.pool(s, tag, 0, seen); tp = last = time.time(); r = 0; deep = {}
    print(f"closed surface: {C.nv} vertices, {C.m} hinges, {n} patterns loaded, t {time.time() - t0:.0f}", flush=True)
    while time.time() - t0 < sec:
        h = s.propose(); r += 1
        if h is None: print(f"NONE: no repeating folding on this surface ({C.nv} vertices, seed {seed}); skipped {getattr(s, 'skip', 0)}, patterns {len(s.pat)}, in use {s.act}, round {r}, reached {deep}, t {time.time() - t0:.0f}", flush=True); break
        got, q = s.check(h, t0 + sec); deep[q] = deep.get(q, 0) + 1
        if not got and time.time() - t0 < sec:
            print(f"FOUND a repeating folding on {C.nv} vertices whose disks open up to {rings} rings, round {r}, t {time.time() - t0:.0f}", flush=True); np.savez(f"runs/closed_{tag}.npz", h=np.array(h), glue=np.array(C.glue)); break
        if time.time() - tp > 15: tp = time.time(); sent, n = L.pool(s, tag, sent, seen)
        if time.time() - last > 30: last = time.time(); print(f"  round {r}: new sizes {[x[0] for x in got]}, failed at rings {deep}, patterns {len(s.pat)}, in use {s.act} as {s.nc} clauses, levels {s.level}, order solver {L.TIMES.count(True)}/{L.TIMES.count(False)}, t {time.time() - t0:.0f}", flush=True)
    L.pool(s, tag, sent, seen); print("end", tag, "t %.0f" % (time.time() - t0), flush=True)
