"""Layer order of the triangles of a folding that touch (all conditions of lattice_learn.py, or some of them), for one or several sheets.
A SAT solver proposes who is above whom. A proposal fails exactly when positive multiples of its rows d.(u_a - u_b) > 0 and multiples of edge equations
e.(u_a - u_b) = 0 add up to nothing. Corners of that dual linear program are minimal contradictions; many are found per proposal.
Floating point only guides the search: contradictions used in an 'impossible' answer are checked exactly (Fractions), and a possible order comes
with a displacement whose margins are checked. Needs highspy."""
import time
from fractions import Fraction
import numpy as np, scipy.sparse as sp, highspy
from pysat.solvers import Solver
OK, NO, inf = highspy.HighsModelStatus.kOptimal, highspy.HighsModelStatus.kInfeasible, highspy.kHighsInf

def prim(d): g = int(np.gcd.reduce([abs(int(x)) for x in d])); return tuple(int(x) // g for x in d)
def matrix(X, N):
    """one row d.(u_a - u_b) per entry (a, b, d)"""
    v = np.array([[*d, *(-x for x in d)] for _, _, d in X], float).ravel(); c = np.array([[3 * a, 3 * a + 1, 3 * a + 2, 3 * b, 3 * b + 1, 3 * b + 2] for a, b, _ in X]).ravel()
    M = sp.csr_matrix((v, (np.repeat(np.arange(len(X)), 6), c)), (len(X), N)); M.eliminate_zeros(); return M
def run(h):
    h.run(); st = h.getModelStatus()
    for strat, pre in ((1, "off"), (4, "off"), (1, "on"), (4, "on")):
        if st in (OK, NO): break
        h.clearSolver(); h.setOptionValue("simplex_strategy", strat); h.setOptionValue("presolve", pre); h.run(); st = h.getModelStatus()
    h.setOptionValue("simplex_strategy", 1); h.setOptionValue("presolve", "off"); return st
def exact(rows, edges):
    """is there y > 0 on all rows and z on edges with sum = 0? Gauss elimination over the rationals; needs a one-dimensional solution space on the rows"""
    cols = rows + edges; eq = {}
    for j, (a, b, d) in enumerate(cols):
        for i in range(3):
            if d[i]: eq.setdefault((a, i), {})[j] = Fraction(d[i]); eq.setdefault((b, i), {})[j] = Fraction(-d[i])
    piv = {}
    for r in eq.values():
        r = dict(r)
        while r:
            j = max(r)                      # eliminate edges first (they have the larger numbers)
            if j not in piv: c = r[j]; piv[j] = {k: x / c for k, x in r.items()}; break
            c = r[j]; p = piv[j]
            for k, x in p.items():
                y = r.get(k, 0) - c * x
                if y: r[k] = y
                else: r.pop(k, None)
    free = [j for j in range(len(rows)) if j not in piv]
    if len(free) != 1: return False
    val = {free[0]: Fraction(1)}
    for j in range(len(cols)):
        if j in piv: val[j] = -sum(x * val[k] for k, x in piv[j].items() if k != j)
        elif j not in val: val[j] = Fraction(0)
    return all(val[j] > 0 for j in range(len(rows)))

def order(edges, conds, N, limit=60, tries=4, seed=0, log=False, start=None):
    """edges: [(a, b, e, triangles containing it)], conds: [(t, q, alternatives)], an alternative being rows that must all hold. Returns
    (True, u), (False, triangles that already contradict each other) or (None, None) when out of time.
    start: which conditions to impose at first (True/False each); others are added when the displacement found breaks them"""
    rnd = np.random.default_rng(seed); t0 = time.time(); row = {}; R = []; A = []
    def rid(a, b, d):
        d = prim(d); k = (a, b, d) if a < b else (b, a, tuple(-x for x in d))
        if k not in row: row[k] = len(R); R.append(k)
        return row[k]
    for t, q, al in conds: A.append([sorted({rid(*r) for r in x}) for x in al])
    for a, b, d in list(R): rid(b, a, d)
    V = np.arange(1, len(R) + 1); nv = len(R)              # a row and its opposite are separate variables: both may fail, when the edges force the value 0
    sat = Solver(name="cadical153"); assume = []; why = {}
    for i, (a, b, d) in enumerate(R):
        j = row[a, b, tuple(-x for x in d)]
        if i < j: sat.add_clause([-int(V[i]), -int(V[j])])
    live = [False] * len(A)
    def impose(k):
        nonlocal nv
        t, q, _ = conds[k]; x = A[k]; live[k] = True; nv += 1; s = nv; assume.append(s); why[s] = {t, q}; sel = []
        for y in x:
            if len(y) == 1: sel.append(int(V[y[0]]))
            else: nv += 1; sel.append(nv); [sat.add_clause([-nv, int(V[i])]) for i in y]
        sat.add_clause([-s] + sel)
    for k in range(len(A)):
        if start is None or start[k]: impose(k)
    by = {}; [by.setdefault(k[:2], []).append(k[2]) for k in R]; nb = {}; lit = lambda a, b, d: int(V[row[(a, b, d) if a < b else (b, a, tuple(-x for x in d))]])
    for (a, b), D in by.items():                       # transitivity, exact by itself
        for d in D: nb.setdefault((a, d), set()).add(b); nb.setdefault((b, d), set()).add(a)
    for (a, b), D in by.items():
        for d in D:
            for c in nb[a, d] & nb[b, d]:
                if c > b: sat.add_clause([-lit(a, b, d), -lit(b, c, d), -lit(c, a, d)])
    nr, E = len(R), [e[:3] for e in edges]; M = sp.vstack([matrix(R + E, N).T, sp.csr_matrix(np.r_[np.ones(nr), np.zeros(len(E))][None])]).tocsc()
    h = highspy.Highs(); [h.setOptionValue(k, x) for k, x in (("output_flag", False), ("presolve", "off"), ("threads", 1))]; lp = highspy.HighsLp(); lp.num_col_ = nr + len(E); lp.num_row_ = N + 1
    lp.col_cost_ = np.r_[rnd.random(nr) + .2, np.zeros(len(E))]; lp.col_lower_ = np.r_[np.zeros(nr), np.full(len(E), -inf)]; lp.col_upper_ = np.r_[np.zeros(nr), np.full(len(E), inf)]
    lp.row_lower_ = lp.row_upper_ = np.r_[np.zeros(N), 1.]; lp.a_matrix_.format_ = highspy.MatrixFormat.kColwise; lp.a_matrix_.start_ = M.indptr; lp.a_matrix_.index_ = M.indices; lp.a_matrix_.value_ = M.data; h.passModel(lp)
    cur = np.zeros(nr, bool); good = None; found = {}; rounds = 0; Mr = None
    def cols(ix, on): len(ix) and h.changeColsBounds(len(ix), np.asarray(ix, np.int32), np.zeros(len(ix)), np.full(len(ix), inf if on else 0.))
    def learn():
        """the contradiction at the current corner, as a clause with a switch"""
        nonlocal nv
        x = np.array(h.getSolution().col_value); ix = tuple(np.nonzero(x[:nr] > 1e-7)[0]); ez = np.nonzero(abs(x[nr:]) > 1e-9)[0]
        if ix and ix not in found: nv += 1; found[ix] = nv; assume.append(nv); why[nv] = (ix, ez); sat.add_clause([-nv] + [-int(V[i]) for i in ix])
        return ix
    while time.time() - t0 < limit:
        if good is not None: sat.set_phases([int(v) if g else -int(v) for v, g in zip(V, good)])
        if not sat.solve(assumptions=assume):
            T = set()
            for s in sat.get_core() or []:
                w = why[s]
                if isinstance(w, set): T |= w; continue
                if not exact([R[i] for i in w[0]], [E[j] for j in w[1]]): return None, None
                T.update(edges[j][3][0] for j in w[1])
            # the core names clauses and rows; transitivity and signs need no triangles of their own. Rows must come from pairs inside the patch:
            for s in sat.get_core() or []:
                if not isinstance(why[s], set):
                    for i in why[s][0]: T.update(home(conds, A, i))
            return False, T
        mod = sat.get_model(); mod += [-1] * (len(V) - len(mod)); need = np.zeros(nr, bool)
        for k, x in enumerate(A):
            if live[k]: need[next(y for y in x if all(mod[i] > 0 for i in y))] = True
        cols(np.nonzero(cur & ~need)[0], 0); cols(np.nonzero(need & ~cur)[0], 1); cur = need.copy(); rounds += 1; new = 0
        while time.time() - t0 < limit:
            st = run(h)
            if st != OK: break
            full = ix = learn(); new += 1
            if not ix: return None, None
            if len(ix) > 6 and tries:            # shorter ones around some of its rows: y_i = 1, least total weight
                h.changeRowsBounds(1, np.array([N], np.int32), np.array([-inf]), np.array([inf]))
                for i in rnd.choice(full, min(tries, len(full)), replace=False):
                    i = np.array([i], np.int32); h.changeColsBounds(1, i, np.ones(1), np.ones(1))
                    if run(h) == OK: z = learn(); ix = min(ix, z, key=len) if z else ix
                    h.changeColsBounds(1, i, np.zeros(1), np.array([inf]))
                h.changeRowsBounds(1, np.array([N], np.int32), np.ones(1), np.ones(1))
            cols(ix, 0); cur[list(ix)] = False
        good = cur if good is None or new else good
        if log: print(f"   round {rounds}: {new} contradictions, {len(found)} in all, t {time.time() - t0:.1f}", flush=True)
        if not new:
            u = primal(E, [R[i] for i in np.nonzero(need)[0]], N)
            if u is None: return None, None
            if all(live): return True, u
            if Mr is None: Mr = matrix(R, N)
            g = Mr @ u.ravel(); good = need.copy(); k_ = [k for k in range(len(A)) if not live[k]]; best = {k: max(A[k], key=lambda y: g[y].min()) for k in k_}; add = [k for k in k_ if g[best[k]].min() < 1e-3]
            if log: print(f"   {len(add)} of {len(k_)} waiting conditions broken, t {time.time() - t0:.1f}", flush=True)
            if not add:
                for k in k_: need[best[k]] = True
                u = primal(E, [R[i] for i in np.nonzero(need)[0]], N); return (True, u) if u is not None else (None, None)
            for k in add: impose(k); good[best[k]] = True       # try the least broken alternative first
    return None, None
def home(conds, A, i):
    """triangles of one pair whose condition contains this row"""
    return next((t, q) for (t, q, _), x in zip(conds, A) if any(i in y for y in x))        # any pair will do that states it
def primal(E, rows, N):
    """a displacement with every row >= 1/2 that solves the edge equations up to rounding"""
    from scipy.optimize import linprog
    Me, Mr = matrix(E, N), matrix(rows, N)
    for meth in ("highs-ipm", "highs-ds"):
        q = linprog(np.zeros(N), A_ub=-Mr, b_ub=-np.ones(len(rows)), A_eq=Me, b_eq=np.zeros(len(E)), bounds=(None, None), method=meth, options=dict(time_limit=120))
        if q.x is not None and (Mr @ q.x).min() > .5 and abs(Me @ q.x).max() < 1e-7: return q.x.reshape(-1, 3)
    return None
def stack_order(L, T, tris, pos, conds, lazy=False, **kw):
    """the same question as lattice_learn.opens ; any number of alternatives"""
    n = T.D.n; tris = set(tris); E = [(a + n * c, b + n * c, L.sub(pos[a], pos[b]), [t]) for t in tris for a, b in ((t[0], t[1]), (t[0], t[2]), (t[1], t[2])) for c in range(L.COPIES)]
    seen = {}; [seen.setdefault(e[:2], e) for e in E]; vs = sorted({a for e in seen for a in e}); ix = {a: i for i, a in enumerate(vs)}
    if lazy and any(len(al) == 2 for _, _, al in conds): kw['start'] = [len(al) in (0, 2) for _, _, al in conds]
    ok, r = order([(ix[a], ix[b], e, t) for a, b, e, t in seen.values()], [(t, q, [[(ix[a], ix[b], d) for a, b, d in x] for x in al]) for t, q, al in conds], 3 * len(vs), **kw)
    return (ok, {a: list(map(float, r[ix[a]])) for a in vs}) if ok else (ok, r)
