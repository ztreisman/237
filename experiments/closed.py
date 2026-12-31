"""Closed surfaces with seven triangles at every vertex: quotients of the {3,7} tiling. A folding of such a surface is a folding of the whole
tiling that repeats. glue[t][i] = (t', k): triangle t meets t' along its edge opposite corner i, which is opposite corner k of t'.
  python closed.py GENUS SEED     builds one by random edge flips and prints it"""
import random, sys
import numpy as np

class Closed:
    def __init__(s, glue):
        s.glue = glue; n = len(glue); s.edge = [[-1] * 3 for _ in range(n)]; m = 0
        for t in range(n):
            for i in range(3):
                u, k = glue[t][i]; assert glue[u][k] == (t, i) and (u, k) != (t, i)
                if s.edge[t][i] < 0: s.edge[t][i] = s.edge[u][k] = m; m += 1
        s.m = m; s.at = {}; s.vert = []                 # corner -> vertex; vertex -> corners in order around it
        for t in range(n):
            for i in range(3):
                if (t, i) in s.at: continue
                c, L = (t, i), []
                while c not in s.at: s.at[c] = len(s.vert); L.append(c); c = s.turn(c)
                s.vert.append(L)
        s.nv = len(s.vert)
        # flags: triangle t with its corners listed in the order p. nxt[c, f]: across the edge opposite the c-th listed corner; ei[c, f]: that edge
        P = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]; ix = {p: j for j, p in enumerate(P)}; s.nf = 6 * n; s.nxt = np.zeros((3, s.nf + 1), np.int32); s.ei = np.zeros((3, s.nf + 1), np.int32); s.flag = lambda t, p: 6 * t + ix[p]
        for t in range(n):
            for j, p in enumerate(P):
                for c in range(3):
                    i = p[c]; u, k = glue[t][i]; to = {i: k, (i + 1) % 3: (k + 2) % 3, (i + 2) % 3: (k + 1) % 3}; s.nxt[c, 6 * t + j] = 6 * u + ix[tuple(to[x] for x in p)]; s.ei[c, 6 * t + j] = s.edge[t][i]
        s.nxt[:, s.nf] = s.nf; s.ei[:, s.nf] = m
    def turn(s, c):
        """next corner around the same vertex, crossing the edge from this corner to the second one after it"""
        t, i = c; u, k = s.glue[t][(i + 1) % 3]; return u, (k + 1) % 3
    def star(s, c):
        """hinges around the vertex of corner c, starting with the edge towards the next corner of its triangle"""
        out = []
        for _ in range(7): out.append(s.edge[c[0]][(c[1] + 2) % 3]); c = s.turn(c)
        return out

def flip(glue, t, i):
    """replace the edge opposite corner i of t by the other diagonal of the two triangles beside it"""
    u, k = glue[t][i]
    if u == t: return False
    # t = (a, b, c), u = (d, c, b) with a opposite and d opposite; new triangles t = (a, b, d), u = (d, c, a)
    old = [(t, (i + 1) % 3), (t, (i + 2) % 3), (u, (k + 1) % 3), (u, (k + 2) % 3)]      # edges opposite b, c (in t) and c, b (in u): ca, ab, bd, dc
    ca, ab, bd, dc = (glue[x][y] for x, y in old); new = {old[0]: (u, 1), old[1]: (t, 2), old[2]: (t, 0), old[3]: (u, 2)}
    # new t: corners 0 a, 1 b, 2 d: opposite a: bd, opposite b: da (shared), opposite d: ab. new u: corners 0 d, 1 c, 2 a: opposite d: ca, opposite c: ad (shared), opposite a: dc
    new = {old[0]: (u, 0), old[1]: (t, 2), old[2]: (t, 0), old[3]: (u, 2)}; val = {old[0]: ca, old[1]: ab, old[2]: bd, old[3]: dc}
    glue[t] = [None] * 3; glue[u] = [None] * 3; glue[t][1] = (u, 1); glue[u][1] = (t, 1)
    for o in old: x = new[o]; y = val[o]; y = new.get(y, y); glue[x[0]][x[1]] = y; glue[y[0]][y[1]] = x
    return True

def surface(genus, seed, steps=400000):
    """random orientable surface with 12 (genus - 1) vertices of degree 7"""
    rnd = random.Random(seed); g = genus; word = [x for k in range(g) for x in ((2 * k, 1), (2 * k + 1, 1), (2 * k, -1), (2 * k + 1, -1))]; n = len(word)
    glue = [[None] * 3 for _ in range(n)]                # a cone over the 4g-gon: triangle j = (centre, j, j + 1)
    for j in range(n): glue[j][1] = ((j + 1) % n, 2); glue[(j + 1) % n][2] = (j, 1)
    for x in range(2 * g): a, b = word.index((x, 1)), word.index((x, -1)); glue[a][0], glue[b][0] = (b, 0), (a, 0)
    while len(glue) < 28 * (g - 1):                      # split a triangle by a new vertex
        t = rnd.randrange(len(glue)); a = glue[t][:]; u, w = len(glue), len(glue) + 1; glue += [[None] * 3, [None] * 3]
        # t keeps its corners 1, 2 and gets the new vertex as corner 0; u the same for corners 2, 0 ; w for 0, 1
        m = {(t, 0): (t, 0), (t, 1): (u, 0), (t, 2): (w, 0)}; new = [t, u, w]
        for j, x in enumerate(new): y = m.get(a[j], a[j]); glue[x][0] = y; glue[y[0]][y[1]] = (x, 0)
        for j in range(3): x, y = new[j], new[(j + 1) % 3]; glue[x][1] = (y, 2); glue[y][2] = (x, 1)
    def degrees():
        at, deg = {}, []
        for t in range(len(glue)):
            for i in range(3):
                c = (t, i); k = 0
                while c not in at: at[c] = len(deg); k += 1; a, b = c; u, q = glue[a][(b + 1) % 3]; c = u, (q + 1) % 3
                if k: deg.append(k)
        return at, deg
    at, deg = degrees(); e0 = sum((d - 7) ** 2 for d in deg); T = 2.
    for step in range(steps):
        if e0 == 0 and step > 40 * len(glue): return Closed(glue)
        t, i = rnd.randrange(len(glue)), rnd.randrange(3); u, k = glue[t][i]
        if u == t: continue
        d = {}
        for c, x in (((t, i), 1), ((u, k), 1), ((t, (i + 1) % 3), -1), ((t, (i + 2) % 3), -1)): d[at[c]] = d.get(at[c], 0) + x
        de = sum((deg[v] + x - 7) ** 2 - (deg[v] - 7) ** 2 for v, x in d.items()); T = max(.25, 2 * (1 - step / (.7 * steps)))
        if step < 20 * len(glue) or de <= 0 or rnd.random() < 2.718 ** (-de / T): flip(glue, t, i); at, deg = degrees(); e0 = sum((x - 7) ** 2 for x in deg)
    return None

if __name__ == "__main__":
    S = surface(int(sys.argv[1]), int(sys.argv[2]))
    print(S and (S.nv, "vertices", S.m, "edges", len(S.glue), "triangles", "degrees", sorted({len(L) for L in S.vert}), "Euler", S.nv - S.m + len(S.glue)))
