"""Data for examples/ico_proof.html: the 3-ring disk in the Poincare model with one folding onto the icosahedron, its path v0..v7 and the two fans.
  python ico_figure.py > ../examples/ico_proof_data.js"""
import cmath, json, math
from ico_order import Sheet
s = Sheet(3); D = s.D; al = 2 * math.pi / 7; r = math.tanh(math.acosh(1 / (2 * math.sin(al / 2))))      # an edge at the centre, on the unit disk
def mirror(a, b, z):                  # reflection in the hyperbolic line ab
    f = lambda w: (w - a) / (1 - a.conjugate() * w); u = f(b); w = (u / abs(u)) ** 2 * f(z).conjugate(); return (w + a) / (1 + a.conjugate() * w)
for shut in s.foldings(0):
    nb = {}
    for e in shut:
        for a in e: nb.setdefault(a, set()).update(e - {a})
    def go(a, b, n):
        L = [a, b]
        while len(L) < n: x, = nb[L[-1]] - {L[-2]}; L.append(x)
        return L
    a, b = sorted(nb[0]); v = go(b, 0, 5)[:1:-1] + go(0, b, 5)
    break
fan = lambda c, a, b: next(q[1:-1] for k in range(7) for t in (s.cyc[c], s.cyc[c][::-1]) for q in [[t[(k + i) % 7] for i in range(5)]] if q[0] == a and q[-1] == b)
A, B = fan(v[2], v[0], v[4]), fan(v[5], v[3], v[7]); p = {0: 0j}
for i, w in enumerate(s.cyc[0]): p[w] = r * cmath.exp(1j * al * i)
while len(p) < D.n:
    for e, q in s.inner.items():
        x, y = e; w = [t[1] for t in q]
        if x in p and y in p and (w[0] in p) != (w[1] in p): k = 0 if w[0] in p else 1; p[w[1 - k]] = mirror(p[x], p[y], p[w[k]])
turn = cmath.exp(-1j * cmath.phase(p[v[5]] - p[v[1]])); at = s.place(shut)
print("const DISK =", json.dumps({"p": [[round((p[i] * turn).real, 4), round((p[i] * turn).imag, 4)] for i in range(D.n)], "f": s.F, "shut": sorted(sorted(e) for e in shut), "v": v, "A": A, "B": B, "at": [at[i] for i in range(D.n)]}, separators=(",", ":")) + ";")
