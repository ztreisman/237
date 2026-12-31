# The parity lemma, and a reduction of the finite bound

Status of each statement is marked: PROVED, NUMERICAL (an optimiser's minimum, not a proof), SKETCH, or OPEN.
Notation: D_n is the n-ring vertex-centred disk; every triangle is a rigid unit equilateral triangle with unit normal n_T.
The star of an interior vertex is its seven triangles.

## 1. Parity lemma

**Lemma (PROVED).** No star has all seven triangles parallel to a common direction t. Hence there is d > 0, the same for all
stars and all t, with sum over the star of |n_T . t| >= d.

Proof. Put the vertex at the centre of the unit sphere and t at the pole. The star becomes a closed chain of seven arcs of 60
degrees. A triangle is parallel to t exactly when its arc lies on a meridian circle. Suppose all seven do.
- If no corner of the chain is at a pole, consecutive arcs lie on the same meridian circle, so all seven do. Seven signed steps
  of 60 degrees would have to add up to a multiple of 360. An odd multiple of 60 is never a multiple of 360.
- If a corner is at a pole, every corner has angle 0, 60, 120 or 180 from that pole, and each step changes this angle by exactly
  60. Closing up takes an even number of steps, and seven is odd.
The set of stars and directions is compact and the sum is continuous and never 0, so it has a positive minimum. QED

**Constant (NUMERICAL).** d = sqrt(2/3) = 0.8165, from `experiments/parity.py`. At the minimum six triangles are parallel to t.
The same search gives d = 0 for degree 8, where the star folds flat onto one triangle. The lemma holds for odd degree only.

## 2. Surfaces that are graphs over a plane

**Theorem (PROVED for some finite n; n = 7 uses the numerical d).** If D_n is embedded so that it projects one-to-one to a plane,
then n is bounded. With d = sqrt(2/3), n <= 6.

Proof. Let t be perpendicular to the plane. The shadow of T has area (sqrt3/4)|n_T . t|. Each triangle is in at most three stars, so
the total shadow is at least (sqrt3/12) d V, with V the number of interior vertices. Shadows do not overlap and lie in a disc of
radius n, so (sqrt3/12) d V <= pi n^2. V grows like 2.618^n. For n = 7, V = 1625: 191.5 is needed and 153.9 is available. QED

For n = 7 any d above 0.657 is enough.

## 3. Reduction: a finite bound follows from a statement about fixed-size patches

**Proposition (PROVED).** Suppose that for some k and e > 0 no embedded disk contains two disjoint k-ring patches whose
corresponding vertices differ by less than e in every coordinate. Then D_n embeds for only finitely many n.

Proof. D_n has at least c_k 2.618^n disjoint k-ring patches. Each is a point of a cube of side 2n in dimension 3 V_k, which is
covered by (2n/e + 1)^(3 V_k) cells of side e. For large n two patches share a cell. QED

For k = 4 (V_k = 232) and e = 0.01 this gives n of about ten thousand.

**No stacking (OPEN).** Such k and e exist. Sections 4 and 5 are about proving this.

## 4. What stacking would require

Let two disjoint copies of a patch approach each other, and let w_v be the displacement of vertex v divided by the largest one.
In the limit
- (w_u - w_v).(u - v) = 0 on every edge,
- w_v . n_T >= 0 for every triangle T at v, with normals oriented consistently.
So wherever w_v is not zero, the star of v faces one way along w_v, and by the parity lemma sum_T w_v . n_T >= d |w_v|:
the gap has volume at least a fixed multiple of |w_v| at every vertex.

Dual form (Farkas): w_v = 0 is forced if there are edge stresses and nodal pushes, all pushes along +n_T and with a positive push
at v, that balance at every vertex including the patch boundary. A no-stacking proof can be a construction of such stresses.

## 5. Force patterns exclude nearby copies at every scale

Write w_v for the actual displacement from v to its partner v', and let all |w_v| <= e. Assume the hinges and the angles between
triangles of the stars involved are at least a > 0. Near v, at distances between |w_v| and a small constant, the partner star is
the star of v shifted by w_v and tilted by O(e), so the error is O(e)|w_v| and not a fixed O(e). Hence, with C depending on a,

  (*)  w_v . n_T >= -C e |w_v|  for every triangle T at v,

however small |w_v| is compared with the displacements of its neighbours.

**Lone star (PROVED for a > 0, constant not worked out).** Suppose every unit vector w has w . n_T <= -c for some T at v. Then no
disjoint copy of the star lies within e of it once C e < c: (*) forces w_v = 0, but v' and v are different points.

**One edge (PROVED for a > 0, constant not worked out).** Let e_uv = u - v. Suppose every one-sided motion of v has
w_v . e_uv >= c|w_v| and every one-sided motion of u has w_u . e_uv <= -c|w_u| (ends forced together), or both with the opposite
sign (forced apart). Then no disjoint copy lies within a distance depending only on c and a.
Proof. Both edges have length 1, so (w_u - w_v) . e_uv = -|w_u - w_v|^2 / 2. Ends forced apart: the left side is positive and the
right side is not. Ends forced together: the left side is at most -(c - O(e))(|w_u| + |w_v|), and the right side is at least
-e(|w_u| + |w_v|). For small e both displacements vanish, a contradiction. QED

**General pattern (same proof).** Take edge forces s_uv and pushes that balance, with the push at every vertex used strictly inside
the cone spanned by the normals there. Summing s_uv times the length equation gives c sum|w_v| <= C' e sum|w_v|.

No assumption is made about how w changes from ring to ring. The case called the crux in an earlier draft (a gap changing by a
definite factor per ring) needs no separate argument wherever such a pattern exists.

**What is left (OPEN).**
1. Existence: every embedded k-ring patch, for some fixed k, contains a strict pattern. **False for k = 4**, see below.
2. Shut folds: patches with hinges closing towards 0. There (*) fails, because a partner triangle can pass beyond the neighbouring
   layer, so two copies can sit side by side as well as one inside the other. This needs its own argument or a uniform bound.
If 1 holds for all limits of embedded patches and 2 is settled, compactness gives one e for all patches and section 3 gives a
finite bound.

**Counterexamples at k = 4 (`experiments/dodge.py`, `twin.py`; floating point, not certified).**
- An embedded 4-ring patch exists with neither a lone star nor a one-edge pattern; larger patterns still block it.
- An embedded 4-ring patch exists that no pattern blocks. Five exactly rigid copies of it, up to 1e-4 apart, have no crossings
  (`runs/dodge_safe_k4_s6_yes.npz`). Five more patches pass the linear program, but their built copies cross. So the no-stacking statement of section 3 needs k >= 5.
- With crossings allowed, the linear conditions are easy to satisfy at 4 rings, but in the cases checked 10-20% of the stars turn two
  or three times around w, so those stars cross themselves. This does not show that global crossings matter. See section 6.
- The periodic icosahedron-octahedron surface has one-edge patterns everywhere (ends forced apart).

**Conditions (w . n > 0) are necessary, not sufficient.** A fan of triangles can satisfy them and still wrap more than once around w,
and then its shifted copy crosses it. In a second 4-ring example three fans on the patch boundary do this, and its copy has six
crossings at every spacing. The linear program does not see this condition.

## 6. Fold angles as the force pattern

For an interior edge uv let th_uv be its signed fold angle, and for a vertex v let k_v = sum_u th_uv (u - v).

**Turning once (PROVED).** If w . n_T > 0 on all seven triangles of an embedded star, the star turns exactly once around w: its link is
a simple closed curve on the sphere that misses the poles +-w, and such a curve has winding number at most 1 around them; it always
moves the same way around, so the number is not 0.

**Balance (PROVED).** For every w with (w_u - w_v).(u - v) = 0 on all edges, the sum of k_v . w_v over all vertices of the patch is 0
(rim edges have th = 0). It is the sum over edges of th_uv times the edge equation. For a real second copy the right side is
-(1/2) sum th |w_u - w_v|^2, of second order.

**Direction of the push (PROVED, using Banchoff's index theorem).** k_v is twice the vector area of the Gauss image of the star, so
for w with w . n_T > 0 on the star

  k_v . w = 2 * integral over the unit vectors N with N . w > 0 of i(N) (N . w),

where i(N) = 1 - (sign changes of N.(x - v) around the link)/2. The integral of i is the curvature 2 pi - 7 pi/3 = -pi/3.
i(N) = 1 only if the plane through v perpendicular to N has the whole star on one side; otherwise i(N) <= 0.
**So if the star of v lies in no half space, then k_v . w < 0 for every one-sided motion w.** Negative curvature pushes back.

**Consequence (PROVED).** In a patch where k_v . w <= -c|w| at every interior star,

  c * (sum of |w_v| inside) <= 4 pi * (sum of |w_v| on the rim).

A patch can stack only by leaking at its rim. If this holds in every ball around v, the sum of |w| over the r-ball grows
at least like (1 + c/(4 pi))^r: a thin gap must open exponentially with distance, in total.

**Numerical checks (`experiments/folds.py`).**

| embedding | interior stars | resist every motion | lone star | not always |
|---|---|---|---|---|
| 5 rings | 232 | 231 | 1 | 0 |
| 6 rings | 617 | 574 | 32 | 11 |
| 7 rings | 1625 | 1240 | 349 | 36 |

All 1130 stars in no half space (these three and five constructed patches) resist, as proved. The balance holds to 1e-14 on
the stackable patches, and the index formula to 0.5% by Monte Carlo on five stars. In four stackable-by-LP 4-ring patches the mean of |w| by ring,
relative to the centre, is 1, 2.4-5.1, 9.5-20, 20-62, 29-136. These w come from one linear program and are not extreme cases.

**What this does not give.** Exponential growth of the gap is compatible with a hyperbolic disk, where the rim is a fixed share of
everything. With the volume bound sum(gap) <= C n^3 it suggests that sheets deep inside a large embedding are exponentially close
to coinciding, that is, that the deep part is nearly folded onto a surface of polynomial size. SKETCH: this ignores places
where sheets separate or end. A finite bound would follow from excluding such near-exact foldings, or from controlling branching.

## 7. Exact foldings onto the tetrahedron-octahedron (FCC) lattice

If deep sheets lie almost exactly on a small surface (end of section 6, SKETCH), one has to exclude stacking near exact surfaces.
Surfaces made of FCC lattice triangles are a natural family, and there the question is finite. Sheets may coincide with each other;
each star has open hinges and does not cross itself. There are 240 such stars, in 5 types (0-4) up to the 48 lattice symmetries.
`experiments/lattice_grow.py` tries every way to complete a patch star by star and cuts a branch only when it is blocked.

**Strict motions (COMPUTER SEARCH, floating-point linear programs).** No FCC 4-ring patch has a motion w with w . n_T > 0 at every
corner. Types 0 and 3 cannot be the centre of such a 2-ring patch, so they do not occur within two steps of the centre of a 4-ring
patch. Without them, types 1, 2 and 4 cannot be the centre of a 3-ring patch.

**Every scale (COMPUTER PROOF; every cut has an exact rational certificate, `experiments/lattice_exact.py`).** Here a branch is cut
only if some set Z of vertices has pushes that are positive on every triangle corner at Z and balance with forces on edges inside Z.
By section 5 this excludes real disjoint copies closer than some fixed distance, without assuming anything about how w varies.
Finished trees:

| centre type | rings | types not allowed | certified cuts |
|---|---|---|---|
| 0 | 4 | none | 127 |
| 1 | 4 | none | 44 |
| 3 | 4 | none | 68 |
| 4 | 4 | none | 1587 |
| 2 | 4 | none | 7816 |

(Independent of these, types 1, 2 and 4 are also excluded at 3 rings when types 0 and 3 are not allowed: 0, 703 and 614 cuts.)

**Theorem.** There is e > 0 such that no two disjoint copies of a 4-ring patch lie within e of the same FCC patch (open hinges, each
star free of crossings).
Proof. The centre star has one of the five types, and each is excluded by a row of the table. There are finitely many FCC
patches, so one e works for all. QED

**Corollary: a finite bound for a class of embeddings.** There are e > 0 and N such that D_n has no embedding with n > N in which every
4-ring patch is within e of an FCC patch, up to a rigid motion.
Proof. Disjoint 4-ring patches are exponentially many, while positions and rotations inside a ball of radius n, up to a small
error, and FCC patch types are only O(n^3) many. For large n two disjoint patches lie near the same FCC patch. QED
Sheets may be arbitrarily close here, so this is not the trivial bound for sheets of a fixed thickness. e and N are not computed.

Checks: with no pruning the search completes 2, 3 and 4 rings from every type; the known embedded FCC 4-ring disk survives every
step of the search order; types 1 and 3 were exhausted again with two random search orders each. The random runs for 0, 2 and 4 hit
their time limit without completing a patch. The enumeration code itself is not formally verified. Stars with shut hinges are not
covered. With 3 rings and all types allowed, unblocked patches of types 1, 2, 3 and 4 exist, so the depth matters.

## 8. Shut hinges: folding many layers onto the lattice

Section 7 excludes shut hinges. With them there are 30 star types on the FCC lattice (closed 7-walks of 60 degree steps, up to symmetry
and reversal). To first order 22 can be opened up without crossing: 4 without repeats (reversal merges two of the five types of
section 7) and 18 with. The other 8 cannot (`experiments/shut_stars.py`, exact linear arithmetic).

**One tetrahedron (COMPUTER SEARCH, first order).** The tiling can be 4-coloured and folded onto a single tetrahedron, but not even one
star can be opened up there. A shut pleat next to an open corner would have to slide by an amount proportional to its opening, and
rigid edges allow only a second-order slide (`experiments/tetra.py`; the lattice enumeration agrees).

**Layered sheets.** For a fold X0 onto the lattice, `experiments/lattice_layer.py` looks for a displacement u with
(u_a - u_b).(a - b) = 0 on edges such that no two triangles cross: triangles in the same place are ordered, and triangles that share a
lattice corner or edge are shifted out of each other's cone. These are first-order conditions. They do not guarantee an embedding,
because the lattice shape can be over-braced and the second-order correction as large as u. `experiments/fold_real.py`
therefore finishes with the contact solver. All seven 3-ring sheets tried became embeddings with exact edge lengths, gaps 0.001-0.05,
using 35 to 59 lattice points for 85 vertices.

**What this changes.**
- The argument of section 7 does not extend to shut hinges as it stands: a second copy may switch sides at a shut hinge, and with
  that freedom searches at 4 rings were not exhausted (OPEN).
- The question for this family needs no second copy: how many rings can be folded near the lattice? If the search is exhausted at some
  depth, the family has a finite bound. If depth is unlimited, the conjecture is false. OPEN.

**The algebra of a folding (PROVED unless marked).** Write the 12 lattice directions as e_i - e_j, i != j in {1,2,3,4}. Each lattice triangle
is a face of exactly one tetrahedron, which points up (corners x + e_i) or down (corners x - e_i).
- *No symmetric folding.* Every orientation-preserving symmetry of the whole tiling is in the (2,3,7) group, which is perfect. The 48 symmetries of the
  lattice directions form a solvable group, so any homomorphism from the first to the second is trivial. Hence no folding of the whole
  tiling is equivariant for the full group with a non-trivial action. The choices must differ from star to star.
- *Hinges.* A folding is a choice of one of four types per hinge: shut or tetra (70.5 degrees) between triangles of the same kind,
  octa (109.5 degrees) or flat between an up and a down triangle. Neighbouring triangles of one kind lie on the same tetrahedron.
- *Regions (COMPUTER PROOF, first order, `experiments/updown.py`).* All 22 star types that can open have at least two up and two down
  triangles. So a region of one kind has no interior vertex: if simply connected, it is a tree of triangles, folded onto one tetrahedron.

**Learning forbidden patterns (`experiments/lattice_learn.py`).** The SAT solver proposes hinge types, each star one of the 22. Any
connected set of triangles that cannot open is shrunk to a minimal one, and that pattern is forbidden everywhere in the tiling. If the
patterns ever exclude all foldings with n rings, no folding of that depth opens to first order. OPEN; first-order caveats as above.

**Four rings fold (EXAMPLE, checked).** `experiments/data/fold_r4.npz`: 232 vertices on 118 lattice points, 315 triangles on 229. Near it
lies an embedding with exact unit edges, every vertex within 0.1 of the folding; the contact solver opens it to a gap of 0.45
(`experiments/fold_open.py`, `examples/folding.html`). So this family has no bound at 4 rings; deeper cases are open. No conflict with
section 7: that theorem concerns two copies of one patch and open hinges only.

**What blocks five rings is layer order (COMPUTER SEARCH).** In a random sample of 1200 learned patterns, 84% cannot open because of
one rule alone: triangles folded exactly onto each other must be stacked, and the above/below choices contradict each other around a closed strip.
In six 5-ring foldings that failed only as a whole, 4 to 8 stacked triangles carried the contradiction. That rule is exact, unlike the
common-edge rule. No 5-ring folding was found and none was excluded.

**First order to real.** Of eight independent 4-ring foldings, six are now embeddings with exact edges; the other two start free of
crossings but ran out of time. The roomiest opening with the same layer order (`experiments/roomier.py`) is the start that works.

## 9. Evidence from the seven-ring embedding (`stack.py measure data/vertex_r7.npy K`)

| patch | can be strictly stacked |
|---|---|
| 1 ring | 78.5% of 1625 |
| 2 rings | 1.9% of 617 |
| 3 rings | 0 of 232 |
| 4 rings | 0 of 85 |

Stackable 3-ring and 4-ring patches do exist (found by search), so k must be at least 5.
Smallest sum of |n_T . t| over the first 700 stars and 20000 directions: 0.8945, above 0.8165 as it should be.

Fewest loaded edges, all 617 two-ring patches of the seven-ring embedding (`experiments/forces.py fewest`):

| loaded edges | 0 (lone star) | 1 | 2 | 3 | 4 | 5 | 6 or more | none (stackable) |
|---|---|---|---|---|---|---|---|---|
| patches | 444 | 76 | 21 | 43 | 8 | 6 | 7 | 12 |

Of the 43 with three edges, 38 are a closed triangle.

Patches containing a lone-star or one-edge pattern on interior vertices (`forces.py edges`):

| embedding | 2 rings | 3 rings | 4 rings | smallest margin c, 4 rings |
|---|---|---|---|---|
| 5 rings | 25 of 85 | 19 of 29 | 8 of 8 | 0.138 |
| 6 rings | 128 of 232 | 77 of 85 | 29 of 29 | 0.069 |
| 7 rings | 515 of 617 | 226 of 232 | 85 of 85 | 0.113 |

The margin is that of the best pattern in each patch. The stackable 3-ring patch found by search has none, as it must.
These are patches of three particular embeddings, and patches of one embedding overlap.
Tightest hinge opening: 28.8, 15.9 and 3.3 degrees at 5, 6 and 7 rings.

## 10. Does it have to be a lattice?

**Embeddings do not drift towards the lattice (MEASURED).** In the 7-ring embedding 18% of the hinges are within 5 degrees of a lattice angle
(0, 70.5, 109.5, 180); uniformly random angles would give 17%. For 5 and 6 rings it is 16% and 15%, for eight 3- and 4-ring patches from the search for stackable ones
19-23%. So a proof cannot start by showing that sheets are locally close to the lattice.

**What the lattice is used for (PROVED).** Section 7 uses only that there are finitely many patch shapes. Let A be any finite set of
fold angles. Only finitely many k-ring patches have all angles in A. If for each of them no two disjoint copies lie within some distance of it,
then there are e > 0 and N such that no D_n with n > N embeds with all fold angles within e of A.
Proof. As the corollary in section 7: patches are exponentially many; shapes, positions and rotations up to a small error are O(n^6) many. QED
By compactness every angle is near some finite set, so the lattice is not a restriction in itself. The restriction is the margin: e must
beat the distance at which copies are excluded, and that distance is 0 for patches that do stack (they exist at 4 rings, section 5) and is
not controlled at shut hinges.

**Symmetric surfaces (PROVED).** Let G be a group of symmetries of the {3,7} tiling that is not virtually solvable, acting on an embedded
whole {3,7} through isometries r(g) of space. Then r(G) is not discrete.
Proof. A discrete group of isometries of space is virtually abelian (Bieberbach). Then r is not injective, so some g other than 1 has
r(g) = 1. It moves some vertex v, and v and gv have the same position. QED
This covers the triply periodic {3,7} surfaces: they are embedded only as quotients, never as the simply connected tiling. Together with
the solvability remark in section 8 it is the algebraic incompatibility: hyperbolic symmetry does not fit in a discrete Euclidean group,
lattice or not. Groups r(G) with dense rotations are not excluded.

**Layers of constant width are impossible (PROVED).** Suppose the vertices of an embedded D_n are labelled by a place (m possible places) and a height,
different vertices having different labels, and that along every edge the height changes by h -> h + c or h -> -h + c with c or -c from a
fixed list of k numbers. Then V_n <= 2m (2n+1)^k.
Proof. After at most n steps from the centre the height is +-h_0 plus a sum of a_i c_i with integers |a_i| <= n. QED
With k fixed and m polynomial in n this bounds n, for any target, lattice or not. So in a deep layered folding the spacing between sheets
has to change along the sheet by more and more different amounts. This agrees with section 6, where gaps must grow outwards.

**Whole tilings in a bounded region (SKETCH).** Suppose the whole {3,7} were embedded in a bounded region, hinges bounded away from 0. Its
closure is a compact family of disjoint {3,7} sheets. Take a stationary measure for the random walk along sheets; the measure of the gap between two
nearby sheets is then a positive harmonic function along the walk.
- If it is constant, layers have constant width in this measure, and the previous argument applies.
- If not, gaps should shrink along almost every path. A path that returns close to its start then maps a stack of sheets into itself, which gives a
  sheet with a closed loop that does not bound in the sheet. But every sheet is a plane.
Gaps in the proof: neighbouring sheets can separate (the measure does not see the empty space between them), and returns must be shown for
contracting paths. In an unbounded region a third problem appears: the returning path may come back shifted, which gives a sheet with
a translation symmetry instead of a contradiction.

**A target that is not a lattice: the icosahedron (COMPUTER SEARCH, first order, `experiments/ico_fold.py`).** A corner of the icosahedron has five triangles, so
a star goes round once and has exactly one pleat (two consecutive shut hinges). Such a star opens. Results:
- 2 rings: 189 foldings survive after one forbidden 4-triangle pattern; 72 were tested and all open.
- **3 rings: none opens.** The search is exhausted with 3 to 6 patterns, all pure layer-order contradictions, for six slightly irregular icosahedra. 40824
  foldings survive the 4-triangle pattern; 111 random ones, tested directly without learned patterns, all fail.
Coordinates are rounded to integers, so each run is exact for an irregular icosahedron near the regular one, not for the regular one itself.
Section 11 proves the 3-ring statement by hand for the regular one.
So layer order gives finite bounds away from the lattice too: 0 rings on a tetrahedron, 2 on an icosahedron, at least 4 on the lattice.
The lattice is the roomiest target tried, which is why it is the hard case; the obstruction itself needs no lattice.

## 11. Three rings do not fold onto an icosahedron: proof by hand

**Theorem (PROVED, constant not worked out).** There is e > 0 such that no embedded D_3 lies within e of a folding onto the surface of the regular
icosahedron with unit edges. (Folding: a map sending triangles to faces, every interior star once around its corner. This is automatic, since a closed
walk of 7 steps on a 5-cycle has 6 steps one way and 1 back.)
The argument compares one pleat strip with itself, three steps further on.

**Step 1: paths.** Each interior star has one pleat, that is, exactly two shut hinges, and they are consecutive. *No triangle t with interior vertices has all three
hinges shut:* let t1, t2 be the triangles folded onto t across two of its edges, v the common vertex of these edges. If t1 and t2 are on the same side
of t, the outer one is joined to t by a hinge, and the inner one leaves the face across that very edge, so they cross. So any two of the three
neighbours are on opposite sides of t, which is impossible for three. Hence, if va and vb are the shut hinges at v, the second one at a is not ab but
ac, with vac the triangle on the other side of va. The shut hinges form paths ... v0 v1 v2 ... in which any three consecutive vertices span a
triangle. All triangles of a path lie on one face F, and v_i, v_(i+3) lie at the same corner of F.

**Step 2: crossing edges.** Of the 7 edges at v_i, those to v_(i-1), v_(i+1) are shut and the other five, to v_(i-2), three vertices off the path, and v_(i+2), go to
the five different neighbours of its corner. Call these crossing edges. Take 8 consecutive vertices v0,...,v7 with v3 the centre of D_3. Let p be
the corner of v2 and v5, a that of v0 and v3, c that of v4 and v7, and a, x, y, z, c the neighbours of p in order. The star of v2 has
crossing edges to v0, X, Y, Z, v4 and that of v5 to v3, X', Y', Z', v7, over a, x, y, z, c. All of these are within two rings of the
centre, so their stars are complete. Consecutive ones are joined by crossing edges.

**Step 3: outside is outside everywhere.** Let A = v0, A' = v3, P = v2, P' = v5, C = v4, C' = v7. For each corner q among a, x, y, z, c, p let D_q be the actual
displacement from the primed to the unprimed vertex over q. It is not 0. Inside the ball of radius 1/2 around q the two stars are disjoint, and each
separates the ball; so one star is outside the other. Along a crossing edge the two sheets are wedges with an angle bounded away from 180 degrees and
from 0, and disjoint, so the same one is outside at both ends. Hence the same family is outside at all six corners; say the unprimed one
(otherwise swap names). As in (*) of section 5, with e the distance to the folding,

  (1)  D_q . n_t >= -C e |D_q|  for all five faces t at q (n_t the outward normal).

The pleats do no harm: if the star of the primed vertex has its pleat on t, all three layers lie within O(e) of parallel and pass through that vertex.

**Step 4: at a and c the displacement is normal to F.** v0 and v3 are both adjacent to v1 and v2, so both lie on the circle around the edge v1v2, and their triangles
are within O(e) of F. So D_a = |D_a| (n_F + O(e)), with the plus sign by (1). In the same way D_c = |D_c| (n_F + O(e)).

**Step 5: rigid edges.** Let m_q be the midpoint of the two vertices over q; it is within e of q. For an edge qr of the icosahedron that both families cover, put
[q>r] = D_q . (m_q - m_r). Both copies of the edge have length 1, so exactly

  (2)  [q>r] = D_r . (m_q - m_r) = -[r>q].

**Step 6: a corner cannot lean towards two non-adjacent neighbours.** Let q be a corner and r, s two non-adjacent neighbours. Then for small e

  (3)  [q>r] + [q>s] > 0.

Proof. The vectors D with D.n_t >= 0 for the five faces at q are the non-negative combinations of q - k, k the neighbours of q. Unit edges make angles 60
degrees (adjacent neighbours) or 108 degrees (others), with cosines 1/2 and -m, m = (sqrt5 - 1)/4 = 0.309. So w = (q - r) + (q - s) satisfies
w.(q - k) = 1 - m for k = r, s; = 1 for the common neighbour; = 1/2 - m for the remaining two. All are at least (3 - sqrt5)/4 = 0.19 > 0,
so w.D >= c|D| on the cone, and by (1) the error is O(e)|D|. QED

**Step 7: the contradiction.** a and y are non-adjacent neighbours of x; x and z of y; y and c of z. Add (3) at x, y, z:

  [x>a] + [x>y] + [y>x] + [y>z] + [z>y] + [z>c] > 0.

By (2) the middle four cancel, so [x>a] + [z>c] > 0. But by (2) and step 4, [x>a] = D_a . (m_x - m_a) = |D_a| (n_F.(x - a) + O(e)), and x lies below the plane of the
face F, so this is negative. In the same way [z>c] < 0. Contradiction. QED

**What was used.** Embedding only near the eight path vertices and the six fan vertices; no volume count, no assumption on how gaps vary, no bound on the
distance between sheets, and shut hinges are allowed. So section 5's second open point (shut folds) is settled for this target.
Order alone is not enough: all 5832 foldings with a fixed central pleat satisfy every purely combinatorial stacking rule (`experiments/ico_order.py 3`).
Two rings fail to give the contradiction because the stars of the fan vertices are then incomplete.
Checks: steps 1 and 2 on all 5832 foldings and the constant in step 6 (`ico_order.py 3 proof`); the linear program for the cap alone has no
strict solution with full stars at x, y, z. This proves the outcome of the computer search in section 10 independently of it.

**Towards other targets (OPEN).** The proof needs (i) a pleat strip with two copies one shift apart, displaced along n_F, (ii) a chain of corners from one end of a
crossing edge of F around p to the other, and (iii) inequality (3) at each corner of the chain. (i) and (2) hold for every target. (iii) is a condition on the
target's corners and is where the lattice differs: its corners allow many different stars, not one.

## 12. The same argument on the lattice: what carries over

**Tips of a shut hinge (PROVED, any target).** A shut hinge ab folds triangle wab onto w'ab. Both tips stay on the circle around ab, so their gap is normal
to the face, as in step 4 of section 11.

**Which stars can sit there (COMPUTER CHECK, exact integers, first order, `experiments/tips.py`).** 259 openable lattice stars contain a given triangle. Of the
2 x 259^2 = 134162 ways to put two of them at w and w' with a given one outside, 101700 (76%) are impossible: a shift along the normal takes some
triangle of one into a triangle of the other. The other 32462 pass strictly; no case is undecided. Only the conditions at the common point are used.
All 12 foldings with 3 or 4 rings that were tried satisfy the rule.

**What does not carry over.** On the icosahedron each star is determined up to three choices and the chain a, x, y, z, c always exists. On the lattice the two stars at the
tips share only 2 to 7 directions (2 in 39% of the allowed cases), and with 2 there is no chain around the point. So a contradiction needs a
chain that runs through several shut hinges. Whether one is forced at some depth is OPEN.

## 13. Stacked copies: a finite bound on the lattice from patches of fixed size

Say a folding of D_n onto the lattice *opens* if it has a displacement u satisfying the first-order conditions of `lattice_layer.py`. Say a folding of an
r-ring patch *holds m sheets* if m copies of it, all in the same place, open together: each copy has its own displacement, and the conditions
apply inside every copy and between any two. The m sheets are *alike* if every condition is met by the same alternative in every copy, and
by the same alternative for every two copies i < j.

**Proposition (PROVED).** Suppose that for some r and m no folding of an r-ring patch holds m alike sheets. Then only finitely many D_n have a
folding that opens. Shut hinges are allowed.
Proof. D_n contains at least c_r 2.618^n disjoint r-ring patches. Identify each with one model patch, preserving orientation. The folded patch is
determined by the place of its centre, at most (2n+1)^3 up to a constant factor, and one of finitely many foldings and directions. So for large n
any number M of disjoint patches have the same folded image. Restrict u to them: they open together. Each copy meets its conditions by one of finitely
many choices of alternatives, and so does each pair i < j. By Ramsey's theorem, for M large enough some m of the copies are alike. QED

This asks less than bounding the depth directly: r may be smaller than the largest number of rings that fold. It extends the plan of section 3 to
shut hinges, where a second copy may lie beside the first as well as inside it. It says nothing yet about real sheets: that needs the first-order
conditions to follow at every spacing, as section 5 shows for open hinges.

**Search (`COPIES=m ALIKE=1 lattice_learn.py`).** A pattern of hinges is forbidden when m copies of it cannot open together. A pattern that blocks one sheet
blocks m, so the patterns learned in the 5-ring searches can be reused.

**Found so far (OPEN question, examples only).**
- 3 rings hold four alike sheets (`data/stack_r3_m4.npz`: 85 vertices on 35 lattice points, all conditions between and inside the sheets checked
  separately from the solver). So r must be at least 4.
- Stacking is rare among foldings that open: of 13 such 3-ring foldings from earlier searches, none holds two sheets.
- 4 rings: one folding holds two alike sheets when only the order of triangles in the same place is required (floating-point linear programs). Under all
  conditions, and for three sheets, nothing is found or excluded.
