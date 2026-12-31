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
lattice or not. Groups r(G) with dense rotations are excluded by the next statement.

**No repeating sheet (PROVED).** Let G be a group of symmetries of the tiling, neither finite nor virtually cyclic, and X an embedding of the whole tiling in space. Then there is no homomorphism r from G
to the isometries of space with X(gv) = r(g) X(v).
Proof. Suppose there is. r is injective, because X is. G contains a free group (it is a discrete group of the hyperbolic plane that is not virtually cyclic), so r(G) is not virtually solvable, hence not discrete, and its rotation parts are dense in SO(3).
Take g_n, not 1, with r(g_n) -> 1. On every finite patch the copies X(g_n v) converge to X(v) from one side, the same for all triangles of the patch (no hinge of X is shut). So a normalised limit of r(g_n) - 1
is an infinitesimal motion z of space, not 0, with z(X(v)).n_t >= 0 for all triangles t at v and all v, after a change of sign. Let P be the set of all such z: a closed convex cone, carried into itself by a subgroup of
index at most 2 of r(G). If z and -z are in P, then z(X(v)) is parallel to all seven triangles at v, so z(X(v)) = 0 by the parity lemma, for all v, and z = 0. On the other hand, let w be the rotation part of some z in P.
If w is not 0, its images under a dense set of rotations have a positive combination equal to -w; adding this element of P to z gives a translation in P, or 0. If it is 0, then -z is in P. If it is a translation b, not 0,
then P contains the images of b under dense rotations, so also -b, being closed and convex. Both contradict P and -P having only 0 in common. QED

**Without rims (PROVED).** D_n embeds in R^3 for every n if and only if the whole tiling embeds in K^3 for some real closed field K. (Unit edges and disjointness of finitely many triangles are first-order conditions, so this is
the compactness theorem in one direction and Tarski's transfer in the other.) So the conjecture says: over no real closed field, infinitesimals allowed, does the whole {3,7} embed.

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
  sheet with a closed loop that does not bound in the sheet.
This does not lead to a contradiction: sheets in the closure can be annuli, although all D_n are disks. Suspended Plykin attractors are compact families of disjoint hyperbolic sheets in space of exactly this
kind. So topology alone does not exclude a whole {3,7} in a bounded region; unit triangles must be used.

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

**Settled in section 15:** such r and m = 2 exist, also for two sheets that are not alike.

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
- With the solver below, that folding also holds three alike sheets under the order conditions alone. So order alone gives no bound at r = 4 for m = 3.

## 14. Five rings fold onto the lattice

**A faster exact test (`experiments/layer_order.py`).** A SAT solver proposes who is above whom. Corners of the dual linear program (positive multiples of the
rows used, any multiples of the edge equations, sum zero) are minimal contradictions, and many are found per proposal. Conditions other than the order of triangles
in the same place are added only when the displacement found breaks them. Contradictions behind an "impossible" answer are checked in rational arithmetic. In the
final comparison with Yices (4087 patches of 20-70 triangles, one or two sheets) all answers agree and all 326 contradictions are confirmed.

**Example (CERTIFIED).** `experiments/data/fold_r5.npz`: 617 vertices on 221 lattice points, opening to first order. The 1463 edge equations are independent at the
lattice position (smallest singular value 0.038). `experiments/fold_small.py` opens it by 0.00056 and corrects the edges; `experiments/certify.py` proves that an exact
unit-edge embedding lies within 1e-12. The gaps are only 4e-8, so the sheet is embedded but almost flat onto the lattice.
So the lattice family has no bound below 6, and the earlier failures at 5 rings were failures of the solver, not evidence for a bound.

**Five foldings of five rings (all CERTIFIED).** They are drawn in `examples/folding.html`, except the one on 219 points.

| lattice points | file in `experiments/data` | edge equations at the lattice position | found by |
|---|---|---|---|
| 221 | `fold_r5.npz` | independent | search over all stars that open |
| 219 | `fold_r5_219.npz` | one dependency | the same |
| 225 | `fold_r5_225.npz` | independent | the same |
| 107 | `fold_r5_107.npz` | independent | a folding of the whole tiling that repeats (`experiments/lattice_closed.py`), cut out around a star of type B |
| 150 | `fold_r5_150.npz` | independent | search with the star types P, A, B, C, D of section 15 only, centre P |

The 107 one is a piece of a map of the whole tiling onto the lattice that repeats under symmetries of the lattice. It opens on five rings around a star of type B, but not on five rings around a star of type P, and not
on six rings. By section 15 no such map opens on the whole tiling.

**Why a tiny opening is enough.** If the edge equations are independent at the lattice position X0, X0 + h u can be corrected to exact edges by a move of order h^2, by the
implicit function theorem, while the first-order conditions separate touching triangles by an amount of order h. So for independent edges a folding that
opens to first order is a real embedding for every small h > 0, and the caveats of section 8 about over-braced shapes do not apply.

## 15. A finite bound for lattice foldings

Let X be a folding of a patch onto the lattice. As in section 13 it *opens* if there is a displacement u with (u_a - u_b).(X_a - X_b) = 0 on all edges such that
every gap of X + h u is of order h for small h > 0. Exactly: if x in t and x' in t' are different points of the patch with the same image p, then
u(x) - u(x') is not in the cone K = cone(t' - p) - cone(t - p). Seen from close up (scale h) near p, the sheets through p are the cones of X moved by u, and they are disjoint.
The searches use slightly stronger conditions (one separating plane for both ends of a common edge), so a bound here is a bound for them.

**Theorem (PROVED; finite facts by computer, in exact arithmetic).** No folding of D_n onto the lattice opens if n >= 37.

**Finite facts** (`experiments/stack_facts.py`, three minutes with Yices). Every "does not open" is checked with K at corners and at the middle of common edges only, so it holds for all
openings. Hinges are written 0 shut, 1 = 70.5 degrees, 2 = 109.5, 3 flat. A place is a lattice triangle. A pattern *opens twice* if two disjoint copies with the same image open together.
- F1. Of the 30 foldings of a star 22 open. Two disjoint stars with the same image open together only for seven types. A, B, C, D have no shut hinge and lie over
  seven different places. P, Q, R lie over five different places with hinges 2, 2, 3, 1, 3 around the corner, and have a pleat (two consecutive shut hinges, three layers) over one of
  the five: P over the place between the two hinges 2, Q and R over other places.
- F2. A folding of three rings with stars A, B, C, D only contains one of 42 patterns of 6 to 13 triangles, and none of these opens twice.
- F3. Three rows of three pleated stars along a pleat open. Only P-P-P opens twice.
- F4. The 15 other types that open have 648 images at a lattice point. Two such stars with the same image do not open together if they overlap either.
- F5. A folding of seven rings with stars P, A, B, C, D only contains one of 276 patterns of 4 to 41 triangles. 217 of these do not open, the other 59 do not open twice. (The exclusion was found with one SAT
  solver and repeated with another, CaDiCaL and Glucose.)
- F6. Two different placements of one of these 59 patterns, or of the two bad rows of F3, that have the same image and overlap do not open together either (3028 cases).

**Proof.** Let V(k) be the number of vertices within k steps in the tiling and P(k) = (10k^3 + 15k^2 + 11k + 3)/3 the number of lattice points within k steps. Suppose a folding of D_n opens. Around each
of the V(n-8) vertices within n - 8 steps from the centre take the ball of 8 rings.
- By F1 and F4 the stars of the 15 other types have different images, so there are at most 648 P(n-1) of them. Each is in at most V(7) of the balls.
- By F3, F5, F6 the placements of the 61 patterns that open only once have different images. The image of a pattern is given by that of one of its flags: 48 choices at each lattice point. So there are at most
  48 * 61 * P(n) of them, each in at most V(8) balls.
For n = 37 this is 4.5e11 + 5.75e12, less than V(29) = 6.7e12, and for larger n the left side grows more slowly. So one of the balls has none of these. All its stars are of the seven types. A star of type Q or R in
its inner seven rings would be the middle of a row of three pleated stars along one pleat, one of the two bad rows. (Pleats at neighbouring vertices continue each other in a zigzag, because a triangle
with three shut hinges does not open, see (a) below.) So the inner seven rings have stars P, A, B, C, D only, without the patterns of F5. This contradicts F5. QED

**What stops the layers.** The rest of this section is a proof by hand, from F1-F3 only, that some N exists. It gives no useful number, but it shows the reason.

**Step 0: a clean ball.** Call a ball of the tiling *clean* in X if all its stars are of the seven types, and none of the patterns excluded by F2 and F3 occurs. D_n contains
c_R 2.618^n disjoint balls of radius R. If it opens, an excluded pattern with a given image occurs in at most one of them, and there are O(n^3) images. So for every R and large n one of the balls is clean.
It remains to show that a clean ball that opens has bounded radius.

**Step 1: order rules.** Two different triangles over the same place are never at the same height, and one is above the other at all corners they do not share.
- (a) *Shut hinge.* If t1 and t2 are joined by a shut hinge, any third triangle over that place is above both or below both. (At one end of the hinge at least it has a
  vertex of its own, and there t1 and t2 have the same height.)
- (b) *Between two sheets.* Let e be an edge of the lattice where two sheets y-, y+ both turn from place f to place g, g not f. Let a third sheet z have a triangle over f between those of y- and y+,
  with an edge over e. Then across this edge z continues over g, between y- and y+, or it is shut and continues over f, between y- and y+.
  Proof. Cut with the plane through the middle of e perpendicular to e, close up. Each sheet is two rays from a point. Those of y- and y+ have the same directions and are disjoint, so they bound a
  region that goes to infinity only in the directions of f and g. z enters it along f and cannot leave it. QED

**Step 2: strips.** By (a), the neighbours of a triangle across two shut hinges are on opposite sides of it, so no triangle has three shut hinges. So in a clean ball, away from its rim, the shut
hinges form zigzag paths ... v0 v1 v2 ..., all stars on them are of type P (F3), the triangles T_i = v_i v_(i+1) v_(i+2) all lie over one place F, v_i over the corner i mod 3, and T_i is between
T_(i-1) and T_(i+1). Call {T_i} a strip S. It is a pile in the order of i, a spiral staircase over F. The three triangles over F in the star of v_i all belong to S. By (a), **a triangle over F that
is not in S is above all of S or below all of S.** Let Z(S) be the infinite zigzag path of the tiling that contains the v_i, and call the symmetry v_i -> v_(i+6) its turn. A turn moves T_i to T_(i+6), with the
corners over the same points. Different strips have different Z(S), and no symmetry other than 1 shifts two different zigzags along themselves: it has only one axis, and a zigzag consists of the edges whose middles are
on its axis.

**Step 3: a star between two equal stars.** Let y-, y+ be vertices over p whose stars have the same image, vertex by vertex, and z a third vertex over p. Suppose some triangle of z is between corresponding
triangles of y- and y+. If y- is of type A, B, C, D, the star of z has no shut hinge. If y- is of type P, the star of z is of type P with its pleat over the same place.
Proof. By (b), following the star of z around p we step from place to place in the cyclic order of the places of y-, forwards or backwards; a turn back is a shut hinge. At a pleat of y-
rule (a) gives more: z is above all three layers of one and below all three layers of the other, so (b) applies at both of its edges. The star of z has seven triangles. On a cycle of seven different places a closed walk of
seven steps goes around once and never turns. On a cycle of five it makes six steps one way and one back: one pleat. The corner is that of P, and in a clean ball only type P is left, whose pleat lies
over the place between the two hinges 2. QED

**Step 4: the contradiction.** Take a clean ball that opens and in it a strip S as long as we like (F2 gives a pleat near the centre). By F2 every ball of some fixed radius around a triangle of S contains a triangle
of another strip. There are finitely many foldings of such a ball. So if S is long enough, there is a power g of the turn of S, not the first, and a triangle T of S, such that the balls around T and gT are folded
in the same way: X(gv) = X(v) near T. In the ball around T take a shortest path of triangles t_0, ..., t_k from S to another strip S'. Then t_1, ..., t_(k-1) are in no strip, and consecutive
triangles are joined by open hinges. Let h be the turn of S.

*Going out.* z_j = h t_j lies between t_j and g t_j, over the same place, for all j. For j = 0 this is the order in S. Suppose it holds for j < k. Across the next edge z continues between them by (b), unless
that hinge of z is shut. Then by step 3, at an end v of the edge, the stars of v and hv have pleats over the same place, which is the place of z_j and so of t_j. So t_j is in a strip, j = 0, and z_0 has a shut hinge
towards h t_1. But h t_1 is not in S. Contradiction.
At the end t_k is in the strip S'. Let v be an end of the last edge. By step 3 the star of hv has its pleat over the place of t_k, and it runs around the point in the same sense as the star of v, since both do from
number k - 1 to number k. So t_k and z_k are the same layer of the two pleats, and the shut hinges at hv are the images under h of those at v. Hence z_k is in a strip S'' with Z(S'') = h Z(S'). S'' is neither the strip
of t_k nor that of g t_k, because h and h^-1 g do not shift Z(S'). So by step 2 *all* of S'' lies between t_k and g t_k.

*Coming back.* Let r be the turn of S''. Then r z_k is in S'', over the same place, hence also between t_k and g t_k. Now follow the path back: r z_j lies between t_j and g t_j for j = k, ..., 0, by the same
argument (r z_k is open towards r z_(k-1), because z_k is open towards z_(k-1) and r preserves Z(S'')). So r z_0 lies over F between two triangles of S. By step 2 it belongs to S.
Write z_0 = T_i and r z_0 = T_m. The only open hinge of T_i is over the corners i, i+2 (mod 3), and it leads to z_1. That of T_m leads to r z_1 and is over the same two corners. So m = i mod 3. As r preserves orientation and
T_i, T_(i+1) have opposite orientations, m - i is even. So r moves T_i to T_m like a power of h, and equals it. Then r shifts Z(S) and Z(S''), so Z(S'') = Z(S) = h Z(S), and Z(S') = Z(S). Contradiction. QED

**Comments.**
- In words: a pile of layers folded around one triangle cannot be entered by another sheet. A sheet squeezed between two turns of the staircase must follow them to the next staircase, go around once there,
  and on its way back it is inside the first one.
- 37 comes from counting images, not from the geometry. Balls with the seven star types only open up to five rings (section 14) and never at seven, but 37 rings are needed before the count forces such a ball. Foldings with
  all star types are known up to five rings; for six rings nothing is known.
- What is special to the lattice is only F1-F3: finitely many shapes, and in long pleats one pleat per corner. Rules (a), (b) and the counting of steps in step 3 hold for any target.
- **Not covered:** real sheets close to a lattice folding whose gaps are of second order. There a copy can run inside a shut fold, which (a) excludes only to first order. Section 16 excludes this along staircases, but not yet at other stars.

## 16. Beyond the lattice: sheets that run side by side

Section 15 has two parts. (A) Sheets without shut folds do not stay parallel for three rings (F2, F5). (B) Sheets with shut folds are caught in spiral staircases (steps 1-4). Part (B) needs little of the lattice; part (A) is the
question that is left. This section gives two general statements for (B). For (A) it proves that the gap between two sheets side by side grows exponentially, for all sheets and not only on the lattice.

**Folded corners (PROVED, first order).** Let two disjoint stars open together over the same image, which may be any closed walk of seven unit triangles around a point. If it has a shut hinge, the image is a corner of five
triangles, and the star goes around it once with one pleat, as P, Q and R do.
Proof. Cancel the doubled steps of the walk. A closed walk without doubled steps is left, of length 5 or 3 because 7 is odd, hence a simple cycle.
- Let f be a place and e one of its edges at the corner. Suppose that two layers over f continue across e over different places g and h. These layers are joined through doubled steps, so by rule (a), carried from the shut hinge
  inwards, both stars have such a pair, and no layer of one star lies between the two layers of the other. In the cross-section of rule (b) each star has a line from f to g and a line from f to h. The lines do not cross, so among the
  layers over f those that go to g lie on one side of those that go to h. For two stars this puts a layer of one between the two layers of the other. Contradiction.
- So everything over f that crosses e goes to one place. The image is a simple cycle of three or five places, and the shut hinges form pleats. On five places this is one pleat over one place. Three places are a corner of a regular
  tetrahedron, which is a corner of the lattice, and by F1 no such star holds two. QED

**Staircases have no parallel copies (PROVED, constant not worked out).** Two sheets can also be *nested* at a shut hinge, one fold inside the other. Then the gap is much smaller than the shift, which section 15 does not allow for
(gaps of second order). Along a strip this is impossible: there is d > 0 such that no two disjoint strips of six hinges along the same path, all triangles within d of one triangle F, are nested at all six hinges.
Proof. Otherwise let d -> 0 and divide the displacements w_i of the vertices v_i by the largest one. The triangles at v_i face up and down alternately, and the copy stays on one side of each, so in the limit w_i is parallel to F.
Neighbouring triangles share two vertices, so all of them move by the same infinitesimal motion m of the plane of F. At each hinge the fold that is inside has moved away from the crest, so m moves this edge of F inwards at hinges of one
parity and outwards at the others. Hinges i and i + 3 lie on the same edge of F and have different parity. So m moves every edge of F along itself, and m = 0. Contradiction. QED
This holds for every ratio of gap, shift and fold angle.

**Sheets side by side: equations without coordinates (PROVED).** Let X be a patch and w a motion with (w_u - w_v).(u - v) = 0 on all edges and w_v . n_T > 0 for all triangles T at v, every inner star turning once around w (sections 4, 6).
Put r_v = |w_v| and m_vu = w_v.(u - v); then m_uv = -m_vu. At a corner of a triangle at v, with edges 1 and 2, let

  c_i = m_i / r,  nu = sqrt(1 - (4/3)(c_1^2 + c_2^2 - c_1 c_2)),  beta = atan2((sqrt3/2) nu, 1/2 - c_1 c_2),  gamma_1 = atan2(nu, (2 c_2 - c_1)/sqrt3),  gamma_2 = atan2(nu, (2 c_1 - c_2)/sqrt3).

beta is the angle the corner takes around w, and gamma_i the angle at edge i between the triangle and the half plane of w. Then
(i) at every inner vertex the seven beta add up to 2 pi; (ii) at every inner edge the two gamma have the same sum at both ends, the dihedral angle.
Conversely, every r > 0 and antisymmetric m with real nu > 0 that satisfies (i) and (ii) on a disk comes from a pair (X, w), unique up to rigid motions.
Proof of the converse. By (i) the seven triangles at v close up around w_v. By (ii) neighbouring stars fit together, and the disk is simply connected. QED
So the two conditions that are awkward in coordinates, turning once and facing one way, are built in. Random starts almost always lead to a solution, which was not so before.

**One function (PROVED).** Phi = gamma_1 m_1 + gamma_2 m_2 + beta r satisfies dPhi = gamma_1 dm_1 + gamma_2 dm_2 + beta dr. So (i) and (ii) say that the sum of Phi over all corners minus 2 pi times the sum of r is stationary.
Its value then depends on the rim only; this is the balance of section 6. If the star flexes with fold angles th_i(t), then the sum of m_i th_i'' is -2 times the area of the heptagon with edge vectors th_i' e_i, seen along w. On heptagons with
given edge directions that turn once, area has signature (1,4) (Bavard-Ghys). On the flexes of a star it has signature (1,3), except for a few stars shaped like a cap (1 of 1500 random ones). So these equations are
of wave type, as they should be for negative curvature, and there is no maximum principle to rely on.

**Crowding alone is not enough.** Whole planes with exponential growth and bounded bending can be embedded in a bounded part of space: the unstable leaves of a Plykin attractor, suspended in a solid torus. There the gaps
die out along the leaves, away from the holes. So a proof has to use that all edges are equal, that is, that neighbouring sheets are congruent.

**A flow (PROVED).** Let th_e be the fold angle at the edge e, positive if it is a valley seen from w. Say that th_e m_vu / 2 flows along the edge from v to u. Nothing is lost on the way, because m_uv = -m_vu. Out of v flows

  flow(v) = (1/2) sum_e th_e (w_v . e) = k_v . w_v / 2     (section 6).

If the star of v lies in no half space, it absorbs at least (pi/72)|w_v|: the integral of i is -pi/3, i >= -2, and i = -2 next to the equator is the cheapest way. A star in a half space can give off up to 0.56 |w_v| (NUMERICAL).
So a single star has no sign, and neighbours have to help.

**Gifts inside a triangle (PROVED).** Let b1, b2, b3 be the unit directions of the three medians of a triangle T, b1 the one through its corner v. Put g_v(T) = (|w_v . b2| + |w_v . b3|)/2 - |w_v . b1|.
Then the g of the three corners of T add up to at least 0.
Proof. The median through v keeps its length, so w . b1 is the same at both of its ends. The far end is the midpoint of a side and moves by the mean of the ends of that side. So |w . b1| at v is at most the mean of |w . b1| at the two
other corners. Add this up for the three medians. QED

**Every star absorbs (PROVED; one inequality in two variables is checked by `experiments/absorb.py`).** If w_v . n_T > 0 on the seven triangles of a star and the star turns once around w_v, then

  flow(v) + 0.276 (sum of g_v(T) over the seven triangles) <= -0.07 |w_v|.

Proof. Let |w| = 1. For a triangle at v with edges e1, e2 let E_T be half the integral of |N . w| over the unit vectors N with N . e1 > 0 > N . e2. For a given N, exactly s(N) triangles have edges on both sides, so the formula of section 6
reads flow(v) = pi - sum of E_T. The angles beta_T of the triangles around w add up to 2 pi. For every direction of w above a single triangle the program proves

  E_T + 0.058 beta_T - 0.276 g_v(T) >= (2 pi 0.558 + 0.07)/7.

The sum over the seven triangles is the claim. The inequality has two variables, the direction of w; E_T and g_v(T) have known Lipschitz constants, and 36,000 cells settle it. QED
Tests: the formula for the flow holds to 1e-10 on 600,000 random stars, where the left side of the claim is at most -0.21 |w_v|. The numbers 0.276 and 0.558 come from a linear program; gifts along more directions raise 0.07 to 0.14.

**The gap grows (PROVED).** Let all stars of the disk D_j(v) be complete, and let W(j) be the sum of |w| over it. Then W(j+1) >= 1.02 W(j). So W(R) >= 1.02^R |w_v|.
Proof. Add up the last statement over D_j(v). Flows inside cancel, and triangles inside give at least 0. A vertex u on ring j + 1 has one or two neighbours in D_j(v), and at most three of its triangles reach into it. The flow from u is at most
(pi/2) sqrt3 |w_u|, and the gifts of u that are missing in the sum are at most 3 (sqrt3/2) 0.276 |w_u|. Together this is less than 3.44 |w_u|. So 0.07 W(j) <= 3.44 (W(j+1) - W(j)). QED
Section 6 has this only for patches in which every star absorbs by itself.

**Room (PROVED, first order).** The gap above the star of v has volume at least c|w_v|, with one c > 0 for all stars.
Proof. Above a triangle T the gap has volume (area/3)(sum of w . n_T over its corners), and all terms are positive. So it is enough that w_v is never parallel to all seven triangles; then compactness gives c. Suppose it is. Each step from
one edge of the star to the next goes 60 degrees along a great circle through the poles +-w, and only at a pole can it change to another circle. If one angle to w is a multiple of 60 degrees, all are, and their parity changes at every step.
That is impossible for seven steps. Otherwise all edges lie on one circle, and seven steps of +-60 degrees do not add up to a multiple of 360. QED

**Consequence (PROVED, first order).** If nothing lies between two sheets that run side by side for R rings around v, then W(R) <= C R^3, and |w_v| <= C R^3 / 1.02^R. So the sheets almost touch in the middle, exponentially close in R.
On the whole tiling without rim there is no such pair at all. (Here it is used that nothing lies between the two sheets. A one-sided w whose gaps grow without limit is not excluded.)
This needs no lattice, and shut folds are allowed as long as both sheets have the same folds.
Real sheets at a small distance d satisfy the same equations if X is replaced by the mean of the two sheets, whose edges are shorter than 1 by O(d^2). As the inequality is strict, it should survive for small d (SKETCH).

**Two sheets alone give no bound (NUMERICAL, `side_by_side.py total`).** Section 3 asks for a patch size on which no two sheets fit side by side. As far as the conditions on a pair go, five rings are not enough. The table shows the mean of |w| on the
outer ring for the smallest total found, with |w| = 1 in the middle and nu >= 0.02. X may cross itself far away; only the conditions of a pair are imposed.

| rings | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| around a vertex | 0.20 | 0.13 | 0.19 | 1.5 | |
| around a triangle, with a threefold rotation | 0.28 | 0.17 | 0.28 | 2.7 | 9.4 |

In the five-ring example the total grows by a factor of 3 to 8 per ring, so the proved 2% is far from the truth. From four rings on even the mean gap was larger outside than in the middle. The examples behind the table cross themselves from four rings on.
Disks with four and five rings that do not cross themselves and leave room for a parallel copy were found as well; runs with six rings ended with crossings (programs not in the repository).
So a proof has to use many sheets, that is, the places where sheets separate.

**Where the sheets separate (NUMERICAL, `experiments/side_by_side.py`).** Growth from the middle is no contradiction in a finite disk, because the rim can feed the flow. So consider sheets without rim. They are side by side outside some pieces
where they separate. Could such a piece feed the gap around it, as the holes of a Plykin attractor do? Layer 0 is the rim of a convex piece, a closed ring or a straight line, and only its outer triangles are used. The table shows the largest flow
found from layer J to layer J + 1, per |w| on layer J. nu is a lower bound for the cosine between w and the normals; nu = 0 allows shut folds. The searches are random, so the true values may be larger.

| complete layers J | nu >= | `4` (outside a ring) | `44` | `3` | `23` (outside a straight line) | `2323` |
|---|---|---|---|---|---|---|
| 1 | 0.02 | +0.55 | +0.84 | +0.68 | +0.82 | |
| 2 | 0.02 | -0.131 | -0.145 | -0.089 | -0.053 | -0.083 |
| 2 | 0.002 | -0.065 | | -0.040 | -0.029 | |
| 2 | 0.0002 | -0.037 | | -0.005 | **+0.013** | |
| 3 | 0.02 | -0.180 | | -0.179 | -0.179 | |
| 3 | 0.002 | -0.509 (one solution) | | -0.066 | -0.139 | |
| 3 | 0.0002 | none found | | -0.037 | -0.139 | |

The columns are the numbers of outward edges along layer 0.

Once three layers are complete, the flow goes towards the piece in every case. The worst solutions have two or three moving neighbours on layer J and everything further inside at rest. A single vertex can send 1.8 |w| outwards even then, so only
sums along a layer have a sign. The solutions were rebuilt with coordinates: unit edges, w facing one way, every star turning once.

**A rule that would prove this (NUMERICAL).** Let every corner of a star on layer j >= 1 give an amount to its triangle that depends on j, on the kind of the corner (which edges lead to the layer before, along the layer, to the next one), on the two fold
angles and on w. Suppose that in every triangle the gifts of the corners on layers >= 1 add up to at least 0, that the gifts of a star add up to at most 0 on layers 1, ..., J-1 and to at most -t|w| on layer J, with t > 0, and that "every star absorbs" is
used outside layer J. Adding up, nothing comes from the piece. So **a pair outside a convex piece is 0 from layer J on, if its total in a ball grows more slowly than an exponential.** In linear programs with gifts that are piecewise linear in angle and
direction (tables of 9 angles by 12 directions), and random stars and triangles as constraints, the best t is negative for J = 1 and 2 (-0.79 and -0.05). For J = 3 it had fallen to 0.11 and was still falling when the run was stopped. For J = 4 it stays at
0.31. So four layers seem to be enough. This is no proof, since the constraints are samples. A star has six degrees of freedom, too many for cells. But if it is cut open at one edge, and each corner hands on a function of the direction of w, the condition splits into
one inequality in three variables per edge. For "every star absorbs" this loses little once the stars are sorted into 4 to 8 classes by one angle (0.14 to 0.18 is left of 0.21). For four layers it is not settled.

**What this would give for (A) (SKETCH).** Suppose D_n embeds for every n. Take a limit of whole tilings without rim; they may touch, but do not cross (section 10). Away from pleats:
- *The sheets fill no volume.* If they did, almost every sheet in the filled part would have a derivative w across the pile, a pair as above at every vertex. Let V(R) be the sum of |w| over all stars in a ball of radius R of space, integrated across
  the pile. Flows and gifts go to neighbours, at most one unit away, so 0.07 V(R) <= C (V(R+1) - V(R)). So V grows exponentially, but there is only room for C R^3. This needs no rule for separating places.
- *The gaps close.* On one side of a sheet let g be the distance to the next sheet that does not coincide with it. In a ball of radius R at most C R^3 vertices have g >= d, because each of them has a gap of positive volume. Put convex pieces around them.
  Elsewhere the sheet and its neighbour are a pair, up to errors of order d. By the rule above everything absorbed from layer J on has to come in through the surface of the ball. So its sum grows exponentially with R, and is 0.
- *Also on the layers before, if no hinge is flat or shut.* If w_v is not 0 and three neighbours of v in a row are at rest, their edges are perpendicular to w_v, so the hinge at the middle one is flat or shut. Hence without such hinges w cannot stop
  after a few layers: it is 0 on all layers outside the piece.

So apart from C R^3 vertices per ball, every sheet touches the next one exactly. **The limit is a folding of the whole tiling onto a locally finite set Y of unit triangles, as in section 15.** This is why the lattice foldings are the key case.
Not worked out: pieces that come close to each other, hinges that are nearly flat, and pleats, where the neighbour of a sheet can change at any scale.

**The foldings that are left.** Without pleats a star lies over seven different edges. So Y has at least 3.5 edges of length 1 per vertex, against three coordinates per vertex. Such sets are overbraced, but they are not rare: with enough symmetry
the unknowns and the equations balance. A repeating surface with inversion centres off the surface and 12 classes of vertices has 36 + 6 unknowns and 42 edges. Of 278 random starts 276 led to an exact surface of this kind, 272 of them without crossings
(NUMERICAL, programs not in the repository). Over a pleated star like P there are only five edges, 2.5 per vertex, and Y can be flexible. There are two kinds.
1. *No sheets part.* Then the tiling is wound around a surface S with seven triangles at every vertex, as its covering. On the lattice two sheets fit together for at most two rings of open stars (F2), and around the icosahedron-octahedron surface not even
   over two neighbouring stars (section 5). In a thin layer around a closed surface S the whole tiling does not fit, to first order: there the total of every gap is finite, so there are no gaps, and the sheets fill no volume. But disks D_n
   whose distance from S shrinks with the depth are not excluded by this. OPEN.
   *How a counterexample to a finite maximum could look (SKETCH).* Let S be a repeating surface of unit triangles without crossings, seven at every vertex, and U a motion of its covering, which is the whole tiling. Two sheets over the same place of S
   differ by a deck transformation g. If U(g x) - U(x) is one-sided for every g other than the identity, all sheets move apart in one consistent order, every D_n embeds, and there is no maximum. For this, every vertex of S needs one-sided motions
   on K rings of the covering, for every K. Best results so far (NUMERICAL, programs not in the repository): a surface without crossings that has them on two full rings around every vertex, but not on three. And a surface with one kind of star, whose
   folds are 70.53, 0, -70.53, 38.94, 0, 0, -70.53 degrees: it has them on at least six rings, but it does not repeat, and it crosses itself within three rings.
2. *Sheets part.* If they come together again the gap is a lens, see below. They could also part along an infinite line. Without the sheets beyond the line this is easy: a straight row of triangles winds around a row of tetrahedra (the tetrahelix), with
   hinges of 70.5 and 141 degrees, and both its sides lie on the same helix. Whether the two half planes beyond can coincide is not known. OPEN.

If neither kind exists with all hinges at least a open and none within a of flat, the sketch gives a bound N(a) for embeddings with such hinges. Pleats are a separate problem.

**Lenses.** A *lens* consists of two isometric embeddings of the same disk D of the tiling that agree on the rim of D, but not inside, and do not cross.
- There are as many equations as unknowns, 6i + 3b - 6 for i inner vertices and b on the rim. So lenses of a given shape should be isolated, except for special families.
- **Thin lenses do not exist (PROVED, first order).** They would give a pair with w = 0 on the rim. Add up "every star absorbs" over the inner stars: nothing comes from the rim, so w = 0.
- One inner vertex (PROVED): its two positions are mirror images, the rim is a closed path of seven unit steps on a circle of radius less than 1, and without crossings this is a pentagon with one step taken back and forth, or a triangle with two.
  So these lenses, double pyramids, have a pleat.
- **No lens is symmetric in the plane of its rim, if D is convex and the sheets do not hang over the rim (PROVED).** Cut off triangles with two sides on the rim; they lie in the plane. Let k_v be the number of triangles of D at the rim vertex v, now 2 or 3.
  By Euler's formula the sum of 3 - k_v is 6 + i, so at least 7 vertices have k_v = 2. There the rim turns by at least 60 degrees, because two triangles span at most 120, and where k_v = 3 it does not turn back. A plane polygon turns by 360 degrees in total,
  less than 7 * 60. Contradiction.
- Searches (NUMERICAL). With pleats there are symmetric lenses with 2, 3 and 4 inner vertices. Without pleats none was found: about 260 runs from inflated bodies with up to 8 inner vertices all end flat, and in symmetric searches with up to 12 inner
  vertices crossings are left.

**What does not work.**
- A flow that depends on the fold angle only, without gifts. For every odd, piecewise linear F with 24 or 60 steps some star with a one-sided w has sum F(th_i) c_i >= 0 (linear program over F).
- Single layers. One complete layer absorbs in all cases with nu >= 0.02, but not near shut folds.
- Two sheets on patches of a fixed size, see the table with five rings above.
- Rules for the layers around a piece with one weight per layer and gifts that depend on the direction of w only. The linear program gives t <= -1.1 for up to four layers.

**Order of work proposed.**
1. Prove the rule with four layers, by inequalities in three variables. Then sheets fit exactly away from the places where they part, and the lattice picture holds for all limits without pleats.
2. The two kinds of foldings that are left without pleats: disks wound around a surface with seven triangles at every vertex, and sheets that part. For the first kind the question is whether a repeating surface without crossings can have a
   one-sided motion on its whole covering, ordered as described above. If so, there is no maximum. If not, that is the statement to prove.
3. Foldings of the whole tiling onto a locally finite set of triangles, with gaps of different orders of size. Section 15 excludes them on the lattice if all gaps have the same order. For staircases every order is covered by the statement above;
   the stars of the 15 other types, which can hold nested copies, are a finite search like F5, with w . n >= 0 in place of "opens twice".
4. Pleats: steps 1-4 of section 15 for any folding, where finitely many shapes are replaced by a limit. With pleats lenses exist, and the image can be flexible.
