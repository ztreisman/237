import Hyp237.Embedding

/-!
# No tight rolls

Take three consecutive unit triangles `v a p`, `v a b`, `v b q` around a vertex `v`. The hinge on `v a` has
angle below `arccos (1/3) ≈ 70.53°` exactly when `dist b p < 1` (`hinge_lt_iff`), and similarly for `v b`
and `dist a q < 1`. If both hinges are that tight and `p`, `q` lie on the same side of the plane `v a b`, the
outer triangles cross (`exists_common_point`). So in an embedding two tight neighbouring folds always
form a Z (`NoCrossing.z_fold`).

Proof: put `v` at the origin and let `n` be normal to the plane. The unit lengths give
`p = (1-y)/2 • a + y • b + h • n` and `q = z • a + (1-z)/2 • b + k • n` with `4 h² |n|² = 3 (1 - y²)` and
`4 k² |n|² = 3 (1 - z²)`, and tightness says `y, z > 1/3`. The point `k • p + s • a = h • q + u • b` has
the same height in both triangles, with `s = h z - k (1-y)/2` and `u = k y - h (1-z)/2`. Here `s > 0` amounts to
`4 z² (1+y) > (1-y) (1-z²)`, which holds as the sides are above and below `16/27`; likewise `u > 0`.
-/

namespace Hyp237

open scoped RealInnerProductSpace

/-- The coefficient of the common point is positive; `1/3` is sharp. -/
theorem coeff_pos {y z h k N : ℝ} (hy : 1 / 3 < y) (hz : 1 / 3 < z) (hN : 0 < N) (hh : 0 < h) (hk : 0 < k)
    (hy2 : 4 * (h ^ 2 * N) = 3 * (1 - y ^ 2)) (hz2 : 4 * (k ^ 2 * N) = 3 * (1 - z ^ 2)) :
    0 < h * z - k * ((1 - y) / 2) := by
  have y1 : y < 1 := by nlinarith [mul_pos (pow_pos hh 2) hN]
  have z1 : z < 1 := by nlinarith [mul_pos (pow_pos hk 2) hN]
  have h1 : 16 / 27 < 4 * z ^ 2 * (1 + y) := by
    have : 1 / 9 < z ^ 2 := by nlinarith
    nlinarith
  have h2 : (1 - y) * (1 - z ^ 2) < 16 / 27 := by
    have : 1 / 9 < z ^ 2 := by nlinarith
    nlinarith
  have key : (k * ((1 - y) / 2)) ^ 2 * N < (h * z) ^ 2 * N := by
    have e1 : (k * ((1 - y) / 2)) ^ 2 * N = 3 / 16 * (1 - y) * ((1 - y) * (1 - z ^ 2)) := by
      linear_combination (1 - y) ^ 2 / 16 * hz2
    have e2 : (h * z) ^ 2 * N = 3 / 16 * (1 - y) * (4 * z ^ 2 * (1 + y)) := by
      linear_combination z ^ 2 / 4 * hy2
    rw [e1, e2]
    exact mul_lt_mul_of_pos_left (h2.trans h1) (by linarith)
  have := lt_of_pow_lt_pow_left₀ 2 (by positivity) (lt_of_mul_lt_mul_right key hN.le)
  linarith

/-- Coordinates of the far corner `p` of a unit triangle hinged on `0 a`, next to the unit triangle `0 a b`. -/
theorem corner_coords {a b n p : E3} (ha : ‖a‖ = 1) (hb : ‖b‖ = 1) (hab : ⟪a, b⟫ = 1 / 2)
    (hna : ⟪n, a⟫ = 0) (hnb : ⟪n, b⟫ = 0) (hn : n ≠ 0) (hp : ‖p‖ = 1) (hap : ⟪a, p⟫ = 1 / 2)
    (hbp : 1 / 2 < ⟪b, p⟫) :
    ∃ y h : ℝ, p = ((1 - y) / 2) • a + y • b + h • n ∧ 1 / 3 < y ∧
      4 * (h ^ 2 * ‖n‖ ^ 2) = 3 * (1 - y ^ 2) ∧ ⟪n, p⟫ = h * ‖n‖ ^ 2 := by
  have haa : ⟪a, a⟫ = 1 := by rw [real_inner_self_eq_norm_sq, ha]; norm_num
  have hbb : ⟪b, b⟫ = 1 := by rw [real_inner_self_eq_norm_sq, hb]; norm_num
  have hba : ⟪b, a⟫ = 1 / 2 := by rw [real_inner_comm]; exact hab
  have han : ⟪a, n⟫ = 0 := by rw [real_inner_comm]; exact hna
  have hbn : ⟪b, n⟫ = 0 := by rw [real_inner_comm]; exact hnb
  have hnn : ⟪n, n⟫ = ‖n‖ ^ 2 := real_inner_self_eq_norm_sq n
  have hN : 0 < ‖n‖ ^ 2 := by positivity
  have li : LinearIndependent ℝ ![a, b, n] := by
    rw [Fintype.linearIndependent_iff]
    intro g hg
    simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.head_cons, Matrix.tail_cons] at hg
    have e1 := congrArg (fun x => ⟪a, x⟫) hg
    have e2 := congrArg (fun x => ⟪b, x⟫) hg
    have e3 := congrArg (fun x => ⟪n, x⟫) hg
    simp only [inner_add_right, inner_smul_right, inner_zero_right, haa, hbb, hba, hab, han, hbn, hna, hnb, hnn]
      at e1 e2 e3
    have g2 : g 2 = 0 := by
      have : g 2 * ‖n‖ ^ 2 = 0 := by linarith
      exact (mul_eq_zero.1 this).resolve_right hN.ne'
    intro i; fin_cases i
    · show g 0 = 0; linarith
    · show g 1 = 0; linarith
    · exact g2
  have hspan := li.span_eq_top_of_card_eq_finrank (by simp)
  have hmem : p ∈ Submodule.span ℝ (Set.range ![a, b, n]) := by rw [hspan]; trivial
  obtain ⟨g, hg⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1 hmem
  simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
    Matrix.head_cons, Matrix.tail_cons] at hg
  generalize g 0 = x at hg; generalize g 1 = y at hg; generalize g 2 = h at hg
  have e1 : x + y / 2 = 1 / 2 := by
    rw [← hap, ← hg]
    simp only [inner_add_right, inner_smul_right, haa, hab, han]; ring
  have e2 : ⟪b, p⟫ = x / 2 + y := by
    rw [← hg]; simp only [inner_add_right, inner_smul_right, hbb, hba, hbn]; ring
  have e3 : ⟪n, p⟫ = h * ‖n‖ ^ 2 := by
    rw [← hg]; simp only [inner_add_right, inner_smul_right, hna, hnb, hnn]; ring
  have e4 : 1 = x ^ 2 + y ^ 2 + x * y + h ^ 2 * ‖n‖ ^ 2 := by
    have : ⟪p, p⟫ = 1 := by rw [real_inner_self_eq_norm_sq, hp]; norm_num
    rw [← this, ← hg]
    simp only [inner_add_right, inner_add_left, inner_smul_right, real_inner_smul_left, haa, hbb, hab, hba, han,
      hbn, hna, hnb, hnn]
    ring
  have hx : x = (1 - y) / 2 := by linarith
  subst hx
  exact ⟨y, h, hg.symm, by linarith, by linear_combination -4 * e4, e3⟩

/-- Unit length and unit side `a p` give `⟪a, p⟫ = 1/2`; more generally distance measures the inner product. -/
theorem inner_of_dist {v a p : E3} (ha : dist v a = 1) (hp : dist v p = 1) :
    ⟪a - v, p - v⟫ = 1 - dist a p ^ 2 / 2 := by
  have h := norm_sub_sq_real (a - v) (p - v)
  rw [sub_sub_sub_cancel_right, ← dist_eq_norm, ← dist_eq_norm, ← dist_eq_norm, dist_comm a v, dist_comm p v, ha, hp] at h
  linarith

/-- A point of a triangle, written from its corner `v`. -/
theorem mem_tri_of_coeffs {v a p : E3} {s t : ℝ} (hs : 0 ≤ s) (ht : 0 ≤ t) (h : s + t ≤ 1) :
    v + (s • (a - v) + t • (p - v)) ∈ convexHull ℝ {v, a, p} := by
  have hv : v ∈ convexHull ℝ ({v, a, p} : Set E3) := subset_convexHull _ _ (by simp)
  have ha : a ∈ convexHull ℝ ({v, a, p} : Set E3) := subset_convexHull _ _ (by simp)
  have hp : p ∈ convexHull ℝ ({v, a, p} : Set E3) := subset_convexHull _ _ (by simp)
  have := (convex_convexHull ℝ ({v, a, p} : Set E3)).sum_mem (t := Finset.univ)
    (w := ![1 - s - t, s, t]) (z := ![v, a, p])
    (by intro i _; fin_cases i <;> simp <;> linarith)
    (by simp only [Fin.sum_univ_three, Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two,
      Matrix.head_cons, Matrix.tail_cons]; ring) (by intro i _; fin_cases i <;> simpa)
  convert this using 1
  simp [Fin.sum_univ_three]; module

/-- **No tight rolls.** If both hinges are tight and both outer corners are on the same side of the
middle triangle, the outer triangles share a point besides `v`. -/
theorem exists_common_point {v a b p q n : E3}
    (hva : dist v a = 1) (hvb : dist v b = 1) (hab : dist a b = 1)
    (hvp : dist v p = 1) (hap : dist a p = 1) (hvq : dist v q = 1) (hbq : dist b q = 1)
    (hbp : dist b p < 1) (haq : dist a q < 1)
    (hna : ⟪n, a - v⟫ = 0) (hnb : ⟪n, b - v⟫ = 0) (hnp : 0 < ⟪n, p - v⟫) (hnq : 0 < ⟪n, q - v⟫) :
    ∃ x ≠ v, x ∈ convexHull ℝ {v, a, p} ∧ x ∈ convexHull ℝ {v, b, q} := by
  have hn : n ≠ 0 := by rintro rfl; simp at hnp
  have hN : 0 < ‖n‖ ^ 2 := by positivity
  have nrm : ∀ {x : E3}, dist v x = 1 → ‖x - v‖ = 1 := fun {x} h => by rw [← dist_eq_norm, dist_comm, h]
  have sq : ∀ {x y : E3}, dist x y < 1 → dist x y ^ 2 < 1 := fun {x y} h => by
    nlinarith [dist_nonneg (x := x) (y := y)]
  obtain ⟨y, h, ep, hy, hy2, hh⟩ := corner_coords (nrm hva) (nrm hvb)
    (by rw [inner_of_dist hva hvb, hab]; norm_num) hna hnb hn (nrm hvp)
    (by rw [inner_of_dist hva hvp, hap]; norm_num) (by rw [inner_of_dist hvb hvp]; linarith [sq hbp])
  obtain ⟨z, k, eq, hz, hz2, hk⟩ := corner_coords (nrm hvb) (nrm hva)
    (by rw [inner_of_dist hvb hva, dist_comm, hab]; norm_num) hnb hna hn (nrm hvq)
    (by rw [inner_of_dist hvb hvq, hbq]; norm_num) (by rw [inner_of_dist hva hvq]; linarith [sq haq])
  have h0 : 0 < h := by rw [hh] at hnp; exact pos_of_mul_pos_left hnp hN.le
  have k0 : 0 < k := by rw [hk] at hnq; exact pos_of_mul_pos_left hnq hN.le
  have s0 := coeff_pos hy hz hN h0 k0 hy2 hz2
  have u0 := coeff_pos hz hy hN k0 h0 hz2 hy2
  set s := h * z - k * ((1 - y) / 2) with hs
  set u := k * y - h * ((1 - z) / 2) with hu
  have same : s • (a - v) + k • (p - v) = u • (b - v) + h • (q - v) := by
    rw [ep, eq, hs, hu]; module
  -- scale down so that the point lies in both triangles
  set M := s + k + u + h with hM
  have M0 : 0 < M := by positivity
  have sc : ∀ c d : ℝ, ∀ x y : E3, (c / M) • x + (d / M) • y = M⁻¹ • (c • x + d • y) := by
    intro c d x y; rw [smul_add, smul_smul, smul_smul, div_eq_inv_mul, div_eq_inv_mul]
  refine ⟨v + ((s / M) • (a - v) + (k / M) • (p - v)), ?_, ?_, ?_⟩
  · intro hx
    have h1 : (s / M) • (a - v) + (k / M) • (p - v) = 0 := by simpa using hx
    have h2 := congrArg (fun x => ⟪n, x⟫) h1
    simp only [inner_add_right, inner_smul_right, hna, inner_zero_right, mul_zero, zero_add] at h2
    exact absurd h2 (by positivity)
  · exact mem_tri_of_coeffs (by positivity) (by positivity)
      (by rw [← add_div, div_le_one M0]; linarith)
  · rw [sc, same, ← sc]
    exact mem_tri_of_coeffs (by positivity) (by positivity)
      (by rw [← add_div, div_le_one M0]; linarith)

/-- For unit triangles `v a b` and `v a p`, the hinge angle, measured at the midpoint of the common edge, is
below `arccos (1/3)` exactly when the far corners are less than one edge apart. -/
theorem hinge_lt_iff {v a b p : E3} (hva : dist v a = 1) (hvb : dist v b = 1) (hab : dist a b = 1)
    (hvp : dist v p = 1) (hap : dist a p = 1) :
    EuclideanGeometry.angle b (midpoint ℝ v a) p < Real.arccos (1 / 3) ↔ dist b p < 1 := by
  set m := midpoint ℝ v a with hm
  have hmv : m - v = (1 / 2 : ℝ) • (a - v) := by rw [hm, midpoint_eq_smul_add, invOf_eq_inv]; module
  have haa : ⟪a - v, a - v⟫ = 1 := by rw [inner_of_dist hva hva]; simp
  have hAB : ⟪a - v, b - v⟫ = 1 / 2 := by rw [inner_of_dist hva hvb, hab]; norm_num
  have hAP : ⟪a - v, p - v⟫ = 1 / 2 := by rw [inner_of_dist hva hvp, hap]; norm_num
  have hBB : ⟪b - v, b - v⟫ = 1 := by rw [inner_of_dist hvb hvb]; simp
  have hPP : ⟪p - v, p - v⟫ = 1 := by rw [inner_of_dist hvp hvp]; simp
  have hBA : ⟪b - v, a - v⟫ = 1 / 2 := by rw [real_inner_comm]; exact hAB
  have hPA : ⟪p - v, a - v⟫ = 1 / 2 := by rw [real_inner_comm]; exact hAP
  have hBP : ⟪b - v, p - v⟫ = 1 - dist b p ^ 2 / 2 := inner_of_dist hvb hvp
  have eb : b - m = (b - v) - (1 / 2 : ℝ) • (a - v) := by rw [← hmv]; abel
  have ep : p - m = (p - v) - (1 / 2 : ℝ) • (a - v) := by rw [← hmv]; abel
  clear_value m
  have nb : ‖b - m‖ ^ 2 = 3 / 4 := by
    rw [← real_inner_self_eq_norm_sq, eb]; generalize a - v = A at *; generalize b - v = B at *
    simp only [inner_sub_left, inner_sub_right, inner_smul_right, real_inner_smul_left, haa, hAB, hBA, hBB]; norm_num
  have np : ‖p - m‖ ^ 2 = 3 / 4 := by
    rw [← real_inner_self_eq_norm_sq, ep]; generalize a - v = A at *; generalize p - v = P at *
    simp only [inner_sub_left, inner_sub_right, inner_smul_right, real_inner_smul_left, haa, hAP, hPA, hPP]; norm_num
  have ip : ⟪b - m, p - m⟫ = 3 / 4 - dist b p ^ 2 / 2 := by
    rw [eb, ep]; generalize a - v = A at *; generalize b - v = B at *; generalize p - v = P at *
    simp only [inner_sub_left, inner_sub_right, inner_smul_right, real_inner_smul_left, haa, hAP, hBA, hBP]
    ring
  have nn : ‖b - m‖ * ‖p - m‖ = 3 / 4 := by
    have : ‖b - m‖ = ‖p - m‖ := (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).1 (nb.trans np.symm)
    rw [this, ← sq, np]
  have hang : EuclideanGeometry.angle b m p = Real.arccos (1 - 2 / 3 * dist b p ^ 2) := by
    unfold EuclideanGeometry.angle InnerProductGeometry.angle
    rw [vsub_eq_sub, vsub_eq_sub, ip, nn]; congr 1; ring
  have d0 : 0 ≤ dist b p := dist_nonneg
  have dle : 2 / 3 * dist b p ^ 2 ≤ 2 := by
    have := abs_real_inner_le_norm (b - m) (p - m)
    rw [ip, nn] at this; linarith [(abs_le.1 this).1]
  rw [hang, Real.strictAntiOn_arccos.lt_iff_gt ⟨by linarith, by nlinarith⟩ ⟨by norm_num, by norm_num⟩]
  constructor <;> intro h <;> nlinarith

theorem UnitEdges.dist_eq {F : List (ℕ × ℕ × ℕ)} {f : ℕ → E3} (h : UnitEdges F f) {t} (ht : t ∈ F) {x y : ℕ}
    (hx : x ∈ verts t) (hy : y ∈ verts t) (hxy : x ≠ y) : dist (f x) (f y) = 1 := by
  obtain ⟨h1, h2, h3⟩ := h t ht
  simp only [verts, Finset.mem_insert, Finset.mem_singleton] at hx hy
  rcases hx with rfl | rfl | rfl <;> rcases hy with rfl | rfl | rfl <;>
    first | exact absurd rfl hxy | assumption | rwa [dist_comm]

/-- The far corner of a tightly hinged triangle is off the plane of its neighbour. -/
theorem NoCrossing.off_plane {F : List (ℕ × ℕ × ℕ)} {f : ℕ → E3} (hU : UnitEdges F f) (hN : NoCrossing F f)
    {s t : ℕ × ℕ × ℕ} (hs : s ∈ F) (ht : t ∈ F) {v a b p : ℕ}
    (vs : verts s = {v, a, p}) (vt : verts t = {v, a, b}) (distinct : [v, a, b, p].Nodup)
    (tight : dist (f b) (f p) < 1)
    {n : E3} (hn : n ≠ 0) (hna : ⟪n, f a - f v⟫ = 0) (hnb : ⟪n, f b - f v⟫ = 0) :
    ⟪n, f p - f v⟫ ≠ 0 := by
  intro h0
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, not_or, or_false, not_false_eq_true,
    List.nodup_nil, and_true] at distinct
  obtain ⟨⟨va, vb, vp⟩, ⟨ab, ap⟩, bp⟩ := distinct
  have ds := fun {x y} => hU.dist_eq hs (x := x) (y := y)
  have dt := fun {x y} => hU.dist_eq ht (x := x) (y := y)
  rw [vs] at ds; rw [vt] at dt
  have hva : dist (f v) (f a) = 1 := ds (by simp) (by simp) va
  have hvb : dist (f v) (f b) = 1 := dt (by simp) (by simp) vb
  have hab : dist (f a) (f b) = 1 := dt (by simp) (by simp) ab
  have hvp : dist (f v) (f p) = 1 := ds (by simp) (by simp) vp
  have hap : dist (f a) (f p) = 1 := ds (by simp) (by simp) ap
  have nrm : ∀ {x : E3}, dist (f v) x = 1 → ‖x - f v‖ = 1 := fun {x} h => by rw [← dist_eq_norm, dist_comm, h]
  obtain ⟨y, h, ep, hy, hy2, hh⟩ := corner_coords (nrm hva) (nrm hvb)
    (by rw [inner_of_dist hva hvb, hab]; norm_num) hna hnb hn (nrm hvp)
    (by rw [inner_of_dist hva hvp, hap]; norm_num)
    (by rw [inner_of_dist hvb hvp]; nlinarith [dist_nonneg (x := f b) (y := f p)])
  have hN0 : ‖n‖ ^ 2 ≠ 0 := by positivity
  have hh0 : h = 0 := (mul_eq_zero.1 (hh.symm.trans h0)).resolve_right hN0
  subst hh0
  have y1 : y = 1 := by nlinarith
  have pb : f p = f b := by
    rw [y1] at ep; simpa using ep
  -- the two triangles coincide, but may only share the edge `v a`
  have hb : f b ∈ tri f s ∩ tri f t :=
    ⟨subset_convexHull _ _ ⟨p, by simp [vs], pb⟩, subset_convexHull _ _ ⟨b, by simp [vt], rfl⟩⟩
  have hst : verts s ∩ verts t = {v, a} := by
    rw [vs, vt]; ext x; simp only [Finset.mem_inter, Finset.mem_insert, Finset.mem_singleton]
    constructor
    · rintro ⟨rfl | rfl | rfl, h | h | h⟩ <;> simp_all
    · rintro (rfl | rfl) <;> simp
  rw [hN s hs t ht, hst] at hb
  have hseg : f b ∈ segment ℝ (f v) (f a) := by
    rw [← convexHull_pair]; simpa [Set.image_pair] using hb
  obtain ⟨c, d, _, _, hcd, he⟩ := hseg
  have h1 := dist_add_dist_of_mem_segment (show f b ∈ segment ℝ (f v) (f a) from ⟨c, d, ‹_›, ‹_›, hcd, he⟩)
  rw [hvb, dist_comm (f b), hab, hva] at h1
  norm_num at h1

/-- **In an embedding two tight neighbouring folds form a Z.** `s, t, u` are the faces `v a p`, `v a b`, `v b q`.
If both hinges of `t` are tighter than `arccos (1/3)` (see `hinge_lt_iff`), then `p` and `q` are strictly
on opposite sides of its plane, whose normal is `n`. -/
theorem NoCrossing.z_fold {F : List (ℕ × ℕ × ℕ)} {f : ℕ → E3} (hU : UnitEdges F f) (hN : NoCrossing F f)
    {s t u : ℕ × ℕ × ℕ} (hs : s ∈ F) (ht : t ∈ F) (hu : u ∈ F) {v a b p q : ℕ}
    (vs : verts s = {v, a, p}) (vt : verts t = {v, a, b}) (vu : verts u = {v, b, q})
    (distinct : [v, a, b, p, q].Nodup)
    (tight₁ : dist (f b) (f p) < 1) (tight₂ : dist (f a) (f q) < 1)
    {n : E3} (hn : n ≠ 0) (hna : ⟪n, f a - f v⟫ = 0) (hnb : ⟪n, f b - f v⟫ = 0) :
    ⟪n, f p - f v⟫ * ⟪n, f q - f v⟫ < 0 := by
  have dd := distinct
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, not_or, or_false, not_false_eq_true,
    List.nodup_nil, and_true] at dd
  obtain ⟨⟨va, vb, vp, vq⟩, ⟨ab, ap, aq⟩, ⟨bp, bq⟩, pq⟩ := dd
  have p0 := hN.off_plane hU hs ht vs vt (by simp [*]) tight₁ hn hna hnb
  have q0 := hN.off_plane hU hu ht vu (by rw [vt, Finset.pair_comm]) (by simp [*, Ne.symm ab]) tight₂ hn hnb hna
  have ds := fun {x y} => hU.dist_eq hs (x := x) (y := y)
  have dt := fun {x y} => hU.dist_eq ht (x := x) (y := y)
  have du := fun {x y} => hU.dist_eq hu (x := x) (y := y)
  rw [vs] at ds; rw [vt] at dt; rw [vu] at du
  have hsu : verts s ∩ verts u = {v} := by
    rw [vs, vu]; ext x; simp only [Finset.mem_inter, Finset.mem_insert, Finset.mem_singleton]
    constructor
    · rintro ⟨rfl | rfl | rfl, h | h | h⟩ <;> simp_all
    · rintro rfl; simp
  have key : ∀ m : E3, ⟪m, f a - f v⟫ = 0 → ⟪m, f b - f v⟫ = 0 → 0 < ⟪m, f p - f v⟫ → ¬ 0 < ⟪m, f q - f v⟫ := by
    intro m h1 h2 h3 h4
    obtain ⟨x, hx, hxs, hxu⟩ := exists_common_point (ds (by simp) (by simp) va) (dt (by simp) (by simp) vb)
      (dt (by simp) (by simp) ab) (ds (by simp) (by simp) vp) (ds (by simp) (by simp) ap)
      (du (by simp) (by simp) vq) (du (by simp) (by simp) bq) tight₁ tight₂ h1 h2 h3 h4
    have : x ∈ tri f s ∩ tri f u := by
      unfold tri; rw [vs, vu]; simpa [Set.image_insert_eq] using ⟨hxs, hxu⟩
    rw [hN s hs u hu, hsu] at this
    exact hx (by simpa using this)
  have k1 := key n hna hnb
  have k2 := key (-n) (by simp only [inner_neg_left, hna, neg_zero]) (by simp only [inner_neg_left, hnb, neg_zero])
  simp only [inner_neg_left, neg_pos] at k2
  rcases lt_or_gt_of_ne p0 with h | h
  · exact mul_neg_of_neg_of_pos h (lt_of_le_of_ne (not_lt.1 (k2 h)) q0.symm)
  · exact mul_neg_of_pos_of_neg h (lt_of_le_of_ne (not_lt.1 (k1 h)) q0)

/-- `NoCrossing.z_fold` stated with the hinge angles themselves. -/
theorem NoCrossing.z_fold_of_angle {F : List (ℕ × ℕ × ℕ)} {f : ℕ → E3} (hU : UnitEdges F f) (hN : NoCrossing F f)
    {s t u : ℕ × ℕ × ℕ} (hs : s ∈ F) (ht : t ∈ F) (hu : u ∈ F) {v a b p q : ℕ}
    (vs : verts s = {v, a, p}) (vt : verts t = {v, a, b}) (vu : verts u = {v, b, q})
    (distinct : [v, a, b, p, q].Nodup)
    (tight₁ : EuclideanGeometry.angle (f b) (midpoint ℝ (f v) (f a)) (f p) < Real.arccos (1 / 3))
    (tight₂ : EuclideanGeometry.angle (f a) (midpoint ℝ (f v) (f b)) (f q) < Real.arccos (1 / 3))
    {n : E3} (hn : n ≠ 0) (hna : ⟪n, f a - f v⟫ = 0) (hnb : ⟪n, f b - f v⟫ = 0) :
    ⟪n, f p - f v⟫ * ⟪n, f q - f v⟫ < 0 := by
  have dd := distinct
  simp only [List.nodup_cons, List.mem_cons, List.not_mem_nil, not_or, or_false, not_false_eq_true,
    List.nodup_nil, and_true] at dd
  obtain ⟨⟨va, vb, vp, vq⟩, ⟨ab, ap, aq⟩, ⟨bp, bq⟩, pq⟩ := dd
  have ds := fun {x y} => hU.dist_eq hs (x := x) (y := y)
  have dt := fun {x y} => hU.dist_eq ht (x := x) (y := y)
  have du := fun {x y} => hU.dist_eq hu (x := x) (y := y)
  rw [vs] at ds; rw [vt] at dt; rw [vu] at du
  exact hN.z_fold hU hs ht hu vs vt vu distinct
    ((hinge_lt_iff (dt (by simp) (by simp) va) (dt (by simp) (by simp) vb) (dt (by simp) (by simp) ab)
      (ds (by simp) (by simp) vp) (ds (by simp) (by simp) ap)).1 tight₁)
    ((hinge_lt_iff (dt (by simp) (by simp) vb) (dt (by simp) (by simp) va) (dt (by simp) (by simp) (Ne.symm ab))
      (du (by simp) (by simp) vq) (du (by simp) (by simp) bq)).1 tight₂)
    hn hna hnb

end Hyp237
