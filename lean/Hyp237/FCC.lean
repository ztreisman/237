import Hyp237.Embedding
import Hyp237.FCCData

/-!
# Rings 0..4 embed

`fccPts` places the vertices of `disk 3` at points of the face-centred cubic lattice. For every
ordered pair of faces the kernel finds an integer direction separating them as required by
`tri_inter_of_sep`.
-/

namespace Hyp237

set_option maxRecDepth 100000

abbrev Z3 := ℤ × ℤ × ℤ
def dotZ (n p : Z3) : ℤ := n.1 * p.1 + n.2.1 * p.2.1 + n.2.2 * p.2.2

def pos (v : ℕ) : Z3 := fccPts.getD v (0, 0, 0)

/-- `v` is a vertex of `t`. -/
def isV (v : ℕ) (t : ℕ × ℕ × ℕ) : Bool := Nat.beq v t.1 || Nat.beq v t.2.1 || Nat.beq v t.2.2

/-- Value `x` at vertex `v` is at least `m`, strictly unless `v` is a vertex of `t`. -/
def okV (m : ℕ) (t : ℕ × ℕ × ℕ) (v x : ℕ) : Bool := Nat.blt m x || (Nat.beq x m && isV v t)

/-- Some direction separates `s` from `t`. -/
def chk (s t : ℕ × ℕ × ℕ) : List (ℕ × ℕ × ℕ × ℕ) → List (ℕ × ℕ × ℕ × ℕ) → Bool
  | a :: as, b :: bs =>
    (okV b.2.2.2 t s.1 a.1 && okV b.2.2.2 t s.2.1 a.2.1 && okV b.2.2.2 t s.2.2 a.2.2.1) ||
      chk s t as bs
  | _, _ => false

/-- The table rows are the values they claim to be. -/
def rowsOK (p q r : Z3) : List Z3 → List (ℕ × ℕ × ℕ × ℕ) → Bool
  | n :: ns, a :: as =>
    decide ((a.1 : ℤ) = 100 + dotZ n p ∧ (a.2.1 : ℤ) = 100 + dotZ n q ∧
      (a.2.2.1 : ℤ) = 100 + dotZ n r ∧ a.1 ≤ a.2.2.2 ∧ a.2.1 ≤ a.2.2.2 ∧ a.2.2.1 ≤ a.2.2.2) &&
      rowsOK p q r ns as
  | [], [] => true
  | _, _ => false

def dsq (p q : Z3) : ℤ := (p.1 - q.1) ^ 2 + (p.2.1 - q.2.1) ^ 2 + (p.2.2 - q.2.2) ^ 2

def TFace.ok (s : TFace) : Bool :=
  decide (s.p = pos s.ids.1 ∧ s.q = pos s.ids.2.1 ∧ s.r = pos s.ids.2.2 ∧
    dsq s.p s.q = 2 ∧ dsq s.q s.r = 2 ∧ dsq s.r s.p = 2) && rowsOK s.p s.q s.r dirs s.rows

theorem fccTab_ids : fccTab.map TFace.ids = (disk 3).faces := by decide +kernel
theorem fccTab_ok : fccTab.all TFace.ok = true := by decide +kernel
/-- Every face of `S` is separated from every face of the disk. -/
def sepAll (S : List TFace) : Bool :=
  S.all fun s => fccTab.all fun t => chk s.ids t.ids s.rows t.rows

theorem fcc_sep0 : sepAll fccTab0 = true := by decide +kernel
theorem fcc_sep1 : sepAll fccTab1 = true := by decide +kernel
theorem fcc_sep2 : sepAll fccTab2 = true := by decide +kernel
theorem fcc_sep3 : sepAll fccTab3 = true := by decide +kernel
theorem fcc_sep4 : sepAll fccTab4 = true := by decide +kernel
theorem fcc_sep5 : sepAll fccTab5 = true := by decide +kernel
theorem fcc_sep6 : sepAll fccTab6 = true := by decide +kernel

theorem sepAll_append (a b : List TFace) : sepAll (a ++ b) = (sepAll a && sepAll b) :=
  List.all_append

theorem fcc_sep : sepAll fccTab = true := by
  rw [show sepAll fccTab = sepAll (fccTab0 ++ (fccTab1 ++ (fccTab2 ++ (fccTab3 ++ (fccTab4 ++
    (fccTab5 ++ fccTab6)))))) from rfl]
  rw [sepAll_append, sepAll_append, sepAll_append, sepAll_append, sepAll_append, sepAll_append,
    fcc_sep0, fcc_sep1, fcc_sep2, fcc_sep3, fcc_sep4, fcc_sep5, fcc_sep6]
  rfl

/-- The realization in `ℝ³`, rescaled to unit edges. -/
noncomputable def fccMap (v : ℕ) : E3 :=
  !₂[((pos v).1 : ℝ) / √2, ((pos v).2.1 : ℝ) / √2, ((pos v).2.2 : ℝ) / √2]

theorem fccMap_dist {u v : ℕ} (h : dsq (pos u) (pos v) = 2) : dist (fccMap u) (fccMap v) = 1 := by
  have h' : (((pos u).1 : ℝ) - (pos v).1) ^ 2 + (((pos u).2.1 : ℝ) - (pos v).2.1) ^ 2
      + (((pos u).2.2 : ℝ) - (pos v).2.2) ^ 2 = 2 := by exact_mod_cast h
  have e : ∀ a b : ℝ, (a / √2 - b / √2) ^ 2 = (a - b) ^ 2 / 2 := fun a b => by
    rw [← sub_div, div_pow, Real.sq_sqrt (by norm_num)]
  rw [EuclideanSpace.dist_eq, Real.sqrt_eq_one, Fin.sum_univ_three]
  simp only [Real.dist_eq, sq_abs, fccMap, PiLp.toLp_apply, Matrix.cons_val_zero,
    Matrix.cons_val_one, Matrix.cons_val, e]
  linarith

/-- The functional `x ↦ √2 ⟨n, x⟩`, which takes the value `dotZ n (pos v)` at vertex `v`. -/
noncomputable def functional (n : Z3) : E3 →ₗ[ℝ] ℝ where
  toFun x := √2 * (n.1 * x 0 + n.2.1 * x 1 + n.2.2 * x 2)
  map_add' x y := by simp; ring
  map_smul' a x := by simp; ring

theorem functional_apply (n : Z3) (v : ℕ) : functional n (fccMap v) = dotZ n (pos v) := by
  have h : √2 ≠ 0 := by positivity
  simp only [functional, fccMap, dotZ, LinearMap.coe_mk, AddHom.coe_mk]
  simp
  field_simp

theorem isV_iff {v : ℕ} {t : ℕ × ℕ × ℕ} : isV v t = true ↔ v ∈ verts t := by
  simp [isV, verts, or_assoc]

theorem okV_spec {m x v : ℕ} {t : ℕ × ℕ × ℕ} (h : okV m t v x = true) :
    (v ∈ verts t ∨ m < x) ∧ m ≤ x := by
  simp only [okV, Bool.or_eq_true, Bool.and_eq_true, isV_iff, Nat.blt_eq, Nat.beq_eq] at h
  rcases h with h | ⟨h, hv⟩
  · exact ⟨Or.inr h, h.le⟩
  · exact ⟨Or.inl hv, h.ge⟩

theorem chk_spec {s t : ℕ × ℕ × ℕ} (ds : List Z3) (as bs : List (ℕ × ℕ × ℕ × ℕ))
    (ha : rowsOK (pos s.1) (pos s.2.1) (pos s.2.2) ds as = true)
    (hb : rowsOK (pos t.1) (pos t.2.1) (pos t.2.2) ds bs = true) (h : chk s t as bs = true) :
    ∃ (n : Z3) (c : ℤ), (∀ v ∈ verts s, (v ∈ verts t ∨ c < dotZ n (pos v)) ∧ c ≤ dotZ n (pos v)) ∧
      ∀ v ∈ verts t, dotZ n (pos v) ≤ c := by
  induction ds generalizing as bs with
  | nil => cases as <;> simp_all [rowsOK, chk]
  | cons n ds ih =>
    match as, bs, ha, hb, h with
    | a :: as, b :: bs, ha, hb, h =>
      simp only [rowsOK, Bool.and_eq_true, decide_eq_true_eq] at ha hb
      simp only [chk, Bool.or_eq_true, Bool.and_eq_true] at h
      rcases h with ⟨⟨h1, h2⟩, h3⟩ | h
      · have h1 := okV_spec h1; have h2 := okV_spec h2; have h3 := okV_spec h3
        obtain ⟨⟨a1, a2, a3, -⟩, -⟩ := ha
        obtain ⟨⟨b1, b2, b3, b4, b5, b6⟩, -⟩ := hb
        refine ⟨n, b.2.2.2 - 100, ?_, ?_⟩
        · intro v hv
          simp only [verts, Finset.mem_insert, Finset.mem_singleton] at hv
          rcases hv with rfl | rfl | rfl
          · exact ⟨h1.1.imp id fun _ => by omega, by omega⟩
          · exact ⟨h2.1.imp id fun _ => by omega, by omega⟩
          · exact ⟨h3.1.imp id fun _ => by omega, by omega⟩
        · intro v hv
          simp only [verts, Finset.mem_insert, Finset.mem_singleton] at hv
          rcases hv with rfl | rfl | rfl <;> omega
      · exact ih as bs ha.2 hb.2 h

theorem tab_spec {t : ℕ × ℕ × ℕ} (ht : t ∈ (disk 3).faces) : ∃ s ∈ fccTab, s.ids = t ∧
    (dsq (pos t.1) (pos t.2.1) = 2 ∧ dsq (pos t.2.1) (pos t.2.2) = 2 ∧
      dsq (pos t.2.2) (pos t.1) = 2) ∧
    rowsOK (pos t.1) (pos t.2.1) (pos t.2.2) dirs s.rows = true := by
  rw [← fccTab_ids] at ht
  obtain ⟨s, hs, rfl⟩ := List.mem_map.1 ht
  have h := List.all_eq_true.1 fccTab_ok s hs
  simp only [TFace.ok, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨hp, hq, hr, hd⟩, h⟩ := h
  rw [hp, hq, hr] at hd h
  exact ⟨s, hs, rfl, hd, h⟩

theorem fcc_noCrossing : NoCrossing (disk 3).faces fccMap := by
  intro s hs t ht
  obtain ⟨S, hS, rfl, -, rS⟩ := tab_spec hs
  obtain ⟨T, hT, rfl, -, rT⟩ := tab_spec ht
  obtain ⟨n, c, h1, h2⟩ := chk_spec dirs _ _ rS rT
    (List.all_eq_true.1 (List.all_eq_true.1 fcc_sep S hS) T hT)
  refine tri_inter_of_sep fccMap _ _ (functional n) c ?_ ?_ ?_ <;> intro v hv <;>
    rw [functional_apply]
  · exact (h1 v hv).1.imp id fun h => by exact_mod_cast h
  · exact_mod_cast (h1 v hv).2
  · exact_mod_cast h2 v hv

theorem fcc_unitEdges : UnitEdges (disk 3).faces fccMap := by
  intro t ht
  obtain ⟨-, -, -, h, -⟩ := tab_spec ht
  exact ⟨fccMap_dist h.1, fccMap_dist h.2.1, fccMap_dist h.2.2⟩

/-- **Four rings of the {3,7} tiling embed in `ℝ³` with unit equilateral faces.** -/
theorem embeds_ring4 : Embeds 3 := ⟨fccMap, fcc_unitEdges, fcc_noCrossing⟩

end Hyp237
