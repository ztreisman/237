import Hyp237.Disk

/-!
# The embedding question

Faces are closed unit equilateral triangles in `ℝ³`; two of them may meet only in the
convex hull of the vertices they share.
-/

namespace Hyp237

abbrev E3 := EuclideanSpace ℝ (Fin 3)

def verts (t : ℕ × ℕ × ℕ) : Finset ℕ := {t.1, t.2.1, t.2.2}

/-- Every edge has length one; faces may cross. -/
def UnitEdges (F : List (ℕ × ℕ × ℕ)) (f : ℕ → E3) : Prop :=
  ∀ t ∈ F, dist (f t.1) (f t.2.1) = 1 ∧ dist (f t.2.1) (f t.2.2) = 1 ∧ dist (f t.2.2) (f t.1) = 1

/-- The solid triangle spanned by a face. -/
def tri (f : ℕ → E3) (t : ℕ × ℕ × ℕ) : Set E3 := convexHull ℝ (f '' (verts t : Set ℕ))

/-- Distinct faces meet exactly in their common vertex or edge (or not at all). -/
def NoCrossing (F : List (ℕ × ℕ × ℕ)) (f : ℕ → E3) : Prop :=
  ∀ s ∈ F, ∀ t ∈ F, tri f s ∩ tri f t = convexHull ℝ (f '' ((verts s ∩ verts t : Finset ℕ) : Set ℕ))

/-- Rings `0..r+1` embed in `ℝ³` with unit equilateral faces. -/
def Embeds (r : ℕ) : Prop := ∃ f, UnitEdges (disk r).faces f ∧ NoCrossing (disk r).faces f

/-- Rings `0..r+1` have a unit-edge realization, crossings allowed. -/
def Realizes (r : ℕ) : Prop := ∃ f, UnitEdges (disk r).faces f

theorem Embeds.realizes {r : ℕ} : Embeds r → Realizes r := fun ⟨f, h, _⟩ => ⟨f, h⟩

/-- Embeddability is monotone in depth, so "the maximal depth" makes sense. -/
theorem Embeds.mono {r s : ℕ} (h : r ≤ s) : Embeds s → Embeds r := fun ⟨f, hu, hn⟩ =>
  ⟨f, fun t ht => hu t (faces_mono h ht),
    fun a ha b hb => hn a (faces_mono h ha) b (faces_mono h hb)⟩

/-- The original conjecture, in ring numbering `0..5`: five rings embed and six do not.
**The second half is false**: `experiments/certify.py` verifies an embedding of six rings
(`experiments/data/vertex_r6.npy`), i.e. `Embeds 5`. That computation is not formalized here;
`Hyp237.FCC` proves `Embeds 3`. -/
def DepthFiveConjecture : Prop := Embeds 4 ∧ ¬ Embeds 5

/-- The remaining question: is the depth finite at all? -/
def FiniteDepth : Prop := ∃ r, ¬ Embeds r

/-! ### Separation certificates -/

/-- If an affine functional is `≥ 0` on the vertices of `s`, `≤ 0` on those of `t`, and on `s`
vanishes only at common vertices, then the two triangles meet only in their common hull. -/
theorem tri_inter_of_sep (f : ℕ → E3) (s t : ℕ × ℕ × ℕ) (l : E3 →ₗ[ℝ] ℝ) (c : ℝ)
    (hs : ∀ v ∈ verts s, v ∈ verts t ∨ c < l (f v)) (hs' : ∀ v ∈ verts s, c ≤ l (f v))
    (ht : ∀ v ∈ verts t, l (f v) ≤ c) :
    tri f s ∩ tri f t = convexHull ℝ (f '' ((verts s ∩ verts t : Finset ℕ) : Set ℕ)) := by
  classical
  apply Set.Subset.antisymm
  · rintro x ⟨hx, hy⟩
    have hle : l x ≤ c := by
      have : convexHull ℝ (f '' (verts t : Set ℕ)) ⊆ {y | l y ≤ c} := by
        refine convexHull_min ?_ (convex_halfSpace_le l.isLinear c)
        rintro _ ⟨v, hv, rfl⟩; exact ht v (by simpa using hv)
      exact this hy
    unfold tri at hx
    rw [← Finset.coe_image, Finset.convexHull_eq] at hx
    obtain ⟨w, hw0, hw1, rfl⟩ := hx
    have hlx : l (Finset.centerMass ((verts s).image f) w id)
        = ∑ y ∈ (verts s).image f, w y * l y := by
      rw [Finset.centerMass_eq_of_sum_1 _ _ hw1]; simp
    have hz : ∀ y ∈ (verts s).image f, w y * (l y - c) = 0 := by
      have hnn : ∀ y ∈ (verts s).image f, 0 ≤ w y * (l y - c) := by
        intro y hy; obtain ⟨v, hv, rfl⟩ := Finset.mem_image.1 hy
        exact mul_nonneg (hw0 _ hy) (sub_nonneg.2 (hs' v hv))
      refine (Finset.sum_eq_zero_iff_of_nonneg hnn).1 (le_antisymm ?_ (Finset.sum_nonneg hnn))
      have : ∑ y ∈ (verts s).image f, w y * (l y - c)
          = ∑ y ∈ (verts s).image f, w y * l y - c := by
        simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hw1, one_mul]
      rw [this, ← hlx]; linarith
    rw [← Finset.centerMass_filter_ne_zero]
    refine Finset.centerMass_mem_convexHull _ (fun y hy => hw0 y (Finset.mem_filter.1 hy).1) ?_ ?_
    · rw [Finset.sum_filter_ne_zero, hw1]; exact one_pos
    · intro y hy
      obtain ⟨hy, hwy⟩ := Finset.mem_filter.1 hy
      have hly : l y = c := by
        have := (mul_eq_zero.1 (hz y hy)).resolve_left hwy; linarith
      obtain ⟨v, hv, rfl⟩ := Finset.mem_image.1 hy
      refine ⟨v, ?_, rfl⟩
      have hvt : v ∈ verts t := (hs v hv).resolve_right (by rw [hly]; exact lt_irrefl c)
      exact Finset.mem_coe.2 (Finset.mem_inter.2 ⟨hv, hvt⟩)
  · exact Set.subset_inter
      (convexHull_mono (Set.image_mono (by simp)))
      (convexHull_mono (Set.image_mono (by simp)))

end Hyp237
