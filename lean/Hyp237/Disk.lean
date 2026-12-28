import Mathlib

/-!
# Combinatorial disks of the {3,7} tiling

`disk r` is the triangulated disk of rings `0..r+1` around a central vertex (so `disk 0` is
the seven triangles around one vertex). It is built ring by ring, so that `disk r` is literally
a prefix of `disk (r+1)`.
-/

namespace Hyp237

/-- A boundary vertex: its label, and its degree in the disk built so far. -/
structure BV where
  id : ℕ
  deg : ℕ
deriving DecidableEq, Repr

/-- A disk under construction: number of vertices, oriented faces, boundary cycle. -/
structure Disk where
  nV : ℕ
  faces : List (ℕ × ℕ × ℕ)
  bdry : List BV
deriving DecidableEq, Repr

/-- New boundary vertices, starting from label `n`: every old vertex `v` contributes
`5 - deg v` exclusive children (degree 3) and then the child it shares with its successor
(degree 4). -/
def newBdry : ℕ → List BV → List BV
  | _, [] => []
  | n, v :: vs =>
    (List.range (5 - v.deg)).map (fun i => ⟨n + i, 3⟩) ++
      ⟨n + (5 - v.deg), 4⟩ :: newBdry (n + (5 - v.deg) + 1) vs

/-- Faces of the new ring. `prev` is the child shared with the predecessor, `first` is the
first vertex of the old boundary, which closes the cycle. -/
def newFaces (first : ℕ) : ℕ → ℕ → List BV → List (ℕ × ℕ × ℕ)
  | _, _, [] => []
  | prev, n, v :: vs =>
    let k := 5 - v.deg
    let fan := prev :: (List.range (k + 1)).map (n + ·)
    let succ := (vs.head?.map BV.id).getD first
    (fan.zip fan.tail).map (fun p => (v.id, p.1, p.2)) ++
      (v.id, n + k, succ) :: newFaces first (n + k) (n + k + 1) vs

/-- Attach one ring. The last new label is the child shared by the last and first vertices. -/
def Disk.grow (D : Disk) : Disk :=
  let b := newBdry D.nV D.bdry
  { nV := D.nV + b.length
    faces := D.faces ++
      newFaces ((D.bdry.head?.map BV.id).getD 0) (D.nV + b.length - 1) D.nV D.bdry
    bdry := b }

def star : Disk where
  nV := 8
  faces := (List.range 7).map fun i => (0, 1 + i, 1 + (i + 1) % 7)
  bdry := (List.range 7).map fun i => ⟨1 + i, 3⟩

def disk : ℕ → Disk
  | 0 => star
  | r + 1 => (disk r).grow

theorem faces_subset_succ (r : ℕ) : (disk r).faces ⊆ (disk (r + 1)).faces := by
  intro t ht
  simp only [disk, Disk.grow]
  exact List.mem_append_left _ ht

theorem faces_mono {r s : ℕ} (h : r ≤ s) : (disk r).faces ⊆ (disk s).faces := by
  induction h with
  | refl => exact fun _ h => h
  | step _ ih => exact fun _ h => faces_subset_succ _ (ih h)

/-! ### Sanity checks of the construction -/

/-- Number of faces at a vertex. -/
def Disk.faceDeg (D : Disk) (v : ℕ) : ℕ :=
  D.faces.countP fun t => t.1 == v || t.2.1 == v || t.2.2 == v

/-- Oriented edges of the faces. -/
def Disk.darts (D : Disk) : List (ℕ × ℕ) :=
  D.faces.flatMap fun t => [(t.1, t.2.1), (t.2.1, t.2.2), (t.2.2, t.1)]

/-- In the ring-3 disk all interior vertices have seven faces, and no oriented edge repeats. -/
theorem disk2_interior : ∀ v < (disk 1).nV, (disk 2).faceDeg v = 7 := by decide +kernel
theorem disk2_darts : (disk 2).darts.Nodup := by decide +kernel

/-! ### Ring sizes -/

/-- `ringSize r` is the number of vertices of ring `r+1`. -/
def ringSize (r : ℕ) : ℕ := (disk r).bdry.length
/-- Boundary vertices with one parent (type B). -/
def nB (r : ℕ) : ℕ := (disk r).bdry.countP (·.deg == 3)
/-- Boundary vertices with two parents (type A). -/
def nA (r : ℕ) : ℕ := (disk r).bdry.countP (·.deg == 4)

theorem newBdry_deg (n : ℕ) (l : List BV) : ∀ v ∈ newBdry n l, v.deg = 3 ∨ v.deg = 4 := by
  induction l generalizing n with
  | nil => simp [newBdry]
  | cons v vs ih =>
    intro w hw
    simp only [newBdry, List.mem_append, List.mem_map, List.mem_cons] at hw
    rcases hw with ⟨_, _, rfl⟩ | rfl | hw
    · exact Or.inl rfl
    · exact Or.inr rfl
    · exact ih _ w hw

theorem disk_deg (r : ℕ) : ∀ v ∈ (disk r).bdry, v.deg = 3 ∨ v.deg = 4 := by
  cases r with
  | zero => decide
  | succ r => exact newBdry_deg _ _

theorem newBdry_countA (n : ℕ) (l : List BV) :
    (newBdry n l).countP (·.deg == 4) = l.length := by
  induction l generalizing n with
  | nil => simp [newBdry]
  | cons v vs ih =>
    simp [newBdry, List.countP_append, ih, List.countP_map,
      Function.comp_def]

theorem newBdry_countB (n : ℕ) (l : List BV) (h : ∀ v ∈ l, v.deg = 3 ∨ v.deg = 4) :
    (newBdry n l).countP (·.deg == 3) = l.length + l.countP (·.deg == 3) := by
  induction l generalizing n with
  | nil => simp [newBdry]
  | cons v vs ih =>
    have hv := h v (by simp)
    have := ih (n + (5 - v.deg) + 1) fun w hw => h w (by simp [hw])
    rcases hv with hv | hv <;> rw [hv] at this <;>
      simp [newBdry, List.countP_append, List.countP_map, Function.comp_def, hv] <;>
      simp at this <;> omega

theorem count_add (l : List BV) (h : ∀ v ∈ l, v.deg = 3 ∨ v.deg = 4) :
    l.length = l.countP (·.deg == 4) + l.countP (·.deg == 3) := by
  induction l with
  | nil => simp
  | cons v vs ih =>
    have := ih fun w hw => h w (by simp [hw])
    rcases h v (by simp) with hv | hv <;> simp [hv] <;> omega

theorem ringSize_eq (r : ℕ) : ringSize r = nA r + nB r := count_add _ (disk_deg r)
theorem nA_succ (r : ℕ) : nA (r + 1) = ringSize r := newBdry_countA _ _
theorem nB_succ (r : ℕ) : nB (r + 1) = ringSize r + nB r := newBdry_countB _ _ (disk_deg r)

/-- The ring recurrence `N_{r+2} = 3 N_{r+1} - N_r`. -/
theorem ringSize_rec (r : ℕ) : ringSize (r + 2) + ringSize r = 3 * ringSize (r + 1) := by
  have h1 := ringSize_eq (r + 1); have h2 := ringSize_eq (r + 2)
  have a1 := nA_succ r; have a2 : nA (r + 2) = _ := nA_succ (r + 1)
  have b1 := nB_succ r; have b2 : nB (r + 2) = _ := nB_succ (r + 1)
  omega

theorem nV_succ (r : ℕ) : (disk (r + 1)).nV = (disk r).nV + ringSize (r + 1) := rfl

/-- Discrete Gauss–Bonnet: the number of type-B boundary vertices is six more than the
number of interior vertices. -/
theorem gauss_bonnet (r : ℕ) : nB r + ringSize r = 6 + (disk r).nV := by
  induction r with
  | zero => decide
  | succ r ih =>
    have := nV_succ r; have := nB_succ r
    omega

example : (List.range 6).map ringSize = [7, 21, 56, 147, 385, 1008] := by decide +kernel

end Hyp237
