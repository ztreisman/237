"""Combinatorial {3,7} disks, centred on a vertex or on a triangle."""
import numpy as np


class Disk:
    """faces: consistently oriented triples; bdry: outer cycle; ring[v]: ring index.
    parent_faces[r] = number of faces in the disk of rings 0..r (faces are listed ring by ring)."""

    def __init__(self, r, center="vertex"):
        if center == "vertex":
            self.ring = [0] + [1] * 7
            self.faces = [(0, 1 + i, 1 + (i + 1) % 7) for i in range(7)]
            bdry, deg, k = list(range(1, 8)), [3] * 7, 1
            if r < 1:
                raise ValueError("vertex-centred disks start at r=1")
        elif center == "face":
            self.ring, self.faces = [0] * 3, [(0, 1, 2)]
            bdry, deg, k = [0, 1, 2], [2] * 3, 0
        else:
            raise ValueError(center)
        self.fans = {}          # v -> new neighbours in cyclic order (towards next .. towards prev)
        self.cycles = {k: list(bdry)}
        while k < r:
            k += 1
            n, nv = len(bdry), len(self.ring)
            new, ndeg, shared, excl = [], [], [], []
            for i in range(n):  # order: exclusives of v_i, then the vertex shared by v_i, v_{i+1}
                e = list(range(nv, nv + 5 - deg[i])); nv += len(e)
                excl.append(e); shared.append(nv); nv += 1
                new += e + [shared[-1]]; ndeg += [3] * len(e) + [4]
            for i in range(n):
                v, w = bdry[i], bdry[(i + 1) % n]
                fan = [shared[i - 1]] + excl[i] + [shared[i]]
                self.fans[v] = fan
                self.faces += [(v, a, b) for a, b in zip(fan, fan[1:])] + [(v, shared[i], w)]
            self.ring += [k] * (nv - len(self.ring))
            bdry, deg = new, ndeg
            self.cycles[k] = list(bdry)
        self.r, self.bdry, self.n = r, bdry, len(self.ring)
        self.F = np.array(self.faces)
        e = np.sort(np.vstack([self.F[:, [0, 1]], self.F[:, [1, 2]], self.F[:, [2, 0]]]), axis=1)
        self.E, cnt = np.unique(e, axis=0, return_counts=True)
        assert cnt.max() <= 2 and self.n - len(self.E) + len(self.F) == 1
        d = np.bincount(self.E.ravel(), minlength=self.n)
        assert all(d[v] == 7 for v in range(self.n) if self.ring[v] < r)


if __name__ == "__main__":
    for c in ("vertex", "face"):
        for r in range(1, 7):
            D = Disk(r, c)
            print(c, r, "V", D.n, "E", len(D.E), "F", len(D.F), "ring", len(D.bdry))
