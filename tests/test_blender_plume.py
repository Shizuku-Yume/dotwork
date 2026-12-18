"""Synthetic geometry checks for the standalone ornament; no scene or body."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from blender_plume import plume


def ray_hits(tri, x, y):
    """Depth of intersections of a +Z ray with indexed triangles."""
    a, b, c = tri.transpose(1, 0, 2)
    e, g = b-a, c-a
    det = e[:, 0]*g[:, 1] - e[:, 1]*g[:, 0]
    valid = abs(det) > 1e-12
    a, e, g, det = a[valid], e[valid], g[valid], det[valid]
    dx, dy = x-a[:, 0], y-a[:, 1]
    u = (dx*g[:, 1] - dy*g[:, 0])/det
    v = (dy*e[:, 0] - dx*e[:, 1])/det
    inside = (u >= 0) & (v >= 0) & (u+v <= 1)
    return (a[:, 2]+u*e[:, 2]+v*g[:, 2])[inside]


class Ornament(unittest.TestCase):
    def test_geometry_and_profile_at_every_level(self):
        for petal in (False, True):
            counts = []
            for level in range(5):
                with self.subTest(level=level, petal=petal):
                    mesh = plume(level, petal=petal)
                    self.assertEqual(set(mesh), {'p', 'n', 'uv', 'f'})
                    p, n, uv, f = (mesh[k] for k in ('p', 'n', 'uv', 'f'))
                    self.assertEqual(p.shape, n.shape)
                    self.assertTrue(np.isfinite(p).all())
                    self.assertEqual(uv.shape, (len(p), 2))
                    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-6)
                    self.assertTrue(((uv >= 0) & (uv <= 1)).all())
                    self.assertEqual(f.shape[1], 3)
                    self.assertTrue(np.issubdtype(f.dtype, np.integer))
                    self.assertTrue(((f >= 0) & (f < len(p))).all())
                    counts.append(len(f))
                    a,b,c = p[f].transpose(1,0,2)
                    self.assertTrue((np.linalg.norm(np.cross(b-a, c-a), axis=1) > 1e-9).all())
                    a,b,c = uv[f].transpose(1,0,2)
                    d,e = b-a, c-a
                    self.assertTrue((abs(d[:,0]*e[:,1] - d[:,1]*e[:,0]) > 1e-9).all())
                    pos, ix = np.unique(p, axis=0, return_inverse=True)
                    self.assertLess(len(pos), len(np.unique(np.c_[p, uv], axis=0)))
                    # Closed thick envelope after geometrically welding the UV seams.
                    wf = ix.reshape(-1)[f]
                    edges = np.stack((wf, np.roll(wf,-1,axis=1)), axis=2).reshape(-1,2)
                    ordered, freq = np.unique(edges, axis=0, return_counts=True)
                    self.assertTrue((freq == 1).all())
                    np.testing.assert_array_equal(ordered, np.unique(edges[:, ::-1], axis=0))
                    self.assertGreater(np.linalg.det(p[f]).sum(), 0.)
                    np.testing.assert_array_equal(pos[pos[:,1] == 0], [[0.,0.,0.]])
                    self.assertAlmostEqual(p[:,1].max(), .12, places=6)
                    self.assertAlmostEqual(np.ptp(p[:,0]), .044, delta=.004)
                    # Compare physical depths and widths in a transverse section.
                    y = p[np.argmin(abs(p[:,1]-.06)), 1]
                    row = pos[pos[:,1] == y]
                    xs = np.unique(row[:,0])
                    mid, rim = row[row[:,0] == xs[len(xs)//2]], row[row[:,0] == xs[-1]]
                    if petal:
                        lip = row[np.argmax(row[:,2])]
                        self.assertGreater(lip[2]-mid[:,2].max(), .008)
                        self.assertLess(abs(lip[0]), xs[-1]-.0001)  # rolled in
                    else:
                        self.assertGreater(mid[:,2].max()-rim[:,2].max(), .003)
                        self.assertGreater(np.ptp(mid[:,2]), np.ptp(rim[:,2])*2)
            self.assertLessEqual(counts[0], 480)
            self.assertLessEqual(counts[-1], 80)
            self.assertTrue(all(a>b for a,b in zip(counts, counts[1:])))

    def test_three_independently_transformed_copies(self):
        for level in range(5):
            for petal in (False, True):
                mesh = plume(level, petal=petal)
                xyz = mesh['p'].copy()
                layers = []
                for j in (-1, 0, 1):
                    # Fan around each local root, then space the pieces in depth.
                    c, s = np.cos(j*.16), np.sin(j*.16)
                    r = np.array([[c,-s,0],[s,c,0],[0,0,1]])
                    tri = (xyz @ r.T + [0,0,.008*j])[mesh['f']]
                    depths = ray_hits(tri, .0011, .0613)
                    self.assertEqual(len(depths), 2)
                    self.assertGreater(np.ptp(depths), .0001)
                    if layers:
                        self.assertGreater(depths.min(), layers[-1][1])
                    # Rule out coplanar surface triangles across copies,
                    # not just coincidence of their pivots or silhouettes.
                    a,b,c = tri.transpose(1,0,2)
                    n = np.cross(b-a,c-a)
                    n /= np.linalg.norm(n, axis=1, keepdims=True)
                    for _,_,other,other_n in layers:
                        i,k = np.where(abs(n @ other_n.T) > 1-1e-12)
                        distance = abs(np.sum((other[k,0]-a[i])*n[i], axis=1))
                        intersects_box = ((tri[i].min(1) <= other[k].max(1)) &
                                          (other[k].min(1) <= tri[i].max(1))).all(1)
                        self.assertFalse(((distance < 1e-9) & intersects_box).any())
                    layers.append((depths.min(), depths.max(), tri, n))
                np.testing.assert_array_equal(mesh['p'], xyz)


if __name__ == '__main__':
    unittest.main()
