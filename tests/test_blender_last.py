"""Run from the repository root: python -m unittest discover -s tests -p test_blender_last.py"""
import unittest

import numpy as np

from tools.blender_last import last


def section(mesh, axis, at):
    """Intersect the actual triangles (rather than the construction curves) with a plane."""
    p, f = mesh['p'], mesh['f']
    a, b = p[f].reshape(-1, 3), p[f[:, [1, 2, 0]]].reshape(-1, 3)
    cross = (a[:, axis] < at) != (b[:, axis] < at)
    a, b = a[cross], b[cross]
    return a + (at-a[:, [axis]])/(b[:, [axis]]-a[:, [axis]])*(b-a)


class ClosedToeLast(unittest.TestCase):
    def test_five_lods_are_closed_oriented_and_seamed(self):
        previous = float('inf')
        for level in range(5):
            for toe in ('point', 'round', 'square'):
                with self.subTest(level=level, toe=toe):
                    mesh = last(level, toe=toe)
                    p, n, uv, f = (mesh[k] for k in ('p', 'n', 'uv', 'f'))
                    self.assertEqual(n.shape, p.shape)
                    self.assertEqual(uv.shape, (len(p), 2))
                    self.assertTrue(((uv >= 0) & (uv <= 1)).all())
                    self.assertEqual(f.shape[1], 3)
                    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-6)
                    a, b, c = p[f].transpose(1, 0, 2)
                    face_n = np.cross(b-a, c-a)
                    self.assertGreater(np.linalg.norm(face_n, axis=1).min(), 1e-10)
                    self.assertTrue((np.sum(face_n*n[f].mean(axis=1), axis=1) > 0).all())
                    self.assertGreater(np.sum(a * face_n)/6, 0)
                    unique, inverse = np.unique(p, axis=0, return_inverse=True)
                    self.assertGreater(len(np.unique(np.c_[p, uv], axis=0)), len(unique))
                    tri = inverse[f]
                    edges = np.vstack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
                    ordered, counts = np.unique(edges, axis=0, return_counts=True)
                    self.assertTrue((counts == 1).all())
                    np.testing.assert_array_equal(ordered, np.unique(edges[:, ::-1], axis=0))
                    self.assertEqual(len(unique) - len(ordered)//2 + len(f), 2)
                    self.assertAlmostEqual(float(np.ptp(p[:, 2])), .24, delta=.002)
                    self.assertAlmostEqual(float(p[:, 0].min()+p[:, 0].max()), 0, places=6)
            self.assertLess(len(f), previous)
            previous = len(f)

    def test_actual_toe_sections_and_seated_heel_keep_both_contacts(self):
        for level in range(5):
            widths = [np.ptp(section(last(level, toe=toe), 2, .113)[:, 0])
                      for toe in ('point', 'round', 'square')]
            self.assertGreater(min(np.diff(widths)), .015)
            for height in (0, .045, .09):
                mesh = last(level, heel=height)
                p, f = mesh['p'], mesh['f']
                self.assertEqual(p[:, 1].min(), 0)
                grounded = p[f][(p[f, 1] == 0).all(axis=1)].mean(axis=1)
                self.assertTrue((grounded[:, 2] < -.075).any())
                self.assertTrue((grounded[:, 2] > .045).any())
                seat = section(mesh, 2, -.09)
                self.assertAlmostEqual(float(seat[seat[:, 0] > .022, 1].min()), height, places=6)
                if height:
                    heel_widths = []
                    for y in (.03*height, .90*height):
                        cut = section(mesh, 1, y)
                        heel_widths.append(np.ptp(cut[cut[:, 2] < -.076, 0]))
                    self.assertGreater(heel_widths[1]-heel_widths[0], .008)


if __name__ == '__main__':
    unittest.main()
