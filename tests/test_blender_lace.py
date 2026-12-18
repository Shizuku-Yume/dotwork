"""Geometric acceptance of the untextured lace, using synthetic rays only."""

from collections import Counter
import unittest

import numpy as np

from tools.blender_lace import lace


def z_hits(tri, x, y):
    """Orthographic ray along Z: return distinct surface depths at (x,y)."""
    a = tri[:, 0]
    b, c = tri[:, 1] - a, tri[:, 2] - a
    det = b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0]
    keep = np.abs(det) > 1e-13
    a, b, c, det = a[keep], b[keep], c[keep], det[keep]
    dx, dy = x - a[:, 0], y - a[:, 1]
    u = (dx * c[:, 1] - dy * c[:, 0]) / det
    v = (b[:, 0] * dy - b[:, 1] * dx) / det
    inside = (u >= -1e-8) & (v >= -1e-8) & (u + v <= 1 + 1e-8)
    return np.unique(np.round((a[:, 2] + u * b[:, 2] + v * c[:, 2])[inside], 8))


class LaceTest(unittest.TestCase):
    def test_mesh_contract_and_budget(self):
        counts = []
        for level in range(5):
            with self.subTest(level=level):
                mesh = lace(level)
                self.assertEqual(set(mesh), {'p', 'n', 'uv', 'f'})
                p, n, uv, f = (mesh[k] for k in ('p', 'n', 'uv', 'f'))
                self.assertEqual(p.shape, (len(p), 3))
                self.assertEqual(n.shape, p.shape)
                self.assertEqual(uv.shape, (len(p), 2))
                self.assertEqual(f.shape[1], 3)
                self.assertTrue(np.issubdtype(f.dtype, np.integer))
                self.assertTrue(0 <= f.min() and f.max() < len(p))
                for arr in (p, n, uv):
                    self.assertTrue(np.isfinite(arr).all())
                np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1., atol=2e-6)
                self.assertTrue(((uv >= 0) & (uv <= 1)).all())
                np.testing.assert_allclose(np.ptp(p, axis=0)[:2], [.18, .032], atol=1e-7)
                np.testing.assert_allclose(p.min(axis=0) + p.max(axis=0), 0., atol=1e-7)
                self.assertGreater(np.ptp(p, axis=0)[2], .001)
                a, b, c = p[f].transpose(1, 0, 2)
                normal = np.cross(b-a, c-a)
                self.assertGreater(np.linalg.norm(normal, axis=1).min(), 1e-9)
                self.assertTrue((np.sum(normal[:, None] * n[f], axis=2) > 0).all())
                ta, tb, tc = uv[f].transpose(1, 0, 2)
                e, h = tb-ta, tc-ta
                self.assertTrue((np.abs(e[:, 0]*h[:, 1] - e[:, 1]*h[:, 0]) > 1e-10).all())
                counts.append(len(f))
        self.assertLessEqual(counts[0], 1600)
        self.assertLessEqual(counts[-1], 300)
        self.assertTrue(all(lod > next_lod for lod, next_lod in zip(counts, counts[1:])))

    def test_one_closed_shell_with_five_handles_and_uv_seams(self):
        for level in range(5):
            with self.subTest(level=level):
                m = lace(level)
                points, weld = np.unique(m['p'], axis=0, return_inverse=True)
                faces = weld[m['f']]
                self.assertLess(len(points), len(m['p']))
                self.assertGreater(len(np.unique(np.c_[m['p'], m['uv']], axis=0)), len(points))
                edges = Counter((int(s), int(t)) for a,b,c in faces
                                for s,t in ((a,b), (b,c), (c,a)))
                for (s, t), count in edges.items():
                    self.assertEqual((count, edges[(t, s)]), (1, 1))
                neighbours = [[] for _ in points]
                for s, t in edges:
                    neighbours[s].append(t)
                seen, stack = {0}, [0]
                while stack:
                    for t in neighbours[stack.pop()]:
                        if t not in seen:
                            seen.add(t)
                            stack.append(t)
                self.assertEqual(len(seen), len(points))
                self.assertEqual(len(points) - len(edges)//2 + len(faces), 2 - 2*5)

    def test_holes_webs_and_scalloped_binding_with_actual_rays(self):
        for level in range(5):
            with self.subTest(level=level):
                m = lace(level)
                tri = m['p'][m['f']].astype('f8')
                for cx in (-.072, -.036, 0., .036, .072):
                    # A two-dimensional aperture, not one lucky sample or alpha.
                    for dx in (-.0038, .0003, .004):
                        for y in (-.003, .0004, .003):
                            self.assertEqual(len(z_hits(tri, cx + dx, y)), 0)
                    # Both surfaces of both hems and of the narrow joining web.
                    for dx, y in ((.0002, -.014), (.0002, .013), (.0167, .001)):
                        depths = z_hits(tri, cx + dx, y)
                        self.assertEqual(len(depths), 2)
                        self.assertLess(depths[0], -.00049)
                        self.assertGreater(depths[1], .00049)
                    # A ray just below the web passes outside; the same height
                    # halfway through a repeat hits the curved lower binding.
                    self.assertEqual(len(z_hits(tri, cx + .0167, -.014)), 0)

    def test_invalid_lod(self):
        for level in (-1, 5):
            with self.assertRaises(ValueError):
                lace(level)
        with self.assertRaises(TypeError):
            lace(.5)


if __name__ == '__main__':
    unittest.main()
