"""blender -b --factory-startup --python-exit-code 1 --python tests/test_blender_pattern.py"""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

import numpy as np


def _synthetic_body(width=1.):
    # Different front/back radii, with a waist and nonconstant hip width.
    angles = np.linspace(0, 2*np.pi, 72, endpoint=False)
    y = np.array([.67, .73, .80, .865, .92, .97, 1.01, 1.05])
    x = width * np.array([.135, .138, .144, .155, .151, .131, .116, .122])
    z = np.array([.085, .091, .097, .109, .110, .092, .081, .087])
    offsets = .012 * np.cos(angles) ** 2
    p, faces = [], []
    for h, rx, rz in zip(y, x, z):
        p.extend(zip(rx*np.sin(angles), np.full(len(angles), h),
                     rz*np.cos(angles) + offsets))
    k = len(angles)
    for i in range(len(y)-1):
        for j in range(k):
            a, b = i*k+j, i*k+(j+1) % k
            faces.extend(((a, b, a+k), (b, b+k, a+k)))
    p = np.asarray(p, 'f')
    return dict(p=p, f=np.asarray(faces, 'i'), n=np.zeros_like(p),
                uv=np.zeros((len(p), 2), 'f'), j=np.zeros((len(p), 4), 'u1'),
                w=np.tile([1, 0, 0, 0], (len(p), 1)), palette=np.array(['Hip']))


@unittest.skipUnless(find_spec('bpy'), 'requires Blender Python')
class SkirtPattern(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
        from blender_pattern import skirt
        cls.skirt = staticmethod(skirt)

    def test_closed_lining_and_uv_seams_across_five_lods(self):
        body = _synthetic_body()
        budgets = ((9000, 13000), (6500, 9600), (4500, 6100),
                   (2300, 3000), (900, 1200))
        for style in ('accordion', 'pleated', 'ruffle'):
            for level, (max_v, max_t) in enumerate(budgets):
                with self.subTest(style=style, level=level):
                    mesh = self.skirt(body, level, style=style)
                    p, n, uv, f = (mesh[k] for k in ('p', 'n', 'uv', 'f'))
                    self.assertEqual(p.shape, n.shape)
                    self.assertEqual(uv.shape, (len(p), 2))
                    self.assertEqual(f.shape[1], 3)
                    self.assertLessEqual(len(p), max_v)
                    self.assertLessEqual(len(f), max_t)
                    self.assertTrue(all(np.isfinite(a).all() for a in (p, n, uv)))
                    self.assertTrue(np.all((0 <= uv) & (uv <= 1)))
                    self.assertEqual(np.unique(f).size, len(p))
                    self.assertGreaterEqual(f.min(), 0)
                    self.assertLess(f.max(), len(p))
                    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-6)
                    tri = p[f]
                    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                    self.assertGreater(float(np.min(np.linalg.norm(cross, axis=1))), 1e-8)
                    self.assertGreater(float(np.einsum('ij,ij->', tri[:, 0], cross)), 0)

                    # Split UVs are export vertices, not holes. Weld by position
                    # and verify all edges occur twice, once in each direction.
                    _, weld = np.unique(p, axis=0, return_inverse=True)
                    self.assertLess(len(np.unique(weld)), len(p))
                    edges = weld[f[:, (0, 1, 1, 2, 2, 0)]].reshape(-1, 2)
                    unique, counts = np.unique(edges, axis=0, return_counts=True)
                    self.assertTrue(np.all(counts == 1))
                    np.testing.assert_array_equal(unique, np.unique(unique[:, ::-1], axis=0))
                    side = np.flatnonzero(
                        np.isclose(p[:, 1], 1.01) & np.isclose(p[:, 2], .0115322, atol=.01))
                    self.assertTrue(any(np.ptp(uv[weld == weld[v], 0]) > .9 for v in side))

                    # At waist the outer cloth and lining are both present and
                    # have opposed normals (top lip connects them).
                    middle = (p[:, 1] < .975) & (p[:, 1] > .89)
                    radial = np.einsum('ij,ij->i', p[middle][:, (0, 2)], n[middle][:, (0, 2)])
                    self.assertGreater(np.count_nonzero(radial > .03), 20)
                    self.assertGreater(np.count_nonzero(radial < -.03), 20)
                    top = p[np.isclose(p[:, 1], 1.01)]
                    for sign in (-1, 1):
                        edge = top[(sign*top[:, 0] > .11)
                                   & (np.abs(top[:, 2]-.012) < 1e-5)]
                        self.assertEqual(len(np.unique(edge[:, 0])), 2)
                        self.assertGreater(float(np.ptp(edge[:, 0])), .002)
                    print(f'{style:9} LOD{level}: {len(p)}v/{len(f)}t')

    def test_geometry_changes_with_body_and_fold_style(self):
        body = _synthetic_body()
        mesh = self.skirt(body, 2)
        wider = self.skirt(_synthetic_body(1.18), 2)
        def waist(m):
            return m['p'][np.isclose(m['p'][:, 1], 1.01)]

        # A separate hand-sized contour crossing the same heights must not
        # widen either skirt panel.
        hand = body['p'] * [.22, 1., .20] + [.27, 0., 0.]
        with_hand = self.skirt(
            dict(p=np.concatenate([body['p'], hand]),
                 f=np.concatenate([body['f'], body['f'] + len(body['p'])])), 2)
        np.testing.assert_array_equal(with_hand['p'], mesh['p'])
        self.assertGreater(np.ptp(waist(wider)[:, 0]), np.ptp(waist(mesh)[:, 0]) + .035)
        pleated = self.skirt(body, 2, style='pleated')
        self.assertFalse(np.allclose(np.sort(mesh['p'][:, 0]), np.sort(pleated['p'][:, 0])))
        ruffle = self.skirt(body, 4, style='ruffle')
        self.assertLess(ruffle['p'][:, 1].min(), .713)
        self.assertAlmostEqual(float(mesh['p'][:, 1].min()), .72, places=5)
        # Confirm the interface also creates valid native Blender mesh data.
        import bpy
        native = bpy.data.meshes.new('Synthetic skirt')
        try:
            native.from_pydata(ruffle['p'].tolist(), [], ruffle['f'].tolist())
            self.assertFalse(native.validate())
            self.assertEqual(len(native.polygons), len(ruffle['f']))
        finally:
            bpy.data.meshes.remove(native)


if __name__ == '__main__':
    unittest.main(argv=[__file__], verbosity=2)
