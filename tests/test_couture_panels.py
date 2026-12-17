"""Asset-free checks of the actual V7 panel meshes and material atlas."""
from itertools import combinations
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Z_FemaleGlamour'))
from couture_panels import chart, geometry


SLOTS = {'Jnt_C_Hip': 13, 'Jnt_C_Spine2': 5}
STYLES = ('petal', 'plume', 'brocade', 'ribbon', 'fan', 'lace')
BUDGET = (4800, 3200, 1800, 900, 360)


def pieces():
    """Curved, flared and biased swatches in different local planes, in mm."""
    net = np.array([
        [(-35, 970, -85), (0, 980, -96), (38, 970, -92)],
        [(-75, 946, -163), (-8, 933, -192), (51, 914, -153)],
        [(-119, 872, -205), (10, 845, -250), (68, 803, -209)],
        [(-104, 716, -239), (13, 690, -238), (115, 744, -276)]
    ], dtype=float)
    samples = []
    for k, style in enumerate(STYLES):
        s, c = np.sin(k*.73), np.cos(k*.73)
        rot = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
        rows = net @ rot + [k*400, (k % 2)*340, 0]
        samples.append((('Hip', 'Spine2')[k % 2], style, '202646', 'f9d480',
                        .35+.13*k, (0, 1, 2, 3, 5, 7)[k], 12, rows.tolist()))
    return samples


class CoutureTests(unittest.TestCase):
    def test_closed_bound_and_rigid(self):
        for level, limit in enumerate(BUDGET):
            for count in range(2, 7):
                data = pieces()[:count]
                with self.subTest(level=level, count=count):
                    p, n, uv, f, i, w = geometry(data, level, SLOTS)
                    self.assertLessEqual(len(f), limit)
                    self.assertEqual((p.shape, n.shape, uv.shape, f.shape),
                                     ((len(p), 3), (len(p), 3), (len(p), 2), (len(f), 3)))
                    self.assertTrue(np.issubdtype(f.dtype, np.integer))
                    self.assertEqual((i.dtype, w.dtype), (np.uint8, np.float32))
                    self.assertEqual(i.shape, (len(p), 4))
                    self.assertEqual(w.shape, i.shape)
                    for array in (p, n, uv, w):
                        self.assertTrue(np.isfinite(array).all())
                    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1)
                    np.testing.assert_array_equal(w[:, 0], 1)
                    np.testing.assert_array_equal(w[:, 1:], 0)
                    self.assertTrue((uv > 0).all() and (uv < 1).all())
                    self.assertEqual(len(np.unique(p, axis=0)), len(p))
                    np.testing.assert_array_equal(np.unique(f), np.arange(len(p)))
                    # Every directed edge occurs once, its opposite once.
                    edges = np.column_stack((f.ravel(), np.roll(f, -1, axis=1).ravel()))
                    key = edges[:, 0]*len(p)+edges[:, 1]
                    rev = edges[:, 1]*len(p)+edges[:, 0]
                    self.assertEqual(len(np.unique(key)), len(key))
                    np.testing.assert_array_equal(np.sort(key), np.sort(rev))
                    # Each island must be a separate closed, outward-oriented shell.
                    island = (uv[:, 0]*count).astype(int)
                    self.assertTrue((island[f] == island[f[:, :1]]).all())
                    for k, (joint, *_, net) in enumerate(data):
                        take = island == k
                        tri = f[take[f[:, 0]]]
                        self.assertEqual(take.sum()-len(tri)//2, 2)
                        np.testing.assert_array_equal(i[take], SLOTS['Jnt_C_'+joint])
                        x = p[tri]
                        area = np.cross(x[:, 1]-x[:, 0], x[:, 2]-x[:, 0])
                        self.assertGreater(np.linalg.norm(area, axis=1).min(), 1e-9)
                        volume = np.sum(area*x[:, 0])/6
                        self.assertGreater(volume, 0.)
                        self.assertGreater(np.sum(area*n[tri].mean(1), axis=1).min(), 0.)
                        # Positive volume alone can conceal a locally inverted seam.
                        shell = take.nonzero()[0][:take.sum()//2]
                        outer = np.isin(tri, shell).all(axis=1)
                        inner = ~np.isin(tri, shell).any(axis=1)
                        gap = x[outer]-x[inner, ::-1]
                        self.assertTrue((np.sum(gap*area[outer, None], axis=2) > 0).all())
                        self.assertTrue((np.sum(gap*area[inner, None], axis=2) < 0).all())
                        # The two skins meet the control net at the seam, not
                        # at an origin, or at a neighbouring piece's joint.
                        front, back = np.split(p[take]*1000, 2)
                        np.testing.assert_allclose((front[0]+back[0])/2, net[0][0],
                                                   atol=1e-10)
                        np.testing.assert_allclose(np.linalg.norm(front-back, axis=1), 1.2)
                    a, b = (uv[f[:, j]]-uv[f[:, 0]] for j in (1, 2))
                    self.assertGreater(np.abs(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]).min(), 1e-9)
            print(f'LOD {level}: 2..6 closed shells; six pieces {len(p)}v '
                  f'{len(f)}t <= {limit}t')

    def test_bezier_and_fold_start(self):
        # Full curve reference via De Casteljau, independent of sampling basis.
        def casteljau(points, t):
            while len(points) > 1:
                points = (1-t)*points[:-1] + t*points[1:]
            return points[0]

        data = pieces()[:2]
        p, _, uv, *_ = geometry(data, 0, SLOTS)
        top = np.split(p[uv[:, 0] < .5]*1000, 2)
        middle = (top[0]+top[1])/2
        # Derive grid parameters from equal-u runs, not the module's grid table.
        patch = uv[:len(middle)]
        u = np.unique(patch[:, 0])
        v = np.unique(patch[:, 1])
        controls = np.asarray(data[0][-1])
        expected = [casteljau(casteljau(controls, t), s)
                    for t in np.linspace(0., 1., len(v))
                    for s in np.linspace(0., 1., len(u))]
        np.testing.assert_allclose(middle, expected, atol=1e-10)

        # A planar control net makes both amplitude and cycle count measurable.
        rows = [[(x, 1000-y, -100) for x in (-96, 0, 96)] for y in (0, 100, 200, 300)]
        for pleats in range(8):
            data[0] = (*data[0][:5], pleats, 12, rows)
            p = geometry(data, 0, SLOTS)[0]
            a, b = np.split(p[uv[:, 0] < .5], 2)
            relief = ((a[:, 2]+b[:, 2])*500+100).reshape(len(v), len(u))
            np.testing.assert_allclose(relief[0], 0., atol=1e-10)
            np.testing.assert_allclose(relief[-1], -12*np.sin(np.linspace(
                0., 2*np.pi*pleats, len(u))), atol=1e-10)
            self.assertTrue((np.diff(np.max(abs(relief), axis=1)) >= -1e-9).all())

    def test_binding_and_mip_gutters(self):
        # Adjacent islands have opposite primary colours: bleeding is observable.
        for count in range(2, 7):
            data = [(joint, style, '181627', ('ff0000', '0000ff')[k % 2],
                     alpha, folds, height, net)
                    for k, (joint, style, _, _, alpha, folds, height, net)
                    in enumerate(pieces()[:count])]
            image, stitches = chart(data)
            self.assertEqual((image.mode, image.size), ('RGBA', (1024, 512)))
            rgba = np.asarray(image)
            uv = geometry(data, 4, SLOTS)[2]
            levels = [image.resize((1024//s, 512//s), Image.Resampling.BOX)
                      for s in (1, 2, 4, 8)]
            for k, panel in enumerate(data):
                patch = uv[(uv[:, 0]*count).astype(int) == k]
                x, y = (patch.min(0)*image.size).astype(int)
                r, b = (patch.max(0)*image.size).astype(int)
                region = rgba[y:b+1, x:r+1]
                np.testing.assert_array_equal(np.asarray(stitches)[y:b+1,x:r+1][[0,-1]],255)
                np.testing.assert_array_equal(region[[0, -1], :, 3], 255)
                np.testing.assert_array_equal(region[:, [0, -1], 3], 255)
                self.assertAlmostEqual(region[..., 3].min()/255, panel[4], delta=.003)
                for mip in levels:
                    factor = 1024//mip.width
                    for col in (x, r):
                        px = mip.getpixel((col//factor, 256//factor))
                        self.assertGreater(px[2*(k % 2)], 220)
                        self.assertLess(px[2*(1-k % 2)], 22)
                        self.assertGreater(px[3], 235)

    def test_motif_separation(self):
        # Same neutral dyes, sheen, opacity and pleat count: only stitches differ.
        data = [('Hip', style, '202020', 'e8e8e8', .45, 2, 3, net)
                for _, style, *_, net in pieces()]
        image = np.asarray(chart(data)[0])
        swatches = []
        for k, style in enumerate(STYLES):
            x = (k*1024)//6
            swatch = image[26:-26, x+26:x+144].astype(float)
            self.assertGreater(np.ptp(swatch[..., 0]), 120, style)
            self.assertGreater(np.ptp(swatch[..., 3]), 120, style)
            swatches.append(swatch[..., 0])
        closest = min((np.mean(abs(swatches[i]-swatches[j])), STYLES[i], STYLES[j])
                      for i, j in combinations(range(6), 2))
        self.assertGreater(closest[0], 10)
        print(f'6 monochrome motifs; closest pair {closest[1]}/{closest[2]} '
              f'mean absolute difference {closest[0]:.2f}/255')


if __name__ == '__main__':
    unittest.main()
