"""Exercise the real footwear builder without loading a carrier or any game data."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Z_FemaleGlamour'))
import couture_shoes as shoes
import make_female_glamour as g


TRIANGLES = (15027, 11270, 7513, 3756, 1502)
VERTICES = (12455, 9692, 6952, 3757, 1739)
BOOTS = set('918 924 926 928 942 948 950 952 956 960 964 966 968 970 972 976'.split())


def sections(p, faces, height):
    """Follow directed triangle cuts by edge identity, without a distance tolerance."""
    above = p[faces, 1] > height
    mask = above.any(axis=1) & ~above.all(axis=1)
    tri, high = faces[mask], above[mask]
    up = np.argmax(~high & np.roll(high, -1, axis=1), axis=1)
    down = np.argmax(high & np.roll(~high, -1, axis=1), axis=1)
    links = {}
    for face, i, j in zip(tri, up, down):
        links[(face[i], face[(i+1) % 3])] = (face[(j+1) % 3], face[j])
    assert len(links) == len(tri) and set(links) == set(links.values())
    while links:
        key = first = next(iter(links))
        loop = []
        while True:
            a, b = p[list(key)]
            loop.append(a + (b-a)*((height-a[1])/(b[1]-a[1])))
            key = links.pop(key)
            if key == first:
                break
        ring = np.array(loop)
        x, _, z = ring.T
        yield ring, (x @ np.roll(z, -1) - z @ np.roll(x, -1))/2


def crossings(rings):
    a = np.vstack([r[:, [0, 2]] for r, _ in rings])
    b = np.vstack([np.roll(r[:, [0, 2]], -1, axis=0) for r, _ in rings])
    def side(point):
        dx, dz = (b-a).T
        x, z = (point[None]-a[:, None]).transpose(2, 0, 1)
        return dx[:, None]*z - dz[:, None]*x
    split = side(a)*side(b) < -1e-23
    return (split & split.T).any()


class BootShell(unittest.TestCase):
    def check_shell(self, p, n, ib, wb, f, code):
        # Weld only exact material duplicates, after mirroring, arch pitch and split.
        v, index = np.unique(np.column_stack((p, ib, wb)), axis=0, return_inverse=True)
        v = v[:, :3]
        tri = index[f]
        edge = np.column_stack((tri.ravel(), np.roll(tri, -1, axis=1).ravel()))
        directed = edge[:, 0]*len(v) + edge[:, 1]
        reverse = edge[:, 1]*len(v) + edge[:, 0]
        self.assertEqual(len(np.unique(directed)), len(edge))
        np.testing.assert_array_equal(np.sort(directed), np.sort(reverse))
        self.assertEqual(len(np.unique(tri)) - len(edge)//2 + len(tri), 2)
        a, b, c = v[tri].transpose(1, 0, 2)
        cross = np.cross(b-a, c-a)
        self.assertGreater((a*cross).sum(), 0)
        self.assertTrue(((cross*n[f].sum(axis=1)).sum(axis=1) > 0).all())
        self.assertGreater(v[tri, 2].max(), .15)  # includes the closed toe, not just the heel
        heels = [area for ring, area in sections(v, tri, .04531) if ring[:, 2].max() < -.025]
        self.assertEqual(len(heels), 1)
        self.assertGreater(heels[0], 0)
        if code in BOOTS:
            # Opposite diagonals on closely spaced instep walls can pierce each
            # other despite every edge being paired. Cut across the turn.
            self.assertFalse(crossings(list(sections(v, tri, .08731))))
            for h in (.15731, shoes.cuff_height(code) - .00437):
                inner, outer = sorted(area for _, area in sections(v, tri, h))
                self.assertLess(inner, 0)
                self.assertGreater(outer, -inner)

    def test_all_pairs(self):
        self.assertEqual(shoes.BOOT_CODES, BOOTS)
        self.assertEqual(set(g.PALETTES), {str(k) for k in range(910, 978, 2)})
        maxima = np.zeros((5, 2), int)
        checked = 0
        for code in sorted(g.PALETTES):
            lods = shoes.build(g, code)
            self.assertEqual(len(lods), 5)
            for level, (p, n, uv, f, ib, wb) in enumerate(lods):
                with self.subTest(code=code, level=level):
                    maxima[level] = np.maximum(maxima[level], [len(f), len(p)])
                    self.assertLessEqual(len(f), TRIANGLES[level])
                    self.assertLessEqual(len(p), VERTICES[level])
                    np.testing.assert_allclose(wb.sum(axis=1), 1, atol=1e-6)
                    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5)
                    a, b, c = p[f].transpose(1, 0, 2)
                    self.assertTrue((np.linalg.norm(np.cross(b-a, c-a), axis=1) > 0).all())
                    # The primary mesh precedes the intentionally open bows, lace and folds.
                    last = shoes.Last(level)
                    shoes._pump(last, code)
                    shoes._heel(last, g, code)
                    for side, faces in zip('LR', np.split(f, 2)):
                        core = faces[:len(last.faces)]
                        heel = core[(p[core, 1].max(axis=1) < .06) & (p[core, 2].max(axis=1) < -.025)]
                        self.assertTrue(len(heel))
                        self.assertTrue((wb[heel, 0] == 1).all())
                        self.assertTrue((ib[heel, 0] == g.AC_BONE_PAL[f'Jnt_{side}_Foot']).all())
                        self.check_shell(p.astype(float), n, ib, wb, core, code)
                        checked += 1
        print(f'{checked} shells with heels checked. Max pair triangles / vertices:', maxima.tolist())

    def test_cuff_and_outer_profile(self):
        max_span = 0.
        for code in sorted(BOOTS):
            h = shoes.cuff_height(code)
            y = np.linspace(.104, h, 1001)
            cx, cz, rx, rz = shoes.shaft_profile(code, y)
            for channel in (cx, cz, rx, rz):
                self.assertEqual(channel.shape, y.shape)
            self.assertLess(np.max(np.abs(np.diff(cz-rz)/np.diff(y))), .6)
            for level in range(5):
                with self.subTest(code=code, level=level):
                    m = shoes.Last(level)
                    shoes._pump(m, code)
                    p = np.asarray(m.points)/1000
                    wall = p[p[:, 1] >= .117]
                    x, y, z = wall.T
                    cx, cz, rx, rz = shoes.shaft_profile(code, y)
                    def section(inset):
                        return np.isclose(((x-cx)/(rx-inset))**2 + ((z-cz)/(rz-inset))**2, 1)
                    outer, inside = section(0), section(.0026)
                    bevel = (section(.0017) & (y >= h-1e-8)) | (section(.00235) & (y >= h-.000281))
                    self.assertTrue((outer | inside | bevel).all())
                    rim = wall[outer & (y >= h-1e-8)]
                    turn = wall[inside & (y >= h-.001)]
                    self.assertAlmostEqual(rim[:, 1].min(), h)
                    self.assertLessEqual(np.ptp(rim[:, 1]), .020)
                    max_span = max(max_span, np.ptp(rim[:, 1]))
                    self.assertGreaterEqual(len(rim), 40 if level == 0 else 12)
                    np.testing.assert_allclose(np.linalg.norm((rim-turn)[:, [0, 2]], axis=1), .0026)

        print(f'{len(BOOTS)} boots, 5 levels: max cuff span {max_span*1000:.4f} mm')

    def test_964_back(self):
        cx, cz, rx, rz = shoes.shaft_profile('964', np.array([.365]))
        self.assertGreater((cx+rx)[0]-.0026, .143)
        self.assertLess((cz-rz)[0]+.0026, -.088)
        self.assertAlmostEqual(shoes.cuff_height('964'), .365)
        self.assertEqual(shoes.cover_height('964'), .276)
        print(f'AC_964 y=.365: outer x={(cx+rx)[0]:.3f}, rear z={(cz-rz)[0]:.3f} m')


if __name__ == '__main__':
    unittest.main()
