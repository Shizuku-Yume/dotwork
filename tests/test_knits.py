"""Sample the actual albedo evaluator on unwrapped synthetic fabric."""
from itertools import combinations, groupby
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Z_FemaleGlamour'))
import couture_materials as cm
import hosiery as h
import pattern_cut
import surface_colors
import underlayers
import make_female_glamour as glamour


DAILY = set('025 033 036 039 044 048'.split())
PLAIN = set('022y 023q 024 027 034 037 049 050y 091y 092 099 114'.split())
LEFT = set('021x 023 093y 098 107'.split())
RIGHT = set('022 048y 049y 054y 091'.split())


def samples(y, angle, side=1):
    """A matched column of unpatterned yarn at 120 mm for each normal."""
    y, a, s = np.broadcast_arrays(y, angle, side)
    nx, nz = s*np.sin(a), np.cos(a)
    p = np.stack((.091*s+.063*nx, y, -.012+.063*nz), -1).reshape(-1, 3)
    n = np.stack((nx, np.zeros_like(y), nz), -1).reshape(-1, 3)
    ground = p.copy()
    ground[:, 1] = .120
    return p, n, ground


def body(code):
    top = h.LOOK[code].top
    end = min(.475, top-.055) if top is not None else .475
    return samples(np.linspace(.135, end, 81)[:, None, None],
                   np.linspace(-np.pi, np.pi, 144, endpoint=False)[:, None], [-1, 1])


class KnitTests(unittest.TestCase):
    def test_edition_coverage_and_distinct_family_members(self):
        self.assertEqual(set(h._KNITS), surface_colors.CODES)
        self.assertEqual(len(h._KNITS), 56)
        self.assertEqual(set(h.DAY_SOCKS), DAILY)
        self.assertTrue(DAILY.isdisjoint(h._KNITS))
        for code, (_, facing) in h._KNITS.items():
            self.assertEqual(facing is None, h.LOOK[code].top is None, code)
        # Compare stitch locations, not base colour or a different leg length.
        for _, family in groupby(sorted(h._KNITS), key=lambda s: s[:3]):
            filled = {}
            for code in family:
                p, n, ground = body(code)
                diff = h.shade(code, p, n).astype(float) - h.shade(code, ground, n)
                filled[code] = np.max(abs(diff), axis=1) > 3
            for a, b in combinations(filled, 2):
                self.assertGreater(np.mean(filled[a] != filled[b]), .005, (a, b))

    def test_optical_ground_plain_and_one_sided_work(self):
        for code in sorted(h._KNITS):
            p, n, ground = body(code)
            rgb = h.shade(code, p, n)
            base = h.shade(code, ground, n).astype(float)
            delta = np.max(abs(rgb-base), axis=1)
            with self.subTest(code=code):
                if 'CD_'+code in glamour.STOCK_BODIES:
                    self.assertNotIn('CD_'+code, glamour.BODY_SHOES)
                    self.assertNotIn('CD_'+code, glamour.DEFAULTS)
                    continue
                # A thread remains modulated by the fibre, even at the rim.
                self.assertTrue(np.all(rgb >= .80*base-1))
                self.assertTrue(np.all(rgb <= base+.40*base*(1-base/255)+1))
                self.assertLess(np.mean(delta >= 16), .05)
                for side in (-1, 1):
                    peak = delta[p[:, 0]*side > 0].max()
                    if code in PLAIN or code in (LEFT if side > 0 else RIGHT):
                        self.assertEqual(peak, 0)
                    else:
                        self.assertGreater(peak, 5)

    def test_rear_trim_does_not_replace_seam_or_spread_to_front(self):
        angles = np.linspace(-np.pi, np.pi, 513)
        p, n, ground = samples(np.linspace(.16, .45, 53)[:, None], angles)
        for code in ('031', '031y'):
            rgb = h.shade(code, p, n)
            diff = np.max(abs(rgb.astype(float)-h.shade(code, ground, n)), axis=1)
            offset = np.pi - abs(np.arctan2(n[:, 0], n[:, 2]))
            self.assertEqual(diff[(offset < .03) | (offset > .24)].max(), 0)
            for side in (-1, 1):
                self.assertGreater(diff[n[:, 0]*side > 0].max(), 12)
            self.assertTrue(np.all(rgb[offset < .01].mean(0) < rgb[offset > 3.13].mean(0)))

    def test_directional_ribs_and_cool_plume(self):
        # A single slanted course must register in only one direction.
        angles = np.linspace(-np.pi, np.pi, 512, endpoint=False)
        for code, hand in [('050', -1), ('033y', 1)]:
            p, n, ground = samples(np.array([.23, .23+np.pi/272])[:, None], angles)
            delta = (h.shade(code, ground, n).astype(float)-h.shade(code, p, n))
            first, second = (delta.mean(1) > 3).reshape(2, -1)
            # Quarter-period, 16 courses around 512 samples.
            self.assertLess(np.mean(first != np.roll(second, hand*8)), .05)
            self.assertGreater(np.mean(first != np.roll(second, -hand*8)), .25)
        p, n, ground = body('052')
        diff = h.shade('052', p, n).astype(float)-h.shade('052', ground, n)
        self.assertGreater((diff[:, 2]-diff[:, 0]).max(), 8)
        self.assertGreater(np.count_nonzero(diff[:, 0] < -10), 100)

    def test_cuff_relief_without_a_solid_dark_row(self):
        angles = np.linspace(-np.pi, np.pi, 256, endpoint=False)
        for code in sorted(h._KNITS):
            top = h.LOOK[code].top
            if top is None:
                continue
            p, n, ground = samples(top-np.arange(1, 51)[:, None]/1000, angles)
            rgb = h.shade(code, p, n)
            base = h.shade(code, ground, n).astype(float)
            depth = ((base-rgb)/base).mean(1).reshape(50, -1)
            with self.subTest(code=code):
                self.assertLess(depth.min(axis=1).max(), .11)
                self.assertGreater(depth.max(), .14)
                self.assertFalse(depth[44:].any())

    def test_short_cuts_do_not_bleed(self):
        for code in ('034y', '050y', '052y'):
            top = h.LOOK[code].top
            p, n, _ = samples(top+np.linspace(0., .22, 271)[:, None, None],
                              np.linspace(-np.pi, np.pi, 41)[:, None], [-1, 1])
            # The only response beyond the cut is the original pinch.
            p = p.astype('f')
            d = p[:, 1]-top
            pinch = .073*np.exp(-((d-.0025)/.0037)**2)
            expected = (1-pinch[:, None])*np.asarray(h.LIGHTSKIN_RGB[code], 'f')
            expected[d >= .014] = h.LIGHTSKIN_RGB[code]
            rgb = h.shade(code, p, n)
            np.testing.assert_array_equal(rgb, np.rint(expected).astype('u1'))
            # At the highest 050y samples another panel already casts a
            # shadow. Compose that real layer over the unadorned reference.
            surface = cm._Surface(p, np.full(p.shape, 140, np.uint8))
            waist = pattern_cut.edges(code, p)[2]
            composed, _ = underlayers.lower(code, surface, np.rint(expected), waist)
            np.testing.assert_array_equal(surface_colors.shade(code, p, n), cm._bytes(composed))

    def test_seam_and_tiled_sampling(self):
        p, n, _ = samples(np.linspace(.11, .78, 701)[:, None], [-np.pi, np.pi])
        for code in h._KNITS:
            rgb = h.shade(code, p, n).astype(int)
            self.assertLessEqual(abs(rgb[::2]-rgb[1::2]).max(), 1, code)
        rng = np.random.default_rng(427)
        size = 65539
        p, n, _ = samples(rng.uniform(.04, .87, size), rng.uniform(-np.pi, np.pi, size),
                          rng.choice((-1, 1), size))
        p.flags.writeable = n.flags.writeable = False
        order = rng.permutation(size)
        for code in ('010', '021', '022', '031', '031y', '034y', '050y', '052y'):
            for normals in (n, None):
                expected = h.shade(code, p, normals)
                tiles = [h.shade(code, p[i], None if normals is None else n[i])
                         for i in np.array_split(order, 11)]
                np.testing.assert_array_equal(np.vstack(tiles), expected[order])


if __name__ == '__main__':
    unittest.main(verbosity=2)
