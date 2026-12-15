"""Synthetic fabric probes only. No game files, images or model data."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Z_FemaleGlamour'))
import bodice_art as art


CODES = sorted("""
010 021 021x 022 022e 022x 022y 023 023q 023y 024 024y 025y 027 027y
031 031y 033y 034 034y 036y 037 037y 039y 041 044y 048y 049 049y
050 050y 052 052y 054 054y 090 090y 091 091y 092 092y 093 093y
097 097y 098 099 099y 100 107 107q 113 114 114y 145 163
""".split())


def cloth(angle, t, short=False):
    """A continuous roll with different curved upper and lower edges."""
    angle, t = [a.ravel() for a in np.broadcast_arrays(angle, t)]
    hi = 1.23 + .065*np.cos(angle)
    lo = np.full_like(hi, 1.12) if short else .945 + .035*np.sin(2*angle)
    xyz = np.column_stack((.14*np.sin(angle), lo + (hi-lo)*t, .11*np.cos(angle)))
    return tuple(a.astype(np.float32) for a in (xyz, hi, lo))


def swatch(code, *points):
    """Landmarks on a flat 300 mm panel, unfolded about the centre seam."""
    u, v = np.array(points).T
    phi = u/125.
    xyz = np.column_stack((.14*np.sin(phi), .96 + .30*(.60 + v/255.), .11*np.cos(phi)))
    n = len(phi)
    return art.shade(code, xyz.astype('f'), np.full(n, 1.26, 'f'),
                     np.full(n, .96, 'f')).astype(int)


def panel(code, height, u, v):
    """Millimetres from the centre seam and the lower edge of a real-size roll."""
    u, v = [a.ravel() for a in np.broadcast_arrays(u, v)]
    phi = u / 125.
    xyz = np.column_stack((.14*np.sin(phi), .96 + v/1000., .11*np.cos(phi)))
    hi = np.full(len(u), .96 + height/1000., 'f')
    return art.shade(code, xyz.astype('f'), hi, np.full(len(u), .96, 'f')).astype(int)


class BodiceTests(unittest.TestCase):
    def test_only_the_explicit_editions(self):
        self.assertEqual(art.CODES, set(CODES))
        empty = cloth([], [])
        for code in CODES:
            result = art.shade(code, *empty)
            self.assertEqual(result.shape, (0, 3))
            self.assertEqual(result.dtype, np.uint8)
        for code in ('025', '033', '036', '039', '044', '048',
                     '021y', '024x', 'CD_041', '041 ', '999', ''):
            with self.subTest(code=code), self.assertRaises(KeyError):
                art.shade(code, *empty)

    def test_invalid_geometry_is_not_silently_recoloured(self):
        p, hi, lo = cloth([0., .5], .5)
        for args in ((p.T, hi, lo), (p, hi[:-1], lo), (p, hi, lo[:, None]),
                     (p, hi, hi), (p, lo, hi), (p*np.nan, hi, lo),
                     (p, hi*np.inf, lo), (p, hi, lo*np.nan)):
            with self.assertRaises(ValueError):
                art.shade('041', *args)

    def test_edge_padding_and_trim_on_long_and_short_panels(self):
        angles = np.linspace(-np.pi, np.pi, 67)
        for short in (False, True):
            p, hi, lo = cloth(angles, .5, short)
            for code in CODES:
                with self.subTest(short=short, code=code):
                    for edge, direction in ((lo, -1), (hi, 1)):
                        p[:, 1] = edge
                        bound = art.shade(code, p, hi, lo)
                        for extension in (.002, .05):
                            p[:, 1] = edge + extension*direction
                            np.testing.assert_array_equal(art.shade(code, p, hi, lo), bound)
                        p[:, 1] = edge - .006*direction
                        facing = art.shade(code, p, hi, lo)
                        self.assertGreater(np.mean(np.abs(facing.astype(int)-bound)), 20.)

    def test_front_back_and_side_joins(self):
        t = np.linspace(.04, .96, 173)
        for code in CODES:
            with self.subTest(code=code):
                for arc in (0., np.pi/2, -np.pi/2, np.pi):
                    a = art.shade(code, *cloth(arc - 1e-7, t))
                    b = art.shade(code, *cloth(arc + 1e-7, t))
                    self.assertLessEqual(np.abs(a.astype(int) - b).max(), 1)
                face = art.shade(code, *cloth(0., t))
                back = art.shade(code, *cloth(np.pi, t))
                self.assertGreater(np.max(np.ptp(back, axis=0)), 90)
                self.assertGreater(np.mean(np.abs(face.astype(int) - back)), 12.)

    def test_chunk_order_dtype_and_no_writes(self):
        rng = np.random.default_rng(7104)
        data = cloth(rng.uniform(-np.pi, np.pi, 1003), rng.uniform(-.1, 1.1, 1003))
        for a in data:
            a.flags.writeable = False
        order = rng.permutation(len(data[0]))
        for code in CODES:
            with self.subTest(code=code):
                want = art.shade(code, *data)
                self.assertEqual(want.dtype, np.uint8)
                self.assertEqual(want.shape, data[0].shape)
                pieces = [art.shade(code, *(a[i] for a in data))
                          for i in np.split(order, [1, 17, 195, 889])]
                np.testing.assert_array_equal(np.concatenate(pieces), want[order])

    def test_internal_tile_boundaries(self):
        n = 65539
        args = cloth(np.linspace(-np.pi, np.pi, n), np.arange(n) % 199 / 198)
        for code in ('021x', '041', '054', '024y', '022', '022e', '022x', '022y'):
            whole = art.shade(code, *args)
            tiles = [art.shade(code, *(a[i:i+4093] for a in args))
                     for i in range(0, n, 4093)]
            np.testing.assert_array_equal(np.concatenate(tiles), whole)

    def test_silver_masque_ruby_and_dark_eye(self):
        for code in ('021', '021x'):
            ruby, eye, ear, pendant = swatch(code, (0, 2), (34, 2), (69, 12), (0, -52))
            self.assertGreater(ruby[0] - ruby[1], 145)
            self.assertLess(eye.max(), 35)
            self.assertGreater(ear.min(), 150)
            self.assertGreater(pendant[0] - pendant[1], 120)

    def test_crescent_is_not_a_symmetric_disk(self):
        for code in ('024', '024y'):
            gold, void, star = swatch(code, (-27, 0), (27, 0), (19, 9))
            self.assertGreater(gold[1], 165)
            self.assertLess(void.max(), 50)
            self.assertGreater(star[0], 190)

    def test_bow_and_two_quills(self):
        ribbon, fold, feather, second = swatch('041', (30, -4), (30, 5), (84, 44), (88, 13))
        self.assertGreater(ribbon[0] - ribbon[1], 130)
        self.assertLess(fold.max(), 50)
        self.assertGreater(min(feather.min(), second.min()), 140)

    def test_small_satin_loops_shadows_and_offset_plume(self):
        for h, scale in ((80, .80), (125, 1.), (210, 1.68)):
            with self.subTest(height=h):
                u, v = np.array([
                    (12.5, -2), (12.5, 2.45), (12.5, 5.6), (17, -8),
                    (26, 1), (-10, -27), (10, -27),
                    (35, 21.56), (36.66, 6.37), (-35, 21.56),
                ]).T
                low, tuck, high, under, field, tail, gap, quill, tip, left = panel(
                    '041', h, u*scale, .60*h + v*scale)
                # Two lit lips around a dark fold and a second recessed turn.
                self.assertGreater(min(low[0], high[0]) - tuck[0], 120)
                self.assertGreater(under[0] - field[0], 110)
                self.assertGreater(low[1], 50)  # rose satin, not signal red
                self.assertLess(field.max(), 50)  # no broad printed wings
                self.assertGreater(tail[0] - gap[0], 90)
                self.assertGreater(min(quill.min(), tip.min()), 145)
                self.assertLess(left.max(), 55)

    def test_tulle_has_two_low_contrast_bias_directions(self):
        u, v = np.meshgrid(np.arange(65, 81, .25), np.arange(56, 72, .25))
        field = panel('041', 125, u, v).mean(axis=1).reshape(u.shape)
        dv, du = np.gradient(field)
        self.assertLess(field.max(), 65)
        self.assertGreater(np.mean(du*dv > 1.5), .1)
        self.assertGreater(np.mean(du*dv < -1.5), .1)

    def test_royal_crown_shield_enamel_and_pendant_clear_both_tapes(self):
        for code in ('022', '022e', '022x', '022y'):
            for h, scale in ((80, .80), (125, 1.), (210, 1.68)):
                with self.subTest(code=code, height=h):
                    u, v = np.array([(0, 15.5), (0, 3), (0, -4), (6, 7),
                                     (0, -21), (0, -24.5)]).T
                    crown, lily, gem, black, point, drop = panel(
                        code, h, u*scale, .5*h + v*scale)
                    for gold in (crown, lily, point, drop):
                        self.assertGreater(gold[1], 100)
                        self.assertGreater(gold[0] - gold[2], 70)
                    self.assertLess(black.max(), 25)
                    self.assertGreater(gem[0] - gem[1], 55)
                    self.assertEqual(gem[2] > 110, code == '022x')

    def test_royal_thread_is_continuous_at_submillimetre_offsets(self):
        # Probe the smallest cut in both directions, including sloping
        # shield edges, leaf tips and the crown, not just a straight seam.
        u, v = np.meshgrid(np.linspace(-34, 34, 173), np.linspace(17, 63, 137))
        for code in ('022', '022e', '022x', '022y'):
            with self.subTest(code=code):
                before = panel(code, 80, u, v)
                self.assertGreater(np.count_nonzero(before[:, 1] > 100), 900)
                for dx, dy in ((.1, 0), (0, .1)):
                    after = panel(code, 80, u + dx, v + dy)
                    self.assertLess(np.abs(after - before).max(), 50)

    def test_biased_seams_alternate_thread_and_ground_between_motifs(self):
        t = np.arange(.38, .64, .01)
        seam = 118 - 22*np.exp(-((t - .30)/.28)**2) + 18*t*t
        for code in ('010', '024', '037'):
            line = panel(code, 125, seam - 7, 125*t)
            beside = panel(code, 125, seam - 5, 125*t)
            bright = (line - beside).mean(axis=1) > 35
            self.assertGreaterEqual(np.count_nonzero(np.diff(bright)), 10)

    def test_petals_lace_and_iris_landmarks(self):
        for code in ('054', '054y'):
            velvet, vein = swatch(code, (0, 22), (22, -18))
            self.assertGreater(velvet[0] - velvet[1], 110)
            self.assertGreater(vein[1] - vein[2], 80)
        for code in ('031', '031y'):
            aperture, scallop = swatch(code, (0, 31), (0, -41))
            self.assertLess(aperture.max(), 60)
            self.assertGreater(scallop.min(), 120)
        for code in ('037', '037y'):
            stem, standard, fall = swatch(code, (0, 21), (5, 23), (42, 4))
            self.assertGreater(standard[2] - stem[2], 100)
            self.assertGreater(fall[2] - fall[1], 90)

    def test_named_editions_change_the_drawing_not_just_the_palette(self):
        # A palette-only swap fits an affine recolour. Shape changes leave
        # a substantial residual in both the front field and its framing.
        args = cloth(np.linspace(-1., 1., 127)[None, :], np.linspace(.28, .91, 71)[:, None])
        for a, b in (('021', '021x'), ('024', '024y'), ('031', '031y'),
                     ('037', '037y'), ('054', '054y'), ('022', '022e'),
                     ('022', '022y'), ('022x', '022y')):
            with self.subTest(pair=(a, b)):
                first, second = (art.shade(c, *args).astype(float) for c in (a, b))
                basis = np.column_stack((first, np.ones(len(first))))
                fit = np.linalg.lstsq(basis, second, rcond=None)[0]
                self.assertGreater(np.abs(second - basis @ fit).mean(), 7.)


if __name__ == '__main__':
    unittest.main()
