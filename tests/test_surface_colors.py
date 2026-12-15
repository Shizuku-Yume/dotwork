"""Exercises the continuous layer on synthetic bind-space probes only."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Z_FemaleGlamour'))
import couture_materials as cm
import hosiery
import surface_colors as surface


EXCLUDED = set('025 039 048 033 036 044 024 024y 037 037y 041'.split())
CODES = sorted(cm.ADULT_CODES - EXCLUDED)


def arc(x, y, z):
    return np.column_stack([a.ravel() for a in np.broadcast_arrays(x, y, z)]).astype('f')


def legs(y, theta, sign):
    """Unequal radii and an offset axis; normals are not position vectors."""
    t, y, sign = np.broadcast_arrays(theta, y, sign)
    r = .046 + .032 * np.clip((y - .49) / .38, 0., 1.)
    p = arc(sign * (.087 + r * np.sin(t)), y, 1.18 * r * np.cos(t) - .012)
    n = arc(sign * np.sin(t), -.065, np.cos(t) / 1.18)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return p, n


def torso(y, theta):
    """Flared pelvis, tapered sides and separate curved front panels."""
    t, y = np.broadcast_arrays(theta, y)
    width = .145 - .038 * np.exp(-((y - 1.03) / .088) ** 2)
    x = width * np.sin(t)
    relief = np.exp(-((np.abs(x) - .074) / .047) ** 2 - ((y - 1.22) / .064) ** 2)
    depth = .092 + .056 * relief * (np.cos(t) > 0)
    p = arc(x, y, depth * np.cos(t))
    n = arc(np.sin(t) / width, 0., np.cos(t) / depth)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return p, n


def distance(a, b):
    return np.linalg.norm(a.astype(float) - b, axis=1)


class SurfaceTests(unittest.TestCase):
    def test_exact_editions_only(self):
        self.assertEqual(len(CODES), 51)
        self.assertEqual(surface.CODES, set(CODES))
        p = np.empty((0, 3))
        for code in EXCLUDED | {'025x', '039Y', '033yy', 'CD_031', '031 ', '999', ''}:
            with self.subTest(code=code), self.assertRaises(KeyError):
                surface.shade(code, p, p)
        for code in CODES:
            out = surface.shade(code, p, p)
            self.assertEqual(out.shape, (0, 3))
            self.assertEqual(out.dtype, np.uint8)

    def test_input_errors_surface(self):
        p = np.ones((2, 3))
        for bad in (p.T, p[:1], p.ravel(), p * np.nan, p * np.inf):
            with self.assertRaises(ValueError):
                surface.shade('031', p, bad)
            with self.assertRaises(ValueError):
                surface.shade('031', bad, p)

    def test_lower_legs_match_hosiery_exactly(self):
        p, n = legs(np.linspace(.04, .65, 41)[:, None, None],
                    np.linspace(-np.pi, np.pi, 57)[:, None], [-1, 1])
        for code in CODES:
            with self.subTest(code=code):
                expected = hosiery.shade(code, p, n)
                np.testing.assert_array_equal(surface.shade(code, p, n), expected)
        seam = hosiery.shade('031', p, n)
        self.assertFalse(np.array_equal(seam, hosiery.shade('031', p, None)))
        self.assertFalse(np.array_equal(seam, hosiery.shade('025y', p, n)))

    def test_curved_surface_is_independent_of_tiles(self):
        a, b = torso(np.linspace(.811, 1.42, 70)[:, None], np.linspace(-np.pi, np.pi, 85))
        c, d = legs(np.linspace(.68, .85, 19)[:, None, None],
                    np.linspace(-np.pi, np.pi, 33)[:, None], [-1, 1])
        p, n = np.vstack((a, c)), np.vstack((b, d))
        p.flags.writeable = n.flags.writeable = False
        idx = np.arange(len(p) - 1, 0, -7)
        with np.errstate(over='raise', divide='raise', invalid='raise'):
            for code in CODES:
                with self.subTest(code=code):
                    out = surface.shade(code, p, n)
                    self.assertEqual(out.dtype, np.uint8)
                    self.assertEqual(out.shape, p.shape)
                    self.assertGreater(out.min(), 0)
                    self.assertGreater(np.ptp(out), 80)
                    np.testing.assert_array_equal(surface.shade(code, p[idx], n[idx]), out[idx])

    def test_across_internal_batch_seam_and_duplicate_uv(self):
        p, n = torso(np.linspace(.71, 1.40, 283)[:, None], np.linspace(-3., 3., 241))
        self.assertGreater(len(p), surface._BATCH)
        p[-3:], n[-3:] = p[:3], n[:3]
        expected = surface.shade('031', p, n)
        np.testing.assert_array_equal(expected[-3:], expected[:3])
        pieces = [surface.shade('031', a, b)
                  for a, b in zip(np.array_split(p, 11), np.array_split(n, 11))]
        np.testing.assert_array_equal(np.vstack(pieces), expected)

    def test_upper_anchors_and_neutral_albedo(self):
        x = np.linspace(-.100, .100, 73)
        y = np.linspace(1.07, 1.355, 66)[:, None]
        near, far = arc(x, y, .075), arc(x, y, .155)
        n = arc(np.zeros(len(near)), 0., 1.)
        for code in ('010', '021', '027', '036y', '049', '050', '097'):
            line = surface.shade(code, near, n)
            np.testing.assert_array_equal(line, surface.shade(code, far, n))
        # An opaque patch core keeps V2 pigment, not old armour lighting.
        p = arc([.075, -.075], 1.204, .13)
        neutral = np.full(p.shape, 140, np.uint8)
        q = p.copy()
        q[:, 2] = .11 * np.sqrt(1. - (q[:, 0] / .14) ** 2)
        for code in CODES:
            with self.subTest(code=code):
                np.testing.assert_array_equal(surface.shade(code, p, n[:2]),
                                              cm.shade_adult(code, q, neutral))

    def test_front_lining_does_not_bleed_or_close_the_back(self):
        x = np.linspace(.058, .089, 24)
        p = arc(np.r_[x, -x], np.linspace(1.194, 1.247, 28)[:, None], .139)
        s = surface._pattern(p)
        back = arc(np.r_[x, -x], 1.245, -.093)
        for code in CODES:
            with self.subTest(code=code):
                look = cm._LOOKS[code]
                dark = surface._upper(s, look, (15, 30, 45))
                light = surface._upper(s, look, (239, 210, 190))
                np.testing.assert_array_equal(dark, light)
                out = surface.shade(code, back, back)
                self.assertLessEqual(distance(out, cm.LIGHTSKIN_RGB[code]).max(), 7)

    def test_curved_upper_coverage_is_not_reduced(self):
        # Measure the effective visible fraction of a contrasting substrate,
        # weighted by surface area. Count translucent veils as partial cover.
        p, _ = torso(np.linspace(1., 1.381, 190)[:, None], np.linspace(-1.58, 1.58, 141))
        dy, dt = np.gradient(p.reshape(190, 141, 3), axis=(0, 1))
        area = np.linalg.norm(np.cross(dy, dt), axis=-1).ravel()
        old = cm._Surface(p, np.full(p.shape, 140, np.uint8))
        new = surface._pattern(p)

        def visible(fn, samples, look):
            contrast = fn(samples, look, (255, 255, 255)) - fn(samples, look, (0, 0, 0))
            return np.sum(contrast.mean(axis=1) * area)

        for code in CODES:
            with self.subTest(code=code):
                look = cm._LOOKS[code]
                self.assertLessEqual(visible(surface._upper, new, look),
                                     visible(cm._bodice, old, look))

    def test_thin_upper_straps_continue_over_changing_depth(self):
        y = np.linspace(1.230, 1.34, 451)
        for code, tip, height in [('010', .102, 1.365), ('023', .031, 1.348)]:
            u = .065 + (tip - .065) * (y - 1.230) / (height - 1.230)
            x = .14 * np.sin(u / .125)
            z = .082 + .055 * np.exp(-((y - 1.24) / .035) ** 2)
            p = arc(x, y, z)
            self.assertGreater(distance(surface.shade(code, p, p), cm.LIGHTSKIN_RGB[code]).min(), 25)

    def test_cuff_to_waist_continuity(self):
        for code in CODES:
            cuff = hosiery.LOOK[code].top
            if cuff is None:
                continue
            y = np.linspace(cuff - .001, .917, 467)[:, None]
            # Front/back, both legs. The old shell's lower limit was .770.
            p = arc([.068, -.068, .062, -.062], y,
                    (.085 + .012 * np.sin(23 * y)) * np.array([1, 1, -1, -1]))
            n = arc(np.zeros(len(p)), 0., np.sign(p[:, 2]))
            original = hosiery.shade(code, p, n)
            with self.subTest(code=code):
                self.assertGreater(distance(surface.shade(code, p, n), original).min(), 12)

    def test_one_leg_tape_reaches_the_outer_waist(self):
        p = arc([.117, -.117], np.linspace(.885, .932, 251)[:, None], .024)
        n = arc(.44 * np.sign(p[:, 0]), 0., np.sqrt(1. - .44 ** 2))
        p.flags.writeable = False
        for code in ('039y', '092', '092y', '100'):
            with self.subTest(code=code):
                out = surface.shade(code, p, n)
                original = hosiery.shade(code, p, n)
                self.assertGreater(distance(out[::2], cm.LIGHTSKIN_RGB[code]).min(), 35)
                # Both sides enter the same opaque waistband. Below it only
                # +X gets the tape, starting with the original cuff colour.
                before = p[:, 1] < .895
                left = (p[:, 0] < 0) & (p[:, 1] < .925)
                np.testing.assert_array_equal(out[before], original[before])
                np.testing.assert_array_equal(out[left], original[left])
                np.testing.assert_array_equal(out[-2], out[-1])
                np.testing.assert_array_equal(out[300], hosiery.LOOK[code].cuff)

    def test_stocking_sides_and_no_invented_skirt(self):
        # Sample well to either side of the lining. Under a separate
        # skirt, a thigh must still have its own leg material.
        # Include the outer meridian and the fabric inside the side slits.
        p, n = legs(np.linspace(.818, .896, 79)[:, None, None],
                    np.array([1.05, np.pi / 2])[:, None], [-1, 1])
        skirts = [code for code in CODES if cm._LOOKS[code].hem]
        self.assertEqual(len(skirts), 10)
        for code in skirts:
            with self.subTest(code=code):
                out = surface.shade(code, p, n)
                np.testing.assert_array_equal(out, hosiery.shade(code, p, n))
                old = cm.shade_adult(code, p, np.full(p.shape, 140, np.uint8))
                self.assertGreater(distance(old, out).max(), 30)
        # The strapless edition has neither extra trim nor a .770 cutoff.
        p = arc(.068, np.linspace(.74, .81, 25), .09)
        np.testing.assert_array_equal(surface.shade('044y', p, p), hosiery.shade('044y', p, p))

    def test_waist_follows_the_band_not_a_horizontal_cut(self):
        # .930 is above the centre but below the outer curve. For the
        # same y, check neutral back, intact belt and stocking foreground.
        p = arc([0., .15, .15], [.930, .951, .930], [-.095, .0, .0])
        n = arc([0., 1., 1.], 0., [-1., 0., 0.])
        out = surface.shade('044y', p, n)
        np.testing.assert_array_equal(out[0], cm.LIGHTSKIN_RGB['044y'])
        np.testing.assert_array_equal(out[2], hosiery.shade('044y', p, n)[2])
        self.assertGreater(np.linalg.norm(out[1].astype(float) - out[2]), 30)

    def test_join_and_meridian_are_covered(self):
        p = arc(np.linspace(-.012, .012, 13), np.linspace(.783, .861, 33)[:, None], .012)
        for code in ('031', '049', '093', '107', '163'):
            with self.subTest(code=code):
                self.assertGreater(distance(surface.shade(code, p, p),
                                            cm.LIGHTSKIN_RGB[code]).min(), 35)
        p = arc([0., -0.], np.linspace(.719, 1.412, 810)[:, None], -.109)
        out = surface.shade('097', p, p)
        np.testing.assert_array_equal(out[::2], out[1::2])


if __name__ == '__main__':
    unittest.main()
