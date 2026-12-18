"""Numerical checks for the three early everyday-dress passes in daywear.py."""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Z_FemaleGlamour'))
import daywear

YOUTH = ('025', '039', '048')
DRESS = {c: f'CD_{c}_Dress__Mat_Dress' for c in YOUTH}


def neutral(xyz, shade=140):
    return np.full(xyz.shape, shade, np.uint8)


def expected(color, x=0.):
    """Reproduce the shared epilogue: flank falloff + broad sheen, no fold."""
    c = np.asarray(color, np.float32)
    falloff = min(1., abs(x) / .14)
    c = c * (1. - .10 * falloff ** 2)
    sheen = .048 * (1. - falloff ** 4) * np.exp(-((abs(x) - .089) / .037) ** 2)
    return np.rint(c + (255. - c) * sheen)


def probe(code, x, y, z):
    xyz = np.array([[x, y, z]], np.float32)
    return daywear.shade(code, xyz, neutral(xyz))[0]


class ShadeDetailTests(unittest.TestCase):
    """Each new dye detail lands on its garment region with the exact tone."""

    def test_025_academy_pieces(self):
        np.testing.assert_array_equal(probe('025', 0., 1.23, .10), expected((48, 68, 110)))
        np.testing.assert_array_equal(probe('025', 0., 1.275, .10), expected((42, 60, 98)))
        np.testing.assert_array_equal(probe('025', .062, 1.05, .10), expected((96, 132, 178), .062))
        np.testing.assert_array_equal(probe('025', .30, 1.10, -.05), expected((60, 91, 145), .30))
        np.testing.assert_array_equal(probe('025', .03, .95, .10), expected((52, 78, 124), .03))
        np.testing.assert_array_equal(probe('025', .20, .53, .02), expected((140, 183, 220), .20))
        np.testing.assert_array_equal(probe('025', .08, .26, .03), expected((243, 239, 235), .08))
        np.testing.assert_array_equal(probe('025', .07, .10, .08), expected((56, 76, 114), .07))
        np.testing.assert_array_equal(probe('025', .07, .02, .08), expected((40, 56, 88), .07))

    def test_039_apprentice_pieces(self):
        np.testing.assert_array_equal(probe('039', .05, 1.20, .10), expected((243, 238, 250), .05))
        np.testing.assert_array_equal(probe('039', .112, 1.20, .10), expected((111, 86, 149), .112))
        np.testing.assert_array_equal(probe('039', .028, .90, .10), expected((111, 86, 149), .028))
        np.testing.assert_array_equal(probe('039', .12, 1.306, .09), expected((111, 86, 149), .12))
        np.testing.assert_array_equal(probe('039', 0., .80, .10), expected((96, 70, 124)))
        np.testing.assert_array_equal(probe('039', .40, 1.05, .0), expected((243, 238, 250), .40))
        np.testing.assert_array_equal(probe('039', .50, .97, .0), expected((170, 128, 90), .50))
        np.testing.assert_array_equal(probe('039', .08, .50, .0), expected((245, 242, 243), .08))
        np.testing.assert_array_equal(probe('039', .08, .20, .05), expected((98, 72, 90), .08))
        np.testing.assert_array_equal(probe('039', .08, .02, .05), expected((70, 50, 64), .08))

    def test_048_travel_pieces(self):
        np.testing.assert_array_equal(probe('048', 0., 1.36, .02), expected((20, 48, 44)))
        np.testing.assert_array_equal(probe('048', 0., 1.392, .02), expected((209, 182, 117)))
        np.testing.assert_array_equal(probe('048', 0., .85, .10), expected((20, 48, 44)))
        np.testing.assert_array_equal(probe('048', .38, 1.10, .0), expected((30, 62, 55), .38))
        np.testing.assert_array_equal(probe('048', 0., 1.02, -.10), expected((90, 63, 44)))
        np.testing.assert_array_equal(probe('048', 0., 1.02, .10), expected((196, 168, 105)))
        np.testing.assert_array_equal(probe('048', .16, .99, .02), expected((152, 110, 70), .16))
        np.testing.assert_array_equal(probe('048', .08, .40, .0), expected((54, 57, 48), .08))
        np.testing.assert_array_equal(probe('048', .08, .10, .05), expected((96, 70, 50), .08))
        np.testing.assert_array_equal(probe('048', .08, .02, .05), expected((66, 48, 36), .08))

    def test_opacity_probes_unchanged(self):
        xyz = np.array([[0., 1.14, .11], [.14, 1.14, 0.], [0., 1.14, -.11]], np.float32)
        styles = {'025': (153, 198, 231), '039': (193, 172, 221), '048': (31, 78, 66)}
        for code, dye in styles.items():
            out = daywear.shade(code, xyz, neutral(xyz))
            np.testing.assert_array_equal(out[[0, 2]], np.tile(dye, (2, 1)))
            np.testing.assert_array_equal(out[1], np.rint(.9 * np.asarray(dye)))

    def test_rejects_unknown_and_foreign(self):
        xyz = np.zeros((1, 3), np.float32)
        for bad in ('010', '025y', '033', '025x', '999', ''):
            with self.assertRaises(KeyError):
                daywear.shade(bad, xyz, neutral(xyz))
            np.testing.assert_array_equal(
                daywear._displace(bad, DRESS['025'], np.zeros((4, 3), 'f')),
                np.zeros((4, 3), 'f'))
            self.assertEqual(daywear.sculpt(None, None, None, bad, None, None, []), {})

    def test_empty_inputs(self):
        empty = np.zeros((0, 3), np.float32)
        out = daywear.shade('048', empty, empty.astype(np.uint8))
        self.assertEqual(out.shape, (0, 3))
        self.assertEqual(out.dtype, np.uint8)
        np.testing.assert_array_equal(daywear._displace('025', DRESS['025'], empty), empty)


class DisplaceTests(unittest.TestCase):
    """Physical refinements: bounded, welded-safe, covering."""

    def cloud(self, ny=40, nt=72, y0=.40, y1=1.44):
        t, y = np.broadcast_arrays(np.linspace(-np.pi, np.pi, nt),
                                   np.linspace(y0, y1, ny)[:, None])
        r = np.where(y < 1.0, .24, .14)
        return np.column_stack(((r * np.sin(t)).ravel(), y.ravel(), (r * np.cos(t)).ravel()))

    def test_bounded_and_deterministic(self):
        p = self.cloud()
        names = {
            '025': (DRESS['025'], 'CD_025_PartsA__Mat_Dress', 'CD_025_PartsB__Mat_Dress',
                    'ShadowModel__Mat_Dress'),
            '039': (DRESS['039'], 'ShadowModel__Mat_Dress'),
            '048': (DRESS['048'], 'ShadowModel__Mat_Dress'),
        }
        for code, shapes in names.items():
            for name in shapes:
                with self.subTest(code=code, name=name):
                    dp = daywear._displace(code, name, p)
                    self.assertEqual(dp.shape, p.shape)
                    self.assertTrue(np.isfinite(dp).all())
                    self.assertLessEqual(np.abs(dp).max(), .035)
                    np.testing.assert_array_equal(dp, daywear._displace(code, name, p))

    def test_welded_verts_move_together(self):
        p = self.cloud()
        twin = np.vstack((p, p[::7]))
        for code in YOUTH:
            dp = daywear._displace(code, DRESS[code], twin)
            np.testing.assert_allclose(dp[len(p):], dp[:len(p)][::7], atol=1e-7)

    def test_hems_never_rise(self):
        # Coverage: no displacement may shorten the garment at its hem.
        p = self.cloud(y0=.30, y1=.72)
        for code in YOUTH:
            dp = daywear._displace(code, DRESS[code], p)
            self.assertLessEqual(dp[:, 1].max(), 1e-6, code)
            moved = p + dp
            self.assertLessEqual(moved[:, 1].min(), p[:, 1].min() + 1e-6, code)

    def test_pleats_have_both_sides(self):
        # Real folds push cloth both inward and outward at the hem.
        p = self.cloud(y0=.50, y1=.62)
        for code in YOUTH:
            dp = daywear._displace(code, DRESS[code], p)
            radial = (dp[:, [0, 2]] * np.c_[p[:, 0], p[:, 2]]).sum(1) / np.maximum(
                np.hypot(p[:, 0], p[:, 2]), 1e-4)
            self.assertGreater(radial.max(), .002, code)
            self.assertLess(radial.min(), -.002, code)

    def test_collar_and_torso_unmoved(self):
        # No field reaches the neck opening or the plain midriff.
        p = self.cloud(y0=1.10, y1=1.44)
        collar = p[(np.abs(p[:, 0]) < .10) & (p[:, 1] > 1.40)]
        for code in YOUTH:
            self.assertFalse(np.abs(daywear._displace(code, DRESS[code], collar)).any(), code)
        midriff = p[(np.abs(p[:, 1] - 1.14) < .02) & (np.hypot(p[:, 0], p[:, 2]) < .145)]
        for code in YOUTH:
            self.assertFalse(np.abs(daywear._displace(code, DRESS[code], midriff)).any(), code)

    def test_vertex_normals(self):
        p = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1], [0, .01, .5]], np.float32)
        f = np.array([[0, 1, 3], [0, 3, 2]])
        n = daywear._vertex_normals(p, f, len(p))
        self.assertTrue((np.abs(np.linalg.norm(n, axis=1) - 1) < 1e-5).all())
        self.assertGreater(abs(n[3, 1]), .9)


if __name__ == '__main__':
    unittest.main()
