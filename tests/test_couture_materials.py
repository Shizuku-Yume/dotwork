"""Run directly; add --sheets DIR to render two 31-design inspection sheets."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import re
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'Z_FemaleGlamour'))
import couture_materials as cm
import daywear
import make_female_glamour as glamour

FORMAL = set('033 036 044'.split())
OPEN = cm.ADULT_CODES - FORMAL
YOUTH = ('025', '039', '048')
ALL = sorted(cm.ADULT_CODES | cm.YOUTH_CODES)


def surface(theta, heights):
    """Elliptic cylinder in metres, z > 0 to the front, y from the floor."""
    t, y = np.broadcast_arrays(np.asarray(theta, np.float32), np.asarray(heights, np.float32))
    return np.column_stack((.14 * np.sin(t.ravel()), y.ravel(), .11 * np.cos(t.ravel())))


def neutral(xyz, shade=140):
    return np.full(xyz.shape, shade, np.uint8)


def color(dye):
    return np.array(list(bytes.fromhex(dye)))


class MaterialTests(unittest.TestCase):
    def test_roster_skin_and_unknown_ids(self):
        audit = json.loads((ROOT / 'data/model_geometry_audit.json').read_text(encoding='utf-8'))
        self.assertEqual(set(ALL), set(audit))
        self.assertEqual({k for k, v in audit.items() if v['is_minor_p1']}, cm.YOUTH_CODES)
        self.assertEqual(set(ALL), set(cm.LIGHTSKIN_RGB))
        summary = (ROOT / 'data/model_summary.txt').read_text(encoding='utf-8')
        for line in summary.splitlines()[1:]:
            code, _, minor, tone, *_ = line.split('|')
            self.assertEqual(cm.LIGHTSKIN_RGB[code], tuple(json.loads(tone)), code)
            self.assertEqual(cm.LIGHTSKIN_RGB[code], tuple(audit[code]['lightskin_rgb']), code)
            self.assertEqual(minor == '1', code in cm.YOUTH_CODES, code)
        self.assertEqual(daywear.CODES, YOUTH)
        self.assertEqual(cm.YOUTH_CODES, frozenset(YOUTH))
        xyz = surface(0., 1.21)
        for fn in (cm.shade_adult, cm.shade_brief, daywear.shade):
            wrong = YOUTH if fn != daywear.shade else cm.ADULT_CODES
            for code in [*wrong, '025x', '033yy', '999', '']:
                with self.subTest(fn=fn.__name__, code=code), self.assertRaises(KeyError):
                    fn(code, xyz, neutral(xyz))

    def test_cylinder_and_noise(self):
        # Full wrap, 2 mm vertically and about 2 mm around the cylinder.
        h, w = 331, 400
        xyz = surface(np.arange(w) * (2 * np.pi / w), np.linspace(.72, 1.38, h)[:, None])
        rgb = neutral(xyz)
        for code in ALL:
            fns = (daywear.shade,) if code in YOUTH else (cm.shade_adult, cm.shade_brief)
            for fn in fns:
                with self.subTest(code=code, shader=fn.__name__):
                    out = fn(code, xyz, rgb)
                    self.assertEqual(out.shape, rgb.shape)
                    self.assertEqual(out.dtype, np.uint8)
                    self.assertTrue(0 < out.min() and out.max() < 255)
                    self.assertGreater(np.ptp(out.astype(np.float32), axis=0).max(), 8.)
                    # Bounded high-frequency curvature in both directions.
                    # Isolated piping is allowed, repeated grids are not.
                    grid = out.astype(np.float32).reshape(h, w, 3)
                    for axis in (0, 1):
                        curvature = np.abs(np.diff(grid, n=2, axis=axis)).max(2)
                        self.assertLess(np.mean(curvature > 14), .065)
                    # Repainting the same texels as a scattered UV batch must
                    # not shift folds, seams or either side of the cylinder.
                    order = np.arange(117, len(xyz), 421)
                    np.testing.assert_array_equal(fn(code, xyz[order], rgb[order]), out[order])
        np.testing.assert_array_equal(rgb, neutral(xyz))

    def test_v2_roster_and_rendered_contrast(self):
        spec = (ROOT / 'docs/V2_REWORK_SPEC.md').read_text(encoding='utf-8')
        rows = re.findall(r'^\| `([0-9a-z ]+)` ', spec.split('### B2.')[1], flags=re.M)
        codes = [c for row in rows for c in row.split()]
        self.assertCountEqual(codes, cm.ADULT_CODES)
        audit = json.loads((ROOT / 'data/v2_rejection_audit.json').read_text())
        self.assertEqual(set(audit), cm.ADULT_CODES)
        self.assertEqual(len(cm.ADULT_CODES), 59)
        self.assertEqual(len({look.main for look in cm._LOOKS.values()}), 59)
        # Probe the actual upper and the separate panel, not just the swatch.
        p = surface([.075 / .125, 0.], [1.204, .866])
        for code in sorted(cm.ADULT_CODES):
            with self.subTest(code=code):
                if 'CD_'+code in glamour.STOCK_BODIES:
                    self.assertNotIn('CD_'+code, glamour.PERSONAL)
                    self.assertNotIn('HD_'+code, glamour.evening.COSMETICS)
                    self.assertEqual(cm.LIGHTSKIN_RGB[code], (88,69,62) if code.startswith('114') else (128,113,103))
                    continue
                look = cm._LOOKS[code]
                body = cm.shade_adult(code, p, neutral(p))[0]
                panel = cm.shade_brief(code, p, neutral(p))[1]
                for dye in (look.main, look.lining):
                    self.assertLess(color(dye).mean(), 95)
                    self.assertGreater(np.linalg.norm(color(dye) - cm.LIGHTSKIN_RGB[code]), 115)
                for painted in (body, panel):
                    delta = painted.astype(float) - cm.LIGHTSKIN_RGB[code]
                    self.assertGreater(np.linalg.norm(delta), 72)
                    self.assertLess(painted.mean(), 115)
                if code not in FORMAL:
                    s = cm._Surface(p, neutral(p))
                    np.testing.assert_array_equal(body, cm._bytes(cm._textile(s, look.main, look.fabric))[0])
                    np.testing.assert_array_equal(panel, cm._bytes(cm._textile(s, look.lining, look.lining_fabric))[1])

    def test_opaque_ceremonial_panels_and_empty_tiles(self):
        cylinder = surface(np.linspace(-np.pi, np.pi, 93), np.linspace(.72, 1.38, 113)[:, None])
        rgb = neutral(cylinder)
        self.assertEqual({c for c, look in cm._LOOKS.items() if isinstance(look, cm._Formal)}, FORMAL)
        self.assertEqual(len({cm._LOOKS[c].motif for c in FORMAL}), len(FORMAL))
        for code in sorted(FORMAL):
            with self.subTest(code=code):
                shell = cm.shade_adult(code, cylinder, rgb)
                np.testing.assert_array_equal(shell, cm.shade_adult(code, cylinder, rgb, (24, 166, 231)))
                np.testing.assert_array_equal(shell, cm.shade_brief(code, cylinder, rgb))
                self.assertGreater(np.ptp(shell.astype(float), axis=0).max(), 38.)
        for code in ALL:
            fns = (daywear.shade,) if code in YOUTH else (cm.shade_adult, cm.shade_brief)
            for fn in fns:
                empty = fn(code, cylinder[:0], rgb[:0])
                self.assertEqual(empty.shape, (0, 3))
                self.assertEqual(empty.dtype, np.uint8)

    @staticmethod
    def _swatch(code, arc_mm, height_mm, back=False):
        """Opaque dress RGB at signed arc and height, both measured in mm."""
        theta = np.asarray(arc_mm) / 125
        xyz = surface(np.pi - theta if back else theta, np.asarray(height_mm) / 1000)
        return cm.shade_adult(code, xyz, neutral(xyz)).astype(float)

    def test_wine_revers_lacing_and_fan(self):
        self.assertEqual(cm._LOOKS['033'].fabric, 'velvet')
        # Two crossed strands meet, then separate off the centre line.
        for height in (1052, 1088, 1124):
            front = self._swatch('033', [0, 20, 0, 20], [height] * 2 + [height + 10] * 2)
            np.testing.assert_array_equal(front[:, 1] > 100, [True, False, False, True])
            self.assertLess(self._swatch('033', 0, height, back=True)[0, 1], 50)
        # The notch cuts into the widening revers. The gilt fan binding
        # opens towards the hem; folded gores must exist inside it.
        arc = np.arange(181)
        lapel = [arc[self._swatch('033', arc, h)[:, 1] > 80][-1] for h in (1250, 1265, 1290)]
        self.assertLess(lapel[1], lapel[0] - 12)
        self.assertGreater(lapel[2], lapel[1] + 40)
        edges = []
        for height in (970, 822):
            fan = self._swatch('033', arc, height)
            edges.append(arc[fan[:, 1] > 80][0])
            bright = fan[:edges[-1], 0] > 90
            self.assertEqual(np.count_nonzero(bright[1:] & ~bright[:-1]), 3)
        self.assertGreater(edges[1], edges[0] * 1.8)

    def test_taro_ribbon_and_tiered_lips(self):
        # Cream loops and knot, with two separate tails below. No bow on
        # the reverse, where the scalloped yoke must continue.
        knot = self._swatch('036', [-49, 0, 49], 1245)
        self.assertTrue((knot[:, 1] > 160).all())
        self.assertLess(self._swatch('036', 0, 1245, back=True)[0, 1], 140)
        tails = self._swatch('036', [-49, 0, 49], 1170)
        np.testing.assert_array_equal(tails[:, 1] > 175, [True, False, True])
        # Measure actual flounce crests along two columns, not the palette.
        heights = np.arange(520, 965)
        lips = []
        for arc in (0, 40):
            bright = self._swatch('036', arc, heights)[:, 1] > 163
            starts = heights[1:][bright[1:] & ~bright[:-1]]
            self.assertEqual(len(starts), 4)
            self.assertGreater(np.diff(starts).min(), 90)
            lips.append(starts)
        self.assertTrue((lips[1] - lips[0] > 22).all())

    def test_jade_bias_leaves_and_woven_sash(self):
        # The bias rises across the front rather than mirroring the two halves.
        edge = self._swatch('044', [-95, 0, 95, -95, 95], [1080, 1144, 1208, 1208, 1080])
        np.testing.assert_array_equal(edge[:, 0] > 120, [True, True, True, False, False])
        leaves = self._swatch('044', [-80, -50, -20, 0, 33], 787)
        np.testing.assert_array_equal(leaves[:, 0] > 95, [True, False, True, False, True])
        heights = np.arange(940, 1070)
        gilt = self._swatch('044', 0, heights)[:, 0] > 115
        edges = heights[1:][gilt[1:] & ~gilt[:-1]]
        self.assertEqual(len(edges), 4)
        self.assertGreater(edges[-1] - edges[0], 95)
        weave = self._swatch('044', np.arange(-110, 111), 1009)[:, 0] > 95
        self.assertGreaterEqual(np.count_nonzero(weave[1:] & ~weave[:-1]), 6)

    def test_formal_fold_response_and_wrap(self):
        levels = np.linspace(.50, 1.38, 301)[:, None]
        axes = np.arange(5) * np.pi / 2
        for code in sorted(FORMAL):
            with self.subTest(code=code):
                # Across both meridians and side joins, including the bias.
                left, right = [surface(axes + d, levels) for d in (-1e-6, 1e-6)]
                np.testing.assert_allclose(cm.shade_adult(code, left, neutral(left)),
                                           cm.shade_adult(code, right, neutral(right)), atol=1)
                sample = surface(np.linspace(-np.pi, np.pi, 97), levels)
                dark, mid, light = [cm.shade_adult(code, sample, neutral(sample, v))
                                    for v in (26, 140, 232)]
                self.assertTrue((dark < mid).all() and (mid < light).all())
                with self.assertRaises(KeyError):
                    cm._formal(cm._Surface(sample[:1], mid[:1]),
                               replace(cm._LOOKS[code], motif='unknown'))

    def test_skin_and_override(self):
        # Back opening away from the clasp; thigh below the 770 mm tape.
        theta = np.linspace(-.71, .71, 79)
        xyz = np.vstack([surface(np.pi + theta, 1.088), surface(np.pi + theta, 1.245),
                         surface(theta, .752), surface(theta, 1.380)])
        for code in sorted(OPEN):
            with self.subTest(code=code):
                for tone in (cm.LIGHTSKIN_RGB[code], (111, 171, 192)):
                    out = cm.shade_adult(code, xyz, neutral(xyz), tone)
                    self.assertLessEqual(np.abs(out.astype(float) - tone).max(), 6)
                default = cm.shade_adult(code, xyz, neutral(xyz))
                np.testing.assert_array_equal(default, cm.shade_adult(code, xyz, neutral(xyz),
                                                                      cm.LIGHTSKIN_RGB[code]))

    def test_measured_mesh_and_opaque_layers(self):
        sheer = {c: cm._LOOKS[c] for c in OPEN if cm._LOOKS[c].sheer < 1.}
        self.assertEqual(set(sheer), set('010 021 021x 024 024y 025y 031 031y 034 034y 037 037y '
                                        '052 052y 091 091y 100 107 107q 113 145 163'.split()))
        p = surface(np.linspace(0., np.pi / 2, 151), 1.227)
        s = cm._Surface(p, neutral(p))
        black, white = np.zeros_like(p), np.full_like(p, 255.)
        for code, look in sorted(sheer.items()):
            with self.subTest(code=code):
                self.assertTrue(.30 <= look.sheer <= .48)
                transmittance = (cm._veil(s, look, white) - cm._veil(s, look, black)) / 255.
                expected = (1. - look.sheer) * (1. - .42 * s.rim)
                np.testing.assert_allclose(transmittance, np.repeat(expected[:, None], 3, axis=1),
                                           atol=2e-6)
                self.assertTrue((np.diff(transmittance[:, 0]) <= 1e-6).all())
                # One visible mesh sample in every look plus two opaque
                # samples. Only the first may change with the underlying tone.
                u, y = .016, 1.264
                if look.neckline == 'sheer_bodysuit':
                    u, y = .105, 1.065
                elif look.accent == 'waist':
                    u, y = .095, 1.036
                elif look.accent == 'mandarin':
                    u, y = .122, 1.205
                elif look.neckline == 'underboob':
                    u, y = .141, 1.229
                xyz = surface(np.array([u, .080, 0.]) / .125, [y, 1.204, .866])
                a = cm.shade_adult(code, xyz, neutral(xyz), (220, 204, 189)).astype(float)
                b = cm.shade_adult(code, xyz, neutral(xyz), (60, 44, 29)).astype(float)
                t = (1. - look.sheer) * (1. - .42 * cm._Surface(xyz, neutral(xyz)).rim[0])
                np.testing.assert_allclose(a[0] - b[0], t * 160, atol=1.)
                np.testing.assert_array_equal(a[1:], b[1:])

    def test_upper_patterns_and_cutouts(self):
        shapes = {cm._LOOKS[c].neckline for c in OPEN}
        self.assertEqual(shapes, {'micro_bra', 'underboob', 'deep_sling', 'keyhole_open',
                                  'harness_corset', 'sheer_bodysuit'})

        def contrast(code, u, height):
            x = surface(np.asarray(u) / .125, height)
            out = cm.shade_adult(code, x, neutral(x))
            return np.linalg.norm(out.astype(float) - cm.LIGHTSKIN_RGB[code], axis=1)

        # Each line samples a feature and a neighbouring opening.
        for code, arc, height, empty in (
            ('023', [.065, .065, .065, .065], [1.205, 1.115, 1.04, 1.29], [0, 1, 1, 1]),
            ('036y', [.065, .065, .065], [1.21, 1.17, 1.08], [0, 1, 1]),
            ('049', [0., 0., .072, .125], [1.025, 1.068, 1.20, 1.20], [0, 1, 0, 1]),
            ('022', [0., 0., .046], [1.288, 1.125, 1.052], [0, 1, 0]),
            ('021', [.069, .140, .265], [1.06, 1.007, 1.228], [0, 0, 1]),
        ):
            np.testing.assert_array_equal(contrast(code, arc, height) < 8, empty, err_msg=code)
        for code in ('027', '027y', '100', '107', '107q'):
            with self.subTest(code=code):
                span = np.linspace(-.08, .08, 321)
                width = (contrast(code, span, 1.172) < 8).sum() * .0005
                self.assertTrue(.110 <= width <= .136, width)
                heights = np.linspace(1., 1.30, 301)
                length = (contrast(code, 0., heights) < 8).sum() * .001
                self.assertTrue(.195 <= length <= .214, length)
                np.testing.assert_array_equal(contrast(code, 0., [1.041, 1.176, 1.289]) < 8,
                                              [False, True, False])
        # The off-centre cross is a real difference between the shoulders.
        left, right = contrast('097', [-.041, .041], 1.254)
        self.assertGreater(abs(left - right), 60)
        for cut, depth in [('plunge', 1.07), ('halter', 1.06)]:
            x = surface([0, 0, np.pi / 2, np.pi], [depth + .025, 1.184, 1.104, 1.012])
            d = cm._upper(cm._Surface(x, neutral(x)), replace(cm._LOOKS['049'], neckline=cut))
            self.assertTrue((d < 0.).all())

    def test_back_cuts_waistband_and_garters(self):
        def panel(code, x, height, back=True):
            theta = np.arcsin(np.asarray(x) / .14)
            p = surface(np.pi - theta if back else theta, height)
            rgb = cm.shade_brief(code, p, neutral(p))
            return np.linalg.norm(rgb.astype(float) - cm.LIGHTSKIN_RGB[code], axis=1)

        for code in sorted(OPEN):
            with self.subTest(code=code):
                look = cm._LOOKS[code]
                self.assertEqual(look.garters, code != '044y')
                # Same waist and centre coordinates on both entry points.
                sample = surface([0., np.pi, np.pi / 2, np.pi / 2], [.854, .854, .854, .95])
                p = cm.shade_brief(code, sample, neutral(sample))
                open_area = np.linalg.norm(p.astype(float) - cm.LIGHTSKIN_RGB[code], axis=1) < 8
                np.testing.assert_array_equal(open_area, [False, False, True, False])
                if not look.hem:
                    np.testing.assert_array_equal(p, cm.shade_adult(code, sample, neutral(sample)))
                strong = panel(code, np.linspace(-.056, .056, 449), .855) > 16
                width = strong.sum() * .25
                if look.back_cut == 'thong':
                    self.assertTrue(24. <= width <= 32., width)
                else:
                    self.assertEqual(look.back_cut, 'cheeky')
                    self.assertTrue(94. <= width <= 112., width)
                band = np.linspace(.93, .975, 451)
                edge = surface(np.pi / 2, band)
                d = np.linalg.norm(cm.shade_brief(code, edge, neutral(edge)).astype(float)
                                   - cm.LIGHTSKIN_RGB[code], axis=1)
                self.assertTrue(11 <= (d > 16).sum() * .1 <= 14.5)
                for back, x in ((False, .068), (True, .062)):
                    for sign in (-1, 1):
                        span = np.linspace(-.010, .010, 201) + sign * x
                        mm = (panel(code, span, .785, back) > 16).sum() * .1
                        self.assertAlmostEqual(mm, 8. if look.garters else 0., delta=.7)
                        levels = [.761, .778, .797, .828]
                        strap = panel(code, sign * x, levels, back)
                        np.testing.assert_array_equal(strap > 16., [False] + [look.garters] * 3)

        x = surface([np.pi, np.pi, np.pi / 2, np.pi / 2], [.790, .835, .827, .95])
        s = cm._Surface(x, neutral(x))
        high = replace(cm._LOOKS['044y'], back_cut='high_v')
        under = cm._brief(s, high, cm.LIGHTSKIN_RGB['044y'])
        d = np.linalg.norm(under - cm.LIGHTSKIN_RGB['044y'], axis=1)
        np.testing.assert_array_equal(d > 12., [False, True, False, True])

    def test_overlay_slits_and_bias(self):
        minis = {c for c in OPEN if cm._LOOKS[c].hem}
        self.assertEqual(minis, set('021 021x 034 034y 093 093y 107 107q 145 163'.split()))
        for code in sorted(minis):
            with self.subTest(code=code):
                look = cm._LOOKS[code]
                self.assertIn(look.hem, (.80, .81))
                sides = surface([-np.pi / 2, np.pi / 2], .864)
                rgb = neutral(sides)
                colors = cm.shade_adult(code, sides, rgb)
                panel = cm.shade_brief(code, sides, rgb)
                openings = [look.slit in ('both', 'left'), look.slit in ('both', 'right')]
                np.testing.assert_array_equal((colors == panel).all(1), openings)
                # No central tongue of lining protrudes below the hem.
                lip = surface([0., np.pi], look.hem - .001)
                np.testing.assert_allclose(cm.shade_adult(code, lip, neutral(lip)),
                                           np.tile(cm.LIGHTSKIN_RGB[code], (2, 1)), atol=6)
                hem = surface([0., np.pi], look.hem - .011)
                np.testing.assert_array_equal(cm.shade_adult(code, hem, neutral(hem)),
                                              cm.shade_brief(code, hem, neutral(hem)))
        xy = surface([-.84, .84], .810)
        dye = cm.shade_adult('093', xy, neutral(xy)).astype(float)
        self.assertGreater(np.linalg.norm(dye[0] - dye[1]), 90.)

    def test_folds_piping_and_reflection_profiles(self):
        xyz = surface(.080 / .125, 1.204)
        for code in ALL:
            shade = daywear.shade if code in YOUTH else cm.shade_adult
            dark, normal, light = [shade(code, xyz, neutral(xyz, level)).mean()
                                   for level in (25, 140, 239)]
            self.assertLess(dark, normal, code)
            self.assertLess(normal, light, code)
        # Resolve both highlights on a transverse profile of actual cloth.
        arc = np.linspace(.031, .107, 601)
        body = surface(arc / .125, 1.190)
        s = cm._Surface(body, neutral(body))
        for code in ('050', '022', '114'):
            dye = cm.shade_adult(code, body, neutral(body)).astype(float)
            high = dye.mean(1) > np.median(dye.mean(1)) + 30.
            self.assertEqual(np.count_nonzero(np.diff(high.astype(int)) == 1), 2, code)
            base = color(cm._LOOKS[code].main) * (.82 - .24 * s.rim[:, None])
            shine = (.56 * np.exp(-((s.ridge - .063) / .007) ** 2)
                     + .30 * np.exp(-((s.ridge - .100) / .0045) ** 2))
            np.testing.assert_allclose(dye, base + (255. - base) * shine[:, None], atol=1.)
        velvet = cm._textile(s, '521126', 'velvet').mean(1)
        silk = cm._textile(s, '521126', 'silk').mean(1)
        self.assertLess(np.ptp(velvet), .6 * np.ptp(silk))
        edge = surface(0., np.arange(.801, .813, .0001))
        trim = cm.shade_brief('050', edge, neutral(edge)).astype(float)
        near = np.linalg.norm(trim - color(cm._LOOKS['050'].trim) * .94, axis=1) < 15
        self.assertTrue(1. <= near.sum() * .1 <= 3.)

    def test_back_axis_and_scallop_clearance(self):
        # A +/-0 texel on the back meridian must not alias a front cross.
        meridian = surface(np.pi, np.linspace(1.18, 1.31, 261))
        meridian[:, 0] = 0.
        for code in ('022', '097', '114'):
            shades = cm.shade_adult(code, meridian, neutral(meridian)).astype(float)
            self.assertLessEqual(np.abs(shades - cm.LIGHTSKIN_RGB[code]).max(), 6.)
        for code in ('091', '091y', '163'):
            for theta in (np.arcsin(.068 / .14), np.pi - np.arcsin(.062 / .14)):
                y = np.linspace(.78, .838, 59)
                x = .14 * np.sin(theta)
                p = surface(np.arcsin((x + np.linspace(-.006, .006, 121)) / .14), y[:, None])
                if theta > np.pi / 2:
                    p[:, 2] *= -1
                shades = cm.shade_brief(code, p, neutral(p)).astype(float)
                delta = np.linalg.norm(shades - cm.LIGHTSKIN_RGB[code], axis=1)
                widths = (delta.reshape(len(y), -1) > 16).sum(1) * .1
                self.assertLessEqual(np.max(np.abs(widths - 8)), .7)
                self.assertLessEqual(np.ptp(widths), .3)

    def test_extreme_input_and_no_seam_dependence(self):
        xyz = surface(np.linspace(-np.pi, np.pi, 131), np.linspace(.725, 1.406, 97)[:, None])
        x0 = xyz.copy()
        rgb = np.resize(np.array([[0, 0, 0], [255, 255, 255], [231, 97, 42]], np.uint8), xyz.shape)
        orig = rgb.copy()
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            for code in sorted(cm.ADULT_CODES):
                for fn in (cm.shade_adult, cm.shade_brief):
                    with self.subTest(code=code, shader=fn.__name__):
                        full = fn(code, xyz, rgb)
                        for run in (slice(None, None, 7), slice(None, None, -17)):
                            np.testing.assert_array_equal(fn(code, xyz[run], rgb[run]), full[run])
                        self.assertTrue(np.isfinite(full).all())
        np.testing.assert_array_equal(xyz, x0)
        np.testing.assert_array_equal(rgb, orig)

    def test_daywear_is_opaque(self):
        xyz = surface([0., np.pi / 2, np.pi], 1.14)
        styles = {'025': (153, 198, 231), '039': (193, 172, 221), '048': (31, 78, 66)}
        for code, dye in styles.items():
            out = daywear.shade(code, xyz, neutral(xyz))
            np.testing.assert_array_equal(out[[0, 2]], np.tile(dye, (2, 1)))
            np.testing.assert_array_equal(out[1], np.rint(.9 * np.asarray(dye)))
            self.assertTrue((out[1] < out[0]).all())


def render_sheets(folder):
    """Supersampled, unrolled inspection swatches; not character renders."""
    from PIL import Image, ImageDraw, ImageFont

    folder.mkdir(parents=True, exist_ok=True)
    paper, ink, muted, line = '#eeeef2', '#231c34', '#5f5e72', '#dedde5'
    tiny = ImageFont.load_default(size=13)
    small = ImageFont.load_default(size=15)
    label = ImageFont.load_default(size=20)
    heading = ImageFont.load_default(size=34)
    dye = {'025': '99c6e7', '039': 'c1acdd', '048': '1f4e42'}
    slab_w, slab_h, scale = 172, 290, 2
    tw, th = slab_w * scale, slab_h * scale
    theta = ((np.arange(tw) + .5) / tw - .5) * np.pi
    angles = np.r_[theta, theta + np.pi]
    levels = 1.38 - (np.arange(th)[:, None] + .5) * .66 / th
    full = surface(angles, levels)
    panel = surface(angles, np.linspace(.976, .754, 168)[:, None])

    def swatch(shader, code, coords, height):
        out = shader(code, coords, neutral(coords)).reshape(-1, 2 * tw, 3)
        return Image.fromarray(out).resize((2 * slab_w, height), Image.Resampling.LANCZOS)

    for page, letter in enumerate('ab'):
        sheet = Image.new('RGB', (8 * 380 + 64, 4 * 495 + 154), paper)
        draw = ImageDraw.Draw(sheet)
        draw.text((40, 29), 'TRACK B    /    MATERIAL ATLAS    +    V2', ink, font=heading)
        draw.text((40, 79), 'BIND SPACE     0.72 - 1.38 m      /      FRONT + BACK      /      '
                  'UNROLLED ELLIPTIC CYLINDER      /      INPUT RGB 140', muted, font=small)
        draw.text((sheet.width - 40, 32), f'{letter.upper()}    {page*31+1:02d} - {page*31+31:02d}   /   62',
                  ink, font=heading, anchor='ra')
        for j, code in enumerate(ALL[page * 31:page * 31 + 31]):
            col, row = j % 8, j // 8
            x, y = 32 + col * 380, 118 + row * 495
            draw.rounded_rectangle((x, y, x + 368, y + 482), 12, fill='#ffffff', outline=line)
            draw.text((x + 12, y + 11), code, ink, font=label)
            if code in YOUTH:
                shader, name, tone = daywear.shade, 'DAYWEAR', dye[code]
                desc = 'UNCHANGED   /   OPAQUE DAY DRESS'
            else:
                look = cm._LOOKS[code]
                shader, name, tone = cm.shade_adult, look.fabric.upper().replace('_', ' '), look.main
                if isinstance(look, cm._Formal):
                    desc = 'CEREMONIAL   /   ' + look.motif.upper()
                else:
                    desc = look.neckline.upper().replace('_', ' ') + '   /   ' + look.back_cut.upper()
                    if look.sheer < 1.:
                        desc += f'   /   MESH {look.sheer:.2f}'
            draw.text((x + 75, y + 15), name, muted, font=small)
            draw.rounded_rectangle((x + 246, y + 14, x + 269, y + 29), 4, fill='#' + tone)
            draw.text((x + 356, y + 15), '#' + tone.upper(), ink, font=small, anchor='ra')
            sheet.paste(swatch(shader, code, full, slab_h), (x + 12, y + 46))
            if code in YOUTH:
                draw.text((x + 12, y + 382), 'NO DONOR PANEL', muted, font=small)
            else:
                sheet.paste(swatch(cm.shade_brief, code, panel, 83), (x + 12, y + 347))
            draw.rectangle((x + 183, y + 46, x + 184, y + 430), fill='white')
            draw.text((x + 12, y + 451), desc, muted, font=tiny)
        x, y = 32 + 7 * 380, 118 + 3 * 495
        draw.rounded_rectangle((x, y, x + 368, y + 482), 12, fill=ink)
        draw.text((x + 24, y + 28), 'READING THE ATLAS', 'white', font=label)
        for k, text in enumerate(('LEFT     Front, centred on +Z', 'RIGHT   Back, centred on -Z',
                                  '', 'TOP       Full garment surface', 'STRIP    Donor panel, 0.754 - 0.976 m',
                                  '', 'MESH    Fabric opacity at normal incidence',
                                  'Ceremonial panels are fully opaque.', 'Daywear has no donor panel.',
                                  '', 'Synthetic material samples only.', 'Not an in-game mesh preview.')):
            draw.text((x + 24, y + 83 + k * 29), text, '#e9e7f4', font=small)
        path = folder / f'materials-sheet-{letter}-v2.png'
        sheet.save(path)
        with Image.open(path) as check:
            check.verify()
        print(f'{path.name}: {sheet.width}x{sheet.height}, 31 front/back pairs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    parser.add_argument('--sheets', type=Path)
    args, rest = parser.parse_known_args()
    suite = unittest.main(argv=[sys.argv[0], *rest], exit=False)
    if not suite.result.wasSuccessful():
        raise SystemExit(1)
    if args.sheets:
        render_sheets(args.sheets)
