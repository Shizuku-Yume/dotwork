"""Run directly; add --sheets DIR to render two 31-design inspection sheets."""
import argparse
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

CLOSED: set[str] = set()
YOUTH = ('025', '039', '048')
ALL = sorted(cm.ADULT_CODES | cm.YOUTH_CODES)


def surface(theta, heights):
    """Elliptic cylinder in metres, z > 0 to the front, y from the floor."""
    t, y = np.broadcast_arrays(np.asarray(theta, np.float32), np.asarray(heights, np.float32))
    return np.column_stack((.14 * np.sin(t.ravel()), y.ravel(), .11 * np.cos(t.ravel())))


def neutral(xyz, shade=140):
    return np.full(xyz.shape, shade, np.uint8)


def planned_dyes():
    table = {}
    for line in (ROOT / 'docs/PLAN.md').read_text(encoding='utf-8').splitlines():
        fields = line.split('|')
        if len(fields) != 8:
            continue
        dyes = re.findall(r'#([0-9a-fA-F]{6})', fields[5])
        for code in re.findall(r'`(\d{3}[a-z]?)`', fields[1]):
            if code in table:
                raise ValueError(f'duplicate design {code}')
            table[code] = dyes
    return table


def color(dye):
    return np.array(list(bytes.fromhex(dye)))


class MaterialTests(unittest.TestCase):
    def test_roster_skin_and_unknown_ids(self):
        audit = json.loads((ROOT / 'data/model_geometry_audit.json').read_text(encoding='utf-8'))
        self.assertEqual(set(ALL), set(audit))
        self.assertEqual(set(ALL), set(cm.LIGHTSKIN_RGB))
        summary = (ROOT / 'data/model_summary.txt').read_text(encoding='utf-8')
        for line in summary.splitlines()[1:]:
            code, _, minor, tone, *_ = line.split('|')
            self.assertEqual(cm.LIGHTSKIN_RGB[code], tuple(json.loads(tone)), code)
            self.assertEqual(minor == '1', code in cm.YOUTH_CODES, code)
        self.assertEqual(daywear.CODES, YOUTH)
        self.assertEqual(cm.YOUTH_CODES, frozenset(YOUTH))
        xyz = surface(0., 1.21)
        for fn in (cm.shade_adult, cm.shade_brief, daywear.shade):
            wrong = YOUTH if fn != daywear.shade else cm.ADULT_CODES
            for code in [*wrong, '025x', '033yy', '999', '']:
                with self.subTest(fn=fn.__name__, code=code), self.assertRaises(KeyError):
                    fn(code, xyz, neutral(xyz))

    def test_materials_and_plan_colors(self):
        plan = planned_dyes()
        self.assertEqual(set(plan), cm.ADULT_CODES)
        # In the unlit fabric, away from edge binding and specular peaks.
        points = surface([.288, .288], [1.140, .873])
        for code, dyes in plan.items():
            with self.subTest(code=code):
                look = cm._LOOKS[code]
                self.assertEqual((look.main, look.trim, look.lining), (dyes[0], dyes[-2], dyes[-1]))
                main = cm.shade_adult(code, points, neutral(points))[0]
                lining = cm.shade_brief(code, points, neutral(points))[1]
                np.testing.assert_allclose(main, color(dyes[0]), atol=15)
                np.testing.assert_allclose(lining, color(dyes[-1]), atol=16)
        self.assertEqual(len({d[0] for d in plan.values()}), 34)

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

    def test_neck_back_and_override(self):
        for code in sorted(cm.ADULT_CODES):
            with self.subTest(code=code):
                neck = 1.220 if code in ('024', '024y', '027', '027y', '031', '031y', '107', '107q') else 1.291
                angles = np.linspace(-.14, .14, 27)
                xyz = np.vstack([surface(angles, neck), surface(np.pi + angles, 1.181)])
                rgb = neutral(xyz)
                painted = cm.shade_adult(code, xyz, rgb)
                hand_tone = (111, 171, 192)
                override = cm.shade_adult(code, xyz, rgb, hand_tone)
                if code in CLOSED:
                    np.testing.assert_array_equal(painted, override)
                    self.assertGreater(np.linalg.norm(painted.mean(0) - cm.LIGHTSKIN_RGB[code]), 24)
                    continue
                for texture, expected in ((painted, cm.LIGHTSKIN_RGB[code]), (override, hand_tone)):
                    for pane in np.split(texture, 2):
                        np.testing.assert_allclose(pane.mean(0), expected, atol=5)
                        self.assertLessEqual(np.abs(pane.astype(float) - expected).max(), 7)

    def test_waist_asymmetry_and_panels(self):
        waist = surface([0., np.pi / 2, np.pi], 1.052)
        for code in ('090', '090y', '023', '023q', '023y', '113', '098', '048y', '044y'):
            out = cm.shade_adult(code, waist, neutral(waist))
            np.testing.assert_allclose(out[0], cm.LIGHTSKIN_RGB[code], atol=4)
            np.testing.assert_allclose(out[1], cm.LIGHTSKIN_RGB[code], atol=4)
        for code in ('054', '054y'):
            out = cm.shade_adult(code, waist, neutral(waist))
            self.assertGreater(np.linalg.norm(out[0] - np.array(cm.LIGHTSKIN_RGB[code])), 60)
            np.testing.assert_allclose(out[1], cm.LIGHTSKIN_RGB[code], atol=4)
        shoulder = surface([-.78, .78], 1.282)
        left, right = cm.shade_adult('097', shoulder, neutral(shoulder)).astype(float)
        self.assertGreater(np.linalg.norm(left - right), 100)
        for code in sorted(cm.ADULT_CODES - CLOSED):
            with self.subTest(code=code):
                sample = surface([0, np.pi / 2, np.pi / 2, np.pi], [.854, .854, .948, .854])
                panel = cm.shade_brief(code, sample, neutral(sample)).astype(float)
                tone = np.array(cm.LIGHTSKIN_RGB[code])
                np.testing.assert_allclose(panel[1], tone, atol=3)
                self.assertTrue(np.all(np.linalg.norm(panel[[0, 2, 3]] - tone, axis=1) > 15))
                if not cm._LOOKS[code].hem:
                    top = cm.shade_adult(code, sample, neutral(sample))
                    np.testing.assert_array_equal(top[[0, 1, 3]], panel[[0, 1, 3]])

    def test_collar_and_slit_placement(self):
        # The collar and the bridge over each opening must remain fabric.
        front = surface(0., [1.220, 1.298, 1.345])
        for code in ('024', '024y', '027', '027y', '031', '031y', '107', '107q'):
            colors = cm.shade_adult(code, front, neutral(front)).astype(float)
            residual = np.linalg.norm(colors - cm.LIGHTSKIN_RGB[code], axis=1)
            self.assertLess(residual[0], 8., code)
            self.assertGreater(min(residual[1:]), 30., code)
        sides = surface([-np.pi / 2, np.pi / 2], .864)
        for code, openings in {'022': (False, True), '022x': (False, True),
                               '022e': (False, True), '145': (True, False),
                               '107': (True, True), '107q': (True, True),
                               '113': (True, True), '022y': (False, False)}.items():
            colors = cm.shade_adult(code, sides, neutral(sides)).astype(float)
            residual = np.linalg.norm(colors - cm.LIGHTSKIN_RGB[code], axis=1)
            np.testing.assert_array_equal(residual < 7., openings, err_msg=code)

    def test_joins_and_hem_clearance(self):
        for code in sorted(cm.ADULT_CODES - CLOSED):
            look = cm._LOOKS[code]
            if look.hem:
                hem = surface([0., np.pi], look.hem - .011)
                out = cm.shade_adult(code, hem, neutral(hem))
                np.testing.assert_allclose(out, np.tile(cm.LIGHTSKIN_RGB[code], (2, 1)),
                                           atol=1, err_msg=code)
        back = surface(np.pi, .972)
        for code in ('022', '022x', '022e', '052', '052y'):
            out = cm.shade_adult(code, back, neutral(back))
            np.testing.assert_allclose(out[0], cm.LIGHTSKIN_RGB[code], atol=3, err_msg=code)
        bridge = surface(0., 1.108)
        for code in ('090', '090y'):
            out = cm.shade_adult(code, bridge, neutral(bridge))
            np.testing.assert_allclose(out[0], color('351b45'), atol=7, err_msg=code)

    def test_opaque_styles_and_empty_tiles(self):
        cylinder = surface(np.linspace(-np.pi, np.pi, 93), np.linspace(.72, 1.38, 113)[:, None])
        rgb = neutral(cylinder)
        for code in sorted(CLOSED):
            with self.subTest(code=code):
                original = cm.shade_adult(code, cylinder, rgb)
                recolored = cm.shade_adult(code, cylinder, rgb, (24, 166, 231))
                np.testing.assert_array_equal(recolored, original)
                lining = cm.shade_brief(code, cylinder, rgb)
                self.assertLess(np.max(np.abs(np.diff(lining.reshape(113, 93, 3).astype(int), axis=0))), 4)
        for fn, code in ((cm.shade_adult, '050'), (cm.shade_brief, '050'), (daywear.shade, '025')):
            empty = fn(code, cylinder[:0], rgb[:0])
            self.assertEqual(empty.shape, (0, 3))
            self.assertEqual(empty.dtype, np.uint8)

    def test_folds_piping_and_reflection_profiles(self):
        xyz = surface(.288, 1.14)
        for code in ALL:
            shade = daywear.shade if code in YOUTH else cm.shade_adult
            dark, normal, light = [shade(code, xyz, neutral(xyz, level)).mean()
                                   for level in (25, 140, 239)]
            self.assertLess(dark, normal, code)
            self.assertLess(normal, light, code)
        # A real transverse profile, not the name of a material in the table.
        arc = np.linspace(.025, .146, 300)
        body = surface(arc / .125, 1.14)
        for code in ('050', '049', '114'):
            value = cm.shade_adult(code, body, neutral(body)).mean(1)
            high = value > np.median(value) + 29.
            self.assertEqual(np.count_nonzero(np.diff(high.astype(int)) == 1), 2, code)
        velvet = cm.shade_adult('092', body, neutral(body)).mean(1)
        silk = cm.shade_adult('145', body, neutral(body)).mean(1)
        self.assertLess(np.ptp(velvet), .6 * np.ptp(silk))
        edge = surface(0., np.arange(.817, .826, .0001))
        trim = cm.shade_brief('050', edge, neutral(edge)).astype(float)
        near = np.linalg.norm(trim - color('c8d6f5') * .95, axis=1) < 15
        width = near.sum() * .1
        self.assertGreaterEqual(width, 1.)
        self.assertLessEqual(width, 3.)

    def test_daywear_is_opaque(self):
        xyz = surface([0., np.pi / 2, np.pi], 1.14)
        styles = {'025': (153, 198, 231), '039': (193, 172, 221), '048': (31, 78, 66)}
        for code, dye in styles.items():
            out = daywear.shade(code, xyz, neutral(xyz))
            np.testing.assert_array_equal(out[[0, 2]], np.tile(dye, (2, 1)))
            np.testing.assert_array_equal(out[1], np.rint(.9 * np.asarray(dye)))
            self.assertTrue((out[1] < out[0]).all())

def render_sheets(folder):
    """Unroll the same cylinder, supersampling the 1–3 mm boundaries."""
    from PIL import Image, ImageDraw, ImageFont

    folder.mkdir(parents=True, exist_ok=True)
    paper, ink, muted, line = '#f3f1ec', '#17242e', '#566673', '#d1d7d8'
    small = ImageFont.load_default(size=15)
    label = ImageFont.load_default(size=19)
    heading = ImageFont.load_default(size=34)
    dye = {'025': '99c6e7', '039': 'c1acdd', '048': '1f4e42'}
    slab_w, slab_h, scale = 172, 290, 2
    tw, th = slab_w * scale, slab_h * scale
    theta = ((np.arange(tw) + .5) / tw - .5) * np.pi
    angles = np.r_[theta, theta + np.pi]
    levels = 1.38 - (np.arange(th)[:, None] + .5) * .66 / th
    full = surface(angles, levels)
    panel = surface(angles, np.linspace(.976, .80, 76)[:, None])

    def swatch(shader, code, coords, height):
        out = shader(code, coords, neutral(coords)).reshape(-1, 2 * tw, 3)
        return Image.fromarray(out).resize((2 * slab_w, height), Image.Resampling.LANCZOS)

    for page, letter in enumerate('ab'):
        sheet = Image.new('RGB', (8 * 380 + 64, 4 * 455 + 156), paper)
        draw = ImageDraw.Draw(sheet)
        draw.text((40, 30), 'TRACK B    /    MATERIAL STUDIES', ink, font=heading)
        draw.text((40, 82), 'BIND SPACE    0.72 - 1.38 m      /      FRONT + BACK      /      '
                  'UNROLLED ELLIPTIC CYLINDER      /      UNIFORM INPUT RGB 140', muted, font=small)
        draw.text((sheet.width - 40, 34), f'{letter.upper()}    {page*31+1:02d} - {page*31+31:02d}   /   62',
                  ink, font=heading, anchor='ra')
        for j, code in enumerate(ALL[page * 31:page * 31 + 31]):
            col, row = j % 8, j // 8
            x, y = 32 + col * 380, 120 + row * 455
            draw.rounded_rectangle((x, y, x + 368, y + 442), 12, fill='#ffffff', outline=line)
            draw.text((x + 12, y + 12), code, ink, font=label)
            if code in YOUTH:
                shader, name, tone = daywear.shade, 'DAYWEAR', dye[code]
            else:
                look = cm._LOOKS[code]
                shader, name, tone = cm.shade_adult, look.fabric.upper(), look.main
            draw.text((x + 74, y + 15), name, muted, font=small)
            draw.text((x + 356, y + 15), '#' + tone.upper(), ink, font=small, anchor='ra')
            sheet.paste(swatch(shader, code, full, slab_h), (x + 12, y + 46))
            if code in YOUTH:
                draw.text((x + 12, y + 365), 'OPAQUE DAY DRESS', muted, font=small)
                desc = {'025': 'ICE BLUE', '039': 'LAVENDER', '048': 'FOREST GREEN'}[code]
            else:
                sheet.paste(swatch(cm.shade_brief, code, panel, 38), (x + 12, y + 355))
                desc = 'OPAQUE LINING' if code in CLOSED else look.neckline.upper() + '  /  ' + look.waist.upper()
            draw.rectangle((x + 183, y + 46, x + 184, y + 393), fill='white')
            draw.text((x + 12, y + 408), desc, muted, font=small)
        x, y = 32 + 7 * 380, 120 + 3 * 455
        draw.rounded_rectangle((x, y, x + 368, y + 442), 12, fill=ink)
        draw.text((x + 24, y + 28), 'READING THE SHEET', 'white', font=label)
        for k, text in enumerate(('LEFT     Front, centred on +Z', 'RIGHT   Back, centred on -Z',
                                  '', 'TOP       Full garment surface', 'STRIP    Separate panel, 0.80 - 0.976 m',
                                  '', 'No skin openings on opaque styles.', 'Daywear has no separate panel.',
                                  '', 'Synthetic material samples only.', 'Not an in-game mesh preview.')):
            draw.text((x + 24, y + 86 + k * 29), text, '#e1e7eb', font=small)
        path = folder / f'materials-sheet-{letter}.png'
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
