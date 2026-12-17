"""Measure the real wrap meshes and atlas alpha on a synthetic polar fixture."""
from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Z_FemaleGlamour'))

sys.path.insert(1, str(Path(__file__).resolve().parent))
import skirt_panels as skirt
import veil
from test_drapes import silhouettes, check_silhouettes

CODES = '022 022e 022x 022y 031 031y 050 054 054y 097 097y 098 114'.split()
DENSITY = ((88, 19), (72, 17), (54, 14), (38, 10), (28, 5))
TRIANGLES = (6760, 4960, 3076, 1556, 576)
PRIOR = (8540, 5836, 3516, 1868, 896)
ASSEMBLY = (6800, 5300, 3250, 1600, 580)
# Baseline templates on these same gauges, rounded down to micrometres.
CLEARANCE = (.007517, .008482, .010419, .012246, .015694)
# Independent cut checks: angle in degrees, expected drop interval in mm.
# Each includes either the distinguishing extrema or the neighbouring return.
MARKS = {
    '022': ((90, 28, 44), (247, 128, 140), (269, 147, 152)),
    '022e': ((154, 148, 154), (180, 48, 54), (206, 147, 153)),
    '022x': ((82, 32, 43), (142, 130, 139), (179, 152, 158),
             (219, 137, 145), (294, 36, 44)),
    '022y': ((77, 108, 116), (105, 128, 136), (270, 23, 32)),
    '031': ((98, 81, 87), (180, 28, 36), (262, 81, 87)),
    '031y': ((92, 36, 44), (218, 126, 134), (239, 153, 159), (286, 48, 56)),
    '050': ((98, 61, 71), (146, 144, 150), (159, 78, 89), (178, 52, 63)),
    '054': ((150, 34, 44), (235, 71, 81), (298, 149, 158), (341, 40, 49)),
    '054y': ((96, 128, 138), (182, 39, 48), (252, 88, 100)),
    '097': ((74, 68, 80), (91, 138, 145), (106, 74, 84), (247, 24, 33)),
    '097y': ((152, 35, 45), (216, 109, 121), (258, 140, 149), (281, 121, 133)),
    '098': ((110, 83, 91), (130, 43, 52), (159, 107, 116),
            (182, 55, 65), (213, 134, 144), (236, 57, 67)),
    '114': ((185, 39, 49), (216, 81, 91), (248, 145, 152), (263, 40, 50)),
}


PALETTE = {'Jnt_C_Hip': 4, 'Jnt_L_Leg1Twist': 1, 'Jnt_R_Leg1Twist': 5}


def synthetic_tab(level):
    """Noncircular, tapered gauge with varying centre."""
    h = np.linspace(.79, .965, 36)
    a = -np.pi+(np.arange(96)+.5)*2*np.pi/96
    v = (h[:, None]-.79)/.175
    theta = a[None, :]
    polar = (.108+.020*(1-v)+.008*np.cos(2*theta)
             +.004*np.sin(3*theta+.9*v+.21*level)+.0012*level*np.cos(theta))
    return skirt._Tab(h, a, polar, None,
                      .004*np.sin(h*24+.09*level), .004*np.cos(h*23+.07*level))


def gauge_coordinates(tab, p):
    x, y, z = p.T
    _, _, cx, cz = tab.sample(np.zeros_like(y), y, weights=False)
    x, z = (x-cx)/skirt._AR, z-cz
    angle = np.mod(np.arctan2(x, z), 2*np.pi)
    gauge, _, _, _ = tab.sample(angle, y, weights=False)
    return np.column_stack((angle, y)), np.hypot(x, z)-gauge


def cross2d(u, v):
    return u[..., 0]*v[..., 1]-u[..., 1]*v[..., 0]


def perimeter_crossings(outline):
    start, end = outline, np.roll(outline, -1, axis=0)
    span = end-start
    ij = np.triu(np.ones((len(outline), len(outline)), bool), 2)
    ij[0, -1] = False  # the closing segments share a vertex
    lows, highs = np.minimum(start, end), np.maximum(start, end)
    overlap = ((lows[:, None] <= highs[None, :]) & (lows[None, :] <= highs[:, None])).all(2)
    signs1 = cross2d(span[:, None, :], start[None, :, :]-start[:, None, :])
    signs2 = cross2d(span[:, None, :], end[None, :, :]-start[:, None, :])
    crosses = signs1*signs2 <= 0
    return np.count_nonzero(ij & overlap & crosses & crosses.T)


def board(path, tiles, *, cut=False):
    """A 2D cutting-board view; no body, assets, or game render."""
    width, height = 360, 160
    paper = Image.new('RGB', (width*3, height*5), '#e8eeee')
    pen = ImageDraw.Draw(paper)
    font = ImageFont.load_default(size=15)
    for i, code in enumerate(CODES):
        x, y = (i % 3)*width, (i // 3)*height
        pen.rectangle((x+6, y+5, x+width-7, y+height-6), fill='#fafbf9')
        pen.text((x+14, y+11), f'CD_{code}   AC_{880+i}', fill='#253448', font=font)
        if cut:
            a, v = tiles[code].T
            xx = x+22+304*a/(2*np.pi)
            yy = y+33+112*(.970-v)/.186
            for degrees in (90, 180, 270):
                gx = x+22+304*degrees/360
                pen.line((gx, y+33, gx, y+145), fill='#c8cec6')
            pen.polygon(list(zip(xx, yy)), fill='#394859', outline='#233043', width=2)
        else:
            swatch = tiles[code].crop((21, 82, 1003, 450))
            swatch = swatch.transpose(Image.Transpose.FLIP_TOP_BOTTOM).resize(
                (314, 112), Image.Resampling.LANCZOS)
            box = Image.new('RGBA', swatch.size, '#c5cecd')
            check = ImageDraw.Draw(box)
            for j in range(0, box.height, 14):
                for k in range(0, box.width, 14):
                    if (j//14+k//14) % 2:
                        check.rectangle((k, j, k+13, j+13), fill='#edf1ed')
            box.alpha_composite(swatch)
            paper.paste(box.convert('RGB'), (x+20, y+35))
    paper.save(path)


class WrapTests(unittest.TestCase):
    evidence_dir = None

    def test_65_lined_meshes(self):
        self.assertEqual(list(veil.BY_MODEL.items()),
                         [(f'CD_{code}', str(880+i)) for i, code in enumerate(CODES)])
        tests_points = np.array([(i, j, 4-i-j) for i in range(5) for j in range(5-i)])/4
        minimum_gap, minimum_area, minimum_thickness = 1., 1., 1.
        maximum_top, minimum_hem = 0., 1.
        cut_shapes, cards = {}, {}
        minimum_difference, apertures = [], []
        for lv, (cols, rows) in enumerate(DENSITY):
            tab = synthetic_tab(lv)
            vertices, faces = (cols+1)*rows, 2*cols*(rows-1)
            grid = np.arange(vertices).reshape(cols+1, rows)
            rim = np.r_[grid[:, 0], grid[-1, 1:], grid[-2::-1, -1], grid[0, -2:0:-1]]
            silhouettes, openings = {}, {}
            for code in CODES:
                with self.subTest(code=code, lod=lv):
                    pos, normal, uv, tri, slots, weights = veil._wrap(code, lv, tab, PALETTE)
                    self.assertEqual(tri.shape, (TRIANGLES[lv], 3))
                    self.assertLess(len(tri), PRIOR[lv])
                    self.assertLessEqual(len(tri), ASSEMBLY[lv])
                    for data in pos, normal, uv, weights:
                        self.assertTrue(np.isfinite(data).all())
                    self.assertTrue((uv >= 0).all() and (uv <= 1).all())
                    np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1.)
                    np.testing.assert_allclose(weights.sum(axis=1), 1., atol=2e-7)
                    self.assertTrue((weights >= 0).all())
                    self.assertTrue(np.isin(slots, list(PALETTE.values())).all())

                    welded, first, alias = np.unique(pos, axis=0, return_index=True,
                                                      return_inverse=True)
                    self.assertEqual(len(welded), 2*vertices)
                    np.testing.assert_array_equal(slots, slots[first[alias]])
                    np.testing.assert_array_equal(weights, weights[first[alias]])
                    f = alias[tri]
                    directed = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
                    edges, ix, count = np.unique(np.sort(directed, axis=1), axis=0,
                                                 return_inverse=True, return_counts=True)
                    self.assertTrue((count == 2).all())
                    balance = np.bincount(ix, weights=np.where(directed[:, 0] < directed[:, 1], 1, -1))
                    self.assertFalse(balance.any())
                    self.assertEqual(len(welded)-len(edges)+len(f), 2)

                    points = pos[tri]
                    cross = np.cross(points[:, 1]-points[:, 0], points[:, 2]-points[:, 0])
                    area = np.linalg.norm(cross, axis=1)
                    self.assertGreater(float(area.min()), 1e-8)
                    self.assertGreater(float(np.einsum('ij,ij->', points[:, 0], cross))/6, 0.)
                    outward = points[:faces]
                    lined = points[faces:2*faces, ::-1]
                    facing = np.einsum('ijk,ik->ij', outward-lined, cross[:faces])/area[:faces, None]
                    self.assertGreater(float(facing.min()), .00015)
                    reverse = np.einsum('ijk,ik->ij', lined-outward, cross[faces:2*faces])
                    reverse /= area[faces:2*faces, None]
                    self.assertGreater(float(reverse.min()), .00015)

                    proj, vertex_gap = gauge_coordinates(tab, pos[:2*vertices])
                    np.testing.assert_allclose(proj[:vertices], proj[vertices:], atol=1e-13)
                    np.testing.assert_allclose(vertex_gap[:vertices]-vertex_gap[vertices:], .0014,
                                               atol=1e-12)
                    outer = proj[:vertices]
                    theta = outer[:, 0].reshape(cols+1, rows)
                    self.assertTrue(np.all(np.diff(theta, axis=0) > 0))
                    self.assertTrue((theta[0] > 0).all() and (theta[-1] < 2*np.pi).all())
                    self.assertEqual(perimeter_crossings(outer[rim]), 0)
                    chart = outer[tri[:faces]]
                    signed = cross2d(chart[:, 1]-chart[:, 0], chart[:, 2]-chart[:, 0])
                    self.assertGreater(float(signed.min()), 0.)

                    samples = np.einsum('abc,db->adc', points, tests_points).reshape(-1, 3)
                    _, gap = gauge_coordinates(tab, samples)
                    self.assertGreaterEqual(float(gap.min()), CLEARANCE[lv])
                    self.assertGreaterEqual(float(pos[:, 1].min()), .79)
                    self.assertLess(float(pos[:, 1].max()), 1.)
                    minimum_gap = min(minimum_gap, float(gap.min()))
                    minimum_area = min(minimum_area, float(signed.min()))
                    minimum_thickness = min(minimum_thickness, float(facing.min()))
                    minimum_hem = min(minimum_hem, pos[:, 1].min())
                    maximum_top = max(maximum_top, pos[:, 1].max())

                    a, y = outer[grid[:, 0]].T
                    deg = np.rad2deg(a)
                    depth = (.950+.010*np.sin(a)**2-y)*1000
                    for where, low, high in MARKS[code]:
                        self.assertTrue(low <= np.interp(where, deg, depth) <= high,
                                        (where, low, high, np.interp(where, deg, depth)))
                    silhouettes[code] = np.interp(np.linspace(80, 275, 181), deg, depth)
                    right, left = np.rad2deg(theta[0]), 360-np.rad2deg(theta[-1])
                    openings[code] = np.array([right[0], left[0], right[-1], left[-1]])
                    if lv == 0:
                        cards[code] = outer[rim]
                        cut_shapes[code] = (openings[code], depth.max())
            minimum_difference.append(min(np.sqrt(np.mean((silhouettes[a]-silhouettes[b])**2))
                                          for a, b in combinations(CODES, 2)))
            apertures.append(min(np.max(abs(openings[a]-openings[b]))
                                 for a, b in combinations(CODES, 2)))
        self.assertGreater(min(minimum_difference), 12.)
        self.assertGreater(min(apertures), 10.)
        self.assertEqual(len({round(cut_shapes[c][1]) for c in CODES}), 13)
        print('\n65 closed shells: zero open/nonmanifold edges, reversed fold triangles, or rim crossings.')
        print(f'Triangles LOD0–4: {TRIANGLES}. Y bounds: {minimum_hem:.6f}–{maximum_top:.6f} m.')
        print(f'Minimum gauged clearance {minimum_gap*1000:.3f} mm; '
              f'paired normal spacing {minimum_thickness*1000:.3f} mm; '
              f'projected double area {minimum_area:.7f} rad·m.')
        print('Minimum pairwise hem RMS per LOD (mm):',
              ', '.join(f'{v:.3f}' for v in minimum_difference))
        print(f'Minimum pairwise opening difference on at least one edge: {min(apertures):.1f}°')
        for code, (opening, length) in cut_shapes.items():
            print(f'{code:4} hem/waist right-left opening: {opening.round(1).tolist()}°, '
                  f'maximum drop {length:.1f} mm')
        if self.evidence_dir:
            board(self.evidence_dir/'cut-board.png', cards, cut=True)

    def test_projected_silhouettes(self):
        initial = {}
        for level in range(5):
            tab = synthetic_tab(level)
            masks = {}
            for code in CODES:
                pos, _, _, tri, _, _ = veil._wrap(code, level, tab, PALETTE)
                masks[code] = silhouettes(pos, tri)
            if level == 0:
                initial = masks
            focus = combinations(('022', '022e', '022x', '022y'), 2)
            check_silhouettes(self, level, masks, initial, focus, (.30, .25, .39), .23)

    def test_13_straight_alpha_atlases(self):
        pixels, masks = {}, {}
        for code in CODES:
            with self.subTest(code=code):
                image, stitches = veil._atlas(code)
                self.assertEqual((image.mode, image.size), ('RGBA', (1024, 1024)))
                data = np.asarray(image)
                outside, inside = data[64:472, :, 3], data[576:984, :, 3]
                relief = np.asarray(stitches)[64:472]
                self.assertTrue((relief[outside == 0] == 0).all())
                self.assertGreater(relief[outside > 180].mean(), 160)
                np.testing.assert_array_equal(inside == 0, outside == 0)
                np.testing.assert_array_equal(inside, (7*outside.astype(np.uint16)+5)//10)
                inner = data[115:425, 45:979, 3]
                holes, raised = np.mean(inner == 0), np.mean(inner > 150)
                self.assertGreater(float(holes), .16)
                self.assertGreater(float(raised), .02)
                self.assertLess(float(raised), .18)
                self.assertEqual(data[25, 104, 3], 216)
                masks[code] = inner > 150  # colours play no part in comparison
                print(f'{code:4} atlas holes {holes:.2%}; raised thread {raised:.2%}; '
                      f'floss peak alpha {inner.max()}')
                if self.evidence_dir:
                    image.save(self.evidence_dir/f'CD_{code}-atlas.png')
                    pixels[code] = image
        difference = min(np.count_nonzero(masks[a] ^ masks[b])/np.count_nonzero(masks[a] | masks[b])
                         for a, b in combinations(CODES, 2))
        self.assertGreater(difference, .80)
        print(f'Minimum pairwise non-colour raised-thread Jaccard distance: {difference:.4f}')
        if self.evidence_dir:
            board(self.evidence_dir/'thread-board.png', pixels)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--evidence-dir', type=Path)
    args = ap.parse_args()
    WrapTests.evidence_dir = args.evidence_dir
    if args.evidence_dir:
        args.evidence_dir.mkdir(parents=True, exist_ok=True)
    unittest.main(argv=[sys.argv[0]], verbosity=2)
