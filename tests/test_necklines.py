"""Sample the actual edge functions on flat panels and a colour-free wrap."""
from itertools import combinations
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Z_FemaleGlamour'))
import hosiery
import pattern_cut
from surface_colors import CODES


def points(x, z, dtype='f'):
    """Coordinates in mm. No source mesh, textures or materials are sampled."""
    x, z = np.broadcast_arrays(x, z)
    return np.column_stack((x.ravel(), np.zeros(x.size), z.ravel())).astype(dtype) / 1000


def cut(code, p):
    return np.asarray(pattern_cut.edges(code, p)[:2], dtype=float) * 1000


def clearances():
    # Outside this Z interval the two faces are constant in depth.
    x, z = np.meshgrid(np.arange(-145., 145.1, .5), np.arange(-55., 56.))
    p = points(x, z)
    u = abs(x.ravel())
    side = u >= 128
    # Invert the existing cutter's lateral limit at and beyond the underarm.
    ceiling = 1230 - (u[side] - 128) / .32
    for code in sorted(CODES):
        top, bottom = cut(code, p)
        effective = np.minimum(ceiling, top[side]) - bottom[side]
        yield (code, top.max(), bottom.min(), (top-bottom).min(),
               top[side].max(), (top-bottom)[u == 128].min(), effective.min())


def rms(a):
    return np.sqrt(np.mean(a*a))


def shape_gap(a, b):
    # Subtract separate mean heights for both edges; give a reflected copy
    # every chance to match. Each probe set reverses left/right on reversal.
    direct = a - b
    mirror = a - b[:, ::-1]
    return min(rms(d - d.mean(axis=1, keepdims=True)) for d in (direct, mirror))


def overlaps():
    # Midpoints on a periodic, unrolled pattern: integrate the occupied
    # vertical intervals exactly, not a thresholded or coloured screenshot.
    angle = (np.arange(4096) + .5) * (2*np.pi / 4096)
    wrap = points(128*np.sin(angle), 95*np.cos(angle))
    shapes = {c: cut(c, wrap) for c in sorted(CODES)}
    for a, b in combinations(shapes, 2):
        x, y = shapes[a], shapes[b]
        common = np.maximum(0, np.minimum(x[0], y[0]) - np.maximum(x[1], y[1]))
        union = (x[0]-x[1]) + (y[0]-y[1]) - common
        yield (a, b, common.sum()/union.sum(), rms(x-y), shape_gap(x, y))


def audit():
    rows = list(clearances())
    for name, i, extreme in [('top max', 1, max), ('bottom min', 2, min),
                             ('gap min', 3, min), ('outer top max', 4, max),
                             ('side gap min at 128', 5, min), ('usable min at 128..145', 6, min)]:
        c = extreme(rows, key=lambda r: r[i])
        print(f'{name}: {c[i]:.3f} mm ({c[0]})')
    all_pairs = list(overlaps())
    family = [row for row in all_pairs if row[0][:3] == row[1][:3]]
    print('same series | IoU | RMS mm | RMS after centering + best reflection mm')
    for a, b, iou, distance, residual in family:
        print(f'{a:>4}/{b:<4} {iou:.4%}  {distance:.3f}  {residual:.3f}')
    for label, pairs in [('same series', family), ('all', all_pairs)]:
        closest = max(pairs, key=lambda r: r[2])
        print(f'{label}: {len(pairs)} pairs, mean IoU {np.mean([p[2] for p in pairs]):.4%}, '
              f'max IoU {closest[2]:.4%} ({closest[0]}/{closest[1]}), '
              f'min RMS {min(p[3] for p in pairs):.3f} mm, '
              f'min residual {min(p[4] for p in pairs):.3f} mm')


class NecklineTests(unittest.TestCase):
    def test_exact_cut_list_and_unchanged_waist(self):
        self.assertEqual(len(CODES), 56)
        self.assertEqual(set(pattern_cut._CUTS), CODES)
        p = points(np.linspace(-180, 180, 513), 0)
        curve = np.clip(abs(p[:, 0])/.128, 0, 1)**1.4
        for code in CODES:
            expected = (.988 + .012*curve if hosiery.LOOK[code].top is None
                        else .928 + .022*curve)
            np.testing.assert_array_equal(pattern_cut.edges(code, p)[2], expected)
        for code in ('025', '033', '036', '039', '044', '048', '021X', '027yy', 'CD_031'):
            with self.assertRaises(KeyError, msg=code):
                pattern_cut.edges(code, p)

    def test_bounded_and_cuttable_across_the_side_returns(self):
        for code, high, low, gap, side_high, side_gap, usable in clearances():
            with self.subTest(code):
                self.assertLess(high, 1330)
                self.assertGreater(low, 1030)
                self.assertGreater(gap, 60)
                self.assertLess(side_high, 1230)
                self.assertGreater(side_gap, 60)
                self.assertGreater(usable, 55)

    def test_join_tangents_and_chunk_independence(self):
        stations = np.unique(np.r_[np.arange(-132, 133, 22),
                                   np.arange(-132, 133, 33), -126, -62, 62, 126])
        x, z = np.meshgrid(stations, [-95, -53, -27, -2, 26, 49, 95])
        p = points(x, z, float)
        p.flags.writeable = False
        for code in CODES:
            actual = cut(code, p)
            np.testing.assert_array_equal(cut(code, p[::-3]), actual[:, ::-3])
            for axis in (0, 2):
                delta = np.zeros(3)
                delta[axis] = 1e-6  # one micron on either side of the station
                left = (actual - cut(code, p-delta)) / .001
                right = (cut(code, p+delta) - actual) / .001
                np.testing.assert_allclose(left, right, rtol=0, atol=.003, err_msg=code)

    def test_not_shifted_or_reflected_variants(self):
        for a, b, iou, distance, residual in overlaps():
            with self.subTest(a=a, b=b):
                self.assertGreater(residual, 8)
                if a[:3] == b[:3]:
                    self.assertLess(iou, .82)
                    self.assertGreater(distance, 20)
                    self.assertGreater(residual, 14)

    def test_front_back_and_sides_each_change_within_a_series(self):
        t = np.linspace(-1, 1, 513)
        for name, panel in [('front', points(128*t, 95)),
                            ('rear', points(128*t, -95)),
                            ('sides', points(np.array([[-128], [128]]),
                                             np.stack((50*t, -50*t))))]:
            sections = {c: cut(c, panel) for c in sorted(CODES)}
            for a, b in combinations(sections, 2):
                if a[:3] == b[:3]:
                    with self.subTest(name, a=a, b=b):
                        self.assertGreater(shape_gap(sections[a], sections[b]), 5)

    def test_named_cut_landmarks(self):
        # Right is -X. Compare intentional crests and low points rather than
        # snapshots of the entire control table.
        p = points([-88, 88], 95)
        for code in ('022', '097'):
            right, left = cut(code, p)[0]
            self.assertGreater(right-left, 70)
        self.assertLess(cut('021', points(0, 95))[1, 0] + 45,
                        cut('021', points(66, 95))[1, 0])
        crown = cut('022e', points([-88, -44, 0, 44, 88], 95))[0]
        self.assertGreater(crown[::2].min() - crown[1::2].max(), 35)
        for code in ('022y', '033y', '091y'):
            ends = cut(code, points([-33, 0, 33], -95))[1]
            self.assertGreater(ends[1] - max(ends[0], ends[2]), 25, code)
        self.assertLess(np.ptp(cut('034', points(np.arange(-90, 91), -95))[0]), 1)
        wings, bow = cut('041', points([-88, -33, 0, 33, 88], 95))
        self.assertGreater(min(wings[0], wings[4]) - wings[2], 50)
        self.assertGreater(bow[2] - max(bow[1], bow[3]), 15)
        tips = cut('113', points([-33, 0, 33], 95))[1]
        self.assertGreater(tips[1] - max(tips[0], tips[2]), 25)



# Explicit cross-family collisions plus every comparison within the four 022s.
FOCUS = (('027', '049'), ('023y', '113'), ('023y', '027y'), ('024', '091'),
         *combinations(('022', '022e', '022x', '022y'), 2))


def flat_sections():
    u = np.linspace(-128., 128., 513)
    return [{code: cut(code, points(u, z)) for code in sorted(CODES)}
            for z in (95., -95.)]


def focus_edges():
    sections = flat_sections()
    occupied = {(a,b): (iou,distance,reflected)
                for a,b,iou,distance,reflected in overlaps()}
    for a,b in FOCUS:
        iou,distance,reflected = occupied[tuple(sorted((a,b)))]
        necks = [shape_gap(face[a][0:1], face[b][0:1]) for face in sections]
        hems = [shape_gap(face[a][1:2], face[b][1:2]) for face in sections]
        yield a,b,iou,distance,reflected,*necks,*hems


class V7DraftTests(unittest.TestCase):
    def test_all_56_occupied_cuts_and_independent_hems(self):
        sections = flat_sections()
        for a,b,iou,distance,residual in overlaps():
            with self.subTest(a=a, b=b):
                self.assertLess(iou, .835)
                self.assertGreater(residual, 12.)
                hems = [shape_gap(face[a][1:2], face[b][1:2]) for face in sections]
                self.assertGreater(np.mean(hems), 7.4)
                if a[:3] == b[:3]:
                    self.assertLess(iou, .73)
                    self.assertGreater(distance, 31.)
                    self.assertGreater(residual, 23.)

    def test_priority_pairs_differ_in_both_necklines_and_both_hems(self):
        for a,b,iou,distance,residual,fore,rear,fore_hem,rear_hem in focus_edges():
            with self.subTest(a=a, b=b):
                self.assertLess(iou, .72)
                self.assertGreater(distance, 33.)
                self.assertGreater(residual, 28.)
                self.assertGreater(min(fore,rear), 24.)
                self.assertGreater(min(fore_hem,rear_hem), 13.)


def audit_v7():
    audit()
    print('priority pair | area IoU | RMS | centred/reflected RMS | '
          'front/back neckline RMS | front/back hem RMS (mm)')
    for a,b,iou,raw,reflected,fore,rear,fore_hem,rear_hem in focus_edges():
        print(f'{a:>4}/{b:<4} {iou:.4%} {raw:.3f} {reflected:.3f} '
              f'{fore:.3f}/{rear:.3f} {fore_hem:.3f}/{rear_hem:.3f}')

if __name__ == '__main__':
    if sys.argv[1:] == ['--audit']:
        audit_v7()
    else:
        unittest.main()
