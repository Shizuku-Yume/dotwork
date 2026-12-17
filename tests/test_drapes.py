"""Actual skirt geometry on synthetic, off-centre section tables; no game data."""
from dataclasses import replace
from itertools import combinations
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Z_FemaleGlamour'))
import skirt_panels as skirts


CODES = """
021 021x 034 034y 093 093y 107 107q 145 163 041 024 024y 037 037y
010 023 025y 027y 033y 036y 039y 044y 048y 050y 052 052y 090 091
091y 092y 099y 114y
""".split()
PALETTE = {'Jnt_C_Hip': 0, 'Jnt_L_Leg1Twist': 1, 'Jnt_R_Leg1Twist': 2}
LIMITS = ((12455, 15027), (9692, 11270), (6952, 7513), (3757, 3756), (1739, 1502))
# Before the yoke is appended. Its reserved capacity must not shrink.
LACE_PRIOR = ((3400, 5600), (2082, 3240), (1540, 2352), (944, 1320), (668, 900))
LACE = ((2832, 4480), (1752, 2592), (1196, 1680), (718, 896), (514, 560))
ASSEMBLY = (6800, 5300, 3250, 1600, 580)
# Tightest old budget over all 33 editions; 010 alone was smaller at LOD4.
PRIOR = (4608, 2688, 1728, 936, 700)


def sections():
    h = np.linspace(.79, .965, 36)
    a = np.linspace(-np.pi, np.pi, 96, endpoint=False)
    r = .115 - .4*(h[:, None] - .883)**2 + .003*np.sin(2*a)
    weights = np.zeros((*r.shape, 4))
    weights[:, :, 0] = .75
    weights[:, :, 1] = .125*(1 + np.sin(a))
    weights[:, :, 2] = .125*(1 - np.sin(a))
    return skirts._Tab(h, a, r, weights, .015*(h - .9), .04*(h - .9))


def tapered_sections():
    """Moving centre, curved taper and a half-step sweep offset."""
    h = np.linspace(.79, .965, 36)
    a = -np.pi + (np.arange(96)+.5)*np.pi/48
    r = (.108 + .009*np.cos(2*a+2.5) - .014*np.tanh((h[:, None]-.92)/.033)
         + .002*np.sin(3*a+(h[:, None]-.93)*10))
    return skirts._Tab(h, a, r, sections().w, .007*np.sin((h-.925)*17+2.5),
                       .007*np.sin((h-.95)*30+2.5))


def dot(a, b):
    return (a*b).sum(-1)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def geometric_normals(tri):
    return unit(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]))


def look(code):
    base = skirts.cm._LOOKS[code]
    if code not in skirts._EXTRA:
        return base
    dye, fabric, slit, hem = skirts._EXTRA[code]
    return replace(base, skirt=dye, skirt_fabric=fabric, slit=slit, hem=hem)


def profile(shell, uv):
    """Same 128 meridians for every cut, independent of slit and tier sampling."""
    angles = (uv[:, 0, 0] - .03)/.58 * 2*np.pi - np.pi
    rows = (uv[0, :, 1] - .06)/.92
    target = np.linspace(-np.pi, np.pi, 128, endpoint=False)
    radius = np.hypot(shell[:, :, 0]/skirts._AR, shell[:, :, 2])
    curves = [np.interp(target, angles, shell[:, 0, 1])]
    for t in (0., .2, .4, .6, .8):
        line = [np.interp(t, rows, col) for col in radius]
        curves.append(np.interp(target, angles, line))
    return 1000*np.array(curves)


def silhouettes(pos, triangles):
    """Fixed orthographic views of every face, not just the visible hem.

    No textures, alpha, lighting, auto-fit, pose or view-dependent scaling.
    Each mask pixel represents a 1 mm square, including the white margins.
    """
    stack = []
    for yaw in np.deg2rad((0, 60, -60)):
        x = pos[:, 0]*np.cos(yaw) + pos[:, 2]*np.sin(yaw)
        xy = np.column_stack((.350+x, .990-pos[:, 1]))
        pixels = np.rint(xy*1000).astype(int)
        image = Image.new('1', (700, 220))
        if (pixels < 0).any() or (pixels >= image.size).any():
            raise ValueError('Garment exceeds the fixed projection frame')
        ink = ImageDraw.Draw(image)
        for polygon in pixels[triangles].reshape(-1, 6).tolist():
            ink.polygon(polygon, fill=1)
        stack.append(np.asarray(image))
    return np.stack(stack)


def distance(a, b):
    return np.count_nonzero(a ^ b)/np.count_nonzero(a | b)


def check_silhouettes(case, level, masks, initial, priority, floors, drift_limit):
    all_pairs = sorted((distance(masks[a], masks[b]), a, b) for a, b in combinations(masks, 2))
    front = min((distance(masks[a][0], masks[b][0]), a, b) for _, a, b in all_pairs)
    focus = min((distance(masks[a], masks[b]), a, b) for a, b in priority)
    drift = max((distance(masks[a], initial[a]), a) for a in masks)
    for result, floor in zip((all_pairs[0], front, focus), floors):
        case.assertGreater(result[0], floor, (level, result))
    case.assertLess(drift[0], drift_limit, (level, drift))
    nearest, a, b = all_pairs[0]
    print(f'LOD{level}: {len(all_pairs)} mask pairs, min {a}/{b} {nearest:.3f}; '
          f'front min {front[0]:.3f}, priority min {focus[0]:.3f}, '
          f'max change vs own LOD0 {drift[0]:.3f}')


class DrapeTests(unittest.TestCase):
    def test_slots(self):
        expected = {'CD_' + c: str(i) for i, c in enumerate(CODES, 840)}
        self.assertEqual(skirts.BY_MODEL, expected)
        self.assertEqual(skirts.CODES, CODES)

    def check_mesh(self, code, level, tab):
        p, n, uv, faces, joints, weights = skirts._geom(code, look(code), level, tab, PALETTE)
        for array in (p, n, uv, weights):
            self.assertTrue(np.isfinite(array).all())
        np.testing.assert_allclose(weights.sum(1), 1., atol=1e-6)
        self.assertTrue((weights >= 0).all())
        self.assertTrue(np.isin(joints[weights > 0], list(PALETTE.values())).all())
        self.assertLessEqual(len(p), LIMITS[level][0])
        self.assertLessEqual(len(faces), LIMITS[level][1])
        prior = 504 if code == '010' and level == 4 else PRIOR[level]
        self.assertLessEqual(len(faces), min(ASSEMBLY[level], prior))
        if code == '041':
            self.assertEqual((len(p), len(faces)), LACE[level])
            self.assertLess(len(p), LACE_PRIOR[level][0])
            self.assertLess(len(faces), LACE_PRIOR[level][1])
            self.assertLess(p[:, 1].max(), .97)

        # Exact weld: UV and facing copies must meet with opposite edge senses.
        vertices, idx = np.unique(p, axis=0, return_inverse=True)
        welded = idx.reshape(-1)[faces]
        edges = np.concatenate([welded[:, [i, (i+1) % 3]] for i in range(3)])
        width = len(vertices)
        directed = edges[:, 0]*width + edges[:, 1]
        self.assertEqual(len(np.unique(directed)), len(directed))
        np.testing.assert_array_equal(np.sort(directed), np.sort(edges[:, 1]*width + edges[:, 0]))
        self.assertEqual(width - len(edges)//2 + len(faces), 0)
        tri = p[faces]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        self.assertGreater(np.linalg.norm(cross, axis=1).min(), 1e-11)

        outer = (uv[:, 0] < .63) & (uv[:, 1] >= .06)
        inner = (uv[:, 0] > .63) & (uv[:, 1] >= .06)
        rows = np.count_nonzero(outer & (uv[:, 0] == uv[0, 0]))
        grid = p[outer].reshape(-1, rows, 3)
        chart = uv[outer].reshape(-1, rows, 2)
        self.assertTrue((np.diff(grid[:, :, 1], axis=1) > 0).all())
        for attr in (p, n, joints, weights):
            np.testing.assert_array_equal(attr[outer][:rows], attr[outer][-rows:])
        np.testing.assert_array_equal(n[inner], -n[outer])
        gap = p[outer] - p[inner]
        np.testing.assert_allclose(np.hypot(gap[:, 0]/skirts._AR, gap[:, 2]), .0018)
        # Lining, not just the outer shell, clears the 1.3 mm waist relief.
        waist = p[inner].reshape(-1, rows, 3)[:, -1]
        meridian = (chart[:, -1, 0] - .03)/.58 * 2*np.pi - np.pi
        r, _, cx, cz = tab.sample(meridian, waist[:, 1], weights=False)
        clearance = np.hypot((waist[:, 0] - cx)/skirts._AR, waist[:, 2] - cz) - r
        self.assertGreater(clearance.min(), .0013)
        # Check the winding even at steep tucks and slit edges.
        exterior = outer[faces].all(axis=1)
        angle = (uv[faces[exterior], 0].mean(1) - .03)/.58 * 2*np.pi - np.pi
        radial = cross[exterior, 0]*np.sin(angle) + cross[exterior, 2]*np.cos(angle)
        self.assertGreater(radial.min(), 0.)
        return profile(grid, chart), (len(p), len(faces))

    def test_closed_budget_and_grayscale_separation(self):
        tab = sections()
        for level, limit in enumerate(LIMITS):
            curves = {}
            peak = np.zeros(2, dtype=int)
            for code in CODES:
                with self.subTest(level=level, code=code):
                    lines, size = self.check_mesh(code, level, tab)
                    peak = np.maximum(peak, size)
                    # Discard uniform hem shifts and changes of overall fullness.
                    curves[code] = lines - lines.mean(axis=1, keepdims=True)
            pairs = []
            for first, second in combinations(CODES, 2):
                delta = curves[first] - curves[second]
                rms = np.sqrt(np.mean(delta**2))
                pairs.append((rms, first, second, abs(delta[0]).max(), abs(delta[1:]).max()))
            rms, first, second, hem, relief = min(pairs)
            print(f'LOD{level}: {len(curves)} closed, peak {peak[0]}v/{peak[1]}t '
                  f'<= {limit[0]}v/{limit[1]}t; 041 {LACE[level][0]}v/{LACE[level][1]}t; '
                  f'{len(pairs)} pairs, closest {first}/{second}: RMS {rms:.2f} mm, '
                  f'max hem/radius delta {hem:.2f}/{relief:.2f} mm')
            self.assertGreater(rms, 3., (first, second, level))

    def test_silhouettes_and_lining(self):
        """Lock the actual outlines and gauge both plies along straight spans."""
        tab = sections()
        initial = {}
        focus = [('010', '091y'), ('024', '091'), ('052', '114y')]
        samples = np.array([(a, b, 4-a-b) for a in range(5) for b in range(5-a)])/4
        for level in range(5):
            masks = {}
            clearance, thickness = 1., 1.
            for code in CODES:
                p, n, uv, faces, _, _ = skirts._geom(code, look(code), level, tab, PALETTE)
                self.assertTrue(((uv >= 0) & (uv <= 1)).all())
                np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1., atol=1e-7)
                self.assertGreaterEqual(p[:, 1].min(), .790)
                chart = (uv[:, 0] < .63) & (uv[:, 1] >= .06)
                edge = chart & (uv[:, 1] == .06)
                # Side of the vent is part of the edition contract.
                sides = skirts._sides('both' if code == '021' else look(code).slit)
                vents = (uv[edge & np.isclose(p[:, 1], .936), 0] - .32)
                np.testing.assert_array_equal(np.sign(vents), np.sign(sides), err_msg=code)
                count = chart[faces].all(1).sum()
                points = p[faces]
                # A fixed radial gap at a vertex alone does not rule out a
                # nearly folded-over ply at a steep return. Check both ways.
                outside = points[:count]
                inside = points[count:2*count]
                for sheet, back in ((outside, inside), (inside, outside)):
                    cross = np.cross(sheet[:, 1]-sheet[:, 0], sheet[:, 2]-sheet[:, 0])
                    normal = cross/np.linalg.norm(cross, axis=1, keepdims=True)
                    gap = np.einsum('ijk,ik->ij', sheet-back[:, ::-1], normal)
                    thickness = min(thickness, float(gap.min()))
                cloud = np.einsum('abc,db->adc', points, samples).reshape(-1, 3)
                x, y, z = cloud.T
                _, _, cx, cz = tab.sample(np.zeros_like(y), y, weights=False)
                x, z = (x-cx)/skirts._AR, z-cz
                r, _, _, _ = tab.sample(np.arctan2(x, z), y, weights=False)
                clearance = min(clearance, float((np.hypot(x, z)-r).min()))
                masks[code] = silhouettes(p, faces)
            self.assertGreater(clearance, .004)
            self.assertGreater(thickness, .0002)
            if level == 0:
                initial = masks
            check_silhouettes(self, level, masks, initial, focus, (.18, .12, .32), .20)
            print(f'  sampled clearance {clearance*1000:.3f} mm; '
                  f'normal spacing {thickness*1000:.3f} mm')

    def test_stride_over_changing_thigh_support(self):
        # A convex hull can abruptly leave the thighs for the pelvis. Even
        # with that change of support, cloth must move without folding over.
        tab = sections()
        tab.w.fill(0)
        below = tab.y[:, None] < .865
        tab.w[:, :, 0] = ~below
        tab.w[:, :, 1] = below * np.clip(.5 + np.sin(tab.a), 0, 1)
        tab.w[:, :, 2] = below - tab.w[:, :, 1]
        for level in (0, 3):
            p, n, uv, f, joints, weights = skirts._geom('010', look('010'), level, tab, PALETTE)
            outer = (uv[:, 0] < .63) & (uv[:, 1] >= .06)
            f = f[outer[f].all(1)]
            q, normal = p.copy(), n.copy()
            for joint, degrees in ((1, -60), (2, 30)):
                a = np.deg2rad(degrees)
                c, s = np.cos(a), np.sin(a)
                delta = np.array([[c-1, s], [-s, c-1]])
                w = (weights * (joints == joint)).sum(1, keepdims=True)
                q[:, 1:] += w * ((p[:, 1:] - [.872, .003]) @ delta)
                normal[:, 1:] += w * (n[:, 1:] @ delta)
            self.assertGreater(np.max(abs(q[outer]-p[outer])), .025)
            self.assertGreater(dot(geometric_normals(q[f]), normal[f].mean(1)).min(), 0.)
            def lengths(t):
                return np.linalg.norm(t - np.roll(t, 1, axis=1), axis=2)
            self.assertLess((lengths(q[f]) / lengths(p[f])).max(), 2.)

    def test_cut_landmarks(self):
        tab = sections()
        hems = {}
        for code in ('010', '021', '041', '107', '114y', '145'):
            p, _, uv, _, _, _ = skirts._geom(code, look(code), 0, tab, PALETTE)
            edge = (uv[:, 0] < .63) & (uv[:, 1] == .06)
            hems[code] = p[edge, 1]
            if code == '145':
                front = np.interp(.32, uv[edge, 0], hems[code])
                self.assertGreater(front - hems[code][0], .045)
        lily = hems['010'][:-1]
        valleys = (lily < np.roll(lily, 1)) & (lily < np.roll(lily, -1))
        self.assertEqual(valleys.sum(), 5)
        for code in ('021', '107'):
            y = hems[code]
            np.testing.assert_allclose(y, y[::-1])
            self.assertEqual(np.isclose(y, .936).sum(), 2)
        for code in ('041', '114y'):
            y = hems[code]
            self.assertLess(min(y[:12]), y[0] - .02)
            self.assertLess(min(y[-12:]), y[-1] - .02)

    def check_outline(self, code, level, tab):
        p, n, uv, f, joints, weights = skirts._geom(code, look(code), level, tab, PALETTE)
        prior = (4480, 2592, 1680, 896, 480 if code == '010' else 560)[level]
        delta = len(f) - prior
        self.assertLessEqual(delta, (850, 480, 350, 80, 0)[level])
        outer = (uv[:, 0] < .63) & (uv[:, 1] >= .06)
        count = outer[f].all(1).sum()
        if level == 0 and code != '041':
            self.assertGreater(np.count_nonzero(outer & (uv[:, 1] == .06))-1, 70)

        # Equal positions alone leave cracks when the outline is pushed
        # along split normals. Check every UV/binding copy, not just a seam.
        _, first, inv = np.unique(p, axis=0, return_index=True, return_inverse=True)
        inv = inv.ravel()
        for attr in (n, joints, weights):
            np.testing.assert_array_equal(attr, attr[first[inv]])
        tri = p[f]
        fn = geometric_normals(tri)
        corner = dot(fn[:, None], n[f])
        self.assertGreater(corner[:2*count].min(), .45)
        self.assertGreater(corner[2*count:].min(), .10)
        # Exercise both plies and the piping at three outline widths.
        outline = min(dot(fn, geometric_normals((p+width*n)[f])).min()
                      for width in (.001, .003, .005))
        self.assertGreater(outline, .6)

        # Check each angle of the triangle, in both charts. Use the
        # actual surface direction as well as the pattern meridian.
        sheet = f[:2*count]
        a = (uv[outer, 0]-.03)/.58 * (2*np.pi) - np.pi
        ray = np.stack((np.sin(a), np.zeros_like(a), np.cos(a)), 1)
        signed = np.vstack((ray, -ray))
        radial = dot(fn[:2*count, None], signed[sheet]).min()
        actual = unit(tri[:2*count].mean(1)*[1, 0, 1])
        actual[count:] *= -1
        self.assertGreater(radial, .15)
        self.assertGreater(dot(fn[:2*count], actual).min(), .25)

        # Each facing spans four triangles. Its outward direction is
        # perpendicular to the through-thickness and the cut, not ±Y.
        rim = tri[2*count:].reshape(-1, 4, 3, 3)
        start, end = rim[:, 0, 1], rim[:, 0, 0]
        inner0, inner1 = rim[:, 3, 1], rim[:, 3, 2]
        guide = unit(np.cross((end-start)+(inner1-inner0), (start-inner0)+(end-inner1)))
        facing = dot(fn[2*count:].reshape(-1, 4, 3), guide[:, None]).min()
        self.assertGreater(facing, .2)

        # Pair real triangles by their welded edge, including the rear seam.
        welded = inv[f]
        other = np.roll(welded, -1, axis=1)
        key = np.minimum(welded, other)*len(p) + np.maximum(welded, other)
        pairs = np.argsort(key, axis=None).reshape(-1, 2)
        np.testing.assert_array_equal(key.flat[pairs[:, 0]], key.flat[pairs[:, 1]])
        left, right = (pairs//3).T
        across = dot(fn[left], fn[right])
        folds = across[(left < 2*count) & (right < 2*count)].min()
        smooth = dot(n[sheet], np.roll(n[sheet], -1, axis=1)).min()
        self.assertGreater(folds, .3)
        self.assertGreater(smooth, .7)
        self.assertGreater(across.min(), -.3)  # also bound the actual turn over the piping

        # The chord, not only its endpoints, must clear the swept table.
        t = np.arange(1, 8)/8
        ends = f.ravel()[pairs[:, 0]]
        nexts = np.roll(f, -1, axis=1).ravel()[pairs[:, 0]]
        samples = p[ends, None] + (p[nexts]-p[ends])[:, None]*t[:, None]
        x, y, z = samples.reshape(-1, 3).T
        _, _, cx, cz = tab.sample(np.zeros_like(y), y, weights=False)
        x, z = (x-cx)/skirts._AR, z-cz
        r, _, _, _ = tab.sample(np.arctan2(x, z), y, weights=False)
        clearance = np.min(np.hypot(x, z)-r)
        self.assertGreater(clearance, .004)
        return delta, [radial, corner[:2*count].min(), corner[2*count:].min(),
                       facing, folds, smooth, outline, 1000*clearance]

    def test_true_normals_weld_and_outline(self):
        for table in (sections, tapered_sections):
            tab = table()
            for level in range(5):
                worst = np.full(8, np.inf)
                peak = 0
                for code in CODES:
                    with self.subTest(table=table.__name__, level=level, code=code):
                        delta, metrics = self.check_outline(code, level, tab)
                        peak = max(peak, delta)
                        worst = np.minimum(worst, metrics)
                print(f'{table.__name__} LOD{level}, max +{peak} triangles; '
                      'min radial/sheet/rim/facing/folds/smooth/outline/chord-mm: '
                      + ' '.join(f'{v:.3f}' for v in worst))

    def test_real_atlases(self):
        tab = sections()
        for code in CODES:
            with self.subTest(code=code):
                image, stitches = skirts._atlas(code, look(code), tab)
                self.assertGreater(np.asarray(stitches)[:,35:620].max(), 200)
                self.assertEqual(np.asarray(stitches)[:,670:].max(), 0)
                self.assertEqual((image.mode, image.size), ('RGBA', (1024, 1024)))
                pixels = np.asarray(image)
                self.assertGreater(np.ptp(pixels[75:980, 35:620, :3]), 30)
                alpha = pixels[:, :, 3]
                if code == '041':
                    net = alpha[75:440, 35:620]
                    self.assertLess(net.min(), 60)
                    self.assertEqual(net.max(), 255)
                    self.assertLess(alpha[75:980, 670:980].max(), 80)
                else:
                    self.assertTrue((alpha == 255).all())
                print(f'{code}: {image.mode} 1024x1024, alpha={alpha.min()}..{alpha.max()}')


if __name__ == '__main__':
    unittest.main()
