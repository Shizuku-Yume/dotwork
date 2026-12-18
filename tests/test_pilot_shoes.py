"""Validate all 56 couture shoe builds against the real AC_024 carrier:
five-LOD budgets, skinning, manifold shells, ground contact, shaft fit,
and pairwise-distinct geometry (no colourway clones)."""
from pathlib import Path
import sys
import unittest

import numpy as np
from compression import zstd

repo = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(repo / 'Z_FemaleGlamour'), str(repo / 'tools')]
import couture_shoes as cs
import make_female_glamour as g
import pilot_shoes as ps


CODES = ('010 021 021x 022 022e 022x 022y 023 023q 023y 024 024y 025y 027 027y '
         '031 031y 033 033y 034 034y 036 036y 037 037y 039y 041 044 044y 048y '
         '049 049y 050 050y 052 052y 054 054y 090 090y 091 091y 092 092y 093 093y '
         '097 097y 098 099 099y 100 107 107q 113 163').split()
BOOTS = [c for c in CODES if ps.SPEC[c]['shaft']]
RED_SOLES = {'041', '023', '023q', '023y'}


def carrier_budgets():
    """Real visible-shape LOD budgets from the base AC_024 carrier."""
    raw = zstd.decompress((g.BASE_ROMFS / 'Character/AC/024/AC_024.bfres.zst').read_bytes())
    _, _, shapes = g.parse_bfres_all_lods(raw)
    vis = next(s for s in shapes if 'Shadow' not in s['name'])
    out = []
    for ld in vis['lods']:
        out.append((ld['end_v'] - ld['first_v'], ld['idx_cnt'] // 3))
    shd = next(s for s in shapes if 'Shadow' in s['name'])['lods'][0]
    return out, (shd['end_v'] - shd['first_v'], shd['idx_cnt'] // 3)


def section(p, faces, height):
    """Triangle section rings at a height plane, like test_boot_shell."""
    above = p[faces, 1] > height
    mask = above.any(axis=1) & ~above.all(axis=1)
    tri, high = faces[mask], above[mask]
    up = np.argmax(~high & np.roll(high, -1, axis=1), axis=1)
    down = np.argmax(high & np.roll(~high, -1, axis=1), axis=1)
    links = {}
    for face, i, j in zip(tri, up, down):
        links[(face[i], face[(i + 1) % 3])] = (face[(j + 1) % 3], face[j])
    assert len(links) == len(tri) and set(links) == set(links.values())
    while links:
        key = first = next(iter(links))
        ring = [first]
        while key in links:
            key = links.pop(key)
            ring.append(key)
        pts = p[np.asarray(ring)]
        x, z = pts[:, 0], pts[:, 2]
        yield ring, (x @ np.roll(z, -1) - z @ np.roll(x, -1)) / 2


class PilotShell(unittest.TestCase):
    _budgets = None
    _inv = None

    @classmethod
    def budgets(cls):
        if cls._budgets is None:
            cls._budgets = carrier_budgets()
        return cls._budgets

    @classmethod
    def inv_bind(cls):
        if cls._inv is None:
            donor = zstd.decompress((g.BASE_ROMFS / 'Character/CD/023/CD_023.bfres.zst').read_bytes())
            _, cls._inv = g.build_ac024_foot_carrier_template(donor, full_leg=True)
        return cls._inv

    def check_shell(self, p, n, uv, f, ib, wb):
        self.assertTrue(np.isfinite(p).all() and np.isfinite(n).all() and np.isfinite(uv).all())
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5)
        np.testing.assert_allclose(wb.sum(axis=1), 1, atol=1e-5)
        self.assertTrue((wb >= 0).all())
        self.assertTrue(((uv >= 0) & (uv <= 1)).all())
        self.assertEqual(f.shape[1], 3)
        self.assertLess(f.max(), len(p))
        a, b, c = p[f].transpose(1, 0, 2)
        cross = np.cross(b - a, c - a)
        dot = np.sum(cross * n[f].mean(axis=1), axis=1)
        fn = np.linalg.norm(cross, axis=1)
        reg = ((uv[f, 0] >= .5).astype(int) + 2 * (uv[f, 1] >= .5).astype(int))[:, 0]
        # Outer-shell faces: smoothed normals must agree with winding. The
        # buried seat-junction shelf (region 1, under the sole where it meets
        # the heel) legitimately creases — but nothing else may flip.
        fm = p[f].mean(axis=1)
        seat_zone = (reg == 1) & (fm[:, 1] < .09) & (fm[:, 2] < -.01)
        self.assertTrue((dot[reg == 0] > 0).all())
        self.assertTrue((dot / fn > -.5).all() or
                        bool(((dot / fn > -.5) | seat_zone).all()))
        # Welded by position+weights: every directed edge has exactly one
        # counterpart, i.e. a closed oriented manifold.
        v, index = np.unique(np.column_stack((p, ib, wb)), axis=0, return_inverse=True)
        v = v[:, :3]
        tri = index[f]
        edge = np.column_stack((tri.ravel(), np.roll(tri, -1, axis=1).ravel()))
        directed = edge[:, 0] * len(v) + edge[:, 1]
        reverse = edge[:, 1] * len(v) + edge[:, 0]
        self.assertEqual(len(np.unique(directed)), len(edge))
        np.testing.assert_array_equal(np.sort(directed), np.sort(reverse))
        self.assertEqual(len(np.unique(tri)) - len(edge) // 2 + len(tri), 2)

    def check_ground(self, p, f):
        """Both ground contacts: heel column at the rear, sole at the ball."""
        self.assertAlmostEqual(float(p[:, 1].min()), 0, delta=2e-3)
        low = (p[f, 1] < 2e-3).all(axis=1)
        fm = p[f].mean(axis=1)
        self.assertTrue((low & (fm[:, 2] < -.03)).any())
        self.assertTrue((low & (fm[:, 2] > .04)).any())
        # A real column of faces straddles mid-heel height at the rear —
        # the manifold check above already proves it's closed.
        straddle = (p[f, 1] > .045).any(axis=1) & ~(p[f, 1] > .045).all(axis=1)
        rear = p[f, 2].max(axis=1) < -.015
        self.assertGreaterEqual((straddle & rear).sum(), 8)
        # Closed toe: the tip actually reaches past the stock forefoot cut.
        self.assertGreater(float(p[:, 2].max()), .13)

    def test_all_forms(self):
        lods_budget, shadow_budget = self.budgets()
        for code in CODES:
            with self.subTest(code=code):
                lods, at = ps.build(g, code, leg1=ps.needs_leg1(code))
                self.assertEqual(len(lods), 5)
                self.assertEqual(at.size, (1024, 1024))
                prev_v = float('inf')
                for level, (p, n, uv, f, ib, wb) in enumerate(lods):
                    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5)
                    np.testing.assert_allclose(wb.sum(axis=1), 1, atol=1e-5)
                    self.assertTrue((wb >= 0).all())
                    self.assertTrue(np.isfinite(p).all() and np.isfinite(uv).all())
                    self.assertTrue(((uv >= 0) & (uv <= 1)).all())
                    a, b, c = p[f].transpose(1, 0, 2)
                    cross = np.cross(b - a, c - a)
                    self.assertGreater(np.linalg.norm(cross, axis=1).min(), 1e-10)
                    # Manifold on the closed core only: details (bows, folds,
                    # ribbons, straps) are intentionally open two-sided sheets.
                    m_core = cs.Last(level)
                    ps._shell(m_core, code)
                    ps._heel(m_core, g, code)
                    core_n = len(m_core.faces)
                    for side_faces in np.split(f, 2):
                        core = side_faces[:core_n]
                        self.check_shell(p, n, uv, core, ib, wb)
                        self.check_ground(p, core)
                    # Five-LOD budgets: never exceed the carrier slot.
                    vb, tb = lods_budget[level]
                    self.assertLessEqual(len(p), vb, f'{code} LOD{level} verts {len(p)}>{vb}')
                    self.assertLessEqual(len(f), tb, f'{code} LOD{level} tris {len(f)}>{tb}')
                    self.assertLess(len(p), prev_v)
                    prev_v = len(p)
                    # Every emitted palette index exists on the carrier.
                    pals = set(map(int, np.unique(ib)))
                    self.assertTrue(pals <= set(self.inv_bind()),
                                    f'{code} LOD{level}: {pals - set(self.inv_bind())}')
                # Shadow mesh: some LOD must fit the shadow slot.
                self.assertTrue(any(len(l[0]) <= shadow_budget[0] and len(l[3]) <= shadow_budget[1]
                                    for l in lods), f'{code} no LOD fits shadow {shadow_budget}')

    def test_shaft_contains_host_tuck(self):
        """Boot shafts must contain the leg the host prep tucked inside the
        stock shaft ellipse (-7mm inset, same margin wardrobe uses)."""
        for code in BOOTS:
            host = ps.host_shoe(code)
            host_cuff = cs.cuff_height(host) + .056  # end of the tuck's ease
            rows = np.asarray(ps._SHAFT_ROWS[ps.SPEC[code]['shaft']], float)
            my_cuff = ps.cuff_height(code)
            self.assertGreaterEqual(my_cuff + .01, host_cuff - .05,
                                    f'{code} cuff {my_cuff} leaves a tucked band above it')
            for y in np.linspace(.104, min(host_cuff, my_cuff), 40):
                hx, hz, hrx, hrz = (float(v[0]) for v in cs.shaft_profile(host, np.asarray([y])))
                mx, mz, mrx, mrz = cs._sample(rows, np.asarray([y]) * 1000).T
                mx, mz, mrx, mrz = (float(v[0]) / 1000 for v in (mx, mz, mrx, mrz))
                # Stock ellipse (-inset) must sit inside my outer ellipse.
                fit_x = abs(hx - mx) + max(0, hrx - .007) <= mrx + 1e-3
                fit_z = abs(hz - mz) + max(0, hrz - .007) <= mrz + 1e-3
                self.assertTrue(fit_x and fit_z,
                    f'{code} y={y:.3f}: host ({hx:.3f},{hz:.3f},{hrx:.3f},{hrz:.3f}) '
                    f'vs mine ({mx:.3f},{mz:.3f},{mrx:.3f},{mrz:.3f})')

    def test_leg1_weights(self):
        """Thigh sections must weight onto Jnt_*_Leg1 when asked."""
        for code in ps.LEG1_CODES:
            with self.subTest(code=code):
                lods, _ = ps.build(g, code, leg1=True)
                p, _, _, _, ib, wb = lods[0]
                for side, pal in ((1, ps.LEG1_PAL['L']), (-1, ps.LEG1_PAL['R'])):
                    thigh = (np.sign(p[:, 0]) == side) & (p[:, 1] > .50)
                    self.assertGreater(thigh.sum(), 20)
                    slot = (ib[thigh] == pal)
                    self.assertTrue(slot.any(), 'thigh verts never touch Leg1')
                    self.assertGreater(float(wb[thigh][slot].mean()), .8)
                # Without leg1 the same verts stay on the shin (fallback).
                lods2, _ = ps.build(g, code, leg1=False)
                self.assertNotIn(ps.LEG1_PAL['L'], set(lods2[0][4].ravel()))
                self.assertNotIn(ps.LEG1_PAL['R'], set(lods2[0][4].ravel()))

    def test_leg1_consistency(self):
        """Any shaft ending above the knee blend band needs Leg1 weighting."""
        for code in BOOTS:
            self.assertEqual(ps.cuff_height(code) > .49, ps.needs_leg1(code), code)

    def test_distinct_geometry(self):
        """No colourway clones: every form's LOD0 mesh is a different mesh."""
        sigs = {}
        for code in CODES:
            lods, _ = ps.build(g, code, leg1=ps.needs_leg1(code))
            p, f = lods[0][0], lods[0][3]
            sigs[code] = (len(p), len(f), hash(p.round(6).tobytes() + f.tobytes()))
        self.assertEqual(len(set(sigs.values())), len(CODES),
                         [c for c in CODES if list(sigs.values()).count(sigs[c]) > 1])
        # Pilots keep their authored last choices.
        pilot_keys = {'010': ('point', 5, 'stiletto'), '041': ('point', 5, 'stiletto'),
                      '037': ('round', 16, 'wedge'), '031': ('point', 5, 'stiletto'),
                      '098': ('point', 5, 'bamboo'), '090': ('curl', 6, 'stiletto'),
                      '054': ('point', 5, 'block'), '023': ('point', 6, 'cuban')}
        for code, want in pilot_keys.items():
            spec = ps.SPEC[code]
            self.assertEqual((spec['toe'], spec['thick'], spec['heel']), want, code)

    def test_heel_styles(self):
        """Distinct heel columns; never a straight cylinder."""
        for code in CODES:
            lv = np.asarray(ps._heel_levels(ps.SPEC[code]['heel'], .08))
            # A cylinder keeps rx, rz and zoff constant along the column.
            self.assertGreater(float(np.ptp(lv[:, 1:4], axis=0).max()), 1e-4,
                               f'{code} {ps.SPEC[code]["heel"]} is a cylinder')

    def test_host_and_atlas(self):
        for code in CODES:
            host = ps.host_shoe(code)
            self.assertIn(host, g.PALETTES)
            if ps.SPEC[code]['shaft']:
                self.assertIn(host, cs.BOOT_CODES)
            else:
                self.assertEqual(cs.cover_height(host), 0)
            at = np.asarray(ps.atlas(code))
            upper, sole, trim, lining = ps.SPEC[code]['pal']
            # Quadrant centres carry the palette.
            self.assertLess(np.abs(at[128, 640, :3].astype(int) - sole).max(), 4)
            self.assertLess(np.abs(at[640, 128, :3].astype(int) - trim).max(), 4)
            self.assertLess(np.abs(at[640, 640, :3].astype(int) - lining).max(), 4)
            self.assertTrue((at[128, 256, :3].astype(int) - upper).max() < 40)
        # Red-sole designs really paint the sole quadrant red.
        for code in RED_SOLES:
            self.assertEqual(ps.host_shoe(code), '930')
            at = np.asarray(ps.atlas(code))
            px = at[128, 640, :3].astype(int)
            self.assertGreater(px[0] - px[1], 60)


if __name__ == '__main__':
    unittest.main()
