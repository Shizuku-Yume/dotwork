"""Spec table and synthetic-swatch checks for look_legwear; no game assets."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
sys.path.insert(0, str(ROOT/'Z_FemaleGlamour'))

import look_legwear
import stocking_studio
from couture_materials import ADULT_CODES

SKIN = (209, 177, 148)
ACTIVE = ADULT_CODES - {'114', '114y', '145'}  # the 56 active adult forms


def sleeve(y, a, sign=1):
    """Independent tapered cylindrical swatch, anterior at azimuth zero."""
    y, a = [t.ravel() for t in np.broadcast_arrays(y, a)]
    r = .036+.039*y
    x, z = np.sin(a), np.cos(a)
    return (np.column_stack((sign*(.085+r*x), y, -.019+r*z)),
            np.column_stack((sign*x, np.zeros_like(y), z)))



def check_spec(spec):
    lining, dye, denier, top, motif, heel, side = spec
    for hexv in (lining, dye):
        assert isinstance(hexv, str) and len(hexv) == 6
        bytes.fromhex(hexv)
    assert denier in stocking_studio._DENSITY
    assert top is None or .2 < top < .95
    assert motif in stocking_studio._MOTIFS
    assert heel in ('french', 'cuban', 'plain')
    assert side in (-1, 0, 1)


class Foundations(unittest.TestCase):
    def test_schema_pilots_and_full_coverage(self):
        self.assertEqual(set(look_legwear.FOUNDATIONS), ACTIVE)
        self.assertEqual(len(look_legwear.FOUNDATIONS), 56)
        for code in ('025', '039', '048', '114', '114y', '145'):
            self.assertNotIn(code, look_legwear.FOUNDATIONS)
        for spec in list(look_legwear.FOUNDATIONS.values()) + list(
                look_legwear.OTHER_LEG.values()):
            check_spec(spec)
        self.assertEqual(set(look_legwear.OTHER_LEG),
                         {'039y', '049'})  # asymmetric dyes/tops
        self.assertTrue(set(look_legwear.DETAIL) <= ACTIVE)

    def test_every_form_shades_and_is_distinct(self):
        y, a = np.meshgrid(np.linspace(.16, .78, 40), np.linspace(0, np.pi, 40))
        p, n = sleeve(y, a)
        seen = {}
        for code in sorted(look_legwear.FOUNDATIONS):
            rgb = look_legwear.shade(code, p, n, SKIN)
            self.assertEqual(rgb.shape, (len(p), 3))
            covered = np.any(rgb != SKIN, axis=1)
            self.assertGreater(covered.sum(), 40, code)
            seen[code] = rgb.tobytes()
            top = look_legwear.FOUNDATIONS[code][3]
            if top is not None:
                above, _ = sleeve(top+.08, 0)
                np.testing.assert_array_equal(
                    look_legwear.shade(code, above, None, SKIN)[0], SKIN)

class Shading(unittest.TestCase):
    def test_tights_welt_sits_at_actual_waist(self):
        # '022' is tights: at y=.985 a fixed .96 welt would leave bare skin.
        p, n = sleeve(.985, 0)
        rgb = look_legwear.shade('022', p, n, SKIN)[0]
        self.assertFalse(np.array_equal(rgb, SKIN))
        # Studio default still ends at .96: same point stays bare there.
        bare = stocking_studio.shade(p, n, SKIN, denier=15, dye=(21, 19, 27),
                                     top=None)[0]
        np.testing.assert_array_equal(bare, SKIN)
        # Explicit caller waist is honoured and moves the band.
        below = stocking_studio.shade(p, n, SKIN, denier=15,
                                      dye=(21, 19, 27), top=None, waist=.90)
        np.testing.assert_array_equal(below[0], SKIN)
        moved = stocking_studio.shade(p, n, SKIN, denier=15,
                                      dye=(21, 19, 27), top=None, waist=1.0)
        self.assertFalse(np.array_equal(moved[0], SKIN))
        # Default legwear waist equals the draft formula, sample by sample.
        p, n = sleeve(np.array([.97, .985, .995]), np.zeros(3))
        np.testing.assert_array_equal(
            look_legwear.shade('022', p, n, SKIN),
            look_legwear.shade('022', p, n, SKIN,
                               waist=look_legwear._waist(p)))

    def test_split_legs_differ_and_symmetric_leg_matches(self):
        y, a = np.meshgrid(np.linspace(.2, .6, 30), np.linspace(0, np.pi, 30))
        pr, nr = sleeve(y, a, 1)
        pl, nl = sleeve(y, a, -1)
        p, n = np.concatenate((pl, pr)), np.concatenate((nl, nr))
        for code, equal in (('049', False), ('039y', False), ('033', True)):
            rgb = look_legwear.shade(code, p, n, SKIN)
            left, right = rgb[:len(pl)], rgb[len(pl):]
            same = np.array_equal(left, right)
            self.assertEqual(same, equal, code)
        # The shorter grey leg of 049 ends below the black thigh-high.
        self.assertLess(look_legwear.OTHER_LEG['049'][3],
                        look_legwear.FOUNDATIONS['049'][3])

    def test_detail_embellishments(self):
        # 050: two blue rings on a white calf sock.
        p, n = sleeve(np.array([.30, .33, .36]), np.zeros(3))
        ring, gap, ring2 = look_legwear.shade('050', p, n, SKIN).astype(int)
        base = stocking_studio.shade(p, n, SKIN, denier=20,
                                     dye=(242, 245, 251), top=.44)[0].astype(int)
        self.assertGreater(ring[2]-ring[0], base[2]-base[0])  # bluer ring
        self.assertLess(np.linalg.norm(ring-ring2), np.linalg.norm(gap-ring))
        # 107: red rose yarn over white ground.
        y, a = np.meshgrid(np.linspace(.2, .8, 60), np.linspace(.4, 2.6, 60))
        p, n = sleeve(y, a)
        rgb = look_legwear.shade('107', p, n, SKIN).astype(int)
        plain = stocking_studio.shade(p, n, SKIN, denier=20,
                                      dye=(241, 236, 226)).astype(int)
        self.assertGreater((rgb[:, 0]-rgb[:, 2]).max()
                           - (plain[:, 0]-plain[:, 2]).max(), 30)
        # 033: jade fades to deep teal toward the waist.
        p, n = sleeve(np.array([.15, .55, .92]), np.zeros(3))
        lo, mid, hi = look_legwear.shade('033', p, n, SKIN).astype(int)
        self.assertGreater(np.linalg.norm(hi-lo), 40)
        # 049y: stripe rings wrap the full leg, unlike a seam.
        ringy = .145+.045*8
        yv = np.array([ringy-.012, ringy, ringy+.012])
        p, n = sleeve(yv, np.pi)
        c = stocking_studio.shade(p, n, SKIN, motif='stripe')
        self.assertLess(int(c[1, 0]), int(c[0, 0]))

    def test_new_motifs_are_distinct_and_localised(self):
        y, a = np.meshgrid(np.linspace(.18, .62, 80), np.linspace(-np.pi, np.pi, 120))
        p, n = sleeve(y, a)
        ground = stocking_studio.shade(p, n, SKIN, motif='plain', top=.60)
        masks = {}
        for motif in ('thorn', 'paw', 'stripe', 'lace'):
            rgb = stocking_studio.shade(p, n, SKIN, motif=motif, top=.60)
            changed = np.any(rgb != ground, axis=1)
            self.assertGreater(changed.sum(), 40, motif)
            masks[motif] = changed
        seam = stocking_studio.shade(p, n, SKIN, motif='seam', top=.60)
        self.assertGreater(np.count_nonzero(
            np.any(seam != stocking_studio.shade(p, n, SKIN, motif='thorn',
                                                top=.60), axis=1)), 40)
        self.assertFalse(masks['thorn'][abs(a.ravel()) < 2.2].any())
        # Lace only touches the border: a leg swatch ends below it anyway, so
        # verify on a thigh-high where the welt is at .72.
        y, a = np.meshgrid(np.linspace(.5, .74, 60), np.linspace(-np.pi, np.pi, 60))
        p, n = sleeve(y, a)
        lace = stocking_studio.shade(p, n, SKIN, motif='lace', top=.72)
        plain = stocking_studio.shade(p, n, SKIN, motif='plain', top=.72)
        border = y.ravel() > .665
        self.assertGreater(np.count_nonzero(
            np.any(lace[border] != plain[border], axis=1)), 40)
        np.testing.assert_array_equal(lace[~border], plain[~border])
        # Rings never bridge the gap between the legs.
        inner, inner_n = sleeve(.33, 0)
        inner[:, 0] = .005
        np.testing.assert_array_equal(
            stocking_studio.shade(inner, inner_n, SKIN, motif='stripe'),
            stocking_studio.shade(inner, inner_n, SKIN, motif='plain'))

    def test_option_contract(self):
        p, n = sleeve(.3, 0)
        for kw in ({'waist': .9, 'top': .7}, {'waist': np.zeros(5)},
                   {'waist': np.nan}, {'waist': -.2},
                   {'accent': (1, 2)}, {'gradient': ((1, 2, 3), .8, .4)},
                   {'gradient': ((1, 2, 3), .1, np.nan)}):
            with self.assertRaises(ValueError, msg=str(kw)):
                stocking_studio.shade(p, n, SKIN, **kw)
        with self.assertRaises(KeyError):
            look_legwear.shade('114', p, n, SKIN)
        with self.assertRaises(ValueError):
            look_legwear.shade('022', np.array([[np.nan, 0, 0]]), n, SKIN)
        self.assertEqual(look_legwear.shade('090', p[:0], n[:0], SKIN).shape,
                         (0, 3))


if __name__ == '__main__':
    unittest.main()
