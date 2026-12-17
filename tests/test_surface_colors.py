"""Exercises the continuous layer on synthetic bind-space probes only."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Z_FemaleGlamour'))
import couture_materials as cm
import hosiery
import surface_colors as surface
import pattern_cut
import fitted


EXCLUDED = set('025 039 048 033 036 044'.split())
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

    def test_no_cloth_over_neck_or_upper_arm(self):
        for code in CODES:
            x = np.linspace(-.128,.128,181)
            q = arc(x,1.38,.05)
            hi,lo,_ = pattern_cut.edges(code,q)
            self.assertTrue((hi<1.33).all(),code)
            self.assertTrue((hi>lo).all(),code)
            self.assertTrue((lo>1.03).all(),code)

    def test_cuts_separate_top_and_waist_in_both_views(self):
        # Deliberately coarse: both waist edges fall inside a single quad.
        p = arc([-.045,.045],np.array([.86,1.15,1.36])[:,None],.095)
        f = np.array([[0,1,2],[1,3,2],[2,3,4],[3,5,4]])
        n = np.tile([0.,0.,1.],(6,1))
        ib = np.tile(np.arange(4),(6,1))
        weights = np.tile([1.,0.,0.,0.],(6,1))
        for code in CODES:
            for z in (.095,-.095):
                p[:,2] = z
                mesh,skin,cloth = pattern_cut.cut(code,(p,n,p[:,:2],f,ib,weights,n,np.ones(6)))
                bounds = mesh[0][cloth,1]
                lower = bounds[bounds.max(1)<=1.]
                self.assertGreater(len(lower),0,code)
                if hosiery.LOOK[code].top is None:
                    self.assertGreaterEqual(lower.max(),.987,code)
                else:
                    self.assertLess(lower.max(),.96,code)
                self.assertTrue((bounds.min(1)>1.03).any(),code)
                self.assertFalse(((bounds.min(1)<1.) & (bounds.max(1)>1.)).any(),code)
                self.assertGreater(mesh[0][skin,1].max(),1.33,code)
                # Each of the three seams has a wall joining the skin to
                # the raised textile, not a second surface under the cloth.
                seam = np.intersect1d(skin,cloth)
                points = mesh[0][seam]
                distances = abs(points[:,1]-np.stack(pattern_cut.edges(code,points)))
                self.assertTrue((distances.min(1)<.00056).all(),code)
                for v in seam:
                    adjacent = np.unique(cloth[(cloth==v).any(1)])
                    same_uv = (mesh[2][adjacent]==mesh[2][v]).all(1)
                    crest = adjacent[same_uv & (adjacent!=v)]
                    self.assertEqual(len(crest),1,code)
                    self.assertGreater(np.linalg.norm(mesh[0][crest[0]]-mesh[0][v]),.001,code)

    def test_neckline_shares_weights_at_uv_split(self):
        p = arc([0.,.06,-.06,0.,.06,-.06],[1.12,1.36,1.36]*2,.08)
        n = np.tile([0.,0.,1.],(6,1))
        f = np.array([[0,1,2],[3,5,4]])
        ib = np.tile([0,1,2,3],(6,1))
        weights = np.array([[1,0,0,0],[0,.7,.3,0],[0,.2,.8,0]]*2,'f')
        level = (p,n,p[:,:2],f,ib,weights,n,np.ones(6))
        mesh,skin,cloth = pattern_cut.cut('021',level)
        common = np.intersect1d(skin,cloth)
        self.assertEqual(len(common),4)
        for vertex in common:
            twin = common[(mesh[0][common]==mesh[0][vertex]).all(1)]
            self.assertEqual(len(twin),2)
            np.testing.assert_array_equal(mesh[5][twin[0]],mesh[5][twin[1]])
            self.assertGreater(np.count_nonzero(mesh[5][vertex]),1)

    def test_short_socks_stop_at_the_cuff(self):
        for code in ('034y','050y','052y'):
            p = arc(.068,.765,.09)
            np.testing.assert_array_equal(surface.shade(code,p,p),hosiery.shade(code,p,p))

    def test_cuff_to_waist_continuity(self):
        for code in CODES:
            cuff = hosiery.LOOK[code].top
            if cuff is None or cuff<.65 or not cm._LOOKS[code].garters:
                continue
            y = np.linspace(cuff - .001, .917, 467)[:, None]
            p = arc([.068, -.068, .062, -.062], y,
                    (.085 + .012 * np.sin(23 * y)) * np.array([1, 1, -1, -1]))
            n = arc(np.zeros(len(p)), 0., np.sign(p[:, 2]))
            original = hosiery.shade(code, p, n)
            with self.subTest(code=code):
                self.assertGreater(distance(surface.shade(code, p, n), original).min(), 12)

    def test_exposed_thigh_has_no_normal_driven_side_stripe(self):
        p = arc([.117,-.117],np.linspace(.755,.875,61)[:,None],.024)
        for code in ('039y','092','092y','100'):
            for slope in (.41,.44,.47):
                n = arc(slope*np.sign(p[:,0]),0.,np.sqrt(1.-slope**2))
                expected = np.broadcast_to(cm.LIGHTSKIN_RGB[code],p.shape)
                np.testing.assert_array_equal(surface.shade(code,p,n),expected)

    def test_inner_thigh_is_clear_between_cuff_and_join(self):
        # Both sides of the split chart, including the back of the thigh.
        p = arc([-.022,.022,-.024,.024], np.linspace(.753,.830,155)[:,None],
                [-.014,-.014,-.035,-.035])
        n = arc(-np.sign(p[:,0]),0.,0.)
        for code in CODES:
            if hosiery.LOOK[code].top is None:
                continue
            with self.subTest(code=code):
                h = np.empty(len(p),'f')
                rgb = surface.shade(code,p,n,relief=h)
                np.testing.assert_array_equal(rgb,hosiery.shade(code,p,n))
                np.testing.assert_array_equal(h,0)

    def test_stocking_sides_and_no_invented_skirt(self):
        # Sample well to either side of the lining. Under a separate
        # skirt, a thigh must still have its own leg material.
        # Include the outer meridian and the fabric inside the side slits.
        p, n = legs(np.linspace(.818, .896, 79)[:, None, None],
                    np.array([1.05, np.pi / 2])[:, None], [-1, 1])
        skirts = [code for code in CODES if cm._LOOKS[code].hem and hosiery.LOOK[code].top]
        for code in skirts:
            with self.subTest(code=code):
                out = surface.shade(code, p, n)
                np.testing.assert_array_equal(out, hosiery.shade(code, p, n))
                old = cm.shade_adult(code, p, np.full(p.shape, 140, np.uint8))
                self.assertGreater(distance(old, out).max(), 30)
        # Dense knit crosses the front later than the leg. It must not
        # become a single horizontal stocking cutoff on the outer thigh.
        p = arc([.068,.15], np.linspace(.74,.81,25)[:,None], .09)
        change = distance(surface.shade('044y',p,p), hosiery.shade('044y',p,p))
        self.assertGreater(change[-2], 20)
        self.assertEqual(change[1::2].max(), 0)

    def test_tights_have_an_independent_welt_and_reinforced_seat(self):
        for code in CODES:
            if hosiery.LOOK[code].top is not None:
                continue
            with self.subTest(code=code):
                # Between the brief and the skin edge the same stocking has
                # two dense raised welts, not a repeat of the brief colour.
                p = arc(.056,1.,.075)
                high = pattern_cut.edges(code,p)[2][0]
                self.assertGreater(high,.985)
                q = arc(.056, high-np.array([.004,.024,.035]), .075)
                h = np.empty(len(q),'f')
                rgb = surface.shade(code,q,q,relief=h)
                self.assertGreater(h[:2].min()-h[2],.3)
                self.assertGreater(distance(rgb[:2],rgb[2]).min(),12)
                p = arc([.022,.079],.814,.021)
                h = np.empty(len(p),'f')
                surface.shade(code,p,p,relief=h)
                self.assertGreater(h[0],h[1]+.1)

    def test_bodice_relief_survives_mirrored_uv_samples(self):
        p = arc([.046,-.046],np.linspace(1.14,1.30,201)[:,None],.12)
        for code in ('041','022x'):
            h = np.empty(len(p),'f')
            surface.shade(code,p,p,relief=h)
            self.assertGreater(np.ptp(h[::2]),.42)
            self.assertGreater(np.ptp(h[1::2]),.42)

    def test_waist_meets_cloth_without_a_skin_strip(self):
        p = arc([0., .15, -.15], 1., [-.095,.0,.0])
        p[:,1] = pattern_cut.edges('044y',p)[2]-.002
        actual = surface.shade('044y',p,p)
        self.assertGreater(distance(actual,cm.LIGHTSKIN_RGB['044y']).min(),80)

    def test_lining_ends_at_the_leg_opening_not_across_the_thigh(self):
        # A clear texel can still cast a shadow. Inspect the mesh itself,
        # including coarse facets which span both cloth and bare skin.
        for count in (5, 23):
            x,y = np.meshgrid(np.linspace(-.143,.143,count),np.linspace(.731,.918,14))
            p = arc(x,y,.048)
            grid = np.arange(len(p)).reshape(x.shape)
            a = grid[:-1,:-1].ravel()
            f = np.column_stack((a,a+1,a+count,a+1,a+count+1,a+count)).reshape(-1,3)
            n = np.tile([0.,0.,1.],(len(p),1))
            i = np.tile(np.arange(4,dtype='u1'),(len(p),1))
            w = np.tile([.65,.35,0.,0.],(len(p),1))
            for code in ('092','093','036y','092y'):
                q,_,uv,tri,_,weights = fitted._lining(
                    code,(p,n,p[:,:2],f,i,w),np.zeros(len(p),bool))
                used = np.unique(tri)
                mid = q[tri].mean(1)
                self.assertFalse(((abs(mid[:,0])>.05)&(mid[:,1]<.82)).any(),code)
                self.assertTrue(((abs(mid[:,0])<.016)&(mid[:,1]<.82)).any(),code)
                self.assertGreater(q[used,1].min(),.768)
                np.testing.assert_allclose(uv[used],q[used,:2],atol=1e-6)
                np.testing.assert_allclose(weights[used].sum(1),1.,atol=1e-6)

    def test_fitted_textile_separates_from_the_lining(self):
        # Both pieces must transmit the backing. The upper binding should
        # remain opaque and the stocking below the cut must not be tinted.
        for code in CODES:
            with self.subTest(code=code):
                p,n = torso(1.2, np.linspace(-np.pi,np.pi,129))
                hi,lo,_ = pattern_cut.edges(code,p)
                p[:,1] = (hi+lo)*.5
                rim = p.copy()
                rim[:,1] = hi-.002
                q = arc(np.linspace(-.12,.12,91),np.linspace(.80,.95,45)[:,None],.064)
                pts = np.vstack((rim,p,q,arc(.12,.735,.035)))
                normals = np.vstack((n,n,np.tile([0.,0.,1.],(len(q)+1,1))))
                h = np.empty(len(pts),'f')
                rgb = surface.shade(code,pts,normals,relief=h)
                base,layer,stitches = fitted._separate(code,pts,normals,rgb,h)
                self.assertTrue((stitches[layer[:,3] == 0] == 0).all())
                np.testing.assert_array_equal(layer[:len(rim),3],255)
                self.assertEqual(layer[-1,3],0)
                np.testing.assert_array_equal(base[-1],rgb[-1])
                for section in (slice(len(p),2*len(p)),slice(2*len(p),-1)):
                    a = layer[section,3]
                    contrast = distance(base[section], layer[section,:3])
                    self.assertGreater(np.count_nonzero((a>25)&(a<220)&(contrast>20)),8)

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
