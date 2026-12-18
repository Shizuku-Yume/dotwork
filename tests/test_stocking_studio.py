"""End-to-end checks on synthetic metre-space swatches; no assets or meshes."""
import unittest

import numpy as np

from tools.stocking_studio import shade


SKIN = (209, 177, 148)
MOTIFS = ('seam', 'rose', 'feather', 'dot', 'star', 'rib', 'jacquard')


def sleeve(y, a, sign=1):
    """Independent tapered cylindrical swatch, anterior at azimuth zero."""
    y, a = [t.ravel() for t in np.broadcast_arrays(y, a)]
    r = .036+.039*y
    x, z = np.sin(a), np.cos(a)
    return (np.column_stack((sign*(.085+r*x), y, -.019+r*z)),
            np.column_stack((sign*x, np.zeros_like(y), z)))


class StockingStudio(unittest.TestCase):
    def test_linear_calibration_denier_and_rims(self):
        p = np.array([[.087, .32, .026]]*6)
        n = np.tile([0, 0, 1.], (6, 1))
        for dye, base in (((24, 20, 28), .56), ((246, 243, 245), .25)):
            cols = np.stack([shade(p,n,SKIN,denier=d,dye=dye)[0]
                             for d in (8,12,15,20,30,40)])
            # Distance to the skin must increase as more yarn covers it.
            self.assertTrue(np.all(np.diff(np.linalg.norm(cols-SKIN, axis=1)) > 0))
            ref = 255*(((np.array(SKIN)/255)**2.2*(1-base)
                        +(np.array(dye)/255)**2.2*base)**(1/2.2))
            np.testing.assert_allclose(cols[3], ref, atol=1, rtol=0)
            rim = shade(p, np.tile([1.,0,0],(6,1)), SKIN, dye=dye)
            self.assertTrue(np.all(rim[0] < cols[3]))
        self.assertEqual(shade(p,n,SKIN).dtype, np.uint8)

    def test_foot_zones_heel_profiles_and_stretch(self):
        # Identical front normal isolates the change in fibre density.
        p = [[.085,.05,.047],[.085,.05,.105],[.085,.018,.025],
             [.085,.018,.025],[.085,.045,-.075],[.085,.045,.025],
             [.085,.15,-.075],[.085,.18,-.075],[.085,.48,.033],
             [.085,.32,.033],[.085,.105,.033]]
        n = np.tile([0.,0.,1.], (len(p),1)); n[2]=[0.,-1.,0.]
        plain = shade(p,n,SKIN,heel='plain').astype(int)[:,0]
        for darker, lighter in ((1,0),(2,3),(4,5),(9,8),(10,9)):
            self.assertLess(plain[darker], plain[lighter])
        french = shade(p,n,SKIN,heel='french')[:,0]
        cuban = shade(p,n,SKIN,heel='cuban')[:,0]
        self.assertLess(french[7], cuban[7])  # tip extends above square heel
        self.assertLess(cuban[6], plain[6])
        # Cuban cut retains a wider shelf near its top.
        pos, norm = sleeve(.148, np.linspace(np.pi-.64, np.pi-.19, 140))
        f = shade(pos,norm,SKIN,heel='french')[:,0]
        c = shade(pos,norm,SKIN,heel='cuban')[:,0]
        self.assertGreater(np.count_nonzero(c < f), 8)

    def test_cuff_waist_transition_and_bare_region(self):
        for top,end in ((.705,.705),(None,.96)):
            y = end+np.array([-.077,-.016,-.003,0,.002,.008,.020,.10])
            p,n = sleeve(y, 0)
            c = shade(p,n,SKIN,top=top).astype(int)
            self.assertLess(c[1,0], c[0,0])
            self.assertTrue(np.all(np.diff(c[2:6,0]) > 0))
            np.testing.assert_array_equal(c[6:], np.tile(SKIN,(2,1)))
        p,n = sleeve(.81,0)
        np.testing.assert_array_equal(shade(p,n,SKIN,top=.705)[0], SKIN)
        self.assertLess(shade(p,n,SKIN,top=None)[0,0], SKIN[0])

    def test_leg_chart_motif_shape_side_isolation_and_batch_independence(self):
        y, a = np.meshgrid(np.linspace(.18,.76,101),np.linspace(-np.pi,np.pi,181))
        p,n = sleeve(y,a)
        left,ln = sleeve(y,a,-1)
        both, bn = np.concatenate((p,left)),np.concatenate((n,ln))
        ground = shade(p,n,SKIN)
        motifs = []
        for motif in MOTIFS:
            pair = shade(both,bn,SKIN,motif=motif)
            one = pair[:len(p)]
            np.testing.assert_array_equal(one, pair[len(p):])
            changed = np.any(one != ground,axis=1)
            self.assertGreater(changed.sum(), 50, motif)
            if motif == 'seam':
                self.assertFalse(changed[(a.ravel() > -1.8) & (a.ravel() < 1.8)].any())
            else:
                self.assertFalse(changed[a.ravel() < -.45].any(), motif)
            for sign in (1,-1):
                expected = np.concatenate((one,ground) if sign == 1 else (ground,one))
                np.testing.assert_array_equal(shade(both,bn,SKIN,motif=motif,side=sign), expected)
            # Supplying misleading normals on the medial surface cannot stamp
            # a lateral figure there. Check close-together upper legs too.
            medial = (a.ravel() > -1.85) & (a.ravel() < -1.25) & (y.ravel() > .6)
            fake = np.tile([1.,0.,0.],(medial.sum(),1))
            np.testing.assert_array_equal(shade(p[medial],fake,SKIN,motif=motif),
                                          shade(p[medial],fake,SKIN))
            for earlier in motifs:
                self.assertGreater(np.count_nonzero(changed != earlier), 50)
            motifs.append(changed)
            # No normals supplied, including one point at a time; no batch
            # extrema, neighbours or assumed vertex order derive coordinates.
            idx = np.random.default_rng(29).choice(len(both), 67, replace=False)
            expected = shade(both,None,SKIN,motif=motif,side=-1)[idx]
            actual = shade(both[idx],None,SKIN,motif=motif,side=-1)
            np.testing.assert_array_equal(actual,expected)

    def test_input_contract(self):
        p,n = sleeve(.3,0)
        for kw in ({'denier':25},{'motif':'unknown'},{'heel':'round'},
                   {'side':2},{'top':np.nan},{'dye':(1,-2,3)}):
            with self.assertRaises(ValueError):
                shade(p,n,SKIN,**kw)
        with self.assertRaises(ValueError):
            shade(p,[[0,0,0]],SKIN)
        with self.assertRaises(ValueError):
            shade([[np.nan,0,0]],n,SKIN)
        self.assertEqual(shade(p[:0],n[:0],SKIN).shape, (0,3))


if __name__ == '__main__':
    unittest.main()
