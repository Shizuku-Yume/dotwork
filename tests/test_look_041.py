"""Five-LOD construction checks, with a synthetic rest-pose fitting surface."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from fabric_bake import PREVIEW
from look_041 import build


def donor(arms=True):
    dims = np.asarray([[.40,.13,-.06,.06],[.75,.162,-.082,.064],[.90,.159,-.115,.073],
                       [.95,.158,-.120,.084],[1,.139,-.101,.084],[1.05,.108,-.061,.080],
                       [1.10,.088,-.054,.087],[1.15,.103,-.071,.099],[1.20,.117,-.085,.137],
                       [1.225,.123,-.092,.147],[1.30,.150,-.092,.086],[1.35,.158,-.077,.049]])
    a = np.linspace(0, 2*np.pi, 64, endpoint=False)
    p = np.array([np.stack((rx*np.sin(a), h+0*a, (hi+lo)/2+(hi-lo)/2*np.cos(a)), axis=1)
                  for h, rx, lo, hi in dims])
    grids = [p]
    if arms:
        x = np.linspace(.135,.445,15)[:, None]
        for side in (1,-1):
            grids.append(np.stack(np.broadcast_arrays(side*x, 1.45-.93*x+.046*np.cos(a),
                                                       -.019+.046*np.sin(a)+x*0), axis=-1))
    pos, faces, joints = [], [], []
    for bone, grid in enumerate(grids):
        r, c = grid.shape[:2]
        i = np.arange(r*c).reshape(r,c) + sum(map(len,pos))
        a0, b = i[:-1], np.roll(i[:-1],-1,axis=1)
        faces.extend([np.stack(tri, axis=-1).reshape(-1,3) for tri in
                      ((a0,b,a0+c),(b,b+c,a0+c))])
        pos.append(grid.reshape(-1,3))
        joints.extend([[bone,0,0,0]]*(r*c))
    p = np.vstack(pos)
    n = p.copy()
    n[:,1] = 0
    n /= np.linalg.norm(n,axis=1)[:,None]
    return dict(p=p,n=n,f=np.vstack(faces),j=np.asarray(joints),w=np.tile([1.,0,0,0],(len(p),1)),
                uv=np.zeros((len(p),2)), palette=np.array(['Jnt_C_Hip','Jnt_L_Arm1','Jnt_R_Arm1',
                'Jnt_C_Spine1','Jnt_C_Spine2','Jnt_L_Arm2','Jnt_R_Arm2']))


class Garden(unittest.TestCase):
    def test_five_lods(self):
        caps = [(12455,15027),(9692,11270),(6952,7513),(3757,3756),(1739,1502)]
        body = donor()
        rings = donor(False)['p'].reshape(-1,64,3)
        heights = rings[:,0,1]
        for level,(vc,fc) in enumerate(caps):
            pieces = build(body, level)
            v = fcount = 0
            for m, fab, color, bind in pieces:
                self.assertIn(fab,PREVIEW)
                self.assertRegex(color,r'^[0-9a-f]{6}$')
                p,n,uv,f = (m[k] for k in ('p','n','uv','f'))
                self.assertTrue(all(np.isfinite(k).all() for k in (p,n,uv)))
                self.assertEqual(p.shape, n.shape)
                self.assertEqual(uv.shape,(len(p),2))
                np.testing.assert_allclose(np.linalg.norm(n,axis=1),1.,atol=2e-6)
                self.assertTrue(((uv>=0)&(uv<=1)).all())
                self.assertEqual(f.shape[1],3)
                self.assertTrue(0 <= f.min() <= f.max() < len(p))
                a,b,c = p[f].transpose(1,0,2)
                self.assertGreater(np.linalg.norm(np.cross(b-a,c-a),axis=1).min(),1e-9)
                # Also sample triangle interiors: coarse chords can clip the
                # chest even when their three corners are all outside.
                tri = p[f]
                q = np.vstack((p, tri.mean(1), ((tri+np.roll(tri,1,axis=1))/2).reshape(-1,3)))
                x,y,z = q.T
                rx = np.interp(y,heights,rings[:,:,0].max(1))
                lo = np.interp(y,heights,rings[:,:,2].min(1))
                hi = np.interp(y,heights,rings[:,:,2].max(1))
                self.assertGreater(np.hypot(x/rx,(2*z-hi-lo)/(hi-lo)).min(),1.)
                ax = np.clip((abs(x)-.93*(y-1.45))/(1+.93**2),.135,.445)
                dist = np.sqrt((abs(x)-ax)**2+(y-1.45+.93*ax)**2+(z+.019)**2)
                self.assertGreater(dist.min(),.046)
                v += len(p)
                fcount += len(f)
            print(f'L{level}: {v}/{vc} vertices, {fcount}/{fc} triangles')
            self.assertLessEqual(v,vc)
            self.assertLessEqual(fcount,fc)
            self.assertLessEqual(len({(p[1],p[2]) for p in pieces}),8)

    def test_shoulders_and_train(self):
        pieces = build(donor(),2)
        for original, no_arms in zip(pieces,build(donor(False),2),strict=True):
            np.testing.assert_array_equal(original[0]['p'], no_arms[0]['p'])
        flower = np.vstack([m['p'] for m,_,_,b in pieces if b == 'Jnt_C_Spine2'])
        self.assertGreater(flower[:,0].min(), .065)
        self.assertGreater(np.ptp(flower[:,2]), .04)
        axis = np.array([1.,-.93,0.])
        delta = flower - [.15,1.45-.93*.15,-.019]
        dist = np.linalg.norm(np.cross(delta,axis),axis=1)/np.linalg.norm(axis)
        self.assertGreater(dist.min(),.046)
        hems = np.vstack([m['p'] for m,_,_,b in pieces if b=='skirt'])
        self.assertGreater(hems[hems[:,2]>.14,1].min()-hems[hems[:,2]<-.15,1].min(),.17)
        # The inverted back rose rides the waist seam proud of the train
        # roots; it must not sink back between the rear blades.
        back = np.vstack([m['p'] for m,_,_,b in pieces if b=='Jnt_C_Hip'])
        self.assertGreater(back[:,1].min(), .96)
        roots = np.array([m['p'][:,1].max() for m,_,_,b in pieces if b=='skirt'])
        self.assertGreater(back[:,1].max(), roots.max()-.02)
        self.assertLess(back[:,2].min(), hems[hems[:,1]>1.0,2].min()-.01)


if __name__ == '__main__':
    unittest.main()
