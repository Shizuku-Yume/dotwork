"""Synthetic dress stand. Run: blender -b --factory-startup --python-exit-code 1 -P tests/test_court_sweet.py"""
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from fabric_bake import PREVIEW

BUDGET = [(12455,15027),(9692,11270),(6952,7513),(3757,3756),(1739,1502)]
CODES = ('099','099y','025y')


def stand():
    # Elliptical dressmaker's stand and two separate sloped sleeve rolls.
    a = np.linspace(0,2*np.pi,48,endpoint=False)[None,:]
    y, width, rear, front = np.array([
        (.12,.097,-.059,.062),(.75,.162,-.082,.064),(.9,.159,-.115,.073),
        (.95,.158,-.120,.084),(1,.139,-.101,.084),(1.05,.108,-.061,.080),
        (1.10,.088,-.054,.087),(1.15,.103,-.071,.099),(1.20,.117,-.085,.137),
        (1.225,.123,-.092,.147),(1.30,.150,-.092,.086),(1.35,.158,-.077,.049),
        (1.37,.125,-.060,.045)]).T[:,:,None]
    trunk = np.stack(np.broadcast_arrays(width*np.sin(a), y, (rear+front)/2+
                                         (front-rear)/2*np.cos(a)), axis=-1)
    tubes = [trunk]
    for sign in (-1,1):
        x = np.linspace(.17,.44,10)[:,None]
        tubes.append(np.stack(np.broadcast_arrays(sign*(x+.027*np.cos(a)),
                              1.45-.93*x+.029*np.cos(a),-.019+.041*np.sin(a)),axis=-1))
    vertices, triangles, normals = [], [], []
    for grid in tubes:
        r,c = grid.shape[:2]
        i,j = np.indices((r-1,c))
        b = c*i+j
        d = c*i+(j+1)%c
        f = np.concatenate((np.stack((b,d,b+c),-1),np.stack((d,d+c,b+c),-1))).reshape(-1,3)
        p = grid.reshape(-1,3)
        n = grid-grid.mean(axis=1,keepdims=True)
        n = n.reshape(-1,3)
        normals.extend(n/np.linalg.norm(n,axis=1,keepdims=True))
        triangles.extend(f+len(vertices))
        vertices.extend(p)
    p = np.array(vertices,'f')
    names = np.array(['Jnt_C_Hip','Jnt_C_Spine1','Jnt_C_Spine2',
                      'Jnt_L_Leg1Twist','Jnt_R_Leg1Twist',
                      'Jnt_L_Arm1','Jnt_L_Arm2','Jnt_R_Arm1','Jnt_R_Arm2'])
    return dict(p=p,n=np.array(normals,'f'),uv=np.zeros((len(p),2),'f'),
                f=np.array(triangles,'i'),j=np.zeros((len(p),4),'u1'),
                w=np.tile([1,0,0,0],(len(p),1)),palette=names)


class CourtSweet(unittest.TestCase):
    def test_three_different_cuts(self):
        body = stand()
        court, robe, rose = [import_module('look_'+c).build(body,2) for c in CODES]
        side = [p['p'] for p,_,_,b in court if b == 'train']
        self.assertGreater(side[-1][:,0].max(), .25)
        self.assertLess(side[-2][:,0].min(), -.25)
        self.assertGreater(np.ptp(court[-1][0]['p'][:,0]), .28)  # large rear bow
        sleeves = [m['p'] for m,f,_,b in robe if b == 'fit' and f == 'chiffon']
        self.assertEqual(len(sleeves),2)
        for p in sleeves:
            axis = p[:,1]-1.45+.93*abs(p[:,0])
            self.assertLess(abs(axis).max(), .115)
        self.assertLess(min(m['p'][:,1].min() for m,f,_,_ in robe if f=='chiffon'), .2)
        leaves = [m['p'] for m,_,_,b in rose if b=='train']
        self.assertEqual(len(leaves),3)
        self.assertLess(leaves[-1][:,2].min(), min(p[:,2].min() for p in leaves[:2])-.04)

    @unittest.skipUnless(find_spec('bpy'), 'uses the Blender export path')
    def test_export_five_levels(self):
        from blender_outfit import export
        body = stand()
        with TemporaryDirectory() as d:
            work = Path(d)
            np.savez(work/'body.npz', **body, names=body['palette'], slots=np.arange(len(body['palette'])))
            for code in CODES:
                export(work,code)
                fabrics = set()
                trunk = body['p'][:13*48].reshape(13,48,3)
                h = trunk[:,0,1]
                centre = trunk.mean(axis=1)
                radii = np.ptp(trunk,axis=1)/2
                for level,(vmax,tmax) in enumerate(BUDGET):
                    with self.subTest(code=code,level=level), np.load(work/f'{level}.npz') as data:
                        materials = data['materials']
                        nv = nt = eligible = 0
                        clearance = np.inf
                        for k,(fabric,color) in enumerate(materials):
                            fabrics.add((fabric,color))
                            self.assertIn(fabric,PREVIEW)
                            self.assertRegex(str(color),r'^[0-9a-fA-F]{6}$')
                            p,n,uv,f,j,w = (data[f'{k}_{a}'] for a in ('p','n','uv','f','j','w'))
                            self.assertTrue(np.isfinite(p).all() and np.isfinite(n).all())
                            self.assertTrue(((0<=uv)&(uv<=1)).all())
                            self.assertTrue(((0<=f)&(f<len(p))).all())
                            np.testing.assert_allclose(np.linalg.norm(n,axis=1),1,atol=2e-6)
                            tri = p[f]
                            self.assertGreater(np.linalg.norm(np.cross(tri[:,1]-tri[:,0],
                                                                       tri[:,2]-tri[:,0]),axis=1).min(),1e-11)
                            # Vertices can clear the form while a coarse bust
                            # or hip triangle cuts through it. Sample its chords.
                            samples = np.vstack([tri.mean(axis=1), *((tri[:,i]+tri[:,(i+1)%3])*.5
                                                                    for i in range(3))])
                            x,y,z = samples.T
                            rx = np.interp(y,h,radii[:,0])
                            rz = np.interp(y,h,radii[:,2])
                            r = np.hypot(x/rx,(z-np.interp(y,h,centre[:,2]))/rz)
                            clearance = min(clearance, ((r-1)*np.minimum(rx,rz)).min())
                            self.assertTrue((j<len(body['palette'])).all() and (w>=0).all())
                            np.testing.assert_allclose(w.sum(axis=1),1,atol=2e-6)
                            nv += len(p)
                            nt += len(f)
                            half = len(p)//2
                            if (len(p)==2*half and 3<=half<=512 and len(f)==4*(half-1) and
                                np.linalg.norm(p[:half]-p[half:],axis=1).max()<.006):
                                eligible += 1
                        self.assertTrue(any(f not in ('chiffon','organza','lace') for f,_ in materials))
                        self.assertGreater(eligible,0)
                        self.assertLessEqual(nv,vmax)
                        self.assertLessEqual(nt,tmax)
                        print(f'{code} L{level}: {nv}v/{nt}t, {eligible} probe pieces, '
                              f'stand clearance index {clearance*1000:.1f}mm')
                        self.assertGreater(clearance,0)
                self.assertLessEqual(len(fabrics),8)


if __name__ == '__main__':
    unittest.main(argv=[__file__],verbosity=2)
