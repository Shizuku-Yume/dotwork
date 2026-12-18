"""Synthetic cutting and binding tests. Also runnable in Blender background Python."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from fabric_bake import PREVIEW
from look_090 import build


# Independent synthetic torso sections from the fitting brief, in mm.
_SECTIONS = np.array([
    [390,126,-64,61], [750,162,-82,64], [900,159,-115,73], [950,158,-120,84],
    [1000,139,-101,84], [1050,108,-61,80], [1100,88,-54,87], [1150,103,-71,99],
    [1200,117,-85,137], [1225,123,-92,147], [1300,150,-92,86], [1350,158,-77,49],
]) / 1000
_CAPS = ((12455,15027),(9692,11270),(6952,7513),(3757,3756),(1739,1502))


def donor(arms=True):
    theta = 2*np.pi*np.arange(64)/64
    p, n, f, j = [], [], [], []
    def tube(grid, norm, slot):
        ids = np.arange(grid.size//3).reshape(grid.shape[:2]) + sum(map(len,p))
        a, b = ids[:-1], np.roll(ids[:-1], -1, axis=1)
        c, d = np.roll(ids[1:], -1, axis=1), ids[1:]
        f.extend(np.stack(q, -1).reshape(-1, 3) for q in ((a,b,d),(b,c,d)))
        p.append(grid.reshape(-1,3))
        n.append(np.broadcast_to(norm, grid.shape).reshape(-1,3))
        j.extend([[slot,0,0,0]] * (grid.size//3))
    sn, cs = np.sin(theta), np.cos(theta)
    h, rx, lo, hi = _SECTIONS.T[..., None]
    tube(np.stack(np.broadcast_arrays(rx*sn, h, (lo+hi)/2+(hi-lo)*cs/2), -1),
         np.stack([sn, 0*sn, cs], -1), 0)
    if arms:
        for slot, side in enumerate((-1, 1), start=1):
            x = np.linspace(.135,.465,18)[:, None]
            c = np.stack(np.broadcast_arrays(side*x, 1.45-.93*x, -.019), -1)
            norm = cs[:,None]*np.array([.93*side,1.,0.])/np.hypot(.93,1.)+sn[:,None]*[0,0,1]
            tube(c+.046*norm, norm, slot)
    p = np.vstack(p)
    return dict(p=p, n=np.vstack(n), uv=np.zeros((len(p),2)), f=np.vstack(f),
                j=np.array(j), w=np.tile([1.,0,0,0],(len(p),1)),
                palette=np.array(['Jnt_C_Hip','Jnt_R_Arm1','Jnt_L_Arm1']))


def samples(mesh):
    tri = mesh['p'][mesh['f']]
    return np.vstack([mesh['p'], tri.mean(axis=1), ((tri+np.roll(tri,1,axis=1))/2).reshape(-1,3)])


class Midnight(unittest.TestCase):
    def test_five_cuts_and_clearances(self):
        with_arms, without = donor(), donor(False)
        for level,(vc,fc) in enumerate(_CAPS):
            pieces = build(with_arms,level)
            v = sum(len(m['p']) for m,*_ in pieces)
            fcount = sum(len(m['f']) for m,*_ in pieces)
            self.assertLessEqual(v,vc)
            self.assertLessEqual(fcount,fc)
            self.assertEqual([a[1] for a in pieces].count('organza'),2)
            self.assertTrue(any(a[1:3]==('satin','9e233e') for a in pieces))
            self.assertLessEqual(len(set(a[1:3] for a in pieces)),8)
            min_arm, min_torso = 1., 2.
            for (m,mat,col,mode), (unarmed,*_) in zip(pieces,build(without,level)):
                p,n,uv,f = (m[k] for k in ('p','n','uv','f'))
                np.testing.assert_array_equal(p,unarmed['p'])
                self.assertIn(mat,PREVIEW)
                self.assertRegex(col,'^[a-f0-9]{6}$')
                self.assertTrue(0 <= f.min() <= f.max() < len(p))
                self.assertEqual(int(np.unique(f).size),len(p))
                self.assertTrue(np.isfinite(p).all() and ((uv>=0)&(uv<=1)).all())
                np.testing.assert_allclose(np.linalg.norm(n,axis=1),1.,atol=2e-6)
                a,b,c = p[f].transpose(1,0,2)
                self.assertGreater(np.linalg.norm(np.cross(b-a,c-a),axis=1).min(),1.e-10)
                u,b,c = uv[f].transpose(1,0,2)
                l,r = b-u,c-u
                self.assertGreater(np.abs(l[:,0]*r[:,1]-l[:,1]*r[:,0]).min(),1e-10)
                x,y,z = samples(m).T
                ax = np.clip((abs(x)-.93*(y-1.45))/(1+.93**2),.135,.465)
                arm = np.sqrt((abs(x)-ax)**2+(y-1.45+.93*ax)**2+(z+.019)**2)
                self.assertGreater(arm.min(),.046, (level,mat,arm.min()))
                min_arm = min(min_arm, arm.min()-.046)
                h,rx,lo,hi = _SECTIONS.T
                width,rear,front = (np.interp(y,h,k) for k in (rx,lo,hi))
                radial = np.hypot(x/width, (2*z-front-rear)/(front-rear))
                self.assertGreater(radial.min(),1., (level,mat,radial.min()))
                min_torso = min(min_torso,radial.min())
                if mat=='organza':
                    # Mouth flares about the arm axis, rather than translating the sleeve.
                    s = abs(p[:,0])-.93*(p[:,1]-1.45)
                    r = np.hypot((p[:,1]-1.45+.93*abs(p[:,0]))/np.hypot(1,.93),p[:,2]+.019)
                    self.assertLess(r[s<s.min()+.003].max(),.056)
                    self.assertGreater(r[s>s.max()-.06].min(),.077)
            apron = pieces[2][0]['p']
            self.assertGreater(apron[abs(apron[:,0])<.013,1].min(),apron[:,1].min()+.09)
            for wing,*_ in pieces[3:5]:
                p = wing['p']
                self.assertLess(p[:,1].min(),.45)
                self.assertLess(p[p[:,1].argmin(),2],-.20)
            print(f'L{level}: {v}/{vc} vertices; {fcount}/{fc} triangles; '
                  f'arm clearance {1000*min_arm:.2f} mm; torso ratio {min_torso:.4f}')

    def test_blender_export(self):
        from blender_outfit import export
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            body = donor()
            names = np.r_[body['palette'], ['Jnt_L_Leg1Twist','Jnt_R_Leg1Twist',
                                            'Jnt_C_Spine1','Jnt_C_Spine2',
                                            'Jnt_R_Arm2','Jnt_L_Arm2']]
            np.savez(path/'body.npz',**body,names=names,slots=np.arange(len(names)))
            export(path,'090')
            for level in range(5):
                with np.load(path/f'{level}.npz') as data:
                    self.assertEqual(len(data['materials']),7)
                    for i in range(7):
                        np.testing.assert_allclose(data[f'{i}_w'].sum(1),1.,atol=1e-6)
                        a,b,c = data[f'{i}_p'][data[f'{i}_f']].transpose(1,0,2)
                        self.assertGreater(np.linalg.norm(np.cross(b-a,c-a),axis=1).min(),1.e-10)
                        if i in (5,6):
                            side = i-4
                            joints, weights = data[f'{i}_j'], data[f'{i}_w']
                            self.assertEqual(set(joints[weights>0]), {side,side+6})
                            self.assertTrue(np.any((weights[:,1]>.1)&(weights[:,0]>.1)))


if __name__ == '__main__':
    unittest.main(argv=[__file__],verbosity=2)
