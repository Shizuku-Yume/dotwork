"""blender -b --factory-startup --python-exit-code 1 -P tests/test_finale.py"""
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from fabric_bake import PREVIEW


def stand():
    # A faceted oval tailoring stand and two lower-sloping sleeve mandrels.
    a = np.linspace(0, 2*np.pi, 64, endpoint=False)
    h, rx, rear, fore = np.array([
        [.56,.145,-.076,.058],[.75,.162,-.082,.064],[.90,.159,-.115,.073],
        [.95,.158,-.120,.084],[1,.139,-.101,.084],[1.05,.108,-.061,.080],
        [1.10,.088,-.054,.087],[1.15,.103,-.071,.099],[1.20,.117,-.085,.137],
        [1.225,.123,-.092,.147],[1.30,.150,-.092,.086],[1.33,.146,-.077,.049],
        [1.357,.103,-.059,.042],[1.38,.048,-.046,.036]]).T
    radial = np.stack((np.sin(a), np.zeros_like(a), np.cos(a)),axis=-1)
    parts = [np.stack([np.stack((x*np.sin(a), np.full(a.shape,y),
                                 (z+b)/2 + (z-b)/2*np.cos(a)), -1)
                       for y,x,b,z in zip(h,rx,rear,fore)])]
    norms = [np.tile(radial,(len(h),1))]
    for side in (-1,1):
        out = np.stack((side*.681*np.cos(a),.732*np.cos(a),np.sin(a)), -1)
        parts.append(np.stack([np.array([side*x,1.45-.93*x,-.019])+r*out for x,r in
                               [(.152,.045),(.225,.046),(.325,.041),(.425,.035),(.48,.029)]]))
        norms.append(np.tile(out,(len(parts[-1]),1)))
    faces, pos = [],0
    for grid in parts:
        lo = np.arange((len(grid)-1)*len(a)).reshape(-1,len(a))+pos
        hi = np.roll(lo,-1,axis=1)
        faces.extend(np.stack((lo,hi,lo+len(a),hi,hi+len(a),lo+len(a)),-1).reshape(-1,3))
        pos += grid.shape[0]*grid.shape[1]
    names = np.array(['Jnt_C_Hip','Jnt_C_Spine1','Jnt_C_Spine2','Jnt_L_Leg1Twist',
                      'Jnt_R_Leg1Twist','Jnt_L_Arm1','Jnt_L_Arm2','Jnt_R_Arm1','Jnt_R_Arm2'])
    body = dict(p=np.concatenate([g.reshape(-1,3) for g in parts]).astype('f'),
                n=np.concatenate(norms).astype('f'), f=np.asarray(faces,'i'),palette=names,
                j=np.zeros((pos,4),'u1'),w=np.tile(np.array([1,0,0,0],'f'),(pos,1)),
                uv=np.zeros((pos,2),'f'))
    return body, names, (h,rx,rear,fore)


@unittest.skipUnless(find_spec('bpy'), 'requires Blender for BVH fitting and export')
class Finale(unittest.TestCase):
    def test_ten_exports(self):
        from blender_outfit import export
        body, names, (h,r,b,z) = stand()
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            np.savez(work/'body.npz', **body, names=names, slots=np.arange(len(names)))
            for code in ('039y','048y'):
                export(work,code)
                colors = set()
                for level, (mv,mt) in enumerate(zip([12455,9692,6952,3757,1739],
                                                   [15027,11270,7513,3756,1502])):
                    pieces = import_module('look_'+code).build(body,level)
                    verts = tris = 0
                    min_gap = np.inf
                    free_shell = False
                    sleeve_gap = np.inf
                    arms = set()
                    with np.load(work/f'{level}.npz') as data:
                        for k,(mesh,mat,dye,mode) in enumerate(pieces):
                            p,n,uv,f,j,w = (data[f'{k}_{key}'] for key in ('p','n','uv','f','j','w'))
                            colors.add((mat,dye))
                            self.assertIn(mat,PREVIEW)
                            np.testing.assert_array_equal(data['materials'][k],[mat,dye])
                            self.assertRegex(dye,'^[0-9A-Fa-f]{6}$')
                            np.testing.assert_allclose(np.linalg.norm(n,axis=1),1,atol=1e-5)
                            self.assertTrue(np.all((uv>=0)&(uv<=1)))
                            self.assertEqual(np.unique(f).size,len(p))
                            self.assertGreaterEqual(f.min(),0)
                            self.assertLess(f.max(),len(p))
                            a,b1,c = p[f].transpose(1,0,2)
                            self.assertGreater(np.linalg.norm(np.cross(b1-a,c-a),axis=1).min(),1e-10)
                            np.testing.assert_allclose(w.sum(1),1,atol=1e-6)
                            self.assertTrue(np.all((w>=0)&(w<=1)))
                            self.assertLess(j.max(),len(names))
                            # Actual fitted triangles, including centroids and mid-edges.
                            sample = np.concatenate((p,(a+b1+c)/3,(a+b1)/2,(b1+c)/2,(a+c)/2))
                            x,y,zz = sample.T
                            rr,front,back = np.interp(y,h,r),np.interp(y,h,z),np.interp(y,h,b)
                            rz = (front-back)/2
                            gap = (np.hypot(x/rr,(zz-(front+back)/2)/rz)-1)*np.minimum(rr,rz)
                            min_gap = min(min_gap,gap.min())
                            for side in ('L','R'):
                                if np.any(w[j==np.flatnonzero(names=='Jnt_'+side+'_Arm2')[0]]>.15):
                                    arms.add(side)
                                    axis = (abs(x)-.93*(y-1.45))/(1+.93**2)
                                    radius = np.hypot((y-1.45+.93*abs(x))/np.hypot(1,.93),zz+.019)
                                    arm = (axis >= .215) & (axis <= .425)
                                    mandrel = np.interp(axis[arm],[.152,.225,.325,.425],
                                                        [.045,.046,.041,.035])
                                    sleeve_gap = min(sleeve_gap,float(min(radius[arm]-mandrel)))
                            half = len(p)//2
                            if mode == 'skirt' and 32 <= half <= 512 and len(f)==4*(half-1):
                                separation = np.linalg.norm(p[:half]-p[half:],axis=1)
                                free_shell |= np.all((separation>.001)&(separation<.006))
                            verts += len(p)
                            tris += len(f)
                    self.assertEqual(arms, {'L'} if code=='039y' else {'L','R'})
                    self.assertTrue(free_shell)
                    self.assertLessEqual(len(colors),8)
                    self.assertLessEqual(verts,mv)
                    self.assertLessEqual(tris,mt)
                    print(f'{code} L{level}: {verts}v/{tris}t; torso {min_gap*1000:.2f} mm; '
                          f'sleeve {sleeve_gap*1000:.2f} mm',flush=True)
                    self.assertGreater(min_gap,0)
                    self.assertGreater(sleeve_gap,0)


if __name__ == '__main__':
    unittest.main(argv=[__file__])
