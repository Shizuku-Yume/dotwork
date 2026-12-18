"""Synthetic dress form only. Run: blender -b -P tests/test_stage.py."""
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from fabric_bake import PREVIEW

CODES = ('023q','023y','092','092y')
BUDGET = ((12455,15027),(9692,11270),(6952,7513),(3757,3756),(1739,1502))
BONES = ('Jnt_C_Hip','Jnt_C_Spine1','Jnt_C_Spine2','Jnt_L_Leg1Twist','Jnt_R_Leg1Twist',
         'Jnt_L_Arm1','Jnt_L_Arm2','Jnt_R_Arm1','Jnt_R_Arm2')


def dress_form():
    # Section rings of a tailor's form (no character meshes). Separate tapered
    # A-pose guide tubes ensure the waist measurement isn't widened by arms.
    levels = np.array([
        [.46,.13,-.068,.066],[.74,.162,-.082,.064],[.90,.159,-.115,.073],
        [.95,.158,-.120,.084],[1.,.139,-.101,.084],[1.05,.108,-.061,.080],
        [1.10,.088,-.054,.087],[1.15,.103,-.071,.099],[1.20,.117,-.085,.137],
        [1.225,.123,-.092,.147],[1.30,.150,-.092,.086],[1.35,.158,-.077,.049],
        [1.37,.09,-.053,.040]])
    a = np.linspace(0,2*np.pi,56,endpoint=False)
    xyz, norm, joints, faces = [],[],[],[]
    def add(rows, normals, bone):
        rows = np.array(rows)
        r,c = rows.shape[:2]
        ix = np.arange(r*c).reshape(r,c)+len(xyz)
        a,b = ix[:-1].ravel(), np.roll(ix[:-1],-1,axis=1).ravel()
        faces.extend(np.vstack((np.stack((a,b,a+c),axis=1),np.stack((b,b+c,a+c),axis=1))))
        xyz.extend(rows.reshape(-1,3))
        norm.extend(np.asarray(normals).reshape(-1,3))
        joints.extend([bone]*(r*c))
    add([np.column_stack((x*np.sin(a),np.full_like(a,y),
                          (back+front)/2+(front-back)/2*np.cos(a)))
         for y,x,back,front in levels],
        np.tile(np.column_stack((np.sin(a),0*a,np.cos(a))),(len(levels),1)),0)
    for side,bone in ((1,5),(-1,7)):
        rows, normals = [],[]
        for x in np.linspace(.145,.46,12):
            r = .044-.009*(x-.145)/.315
            direction = np.column_stack((side*.93*np.sin(a)/np.hypot(1,.93),
                                         np.sin(a)/np.hypot(1,.93),np.cos(a)))
            rows.append([side*x,1.45-.93*x,-.019]+r*direction)
            normals.append(direction)
        add(rows,normals,bone)
    p = np.asarray(xyz,dtype='f')
    j = np.zeros((len(p),4),'u1')
    j[:,0] = joints
    return dict(p=p,n=np.array(norm,'f'),uv=np.zeros((len(p),2),'f'),f=np.array(faces,'i'),
                j=j,w=np.tile([1,0,0,0],(len(p),1)).astype('f'),palette=np.array(BONES))


class Stage(unittest.TestCase):
    def check_mesh(self,p,n,uv,f):
        self.assertTrue(np.isfinite(p).all() and np.isfinite(n).all())
        np.testing.assert_allclose(np.linalg.norm(n,axis=1),1,atol=2e-5)
        self.assertEqual(uv.shape,(len(p),2))
        self.assertTrue(((uv>=0)&(uv<=1)).all())
        self.assertEqual(f.shape[1],3)
        self.assertTrue(np.issubdtype(f.dtype,np.integer))
        self.assertTrue(f.min()>=0 and f.max()<len(p))
        tri=p[f]
        area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
        self.assertGreater(area.min(),1e-12)

    def check_girdles(self,p,f):
        # Slice real triangles (including hem chords), not only their vertices.
        tri=p[f]
        end=np.roll(tri,-1,axis=1)
        for y,rx,back,front in ((.90,.159,-.115,.073),(.95,.158,-.120,.084),
                               (1.05,.108,-.061,.080),(1.10,.088,-.054,.087),
                               (1.225,.123,-.092,.147),(1.30,.150,-.092,.086)):
            cut=(tri[:,:,1]<y)!=(end[:,:,1]<y)
            if not cut.any():
                continue
            a,d=tri[cut],end[cut]-tri[cut]
            section=(a+(y-a[:,1,None])/d[:,1,None]*d)[:,[0,2]].reshape(-1,2,2)
            ellipse=(section-[0,(front+back)/2])/[rx,(front-back)/2]
            start=ellipse[:,0]
            edge=ellipse[:,1]-start
            denom=(edge*edge).sum(axis=1)
            t=np.divide(-(start*edge).sum(axis=1),denom,
                        out=np.zeros_like(denom),where=denom>0).clip(0,1)
            self.assertGreater(np.linalg.norm(start+t[:,None]*edge,axis=1).min(),1,
                               f'Cloth chord entered the synthetic form at {y} m')

    def test_four_patterns_at_five_levels(self):
        body=dress_form()
        for code in CODES:
            mats=set()
            counts=[]
            for lod,budget in enumerate(BUDGET):
                pieces=import_module('look_'+code).build(body,lod)
                v=t=0
                self.assertTrue(any(mode in ('dress','skirt') for *_,mode in pieces))
                self.assertTrue(any(fab in ('satin','velvet','silk') for _,fab,_,_ in pieces))
                for m,fab,color,mode in pieces:
                    self.assertIn(fab,PREVIEW)
                    self.assertRegex(color,r'^[0-9a-fA-F]{6}$')
                    self.assertIn(mode,('fit','dress','train','skirt'))
                    mats.add((fab,color))
                    self.check_mesh(*(m[k] for k in ('p','n','uv','f')))
                    v+=len(m['p'])
                    t+=len(m['f'])
                self.assertLessEqual(v,budget[0])
                self.assertLessEqual(t,budget[1])
                counts.append(f'{v}/{t}')
            self.assertLessEqual(len(mats),8)
            print(code,'v/t:',' '.join(counts),'materials:',len(mats),flush=True)

    @unittest.skipUnless(find_spec('bpy'),'run inside Blender for skinned exporter')
    def test_actual_export_on_synthetic_form(self):
        from blender_outfit import export
        body=dress_form()
        with TemporaryDirectory() as root:
            work=Path(root)
            np.savez(work/'body.npz',**body,names=np.array(BONES),slots=np.arange(len(BONES)))
            for code in CODES:
                export(work,code)
                for level in range(5):
                    with np.load(work/f'{level}.npz') as data:
                        for k in range(len(data['materials'])):
                            self.check_mesh(*(data[f'{k}_{a}'] for a in ('p','n','uv','f')))
                            self.check_girdles(data[f'{k}_p'],data[f'{k}_f'])
                            w=data[f'{k}_w']
                            self.assertTrue((w>=0).all() and (data[f'{k}_j']<len(BONES)).all())
                            np.testing.assert_allclose(w.sum(axis=1),1,atol=1e-6)

    def test_form_survives_armpit_fragment(self):
        # On a real reconstructed body the triangles across each armpit are
        # weighted entirely to arm bones, so dropping them splits the torso
        # section into front and back arcs. The form must still measure the
        # whole ring instead of whichever arc has the larger bounding box.
        from look_023q import _Form
        body=dress_form()
        p=body['p']
        wedge=(np.abs(p[:,0])>.10)&(p[:,1]>1.22)&(p[:,1]<1.37)
        body['j'][wedge,0]=np.where(p[wedge,0]>0,5,7)
        full=_Form(dress_form())
        split=_Form(body)
        for h in (1.29,1.32):
            k=list(split.h).index(h)
            self.assertGreater(split.r[k].min(),.04,f'fragment measured at {h}')
            np.testing.assert_allclose(split.r[k],full.r[k],atol=.05)
            self.assertAlmostEqual(split.z[k],full.z[k],delta=.02)



if __name__=='__main__':
    unittest.main(argv=[__file__], verbosity=2)
