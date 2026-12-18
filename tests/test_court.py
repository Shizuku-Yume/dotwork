"""Court cutting-room checks. Synthetic dress stand only; no assets or rendering."""
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'tools'))
from fabric_bake import PREVIEW

CODES = ('022', '022e', '022x', '022y')
LIMITS = ((12455,15027),(9692,11270),(6952,7513),(3757,3756),(1739,1502))


def dress_stand():
    """Measured wooden form and detachable tapered A-pose sleeve blocks."""
    theta = np.arange(48)*2*np.pi/48
    si, co = np.sin(theta), np.cos(theta)
    palette = ['Jnt_C_Hip','Jnt_C_Spine1','Jnt_C_Spine2',
               'Jnt_L_Leg1Twist','Jnt_R_Leg1Twist',
               'Jnt_L_Arm1','Jnt_L_Arm2','Jnt_R_Arm1','Jnt_R_Arm2']
    verts, normals, tris, joints = [], [], [], []

    def strip(rows, ns, slot):
        head = len(verts)
        for grid, guides in zip(rows, ns):
            verts.extend(grid)
            normals.extend(guides/np.linalg.norm(guides,axis=1)[:,None])
            joints.extend([[slot,0,0,0]]*len(theta))
        for row in range(len(rows)-1):
            a = head + row*len(theta) + np.arange(len(theta))
            b = head + row*len(theta) + (np.arange(len(theta))+1)%len(theta)
            c, d = b+len(theta), a+len(theta)
            tris.extend(np.stack((a,b,d),1))
            tris.extend(np.stack((b,c,d),1))

    rings = ((.17,.126,-.064,.055),(.70,.158,-.079,.063),(.75,.162,-.082,.064),
             (.90,.159,-.115,.073),(.95,.158,-.120,.084),(1.,.139,-.101,.084),
             (1.05,.108,-.061,.080),(1.10,.088,-.054,.087),(1.15,.103,-.071,.099),
             (1.20,.117,-.085,.137),(1.225,.123,-.092,.147),(1.30,.150,-.092,.086),
             (1.35,.158,-.077,.049),(1.385,.055,-.036,.029))
    rows, ns = [], []
    for y, x, rear, front in rings:
        rz = (front-rear)/2
        rows.append(np.stack((x*si,0*si+y,(front+rear)/2+rz*co),1))
        ns.append(np.stack((si/x,0*si,co/rz),1))
    strip(rows,ns,1)
    for sign, slot in ((1,5),(-1,7)):
        rows, ns = [], []
        for x in np.linspace(.139,.47,10):
            r = np.interp(x,[.139,.22,.32,.47],[.046,.044,.038,.029])
            rad = np.stack((sign*.93*co/np.hypot(1,.93),co/np.hypot(1,.93),si),1)
            rows.append([sign*x,1.45-.93*x,-.019]+r*rad)
            ns.append(rad)
        strip(rows,ns,slot)
    p = np.asarray(verts,'f')
    w = np.zeros((len(p),4),'f')
    w[:,0] = 1
    return dict(p=p, n=np.array(normals,'f'), uv=np.zeros((len(p),2),'f'),
                f=np.array(tris,'i'), j=np.array(joints,'u1'), w=w, palette=np.array(palette))


def stand_clearance(samples, rings):
    """Clearance proxy between vertices too, including coarse triangles."""
    x,y,z = samples.T
    h = rings[:,0,1]
    rx,back,front = (np.interp(y,h,width) for width in
                     (rings[:,:,0].max(1),rings[:,:,2].min(1),rings[:,:,2].max(1)))
    rz = (front-back)/2
    torso = (np.hypot(x/rx,(z-(back+front)/2)/rz)-1)*np.minimum(rx,rz)
    axis = np.clip((np.abs(x)-.93*(y-1.45))/(1+.93**2),.139,.470)
    arm = (np.hypot(np.hypot(np.abs(x)-axis,y-1.45+.93*axis),z+.019)
           -np.interp(axis,[.139,.22,.32,.47],[.046,.044,.038,.029]))
    return np.array([torso.min(),arm.min()])


class Court(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = dress_stand()
        cls.rings = cls.body['p'][cls.body['j'][:,0]==1].reshape(-1,48,3)

    def test_five_levels_and_closed_fabric(self):
        for code in CODES:
            fabrics, counts = set(), []
            gaps = np.full(2,np.inf)
            for level, (vmax,fmax) in enumerate(LIMITS):
                with self.subTest(code=code,level=level):
                    pieces = import_module('look_'+code).build(self.body,level)
                    vs = fs = 0
                    sag_panels = 0
                    for mesh,fabric,dye,mode in pieces:
                        p,n,uv,f = (mesh[k] for k in ('p','n','uv','f'))
                        self.assertIn(fabric,PREVIEW)
                        self.assertRegex(dye,r'^[A-Fa-f0-9]{6}$')
                        fabrics.add((fabric,dye))
                        self.assertEqual(n.shape,p.shape)
                        self.assertEqual(uv.shape,(len(p),2))
                        self.assertTrue(np.isfinite(p).all())
                        self.assertTrue(np.all((uv>=0)&(uv<=1)))
                        self.assertTrue(np.issubdtype(f.dtype,np.integer))
                        self.assertTrue(np.all((f>=0)&(f<len(p))))
                        np.testing.assert_allclose(np.linalg.norm(n,axis=1),1,atol=2e-5)
                        a,b,c = p[f].transpose(1,0,2)
                        self.assertGreater(np.linalg.norm(np.cross(b-a,c-a),axis=1).min(),1e-11)
                        fg = p[f]
                        samples = np.vstack((p, fg.mean(1),
                                             ((fg+np.roll(fg,1,axis=1))/2).reshape(-1,3)))
                        gaps = np.minimum(gaps,stand_clearance(samples,self.rings))
                        self.assertTrue((gaps>0).all(), (code, level, gaps))
                        half = len(p)//2
                        span = np.linalg.norm(p[:half]-p[half:],axis=1)
                        if 3 <= half <= 512 and len(f) == 4*(half-1):
                            sag_panels += 1
                        self.assertGreater(span.min(),.001)
                        self.assertLess(span.max(),.003)
                        edges = np.sort(np.column_stack((f.ravel(), f[:,[1,2,0]].ravel())),1)
                        self.assertTrue(np.all(np.unique(edges,axis=0,return_counts=True)[1]==2))
                        if p[:,1].min() < .8:
                            self.assertIn(mode,('skirt','train','dress'))
                        # The absent right arm has no glove or fitted sleeve.
                        self.assertFalse(np.any((p[:,0]<-.217)&(p[:,1]>1.05)))
                        vs += len(p); fs += len(f)
                    self.assertLessEqual(vs,vmax)
                    self.assertLessEqual(fs,fmax)
                    self.assertGreater(sag_panels,0)
                    self.assertLessEqual(len(fabrics),8)
                    self.assertTrue(any(m in ('velvet','satin','silk','brocade') for m,_ in fabrics))
                    counts.append(f'{vs}/{fs}')
            print(code,' '.join(counts), 'min trunk/arm mm', np.round(gaps*1000,2))

    def test_cuts_not_colour_variants(self):
        def get(code):
            return import_module('look_'+code).build(self.body,0)
        def xyz(piece):
            p = piece[0]['p']
            return (p[:len(p)//2]+p[len(p)//2:])/2
        velvet = xyz(get('022')[0])
        sash = xyz(get('022')[1])
        self.assertGreater(sash[:,1].max()-velvet[velvet[:,0]<-.08,1].max(), .10)
        coat = get('022e')
        for side in (2,4):
            p = xyz(coat[side])
            self.assertLess(p[p[:,2]<-.11,1].min(),.68)
            self.assertGreater(p[p[:,2]>.05,1].min(),.96)
        fan = xyz(get('022x')[2])
        self.assertGreater(np.ptp(fan[fan[:,1]<.45,0]), .63)
        self.assertLess(fan[:,2].min(),-.40)
        gown = xyz(get('022y')[0]).reshape(25,71,3)
        self.assertLess(np.linalg.norm(gown[0,0]-gown[0,-1]),.025)
        self.assertGreater(np.linalg.norm(gown[-1,0]-gown[-1,-1]),.10)
        self.assertLess(gown[0,(gown[0,:,2]<0)&(np.abs(gown[0,:,0])<.029),1].min(),1.12)
        for piece in (coat[-1],get('022y')[-1]):
            p = xyz(piece)
            d = np.hypot((p[:,1]-1.45+.93*p[:,0])/np.hypot(1,.93), p[:,2]+.019)
            axis = (p[:,0]-.93*(p[:,1]-1.45))/(1+.93**2)
            # Test the cylindrical sleeve below the curved, inset shoulder cap.
            forearm = axis>.248
            self.assertTrue(np.any(forearm))
            self.assertTrue(np.all((d[forearm]>.024)&(d[forearm]<.061)))

    @unittest.skipUnless(find_spec('bpy'), 'Blender background export')
    def test_blender_delivery(self):
        from blender_outfit import export

        names = self.body['palette']
        with TemporaryDirectory() as folder:
            work = Path(folder)
            np.savez(work/'body.npz', **self.body, names=names, slots=np.arange(len(names)))
            for code in CODES:
                export(work,code)
                for level in range(5):
                    with np.load(work/f'{level}.npz') as data:
                        for k,_ in enumerate(data['materials']):
                            p,f,j,w = (data[f'{k}_{attr}'] for attr in ('p','f','j','w'))
                            a,b,c = p[f].transpose(1,0,2)
                            self.assertGreater(np.linalg.norm(np.cross(b-a,c-a),axis=1).min(),1e-11)
                            self.assertTrue(((w>=0)&(w<=1)).all())
                            self.assertTrue((j<len(names)).all())
                            np.testing.assert_allclose(w.sum(1),1,atol=1e-6)
                            # The right arm (including its prosthesis) has no cloth weights.
                            self.assertFalse(np.isin(j[w>0],[7,8]).any())
                print(code,'5/5 Blender exports, normalized weights; right arm free')


if __name__ == '__main__':
    unittest.main(argv=[__file__])
