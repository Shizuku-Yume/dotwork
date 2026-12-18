"""Cut-room tests. Only synthetic full-length section loops, never game assets."""
import importlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from fabric_bake import PREVIEW

CODES = ('024','024y','052','052y')
CAPS = ((12455,15027),(9692,11270),(6952,7513),(3757,3756),(1739,1502))
# Height, half breadth, back, front (metres). Last three rows close the block.
SECTIONS = np.array([
    [.725,.153,-.079,.062],[.750,.162,-.082,.064],[.900,.159,-.115,.073],
    [.950,.158,-.120,.084],[1.000,.139,-.101,.084],[1.050,.108,-.061,.080],
    [1.100,.088,-.054,.087],[1.150,.103,-.071,.099],[1.200,.117,-.085,.137],
    [1.225,.123,-.092,.147],[1.300,.150,-.092,.086],[1.350,.158,-.077,.049],
    [1.378,.069,-.054,.044],[1.410,.051,-.047,.042],[1.440,.048,-.045,.040]])
NAMES = np.array(['Jnt_C_Hip','Jnt_C_Spine1','Jnt_C_Spine2','Jnt_L_Leg1Twist',
                  'Jnt_R_Leg1Twist','Jnt_L_Arm1','Jnt_L_Arm2','Jnt_R_Arm1','Jnt_R_Arm2'])


def form():
    """Closed indexed dress-form parts, including oblique, tapered arm tubes."""
    pts, faces, normals, tex, joints = [], [], [], [], []
    a = np.arange(64)*2*np.pi/64

    def loft(rings, guides, bone):
        first, cols = len(pts), len(a)
        for r,(ring,n) in enumerate(zip(rings,guides)):
            pts.extend(ring)
            normals.extend(n / np.linalg.norm(n,axis=1)[:,None])
            tex.extend(np.stack((a/(2*np.pi),np.full(cols,r/(len(rings)-1))),-1))
            joints.extend([bone]*cols)
            if r:
                for i in range(cols):
                    j, k = first+(r-1)*cols+i, first+(r-1)*cols+(i+1)%cols
                    faces.extend(((j,k,k+cols),(j,k+cols,j+cols)))
        for r in (0,len(rings)-1):
            center=len(pts)
            pts.append(rings[r].mean(0))
            axis = rings[-1].mean(0)-rings[0].mean(0)
            normals.append((1 if r else -1)*axis/np.linalg.norm(axis))
            tex.append([.5,.5]); joints.append(bone)
            for i in range(cols):
                faces.append([center,first+r*cols+i,first+r*cols+(i+1)%cols])

    def horizontal(y,w,z,d,x=0):
        return np.stack((x+w*np.sin(a),y+0*a,z+d*np.cos(a)),axis=-1)
    rings = [horizontal(y,w,(b+f)/2,(f-b)/2) for y,w,b,f in SECTIONS]
    guides = [np.stack((np.sin(a)/w,0*a,2*np.cos(a)/(f-b)),axis=-1)
              for y,w,b,f in SECTIONS]
    loft(rings,guides,0)
    for sign,leg,arm in ((1,3,5),(-1,4,7)):
        rings=[horizontal(y,w,-.014,d,sign*.079) for y,w,d in
               ((.095,.040,.049),(.42,.060,.067),(.64,.074,.077),(.79,.083,.085))]
        loft(rings,[np.stack((np.sin(a),0*a,np.cos(a)),-1)]*len(rings),leg)
        perp=np.stack((sign*.93*np.sin(a)/np.hypot(1,.93),np.sin(a)/np.hypot(1,.93),
                       np.cos(a)),axis=-1)
        rings=[np.array((sign*h,1.45-.93*h,-.019))+r*perp for h,r in
               ((.15,.046),(.20,.046),(.32,.039),(.46,.035))]
        loft(rings,[perp]*len(rings),arm)
    p=np.asarray(pts,'f'); n=np.asarray(normals,'f'); f=np.asarray(faces,'i')
    # Orient caps, torso and all limbs independently for BVH signed queries.
    tri=p[f]
    reverse=(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])*n[f].mean(1)).sum(1)<0
    f[reverse]=f[reverse,::-1]
    j=np.zeros((len(p),4),'B'); j[:,0]=joints
    w=np.zeros_like(j,dtype='f'); w[:,0]=1
    return dict(p=p,n=n,f=f,uv=np.array(tex,'f'),j=j,w=w,palette=NAMES)


def clearance(p):
    """Conservative smooth-envelope gap for the fixture, not a game fit metric."""
    x,y,z=p.T
    ref=SECTIONS[:,0]
    w,b,f=(np.interp(y,ref,col) for col in SECTIONS[:,1:].T)
    depth=(f-b)/2
    torso=(np.hypot(x/w,(z-(f+b)/2)/depth)-1)*np.minimum(w,depth)
    G=np.maximum.reduce([torso,ref[0]-y,y-ref[-1]])
    h=(np.abs(x)-.93*(y-1.45))/(1+.93**2)
    axis=(y-1.45+.93*np.abs(x))/np.hypot(1,.93)
    arm=np.hypot(axis,z+.019)-np.interp(h,[.15,.20,.32,.46],[.046,.046,.039,.035])
    G=np.minimum(G,np.maximum.reduce([arm,(.15-h)*np.hypot(1,.93),(h-.46)*np.hypot(1,.93)]))
    ys=[.095,.42,.64,.79]
    w=np.interp(y,ys,[.04,.06,.074,.083]); d=np.interp(y,ys,[.049,.067,.077,.085])
    leg=(np.hypot((np.abs(x)-.079)/w,(z+.014)/d)-1)*np.minimum(w,d)
    return np.minimum(G,np.maximum.reduce([leg,ys[0]-y,y-ys[-1]]))


def check_mesh(case,mesh):
    p,n,uv,f=(mesh[k] for k in ('p','n','uv','f'))
    case.assertEqual(p.shape,n.shape)
    case.assertEqual(uv.shape,(len(p),2))
    case.assertTrue(all(np.isfinite(x).all() for x in (p,n,uv)))
    np.testing.assert_allclose(np.linalg.norm(n,axis=1),1,atol=1e-5)
    case.assertTrue(np.issubdtype(f.dtype,np.integer) and f.ndim==2 and f.shape[1]==3)
    case.assertTrue(f.min()>=0 and f.max()<len(p))
    t=p[f]; s=uv[f]; a,b=s[:,1]-s[:,0],s[:,2]-s[:,0]
    case.assertGreater(np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1).min(),1e-10)
    case.assertGreater(abs(a[:,0]*b[:,1]-a[:,1]*b[:,0]).min(),1e-9)
    case.assertTrue(np.all((uv>=0)&(uv<=1)))
    mid=len(p)//2
    thick=np.linalg.norm(p[:mid]-p[mid:],axis=1)
    case.assertTrue(np.all((thick>=.0012)&(thick<=.0024)))
    # Every edge, including cuffs, cut edges and the facing, is sealed.
    edges=np.sort(np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1)
    case.assertTrue(np.all(np.unique(edges,axis=0,return_counts=True)[1]==2))
    samples=np.vstack((p,t.mean(1),.5*(t[:,0]+t[:,1]),.5*(t[:,1]+t[:,2]),
                       .5*(t[:,2]+t[:,0])))
    return float(clearance(samples).min())


def midpoint(mesh):
    p=mesh['p']; n=len(p)//2
    return (p[:n]+p[n:])*.5


def seam_rows(mesh):
    mid=midpoint(mesh)
    uv=mesh['uv'][:len(mid)]
    a,b,c,d=(mid[uv[:,i]==op(uv[:,i])] for i,op in
             ((1,np.min),(1,np.max),(0,np.min),(0,np.max)))
    return a,b,c,d


class Celestial(unittest.TestCase):
    def test_twenty_cuts(self):
        body=form()
        for code in CODES:
            make=importlib.import_module('look_'+code).build
            palette=set()
            for level,(vc,tc) in enumerate(CAPS):
                pieces=make(body,level)
                sizes=[(len(m['p']),len(m['f'])) for m,*_ in pieces]
                v,t=np.sum(sizes,axis=0)
                self.assertLessEqual(v,vc); self.assertLessEqual(t,tc)
                gaps=[]
                for i,(m,f,c,b) in enumerate(pieces):
                    self.assertIn(f,PREVIEW); self.assertRegex(c,r'^[0-9a-fA-F]{6}$')
                    self.assertIn(b,('dress','train','skirt','fit'))
                    if m['p'][:,1].min()<.89:
                        self.assertNotEqual(b,'fit')
                    palette.add((f,c))
                    with self.subTest(code=code,level=level,piece=i):
                        gaps.append(check_mesh(self,m))
                        self.assertGreaterEqual(gaps[-1],0.,f'{code} piece {i}: {gaps[-1]*1000:.2f} mm')
                self.assertTrue(any(f in ('chiffon','organza') for _,f,_,_ in pieces))
                self.assertTrue(any(f in ('silk','satin') for _,f,_,_ in pieces))
                ms=[p[0] for p in pieces]
                def attached(root, garment_edge):
                    # Mid-surface stitch lines, independent of the lining normal.
                    delta=root[:,None]-garment_edge
                    self.assertLess(np.linalg.norm(delta,axis=-1).min(axis=1).max(),3e-7)

                if code=='024':
                    np.testing.assert_allclose(seam_rows(ms[1])[3],seam_rows(ms[2])[0],atol=2e-7)
                    for root in seam_rows(ms[1])[:2]:
                        attached(root,seam_rows(ms[0])[0])
                if code=='024y':
                    np.testing.assert_allclose(seam_rows(ms[1])[0],seam_rows(ms[2])[0],atol=2e-7)
                    np.testing.assert_allclose(seam_rows(ms[1])[1],seam_rows(ms[3])[0],atol=2e-7)
                    self.assertLess(ms[1]['p'][:,1].max(),1.4)  # no upturned shoulder corner
                if code=='052':
                    for i in (2,3):
                        np.testing.assert_allclose(seam_rows(ms[0])[i],seam_rows(ms[1])[5-i],atol=2e-7)
                        for root,body_mesh in zip(seam_rows(ms[i])[:2],ms[:2]):
                            attached(root,seam_rows(body_mesh)[0])
                if code=='052y':
                    edge=seam_rows(ms[2])[1]
                    for i in (3,4,5):
                        attached(seam_rows(ms[i])[0],edge)
                    for i in (3,4):
                        np.testing.assert_allclose(seam_rows(ms[i])[3],seam_rows(ms[i+1])[2],atol=2e-7)
                    for m in ms[6:]:
                        for root in seam_rows(m)[:2]:
                            attached(root,seam_rows(ms[2])[0])
                if level==0:
                    # Same eligibility as outfit_pack's LOD0 panel pass, but
                    # require a substantial sheer free panel rather than a strap.
                    sag = [m for m,f,_,_ in pieces if f in ('organza','chiffon')
                           and np.ptp(m['p'][:,1])>.18 and 3<=len(m['p'])//2<=512
                           and len(m['f'])==4*(len(m['p'])//2-1)]
                    self.assertTrue(sag,code)
                print(f'{code} L{level}: {v}/{t}, min sampled clearance {1000*min(gaps):.2f} mm')
            self.assertLessEqual(len(palette),8)

    @unittest.skipUnless(importlib.util.find_spec('compression'),'baseline drape_probe needs Python 3.14+')
    def test_pinned_free_shell(self):
        from drape_probe import _sag
        for code,piece in zip(CODES,(3,2,4,4)):
            mesh=importlib.import_module('look_'+code).build(form(),0)[piece][0]
            mid=midpoint(mesh).astype(float)
            self.assertLessEqual(len(mid),512)
            faces=mesh['f']
            face=faces[(faces<len(mid)).all(axis=1)]
            v=mesh['uv'][:len(mid),1]
            fail=[]
            result=_sag(mid,face,v<=v.min()+.006,fail)
            self.assertEqual(fail,[])
            self.assertEqual(result['anchor_error_mm'],0)
            self.assertGreater(result['displacement_mm'],0)
            print(f'{code} pinned shell: {result}')

    @unittest.skipUnless(importlib.util.find_spec('bpy'),'Blender needed for BVH/official export')
    def test_blender_export_readback(self):
        from blender_outfit import export
        body=form()
        with tempfile.TemporaryDirectory() as tmp:
            dest=Path(tmp)
            np.savez(dest/'body.npz',**body,names=NAMES,slots=np.arange(len(NAMES)))
            for code in CODES:
                export(dest,code)
                for level in range(5):
                    with np.load(dest/f'{level}.npz') as raw:
                        for i,(fabric,colour) in enumerate(raw['materials']):
                            p,j,w,f=(raw[f'{i}_{k}'] for k in ('p','j','w','f'))
                            self.assertTrue(np.isfinite(p).all() and np.isfinite(w).all())
                            self.assertTrue((w>=0).all() and j.max()<len(NAMES))
                            np.testing.assert_allclose(w.sum(axis=1),1,atol=2e-6)
                            if (code=='024' and i==2) or (code=='024y' and i in (2,3)):
                                self.assertTrue(all('Arm' in n for n in NAMES[j[w>0]]))
                            if np.any(p[:,1]<.86):
                                used=NAMES[j[(p[:,1,None]<.86)&(w>0)]]
                                self.assertTrue(any('Leg' in n for n in used))
                            t=p[f]
                            half=len(p)//2
                            thickness=np.linalg.norm(p[:half]-p[half:],axis=1)
                            self.assertTrue(np.all((thickness>=.0012)&(thickness<=.0024)))
                            self.assertGreaterEqual(clearance(np.vstack((p,t.mean(1)))).min(),0.)
                            self.assertGreater(np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1).min(),1e-10)


if __name__=='__main__':
    unittest.main(argv=[__file__])
