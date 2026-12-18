"""Clothing-only integration, numerical views and Blender export on tailoring gauges.
Run: blender -b --factory-startup --python-exit-code 1 --python tests/test_modern.py
"""
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from fabric_bake import PREVIEW

CODES=('100','049','049y','054y')
LIMITS=((12455,15027),(9692,11270),(6952,7513),(3757,3756),(1739,1502))
# Carrier palette indices from the actual AC_024 foot carrier (outfit_pack._carrier).
JOINTS=np.array(['Jnt_C_Spine2','Jnt_L_Leg1','Jnt_L_Leg2','Jnt_L_Leg1Twist',
                 'Jnt_L_Knee','Jnt_R_Leg2','Jnt_R_Leg1Twist','Jnt_R_Knee',
                 'Jnt_R_Leg1','Jnt_C_Hip','Jnt_C_Spine1','Jnt_L_Arm1',
                 'Jnt_L_Arm2','Jnt_L_Arm1Twist','Jnt_R_Arm1','Jnt_R_Arm2',
                 'Jnt_R_Arm1Twist'])
SLOTS=np.array([0,1,2,5,6,7,10,11,12,13,18,19,20,25,21,22,27],dtype='u1')
SLOT=dict(zip(JOINTS.tolist(),SLOTS.tolist()))
TRUNK=np.array([[.86,.157,-.105,.072],[.90,.159,-.115,.073],[.95,.158,-.120,.084],
                [1.,.139,-.101,.084],[1.05,.108,-.061,.080],[1.10,.088,-.054,.087],
                [1.15,.103,-.071,.099],[1.20,.117,-.085,.137],[1.225,.123,-.092,.147],
                [1.30,.150,-.092,.086],[1.35,.158,-.077,.049],[1.39,.100,-.057,.036],
                # An open rim at the neck lets shoulder shells straddle the edge;
                # the real body continues into a centred neck column here.
                [1.42,.040,-.056,.037],[1.50,.045,-.053,.010]])


def gauge(*, legs=True, wide=False):
    """Disconnected oval calipers and two tilted sleeve lasts. No asset inputs."""
    points=[]; faces=[]; normals=[]
    n=64
    a=np.arange(n)*2*np.pi/n
    c,s=np.cos(a),np.sin(a)

    def add(x,y,z,nx,ny,nz):
        p=np.stack(np.broadcast_arrays(x,y,z),axis=-1)
        normal=np.stack(np.broadcast_arrays(nx+0*x,ny+0*y,nz+0*z),axis=-1)
        normal=normal/np.linalg.norm(normal,axis=-1,keepdims=True)
        grid=len(points)+np.arange(p.shape[0]*n).reshape(-1,n)
        g,h=grid[:-1],grid[1:]
        k,m=np.roll(g,-1,axis=1),np.roll(h,-1,axis=1)
        faces.extend(np.stack((g,k,m,g,m,h),axis=-1).reshape(-1,3))
        points.extend(p.reshape(-1,3)); normals.extend(normal.reshape(-1,3))

    y,w,b,f=TRUNK.T[:,:,None]
    add(w*s*(1.1 if wide else 1.),y,(f+b)/2+(f-b)/2*c,s,0,c)
    for side in (-1,1):
        x=np.linspace(.149,.39,13)[:,None]
        rad=np.interp(x,[.149,.37],[.046,.035])
        add(side*x,1.45-.93*x+np.hypot(1,.93)*rad*c,-.019+rad*s,
            side*.93*c,c,np.hypot(1,.93)*s)
        if legs:
            y,cx,cz,rx,rz=np.array([
                [.12,.092,-.003,.032,.040],[.15,.092,-.003,.033,.041],
                [.30,.088,-.006,.041,.046],[.50,.084,-.006,.048,.051],
                [.68,.082,-.009,.061,.069],[.76,.081,-.011,.066,.074],
                [.81,.080,-.012,.070,.078]]).T[:,:,None]
            add(side*cx+rx*s,y,cz+rz*c,s,0,c)
    j=np.zeros((len(points),4),'u1'); weights=np.zeros(j.shape,'f'); weights[:,0]=1
    return dict(p=np.asarray(points,'f'),n=np.asarray(normals,'f'),f=np.asarray(faces,'i'),
                uv=np.zeros((len(j),2),'f'),j=j,w=weights,palette=JOINTS)


def view_span(pieces,y,deg):
    """Horizontal extent of triangle/plane cuts; no pictures or body geometry."""
    ang=np.radians(deg)
    spans=[]
    for m,*_ in pieces:
        tri=m['p'][m['f']]; nxt=np.roll(tri,-1,axis=1)
        cut=(tri[...,1]>y)!=(nxt[...,1]>y)
        a,b=tri[cut],nxt[cut]
        if len(a):
            p=a+((y-a[:,1])/(b[:,1]-a[:,1]))[:,None]*(b-a)
            spans.extend(p[:,0]*np.cos(ang)+p[:,2]*np.sin(ang))
    return np.ptp(spans)


def sheet(piece):
    p=piece[0]['p']; h=len(p)//2
    return (p[:h]+p[h:])/2


class Modern(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g=gauge()
        cls.builds={k:import_module('look_'+k).build for k in CODES}
        cls.looks={k:[fn(cls.g,i) for i in range(5)] for k,fn in cls.builds.items()}

    def mesh_ok(self,p,n,uv,f):
        self.assertTrue(all(np.isfinite(a).all() for a in (p,n,uv)))
        self.assertEqual(p.shape,n.shape); self.assertEqual(uv.shape,(len(p),2))
        self.assertTrue(np.issubdtype(f.dtype,np.integer))
        self.assertEqual(f.shape[1],3)
        self.assertTrue(((0<=f)&(f<len(p))).all())
        self.assertTrue(((0<=uv)&(uv<=1)).all())
        np.testing.assert_allclose(np.linalg.norm(n,axis=1),1.,atol=2e-6)
        tri=p[f]
        self.assertGreater(np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1).min(),1e-10)
        tri=uv[f]; a,b=tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]
        self.assertGreater(np.abs(a[:,0]*b[:,1]-b[:,0]*a[:,1]).min(),1e-8)
        ed=np.stack((f,np.roll(f,1,axis=1)),axis=-1).reshape(-1,2)
        _,inv,num=np.unique(np.sort(ed,axis=1),axis=0,return_inverse=True,return_counts=True)
        self.assertTrue((num==2).all())
        self.assertTrue((np.bincount(inv,weights=np.sign(ed[:,1]-ed[:,0]))==0).all())

    def test_five_levels_geometry_shadow_and_budget(self):
        for code,levels in self.looks.items():
            pairs=set(); counts=[]
            for lv,pieces in enumerate(levels):
                with self.subTest(code=code,level=lv):
                    nv=nf=0; drape=0; opaque=0
                    for m,mat,dye,bind in pieces:
                        p,n,uv,f=[m[k] for k in ('p','n','uv','f')]
                        self.mesh_ok(p,n,uv,f)
                        # outfit_pack's pinned-panel recognition and opaque shadow source
                        half=len(p)//2
                        gauge_mm=1000*np.linalg.norm(p[:half]-p[half:],axis=1)
                        self.assertGreaterEqual(gauge_mm.min(),.69)
                        self.assertLess(gauge_mm.max(),4.)
                        drape+=int(3<=half<=512 and len(f)==4*(half-1))
                        self.assertIn(mat,PREVIEW); self.assertRegex(dye,r'^[0-9a-f]{6}$')
                        self.assertIn(bind,('fit','dress','skirt','train','trouser_L','trouser_R'))
                        opaque+=(mat not in {'organza','chiffon','lace','hosiery'})
                        pairs.add((mat,dye)); nv+=len(p); nf+=len(f)
                    self.assertTrue(drape and opaque)
                    self.assertLessEqual(nv,LIMITS[lv][0]); self.assertLessEqual(nf,LIMITS[lv][1])
                    if counts: self.assertTrue(nv<counts[-1][0] and nf<counts[-1][1])
                    counts.append((nv,nf))
            self.assertLessEqual(len(pairs),8)
            print(f'{code} vertices/triangles {counts}; materials {len(pairs)}; pieces {len(levels[0])}')

    def test_silhouette_and_material_placement(self):
        for lv in range(5):
            obs,vest,pant,coat=[self.looks[k][lv] for k in CODES]
            with self.subTest(level=lv):
                self.assertEqual(len(obs),10)
                for i in (5,6,7,8):
                    self.assertEqual(obs[i][3],'skirt')
                    p=sheet(obs[i])
                    self.assertGreater(np.ptp(p[:,1]),.20)
                    root=p[p[:,1]>p[:,1].max()-.023]
                    tip=p[p[:,1]<p[:,1].min()+.033]
                    self.assertGreater(np.ptp(root[:,0])+np.ptp(root[:,2]),
                                       2*(np.ptp(tip[:,0])+np.ptp(tip[:,2])))
                lapel=sheet(vest[2])
                self.assertGreater(lapel[:,0].min(),0)
                self.assertGreater(np.ptp(lapel[:,1]),.18)
                self.assertEqual(sum(m=='brocade' for _,m,_,_ in vest),1)
                tapes=[sheet(x) for x in vest if x[1]=='silk']
                self.assertEqual(len(tapes),4)
                self.assertEqual(sum(np.ptp(p[:,1])>.20 for p in tapes),2)
                for i,side,mode in ((0,-1,'trouser_R'),(3,1,'trouser_L')):
                    leg=np.vstack([sheet(pant[i+j]) for j in range(3)])
                    self.assertTrue((leg[leg[:,1]<.70,0]*side>0).all())
                    self.assertLess(leg[:,1].min(),.16); self.assertGreater(leg[:,1].max(),1.07)
                    # The whole leg — front, rear and the contrast side gore —
                    # rides its own thigh, not the shared skirt blend.
                    self.assertTrue(all(pant[i+j][3]==mode for j in range(3)))
                    self.assertEqual(pant[i+2][1:3],('suede','4b515c'))
                    gore=sheet(pant[i+2]); knee=gore[abs(gore[:,1]-.495)<.001]
                    self.assertGreater(np.ptp(knee[:,2]),.040)
                front,back=[sheet(x) for x in coat[:2]]
                self.assertGreater(front[:,1].min()-back[:,1].min(),.025)
                self.assertGreater(front[front[:,1]<.83,2].min()-back[back[:,1]<.83,2].max(),.035)
                for piece in coat[4:6]:
                    x,y,z=sheet(piece).T
                    cuff=abs(x)>.32; cy=1.45-.93*abs(x)
                    self.assertLess((y-cy)[cuff].min(),-.042); self.assertGreater((y-cy)[cuff].max(),.042)
                    self.assertGreater(z[cuff].max(),.015); self.assertLess(z[cuff].min(),-.052)
                for code in CODES:
                    span=[round(1000*view_span(self.looks[code][lv],.90,a)) for a in (0,45,90)]
                    if lv==0: print(f'{code} hip spans front/45/side (mm): {span}')

    def test_free_shell_pins_are_at_root_not_hem(self):
        for code,i in (('100',7),('049',5),('049y',5),('054y',1)):
            for lv,pieces in enumerate(self.looks[code]):
                with self.subTest(code=code,level=lv):
                    piece=pieces[i]
                    p=sheet(piece)
                    uv=piece[0]['uv'][:len(p)]
                    root=uv[:,1]<uv[:,1].min()+.006
                    hem=uv[:,1]>uv[:,1].max()-.006
                    self.assertGreaterEqual(root.sum(),3)
                    self.assertGreater(p[root,1].min()-p[hem,1].max(),.13)
                    self.assertGreaterEqual(np.ptp(p[root,0])+np.ptp(p[root,2]),.035)

    def test_bad_level_missing_leg_and_sizing(self):
        for code,fn in self.builds.items():
            for lv in (-1,5):
                with self.assertRaises(ValueError): fn(self.g,lv)
            old=self.looks[code][4]
            adjusted=fn(gauge(wide=True),4)
            i=6 if code=='049y' else 0
            self.assertGreater(np.ptp(adjusted[i][0]['p'][:,0]),np.ptp(old[i][0]['p'][:,0])*1.05)
        with self.assertRaisesRegex(ValueError,'separate trouser-leg'): self.builds['049y'](gauge(legs=False),4)

    @unittest.skipUnless(find_spec('bpy'),'Blender required for actual export')
    def test_blender_export_readback_and_clearance(self):
        from blender_outfit import export
        from mathutils.bvhtree import BVHTree
        tree=BVHTree.FromPolygons(self.g['p'].tolist(),self.g['f'].tolist(),all_triangles=True)
        for code,levels in self.looks.items():
            with TemporaryDirectory() as tmp:
                path=Path(tmp)
                np.savez(path/'body.npz',**self.g,names=JOINTS,slots=SLOTS)
                export(path,code)
                self.assertEqual(len(list(path.glob('[0-4].npz'))),5)
                for lv,pieces in enumerate(levels):
                    with np.load(path/f'{lv}.npz') as out:
                        self.assertEqual(len(out.files),6*len(pieces)+1)
                        np.testing.assert_array_equal(out['materials'],[piece[1:3] for piece in pieces])
                        surfaces=[]
                        for i,(mesh,_,_,mode) in enumerate(pieces):
                            with self.subTest(code=code,level=lv,piece=i):
                                p,n,uv,f,j,w=[out[f'{i}_{k}'] for k in ('p','n','uv','f','j','w')]
                                self.mesh_ok(p,n,uv,f)
                                for k in ('f','n','uv'): np.testing.assert_array_equal(out[f'{i}_{k}'],mesh[k])
                                self.assertEqual(j.shape,(len(p),4)); self.assertEqual(w.shape,j.shape)
                                self.assertTrue(np.isin(j,SLOTS).all() and (w>=0).all())
                                np.testing.assert_allclose(w.sum(axis=1),1.,atol=1e-6)
                                # Loose hems are now projected to clearance like
                                # fitted cloth; positions need not equal authored.
                                if mode=='skirt':
                                    hang=('Jnt_C_Hip','Jnt_L_Leg1Twist','Jnt_R_Leg1Twist',
                                          'Jnt_L_Leg1','Jnt_R_Leg1')
                                    self.assertTrue(np.isin(j[w>0],[SLOT[n] for n in hang]).all())
                                if mode=='dress':
                                    hang=('Jnt_C_Hip','Jnt_C_Spine1','Jnt_C_Spine2',
                                          'Jnt_L_Leg1Twist','Jnt_R_Leg1Twist','Jnt_L_Leg1','Jnt_R_Leg1')
                                    self.assertTrue(np.isin(j[w>0],[SLOT[n] for n in hang]).all())
                                if mode in ('trouser_L','trouser_R'):
                                    s=mode[-1]
                                    leg=[SLOT[n] for n in
                                         (f'Jnt_{s}_Leg1Twist',f'Jnt_{s}_Leg1',f'Jnt_{s}_Leg2')]
                                    self.assertTrue(np.isin(j[w>0],[SLOT['Jnt_C_Hip'],*leg]).all())
                                    low=p[:,1]<.70
                                    self.assertTrue(np.isin(j[low][w[low]>0],leg).all())
                                    self.assertTrue(((j==SLOT[f'Jnt_{s}_Leg2'])&(w>0))[p[:,1]<.52].any())
                                if code=='054y' and i in (4,5):
                                    s='R' if i==4 else 'L'
                                    arm=[SLOT[f'Jnt_{s}_Arm1'],SLOT[f'Jnt_{s}_Arm2'],SLOT[f'Jnt_{s}_Arm1Twist']]
                                    self.assertTrue(np.isin(j[w>0],arm).all())
                                surface=BVHTree.FromPolygons(p.tolist(),f.tolist(),all_triangles=True)
                                surfaces.append(surface)
                                self.assertFalse(bool(surface.overlap(tree)),'exported fabric cuts a gauge')
                        # Intentional sewing contacts survive actual fitting,
                        # including the coarse ground and both sides of each armhole.
                        if code=='100':
                            for fold in surfaces[2:]:
                                self.assertTrue(any(fold.overlap(g) for g in surfaces[:2]))
                        else:
                            joins={
                                '049':[(1,2),(0,11),(1,12),*((5,j) for j in range(6,10))],
                                '049y':[(0,2),(1,2),(3,5),(4,5),(6,8),(7,8),(6,9),(7,9)],
                                '054y':[(0,2),(1,3),(1,4),(1,5),(0,8),(4,8),(0,9),(5,9)],
                            }[code]
                            for a,b in joins:
                                self.assertTrue(surfaces[a].overlap(surfaces[b]),f'{code} L{lv} seam {a}/{b}')
                            if code=='049':
                                self.assertTrue(any(surfaces[3].overlap(s) for s in surfaces[:2]))


if __name__=='__main__':
    unittest.main(argv=[__file__],verbosity=2)
