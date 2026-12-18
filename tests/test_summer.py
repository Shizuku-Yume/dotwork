"""Summer pattern gates. No game data, rendered figures, animation or GPU required.
blender -b --factory-startup --python-exit-code 1 --python tests/test_summer.py
"""
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

TOOLS = Path(__file__).resolve().parents[1]/'tools'
sys.path.insert(0,str(TOOLS))
from fabric_bake import PREVIEW

CODES = ('050','050y','097','097y')
BUDGET = ((12455,15027),(9692,11270),(6952,7513),(3757,3756),(1739,1502))
JOINTS = np.array(['Jnt_C_Hip','Jnt_C_Spine1','Jnt_C_Spine2','Jnt_L_Leg1Twist',
                   'Jnt_R_Leg1Twist','Jnt_L_Arm1','Jnt_L_Arm2','Jnt_R_Arm1','Jnt_R_Arm2'])
SLOTS = np.array([3,7,8,0,6,4,2,5,1],'u1')
SEE_THROUGH = {'organza','chiffon','lace','hosiery'}


def gauge(width=1.,arms=True):
    """Oval tailoring gauges, two low stand posts, inclined sleeve mandrels."""
    points,faces,normals = [],[],[]
    theta = np.arange(48)*2*np.pi/48
    s,c = np.sin(theta),np.cos(theta)

    def sleeve_grid(x,y,z,nx,ny,nz):
        grid = np.stack(np.broadcast_arrays(x,y,z),-1)
        n = np.stack(np.broadcast_arrays(nx+0*x,ny+0*y,nz+0*z),-1)
        n /= np.linalg.norm(n,axis=-1,keepdims=True)
        base = len(points)+np.arange(grid.size//3).reshape(grid.shape[:2])
        a,b = base[:-1],base[1:]
        faces.extend(np.stack((a,np.roll(a,-1,1),b,np.roll(a,-1,1),np.roll(b,-1,1),b),-1).reshape(-1,3))
        points.extend(grid.reshape(-1,3)); normals.extend(n.reshape(-1,3))

    sections = [[.79,.161,-.096,.070],[.900,.159,-.115,.073],[.950,.158,-.120,.084],
                [1.000,.139,-.101,.084],[1.050,.108,-.061,.080],[1.100,.088,-.054,.087],
                [1.150,.103,-.071,.099],[1.200,.117,-.085,.137],[1.225,.123,-.092,.147],
                [1.300,.150,-.092,.086],[1.350,.158,-.077,.049],[1.390,.106,-.058,.041]]
    # The stand is a solid bust, not an open tube: a short trapezius ledge
    # runs into a slim neck column (donor CD_098: +/-40 mm wide, z -57..+33
    # at y=1.40, rising to the skull). Strap and collar spans legitimately
    # cover that zone; an open rim would register them inside.
    neck = [[1.40,.040,-.058,.032],[1.44,.042,-.054,.018],[1.468,.010,-.008,.008]]
    y,w,b,f = np.array(sections+neck).T[:,:,None]
    sleeve_grid(width*w*s,y,(f+b)/2+(f-b)*c/2,s,0,c)
    ring = len(points)-48+np.arange(48)
    faces.extend(np.stack((ring,np.roll(ring,-1),np.full(48,len(points))),-1))
    points.append([0,1.478,0]); normals.append([0,1,0])
    for side in (-1,1):
        y = np.array([.19,.50,.69,.745,.80])[:,None]
        r = np.array([.036,.045,.061,.066,.070])[:,None]
        sleeve_grid(side*.078+r*s,y,-.008+1.12*r*c,s,0,c)
        if arms:
            span = np.linspace(.146,.375,11)[:,None]
            rad = np.interp(span,[.146,.375],[.046,.035])
            sleeve_grid(side*span,1.45-.93*span+np.hypot(1,.93)*rad*c,-.019+rad*s,
                        side*.93*c,c,np.hypot(1,.93)*s)
    p = np.array(points,'f')
    j = np.zeros((len(p),4),'u1'); w = np.zeros(j.shape,'f'); w[:,0] = 1
    return dict(p=p,n=np.array(normals,'f'),f=np.array(faces,'i'),
                uv=np.zeros((len(p),2),'f'),j=j,w=w,palette=JOINTS)


def lined(m):
    return len(m['f'])==4*(len(m['p'])//2-1)


def middle(m):
    h = len(m['p'])//2
    return .5*(m['p'][:h]+m['p'][h:])


class Summer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = gauge()
        cls.make = {c:import_module('look_'+c).build for c in CODES}
        cls.all = {c:[fn(cls.g,i) for i in range(5)] for c,fn in cls.make.items()}

    def valid(self,m):
        p,n,f,uv = [m[k] for k in ('p','n','f','uv')]
        self.assertEqual(n.shape,p.shape); self.assertEqual(uv.shape,(len(p),2))
        self.assertTrue(all(np.isfinite(v).all() for v in (p,n,uv)))
        np.testing.assert_allclose(np.linalg.norm(n,axis=1),1,atol=3e-5)
        self.assertTrue(((uv>=0)&(uv<=1)).all())
        self.assertEqual(f.shape[1],3)
        self.assertTrue(np.issubdtype(f.dtype,np.integer) and ((f>=0)&(f<len(p))).all())
        tri = p[f]; self.assertGreater(np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1).min(),1e-11)
        t = uv[f]; a,b = t[:,1]-t[:,0],t[:,2]-t[:,0]
        self.assertGreater(np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0]).min(),1e-9)

    def test_five_lod_contract(self):
        for c,levels in self.all.items():
            counts,palette = [],set()
            for lv,pieces in enumerate(levels):
                v=f=0
                for i,(m,mat,hexcolor,bind) in enumerate(pieces):
                    with self.subTest(code=c,lv=lv,piece=i):
                        self.valid(m); self.assertIn(mat,PREVIEW)
                        self.assertRegex(hexcolor,r'^[0-9a-f]{6}$')
                        self.assertIn(bind,('fit','skirt','dress','train'))
                        palette.add((mat,hexcolor))
                        self.assertTrue(bind!='fit' or m['p'][:,1].min()>.92)
                        v+=len(m['p']); f+=len(m['f'])
                        if not lined(m):
                            continue
                        h=len(m['p'])//2
                        mm = 1000*np.linalg.norm(m['p'][:h]-m['p'][h:],axis=1)
                        self.assertGreater(mm.min(),.85); self.assertLess(mm.max(),3)
                        e=np.stack((m['f'],np.roll(m['f'],-1,axis=1)),axis=-1).reshape(-1,2)
                        _,idx,num=np.unique(np.sort(e,axis=1),axis=0,return_inverse=True,return_counts=True)
                        self.assertTrue((num==2).all())
                        self.assertTrue((np.bincount(idx,weights=np.sign(e[:,1]-e[:,0]))==0).all())
                with self.subTest(code=c,lv=lv):
                    self.assertTrue(any(mat not in SEE_THROUGH and lined(m) for m,mat,_,_ in pieces))
                    self.assertTrue(any(lined(m) and 3<=len(m['p'])//2<=512 for m,*_ in pieces))
                    self.assertLessEqual(v,BUDGET[lv][0]); self.assertLessEqual(f,BUDGET[lv][1])
                    if counts: self.assertTrue(v<counts[-1][0] and f<counts[-1][1])
                counts.append((v,f))
            print(c,'vertices/triangles',counts,'dyes',len(palette),'pieces',len(levels[0]))
            self.assertLessEqual(len(palette),8)

    def test_cuts_and_binding(self):
        for lv in range(5):
            sailor,shirt,halter,dress = [self.all[c][lv] for c in CODES]
            skirt=middle(sailor[-1][0]); uv=sailor[-1][0]['uv'][:len(skirt)]
            hem=skirt[np.isclose(uv[:,1],uv[:,1].max())]
            self.assertGreater(np.ptp(hem[:,1]),.065)
            # On every LOD the eight unequal lip-to-valley intervals survive.
            self.assertGreaterEqual(len(hem),25)
            self.assertEqual(sailor[4][3],'fit')
            back=middle(sailor[4][0]); self.assertLess(back[:,2].max(),0)
            self.assertGreater(np.ptp(middle(sailor[7][0])[:,2]),.018)
            self.assertGreater(np.ptp(middle(sailor[8][0])[:,1]),np.ptp(middle(sailor[9][0])[:,1]))
            wrap=middle(shirt[-1][0]); self.assertGreater(np.ptp(wrap[wrap[:,1]<.80,1]),.095)
            for sleeve,cuff in [(4,5),(6,7)]:
                p=middle(shirt[cuff][0]); radius=np.hypot((p[:,1]-1.45+.93*abs(p[:,0]))/np.hypot(1,.93),p[:,2]+.019)
                self.assertTrue(((radius>.048)&(radius<.063)).all())
                self.assertGreater(abs(middle(shirt[sleeve][0])[:,0]).max(),.32)
            for i in [1,2]:
                p=middle(halter[i][0]); self.assertLess(p[:,0].min(),-.055); self.assertGreater(p[:,0].max(),.055)
                self.assertGreater(p[:,1].max(),1.36)
            self.assertEqual(halter[3][3],'skirt'); self.assertNotIn(halter[3][1],SEE_THROUGH)
            self.assertEqual(halter[4][1],'chiffon'); self.assertFalse(lined(halter[5][0]))
            knot=middle(halter[6][0]); self.assertGreater(knot[:,0].min(),.12)
            self.assertGreater(np.ptp(knot[:,2]),.04)
            self.assertEqual([p[3] for p in halter[-2:]],['train','train'])
            gown=middle(dress[0][0]); self.assertLess(gown[:,1].min(),.30)
            self.assertLess(gown[gown[:,1]>1.344,0].max(),-.03)
            self.assertEqual([p[3] for p in dress[:5]],['dress','dress','fit','skirt','train'])
            self.assertEqual(len({p[2] for p in dress[5:]}),2)
            self.assertLess(middle(dress[4][0])[:,1].min(),gown[:,1].min())

    def test_tape_reacts_to_size_not_sleeve_points(self):
        for code,fn in self.make.items():
            with self.subTest(code=code):
                for lv in (-1,5):
                    with self.assertRaises(ValueError): fn(self.g,lv)
                raw=self.all[code][4][0][0]['p']
                noarm=fn(gauge(arms=False),4)[0][0]['p']
                np.testing.assert_allclose(noarm,raw)
                wide=fn(gauge(width=1.08),4)[0][0]['p']
                self.assertGreater(np.ptp(wide[:,0]),1.06*np.ptp(raw[:,0]))

    @unittest.skipUnless(find_spec('compression'),'drape_probe needs the packed-game loader')
    def test_offline_pinned_drape(self):
        from drape_probe import relax, stress
        for code,choice in [('050',10),('050y',9),('097',4),('097y',4)]:
            # A medium mesh stays under the same 512-point cloth-solve gate.
            m=self.all[code][2][choice][0]; p=middle(m).astype(float)
            uv=m['uv'][:len(p)]; pins=uv[:,1]<uv[:,1].min()+.006
            self.assertGreater(p[pins,1].mean()-p[~pins,1].mean(),.10)
            tri=m['f'][(m['f']<len(p)).all(axis=1)]
            q=relax(p,tri,pins); self.assertTrue(np.isfinite(q).all())
            np.testing.assert_array_equal(q[pins],p[pins])
            sag=1000*(p[~pins,1]-q[~pins,1]).max()
            self.assertGreater(sag,0)
            print(code,'LOD2 fixed',int(pins.sum()),'sag mm',round(sag,3),'strain %',round(100*stress(p,q,tri),3))

    @unittest.skipUnless(find_spec('bpy'),'Blender required for fitted archive checks')
    def test_actual_fit_archive(self):
        from blender_outfit import export
        from mathutils.bvhtree import BVHTree
        tree=BVHTree.FromPolygons(self.g['p'].tolist(),self.g['f'].tolist(),all_triangles=True)
        for code,levels in self.all.items():
            with tempfile.TemporaryDirectory() as tmp:
                work=Path(tmp)
                np.savez(work/'body.npz',**self.g,names=JOINTS,slots=SLOTS)
                export(work,code)
                self.assertEqual(len(list(work.glob('[0-4].npz'))),5)
                for lv,original in enumerate(levels):
                    with np.load(work/f'{lv}.npz') as out:
                        np.testing.assert_array_equal(out['materials'],[p[1:3] for p in original])
                        self.assertEqual(len(out.files),6*len(original)+1)
                        surfaces=[]
                        for i,(m,_,_,mode) in enumerate(original):
                            with self.subTest(code=code,level=lv,piece=i):
                                saved={k:out[f'{i}_{k}'] for k in ('p','n','uv','f','j','w')}
                                self.valid(saved)
                                for k in ('n','uv','f'): np.testing.assert_array_equal(saved[k],m[k])
                                j,w=saved['j'],saved['w']
                                self.assertTrue(np.isin(j,SLOTS).all() and (w>=0).all())
                                self.assertEqual(w.shape,(len(saved['p']),4))
                                np.testing.assert_allclose(w.sum(axis=1),1,atol=2e-6)
                                if mode in ('skirt','train'):
                                    np.testing.assert_array_equal(saved['p'],m['p'])
                                if code=='050y' and i in (4,5,6,7):
                                    self.assertTrue(np.isin(j[w>0],SLOTS[[7,8] if i<6 else [5,6]]).all())
                                mesh=BVHTree.FromPolygons(saved['p'].tolist(),saved['f'].tolist(),all_triangles=True)
                                surfaces.append(mesh)
                                self.assertFalse(bool(mesh.overlap(tree)),'cloth intersects fixture')
                                if mode in ('skirt','train'):
                                    self.assertTrue(np.isin(j[w>0],SLOTS[[0,3,4]]).all())
                                elif mode=='dress':
                                    leg=w[(saved['p'][:,1]<.70)]
                                    if len(leg):
                                        active=j[saved['p'][:,1]<.70][leg>0]
                                        self.assertTrue(np.isin(active,SLOTS[[0,3,4]]).all())
                        joins={'050':[(0,2),(1,2),(0,3),(1,3),(7,8),(7,9),(0,5),(0,6),(2,5),(3,6),
                                      (4,5),(4,6),(5,7),(6,7)],
                               '050y':[(0,4),(2,4),(1,6),(3,6),(4,5),(6,7),(0,8),(1,8)],
                               '097':[(0,1),(0,2),(4,6),(6,7),(6,8),(1,2),(4,7),(4,8)],
                               '097y':[(0,2),(1,2),(1,4),(0,1)]}[code]
                        for a,b in joins:
                            with self.subTest(code=code,level=lv,seam=(a,b)):
                                self.assertTrue(bool(surfaces[a].overlap(surfaces[b])),'open seam')
                        # A dye map is not a second hanging sheet. Check the
                        # ink against the *fitted* outer surface after export.
                        prints={'050':[],'050y':[],'097':[(4,5)],
                                '097y':[(0,5),(0,6),(1,7),(1,8)]}[code]
                        for base,ink in prints:
                            distance=[surfaces[base].find_nearest(tuple(pt))[3]
                                      for pt in out[f'{ink}_p']]
                            self.assertLess(max(distance),.001,'lifted print')
                            self.assertGreater(min(distance),.00008,'print sunk into cloth')


if __name__=='__main__':
    unittest.main(argv=[__file__],verbosity=2)
