"""Offline sewing-buck checks: python tests/test_doll.py, then
blender -b --factory-startup --python-exit-code 1 --python tests/test_doll.py.
No character, stock garment, game or scene file is loaded.
"""
from importlib import import_module, util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from fabric_bake import PREVIEW

CODES=('037y','091','091y','163')
LIMITS=((12455,15027),(9692,11270),(6952,7513),(3757,3756),(1739,1502))
JOINTS=np.array(['Jnt_C_Hip','Jnt_C_Spine1','Jnt_C_Spine2','Jnt_L_Leg1Twist',
                 'Jnt_R_Leg1Twist','Jnt_L_Arm1','Jnt_L_Arm2','Jnt_R_Arm1','Jnt_R_Arm2'])
SLOTS=np.array([4,2,8,5,1,6,0,7,3])


def fixture(arms=True, width=1.):
    """Elliptical milliner's block and two inclined, capped sleeve mandrels."""
    angle=np.arange(64)*2*np.pi/64
    s,c=np.sin(angle),np.cos(angle)
    section=np.array([[.48,.124,-.07,.061],[.75,.162,-.082,.064],[.90,.159,-.115,.073],
                      [.95,.158,-.120,.084],[1.,.139,-.101,.084],[1.05,.108,-.061,.080],
                      [1.10,.088,-.054,.087],[1.15,.103,-.071,.099],[1.20,.117,-.085,.137],
                      [1.225,.123,-.092,.147],[1.30,.150,-.092,.086],
                      [1.35,.158,-.077,.049],[1.39,.075,-.040,.035]])
    y,x,b,f=section.T[:,:,None]
    def stack(*a): return np.stack(np.broadcast_arrays(*a),axis=-1)
    surfaces=[(stack(width*x*s,y,(b+f)/2+(f-b)*c/2),stack(s/(width*x),0*y,2*c/(f-b)))]
    if arms:
        x=np.linspace(.145,.465,23)[:,None]
        radius=np.interp(x,[.145,.175,.245,.37,.465],[.04,.046,.041,.035,.035])
        d=np.hypot(1,.93)
        for side in (-1,1):
            normal=stack(side*.93/d*c,c/d,s)
            axis=stack(side*x,1.45-.93*x,-.019+0*x)
            surfaces.append((axis+radius[...,None]*normal,np.broadcast_to(normal, (len(x),64,3))))
    points=[]; normals=[]; faces=[]
    for grid,n in surfaces:
        N,C=grid.shape[:2]
        ix=sum(map(len,points))+np.arange(N*C).reshape(N,C)
        lo,hi=ix[:-1],ix[1:]
        faces.append(np.stack((lo,np.roll(lo,-1,1),hi,hi,np.roll(lo,-1,1),np.roll(hi,-1,1)),-1).reshape(-1,3))
        points.append(grid.reshape(-1,3)); normals.append(n.reshape(-1,3))
        for row,sign in ((0,-1),(-1,1)):
            j=sum(map(len,points)); rim=np.arange(C)+j+1
            ax=grid[-1].mean(axis=0)-grid[0].mean(axis=0)
            points.append(np.vstack((grid[row].mean(axis=0),grid[row])))
            normals.append(np.tile(sign*ax/np.linalg.norm(ax),(C+1,1)))
            faces.append(np.stack((np.full(C,j),rim,np.roll(rim,-1)),axis=-1))
    p=np.concatenate(points).astype('f'); n=np.concatenate(normals)
    w=np.zeros((len(p),4),'f'); w[:,0]=1
    return dict(p=p,n=(n/np.linalg.norm(n,axis=1,keepdims=True)).astype('f'),
                f=np.vstack(faces).astype('i'),uv=np.zeros((len(p),2),'f'),
                j=np.zeros_like(w,dtype='u1'),w=w,palette=JOINTS)


def sheet(piece):
    p=piece[0]['p']; h=len(p)//2
    return (p[:h]+p[h:])/2


def view(pieces,height):
    """Actual cross section: front width, 45-degree width, front/rear reach."""
    pts=[]
    for m,*_ in pieces:
        tri=m['p'][m['f']]; nxt=np.roll(tri,-1,axis=1)
        cut=(tri[...,1]>height)!=(nxt[...,1]>height)
        a,b=tri[cut],nxt[cut]
        if len(a): pts.append(a+(b-a)*((height-a[:,1])/(b[:,1]-a[:,1]))[:,None])
    x,_,z=np.concatenate(pts).T
    return np.array((np.ptp(x),np.ptp((x+z)/np.sqrt(2)),z.max(),-z.min()))


class Doll(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.buck=fixture()
        cls.fn={code:import_module('look_'+code).build for code in CODES}
        cls.cuts={c:[fn(cls.buck,l) for l in range(5)] for c,fn in cls.fn.items()}

    def mesh(self,m):
        p,n,f,uv=(m[k] for k in ('p','n','f','uv'))
        self.assertEqual(p.shape,n.shape); self.assertEqual(uv.shape,(len(p),2))
        self.assertTrue(all(np.isfinite(a).all() for a in (p,n,uv)))
        np.testing.assert_allclose(np.linalg.norm(n,axis=1),1,atol=1e-5)
        self.assertTrue((uv>0).all() and (uv<1).all())
        self.assertTrue(f.dtype.kind in 'iu' and f.shape[1]==3 and f.min()>=0 and f.max()<len(p))
        a,b,c=p[f].transpose(1,0,2)
        self.assertGreater(np.linalg.norm(np.cross(b-a,c-a),axis=1).min(),1e-11)
        a,b,c=uv[f].transpose(1,0,2); u,v=b-a,c-a
        self.assertGreater(np.abs(u[:,0]*v[:,1]-v[:,0]*u[:,1]).min(),1e-9)
        edges=np.stack((f,np.roll(f,1,axis=1)),axis=-1).reshape(-1,2)
        _,inv,counts=np.unique(np.sort(edges,axis=1),axis=0,return_inverse=True,return_counts=True)
        self.assertTrue((counts==2).all())
        self.assertTrue((np.bincount(inv,weights=np.sign(edges[:,1]-edges[:,0]))==0).all())

    def test_levels(self):
        for code,levels in self.cuts.items():
            keys=set(); counts=[]
            for l,pkg in enumerate(levels):
                size=np.zeros(2,int); drape=0
                for m,mat,dye,mode in pkg:
                    keys.add((mat,dye)); self.assertIn(mat,PREVIEW)
                    self.assertNotIn(mat,('chiffon','organza','lace','hosiery','skin','hair'))
                    self.assertRegex(dye,'^[0-9a-f]{6}$')
                    self.assertIn(mode,('fit','skirt','dress','train','Jnt_C_Hip'))
                    self.mesh(m); p=m['p']; h=len(p)//2
                    self.assertEqual(len(m['f']),4*(h-1))
                    gap=np.linalg.norm(p[:h]-p[h:],axis=1)
                    self.assertTrue(((gap>.001)&(gap<.004)).all())
                    size+=(len(p),len(m['f'])); drape+=int(h<=512 and mode in ('train','skirt','dress'))
                self.assertTrue(drape)
                self.assertTrue((size<=LIMITS[l]).all(),(code,l,size))
                if counts: self.assertTrue((size<counts[-1]).all())
                counts.append(tuple(map(int,size)))
            self.assertLessEqual(len(keys),8)
            print(code,'v/t',counts,'pairs',len(keys),'pieces',len(levels[0]),
                  'at 840 mm front/45/front reach/rear reach mm',np.rint(1000*view(levels[0],.840)).astype(int))

    def test_sewn_construction(self):
        for l in range(5):
            gothic,cake,porcelain,service=[self.cuts[c][l] for c in CODES]
            self.assertEqual([x[3] for x in gothic[-3:]],['train']*3)
            puff,left,right=(sheet(x) for x in gothic[-3:])
            self.assertLess(puff[:,2].max(),-.030)
            self.assertGreater(puff[:,1].min()-min(left[:,1].min(),right[:,1].min()),.17)
            self.assertGreater(-puff[:,2].min(),.27)
            self.assertLess(left[:,0].max(),.01); self.assertGreater(right[:,0].min(),-.01)
            # Square front, three distinctly turned tucks, three hanging hem
            # curves plus three narrower separately coloured trims.
            top=sheet(cake[0]); self.assertLess(abs(top[0,1]-1.286),1e-5)
            self.assertGreater(top[:,1].max()-top[0,1],.049)
            for tuck in cake[6:9]:
                self.assertGreater(np.ptp(sheet(tuck)[:,0]),.13)
            self.assertEqual(len({x[1:3] for x in cake[-6:][1::2]}),3)
            strips=[]
            for tier,trim in zip(cake[-6::2],cake[-5::2]):
                hem=sheet(tier); binding=sheet(trim)
                self.assertGreater(np.ptp(hem[:,1]),.14)
                self.assertLess(np.ptp(binding[:,1]),.06)
                strips.append(hem[:,1].min())
            self.assertTrue(np.all(np.diff(strips)<-.09))
            self.assertEqual(sum(x[3]=='skirt' for x in porcelain),2) # one skirt ruffle + edge
            self.assertGreater(np.ptp(sheet(porcelain[0])[:,1]),.53)
            self.assertEqual(sum(x[1]=='embroidery' for x in porcelain),5)
            buttons=[sheet(x) for x in service if x[1]=='velvet']
            self.assertEqual(len(buttons),6)
            for a,b in zip(buttons[::2],buttons[1::2]):
                self.assertLess(a[:,0].max(),-.015); self.assertGreater(b[:,0].min(),.015)
                np.testing.assert_allclose(a[:,1].mean(),b[:,1].mean(),atol=1e-6)
            apron=sheet(service[15]); self.assertGreater(apron[:,2].min(),.045)
            self.assertGreater(np.ptp(apron[:,0]),.30)
            purse=sheet(service[16]); self.assertGreater(np.ptp(purse[:,2]),.08)
            self.assertGreater(np.ptp(purse[:,0]),.03); self.assertGreater(purse[:,0].min(),.15)
            for pkg,pairs in ((gothic,[(0,1),(0,3),(5,6),(5,8)]),
                              (cake,[(0,1),(0,2),(3,4),(3,5)]),
                              (porcelain,[(0,1),(0,2),(3,4),(3,5)]),
                              (service,[(0,1),(0,2),(4,5),(4,6)])):
                for base,cap in pairs:
                    a,b=sheet(pkg[base]),sheet(pkg[cap])
                    dist=np.linalg.norm(a[:,None]-b[None,:],axis=-1)
                    self.assertGreaterEqual((dist.min(axis=0)<2e-6).sum(),2)

    def test_grading_and_missing_section(self):
        wide=fixture(width=1.1)
        for code,build in self.fn.items():
            g=self.cuts[code][-1]; other=build(wide,4)
            self.assertGreater(np.ptp(sheet(other[0])[:,0]),np.ptp(sheet(g[0])[:,0])*1.08)
            np.testing.assert_allclose(sheet(build(fixture(arms=False),4)[0]),sheet(g[0]),atol=1e-6)
            broken={**self.buck,'f':np.empty((0,3),int)}
            with self.assertRaisesRegex(ValueError,'no fitting section'): build(broken,0)
            for l in (-1,5):
                with self.assertRaises(ValueError): build(self.buck,l)

    @unittest.skipUnless(util.find_spec('bpy'),'requires background Blender')
    def test_actual_export_and_readback(self):
        from blender_outfit import export
        from mathutils.bvhtree import BVHTree
        gauge=BVHTree.FromPolygons(self.buck['p'].tolist(),self.buck['f'].tolist(),all_triangles=True)
        for code,levels in self.cuts.items():
            with TemporaryDirectory() as temp:
                path=Path(temp)
                np.savez(path/'body.npz',**self.buck,names=JOINTS,slots=SLOTS)
                export(path,code)
                self.assertEqual(len(list(path.glob('[0-4].npz'))),5)
                for l,pkg in enumerate(levels):
                    with np.load(path/f'{l}.npz',allow_pickle=False) as z:
                        np.testing.assert_array_equal(z['materials'],[v[1:3] for v in pkg])
                        self.assertEqual(len(z.files),1+6*len(pkg))
                        surfaces=[]
                        for i,(raw,_,_,mode) in enumerate(pkg):
                            m={k:z[f'{i}_{k}'] for k in ('p','n','uv','f','w','j')}
                            self.mesh(m)
                            j,w=m['j'],m['w']; p=m['p']
                            self.assertEqual(j.shape,(len(p),4)); self.assertEqual(j.shape,w.shape)
                            self.assertTrue(np.isin(j,SLOTS).all() and (w>=0).all())
                            np.testing.assert_allclose(w.sum(axis=1),1,atol=2e-6)
                            for k in ('f','uv','n'): np.testing.assert_array_equal(m[k],raw[k])
                            if mode not in ('fit','dress'): np.testing.assert_array_equal(p,raw['p'])
                            act=j[w>0]
                            if mode in ('train','skirt'):
                                self.assertTrue(np.isin(act,SLOTS[[0,3,4]]).all())
                                self.assertTrue(np.isin(act,SLOTS[[3,4]]).any())
                            if mode=='Jnt_C_Hip': self.assertTrue((act==SLOTS[0]).all())
                            tree=BVHTree.FromPolygons(p.tolist(),m['f'].tolist(),all_triangles=True)
                            self.assertFalse(bool(tree.overlap(gauge)),(code,l,i,'cloth intersects gauge'))
                            surfaces.append(tree)
                            sleeves={'037y':(1,2,3,4,6,7,8,9),'091':(1,2,4,5),
                                     '091y':(1,2,4,5),'163':(1,2,5,6)}
                            if i in sleeves[code]:
                                side=SLOTS[[5,6]] if p[:,0].mean()>0 else SLOTS[[7,8]]
                                self.assertTrue(np.isin(act,side).all(),(code,l,i,'sleeve on trunk'))
                        # Every separately authored piece is sewn into the
                        # same connected garment; coincident UV splits are fine.
                        connected={0}
                        while True:
                            new={i for i,t in enumerate(surfaces) if i not in connected
                                 and any(t.overlap(surfaces[j]) for j in connected)}
                            if not new: break
                            connected.update(new)
                        self.assertEqual(connected,set(range(len(pkg))),(code,l,'detached piece'))
                        if code=='091':
                            for i,j in ((9,11),(11,13),(9,10),(11,12),(13,14)):
                                self.assertTrue(surfaces[i].overlap(surfaces[j]),(l,i,j))


if __name__=='__main__':
    unittest.main(argv=[__file__],verbosity=2)
