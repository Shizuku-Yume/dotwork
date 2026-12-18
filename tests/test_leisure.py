"""Four independent patterns through the Blender fitting/export entry point; synthetic dress form."""
from importlib import import_module, util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


TOOLS = Path(__file__).resolve().parents[1]/'tools'
sys.path.insert(0, str(TOOLS))
CODES = ('027', '027y', '036y', '044y')
LIMITS = ((12455,15027),(9692,11270),(6952,7513),(3757,3756),(1739,1502))


def dress_form():
    # A workshop form and two downward sleeve rolls, with no character assets.
    stations = np.array([[.52,.139,-.065,.061],[.75,.162,-.082,.064],
                         [.9,.159,-.115,.073],[.95,.158,-.120,.084],
                         [1.,.139,-.101,.084],[1.05,.108,-.061,.080],
                         [1.10,.088,-.054,.087],[1.15,.103,-.071,.099],
                         [1.20,.117,-.085,.137],[1.225,.123,-.092,.147],
                         [1.30,.15,-.092,.086],[1.35,.158,-.077,.049],
                         [1.385,.06,-.055,.047]])
    theta=np.linspace(0,2*np.pi,48,endpoint=False)
    c,s=np.cos(theta),np.sin(theta)
    surfaces=[np.stack([np.column_stack((rx*s,np.full_like(s,y),
                                         .5*((front+back)+(front-back)*c)))
                        for y,rx,back,front in stations])]
    for hand in (-1,1):
        surfaces.append(np.stack([np.column_stack((hand*(x+.681*r*c),
                                1.45-.93*x+.732*r*c,-.019+r*s))
                                  for x,r in ((.145,.045),(.23,.046),(.33,.041),(.48,.035))]))
    points=[]; normals=[]; faces=[]
    for grid in surfaces:
        rows,cols,_=grid.shape
        ix=np.arange(rows*cols).reshape(rows,cols)+sum(len(p) for p in points)
        a,b=ix[:-1],np.roll(ix[:-1],-1,axis=1)
        faces.append(np.stack((a,b,a+cols,b,b+cols,a+cols),-1).reshape(-1,3))
        points.append(grid.reshape(-1,3))
        direction=grid-grid.mean(axis=1,keepdims=True)
        normals.append((direction/np.linalg.norm(direction,axis=2,keepdims=True)).reshape(-1,3))
    p=np.vstack(points).astype('f')
    names=np.array(['Jnt_C_Hip','Jnt_C_Spine1','Jnt_C_Spine2',
                    'Jnt_L_Leg1Twist','Jnt_R_Leg1Twist',
                    'Jnt_L_Arm1','Jnt_L_Arm2','Jnt_R_Arm1','Jnt_R_Arm2'])
    return dict(p=p,f=np.vstack(faces).astype('i'),n=np.vstack(normals).astype('f'),
                uv=np.zeros((len(p),2),'f'), j=np.zeros((len(p),4),'u1'),
                w=np.tile([1.,0,0,0],(len(p),1)),palette=names,names=names,
                slots=np.arange(len(names)))


@unittest.skipUnless(util.find_spec('bpy'), 'requires Blender Python')
class LeisurePatterns(unittest.TestCase):
    def test_five_bound_exports_per_design(self):
        from blender_outfit import export
        from fabric_bake import PREVIEW
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)
            body = dress_form()
            np.savez(work/'body.npz', **body)
            rings = body['p'][:13*48].reshape(13,48,3)
            for code in CODES:
                export(work,code)
                totals=[]; pairs=set()
                for level,(max_v,max_f) in enumerate(LIMITS):
                    with self.subTest(code=code,level=level), np.load(work/f'{level}.npz') as out:
                        verts=faces=0
                        for k,(fabric,color) in enumerate(out['materials']):
                            pairs.add((fabric,color))
                            self.assertIn(fabric,PREVIEW)
                            self.assertRegex(color,r'^[0-9A-Fa-f]{6}$')
                            p,n,uv,f,j,w=(out[f'{k}_{v}'] for v in ('p','n','uv','f','j','w'))
                            verts+=len(p); faces+=len(f)
                            self.assertEqual(p.shape,n.shape)
                            self.assertEqual(uv.shape,(len(p),2))
                            self.assertTrue(np.isfinite(p).all())
                            np.testing.assert_allclose(np.linalg.norm(n,axis=1),1,atol=2e-6)
                            self.assertTrue(((uv>=0)&(uv<=1)).all())
                            self.assertTrue(f.min()>=0 and f.max()<len(p))
                            tri=p[f]
                            area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
                            self.assertGreater(area.min(),1e-10)
                            # Test chords as well as vertices, on both the trunk
                            # and the sloped sleeve rolls: a coarse LOD can cut
                            # across a convex surface even with all corners clear.
                            sample = np.vstack((p, tri.mean(axis=1),
                                                (tri[:,0]+tri[:,1])/2,
                                                (tri[:,1]+tri[:,2])/2,
                                                (tri[:,2]+tri[:,0])/2))
                            x,y,z = sample.T
                            levels = rings[:,0,1]
                            rx = np.interp(y, levels, rings[:,:,0].max(axis=1))
                            rear = np.interp(y, levels, rings[:,:,2].min(axis=1))
                            front = np.interp(y, levels, rings[:,:,2].max(axis=1))
                            rz = (front-rear)/2
                            trunk = (y >= levels.min()) & (y <= levels.max())
                            radial = np.hypot(x/rx, (z-rear-rz)/rz)
                            self.assertTrue((radial[trunk] > 1).all())
                            along = (abs(x)-.93*(y-1.45))/(1+.93**2)
                            sleeve = (along > .145) & (along < .48)
                            distance = np.hypot((y-1.45+.93*abs(x))/np.hypot(1,.93), z+.019)
                            radius = np.interp(along, [.145,.23,.33,.48], [.045,.046,.041,.035])
                            self.assertTrue((distance[sleeve] > radius[sleeve]).all())
                            self.assertTrue(((w>=0)&(j>=0)&(j<9)).all())
                            np.testing.assert_allclose(w.sum(axis=1),1,atol=2e-6)
                            # Opposed edges and actual lining depth after BVH fitting.
                            edges=np.vstack([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]])
                            unique,count=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
                            self.assertTrue((count==2).all())
                            self.assertEqual(len(np.unique(edges,axis=0)),2*len(unique))
                            mid=len(p)//2
                            depth=np.linalg.norm(p[:mid]-p[mid:],axis=1)
                            self.assertGreater(depth.min(),.001)
                            self.assertLess(depth.max(),.004)
                            if k==0:
                                self.assertGreater(w[(j==3)|(j==4)].sum(),0)
                            if k>=len(out['materials'])-2:
                                # Separate left/right sleeve pieces should actually
                                # follow their arm, including the close-fitted cuff.
                                which=(5,6) if p[:,0].mean()>0 else (7,8)
                                np.testing.assert_allclose((w*np.isin(j,which)).sum(axis=1),1,atol=2e-6)
                        self.assertLessEqual(verts,max_v); self.assertLessEqual(faces,max_f)
                        totals.append(f'{verts}/{faces}')
                self.assertLessEqual(len(pairs),8)
                print(f'{code} vertices/triangles: '+', '.join(totals), flush=True)

    def test_distinct_hems_and_cut_lines(self):
        body=dress_form()
        sweaters,bolero,slip,apron=[import_module('look_'+code).build(body,0) for code in CODES]
        def hem(piece,front):
            p=piece[0]['p']
            return p[p[:,2]>.09 if front else p[:,2]<-.09,1].min()
        self.assertGreater(hem(sweaters[0],True)-hem(sweaters[0],False),.09)
        self.assertLess(bolero[0][0]['p'][:,1].min(),.63)
        self.assertGreater(bolero[1][0]['p'][:,1].min(),1.05)
        self.assertTrue(all(piece[0]['p'][:,1].max()>1.34 for piece in slip[1:3]))
        self.assertEqual(apron[1][1],'satin')
        self.assertGreater(apron[2][0]['p'][:,0].mean(),.13)


if __name__=='__main__':
    unittest.main(argv=[__file__],verbosity=2)
