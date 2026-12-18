"""Run with plain Python; Blender additionally exercises actual fifteen-file export."""
import importlib
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from fabric_bake import PREVIEW

CODES = ('034','034y','031y')
CAP = ((12455,15027),(9692,11270),(6952,7513),(3757,3756),(1739,1502))
H = np.array((.055,.27,.52,.70,.75,.90,.95,1.,1.05,1.10,1.15,1.20,1.225,1.30,1.35,1.39))
SECTION = np.array(((.082,-.046,.050),(.101,-.061,.060),(.122,-.068,.061),(.150,-.077,.064),
                    (.162,-.082,.064),(.159,-.115,.073),(.158,-.120,.084),(.139,-.101,.084),
                    (.108,-.061,.080),(.088,-.054,.087),(.103,-.071,.099),(.117,-.085,.137),
                    (.123,-.092,.147),(.150,-.092,.086),(.158,-.077,.049),(.080,-.044,.039)))
NAMES = ('Jnt_C_Hip','Jnt_C_Spine1','Jnt_C_Spine2','Jnt_L_Leg1Twist','Jnt_R_Leg1Twist',
         'Jnt_L_Arm1','Jnt_L_Arm2','Jnt_R_Arm1','Jnt_R_Arm2')


def fixture(arms=True, scale=1):
    """An elliptical cutting buck plus two inclined sizing mandrels; no assets."""
    a = np.linspace(0,2*np.pi,48,endpoint=False)[None]
    rx,b,f = SECTION.T[:, :, None]*scale
    rings = np.stack(np.broadcast_arrays(rx*np.sin(a),H[:,None],(f+b)/2+(f-b)/2*np.cos(a)),axis=-1)
    grids = [rings]
    norms = [np.stack(np.broadcast_arrays(np.sin(a)/rx,np.zeros_like(rx),2*np.cos(a)/(f-b)),-1)]
    if arms:
        for side in (-1,1):
            station = np.array((.143,.175,.245,.311,.38,.429,.473))[:,None]
            rad = np.array((.040,.046,.041,.038,.036,.035,.018))[:,None]
            # Mandrel is built independently of the glove coordinate function.
            d = np.hypot(1,.93)
            normal = np.stack(np.broadcast_arrays(side*.93*np.sin(a)/d,np.sin(a)/d,np.cos(a)),-1)
            ctr = np.stack((side*station,1.45-.93*station,np.full_like(station,-.019)),-1)
            grids.append(ctr+rad[...,None]*normal)
            norms.append(np.broadcast_to(normal,grids[-1].shape))
    points, normals, faces = [],[],[]
    for grid,n in zip(grids,norms):
        nr,nc = grid.shape[:2]
        idx = np.arange(nr*nc).reshape(nr,nc)+sum(map(len,points))
        i,j = idx[:-1],np.roll(idx[:-1],-1,axis=1)
        faces.append(np.stack((i,j,j+nc,i,j+nc,i+nc),axis=-1).reshape(-1,3))
        points.append(grid.reshape(-1,3))
        normals.append(n.reshape(-1,3))
        # Flat ends on the mechanical mandrels. Without end caps a closest
        # side-wall projection would incorrectly widen cloth beyond the wrist.
        for ring,sign in ((grid[0],-1),(grid[-1],1)):
            centre = ring.mean(axis=0)
            tip = sum(map(len,points))
            tangent = grid[-1].mean(axis=0)-grid[0].mean(axis=0)
            axis = tangent/np.linalg.norm(tangent)
            # Duplicate rim vertices for flat cap normals; fitter welds the
            # geometric section by coordinates rather than by palette index.
            points.append(np.vstack((centre,ring)))
            normals.append(np.tile(sign*axis,(nc+1,1)))
            rim = tip+1+np.arange(nc)
            faces.append(np.column_stack((np.full(nc,tip),rim,np.roll(rim,-1))))
    p = np.vstack(points).astype('f')
    n = np.vstack(normals)
    n /= np.linalg.norm(n,axis=1)[:,None]
    w = np.zeros((len(p),4),'f')
    w[:,0] = 1
    return dict(p=p,n=n.astype('f'),uv=np.zeros((len(p),2),'f'),f=np.vstack(faces).astype('i'),
                w=w,j=np.zeros(w.shape,'u1'),palette=np.array(NAMES))


def pieces(code, level, body):
    return importlib.import_module('look_'+code).build(body,level)


def check_mesh(case, m):
    p,n,uv,f = (m[k] for k in ('p','n','uv','f'))
    case.assertEqual(n.shape,p.shape)
    case.assertEqual(uv.shape,(len(p),2))
    case.assertEqual(f.shape[1],3)
    case.assertTrue(np.isfinite(p).all() and np.isfinite(uv).all())
    np.testing.assert_allclose(np.linalg.norm(n,axis=1),1,atol=2e-4)
    case.assertTrue((uv>=0).all() and (uv<=1).all())
    case.assertTrue(f.dtype.kind in 'iu' and f.min()>=0 and f.max()<len(p))
    a,b,c = p[f].transpose(1,0,2)
    case.assertGreater(np.linalg.norm(np.cross(b-a,c-a),axis=1).min(),1e-10)
    a,b,c = uv[f].transpose(1,0,2)
    ab,ac = b-a,c-a
    case.assertGreater(abs(ab[:,0]*ac[:,1]-ab[:,1]*ac[:,0]).min(),1e-9)


def mid(mesh):
    p = mesh['p']
    return (p[:len(p)//2]+p[len(p)//2:])/2


def arm_radius(p):
    return np.hypot((p[:,1]-1.45+.93*abs(p[:,0]))/np.hypot(1,.93),p[:,2]+.019)


def clearance(mesh):
    # Signed radial clearance to the synthetic torso, including samples
    # between mesh vertices; low-poly chords can cut a buck despite clear vertices.
    p,f = mesh['p'], mesh['f']
    tri = p[f]
    q = np.vstack((p,tri.mean(axis=1),((tri+np.roll(tri,1,axis=1))*.5).reshape(-1,3)))
    x,y,z = q.T
    rx,b,h = (np.interp(y,H,v) for v in SECTION.T)
    dz = z-(b+h)*.5
    gap = np.hypot(x,dz)*(1-1/np.maximum(1e-8,np.hypot(x/rx,dz/((h-b)*.5))))
    use = (y>.745)&(y<1.285)
    if use.any():
        return float(gap[use].min())
    return np.inf


def arm_gap(mesh):
    tri = mesh['p'][mesh['f']]
    q = np.vstack((mesh['p'],tri.mean(axis=1),((tri+np.roll(tri,1,axis=1))*.5).reshape(-1,3)))
    x,y,_ = q.T
    axis = (abs(x)+.93*(1.45-y))/(1+.93**2)
    mask = (axis>.145)&(axis<.429)
    r = np.interp(axis,(.143,.175,.245,.311,.38,.429),(.040,.046,.041,.038,.036,.035))
    return float(np.min(arm_radius(q)[mask]-r[mask])) if mask.any() else np.inf


def sag_report():
    # This utility imports the project solver, not a game model or skeleton.
    from drape_probe import _sag
    for code,i in (('034',1),('034y',1),('031y',4)):
        mesh = pieces(code,4,fixture())[i][0]
        skin = mid(mesh).astype(float)
        f = mesh['f']
        outer = f[(f<len(skin)).all(axis=1)]
        pin = mesh['uv'][:len(skin),1]<.022
        failures = []
        result = _sag(skin,outer,pin,failures)
        if failures or result['anchor_error_mm'] or result['displacement_mm']<=0:
            raise AssertionError((code,result,failures))
        print(code,'LOD4 pinned static displacement:',result)


class Silk(unittest.TestCase):
    def test_all_five_levels(self):
        buck = fixture()
        for code in CODES:
            keys = set()
            for level,(maxv,maxt) in enumerate(CAP):
                with self.subTest(code=code,level=level):
                    pkg = pieces(code,level,buck)
                    v,t = 0,0
                    for m,fabric,color,mode in pkg:
                        self.assertIn(fabric,PREVIEW)
                        self.assertRegex(color,r'^[0-9a-fA-F]{6}$')
                        keys.add((fabric,color))
                        self.assertIn(mode,('fit','dress','train','skirt'))
                        check_mesh(self,m)
                        v += len(m['p'])
                        t += len(m['f'])
                    self.assertLessEqual(v,maxv)
                    self.assertLessEqual(t,maxt)
                    self.assertTrue(any(k not in ('organza','chiffon','lace','hosiery') for k,_ in keys))
                    # All three have a genuine open fabric chart with an index-closed lining.
                    drape = pkg[0 if code=='034' else (1 if code=='034y' else 4)][0]
                    thick = np.linalg.norm(drape['p'][:len(mid(drape))]-drape['p'][len(mid(drape)):],axis=1)
                    self.assertTrue(np.all((thick>.001)&(thick<.005)))
                    print(f'{code} L{level}: {v}v/{t}t')
            self.assertLessEqual(len(keys),8)

    def test_shaping_and_attachment(self):
        buck = fixture()
        for level in range(5):
            gown,cowl,stole = [v[0] for v in pieces('034',level,buck)]
            from look_034 import _SIZES
            c,r,cc,cr,sc,sr = _SIZES[level]
            cloth = mid(gown).reshape(r,c,3)
            slit = np.linalg.norm(cloth[-1,-1]-cloth[-1,0])
            self.assertGreater(slit,.12)
            self.assertLess(np.linalg.norm(cloth[0,-1]-cloth[0,0]),.045)
            self.assertGreater(min(cloth[-1,-1,0],cloth[-1,0,0]),.10)
            lip = mid(cowl).reshape(cr,cc,3)
            self.assertGreater(lip[0,0,1]-lip[0,cc//2,1],.050)
            wrap = mid(stole).reshape(sr,sc,3)
            self.assertGreater(wrap[-1,sc//2,1]-wrap[-1,0,1],.05)
            fish = pieces('034y',level,buck)
            fan = mid(fish[1][0])
            dress = mid(fish[0][0])
            self.assertLess(fan[:,2].min(),dress[:,2].min()-.085)
            self.assertLess(fan[:,1].min(),.095)
            np.testing.assert_allclose(arm_radius(mid(fish[2][0])).max(),.053,atol=.002)
            for base in (2,8):
                self.assertEqual(len(fish[base+1:base+6]),5)
                self.assertTrue(all(abs(v[0]['p'][:,0]).max()>.48 for v in fish[base+1:base+6]))
            vest = pieces('031y',level,buck)
            self.assertEqual([x[3] for x in vest].count('train'),2)
            from look_031y import _CUT
            c,r,sr,*_ = _CUT[level]
            for i in (1,6):
                front = mid(vest[i][0]).reshape(r,c,3)
                back = mid(vest[i+1][0]).reshape(r,c,3)
                yoke = mid(vest[i+2][0]).reshape(sr,c,3)
                np.testing.assert_allclose(front[-1],yoke[0],atol=2e-6)
                np.testing.assert_allclose(back[-1],yoke[-1],atol=2e-6)
                self.assertGreater(front[...,1].min()-mid(vest[i+3][0])[:,1].min(),.34)
                radius = arm_radius(mid(vest[i+4][0]))
                self.assertTrue(np.all((radius>.046)&(radius<.057)))
            self.assertGreater(abs(mid(vest[4][0])[:,1].min()-mid(vest[9][0])[:,1].min()),.05)

    def test_fit_measurements_ignore_arms_not_torso(self):
        for code in CODES:
            whole = pieces(code,4,fixture())[0][0]['p']
            central = pieces(code,4,fixture(False))[0][0]['p']
            np.testing.assert_allclose(whole,central,atol=1e-6)
            grown = pieces(code,4,fixture(scale=1.08))[0][0]['p']
            self.assertGreater(np.ptp(grown[:,0])-np.ptp(whole[:,0]),.012)
            with self.assertRaises(ValueError):
                empty = fixture()
                empty['f'] = empty['f'][:0]
                pieces(code,4,empty)

    @unittest.skipUnless(importlib.util.find_spec('bpy'), 'requires background Blender')
    def test_native_export_and_readback(self):
        from blender_outfit import export
        buck = fixture()
        for code in CODES:
            with TemporaryDirectory() as td:
                path = Path(td)
                np.savez(path/'body.npz',**buck,names=NAMES,slots=np.arange(len(NAMES)))
                export(path,code)
                for level in range(5):
                    pkg = pieces(code,level,buck)
                    with np.load(path/f'{level}.npz',allow_pickle=False) as result:
                        self.assertEqual(result['materials'].tolist(),[list(v[1:3]) for v in pkg])
                        gaps=[]
                        arm=[]
                        for i,(_,_,_,binding) in enumerate(pkg):
                            m = {k:result[f'{i}_{k}'] for k in ('p','n','uv','f','j','w')}
                            check_mesh(self,m)
                            arm.append(arm_gap(m))
                            p,j,w = m['p'],m['j'],m['w']
                            self.assertTrue((j<len(NAMES)).all() and (w>=0).all())
                            np.testing.assert_allclose(w.sum(axis=1),1,atol=2e-6)
                            if binding=='fit' and ((code=='034y' and i>=2) or (code=='031y' and i in (5,10))):
                                active = j[w>0]
                                self.assertTrue(np.all(np.isin(active,(5,6) if p[:,0].mean()>0 else (7,8))))
                            else:
                                gaps.append(clearance(m))
                            if binding in ('dress','skirt','train'):
                                self.assertTrue(np.isin(j[(w>.08)&(p[:,1,None]<.72)],(3,4)).any())
                        gap = min(gaps)
                        print(f'{code} L{level} fitted central clearance {1000*gap:.2f} mm')
                        self.assertGreater(gap,.0002,(code,level,gap))
                        print(f'{code} L{level} fitted arm clearance {min(arm)*1000:.2f} mm')
                        self.assertGreater(min(arm),.0002,(code,level,arm))


if __name__ == '__main__':
    if '--drape' in sys.argv:
        sag_report()
    else:
        unittest.main(argv=[sys.argv[0]],verbosity=2)
