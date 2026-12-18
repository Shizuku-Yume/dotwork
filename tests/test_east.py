"""Geometric acceptance on a headless, synthetic A-frame; no game files."""
from importlib import import_module
from importlib.util import find_spec
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from fabric_bake import PREVIEW

CODES = ("107", "107q", "113")
NAMES = ("Jnt_C_Hip", "Jnt_C_Spine1", "Jnt_C_Spine2", "Jnt_L_Leg1Twist",
         "Jnt_R_Leg1Twist", "Jnt_L_Arm1", "Jnt_L_Arm2", "Jnt_R_Arm1", "Jnt_R_Arm2",
         "Jnt_L_Leg1", "Jnt_L_Leg2", "Jnt_R_Leg1", "Jnt_R_Leg2")
BUDGET = ((12455, 15027), (9692, 11270), (6952, 7513), (3757, 3756), (1739, 1502))


def form(*, arms=True, girth=1.):
    """Bust/waist and separate leg sections; two oblique arm rollers."""
    p, n, f, joint = [], [], [], []
    a = np.linspace(0, 2*np.pi, 48, endpoint=False)
    s, c = np.sin(a), np.cos(a)

    def stack(rows, normals, k):
        start = len(p)
        for row, normal in zip(rows, normals):
            p.extend(row)
            n.extend(normal)
            joint.extend([k]*len(row))
        for r in range(len(rows)-1):
            for i in range(len(a)):
                ia = start+r*len(a)+i
                ib = start+r*len(a)+(i+1) % len(a)
                f.extend(((ia, ib, ia+len(a)), (ib, ib+len(a), ia+len(a))))

    rows, normals = [], []
    for height, width, rear, front in (
        (701, 155, -77, 60), (750, 162, -82, 64), (900, 159, -115, 73),
        (950, 158, -120, 84), (1000, 139, -101, 84), (1050, 108, -61, 80),
        (1100, 88, -54, 87), (1150, 103, -71, 99), (1200, 117, -85, 137),
        (1225, 123, -92, 147), (1300, 150, -92, 86), (1350, 158, -77, 49),
        (1370, 112, -61, 38), (1390, 62, -49, 36), (1440, 40, -41, 30)):
        rows.append(.001*np.c_[width*girth*s, height+0*a, (front+rear)/2+(front-rear)/2*c])
        normals.append(np.c_[s, 0*a, c])
    stack(rows, normals, 0)
    for side in (-1, 1):
        rows, normals = [], []
        for y, w, d in ((.06,.032,.045),(.25,.044,.052),(.48,.054,.060),
                        (.66,.069,.070),(.73,.077,.068),(.81,.077,.069)):
            rows.append(np.c_[side*.079 + w*s, y+0*a, -.009 + d*c])
            normals.append(np.c_[s,0*a,c])
        stack(rows, normals, 3 if side==1 else 4)
        if arms:
            rows, normals = [], []
            for x, r in ((.145,.046),(.20,.046),(.29,.043),(.38,.039),(.46,.035)):
                normal = np.c_[side*.93*s/np.hypot(1,.93), s/np.hypot(1,.93), c]
                rows.append(np.array([side*x,1.45-.93*x,-.019])+r*normal)
                normals.append(normal)
            stack(rows, normals, 5 if side==1 else 7)
    p = np.array(p, 'f')
    j = np.zeros((len(p),4), 'u1')
    j[:,0] = joint
    return dict(p=p, n=np.array(n,'f'), f=np.array(f,'i'), uv=np.zeros((len(p),2),'f'),
                j=j, w=np.tile([1.,0,0,0],(len(p),1)), palette=np.array(NAMES))


class East(unittest.TestCase):
    def test_fifteen_complete_patterns(self):
        body = form()
        for code in CODES:
            materials = set()
            for level, (max_p, max_f) in enumerate(BUDGET):
                with self.subTest(code=code, level=level):
                    pieces = import_module("look_"+code).build(body, level)
                    vertices = triangles = 0
                    for mesh, fabric, color, mode in pieces:
                        p,n,uv,f = (mesh[k] for k in ("p","n","uv","f"))
                        self.assertIn(fabric, PREVIEW)
                        self.assertRegex(color, r'^[0-9a-fA-F]{6}$')
                        self.assertIn(mode, ('fit','dress','train','skirt',
                                             'trouser_L','trouser_R',*NAMES))
                        materials.add((fabric,color))
                        self.assertEqual(n.shape, p.shape)
                        self.assertEqual(uv.shape, (len(p),2))
                        self.assertEqual(f.shape[1],3)
                        self.assertTrue(np.issubdtype(f.dtype, np.integer))
                        np.testing.assert_array_equal(np.unique(f), np.arange(len(p)))
                        self.assertTrue(all(np.isfinite(a).all() for a in (p,n,uv)))
                        self.assertTrue(((0<=uv) & (uv<=1)).all())
                        np.testing.assert_allclose(np.linalg.norm(n,axis=1),1,atol=1e-5)
                        a,b,c = p[f].transpose(1,0,2)
                        self.assertGreater(np.linalg.norm(np.cross(b-a,c-a),axis=1).min(),1e-10)
                        outer, inner = np.split(p,2)
                        self.assertTrue((np.linalg.norm(outer-inner,axis=1)>.0004).all())
                        edges = np.sort(f[:,(0,1,1,2,2,0)].reshape(-1,2),axis=1)
                        self.assertTrue((np.unique(edges, axis=0,return_counts=True)[1]==2).all())
                        vertices += len(p)
                        triangles += len(f)
                    self.assertLessEqual(vertices,max_p)
                    self.assertLessEqual(triangles,max_f)
                    self.assertLessEqual(len(materials),8)
                    self.assertTrue(any(fab not in ('chiffon','organza','lace','hosiery')
                                        for _,fab,_,_ in pieces))
                    self.assertTrue(any(mode in ('train','dress','skirt',
                                                 'trouser_L','trouser_R') and
                                        len(mesh['p'])<=1024 for mesh,_,_,mode in pieces))
                    all_y = np.concatenate([m['p'][:,1] for m, *_ in pieces])
                    self.assertGreater(all_y.max(),1.31)
                    self.assertLess(all_y.min(),.84)
                    print(f'{code} L{level}: {vertices}v {triangles}t')

    def test_cut_lines_not_just_material_swaps(self):
        red, white, blue = [import_module('look_'+code).build(form(),0) for code in CODES]
        def xyz(piece):
            return piece[0]['p']
        # Three separate hems and an asymmetric sleeve opening; red's
        # bow has two wings on opposite sides of the rear centre.
        hems = sorted(xyz(red[i])[:,1].min() for i in (0,3,4))
        self.assertTrue((np.diff(hems)>.045).all())
        self.assertGreater(xyz(red[5])[:,1].max()-xyz(red[6])[:,1].max(),.03)
        self.assertLess(xyz(red[8])[:,0].max(),0)
        self.assertGreater(xyz(red[9])[:,0].min(),0)
        # Long white panels reach past the separate red underrobe. Both
        # ends of the blade knot fall on the SAME hip, to different heights.
        for side in (1,3):
            self.assertLess(xyz(white[side])[:,1].min(),xyz(white[0])[:,1].min()-.15)
        for blade in white[-2:]:
            self.assertLess(xyz(blade)[:,0].max(),0)
        self.assertGreater(xyz(white[-1])[:,1].min()-xyz(white[-2])[:,1].min(),.10)
        # Above the bust only one shoulder is covered by the peacock sash.
        scarf = xyz(blue[1])
        self.assertTrue((scarf[scarf[:,1]>1.34,0]>0).all())
        # The two free edges of the left lantern are open on the lateral
        # knee but almost meet again at its gathered hem.
        edges = []
        for piece,last in zip(blue[4:6],(True,False)):
            mesh = piece[0]
            face,lining = np.split(mesh['p'],2)
            u = mesh['uv'][:len(face),0]
            edges.append(((face+lining)/2)[u==(u.max() if last else u.min())][::-1])
        a,b = edges
        def slit(height):
            return np.interp(height,a[:,1],a[:,2])-np.interp(height,b[:,1],b[:,2])
        self.assertGreater(slit(.55),.10)
        self.assertLess(slit(.293),.02)

    @unittest.skipUnless(find_spec('bpy'), 'run inside Blender for bound-surface checks')
    def test_blender_export_clearance_and_binding(self):
        from blender_outfit import export
        from mathutils.bvhtree import BVHTree
        import bpy

        def tree(p,f):
            return BVHTree.FromPolygons(p.tolist(),f.tolist(),all_triangles=True)
        body = form()
        stand = tree(body['p'],body['f'])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            np.savez(path/'body.npz', **body, names=NAMES, slots=np.arange(len(NAMES)))
            for code in CODES:
                export(path,code)
                for level in range(5):
                    with np.load(path/f'{level}.npz') as data:
                        used = set()
                        for i in range(len(data['materials'])):
                            p,f,j,w = (data[f'{i}_{a}'] for a in ('p','f','j','w'))
                            self.assertFalse(tree(p,f).overlap(stand), (code,level,i))
                            self.assertTrue(np.isfinite(p).all())
                            self.assertTrue(np.isfinite(w).all() and (w>=0).all())
                            self.assertEqual(w.shape,(len(p),4))
                            self.assertEqual(j.shape,w.shape)
                            self.assertTrue(((j>=0) & (j<len(NAMES))).all())
                            np.testing.assert_allclose(w.sum(1),1,atol=2e-6)
                            used.update(np.unique(j[w>0]))
                            a,b,c = p[f].transpose(1,0,2)
                            self.assertGreater(np.linalg.norm(np.cross(b-a,c-a),axis=1).min(),1e-10)
                            native = bpy.data.meshes.new('Lined fabric')
                            try:
                                native.from_pydata(p.tolist(),[],f.tolist())
                                self.assertFalse(native.validate())
                            finally:
                                bpy.data.meshes.remove(native)
                        self.assertTrue({3,4} <= used, 'no leg-following cloth')
                        if code == '113':
                            legs = {NAMES.index(n) for n in
                                    ('Jnt_L_Leg1','Jnt_L_Leg2','Jnt_R_Leg1','Jnt_R_Leg2')}
                            self.assertTrue(legs <= used, 'trouser leg chain missing')
                        if code in ('107','107q'):
                            self.assertTrue({5,6,7,8} <= used, 'unarticulated sleeve')

    def test_tailoring_uses_trunk_not_arm_girth(self):
        for code in CODES:
            build = import_module("look_"+code).build
            regular, sleeveless, wide = (build(b,2) for b in
                                         (form(), form(arms=False), form(girth=1.13)))
            for a,b in zip(regular,sleeveless):
                np.testing.assert_array_equal(a[0]['p'],b[0]['p'])
            self.assertTrue(any(np.ptp(b[0]['p'][:,0])-np.ptp(a[0]['p'][:,0])>.015
                                for a,b in zip(regular,wide)))


if __name__ == '__main__':
    unittest.main(argv=[__file__],verbosity=2)
