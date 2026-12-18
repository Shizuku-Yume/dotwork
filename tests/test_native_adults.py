"""blender -b --factory-startup --python-exit-code 1 --python tests/test_native_adults.py"""
from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from fabric_bake import PREVIEW

# Circular sections of a synthetic dress form, measurements in metres.
FORM = np.array([
    (.47,.121,-.064,.056), (.75,.162,-.082,.064), (.90,.159,-.115,.073),
    (.95,.158,-.120,.084), (1.,.139,-.101,.084), (1.05,.108,-.061,.080),
    (1.10,.088,-.054,.087), (1.15,.103,-.071,.099), (1.20,.117,-.085,.137),
    (1.225,.123,-.092,.147), (1.30,.150,-.092,.086), (1.35,.158,-.077,.049)])
LIMITS = [(12455,15027), (9692,11270), (6952,7513), (3757,3756), (1739,1502)]


def mannequin():
    a = np.linspace(0, 2*np.pi, 64, endpoint=False)
    vertices, normals, faces = [], [], []

    def sweep(rings, guides):
        start = sum(map(len, vertices))
        vertices.extend(rings)
        normals.extend(guides)
        for i in range(len(rings)-1):
            j = np.arange(len(a))
            u, v = start+i*len(a)+j, start+i*len(a)+(j+1) % len(a)
            faces.extend(np.vstack([np.stack((u,v,u+len(a)), -1),
                                    np.stack((v,v+len(a),u+len(a)), -1)]))

    rings, guides = [], []
    for y, x, back, front in FORM:
        rings.append(np.stack((x*np.sin(a), np.full_like(a,y),
                               (front+back)/2+(front-back)/2*np.cos(a)), -1))
        guides.append(np.stack((np.sin(a)/x, np.zeros_like(a), 2*np.cos(a)/(front-back)), -1))
    sweep(rings, guides)
    for side in (-1,1):
        normal = np.stack((side*.93*np.cos(a)/np.hypot(1,.93),
                           np.cos(a)/np.hypot(1,.93), np.sin(a)), -1)
        rings = [np.array([side*x, 1.45-.93*x, -.019])+r*normal
                 for x,r in ((.165,.046),(.24,.044),(.31,.039),(.43,.035))]
        sweep(rings, [normal]*len(rings))
    p, n = np.concatenate(vertices), np.concatenate(normals)
    names = ["Jnt_C_Hip", "Jnt_C_Spine1", "Jnt_C_Spine2",
             "Jnt_L_Leg1Twist", "Jnt_R_Leg1Twist",
             "Jnt_L_Arm1", "Jnt_L_Arm2", "Jnt_R_Arm1", "Jnt_R_Arm2"]
    return dict(p=p, n=n/np.linalg.norm(n,axis=1)[:,None], f=np.asarray(faces),
                uv=np.zeros((len(p),2)), j=np.zeros((len(p),4), "u1"),
                w=np.tile([1.,0,0,0],(len(p),1)), palette=np.array(names),
                names=np.array(names), slots=np.arange(len(names)))


@unittest.skipUnless(find_spec("bpy"), "requires Blender")
class NativeGowns(unittest.TestCase):
    def test_five_bound_exports(self):
        from blender_outfit import export

        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            np.savez(work/"body.npz", **mannequin())
            for code in ("033","036","044"):
                export(work, code)
                counts, materials = [], set()
                for lod, (maxp, maxf) in enumerate(LIMITS):
                    with self.subTest(code=code, lod=lod), np.load(work/f"{lod}.npz") as data:
                        nv = nf = 0
                        free_panel = False
                        bound = []
                        for k,(fabric, dye) in enumerate(data["materials"]):
                            materials.add((fabric,dye))
                            self.assertIn(fabric, PREVIEW)
                            self.assertRegex(str(dye), "^[0-9A-Fa-f]{6}$")
                            p,n,uv,f,j,w = [data[f"{k}_{key}"] for key in ("p","n","uv","f","j","w")]
                            bound.append(p)
                            nv += len(p)
                            nf += len(f)
                            self.assertGreaterEqual(f.min(), 0)
                            self.assertLess(f.max(), len(p))
                            self.assertTrue(np.isfinite(p).all())
                            self.assertTrue(np.all((uv>=0) & (uv<=1)))
                            self.assertEqual(uv.shape, (len(p),2))
                            np.testing.assert_allclose(np.linalg.norm(n,axis=1), 1, atol=2e-5)
                            np.testing.assert_allclose(w.sum(axis=1), 1, atol=2e-6)
                            self.assertTrue((w>=0).all())
                            self.assertLess(j.max(), 9)
                            half = len(p)//2
                            # The packer extracts paired outer/lining grids for
                            # its pinned sag check. Verify an actual free skirt/tail.
                            free_panel |= (3<=half<=512 and len(f)==4*(half-1)
                                           and p[:,1].min()<.74
                                           and np.linalg.norm(p[:half]-p[half:],axis=1).max()<.006)
                            tex = uv[f]
                            u1,u2 = tex[:,1]-tex[:,0], tex[:,2]-tex[:,0]
                            self.assertGreater(np.abs(u1[:,0]*u2[:,1]-u1[:,1]*u2[:,0]).min(), 1e-10)
                            tri = p[f]
                            area = np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
                            self.assertGreater(area.min(), 1.e-10)
                            # A wide coarse triangle can pierce the form even
                            # if all three corners passed the rest fitting step.
                            points = np.vstack((p,tri.mean(axis=1),
                                                (tri[:,0]+tri[:,1])*.5,
                                                (tri[:,1]+tri[:,2])*.5,
                                                (tri[:,2]+tri[:,0])*.5))
                            x,y,z = points.T
                            rx,back,front = [np.interp(y, FORM[:,0], a) for a in FORM.T[1:]]
                            radius = np.hypot(x/rx, (2*z-back-front)/(front-back))
                            self.assertGreaterEqual(radius.min(), 1., f"{code} L{lod} piece {k}")
                            axis = (abs(x)-.93*(y-1.45))/(1+.93**2)
                            on = (axis>.167) & (axis<.429)
                            if on.any():
                                arm = np.interp(axis[on], [.165,.24,.31,.43], [.046,.044,.039,.035])
                                gap = np.hypot((y-1.45+.93*abs(x))/np.hypot(1,.93),z+.019)[on]-arm
                                self.assertGreaterEqual(gap.min(), 0., f"{code} L{lod} arm {k}")
                        self.assertTrue(free_panel)
                        self.assertTrue(any(m not in {"lace","chiffon","organza","hosiery"}
                                            for m,c in data["materials"]))
                        if code == "033":
                            low = np.vstack(bound)
                            self.assertLess(low[low[:,1]<.61,2].max(), -.12)
                            self.assertLess(np.min(low[:,2]), -.28)
                        elif code == "036":
                            skirt = bound[-1]
                            belly = np.abs(skirt[:,1]-.83)<.035
                            self.assertGreater(np.ptp(skirt[belly,0]), np.ptp(skirt[skirt[:,1]<.73,0])+.05)
                        else:
                            top = bound[0]
                            centre = (abs(top[:,0])<.02) & (top[:,2]>.04)
                            self.assertGreater(top[:,1].max()-top[centre,1].max(), .045)
                            self.assertLess(bound[-2][:,0].max(), 0.)
                            self.assertGreater(bound[-1][:,0].min(), 0.)
                        counts.append((nv,nf))
                        self.assertLessEqual(nv, maxp)
                        self.assertLessEqual(nf, maxf)
                self.assertLessEqual(len(materials),8)
                print(code, "vertices/triangles L0..4", counts, "fabric/dye", len(materials))


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]])
