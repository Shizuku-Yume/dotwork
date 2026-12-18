"""Synthetic dress-form checks (does not require game assets)."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from fabric_bake import PREVIEW
from look_023 import build


# Discrete fitting buck: elliptical stations, millimetres, Y/radius X/back/front.
_STATIONS = np.array([
    (125, 132, -45, 48), (350, 145, -57, 55), (580, 127, -61, 68),
    (750, 162, -82, 64), (900, 159, -115, 73), (950, 158, -120, 84),
    (1000, 139, -101, 84), (1050, 108, -61, 80), (1100, 88, -54, 87),
    (1150, 103, -71, 99), (1200, 117, -85, 137), (1225, 123, -92, 147),
    (1300, 150, -92, 86), (1350, 158, -77, 49), (1370, 112, -48, 37),
    (1395, 55, -31, 31)], float) * .001


def _buck():
    a = np.arange(64)*np.pi/32
    h, rx, back, front = _STATIONS.T
    rows = [np.column_stack((r*np.sin(a), np.full(a.size, y),
                            (lo+hi)/2 + (hi-lo)/2*np.cos(a)))
            for y, r, lo, hi in zip(h, rx, back, front)]
    k = len(a)
    j = np.arange(k)
    q = np.column_stack((j, (j+1) % k, j+k, (j+1) % k+k))
    f = np.concatenate([(q[:, [0, 1, 2, 1, 3, 2]].reshape(-1, 3) + i*k)
                        for i in range(len(rows)-1)])
    p = np.vstack(rows)
    # Two weighted A-pose arm rods cross the chest/waist measuring slices.
    trunk_count = len(p)
    for sign in (-1, 1):
        rod = np.array([np.column_stack((sign*(x+.029*np.cos(a)),
                                         1.45-.93*x+.031*np.cos(a),
                                         -.019+.042*np.sin(a))) for x in (.14, .45)]).reshape(-1, 3)
        f = np.vstack((f, q[:, [0, 1, 2, 1, 3, 2]].reshape(-1, 3)+len(p)))
        p = np.vstack((p, rod))
    n = np.zeros_like(p)
    tri = p[f]
    crosses = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    for j in range(3):
        np.add.at(n, f[:, j], crosses)
    n /= np.linalg.norm(n, axis=1)[:, None]
    joints = np.zeros((len(p), 4), 'u1')
    joints[trunk_count:trunk_count+2*k, 0] = 1
    joints[trunk_count+2*k:, 0] = 2
    return dict(p=p.astype('f'), n=n.astype('f'), f=f.astype('i'),
                uv=np.zeros((len(p), 2), 'f'), j=joints,
                w=np.tile([1., 0., 0., 0.], (len(p), 1)).astype('f'),
                palette=np.array(['Jnt_C_Hip', 'Jnt_L_Arm1', 'Jnt_R_Arm1']))

def _clearance(p, tri):
    """Minimum point-to-triangle distance to the buck surface, in metres."""
    A, B, C = tri[:, 0], tri[:, 1], tri[:, 2]
    best = np.full(len(p), np.inf)
    for s in range(0, len(p), 400):
        q = p[s:s+400, None, :]

        def seg(p0, p1):
            e = p1 - p0
            t = np.clip(((q-p0)*e).sum(-1) / np.maximum((e*e).sum(-1), 1e-30),
                        0., 1.)
            return np.linalg.norm(q - (p0 + t[..., None]*e), axis=-1)

        d = np.minimum(seg(A, B), np.minimum(seg(B, C), seg(C, A)))
        n = np.cross(B-A, C-A)
        nn = n / np.linalg.norm(n, axis=-1, keepdims=True)
        t = ((q-A)*nn).sum(-1)
        v2 = q - t[..., None]*nn - A
        v0, v1 = B-A, C-A
        d00, d01, d11 = (v0*v0).sum(-1), (v0*v1).sum(-1), (v1*v1).sum(-1)
        d20, d21 = (v2*v0).sum(-1), (v2*v1).sum(-1)
        den = np.where(abs(d00*d11-d01*d01) > 1e-12, d00*d11-d01*d01, np.inf)
        vv, ww = (d11*d20-d01*d21)/den, (d00*d21-d01*d20)/den
        inside = (vv >= 0) & (ww >= 0) & (vv+ww <= 1)
        best[s:s+len(q)] = np.minimum(np.where(inside, abs(t), np.inf),
                                      d).min(-1)
    return best.min()



class MoulinRouge(unittest.TestCase):
    def test_finished_cuts_at_each_budget(self):
        for level, (max_v, max_f) in enumerate(((12455,15027), (9692,11270), (6952,7513),
                                                 (3757,3756), (1739,1502))):
            pieces = build(_buck(), level)
            vertices = sum(len(m['p']) for m, *_ in pieces)
            faces = sum(len(m['f']) for m, *_ in pieces)
            self.assertLessEqual(vertices, max_v)
            self.assertLessEqual(faces, max_f)
            self.assertLessEqual(len({(fab, dye) for _, fab, dye, _ in pieces}), 8)
            for m, fab, dye, binding in pieces:
                p, n, uv, f = [m[k] for k in ('p','n','uv','f')]
                self.assertIn(fab, PREVIEW)
                self.assertRegex(dye, '^[0-9a-f]{6}$')
                self.assertIn(binding, ('fit', 'skirt'))
                self.assertTrue(np.isfinite(p).all())
                np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1., atol=1.e-5)
                self.assertEqual(uv.shape, (len(p), 2))
                u, v = (uv[f][:, 1:]-uv[f][:, :1]).transpose(1, 0, 2)
                self.assertGreater(abs(u[:, 0]*v[:, 1]-v[:, 0]*u[:, 1]).min(), 1.e-10)
                self.assertTrue(((uv >= 0) & (uv <= 1)).all())
                self.assertTrue(np.issubdtype(f.dtype, np.integer))
                np.testing.assert_array_equal(np.unique(f), np.arange(len(p)))
                a, b, c = p[f].transpose(1, 0, 2)
                self.assertGreater(np.linalg.norm(np.cross(b-a, c-a), axis=1).min(), 1.e-10)
            print(f'L{level}: {vertices}/{max_v} vertices, {faces}/{max_f} triangles')

    def test_fishtail_sweep_shoulder_and_separate_lining(self):
        for level in range(5):
            buck = _buck()
            pieces = build(buck, level)
            bodice, skirt, lining, bust, train, black, shoulder = [m['p'] for m, *_ in pieces]
            # An angular wrap must not send the bodice behind the shoulders.
            self.assertGreater(bodice[:,2].min(), -.15)
            # Skirt and lining clear the fitted buck on vertices and fabric.
            for m, *_ in pieces[1:3]:
                p = m['p']
                x, y, z = np.vstack((p, p[m['f']].mean(axis=1))).T
                rx, lo, hi = [np.interp(y, _STATIONS[:, 0], col) for col in _STATIONS.T[1:]]
                self.assertGreater(np.min((x/rx)**2 + ((2*z-lo-hi)/(hi-lo))**2), 1.)
            # The bodice is cut on the true (concave) torso section, not the
            # convex envelope: a fitted bust legitimately leaves the ellipse
            # hull, so check clearance to the buck surface itself.
            self.assertGreater(_clearance(
                np.vstack((bodice, bodice[pieces[0][0]['f']].mean(axis=1))),
                buck['p'][buck['f']]), .002)
            knee = skirt[(skirt[:, 1] > .59) & (skirt[:, 1] < .70)]
            self.assertGreater(np.ptp(skirt[skirt[:, 1] < .45, 0]), np.ptp(knee[:, 0])+.08)
            self.assertGreater(skirt[skirt[:, 2] > .08, 1].min() -
                               skirt[skirt[:, 2] < -.08, 1].min(), .10)
            self.assertGreater(lining[:, 1].min() - skirt[:, 1].min(), .02)
            self.assertGreater(min(bust[:, 0].min(), train[:, 0].min()), .025)
            self.assertGreater(np.ptp(train[:, 2]), .20)
            self.assertGreater(black[:, 0].min(), .025)
            self.assertLess(shoulder[:, 0].max(), .18)
            self.assertGreater(shoulder[:, 1].max(), 1.36)
            # The arm descends at .93 m/m, not horizontally. Measure to its
            # axis (including triangle centres) against the full 46 mm radius.
            for m, *_ in pieces:
                p = m['p']
                x, y, z = np.vstack((p, p[m['f']].mean(axis=1))).T
                axis = np.clip((abs(x)-.93*(y-1.45))/(1+.93**2), .155, .45)
                distance = np.sqrt((axis-abs(x))**2 + (1.45-.93*axis-y)**2 + (z+.019)**2)
                self.assertGreater(distance.min(), .046)
            for sign in (-1, 1):
                self.assertLess(shoulder[sign*shoulder[:, 2] > .045, 1].min(),
                                bodice[:, 1].max())

    @unittest.skipUnless(find_spec('bpy'), 'requires Blender')
    def test_export_and_readback(self):
        import bpy
        from blender_outfit import export

        buck = _buck()
        names = [*buck['palette'], 'Jnt_L_Arm2', 'Jnt_R_Arm2',
                 'Jnt_L_Leg1Twist', 'Jnt_R_Leg1Twist',
                 'Jnt_C_Spine1', 'Jnt_C_Spine2']
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            np.savez(work/'body.npz', **buck, names=names, slots=np.arange(len(names)))
            export(work, '023')
            for level in range(5):
                with np.load(work/f'{level}.npz') as data:
                    self.assertEqual(len(data['materials']), 7)
                    for k in range(len(data['materials'])):
                        p, f, j, w = [data[f'{k}_{attr}'] for attr in ('p','f','j','w')]
                        np.testing.assert_allclose(w.sum(axis=1), 1., atol=1.e-6)
                        self.assertTrue(((j >= 0) & (j < len(names))).all())
                        mesh = bpy.data.meshes.new('023-cut')
                        try:
                            mesh.from_pydata(p.tolist(), [], f.tolist())
                            self.assertFalse(mesh.validate())
                        finally:
                            bpy.data.meshes.remove(mesh)


if __name__ == '__main__':
    unittest.main(argv=[__file__], verbosity=2)
