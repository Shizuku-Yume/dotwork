"""Procedural dressmaker's form only. Run with Python or Blender's Python."""
from collections import Counter
from importlib import import_module
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from fabric_bake import PREVIEW

CODES = ('093', '093y', '033y')
LIMIT = ((12455, 15027), (9692, 11270), (6952, 7513), (3757, 3756), (1739, 1502))
NAMES = ('Jnt_C_Hip', 'Jnt_C_Spine1', 'Jnt_C_Spine2', 'Jnt_L_Arm1', 'Jnt_L_Arm2',
         'Jnt_R_Arm1', 'Jnt_R_Arm2', 'Jnt_L_Leg1Twist', 'Jnt_R_Leg1Twist')


def mannequin(arms=True):
    a = np.arange(48)*2*np.pi/48
    s, c = np.sin(a), np.cos(a)
    points, normals, faces = [], [], []

    def tube(rows):
        # Closed analytic sections; wind each surface toward its known outside.
        ids = np.arange(len(rows)*len(a)).reshape(len(rows), -1)
        i = ids[:-1].ravel()
        j = np.roll(ids, -1, axis=1)[:-1].ravel()
        xyz = np.array(rows)
        guide = xyz-xyz.mean(axis=1, keepdims=True)
        p = np.vstack([xyz.reshape(-1, 3), xyz[0].mean(axis=0), xyz[-1].mean(axis=0)])
        f = np.vstack([np.column_stack((i, j, j+len(a))),
                       np.column_stack((i, j+len(a), i+len(a))),
                       np.stack([np.full_like(ids[0], len(p)-2), ids[0], np.roll(ids[0], -1)], 1),
                       np.stack([np.full_like(ids[0], len(p)-1), ids[-1], np.roll(ids[-1], -1)], 1)])
        n = np.cross(p[f[:, 1]]-p[f[:, 0]], p[f[:, 2]]-p[f[:, 0]])
        outward = np.vstack([guide.reshape(-1, 3), xyz[0].mean(0)-xyz[1].mean(0),
                             xyz[-1].mean(0)-xyz[-2].mean(0)])
        guide_faces = outward[f].mean(1)
        guide_faces[-2*len(a):-len(a)] = outward[-2]
        guide_faces[-len(a):] = outward[-1]
        flip = (n*guide_faces).sum(axis=1) < 0
        f[flip] = f[flip, ::-1]
        n[flip] *= -1
        vn = np.zeros_like(p)
        for col in f.T:
            np.add.at(vn, col, n)
        faces.append(f+sum(map(len, points)))
        points.append(p)
        normals.append(vn/np.linalg.norm(vn, axis=1)[:, None])

    sections = [(.725,.143,-.079,.062), (.75,.162,-.082,.064), (.85,.158,-.103,.072),
                (.90,.159,-.115,.073), (.95,.158,-.120,.084), (1.,.139,-.101,.084),
                (1.05,.108,-.061,.080), (1.10,.088,-.054,.087), (1.15,.103,-.071,.099),
                (1.20,.117,-.085,.137), (1.225,.123,-.092,.147), (1.30,.150,-.092,.086),
                (1.35,.158,-.077,.049), (1.37,.126,-.073,.046),
                (1.385,.093,-.062,.041), (1.40,.064,-.056,.037),
                (1.415,.052,-.055,.035), (1.46,.048,-.050,.035)]
    tube([np.stack([w*s, y+0*s, (lo+hi)/2+(hi-lo)*c/2], 1) for y,w,lo,hi in sections])
    for side in (-1, 1):
        tube([np.stack([side*.080+w*s, 0*s+y, -.014+d*c], 1)
              for y,w,d in [(.10,.037,.040),(.33,.045,.053),(.51,.057,.061),
                            (.68,.063,.071),(.74,.067,.070),(.77,.069,.069)]])
        if arms:
            rows = []
            for x in np.linspace(.146, .485, 14):
                r = np.interp(x, [.146,.485], [.046,.035])
                rows.append(np.stack([side*(x+.93*r*s/1.366), 1.45-.93*x+r*s/1.366,
                                      -.019+r*c], 1))
            tube(rows)
    p = np.vstack(points).astype('f')
    w = np.zeros((len(p), 4), 'f')
    w[:, 0] = 1
    return dict(p=p, n=np.vstack(normals).astype('f'), f=np.vstack(faces).astype('i'),
                uv=np.zeros((len(p), 2), 'f'), j=np.zeros_like(w, dtype='u1'),
                w=w, palette=np.array(NAMES))


class BirdPatterns(unittest.TestCase):
    def test_all_cuts(self):
        body = mannequin()
        for code in CODES:
            pairs = set()
            for level, cap in enumerate(LIMIT):
                with self.subTest(code=code, level=level):
                    out = import_module('look_'+code).build(body, level)
                    pairs.update((m, c) for _, m, c, _ in out)
                    totals = np.sum([(len(m['p']), len(m['f'])) for m, *_ in out], axis=0)
                    print(code, level, *totals)
                    self.assertTrue(np.all(totals <= cap), totals)
                    self.assertLessEqual(len(pairs), 8)
                    for m, cloth, dye, binding in out:
                        p, n, uv, f = (m[k] for k in ('p','n','uv','f'))
                        self.assertIn(cloth, PREVIEW)
                        self.assertRegex(dye, '^[a-fA-F0-9]{6}$')
                        self.assertTrue(np.isfinite(p).all() and np.isfinite(uv).all())
                        self.assertTrue(np.all((uv > 0) & (uv < 1)))
                        self.assertTrue(np.allclose(np.linalg.norm(n, axis=1), 1, atol=1e-5))
                        self.assertTrue(f.min() >= 0 and f.max() < len(p))
                        du, dv = uv[f[:,1]]-uv[f[:,0]], uv[f[:,2]]-uv[f[:,0]]
                        self.assertGreater(np.abs(du[:,0]*dv[:,1]-du[:,1]*dv[:,0]).min(), 1e-8)
                        tri = p[f]
                        self.assertGreater(np.linalg.norm(np.cross(tri[:,1]-tri[:,0],
                                                             tri[:,2]-tri[:,0]), axis=1).min(), 1e-11)
                        edges = np.sort(np.concatenate([f[:,[0,1]], f[:,[1,2]], f[:,[2,0]]]), axis=1)
                        self.assertEqual(set(np.unique(edges, axis=0, return_counts=True)[1]), {2})
                        self.assertGreater(np.linalg.norm(p[len(p)//2:]-p[:len(p)//2], axis=1).min(), .0006)
                        self.assertIn(binding, ('fit','dress','skirt','train'))
                        if p[:,1].min() < .985:
                            self.assertNotEqual(binding, 'fit')
                    # Check the actual sewing lines on the mid-surfaces.
                    def mid(piece):
                        p = out[piece][0]['p']
                        return (p[:len(p)//2]+p[len(p)//2:])/2

                    if code == '093y':
                        for half in (0, 1):
                            knee = mid(half)
                            knee = knee[np.isclose(knee[:,1], .525)]
                            gussets = np.vstack([mid(i) for i in range(2+3*half, 5+3*half)])
                            roots = gussets[np.isclose(gussets[:,1], .525)]
                            d = np.linalg.norm(knee[:, None]-roots, axis=2)
                            self.assertLess(max(d.min(0).max(), d.min(1).max()), 1e-5)
                    if code == '033y':
                        cols = (29, 23, 17, 11, 7)[level]
                        bib = mid(0).reshape(-1, cols, 3)
                        back = mid(1).reshape(-1, cols, 3)
                        rows = len(back)
                        np.testing.assert_allclose(bib[:rows, (0,-1)], back[:, (0,-1)], atol=1e-5)
                    if code == '093':
                        # Both halves sew at centre front and centre back all
                        # the way from the waist to their scoop endpoints.
                        a,b = mid(0), mid(1)
                        seam = np.abs(a[:,0]) < 1e-5
                        self.assertGreaterEqual(seam.sum(), 6)
                        np.testing.assert_allclose(a[seam], b[seam], atol=1e-5)

    def test_arm_exclusion_and_cut_identity(self):
        bare, armed = mannequin(False), mannequin()
        for code in CODES:
            build = import_module('look_'+code).build
            cut = build(armed, 0)
            for a,b in zip(cut, build(bare, 0), strict=True):
                np.testing.assert_allclose(a[0]['p'], b[0]['p'], atol=.0003)
            if code == '093':
                tulle = next(m['p'] for m,f,_,_ in cut if f == 'organza')
                self.assertLess(tulle[:,2].max(), .043)
                self.assertGreater(tulle[:,1].min(), .72)
                self.assertEqual(Counter(f for _,f,_,_ in cut)['feather'], 5)
                top = cut[0][0]['p']
                self.assertGreater(top[:,1].max(), 1.38)
                mid = top[(top[:,1]>1.14) & (top[:,1]<1.21)]
                self.assertGreater(abs(mid[mid[:,2]<-.035,0]).min(), .003)
            elif code == '093y':
                all_p = np.vstack([m['p'] for m,*_ in cut])
                self.assertLess(all_p[:,1].max(), 1.34)
                widths = [np.ptp(all_p[abs(all_p[:,1]-y)<w,0])
                          for y,w in ((.95,.01),(.525,.012),(.16,.067))]
                self.assertGreater(widths[0], widths[1])
                self.assertGreater(widths[2], 1.5*widths[1])
            else:
                shell_p = np.vstack([m['p'] for m,f,_,b in cut if b == 'skirt'])
                bottom = shell_p[shell_p[:,1]<.18, 1]
                self.assertLess(np.ptp(bottom), .003)  # level hem, no train
                self.assertGreater(cut[2][0]['p'][:,1].max(), 1.422)
                back = cut[1][0]['p']
                self.assertLess(back[abs(back[:,0])<.030,1].max(), 1.10)

    def test_blender_export(self):
        try:
            import bpy
        except ImportError:
            self.skipTest('run inside Blender for bound export and BVH clearance')
        from blender_outfit import export
        from mathutils.bvhtree import BVHTree
        body = mannequin()
        bvh = BVHTree.FromPolygons(body['p'].tolist(), body['f'].tolist(), all_triangles=True)
        with tempfile.TemporaryDirectory() as t:
            base = Path(t)
            np.savez(base/'body.npz', **body, names=NAMES, slots=np.arange(len(NAMES)))
            for code in CODES:
                export(base, code)
                for level in range(5):
                    with np.load(base/f'{level}.npz') as data:
                        least = np.inf
                        surfaces = []
                        for k in range(len(data['materials'])):
                            p,f,j,w = (data[f'{k}_{s}'] for s in ('p','f','j','w'))
                            self.assertTrue(np.allclose(w.sum(1), 1) and (w>=0).all())
                            self.assertTrue(j.max() < len(NAMES))
                            cloth = BVHTree.FromPolygons(p.tolist(), f.tolist(), all_triangles=True)
                            surfaces.append(cloth)
                            with self.subTest(code=code, level=level, piece=k):
                                self.assertFalse(bool(bvh.overlap(cloth)), 'body triangle crossing')
                            tri = p[f]
                            samples = np.vstack([p, tri.mean(1), (tri[:,0]+tri[:,1])/2,
                                                 (tri[:,1]+tri[:,2])/2,(tri[:,2]+tri[:,0])/2])
                            for point in np.unique(samples, axis=0):
                                pos,n,_,d = bvh.find_nearest(point)
                                signed = d if np.dot(point-np.array(pos), np.array(n)) >= 0 else -d
                                if signed < least:
                                    least, at = signed, (k, point.round(3))
                        # Two nested faces are intentional (lining); separate
                        # feathers and coloured eyes must not cut their cloth.
                        if code == '093':
                            pairs = [(4, k) for k in range(5, 10)]
                        elif code == '093y':
                            pairs = [(h, k) for h in (0, 1) for k in range(8, 12)]
                        else:
                            pairs = ([(3, k) for k in range(5, 11)]
                                     + [(0, k) for k in range(11, 14)]
                                     + [(k, k+1) for k in (5, 6, 8, 9, 11, 12)])
                        for a,b in pairs:
                            with self.subTest(code=code, level=level, layers=(a,b)):
                                self.assertFalse(bool(surfaces[a].overlap(surfaces[b])))
                        print(f'{code} L{level} bound sampled clearance {1000*least:.2f} mm')
                        with self.subTest(code=code, level=level):
                            self.assertGreater(least, 0., (code, level, at))


if __name__ == '__main__':
    unittest.main(argv=[__file__])
