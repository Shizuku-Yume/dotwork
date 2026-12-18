"""No game data needed: complete synthetic bind pose and optional Blender gate."""
from pathlib import Path
import re
import sys
import unittest

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from fabric_bake import PREVIEW
from look_037 import build


_CAPS = ((12455, 15027), (9692, 11270), (6952, 7513), (3757, 3756), (1739, 1502))
_PALETTE = ('Jnt_C_Hip', 'Jnt_L_Leg1Twist', 'Jnt_R_Leg1Twist',
            'Jnt_C_Spine1', 'Jnt_C_Spine2',
            'Jnt_L_Arm1', 'Jnt_L_Arm2', 'Jnt_R_Arm1', 'Jnt_R_Arm2')
# Real skeleton convention: the character faces +Z, so Jnt_L_* sits at x>0.
_PIVOT = {'L': np.array((.079, .899, -.016)),
          'R': np.array((-.079, .899, -.016))}


def _swing(mesh, degrees, slots, coupled=False):
    """The drape probe's weighted hip swing: stride opposes the legs at
    +/-deg; coupled turns both legs the same way. Either can shear the tiers."""
    p = mesh['p'].astype(float)
    q = p.copy()
    for side, angle in (('L', degrees), ('R', degrees if coupled else -degrees)):
        slot = slots['Jnt_' + side + '_Leg1Twist']
        weight = (mesh['w'] * (mesh['j'] == slot)).sum(axis=1)
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        rotation = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
        q += weight[:, None] * ((p - _PIVOT[side]) @ (rotation - np.eye(3)).T)
    return q


def _tube(centres, u, v, sides=72):
    a = np.arange(sides)*2*np.pi/sides
    p = centres[:, None, :] + u[:, None, :]*np.sin(a)[None, :, None]
    p += v[:, None, :]*np.cos(a)[None, :, None]
    n = u[:, None, :]*np.sin(a)[None, :, None]+v[:, None, :]*np.cos(a)[None, :, None]
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    n = np.vstack((n.reshape(-1, 3), centres[0]-centres[1], centres[-1]-centres[-2]))
    n[-2:] /= np.linalg.norm(n[-2:], axis=1, keepdims=True)
    k = np.arange(sides)
    nxt = (k+1) % sides
    r = (np.arange(len(centres)-1)*sides)[:, None]
    a, b, c, d = r+k, r+nxt, r+nxt+sides, r+k+sides
    f = np.column_stack((a.ravel(), b.ravel(), c.ravel(), a.ravel(), c.ravel(), d.ravel())).reshape(-1, 3)
    p = np.vstack((p.reshape(-1, 3), centres[0], centres[-1]))
    f = np.vstack((f, np.column_stack((nxt, k, np.repeat(len(p)-2, sides))),
                   np.column_stack((len(p)-2-sides+k, len(p)-2-sides+nxt,
                                    np.repeat(len(p)-1, sides)))))
    cross = np.cross(p[f[:, 1]]-p[f[:, 0]], p[f[:, 2]]-p[f[:, 0]])
    f[(cross*n[f].mean(axis=1)).sum(axis=1) < 0] = f[(cross*n[f].mean(axis=1)).sum(axis=1) < 0, ::-1]
    return p, n, f


def _synthetic(with_arms=True):
    """Head/torso, two full legs and two lowered arms, with real surfaces."""
    y, width, back, front = np.array([
        (.890, .158, -.109, .071), (.900,.159,-.115,.073),
        (.950,.158,-.120,.084), (1.,.139,-.101,.084),
        (1.05,.108,-.061,.080), (1.10,.088,-.054,.087),
        (1.15,.103,-.071,.099), (1.20,.117,-.085,.137),
        (1.225,.123,-.092,.147), (1.25,.137,-.092,.127),
        (1.30,.150,-.092,.086), (1.35,.158,-.077,.049),
        (1.385,.058,-.052,.045), (1.415,.048,-.042,.049),
        (1.49,.072,-.074,.075), (1.58,.075,-.065,.069), (1.62,.028,-.028,.029),
    ]).T
    o = np.zeros(len(y))
    meshes = [(_tube(np.column_stack((o, y, .5*(front+back))),
                     np.column_stack((width, o, o)),
                     np.column_stack((o, o, .5*(front-back)))),
               lambda p: np.select((p[:, 1] < 1.05, p[:, 1] < 1.22), (0, 3), 4))]
    for side in (-1, 1):
        y = np.array([.027,.102,.28,.45,.625,.77,.899])
        z = np.array([.025,.016,-.012,-.017,-.021,-.014,-.016])
        o = np.zeros(len(y))
        width = np.array([.029,.036,.039,.047,.057,.064,.073])
        meshes.append((_tube(np.column_stack((np.full(len(y), side*.079), y, z)),
                             np.column_stack((width, o, o)), np.column_stack((o, o, 1.09*width))),
                       2 if side < 0 else 1))
        if with_arms:
            x = np.linspace(.165,.463,11)
            rr = np.linspace(.046,.035,len(x))
            o = np.zeros(len(x))
            lo, hi = (7, 8) if side < 0 else (5, 6)
            meshes.append((_tube(np.column_stack((side*x, 1.45-.93*x, o-.019)),
                                 np.column_stack((side*.93*rr, rr, o))/np.hypot(1,.93),
                                 np.column_stack((o, o, rr))),
                           lambda p, lo=lo, hi=hi:
                           np.where(np.abs(p[:, 0]) >= .28, hi, lo)))
    out = {key: [] for key in ('p', 'n', 'uv', 'f', 'j', 'w')}
    at = 0
    for (p, n, f), joint in meshes:
        j, w = np.zeros((len(p),4), 'u1'), np.zeros((len(p),4), 'f')
        j[:, 0], w[:, 0] = joint(p) if callable(joint) else joint, 1.
        uv = np.column_stack(((np.arctan2(n[:,0],n[:,2])+np.pi)/(2*np.pi), p[:,1]/1.62))
        for key, val in zip(out, (p, n, uv, f+at, j, w)):
            out[key].append(val)
        at += len(p)
    return {key: np.concatenate(seq) for key, seq in out.items()} | {'palette': _PALETTE}


class Look037(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = _synthetic()
        cls.outfits = [build(cls.body, lod) for lod in range(5)]

    def test_whole_outfit_budgets_contract_and_indices(self):
        for level, outfit in enumerate(self.outfits):
            pairs = {(fab, dye) for _, fab, dye, _ in outfit}
            self.assertLessEqual(len(pairs), 8)
            total = tuple(sum(len(m[key]) for m, _, _, _ in outfit) for key in ('p','f'))
            print(f'LOD{level}: {total[0]} vertices / {total[1]} triangles', flush=True)
            self.assertTrue(all(x <= b for x,b in zip(total, _CAPS[level])), total)
            for k, (m, fab, dye, mode) in enumerate(outfit):
                with self.subTest(level=level, piece=k):
                    self.assertIn(fab, PREVIEW)
                    self.assertTrue(re.fullmatch(r'[\da-f]{6}', dye))
                    self.assertIn(mode, ('fit','skirt','train') + _PALETTE)
                    self.assertEqual(set(m), {'p','n','uv','f'})
                    p,n,uv,f = (m[key] for key in ('p','n','uv','f'))
                    self.assertEqual((p.shape, n.shape, uv.shape, f.shape),
                                     ((len(p),3), (len(p),3), (len(p),2), (len(f),3)))
                    self.assertTrue(all(np.isfinite(q).all() for q in (p,n,uv)))
                    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1.e-5)
                    self.assertTrue(((uv >= 0) & (uv <= 1)).all())
                    self.assertTrue(np.issubdtype(f.dtype, np.integer))
                    self.assertTrue(((0 <= f) & (f < len(p))).all())
                    self.assertEqual(len(np.unique(f)), len(p))
                    a,b,c = p[f].transpose(1,0,2)
                    self.assertGreater(np.linalg.norm(np.cross(b-a,c-a),axis=1).min(),1.e-9)
                    a,b,c = uv[f].transpose(1,0,2)
                    b,c = b-a,c-a
                    self.assertGreater(np.abs(b[:,0]*c[:,1]-b[:,1]*c[:,0]).min(),1.e-8)
                    self.assertGreater(p[:,1].min(), .68)  # no footwear, hosiery or full body

    def test_silhouette_uses_independent_hems_and_real_sloped_sleeves(self):
        for level, outfit in enumerate(self.outfits):
            # The arm is centred over its intended sloped axis, and the
            # cuff opening clears the physical 35–46 mm arm cylinder.
            for k in (2,3):
                p = outfit[k][0]['p']
                x = np.abs(p[:,0])
                distance = np.hypot((p[:,1] + .93*x-1.45)/np.hypot(1,.93), p[:,2]+.019)
                self.assertGreater(float(distance.min()), .052)
                self.assertGreater(float(distance.max()), .080)
                delta = p[:,1]+.93*x-1.45
                self.assertLess(abs(float(delta.min()+delta.max())), .012)
            smooth = build(_synthetic(with_arms=False), level)
            np.testing.assert_array_equal(outfit[0][0]['p'], smooth[0][0]['p'])
            layers = [m['p'] for m, _, _, _ in outfit[4:7]]
            self.assertEqual(len(layers), 3)
            self.assertEqual(len({len(p) for p in layers}), 3)
            low = [float(p[:,1].min()) for p in layers]
            self.assertTrue(.06 < low[1]-low[0] < .13 and .06 < low[2]-low[1] < .13, low)
            self.assertGreater(np.ptp(layers[0][:, 0]), .61)
            front = outfit[8][0]['p']
            self.assertGreater(np.ptp(front[:,0]), .10)
            self.assertGreater(np.ptp(front[:,2]), .03)
            self.assertLess(outfit[-2][0]['p'][:,1].min(), outfit[-1][0]['p'][:,1].min()-.07)
            self.assertTrue(all(m['p'][:,2].max() < -.08 for m, _, _, _ in outfit[-2:]))

    def test_rejects_invalid_level_and_missing_body_section(self):
        with self.assertRaisesRegex(ValueError, 'level'):
            build(self.body, 5)
        body = self.body.copy()
        body['f'] = self.body['f'][self.body['p'][self.body['f'],1].min(axis=1) > 1.1]
        with self.assertRaisesRegex(ValueError, 'complete torso'):
            build(body, 0)

    @unittest.skipUnless('--blender-gate' in sys.argv, 'requires background Blender')
    def test_blender_bind_pose_and_skin_weights(self):
        import bpy
        from mathutils.bvhtree import BVHTree
        from blender_outfit import _fit_pieces, _skin

        def tree(m, p=None):
            return BVHTree.FromPolygons((m['p'] if p is None else p).tolist(),
                                        m['f'].tolist(), all_triangles=True)

        body = tree(self.body)
        slots = {n:i for i,n in enumerate(_PALETTE)}
        arms = {2: ('Jnt_R_Arm1', 'Jnt_R_Arm2'), 3: ('Jnt_L_Arm1', 'Jnt_L_Arm2')}
        for level, outfit in enumerate(self.outfits):
            minimum = float('inf')
            fitting = _fit_pieces(outfit, self.body, slots)
            skinned = [_skin(m, mode, slots, fitting.get(k))
                       for k, (m, _, _, mode) in enumerate(outfit)]
            hems = [tree(m) for m, _, _, _ in outfit[4:7]]
            for a,b in ((0,1),(0,2),(1,2)):
                self.assertFalse(hems[a].overlap(hems[b]), f'LOD{level} tiers {a} and {b} cross')
            # The same tier separation must survive the weighted +/-25 deg
            # hip swing: dots saw middle/bottom tier chords cross at LOD4.
            for coupled in (False, True):
                for deg in (25., -25.):
                    swung = [tree(q, _swing(q, deg, slots, coupled)) for q in skinned[4:7]]
                    for a,b in ((0,1),(0,2),(1,2)):
                        self.assertFalse(swung[a].overlap(swung[b]),
                                         f'LOD{level} {deg:+.0f} deg: tiers {a} and {b} cross')
            for ribbon in outfit[-2:]:
                self.assertTrue(all(not hem.overlap(tree(ribbon[0])) for hem in hems),
                                f'LOD{level} an ornament passes through the bell')
            for k, (m, _, _, mode) in enumerate(outfit):
                with self.subTest(level=level, piece=k):
                    self.assertFalse(body.overlap(tree(m)), 'raw cloth intersects bind mesh')
                    q = skinned[k]
                    self.assertFalse(body.overlap(tree(q)), 'skinned bind cloth intersects bind mesh')
                    d = min(body.find_nearest(p)[3] for p in q['p'])
                    minimum = min(minimum, d)
                    self.assertGreater(d, .001)
                    self.assertTrue(np.isfinite(q['w']).all())
                    self.assertTrue((q['w'] >= 0).all())
                    self.assertTrue((q['j'] < len(slots)).all())
                    np.testing.assert_allclose(q['w'].sum(axis=1), 1, atol=1.e-6)
                    if k in (2,3):
                        # The sleeve follows its own arm down the Arm1->Arm2
                        # continuum, never the torso or the opposite arm.
                        pair = [slots[n] for n in arms[k]]
                        self.assertTrue(np.isin(q['j'][:,0], pair).all())
                        self.assertTrue(np.isin(q['j'][q['w'] > 0], pair).all())
                    obj = bpy.data.meshes.new('037 standalone validation')
                    try:
                        obj.from_pydata(q['p'].tolist(), [], q['f'].tolist())
                        self.assertFalse(obj.validate(verbose=False))
                    finally:
                        bpy.data.meshes.remove(obj)
            print(f'LOD{level}: Blender minimum skinned vertex/body separation {1000*minimum:.2f} mm',
                  flush=True)


if __name__ == '__main__':
    # Blender puts its own CLI switches in sys.argv.
    unittest.main(argv=[__file__, '-v'])
