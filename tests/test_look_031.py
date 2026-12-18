"""Pure synthetic pattern/fit fixtures; no game files or rendering.

Run in Python for pattern checks, and in Blender to exercise its actual
outfit exporter (including its binding and NPZ write/read).
"""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from fabric_bake import PREVIEW
from look_031 import _front_depth, build


_BUDGET = ((12455, 15027), (9692, 11270), (6952, 7513), (3757, 3756), (1739, 1502))
# Elliptical collision gauges, not a body asset. A-pose shafts check that
# the rolled ends follow the corrected prototype coordinate convention.
_GAUGE = np.array(((.72, .154, -.076, .070), (.75, .161, -.082, .064),
                   (.80, .160, -.093, .066), (.865, .158, -.108, .071),
                   (.900, .159, -.115, .073), (.950, .158, -.120, .084),
                   (1.000, .139, -.101, .084), (1.050, .108, -.061, .080),
                   (1.100, .088, -.054, .087), (1.150, .103, -.071, .099),
                   (1.200, .117, -.085, .137), (1.225, .123, -.092, .147),
                   (1.295, .143, -.088, .072), (1.324, .132, -.062, .041),
                   (1.350, .055, -.053, .043), (1.410, .052, -.053, .043)))
_JOINTS = np.array(('Jnt_C_Hip', 'Jnt_L_Leg1Twist', 'Jnt_R_Leg1Twist',
                    'Jnt_C_Spine1', 'Jnt_C_Spine2',
                    'Jnt_L_Arm1', 'Jnt_L_Arm2', 'Jnt_R_Arm1', 'Jnt_R_Arm2'))
_S = np.hypot(.93, 1)


def _synthetic_body(scale=1., arms=True):
    count = 48
    a = np.linspace(0, 2*np.pi, count, endpoint=False)
    s, c = np.sin(a), np.cos(a)
    y, rx, rear, front = _GAUGE.T[:, :, None]
    rx = rx*scale
    rz, cz = (front-rear)/2, (front+rear)/2
    p, n, f, j = [], [], [], []

    def tube(axes, normal, slot):
        xyz = np.stack(np.broadcast_arrays(*axes), axis=-1).reshape(-1, 3)
        normal = np.stack([np.broadcast_to(v, np.broadcast_shapes(*(a.shape for a in axes)))
                           for v in normal], axis=-1).reshape(-1, 3)
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        i = np.arange(len(xyz)).reshape(-1, count)
        k, l = i[:-1], np.roll(i[:-1], -1, axis=1)
        f.append(len(p)+np.stack((k, l, k+count, l, l+count, k+count),
                                 axis=-1).reshape(-1, 3))
        p.extend(xyz)
        n.extend(normal)
        j.extend(np.broadcast_to(slot, i.shape).ravel())

    tube((rx*s, y, cz+rz*c), (s/rx, np.zeros_like(y), c/rz),
         np.select((y < 1.05, y < 1.22), (0, 3), 4))
    if arms:
        for side, slots in ((-1, (7, 8)), (1, (5, 6))):
            x = np.array((.146, .225, .325, .425))[:, None]
            r = np.array((.046, .043, .038, .035))[:, None]
            tube((side*(x+.93*r*s/_S), 1.45-.93*x+r*s/_S, -.019+r*c),
                 (side*.93*s/_S, s/_S, c), np.array(slots)[(x >= .28).astype(int)])
    p = np.asarray(p, 'f')
    return dict(p=p, f=np.vstack(f).astype('i'), n=np.asarray(n, 'f'),
                uv=np.zeros((len(p), 2), 'f'), j=np.column_stack((j, np.zeros((len(p), 3), 'u1'))).astype('u1'),
                w=np.tile(np.array((1., 0., 0., 0.), 'f'), (len(p), 1)), palette=_JOINTS)


def _samples(mesh):
    tri = mesh['p'][mesh['f']]
    return np.concatenate((mesh['p'], tri.mean(axis=1),
                           .5*(tri[:, 0]+tri[:, 1]), .5*(tri[:, 1]+tri[:, 2]),
                           .5*(tri[:, 2]+tri[:, 0])))


def _torso_gap(p):
    x, y, z = p.T
    h, width, rear, front = _GAUGE.T
    rx = np.interp(y, h, width)
    rz = np.interp(y, h, (front-rear)/2)
    cz = np.interp(y, h, (front+rear)/2)
    radial = np.hypot(x/rx, (z-cz)/rz)
    return (radial-1.)*np.minimum(rx, rz)


class Look031(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = _synthetic_body()
        cls.levels = [build(cls.body, lod) for lod in range(5)]

    def mesh_contract(self, mesh):
        p, n, uv, f = (mesh[k] for k in ('p', 'n', 'uv', 'f'))
        self.assertEqual(p.shape, n.shape)
        self.assertEqual(uv.shape, (len(p), 2))
        self.assertTrue(np.all(np.isfinite(p)) and np.all(np.isfinite(n)) and np.all(np.isfinite(uv)))
        self.assertTrue(np.all((uv > .015) & (uv < .985)))
        self.assertEqual(f.shape[1], 3)
        self.assertEqual(f.dtype.kind, 'i')
        np.testing.assert_array_equal(np.unique(f), np.arange(len(p)))
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=2e-6)
        p0, p1, p2 = np.moveaxis(p[f], 1, 0)
        area2 = np.cross(p1-p0, p2-p0)
        self.assertGreater(np.linalg.norm(area2, axis=1).min(), 1e-9)
        self.assertGreater(np.sum(area2*p0, dtype=float), 0.)
        u, v = (uv[f[:, k]]-uv[f[:, 0]] for k in (1, 2))
        self.assertGreater(np.abs(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]).min(), 1e-8)
        # All geometric edges have exactly one reverse direction, even at
        # UV-only seams on the skirt, cuffs and separate hem facings.
        _, w = np.unique(p, axis=0, return_inverse=True)
        edges = w[f[:, (0, 1, 1, 2, 2, 0)]].reshape(-1, 2)
        directed, counts = np.unique(edges, axis=0, return_counts=True)
        self.assertTrue(np.all(counts == 1))
        np.testing.assert_array_equal(directed, np.unique(directed[:, ::-1], axis=0))

    def test_five_opaque_lods_are_lined_indexed_and_under_budget(self):
        previous = (12456, 15028)
        for lod, (pieces, caps) in enumerate(zip(self.levels, _BUDGET)):
            with self.subTest(lod=lod):
                pairs = {(fab, rgb) for _, fab, rgb, _ in pieces}
                self.assertLessEqual(len(pairs), 8)
                self.assertTrue(all(fab in PREVIEW and fab not in ('lace', 'chiffon', 'organza', 'hosiery')
                                    and len(bytes.fromhex(rgb)) == 3 for fab, rgb in pairs))
                self.assertEqual(sum(binding == 'skirt' for _, _, _, binding in pieces), 1)
                totals = tuple(sum(len(mesh[key]) for mesh, *_ in pieces) for key in ('p', 'f'))
                self.assertTrue(all(n <= cap and n < old for n, cap, old in zip(totals, caps, previous)), totals)
                previous = totals
                for i, (mesh, *_) in enumerate(pieces):
                    with self.subTest(piece=i):
                        self.mesh_contract(mesh)
                print(f'031 LOD{lod}: {totals[0]}v/{totals[1]}t (limit {caps[0]}/{caps[1]})')

    def test_separate_tuck_back_vent_and_a_pose_cuffs_survive_all_lods(self):
        for lod, pieces in enumerate(self.levels):
            with self.subTest(lod=lod):
                left, right, back, _, _, collar, *rest = [mesh['p'] for mesh, *_ in pieces]
                sleeve_l, sleeve_r, buttons, skirt = rest
                self.assertGreater(left[:, 1].min()-right[:, 1].min(), .107)
                self.assertLess(left[:, 1].min(), skirt[:, 1].max()-.021)
                # An actual shirt/skirt depth test: the -X hem hides behind
                # the waist and the +X hem sits outside, not merely shorter.
                waist_probe = .060, 1.061
                x, y = waist_probe
                skirt_mesh = [pieces[-1][0]]
                tuck = _front_depth(skirt_mesh, -x, y)-_front_depth([pieces[0][0]], -x, y)
                fall = _front_depth([pieces[1][0]], x, y)-_front_depth(skirt_mesh, x, y)
                self.assertGreater(tuck, .007)
                self.assertGreater(fall, .014)
                self.assertGreater(back[np.abs(back[:, 0]) < .004, 1].min(),
                                   back[:, 1].min()+.075)
                self.assertGreater(collar[:, 1].max()-collar[:, 1].min(), .055)
                self.assertGreaterEqual(len(np.unique(np.round(buttons[:, 1], 2))), 5)
                hip = skirt[(skirt[:, 1] > .875) & (skirt[:, 1] < .990)]
                hem = skirt[skirt[:, 1] < .782]
                band = skirt[skirt[:, 1] > 1.072]
                self.assertGreater(np.ptp(hip[:, 0])-np.ptp(hem[:, 0]), .016)
                self.assertGreater(np.ptp(hip[:, 0])-np.ptp(band[:, 0]), .09)
                for s in (sleeve_l, sleeve_r):
                    x, y, z = s.T
                    station = (np.abs(x)+.93*(1.45-y))/_S**2
                    cuff = station > .315
                    np.testing.assert_allclose(station[cuff], .319, atol=.002)
                    cross_y = (y-1.45+.93*np.abs(x))/_S
                    self.assertLess(abs((cross_y[cuff].min()+cross_y[cuff].max())/2), .002)
                    self.assertLess(abs((z[cuff].min()+z[cuff].max())/2+.019), .002)
                    self.assertGreater(float(np.hypot(cross_y[cuff], z[cuff]+.019).min()), .049)

    def test_torso_and_a_pose_clearance_and_malformed_fixture(self):
        for lod, pieces in enumerate(self.levels):
            with self.subTest(lod=lod):
                for i in (0, 1, 2, 3, 4, 5, 9):
                    p = _samples(pieces[i][0])
                    self.assertGreater(_torso_gap(p).min(), 0., (i, _torso_gap(p).min()))
                for i in (0, 1, 2, 3, 4, 6, 7):
                    p = _samples(pieces[i][0])
                    x, y, z = p.T
                    sx = (np.abs(x)+.93*(1.45-y))/_S**2
                    radius = np.hypot((y-1.45+.93*np.abs(x))/_S, z+.019)
                    arm = np.interp(sx, [.146, .225, .325, .425], [.046, .043, .038, .035])
                    visible = sx >= .146
                    self.assertGreater(float(np.min((radius-arm)[visible])), .007, i)
                    if i in (6, 7):
                        self.assertGreater(_torso_gap(p).min(), .020)
        without_arms = build(_synthetic_body(arms=False), 4)
        for i in (0, 1, 2, 9):
            np.testing.assert_array_equal(without_arms[i][0]['p'], self.levels[4][i][0]['p'])
        wider = build(_synthetic_body(scale=1.10), 4)
        self.assertGreater(np.ptp(wider[-1][0]['p'][:, 0])-np.ptp(self.levels[4][-1][0]['p'][:, 0]), .025)
        with self.assertRaisesRegex(ValueError, 'fitting section'):
            build(dict(self.body, p=self.body['p']+[0, .45, 0]), 0)
        with self.assertRaisesRegex(ValueError, 'LOD'):
            build(self.body, 5)

    @unittest.skipUnless(find_spec('bpy'), 'run additionally in Blender for actual exporter')
    def test_blender_export_all_five_levels(self):
        import bpy
        from blender_outfit import export
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            slots = np.arange(len(_JOINTS), dtype='u1')[::-1]
            np.savez(work/'body.npz', **self.body, names=_JOINTS, slots=slots)
            export(work, '031')
            for lod, pieces in enumerate(self.levels):
                with self.subTest(lod=lod), np.load(work/f'{lod}.npz') as data:
                    np.testing.assert_array_equal(data['materials'], [row[1:3] for row in pieces])
                    for i, (mesh, _, _, mode) in enumerate(pieces):
                        p, n, uv, f, j, w = (data[f'{i}_{attr}'] for attr in ('p', 'n', 'uv', 'f', 'j', 'w'))
                        self.assertTrue(np.isfinite(p).all() and np.isfinite(n).all() and np.isfinite(w).all())
                        np.testing.assert_array_equal(uv, mesh['uv'])
                        np.testing.assert_array_equal(f, mesh['f'])
                        self.assertTrue(np.all(w >= 0) and np.all(np.isin(j, slots)))
                        np.testing.assert_allclose(w.sum(axis=1), 1, atol=2e-7)
                        if mode == 'skirt':
                            np.testing.assert_array_equal(p, mesh['p'])
                            self.assertTrue(np.all(j[w > 0] >= slots[2]))
                        if i in (6, 7):
                            # Sleeves carry only their own side's Arm1/Arm2, with
                            # the blend reaching the forearm joint at the cuff.
                            side = 'L' if mesh['p'][:, 0].mean() > 0 else 'R'
                            arm = {n: slots[list(_JOINTS).index(f'Jnt_{side}_Arm{n}')] for n in (1, 2)}
                            self.assertTrue(set(j[w > 0].tolist()) <= set(arm.values()))
                            st = (np.abs(p[:, 0]) + .93*(1.45-p[:, 1]))/_S**2
                            cuff = w[st > .30]
                            self.assertGreater(cuff[j[st > .30] == arm[2]].sum()
                                               / max(cuff.sum(), 1e-9), .4)
                        tri = p[f]
                        area = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)
                        self.assertGreater(area.min(), 1e-9, (i, area.min()))
                        native = bpy.data.meshes.new('031 synthetic cloth')
                        try:
                            native.from_pydata(p.tolist(), [], f.tolist())
                            self.assertFalse(native.validate())
                            self.assertEqual(len(native.polygons), len(f))
                        finally:
                            bpy.data.meshes.remove(native)


if __name__ == '__main__':
    unittest.main(argv=[__file__], verbosity=2)
