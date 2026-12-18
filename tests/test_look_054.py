"""Synthetic pattern gauges. Run with NumPy or in background Blender."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from fabric_bake import PREVIEW
from look_054 import build


BUDGETS = ((12455, 15027), (9692, 11270), (6952, 7513),
           (3757, 3756), (1739, 1502))
# Dressmaking gauges only: elliptic hoops from the work order and two
# horizontal cylinders. No person, assets, render, poses or game files.
HOOPS = np.array([
    [.680, .162, -.082, .064], [.750, .162, -.082, .064],
    [.900, .159, -.115, .073], [.950, .158, -.120, .084],
    [1., .139, -.101, .084], [1.050, .108, -.061, .080],
    [1.100, .088, -.054, .087], [1.150, .103, -.071, .099],
    [1.200, .117, -.085, .137], [1.225, .123, -.092, .147],
    [1.300, .150, -.092, .086], [1.350, .158, -.077, .049],
    [1.380, .115, -.065, .041], [1.400, .100, -.057, .036],
])
JOINTS = np.array(['Jnt_C_Spine2', 'Jnt_R_Leg1Twist', 'Jnt_R_Arm2',
                   'Jnt_C_Hip', 'Jnt_L_Arm2', 'Jnt_L_Leg1Twist',
                   'Jnt_C_Spine1', 'Jnt_R_Arm1', 'Jnt_L_Arm1'])


def axes(y):
    return [np.interp(y, HOOPS[:, 0], col) for col in HOOPS[:, 1:].T]


def hoops(x, y, z):
    width, back, front = axes(y)
    return np.hypot(x / width, (2*z - front - back) / (front - back))


def sleeve_axes(x):
    radius = np.interp(x, [.147, .367], [.046, .035])
    return 1.45 - .93 * x, np.sqrt(1 + .93**2) * radius, radius


def arm_clearance(x, y, z):
    cy, ry, rz = sleeve_axes(np.abs(x))
    return np.hypot((y-cy)/ry, (z+.019)/rz)


def mandrel():
    points, faces, normals, joints = [], [], [], []
    n = 48
    theta = np.arange(n) / n * 2 * np.pi
    u, v = np.sin(theta), np.cos(theta)

    def add(grid, normal, joint):
        rows = grid.shape[0]
        g = len(points) + np.arange(rows*n).reshape(rows, n)
        a, d = g[:-1], g[1:]
        b, c = np.roll(a, -1, axis=1), np.roll(d, -1, axis=1)
        faces.extend(np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3))
        points.extend(grid.reshape(-1, 3))
        normals.extend(np.broadcast_to(normal, grid.shape).reshape(-1, 3))
        joints.extend(np.broadcast_to(joint, g.shape).ravel())

    y = HOOPS[:, 0, None]
    width, back, front = axes(y)
    x = width * u
    z = .5 * (front + back + (front - back) * v)
    add(np.stack((x, np.broadcast_to(y, x.shape), z), axis=-1),
        np.stack((u, 0*u, v), axis=-1),
        np.where(y > 1.075, 0, np.where(y > .95, 6, 3)))
    t = np.linspace(.147, .367, 9)[:, None]
    cy, ry, rz = sleeve_axes(t)
    for side, upper, lower in ((-1, 8, 4), (1, 7, 2)):
        y = cy + ry * v
        x = np.broadcast_to(side * t, y.shape)
        normal = np.stack((side*.93*v, v, u), axis=-1)
        add(np.stack((x, y, -.019 + rz * u), axis=-1), normal,
            np.where(t < .19, upper, lower))

    j = np.zeros((len(points), 4), dtype='u1')
    j[:, 0] = joints
    w = np.zeros_like(j, dtype='f')
    w[:, 0] = 1.
    return dict(p=np.asarray(points, dtype='f'), n=np.asarray(normals, dtype='f'),
                f=np.asarray(faces, dtype='i'), uv=np.zeros((len(points), 2), 'f'),
                j=j, w=w, palette=JOINTS)


def facets(mesh):
    abc = mesh['p'][mesh['f']]
    # Vertices, edge midpoints and face interior witness points.
    return np.concatenate((mesh['p'], abc.mean(axis=1),
                           ((abc + np.roll(abc, 1, axis=1)) / 2).reshape(-1, 3)))


class RedFox(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = mandrel()
        cls.looks = [build(cls.body, i) for i in range(5)]

    def test_materials_topology_uv_and_budgets(self):
        last_vertices, last_faces = BUDGETS[0]
        for level, (limits, pieces) in enumerate(zip(BUDGETS, self.looks)):
            with self.subTest(level=level):
                vertices, faces = 0, 0
                colors = set()
                for mesh, fabric, dye, bind in pieces:
                    colors.add((fabric, dye))
                    self.assertIn(fabric, PREVIEW)
                    self.assertRegex(dye, r'^[0-9a-f]{6}$')
                    self.assertIn(bind, ('fit', 'skirt'))
                    p, n, uv, f = (mesh[k] for k in ('p', 'n', 'uv', 'f'))
                    self.assertEqual(n.shape, p.shape)
                    self.assertEqual(uv.shape, (len(p), 2))
                    self.assertEqual(f.shape[1], 3)
                    self.assertTrue(np.issubdtype(f.dtype, np.integer))
                    self.assertTrue(all(np.isfinite(a).all() for a in (p, n, uv)))
                    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1., atol=2e-6)
                    self.assertTrue(((uv >= 0.) & (uv <= 1.)).all())
                    self.assertTrue(((f >= 0) & (f < len(p))).all())
                    tri, chart = p[f], uv[f]
                    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
                    a, b = chart[:, 1] - chart[:, 0], chart[:, 2] - chart[:, 0]
                    self.assertGreater(np.linalg.norm(cross, axis=1).min(), 1e-8)
                    self.assertGreater(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).min(), 1e-6)

                    # A lined piece must close after welding its explicit UV
                    # seam copies. All edges pair with opposite orientations.
                    _, weld = np.unique(p, axis=0, return_inverse=True)
                    tri = weld[f]
                    edges = np.stack((tri, np.roll(tri, -1, axis=1)), axis=-1).reshape(-1, 2)
                    _, ei, multiplicity = np.unique(np.sort(edges, axis=1), axis=0,
                                                   return_inverse=True, return_counts=True)
                    self.assertTrue((multiplicity == 2).all())
                    self.assertTrue((np.bincount(ei, weights=np.sign(edges[:, 1]-edges[:, 0]))
                                     == 0).all())
                    vertices += len(p)
                    faces += len(f)
                self.assertGreaterEqual(len(colors), 3)
                self.assertLessEqual(len(colors), 8)
                self.assertLessEqual(vertices, limits[0])
                self.assertLessEqual(faces, limits[1])
                self.assertLess(vertices, last_vertices)
                self.assertLess(faces, last_faces)
                last_vertices, last_faces = vertices, faces
                print(f'LOD{level}: {vertices} vertices / {faces} triangles; {len(pieces)} pieces')

    def test_neutral_gauge_and_sleeves(self):
        for lv, pieces in enumerate(self.looks):
            values = []
            for i, (mesh, _, _, _) in enumerate(pieces):
                with self.subTest(level=lv, piece=i):
                    x, y, z = facets(mesh).T
                    self.assertGreater(hoops(x, y, z).min(), 1.0)
                    side = np.abs(x)
                    arm = (side >= .147) & (side <= .367)
                    if arm.any():
                        self.assertGreater(arm_clearance(x[arm], y[arm], z[arm]).min(), 1.0)
                    if i in (3, 4):
                        cy, _, _ = sleeve_axes(side)
                        cuff = side > .285
                        radial = arm_clearance(x, y, z)
                        values.append(radial.min())
                        # Contact fit rather than an above-arm decorative cap.
                        self.assertLessEqual(radial[cuff].max(), 1.55)
                        self.assertTrue(np.any(cuff & (y < cy-.04)))
                        self.assertTrue(np.any(cuff & (y > cy+.04)))
                        self.assertTrue(np.any(cuff & (z < -.055)))
                        self.assertTrue(np.any(cuff & (z > .016)))
            if values:
                print(f'LOD{lv}: sleeve clearance ratio at witness points >= {min(values):.3f}')

    def test_independent_silhouette_and_free_tabs(self):
        for lv, pieces in enumerate(self.looks):
            jacket, left, right, _, _, yoke, cap_l, cap_r, silk, skirt, *tabs = [
                m['p'] for m, *_ in pieces]
            with self.subTest(level=lv):
                front = jacket[jacket[:, 2] > .07]
                self.assertGreater(np.min(np.abs(front[:, 0])), .021)
                near_center = np.abs(silk[:, 0]) < .013
                self.assertTrue(np.any(near_center & (silk[:, 2] > .10)))
                for i, flap in enumerate((left, right), 1):
                    self.assertGreater(np.ptp(flap[:, 0]), .044)
                    self.assertGreater(np.ptp(flap[:, 1]), .12)
                    uv = pieces[i][0]['uv']
                    half = len(uv)//2
                    cols = len(np.unique(uv[:half, 0]))
                    sheet = ((flap[:half] + flap[half:]) / 2).reshape(-1, cols, 3)
                    if i == 1:
                        sheet = sheet[:, ::-1]
                    chord = .68*sheet[:, 0, 2] + .32*sheet[:, -1, 2]
                    self.assertGreater(np.max(sheet[:, 1, 2] - chord), .007)
                self.assertLess(yoke[:, 2].max(), -.048)
                self.assertGreater(np.ptp(yoke[:, 0]), .26)
                self.assertGreater(np.ptp(yoke[:, 1]), .10)
                for cap, sign in ((cap_l, -1), (cap_r, 1)):
                    self.assertGreater(sign * cap[:, 0].min(), .04)
                    self.assertLess(sign * cap[:, 0].max(), .215)
                    self.assertGreater(cap[:, 1].min(), 1.25)
                    self.assertGreater(cap[:, 1].max(), 1.32)
                    self.assertLess(cap[:, 1].max(), 1.38)
                self.assertGreater(skirt[:, 1].max() - silk[:, 1].min(), .017)
                self.assertLess(skirt[:, 1].max(), jacket[:, 1].min())
                low = skirt[skirt[:, 0] < -.18, 1].min()
                high = skirt[skirt[:, 0] > .18, 1].min()
                self.assertGreater(high - low, .084)
                # The short tabs survive decimation and remain individually
                # separated across the high side rather than becoming a flap.
                self.assertGreaterEqual(len(tabs), 5)
                tips = []
                for t in tabs:
                    self.assertGreater(t[:, 0].min(), .19)
                    self.assertGreater(np.ptp(t[:, 1]), .045)
                    self.assertLess(np.ptp(t[:, 1]), .100)
                    tips.append(t[np.argsort(t[:, 1])[:4], 2])
                for a, b in zip(tips, tips[1:]):
                    self.assertGreater(a.min()-b.max(), .001)

    def test_rejects_out_of_range_level(self):
        for i in (-1, 5):
            with self.assertRaises(ValueError):
                build(self.body, i)

    @unittest.skipUnless(find_spec('bpy'), 'requires the real Blender export path')
    def test_blender_outfit_export_and_readback(self):
        from blender_outfit import export
        from mathutils.bvhtree import BVHTree

        gauge = BVHTree.FromPolygons(self.body['p'].tolist(), self.body['f'].tolist(),
                                     all_triangles=True)

        with TemporaryDirectory(prefix='test-look054-') as tmp:
            folder = Path(tmp)
            slots = np.array([4, 5, 1, 0, 2, 3, 7, 8, 6], 'u1')
            np.savez(folder/'body.npz', **self.body, names=JOINTS, slots=slots)
            export(folder, '054')
            for level, pieces in enumerate(self.looks):
                with self.subTest(level=level), np.load(folder/f'{level}.npz') as out:
                    self.assertEqual(len(out.files), 6 * len(pieces) + 1)
                    expected = [(fabric, dye) for _, fabric, dye, _ in pieces]
                    np.testing.assert_array_equal(out['materials'], expected)
                    trees = []
                    for i, (mesh, _, _, mode) in enumerate(pieces):
                        f, p, j, w = (out[f'{i}_{k}'] for k in ('f', 'p', 'j', 'w'))
                        for k in ('f', 'uv', 'n'):
                            np.testing.assert_array_equal(out[f'{i}_{k}'], mesh[k])
                        self.assertTrue(np.isfinite(p).all())
                        self.assertEqual(w.shape, (len(mesh['p']), 4))
                        self.assertEqual(j.shape, w.shape)
                        self.assertTrue(((j >= 0) & (j < len(JOINTS))).all())
                        self.assertTrue((w >= 0).all())
                        np.testing.assert_allclose(w.sum(axis=1), 1., atol=1e-6)
                        if mode == 'skirt':
                            # The binder projects hems that sit too close;
                            # everything else stays at its authored spot.
                            np.testing.assert_allclose(p, mesh['p'], atol=.01)
                            self.assertTrue(np.isin(j[w > 0], slots[[1, 3, 5]]).all())
                        if i in (3, 4):
                            pair = slots[[8, 4] if p[:, 0].mean() > 0
                                         else [7, 2]]
                            self.assertTrue(np.isin(j[w > 0], pair).all())
                            # Arm1→Arm2 interpolation along the arm axis.
                            self.assertTrue((w[:, 0] > 0).any())
                            self.assertTrue((w[:, 1] > 0).any())
                            self.assertTrue((np.abs(p[:, 0]) > .27).any())
                        elif i in (6, 7):
                            pair = slots[[8, 4] if p[:, 0].mean() > 0
                                         else [7, 2]]
                            self.assertTrue(np.isin(
                                j[w > 0], np.r_[slots[[0, 3, 6]], pair]).all())
                        elif mode == 'fit':
                            self.assertTrue(np.isin(j[w > 0],
                                                    slots[[0, 3, 6]]).all())
                        tri = p[f]
                        cross = np.cross(tri[:, 1] - tri[:, 0],
                                         tri[:, 2] - tri[:, 0])
                        self.assertGreater(np.linalg.norm(cross, axis=1).min(), 1e-8)
                        surface = BVHTree.FromPolygons(p.tolist(), f.tolist(), all_triangles=True)
                        self.assertFalse(surface.overlap(gauge), f'LOD{level} piece {i} clips the gauge')
                        trees.append(surface)
                    jacket, left, right, sleeve_l, sleeve_r, yoke, cap_l, cap_r, silk, skirt, *tabs = trees
                    # Sewn overlaps are deliberate; unsewn upper / inner
                    # pieces should not cut through their neighbouring layer.
                    for join in (left, right, sleeve_l, sleeve_r, yoke, cap_l, cap_r):
                        self.assertTrue(jacket.overlap(join))
                    self.assertFalse(jacket.overlap(silk))
                    self.assertTrue(all(skirt.overlap(tab) for tab in tabs))
                    self.assertTrue(all(not left_tab.overlap(right_tab)
                                        for left_tab, right_tab in zip(tabs, tabs[1:])))


if __name__ == '__main__':
    unittest.main(argv=[__file__], verbosity=2)
