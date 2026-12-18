"""Synthetic geometry only; optionally exercise the real Blender export.

python -m unittest discover -s tests -p test_nocturne.py
blender -b --factory-startup --python-exit-code 1 --python tests/test_nocturne.py
"""
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from fabric_bake import PREVIEW

_CODES = ('021', '021x', '090y')
# Intentional sewn overlaps, not permission for cloth to intersect the stand.
_SEAMS = {
    '021': ((1, 5), (7, 11), (0, 12), (6, 12)),
    '021x': ((0, 1), (3, 4), (0, 8), (1, 8), (3, 9), (4, 9),
             (2, 6), (5, 6), (2, 7), (5, 7)),
    '090y': ((1, 3), (4, 6), (1, 8), (3, 8), (4, 9), (6, 9), (4, 5), (4, 7)),
}
_BUDGET = ((12455, 15027), (9692, 11270), (6952, 7513), (3757, 3756), (1739, 1502))
_SHEER = {'chiffon', 'organza', 'lace'}
_NAMES = ('Jnt_C_Hip', 'Jnt_C_Spine1', 'Jnt_C_Spine2', 'Jnt_L_Leg1Twist',
          'Jnt_R_Leg1Twist', 'Jnt_L_Arm1', 'Jnt_L_Arm2', 'Jnt_R_Arm1', 'Jnt_R_Arm2')


def synthetic_body():
    """A sectioned dressmaker's stand with separate sloped arm tubes.

    Dimensions are the published neutral block, not imported game vertices.
    """
    theta = np.linspace(0, 2*np.pi, 72, endpoint=False)
    s, c = np.sin(theta), np.cos(theta)
    p, n, f = [], [], []
    offset = 0

    def add(x, y, z, nx, ny, nz):
        nonlocal offset
        section = np.stack(np.broadcast_arrays(x, y, z), axis=-1)
        p.extend(section.reshape(-1, 3))
        normal = np.stack(np.broadcast_arrays(nx, ny, nz, y)[:3], axis=-1)
        n.extend(normal.reshape(-1, 3))
        for i in range(len(section)-1):
            for j in range(len(theta)):
                a = offset + i*len(theta) + j
                b = offset + i*len(theta) + (j+1) % len(theta)
                f.extend(((a, b, a+len(theta)), (b, b+len(theta), a+len(theta))))
        offset += section.shape[0]*len(theta)

    def oval(sections, center=0.):
        y, x, back, front = np.asarray(sections).T[:, :, None]
        z = np.where(c >= 0, front+.019, -back-.019)
        add(center + x*s, y, -.019 + z*c, s/x, 0, c/z)

    oval([
        (.720, .159, -.079, .064), (.750, .162, -.082, .064),
        (.900, .159, -.115, .073), (.950, .158, -.120, .084),
        (1., .139, -.101, .084), (1.050, .108, -.061, .080),
        (1.100, .088, -.054, .087), (1.150, .103, -.071, .099),
        (1.200, .117, -.085, .137), (1.225, .123, -.092, .147),
        (1.300, .150, -.092, .086), (1.350, .158, -.077, .049),
        (1.390, .068, -.054, .042), (1.430, .051, -.051, .040),
    ])
    for side in (-1, 1):
        oval([(.38, .054, -.057, .052), (.55, .060, -.060, .057),
              (.64, .067, -.066, .061), (.75, .076, -.077, .061)], center=side*.082)

        axis = np.linspace(.150, .439, 21)[:, None]
        radius = np.interp(axis, [.150, .215, .31, .40, .439], [.046, .044, .039, .035, .035])
        normal = np.hypot(1, .93)
        add(side*(axis+.93*radius*c/normal), 1.45-.93*axis+radius*c/normal,
            -.019 + radius*s, side*.93*c/normal, c/normal, s)

    p, n = np.asarray(p, 'f'), np.asarray(n, 'f')
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    return dict(p=p, n=n, uv=np.zeros((len(p), 2), 'f'), f=np.asarray(f, 'i'),
                j=np.zeros((len(p), 4), 'u1'), w=np.tile([1., 0., 0., 0.], (len(p), 1)),
                palette=np.asarray(_NAMES))


class Nocturne(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = synthetic_body()
        cls.builds = {code: import_module('look_'+code).build for code in _CODES}

    def _geometry(self, mesh):
        p, n, uv, f = (mesh[k] for k in ('p', 'n', 'uv', 'f'))
        self.assertEqual(p.shape, (len(p), 3))
        self.assertEqual(n.shape, p.shape)
        self.assertEqual(uv.shape, (len(p), 2))
        self.assertEqual(f.shape, (4*(len(p)//2 - 1), 3))  # both skins and rim
        self.assertTrue(all(np.isfinite(x).all() for x in (p, n, uv)))
        self.assertTrue(np.all((.01 < uv) & (uv < .99)))
        self.assertTrue(np.issubdtype(f.dtype, np.integer))
        self.assertGreaterEqual(f.min(), 0)
        self.assertLess(f.max(), len(p))
        self.assertEqual(len(np.unique(f)), len(p))
        np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=2e-6)
        tri = p[f].astype(float)
        cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        self.assertGreater(float(np.linalg.norm(cross, axis=1).min()), 1e-8)
        # The narrow trims also survive the project's 0.1 mm weld scale.
        a, b, c = np.rint(tri * 10_000).transpose(1, 0, 2)
        self.assertTrue(np.any(np.cross(b-a, c-a) != 0, axis=1).all())
        a, b, c = uv[f].transpose(1, 0, 2)
        da, db = b-a, c-a
        self.assertGreater(float(np.abs(da[:, 0]*db[:, 1] - da[:, 1]*db[:, 0]).min()), 1e-8)
        edges, count = np.unique(f[:, (0, 1, 1, 2, 2, 0)].reshape(-1, 2),
                                 axis=0, return_counts=True)
        self.assertTrue(np.all(count == 1))
        np.testing.assert_array_equal(edges, np.unique(edges[:, ::-1], axis=0))
        half = len(p)//2
        spacing = np.linalg.norm(p[:half] - p[half:], axis=1)
        self.assertGreaterEqual(float(spacing.min()), .00020)
        self.assertLess(float(spacing.max()), .003)

    def test_full_meshes_and_deliberate_silhouettes_at_all_five_lods(self):
        for code, build in self.builds.items():
            pairs = set()
            for lod, (vmax, tmax) in enumerate(_BUDGET):
                with self.subTest(code=code, lod=lod):
                    pieces = build(self.body, lod)
                    verts = sum(len(mesh['p']) for mesh, *_ in pieces)
                    tris = sum(len(mesh['f']) for mesh, *_ in pieces)
                    self.assertLessEqual(verts, vmax)
                    self.assertLessEqual(tris, tmax)
                    self.assertTrue(any(fab not in _SHEER for _, fab, _, _ in pieces))
                    self.assertTrue(any(mode in ('dress', 'train', 'skirt')
                                        and 3 <= len(m['p'])//2 <= 512
                                        and np.ptp(m['p'][:, 1]) > .23
                                        for m, _, _, mode in pieces))
                    for mesh, fab, color, _ in pieces:
                        self.assertIn(fab, PREVIEW)
                        self.assertRegex(color, r'^[0-9a-f]{6}$')
                        pairs.add((fab, color))
                        self._geometry(mesh)

                    if code == '021':
                        tails = [m['p'] for m, fab, _, b in pieces if fab == 'organza' and b == 'train']
                        self.assertEqual(len(tails), 2)
                        self.assertLess(tails[0][:, 0].max(), -.02)
                        self.assertGreater(tails[1][:, 0].min(), .02)
                        self.assertGreater(tails[0][:, 1].min() - tails[1][:, 1].min(), .025)
                        leaves = [m['p'] for m, fab, _, _ in pieces if fab == 'embroidery']
                        self.assertGreater(np.ptp(np.vstack(leaves)[:, 1]), .20)
                    if code == '021x':
                        rear = [m['p'] for m, fab, _, b in pieces
                                if fab in ('satin', 'chiffon') and b == 'train']
                        self.assertEqual(len(rear), 2)
                        for tier in rear:
                            self.assertLess(tier[:, 0].min(), -.10)
                            self.assertGreater(tier[:, 0].max(), .10)
                            self.assertLess(tier[:, 2].max(), -.02)
                        self.assertGreater(rear[1][:, 1].min() - rear[0][:, 1].min(), .12)
                    if code == '090y':
                        facing = [m['p'] for m, fab, dye, b in pieces
                                  if (fab, dye, b) == ('satin', '17141a', 'dress')]
                        self.assertEqual(len(facing), 2)
                        for p in facing:
                            self.assertGreater(np.ptp(p[:, 1]), .58)
                            self.assertGreater(p[:, 0].max(), .016)
                            self.assertLess(p[:, 0].min(), -.016)
                    if code != '021':
                        sleeves = [m['p'] for m, _, _, b in pieces
                                   if b == 'fit' and np.abs(m['p'][:, 0]).max() > .31]
                        self.assertEqual(len(sleeves), 2)
                        for p in sleeves:
                            depth = (1.45 - .93*np.abs(p[:, 0]) - p[:, 1])/np.hypot(1., .93)
                            if code == '021x':
                                self.assertGreater(depth.max(), .125)
                            else:
                                self.assertLess(depth.max(), .064)
                    print(f'{code} LOD{lod}: {verts}v/{tris}t')
            self.assertLessEqual(len(pairs), 8)

    @unittest.skipUnless(find_spec('bpy'), 'run through Blender to test the native exporter')
    def test_real_blender_export_binding_clearance_and_opaque_shadow_input(self):
        import bpy
        from mathutils.bvhtree import BVHTree
        from blender_outfit import export

        body = self.body
        body_tree = BVHTree.FromPolygons(body['p'].tolist(), body['f'].tolist(), all_triangles=True)
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            np.savez(work/'body.npz', **body, names=_NAMES, slots=np.arange(len(_NAMES)))
            for code, build in self.builds.items():
                export(work, code)
                for lod in range(5):
                    pieces = build(body, lod)
                    opaque_faces = 0
                    trees = []
                    with np.load(work/f'{lod}.npz') as saved:
                        np.testing.assert_array_equal(saved['materials'],
                                                      [(a, b) for _, a, b, _ in pieces])
                        for k, (_, fabric, _, mode) in enumerate(pieces):
                            with self.subTest(code=code, lod=lod, piece=k):
                                mesh = {a: saved[f'{k}_{a}'] for a in ('p', 'n', 'uv', 'f')}
                                p, f = mesh['p'], mesh['f']
                                j, w = saved[f'{k}_j'], saved[f'{k}_w']
                                self._geometry(mesh)
                                self.assertEqual(j.shape, (len(p), 4))
                                self.assertEqual(w.shape, j.shape)
                                self.assertTrue(np.all((j >= 0) & (j < len(_NAMES))))
                                self.assertTrue(np.all(w >= 0))
                                np.testing.assert_allclose(w.sum(1), 1, atol=1e-6)
                                if mode == 'train':
                                    self.assertTrue(set(j[w > 0]) <= {0, 3, 4})
                                if mode == 'dress':
                                    self.assertTrue({2, 3, 4} <= set(j[w > 0]))
                                if mode == 'fit' and np.abs(p[:, 0]).max() > .31:
                                    self.assertEqual(set(j[w > 0]),
                                                     {5, 6} if p[:, 0].mean() > 0 else {7, 8})
                                if fabric not in _SHEER:
                                    opaque_faces += len(f)
                                native = bpy.data.meshes.new('Synthetic Nocturne fitting')
                                try:
                                    native.from_pydata(p.tolist(), [], f.tolist())
                                    self.assertFalse(native.validate())
                                finally:
                                    bpy.data.meshes.remove(native)
                                cloth = BVHTree.FromPolygons(
                                    p.tolist(), f.tolist(), all_triangles=True)
                                trees.append(cloth)
                                self.assertEqual(len(body_tree.overlap(cloth)), 0,
                                                 'cloth triangles intersect the static fitting stand')
                    self.assertGreater(opaque_faces, 0)
                    if len(trees) == len(pieces):
                        for a, b in _SEAMS[code]:
                            with self.subTest(code=code, lod=lod, seam=(a, b)):
                                self.assertTrue(trees[a].overlap(trees[b]),
                                                'intended seam became detached')


if __name__ == '__main__':
    unittest.main(argv=[__file__], verbosity=2)
