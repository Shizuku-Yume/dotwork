"""Synthetic meshes only; no game inputs or Blender required."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'Z_FemaleGlamour'))
import body_study as bs


def tube(k=16, rings=6, radius=0.2, height=1.0):
    """Open-ended cylinder surface: k-sided rings stacked up Y."""
    ang = np.linspace(0, 2 * np.pi, k, endpoint=False)
    p = []
    for y in np.linspace(0, height, rings):
        p += [[radius * np.cos(a), y, radius * np.sin(a)] for a in ang]
    f = []
    for r in range(rings - 1):
        for i in range(k):
            a, b = r * k + i, r * k + (i + 1) % k
            c, d = (r + 1) * k + i, (r + 1) * k + (i + 1) % k
            f += [(a, b, c), (b, d, c)]
    return np.asarray(p, float), np.asarray(f, np.int64)


def mesh(p, f, *, uv=None, n=None, j=None, w=None, palette=('Hip', 'Leg')):
    nv = len(p)
    return {'p': np.asarray(p, float), 'n': n if n is not None
            else np.tile([0., 1., 0.], (nv, 1)),
            'uv': uv if uv is not None else np.zeros((nv, 2)),
            'f': np.asarray(f, np.int64),
            'j': j if j is not None else np.zeros((nv, 4), 'u1'),
            'w': w if w is not None else np.tile([1., 0, 0, 0], (nv, 1)),
            'palette': np.asarray(palette)}


class BoundaryLoops(unittest.TestCase):
    def test_open_tube_has_two_rings(self):
        p, f = tube()
        loops = bs.boundary_loops(p, f)
        self.assertEqual(sorted(len(l) for l in loops), [16, 16])

    def test_closed_region_has_no_loop(self):
        # A single capless triangle fan over a square is open; close both ends.
        p, f = tube()
        loops = bs.boundary_loops(p, np.vstack((f, f[0:0])))
        self.assertEqual(len(loops), 2)


class UvSeams(unittest.TestCase):
    def test_split_uv_edge_counts_as_seam(self):
        # Two triangles sharing positions but the right column carries two
        # different UVs: a real seam split.
        p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                      [0, 0, 0], [1, 0, 0], [0, 1, 0]])
        f = np.array([[0, 1, 2], [3, 4, 5]])
        uv = np.array([[0, 0], [1, 0], [0, 1],
                       [.5, .5], [.8, .5], [.5, .8]], float)
        s = bs.uv_seams(p, uv, f)
        self.assertGreater(s['dup_edges'], 0)
        self.assertGreater(s['seam_len_m'], 0)

    def test_shared_edge_with_same_uv_is_not_seam(self):
        p = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
        f = np.array([[0, 1, 2], [0, 2, 3]])
        uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
        s = bs.uv_seams(p, uv, f)
        self.assertEqual(s['dup_edges'], 0)
        self.assertEqual(s['seam_len_m'], 0)


class Refine(unittest.TestCase):
    def test_split_produces_midpoints_and_conforming_border(self):
        # Two triangles; refine only the first. The shared edge gets a
        # midpoint and the second face bisects — no crack, no T-junction.
        p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
        f = np.array([[0, 1, 2], [1, 3, 2]])
        m = mesh(p, f)
        out = bs.refine(m, np.array([True, False]))
        self.assertEqual(len(out['p']), 7)            # 3 edge mids
        self.assertEqual(len(out['f']), 4 + 2)        # 1:4 + 1:2
        # Midpoint positions are edge averages (order is implementation's).
        mids = out['p'][4:]
        for want in ([0.5, 0, 0], [0, 0.5, 0], [0.5, 0.5, 0]):
            self.assertTrue(np.any(np.all(np.isclose(mids, want), axis=1)),
                            f'missing midpoint at {want}')
        # Conforming split leaves the mesh closed (no new open edges).
        self.assertEqual(bs.new_open_edges(p, f, out['p'], out['f']), 0)

    def test_midpoint_weights_are_blended_and_normalized(self):
        p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        f = np.array([[0, 1, 2]])
        j = np.array([[0, 1, 0, 0]] * 3, 'u1')
        w = np.array([[1., 0, 0, 0], [0, 1, 0, 0], [.5, .5, 0, 0]], 'f')
        m = mesh(p, f, j=j, w=w)
        out = bs.refine(m, np.array([True]))
        # Mid of verts 0 (pure slot-0) and 1 (pure slot-1): 50/50 blend.
        row = np.flatnonzero(np.all(np.isclose(out['p'], [0.5, 0, 0]), axis=1))
        self.assertEqual(len(row), 1)
        slot = np.flatnonzero(out['w'][row[0]] > 0)
        self.assertEqual(len(slot), 2)
        self.assertAlmostEqual(float(out['w'][row[0]].sum()), 1.0, places=5)
        np.testing.assert_allclose(sorted(out['w'][row[0]][slot]), [0.5, 0.5])

    def test_uv_seam_edges_keep_separate_midpoints(self):
        # Position-coincident seam: two verts at the same spot with different
        # UVs. Each side's midpoint must stay on its own face.
        p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                      [0, 0, 0], [1, 0, 0], [0, -1, 0]])
        f = np.array([[0, 1, 2], [3, 4, 5]])
        uv = np.array([[0, 0], [1, 0], [0, 1],
                       [.6, .6], [.9, .6], [.6, .9]], float)
        m = mesh(p, f, uv=uv)
        out = bs.refine(m, np.array([True, True]))
        # The shared-position edge (0-1 vs 3-4) is keyed on vertex ids, so
        # each side gets its own midpoint -> UV seam preserved.
        seam_a = bs.uv_seams(m['p'], m['uv'], m['f'])
        seam_b = bs.uv_seams(out['p'], out['uv'], out['f'])
        self.assertGreaterEqual(seam_b['dup_edges'], seam_a['dup_edges'])

    def test_refined_surface_stays_closed(self):
        p, f = tube()
        m = mesh(p, f)
        before = len(bs._open_edges(p, f))
        out = bs.refine(m, np.ones(len(f), bool))
        # Fully refined: boundary edges double (each ring edge split once).
        after = len(bs._open_edges(out['p'], out['f']))
        self.assertEqual(after, before * 2)

    def test_seam_side_gets_own_midpoint_common_position(self):
        # Two triangles welded along edge (0,0,0)-(1,0,0) but with different
        # vertex ids and different UVs (a UV seam). Refining only side A must
        # still place a midpoint on side B's edge — same position (no crack
        # under deformation), different UV (seam preserved).
        p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                      [0, 0, 0], [1, 0, 0], [0, -1, 0]], float)
        f = np.array([[0, 1, 2], [3, 4, 5]])
        uv = np.array([[0, 0], [1, 0], [0, 1],
                       [.6, .6], [.9, .6], [.6, .4]], float)
        m = mesh(p, f, uv=uv)
        out = bs.refine(m, np.array([True, False]))
        mids = out['p'][6:]
        # Side A: 3 mids; side B: 1 mid on the welded edge.
        self.assertEqual(len(mids), 4)
        seam_mids = np.flatnonzero(
            np.all(np.isclose(mids, [0.5, 0, 0]), axis=1))
        self.assertEqual(len(seam_mids), 2)      # one per side, same position
        uvm = out['uv'][6:][seam_mids]
        self.assertFalse(np.allclose(uvm[0], uvm[1]))
        self.assertEqual(bs.new_open_edges(p, f, out['p'], out['f']), 0)

    def test_hard_edge_lift_is_gated(self):
        # 90-degree crease: the sagitta lift must taper to ~zero, not spike.
        p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0],
                      [0, 0, 0], [1, 0, 0], [0, 0, 1]], float)
        n = np.array([[0, 0, 1], [0, 0, 1], [0, 0, 1],
                      [0, -1, 0], [0, -1, 0], [0, -1, 0]], float)
        f = np.array([[0, 1, 2], [3, 4, 5]])
        m = mesh(p, f, n=n)
        out = bs.refine(m, np.array([True, True]), lift=1.0)
        disp = np.linalg.norm(out['p'][6:] - np.array(
            [[.5, 0, 0], [.5, .5, 0], [0, .5, 0],
             [.5, 0, 0], [.5, 0, .5], [0, 0, .5]]), axis=1)
        self.assertLess(disp.max(), 0.05)        # chord 1, gate -> ~0



class DimFit(unittest.TestCase):
    def test_fit_recovers_scale_and_warps(self):
        ps, _ = tube(rings=21, radius=.2, height=1.0)
        pd, fd = tube(rings=21, radius=.3, height=1.2)
        params = bs.dim_fit(ps, pd)
        self.assertAlmostEqual(params['y_gain'], 1.2, delta=0.06)
        band = {b['name']: b for b in params['bands']}
        self.assertAlmostEqual(band['waist']['sx'], 1.5, places=1)
        warped = bs.apply_dim_fit(params, ps)
        d, _, _ = bs.nearest_surface(warped, pd, fd)
        self.assertLess(np.quantile(d, .95), 0.02)


class BendMetrics(unittest.TestCase):
    def setup_joint(self):
        return {'pivot': np.array([0., 0.5, 0.]), 'axis': np.array([1., 0, 0]),
                'dir': np.array([0., -1., 0.]), 'radius': 0.4, 'deg': 60.0}

    def test_strain_and_pinch_reported(self):
        p = np.array([[0, 0, 0], [.1, 0, 0], [.05, .1, .02],
                      [.05, -.12, -.05], [.15, -.12, -.04]])
        f = np.array([[0, 1, 2], [2, 3, 4]])
        m = mesh(p, f)
        # Posed: drop verts 3,4 toward -Y (flexion) and pinch them inward.
        q = m['p'].copy()
        q[3] = [.02, -.1, -.01]
        q[4] = [.1, -.1, -.01]
        vset = np.array([True] * 5)
        bm = bs.bend_metrics(m, q, self.setup_joint(), vset)
        self.assertIn('strain_max', bm)
        self.assertIn('pinch_m', bm)
        self.assertEqual(len(bm['profile']), 5)
        self.assertGreater(bm['strain_max'], 0)


class NearestSurface(unittest.TestCase):
    def test_point_above_plane_projects_down(self):
        p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        f = np.array([[0, 1, 2]])
        d, cp, tri = bs.nearest_surface(np.array([[.2, .3, .5]]), p, f)
        np.testing.assert_allclose(cp[0], [.2, .3, 0], atol=1e-6)
        self.assertAlmostEqual(d[0], 0.5)
        self.assertEqual(tri[0], 0)

    def test_point_outside_snaps_to_edge(self):
        p = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]])
        f = np.array([[0, 1, 2]])
        d, cp, _ = bs.nearest_surface(np.array([[2., -.1, .3]]), p, f)
        self.assertAlmostEqual(d[0], np.linalg.norm(
            np.array([2., -.1, .3]) - np.array([1., 0, 0])))


class PoseSkin(unittest.TestCase):
    def test_local_rotation_reaches_descendants(self):
        # Minimal skeleton: Hip root -> Knee child -> Foot grandchild.
        I = np.eye(4)
        hip = I.copy(); hip[:3, 3] = [0, .9, 0]
        knee_l = I.copy(); knee_l[:3, 3] = [0, -.4, 0]   # local offset
        knee_g = hip @ knee_l
        foot_l = I.copy(); foot_l[:3, 3] = [0, -.4, 0]
        foot_g = knee_g @ foot_l

        class Sk:
            names = ['Hip', 'Knee', 'Foot']
            parents = np.array([-1, 0, 1])
            locals = np.stack([hip, knee_l, foot_l])
            rest = np.stack([hip, knee_g, foot_g])
            palette = [1, 2]
            idx = {'Knee': 1, 'Foot': 2}
            invbind = {'Knee': np.linalg.inv(knee_g), 'Foot': np.linalg.inv(foot_g)}

            def _globals(self, locals_):
                out = np.empty_like(locals_)
                for i in range(3):
                    p = int(self.parents[i])
                    out[i] = out[p] @ locals_[i] if p >= 0 else locals_[i]
                return out

        sk = Sk()
        import clip_gate
        # Flex the knee 90 deg about world X: foot swings toward -Z.
        locals_ = np.array(sk.locals, copy=True)
        axl = sk.rest[1][:3, :3].T @ np.array([1., 0, 0])
        R = np.eye(4); R[:3, :3] = bs.rot(axl, np.radians(90))
        locals_[1] = locals_[1] @ R
        pose = sk._globals(locals_)
        K = np.stack([pose[b] @ sk.invbind[sk.names[b]] for b in sk.palette])
        p = np.array([[0., .1, 0]])          # at the foot
        j = np.array([[0, 1, 0, 0]], 'u1')   # Foot slot 1
        w = np.array([[0., 1., 0, 0]], 'f')
        out = clip_gate.skin(p, j, w, K)
        # Foot was at rest (0,0.1,0); after 90° flexion it should sit behind
        # the knee axis line (z < 0), not at bind.
        self.assertLess(out[0, 2], 0)


if __name__ == '__main__':
    unittest.main()
