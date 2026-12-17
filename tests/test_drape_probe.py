"""Failure paths of the drape gate on synthetic meshes; no game data."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Z_FemaleGlamour'))
import drape_probe as dp
import couture_panels


PALETTE = np.array(['Jnt_C_Hip', 'Jnt_L_Leg1', 'Jnt_L_Foot', 'Jnt_R_Leg1'])
PIVOTS = {'L': np.array([0., .9, 0.]), 'R': np.array([0., .9, 0.])}


def skinned(p, f, weights):
    """Mesh dict: each row of weights is (hip, left leg, right leg)."""
    j = np.zeros((len(p), 4), 'u1')
    w = np.zeros((len(p), 4), 'f4')
    for i, (hip, left, right) in enumerate(weights):
        j[i] = (0, 1, 3, 0)
        w[i] = (hip, left, right, 0)
    return dict(p=np.asarray(p, 'f4'), f=np.asarray(f), j=j, w=w,
                uv=np.zeros((len(p), 2), 'f4'), palette=PALETTE)


def grid_panel(cols=4, rows=4):
    """Two-layer panel in the generated layout, hung from the v-min chart row."""
    u, v = np.meshgrid(np.linspace(-.1, .1, cols), np.linspace(1., .7, rows))
    outer = np.stack((u, v, np.zeros_like(u)), -1).reshape(-1, 3)
    lining = outer + (0., 0., .0012)
    faces = couture_panels._topology(outer.reshape(rows, cols, 3))
    p = np.vstack((outer, lining)).astype('f4')
    uv = np.meshgrid(np.linspace(.6, .9, cols), np.linspace(.55, .8, rows))
    uv = np.tile(np.stack(uv, -1).reshape(-1, 2), (2, 1)).astype('f4')
    return dict(p=p, f=faces, uv=uv)


class Solver(unittest.TestCase):
    def test_relax_rejects_zero_length_edge(self):
        p = np.array([[0., 0, 0], [0, 0, 0], [0, .01, 0]])
        with self.assertRaises(ValueError):
            dp.relax(p, np.array([[0, 1, 2]]), np.array([1, 1, 0], bool))

    def test_relax_moves_only_free_vertices(self):
        p = np.array([[0., .1, 0], [.1, .1, 0], [0, 0, 0], [.1, 0, 0]])
        f = np.array([[0, 2, 1], [1, 2, 3]])
        sag = dp.relax(p, f, np.array([1, 1, 0, 0], bool))
        np.testing.assert_array_equal(sag[:2], p[:2])
        self.assertTrue((sag[2:, 1] < p[2:, 1]).all())
        self.assertTrue(np.isfinite(sag).all())

    def test_zero_degree_swing_is_identity(self):
        data = skinned([[0, .5, 0], [0, .4, 0]], [[0, 1, 0]],
                       [(1, 0, 0), (0, 1, 0)])
        np.testing.assert_array_equal(dp.swing(data, PIVOTS, 0), data['p'])

    def test_swing_moves_only_leg_weighted_vertices(self):
        data = skinned([[0, .5, 0], [0, .4, 0], [0, .4, 0]],
                       [[0, 1, 2], [0, 2, 1]], [(1, 0, 0), (0, 1, 0), (0, 0, 1)])
        for deg in (25., -25.):
            q = dp.swing(data, PIVOTS, deg)
            self.assertEqual(q[0].tolist(), data['p'][0].tolist())
            self.assertGreater(np.linalg.norm(q[1] - q[2]), 0)


class GateVerdicts(unittest.TestCase):
    def probe(self, data, level=0):
        failures = []
        lod = dp._probe(data, PIVOTS, level, failures)
        return lod, failures

    def test_seam_gap_over_limit_fails(self):
        # Two coincident vertices skinned to opposite legs open a wide seam.
        data = skinned([[0, .4, 0], [0, .4, 0], [.01, .3, 0]],
                       [[0, 1, 2]], [(0, 1, 0), (0, 0, 1), (0, .5, .5)])
        lod, failures = self.probe(data)
        self.assertTrue(any('seam gap' in s for s in failures))
        self.assertGreater(lod['seam_gap_mm'], dp.SEAM_GAP_LIMIT_MM)

    def test_nonfinite_rest_positions_fail_without_crashing(self):
        data = skinned([[0, np.nan, 0], [0, .4, 0]], [[0, 1, 0]],
                       [(1, 0, 0), (0, 1, 0)])
        lod, failures = self.probe(data)
        self.assertTrue(any('nonfinite' in s for s in failures))
        self.assertIsNone(lod['seam_gap_mm'])
        json.dumps(lod)

    def test_garment_without_motion_fails(self):
        data = skinned([[0, .5, 0], [0, .4, 0]], [[0, 1, 0]],
                       [(1, 0, 0), (1, 0, 0)])
        lods, failures, review = [], [], []
        for level in range(dp.LODS):
            lods.append(dp._probe(data, PIVOTS, level, failures))
        dp._motion_verdict(lods, failures, review)
        self.assertTrue(any('no motion' in s for s in failures))
        self.assertFalse(review)

    def test_partial_motion_is_a_review_not_a_failure(self):
        still = skinned([[0, .5, 0], [0, .4, 0]], [[0, 1, 0]],
                        [(1, 0, 0), (1, 0, 0)])
        loose = skinned([[0, .5, 0], [0, .4, 0]], [[0, 1, 0]],
                        [(1, 0, 0), (0, 1, 0)])
        lods, failures, review = [], [], []
        for level in range(dp.LODS):
            lods.append(dp._probe(loose if level else still, PIVOTS, level, failures))
        dp._motion_verdict(lods, failures, review)
        self.assertFalse(failures)
        self.assertEqual(len(review), 1)
        self.assertIn('LOD0', review[0])

    def test_strain_regression_and_quiet_change(self):
        lods = [{'lod': 0, 'strain_pct': {'forward': 4., 'back': 1.02}},
                {'lod': 1, 'strain_pct': {'forward': .30, 'back': None}}]
        base = [{'lod': 0, 'strain_pct': {'forward': 1., 'back': 1.}},
                {'lod': 1, 'strain_pct': {'forward': .31, 'back': .2}}]
        review = []
        dp._compare(lods, base, review)
        self.assertEqual(len(review), 1)
        self.assertIn('forward', review[0])
        self.assertEqual(lods[0]['baseline_strain_pct']['back'], 1.)

    def test_strain_needs_both_relative_and_absolute_growth(self):
        base = [{'strain_pct': {'forward': 4., 'back': .2}}]
        lods = [{'lod': 0, 'strain_pct': {'forward': 5.1, 'back': .6}}]
        review = []
        dp._compare(lods, base, review)
        self.assertEqual(len(review), 1)
        self.assertIn('forward',review[0])


class SagPanel(unittest.TestCase):
    def test_empty_chart_region_is_reviewed_not_raised(self):
        data = grid_panel()
        data['uv'][:] = .1
        failures, review = [], []
        self.assertIsNone(dp._panel(data, '041', failures, review))
        self.assertFalse(failures)
        self.assertEqual(len(review), 1)
        self.assertIn('unsupported sag panel layout', review[0])

    def test_wrong_island_size_is_reviewed(self):
        data = grid_panel()
        data['f'] = data['f'][:1]
        failures, review = [], []
        self.assertIsNone(dp._panel(data, '041', failures, review))
        self.assertFalse(failures)
        self.assertTrue(any('vertices' in s for s in review))

    def test_lining_not_last_half_is_reviewed(self):
        cols, rows = couture_panels._GRID[0]
        data = grid_panel(cols, rows)
        n = len(data['p']) // 2
        order = np.arange(0, 2 * n).reshape(2, -1).T.ravel()
        data['p'], data['uv'] = data['p'][order], data['uv'][order]
        remap = np.empty_like(order)
        remap[order] = np.arange(len(order))
        data['f'] = remap[data['f']]
        failures, review = [], []
        self.assertIsNone(dp._panel(data, '041', failures, review))
        self.assertFalse(failures)
        self.assertTrue(any('pairing' in s for s in review))

    def test_generated_layout_sags_and_anchors(self):
        cols, rows = couture_panels._GRID[0]
        data = grid_panel(cols, rows)
        failures, review = [], []
        panel = dp._panel(data, '041', failures, review)
        self.assertFalse(failures)
        self.assertFalse(review)
        self.assertEqual(panel['vertices'], cols * rows)
        self.assertEqual(panel['pinned'], cols)
        self.assertEqual(panel['anchor_error_mm'], 0.)
        self.assertGreater(panel['displacement_mm'], 0.)
        json.dumps(panel)


if __name__ == '__main__':
    unittest.main()
