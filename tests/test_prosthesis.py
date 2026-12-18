"""Synthetic prop-island checks: no game inputs."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import check_surface as surface
from tests.test_surface import body, binary_fixture, part


PROP = 'CD_022x_EvilArm__Mat_Prop'


def spike(x0=-.30, y0=1.0):
    """A small closed tetra plus an open blade: prop-style disconnected parts."""
    tet = np.asarray([[x0, y0, .0], [x0 + .01, y0, .0], [x0, y0 + .01, .0],
                      [x0, y0, .02]], dtype=np.float32)
    blade = np.asarray([[x0 - .2, y0 + .2, .0], [x0 - .19, y0 + .2, .0],
                        [x0 - .2, y0 + .21, .0]], dtype=np.float32)
    return np.vstack((tet[[[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]], blade[None]))


class PropSurfaceTests(unittest.TestCase):
    def test_prop_island_fails_if_merged_but_passes_alone(self):
        merged = surface.check_lod([part('Body', body()), part(PROP, spike())],
                                   ['pelvis', 'knee'], [0, 1, 0])
        self.assertTrue(any('island' in s for s in merged), merged)
        prop = surface.check_lod([part(PROP, spike())], ['pelvis', 'knee'], [0, 1, 0],
                                 surface=False)
        self.assertEqual([], prop)

    def test_prop_open_edges_and_islands_are_by_design(self):
        shards = np.vstack((spike(-.30, 1.0), spike(-.45, 1.2)))
        e = surface.check_lod([part(PROP, shards)], ['pelvis', 'knee'], [0, 1, 0],
                              surface=False)
        self.assertEqual([], e, e)

    def test_zeroed_prop_is_not_a_pass(self):
        nm, xyz, f, idx, w = part(PROP, np.empty((0, 3)))
        e = surface.check_lod([(nm, xyz, f, idx, w)], ['pelvis', 'knee'], [0, 1, 0],
                              surface=False)
        self.assertIn('no live visible triangles', e)

    def test_prop_structural_damage_still_fails(self):
        nm, xyz, f, idx, w = part(PROP, spike())
        w[0, 0] = np.nan
        e = surface.check_lod([(nm, xyz, f, idx, w)], ['pelvis', 'knee'], [0, 1, 0],
                              surface=False)
        self.assertTrue(any('invalid weight' in s for s in e), e)
        nm, xyz, f, idx, w = part(PROP, spike())
        f[-1] = (0, 0, len(xyz))
        e = surface.check_lod([(nm, xyz, f, idx, w)], ['pelvis', 'knee'], [0, 1, 0],
                              surface=False)
        self.assertTrue(any('out of bounds' in s for s in e), e)

    def test_prop_seam_weight_mismatch_still_fails(self):
        nm, xyz, f, idx, w = part(PROP, spike(), pad=False)
        nm2, xyz2, f2, idx2, w2 = part(PROP + '_copy', spike(), flip=True, delta=.03,
                                      pad=False)
        e = surface.check_lod(
            [(nm, xyz, f, idx, w), (nm2, xyz2, f2, idx2, w2)],
            ['pelvis', 'knee'], [0, 1, 0], surface=False)
        self.assertTrue(any('seam weights differ' in s for s in e), e)

    def test_prop_welded_duplicate_faces_are_tolerated(self):
        tris = spike()
        nm, xyz, f, idx, w = part(PROP, np.vstack((tris, tris[:1])))
        e = surface.check_lod([(nm, xyz, f, idx, w)], ['pelvis', 'knee'], [0, 1, 0],
                              surface=False)
        self.assertFalse(any('duplicate face' in s for s in e), e)

    def test_prop_weld_collapse_topology_is_tolerated(self):
        # Coarse prop LODs legitimately collapse spikes into shared edges:
        # three faces on one welded edge must not fail the prop.
        tris = spike()
        extra = np.asarray([[tris[0, 0], tris[0, 1], tris[0, 0] + [.3, .3, .1]]],
                           np.float32)
        nm, xyz, f, idx, w = part(PROP, np.vstack((tris, extra)))
        e = surface.check_lod([(nm, xyz, f, idx, w)], ['pelvis', 'knee'], [0, 1, 0],
                              surface=False)
        self.assertEqual([], e, e)

    def test_body_gap_still_fails_next_to_a_healthy_prop(self):
        e = surface.check_lod([part('Body', body(missing_left=True))],
                              ['pelvis', 'knee'], [0, 1, 0])
        prop = surface.check_lod([part(PROP, spike())], ['pelvis', 'knee'], [0, 1, 0],
                                 surface=False)
        self.assertTrue(any('leg x<0 missing' in s for s in e), e)
        self.assertEqual([], prop)


@unittest.skipIf(importlib.util.find_spec('compression') is None, 'needs standard zstd')
class PackedPropTests(unittest.TestCase):
    def test_packed_prop_checked_separately(self):
        reader = surface.load_reader()
        a = body()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'Character', 'CD', '022x', 'CD_022x.bfres.zst')
            path.parent.mkdir(parents=True)
            path.write_bytes(reader.zstd.compress(binary_fixture([
                ('CD_022x_Body__Mat_Body', [a[::2]] * 5),
                ('CD_022x_Dress__Mat_Dress', [a[1::2]] * 5),
                (PROP, [spike()] * 5),
                ('ShadowModel__Mat_Dress', [a[:1]]),
            ])))
            results = dict(surface.check_model(
                reader.zstd.decompress(path.read_bytes()), reader))
            for lod in range(5):
                self.assertEqual([], results[lod], results[lod])

    def test_packed_zeroed_prop_fails(self):
        reader = surface.load_reader()
        a = body()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'Character', 'CD', '022y', 'CD_022y.bfres.zst')
            path.parent.mkdir(parents=True)
            path.write_bytes(reader.zstd.compress(binary_fixture([
                ('CD_022y_Body__Mat_Body', [a[::2]] * 5),
                ('CD_022y_Dress__Mat_Dress', [a[1::2]] * 5),
                ('CD_022y_EvilArm__Mat_Prop', [np.empty((0, 3))] * 5),
                ('ShadowModel__Mat_Dress', [a[:1]]),
            ])))
            results = dict(surface.check_model(
                reader.zstd.decompress(path.read_bytes()), reader))
            for lod in range(5):
                self.assertTrue(any('EvilArm' in s for s in results[lod]), results[lod])


if __name__ == '__main__':
    unittest.main()
