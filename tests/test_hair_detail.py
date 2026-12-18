"""Synthetic two-layer hair cards. Numerical LBS pose, no game/animation files."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from hair_detail import enhance


def sample():
    # Each sheet is slightly curved. The layers don't share vertices and
    # have different weights on the same pair of hair bones.
    sheet = np.array([
        [-.021, .12, .003], [.021, .12, .003],
        [-.022, .067, .009], [.024, .065, .014],
        [-.020, .018, .020], [.019, .019, .024],
    ], dtype=np.float32)
    p = np.concatenate((sheet, sheet+[.003, .004, -.012])).astype(np.float32)
    uv = np.tile(np.array([
        [.12, .06], [.88, .06], [.12, .48], [.88, .48], [.12, .88], [.88, .88],
    ], dtype=np.float32), (2, 1))
    first = np.array([[0, 2, 1], [1, 2, 3], [2, 4, 3], [3, 4, 5]], dtype=np.int32)
    f = np.concatenate((first, first+6))
    n = np.tile(np.array([0., .13, .991513], dtype=np.float32), (12, 1))
    j = np.tile(np.array([0, 1, 2, 0], dtype=np.uint8), (12, 1))
    dense = [[.86, .11, .03], [.92, .03, .05], [.45, .44, .11],
             [.33, .14, .53], [.16, .76, .08], [.11, .19, .70],
             [.81, .16, .03], [.88, .02, .10], [.39, .46, .15],
             [.25, .18, .57], [.20, .66, .14], [.17, .15, .68]]
    w = np.column_stack((dense, np.zeros(12))).astype(np.float32)
    rgba = np.zeros((156, 196, 4), dtype=np.uint8)
    rgba[4:-4, 18:-18] = (158, 158, 158, 255)
    return dict(p=p, n=n, uv=uv, f=f, j=j, w=w,
                palette=np.asarray(["head", "hair.left", "hair.right"])), rgba


def dense_weights(j, w, count=3):
    dense = np.zeros((len(j), count))
    np.add.at(dense, (np.arange(len(j))[:, None], j), w)
    return dense


def pose(mesh, signed_degrees):
    p, weights = mesh["p"], dense_weights(mesh["j"], mesh["w"])
    pivot = np.array([0, .093, .005])
    result = weights[:, 0, None]*p
    for i, degrees in enumerate(signed_degrees, 1):
        a = np.deg2rad(degrees)
        c, s = np.cos(a), np.sin(a)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])
        result += weights[:, i, None]*((p-pivot)@rot.T+pivot)
    return result


class HairDetailTests(unittest.TestCase):
    def test_new_atlas_preserves_source_and_antialiases_along_uv_flow(self):
        data, rgba = sample()
        original = {k: v.copy() for k, v in data.items()}
        original_rgba = rgba.copy()
        mesh, atlas = enhance(data, rgba)
        self.assertEqual((atlas.dtype, atlas.shape), (np.dtype('uint8'), (156, 236, 4)))
        for key in original:
            np.testing.assert_array_equal(data[key], original[key])
            self.assertFalse(np.shares_memory(data[key], mesh[key]))
        np.testing.assert_array_equal(rgba, original_rgba)
        self.assertFalse(np.shares_memory(rgba, atlas))
        texture = atlas[:, 2:198]
        self.assertGreater(texture[136, 48:148, 0].mean(), texture[16, 48:148, 0].mean()+40)
        self.assertTrue(np.any((texture[..., 3] > 0) & (texture[..., 3] < 255)))
        self.assertTrue(np.all(texture[15:142, 24:-24, 3] == 255))
        # The AA treatment leaves dyed RGB even at the edge beside clear pixels.
        self.assertGreater(texture[72, 17, 0], 35)
        region = texture[37:119, 28:169, 0].astype(float)
        self.assertGreater(np.abs(np.diff(region, axis=1)).mean(), 2*np.abs(np.diff(region, axis=0)).mean())
        np.testing.assert_allclose(mesh["uv"][:12, 0]*atlas.shape[1]-2, original["uv"][:, 0]*rgba.shape[1], atol=2.e-5)
        np.testing.assert_array_equal(mesh["uv"][:12, 1], original["uv"][:, 1])
        self.assertTrue(np.all(mesh["uv"][[*range(12, 17), *range(19, 24)], 0] > 200/atlas.shape[1]))
        fiber = atlas[:, 202:234]
        self.assertTrue(np.any(fiber[..., 3] == 0) and np.any(fiber[..., 3] > 200))
        self.assertLess(fiber[-1, :, 3].sum(), fiber[16, :, 3].sum()/4)

    def test_both_layers_grow_live_wisps_with_interpolated_weights_and_follow_pose(self):
        data, rgba = sample()
        mesh, _ = enhance(data, rgba)
        self.assertEqual(len(mesh["p"]), 26)
        self.assertEqual(len(mesh["f"]), 18)
        for key in ("p", "n", "j", "w"):
            np.testing.assert_array_equal(mesh[key][:12], data[key])
        np.testing.assert_array_equal(mesh["f"][[0, 1, 2, 4, 5, 6]], data["f"][[0, 1, 2, 4, 5, 6]])
        np.testing.assert_array_equal(mesh["palette"], data["palette"])
        a, b, c = (mesh["p"][mesh["f"][8:, i]] for i in range(3))
        cross = np.cross(b-a, c-a)
        self.assertGreater(float(np.linalg.norm(cross, axis=1).min()), 1.e-6)
        self.assertTrue(np.all(np.einsum("ij,ij->i", cross, mesh["n"][mesh["f"][8:, 0]]) > 0))
        np.testing.assert_allclose(np.linalg.norm(mesh["n"][12:], axis=1), 1, atol=2.e-6)
        np.testing.assert_allclose(mesh["w"].sum(axis=1), 1, atol=2.e-6)
        self.assertGreaterEqual(mesh["f"].min(), 0)
        self.assertLess(mesh["f"].max(), len(mesh["p"]))
        self.assertLess(mesh["j"].max(), len(mesh["palette"]))

        before, after = pose(mesh, (0, 0)), pose(mesh, (24, 0))
        after_other = pose(mesh, (0, -24))
        opposed = pose(mesh, (24, -19))
        dw = dense_weights(mesh["j"], mesh["w"])
        drifts, tip_moves = [], []
        for k, edge in enumerate(((4, 5), (10, 11))):
            i = 12 + k*7
            a, b = edge
            chord = before[b] - before[a]
            for k_root in (i, i+1):
                seam_twin = k_root + 5
                self.assertNotEqual(mesh["uv"][k_root, 0], mesh["uv"][seam_twin, 0])
                self.assertTrue(np.any(mesh["f"] == seam_twin))
                t = float((before[k_root]-before[a])@chord/(chord@chord))
                self.assertTrue(.40 < t < .65)
                np.testing.assert_allclose(before[k_root], (1-t)*before[a]+t*before[b], atol=2.e-7)
                np.testing.assert_allclose(dw[k_root], (1-t)*dw[a]+t*dw[b], atol=2.e-6)
                for posed in (after, after_other, opposed):
                    drifts.append(float(np.linalg.norm(posed[k_root] - posed[seam_twin])))
            tip_moves.append(float(np.linalg.norm(after[i+4]-before[i+4])))
            self.assertGreater(np.linalg.norm(after_other[i+4]-after[i+4]), .003)
        print(f"two layers, 10 ribbon vertices + 4 UV seam twins: posed edge drift max={1000*max(drifts):.3f} mm; "
              f"tip displacement={', '.join(f'{1000*x:.2f}' for x in tip_moves)} mm")
        self.assertLess(max(drifts), 1.e-7)
        self.assertGreater(min(tip_moves), .002)

    def test_geometrically_shared_split_seams_are_not_new_tips(self):
        data, rgba = sample()
        # Two overlapping UV-split sheets: all would-be tip edges already
        # have a second incident face when found in geometric coordinates.
        data["p"][6:] = data["p"][:6]
        mesh, atlas = enhance(data, rgba)
        self.assertEqual(atlas.shape, rgba.shape)
        np.testing.assert_array_equal(mesh["p"], data["p"])
        np.testing.assert_array_equal(mesh["f"], data["f"])
        np.testing.assert_array_equal(mesh["uv"], data["uv"])
        self.assertFalse(np.array_equal(atlas, rgba))


if __name__ == "__main__":
    unittest.main()
