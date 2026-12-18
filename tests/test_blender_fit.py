"""Synthetic garment strips only. Run in Blender 4.5 or unittest (NumPy subset)."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from blender_fit import fit, refit, resize


def panels():
    points, faces, normals, slots, weights = [], [], [], [], []
    palette = ["Jnt_C_Hip", "Jnt_L_Arm", "Jnt_R_Arm", "Jnt_L_Twist", "Jnt_R_Twist"]
    for side, arm in ((-1, 1), (1, 2)):
        start = len(points)
        for row, y in enumerate((0., .58, .82, 1.)):
            for z in (-.12, 0., .12):
                points.append([side * (.18 + .015*y - .5*z*z), y, z])
                normals.append([side, -.015, z])
                slots.append([arm, arm+2, 0, 0])
                # The cuff is 100% twist. Transfer to the legal neighbour,
                # not Hip or the opposite arm. Other rows retain Hip weight.
                weights.append([.25, .55, .2, 0] if row < 2 else [0., 1., 0., 0.])
        for row in range(3):
            for col in range(2):
                i = start + 3*row + col
                faces.extend([[i, i+3, i+1], [i+3, i+4, i+1]])
    return dict(p=np.array(points), n=np.array(normals), f=np.array(faces),
                uv=np.zeros((len(points), 2)), j=np.array(slots, dtype="u1"),
                w=np.array(weights, dtype="f"), palette=np.array(palette))


def anchor(body, tri, bary):
    return np.einsum("ij,ijk->ik", bary, body["p"][body["f"][tri]])


def outer(body, tri):
    abc = body["p"][body["f"][tri]]
    n = np.cross(abc[:, 1]-abc[:, 0], abc[:, 2]-abc[:, 0])
    n *= np.sign(n[:, 0] * abc[:, 0, 0])[:, None]
    return n / np.linalg.norm(n, axis=1, keepdims=True)


class GarmentFit(unittest.TestCase):
    @unittest.skipUnless(find_spec("bpy"), "fit requires Blender BVH")
    def test_inner_strip_loose_fold_and_split_seam(self):
        body = panels()
        palette = np.array(["Jnt_R_Arm", "Jnt_C_Hip", "Jnt_L_Arm"])
        tri = np.array([0, 12, 8, 20, 20])
        bary = np.tile([.25, .375, .375], (len(tri), 1))
        base, n = anchor(body, tri, bary), outer(body, tri)
        p = base + np.array([-.001, -.001, .030, .030, .030])[:, None] * n
        q, j, w, faces, coeff = fit(p, body, palette)
        np.testing.assert_array_equal(faces, tri)
        np.testing.assert_allclose(coeff, bary, atol=3e-6)
        np.testing.assert_allclose(q[:2], base[:2] + .003*n[:2], atol=1e-8)
        np.testing.assert_array_equal(q[2:], p[2:])
        np.testing.assert_array_equal(q[-1], q[-2])
        self.assertEqual(j.dtype, np.uint8)
        self.assertEqual(j.shape, (5, 4))
        self.assertEqual(w.shape, j.shape)
        np.testing.assert_allclose(w.sum(axis=1), 1.)
        dense = np.array([np.bincount(idx, amt, minlength=3) for idx, amt in zip(j,w)])
        np.testing.assert_allclose(dense, [[0,.2,.8], [.8,.2,0], [0,0,1], [1,0,0], [1,0,0]], atol=1e-6)

        # Bend the upper rows 60 degrees while fixing the lower rows.
        angle = np.pi / 3
        R = np.array([[np.cos(angle), -np.sin(angle), 0],
                      [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
        target = body["p"].copy()
        upper = target[:, 1] >= .82
        pivot = np.array([0., .82, 0.])
        target[upper] = (target[upper] - pivot) @ R.T + pivot
        corrected = refit(q, body, target, faces, coeff)
        np.testing.assert_allclose(corrected[:2], q[:2], atol=1e-8)
        np.testing.assert_allclose(corrected[2:], (q[2:] - pivot) @ R.T + pivot, atol=1e-8)
        self.assertGreater(np.linalg.norm(corrected[2] - q[2]), .1)
        np.testing.assert_array_equal(corrected[-1], corrected[-2])

        # On the hinge face, blending the two joint transforms on the cloth
        # penetrates; transporting its stored offset restores the 12 mm gap.
        hinge, b = [4], np.array([[.2,.5,.3]])
        cloth = anchor(body, hinge, b) + .012 * outer(body, hinge)
        alpha = (b * upper[body["f"][hinge]]).sum()
        naive = (1-alpha)*cloth + alpha*((cloth-pivot) @ R.T + pivot)
        fixed = refit(cloth, body, target, hinge, b)
        at = anchor({**body, "p":target}, hinge, b)
        v = target[body["f"][4]]
        normal = -np.cross(v[1]-v[0], v[2]-v[0])
        normal /= np.linalg.norm(normal)
        self.assertLess(((naive-at) @ normal).item(), -.010)
        np.testing.assert_allclose((fixed-at) @ normal, .012)

    @unittest.skipUnless(find_spec("bpy"), "fit requires Blender BVH")
    def test_unblended_missing_joint_and_four_weight_cap(self):
        body = panels()
        # No co-weights for Twist anywhere. Infer its local same-side support.
        body["w"][:6] = body["w"][12:18] = [1,0,0,0]
        tri = np.array([8,20])
        p = anchor(body, tri, np.tile([.2,.4,.4], (2,1)))
        _, j, w, _, _ = fit(p, body, body["palette"][:3])
        np.testing.assert_array_equal(j[:, 0], [1,2])
        np.testing.assert_array_equal(w[:, 0], 1.)

        # Interpolating the three vertices yields >4 influences before truncation.
        idx = body["f"][0]
        body["j"][idx] = [[0,1,2,3],[1,2,3,4],[2,3,4,0]]
        body["w"][idx] = [.5,.25,.15,.1]
        b = np.array([[.2,.3,.5]])
        _, j, w, _, _ = fit(anchor(body, [0], b), body, body["palette"])
        mix = np.bincount(body["j"][idx].ravel(), (b.T * body["w"][idx]).ravel())
        keys = np.argsort(-mix)[:4]
        np.testing.assert_array_equal(j[0], keys)
        np.testing.assert_allclose(w[0], mix[keys] / mix[keys].sum(), atol=1e-6)

    def test_size_bands_and_boundary_overhang(self):
        body = panels()
        p = body["p"]
        target = resize(p, shoulders=1.2, waist=.9, height=1.1)
        np.testing.assert_allclose(target[p[:,1]==.82, 0], 1.2*p[p[:,1]==.82, 0])
        np.testing.assert_allclose(target[p[:,1]==.58, 0], .9*p[p[:,1]==.58, 0])
        np.testing.assert_allclose(target[:,1], 1.1*p[:,1])
        tri, bary = [0, 20], np.array([[1.,0,0], [0,.5,.5]])
        a, n = anchor(body, tri, bary), outer(body, tri)
        edge = p[body["f"][tri, 1]] - p[body["f"][tri, 0]]
        edge /= np.linalg.norm(edge, axis=1, keepdims=True)
        q = a + .016*n - .012*edge
        moved = refit(q, body, target, tri, bary)
        resized = {**body, "p": target}
        offset = moved - anchor(resized, tri, bary)
        np.testing.assert_allclose((offset * outer(resized, tri)).sum(1), .016)
        np.testing.assert_allclose(np.linalg.norm(offset, axis=1), .020)
        np.testing.assert_allclose(refit(moved, resized, p, tri, bary), q)


if __name__ == "__main__":
    unittest.main(argv=[__file__])
