"""Whole-outfit synthetic bind-pose checks for Aurora, with no game assets."""
from collections import Counter
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from look_010 import build


# Independent analytical torso, dimensions in metres: y, half-width, rear, front.
STATIONS = np.array([
    (.69, .151, -.082, .063), (.75, .162, -.082, .064), (.90, .159, -.115, .073),
    (.95, .158, -.120, .084), (1.00, .139, -.101, .084), (1.05, .108, -.061, .080),
    (1.10, .088, -.054, .087), (1.15, .103, -.071, .099), (1.20, .117, -.085, .137),
    (1.225, .123, -.092, .147), (1.30, .150, -.092, .086), (1.35, .158, -.077, .049),
    (1.38, .067, -.056, .047), (1.48, .062, -.046, .051),
    (1.57, .081, -.066, .069), (1.67, .051, -.045, .055),
])
BUDGETS = ((12455, 15027), (9692, 11270), (6952, 7513), (3757, 3756), (1739, 1502))


def _tube(rings):
    rows, cols, _ = rings.shape
    k = np.arange(rows*cols).reshape(rows, cols)
    a, b = k[:-1], np.roll(k[:-1], -1, axis=1)
    c, d = b+cols, a+cols
    f = np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3)
    return rings.reshape(-1, 3), f


def _section(y):
    return [np.interp(y, STATIONS[:, 0], coord) for coord in STATIONS.T[1:]]


def synthetic_body(include_arms=True):
    a = np.arange(72)*np.pi/36
    s, c = np.sin(a), np.cos(a)
    y = np.unique(np.r_[np.linspace(.69, 1.67, 122), STATIONS[:, 0]])
    rx, rear, front = _section(y)
    rings = np.stack([rx[:, None]*s, np.broadcast_to(y[:, None], (len(y), len(a))),
                      ((front+rear)/2)[:, None] + ((front-rear)/2)[:, None]*c], -1)
    parts = [_tube(rings)]
    for side in (-1, 1):
        leg_y = np.linspace(.065, .725, 34)[:, None]
        shape = np.broadcast_shapes(leg_y.shape, s.shape)
        parts.append(_tube(np.stack([
            side*(.064+.033*(1-leg_y)) + (.025+.067*leg_y)*s,
            np.broadcast_to(leg_y, shape),
            -.014 + (.034+.052*leg_y)*c,
        ], axis=-1)))
        if include_arms:
            # Owner's measured A-pose with circular sections perpendicular to the axis.
            x = np.linspace(.158, .604, 31)[:, None]
            r = np.linspace(.046, .035, len(x))[:, None]
            scale = np.hypot(1, .93)
            parts.append(_tube(np.stack([
                side*(x + r*s*.93/scale),
                1.45-.93*x + r*s/scale,
                -.019 + r*c,
            ], axis=-1)))
    p = np.vstack([p for p, _ in parts])
    f = np.vstack([f+sum(len(p) for p, _ in parts[:i]) for i, (_, f) in enumerate(parts)])
    n = np.zeros_like(p)
    q = p[f]
    cross = np.cross(q[:, 1]-q[:, 0], q[:, 2]-q[:, 0])
    for k in f.T:
        np.add.at(n, k, cross)
    n /= np.linalg.norm(n, axis=1)[:, None]
    uv = np.c_[np.arctan2(p[:, 0], p[:, 2])/(2*np.pi)+.5, p[:, 1]/1.67]
    palette = ["Jnt_C_Hip", "Jnt_L_Arm1", "Jnt_R_Arm1", "Jnt_L_Arm2", "Jnt_R_Arm2"]
    j = np.zeros((len(p), 4), dtype=np.uint8)
    w = np.zeros_like(j, dtype=np.float32)
    w[:, 0] = 1.
    if include_arms:
        # Arm tubes ride their own joints like the real skin: Arm1 upper,
        # Arm2 forearm, blended over the elbow at |x|=.35-.50.
        start = sum(len(q) for q, _ in parts[:3])
        for k, side in enumerate((-1, 1)):
            chunk = parts[3+k][0]
            blend = np.clip((np.abs(chunk[:, 0])-.35)/.15, 0, 1)
            # Exporter convention: +X is the left arm.
            j[start:start+len(chunk), :2] = (2, 4) if side < 0 else (1, 3)
            w[start:start+len(chunk), 0] = 1-blend
            w[start:start+len(chunk), 1] = blend
            start += len(chunk)
    # Match the protocol; synthetic positions and indices only, no packed/saved body.
    return dict(p=p.astype("f"), n=n.astype("f"), uv=uv.astype("f"), f=f.astype("i"),
                j=j, w=w, palette=palette)


def samples(p, f):
    t = p[f]
    return np.concatenate((p, t.mean(1), ((t+np.roll(t, 1, axis=1))*.5).reshape(-1, 3)))


class MorningSwan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = synthetic_body()
        cls.outfits = [build(cls.body, level) for level in range(5)]

    def test_mesh_contract_all_five_levels(self):
        prev_p, prev_f = np.inf, np.inf
        for level, (outfit, (max_p, max_f)) in enumerate(zip(self.outfits, BUDGETS)):
            with self.subTest(level=level):
                self.assertLessEqual(len({(fabric, rgb) for _, fabric, rgb, _ in outfit}), 8)
                total_p = total_f = 0
                for mesh, fabric, rgb, binding in outfit:
                    self.assertRegex(rgb, r"^[0-9A-F]{6}$")
                    self.assertIn(binding, ("fit", "skirt", "train"))
                    self.assertIn(fabric, ("silk", "satin", "organza", "feather", "chiffon"))
                    self.assertEqual(set(mesh), {"p", "n", "uv", "f"})
                    p, n, uv, f = (mesh[k] for k in ("p", "n", "uv", "f"))
                    self.assertEqual(p.shape, (len(p), 3))
                    self.assertEqual(n.shape, p.shape)
                    self.assertEqual(uv.shape, (len(p), 2))
                    self.assertTrue(np.isfinite(p).all())
                    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-6)
                    self.assertTrue(((uv > 0) & (uv < 1)).all())
                    self.assertEqual(f.shape, (len(f), 3))
                    self.assertTrue(np.issubdtype(f.dtype, np.integer))
                    self.assertTrue(((f >= 0) & (f < len(p))).all())
                    self.assertEqual(len(np.unique(f)), len(p))
                    a, b, c = p[f].transpose(1, 0, 2)
                    self.assertGreater(float(abs(np.cross(b-a, c-a)).max(axis=1).min()),
                                       .5/10_000**2)
                    a, b, c = uv[f].transpose(1, 0, 2)
                    d, e = b-a, c-a
                    self.assertGreater(float(abs(d[:, 0]*e[:, 1]-d[:, 1]*e[:, 0]).min()), 1e-9)
                    # Weld the explicit feather UV seams for the manifold check only.
                    _, ix = np.unique(p, axis=0, return_inverse=True)
                    wf = ix.reshape(-1)[f]
                    edges = np.stack((wf, np.roll(wf, -1, axis=1)), axis=-1).reshape(-1, 2)
                    counts = Counter(map(tuple, edges))
                    self.assertTrue(all(v == counts.get((b, a)) == 1 for (a, b), v in counts.items()))
                    self.assertGreater(float(np.linalg.det(p[f].astype(float)).sum()), 0.)
                    total_p += len(p)
                    total_f += len(f)
                self.assertLessEqual(total_p, max_p)
                self.assertLessEqual(total_f, max_f)
                self.assertLess(total_p, prev_p)
                self.assertLess(total_f, prev_f)
                prev_p, prev_f = total_p, total_f

    def test_geometry_clears_synthetic_torso_legs_and_a_pose_arms(self):
        for level, outfit in enumerate(self.outfits):
            without_arms = build(synthetic_body(include_arms=False), level)
            for i, ((mesh, fabric, _, _), (unobstructed, *_)) in enumerate(zip(outfit, without_arms)):
                with self.subTest(level=level, piece=i, fabric=fabric):
                    p, f = mesh["p"], mesh["f"]
                    np.testing.assert_array_equal(p, unobstructed["p"])
                    x, y, z = samples(p, f).T
                    keep = y >= STATIONS[0, 0]
                    rx, rear, front = _section(y[keep])
                    rho = np.hypot(x[keep]/rx, (z[keep]-(front+rear)/2)/((front-rear)/2))
                    if len(rho):
                        self.assertGreater(float(rho.min()), 1.)
                    # Lowering arm points are bounded finite tubes, not infinite axes.
                    scale = np.hypot(1, .93)
                    dx, dy = abs(x)-.158, y-(1.45-.93*.158)
                    foot = (dx-.93*dy)/scale
                    keep = (foot >= 0) & (foot <= (.604-.158)*scale)
                    radius = .046-.011*foot[keep]/((.604-.158)*scale)
                    gap = np.hypot((dy[keep]+.93*dx[keep])/scale, z[keep]+.019)-radius
                    if len(gap):
                        self.assertGreater(float(gap.min()), .003)
                    # Rear tails extend below the lower torso into leg territory.
                    # The independent analytical leg is intentionally slightly wider
                    # than the sampled fixture in its two radial directions.
                    keep = (y >= .065) & (y <= .725)
                    leg = np.hypot((abs(x[keep])-(.064+.033*(1-y[keep])))/(.026+.067*y[keep]),
                                   (z[keep]+.014)/(.035+.052*y[keep]))
                    if len(leg):
                        self.assertGreater(float(leg.min()), 1.)

    def test_design_remains_distinct_at_every_level(self):
        for level, outfit in enumerate(self.outfits):
            with self.subTest(level=level):
                bodice, *skirts = [m["p"] for m, _, _, _ in outfit[:4]]
                self.assertLess(bodice[abs(bodice[:, 2]) < .025, 1].max(), 1.235)
                self.assertGreater(bodice[bodice[:, 2] > .09, 1].max(), 1.25)
                # Hem stations differ and each skirt curves asymmetrically about the centre.
                low = [p[:, 1].min() for p in skirts]
                self.assertLess(low[0]+.010, low[1])
                self.assertLess(low[1]+.010, low[2])
                for p in skirts:
                    left, right = [p[side*p[:, 0] > .085, 1].min() for side in (-1, 1)]
                    self.assertGreater(abs(left-right), .009)
                wing = np.vstack([m["p"] for m, fab, _, _ in outfit if fab == "feather"])
                for side in (-1, 1):
                    for facing in (-1, 1):
                        self.assertGreater(wing[(side*wing[:, 0] > .02) & (facing*wing[:, 2] > .055),
                                                1].max(), 1.23)
                tails = [m["p"] for m, fab, _, _ in outfit if fab == "chiffon"]
                self.assertEqual(len(tails), 2)
                tips = np.array([p[np.argmin(p[:, 1])] for p in tails])
                self.assertLess(tips[0, 0]*tips[1, 0], 0.)
                self.assertTrue((tips[:, 2] < -.16).all())
                self.assertTrue((tips[:, 1] < low[0]-.005).all())

    def test_blender_export_and_static_piece_clearance(self):
        try:
            import bpy
        except ImportError:
            self.skipTest("Run inside headless Blender for the export integration check")
        from mathutils.bvhtree import BVHTree
        from blender_outfit import export

        def tree(p, f):
            return BVHTree.FromPolygons(p.tolist(), f.tolist(), all_triangles=True)

        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            names = ["Jnt_C_Hip", "Jnt_C_Spine1", "Jnt_C_Spine2",
                     "Jnt_L_Leg1Twist", "Jnt_R_Leg1Twist",
                     "Jnt_L_Arm1", "Jnt_R_Arm1", "Jnt_L_Arm2", "Jnt_R_Arm2"]
            np.savez(work/"body.npz", **self.body, names=names, slots=list(range(len(names))))
            export(work, "010")
            body_tree = tree(self.body["p"], self.body["f"])
            for level, outfit in enumerate(self.outfits):
                with self.subTest(level=level), np.load(work/f"{level}.npz") as z:
                    np.testing.assert_array_equal(z["materials"], [(fab, rgb) for _, fab, rgb, _ in outfit])
                    pieces = []
                    for i, (before, fabric, _, _) in enumerate(outfit):
                        p, n, uv, f, j, w = [z[f"{i}_{key}"] for key in ("p", "n", "uv", "f", "j", "w")]
                        mesh = bpy.data.meshes.new("Aurora synthetic export validation")
                        try:
                            mesh.from_pydata(p.tolist(), [], f.tolist())
                            self.assertFalse(mesh.validate())
                            self.assertEqual(len(mesh.polygons), len(f))
                        finally:
                            bpy.data.meshes.remove(mesh)
                        for key, baked in (("n", n), ("uv", uv), ("f", f)):
                            np.testing.assert_array_equal(baked, before[key])
                        self.assertTrue(np.isfinite(p).all())
                        self.assertEqual(j.shape, (len(p), 4))
                        self.assertEqual(w.shape, j.shape)
                        self.assertTrue(((j >= 0) & (j < len(names))).all())
                        self.assertTrue((w >= 0).all())
                        np.testing.assert_allclose(w.sum(1), 1, atol=1e-6)
                        # Arm influences, if the sleeve branch fires, must sit on
                        # the matching arm beyond the shoulder.
                        for side, stem in ((1, "Jnt_L_Arm"), (-1, "Jnt_R_Arm")):
                            ids = [names.index(stem+str(i)) for i in (1, 2)]
                            arm = np.isin(j, ids) & (w > 0)
                            if arm.any():
                                self.assertTrue((side*p[arm.any(1), 0] > .15).all())


                        candidate = tree(p, f)
                        self.assertFalse(body_tree.overlap(candidate), f"Body penetration on piece {i}")
                        for k, other in enumerate(pieces):
                            contact = candidate.overlap(other)
                            if contact:
                                # Petals are spooned over the skirt wraps and
                                # chiffon roots and quill bases are sewn to the
                                # bodice above the waistband. Anything else is a
                                # stray intersection: tier-tier, quill-quill,
                                # vane tips, hanging hems.
                                n_quill = sum(f == "feather" for _, f, _, _ in outfit)
                                petal = 4 + n_quill <= i < len(outfit) - 2
                                sewn = fabric in ("chiffon", "feather") and k == 0
                                self.assertTrue(sewn or (petal and 1 <= k <= 3),
                                                f"Unintended intersection between pieces {i} and {k}")
                                if sewn:
                                    hit = np.array(contact)[:, 0]
                                    self.assertTrue((p[f[hit], 1].max(1) > 1.047).all())
                        pieces.append(candidate)

    def test_rejects_invalid_level_or_incomplete_torso(self):
        with self.assertRaisesRegex(ValueError, "level must be 0..4"):
            build(self.body, 5)
        incomplete = {**self.body, "f": self.body["f"][(self.body["p"][self.body["f"], 1] > .95).all(1)]}
        with self.assertRaisesRegex(ValueError, "Missing complete body section"):
            build(incomplete, 0)


if __name__ == "__main__":
    unittest.main()
