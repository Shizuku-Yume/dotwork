"""Exercise the two public geometry generators on synthetic fabric only."""
from collections import Counter
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from blender_bow import bow, ribbon


def closed_pieces(case, mesh):
    p, n, uv, f = (mesh[k] for k in ('p', 'n', 'uv', 'f'))
    case.assertEqual(mesh.keys(), {'p', 'n', 'uv', 'f'})
    case.assertEqual(p.shape, n.shape)
    case.assertEqual(uv.shape, (len(p), 2))
    case.assertTrue(np.isfinite(p).all())
    np.testing.assert_allclose(np.linalg.norm(n, axis=1), 1, atol=1e-6)
    case.assertTrue(((uv >= 0) & (uv <= 1)).all())
    case.assertEqual(f.shape[1], 3)
    case.assertTrue(np.issubdtype(f.dtype, np.integer))
    case.assertTrue(((f >= 0) & (f < len(p))).all())
    a, b, c = p[f].transpose(1, 0, 2)
    case.assertTrue((np.linalg.norm(np.cross(b-a, c-a), axis=1) > 1e-8).all())
    tex = uv[f]
    d, e = tex[:, 1] - tex[:, 0], tex[:, 2] - tex[:, 0]
    case.assertTrue((abs(d[:, 0]*e[:, 1] - d[:, 1]*e[:, 0]) > 1e-9).all())

    # UV-split vertex indices differ, but the actual cut ends and side walls
    # must geometrically close every sheet, with opposite directed edge uses.
    pos, ix = np.unique(p, axis=0, return_inverse=True)
    case.assertLess(len(pos), len(np.unique(np.column_stack((p, uv)), axis=0)))
    tri = ix[f]
    directed = Counter((a, b) for face in tri for a, b in zip(face, np.roll(face, -1)))
    neighbors = [set() for _ in pos]
    for (a, b), count in directed.items():
        case.assertEqual((count, directed[b, a]), (1, 1))
        neighbors[a].add(b)
    pieces = []
    unseen = set(range(len(pos)))
    while unseen:
        todo = [unseen.pop()]
        ids = []
        while todo:
            k = todo.pop()
            ids.append(k)
            add = neighbors[k] & unseen
            unseen -= add
            todo.extend(add)
        faces = tri[np.isin(tri[:, 0], ids)]
        case.assertGreater(np.linalg.det(pos[faces]).sum(), 0)
        pieces.append(pos[faces])
    return pieces


def front_depth(tri, x, y):
    # Intersect a +Z ray with triangle interiors in XY.
    a, b, c = tri.astype(float).transpose(1, 0, 2)
    v, w = b-a, c-a
    det = v[:, 0]*w[:, 1] - v[:, 1]*w[:, 0]
    keep = abs(det) > 1e-12
    a, v, w, det = a[keep], v[keep], w[keep], det[keep]
    dx, dy = x-a[:, 0], y-a[:, 1]
    u = (dx*w[:, 1] - dy*w[:, 0])/det
    t = (v[:, 0]*dy - v[:, 1]*dx)/det
    inside = (u >= 0) & (t >= 0) & (u+t <= 1)
    return (a[:, 2]+u*v[:, 2]+t*w[:, 2])[inside]


class FoldedFabric(unittest.TestCase):
    def test_bow_all_levels(self):
        counts = []
        for level in range(5):
            with self.subTest(level=level):
                mesh = bow(level)
                counts.append(len(mesh['f']))
                pieces = closed_pieces(self, mesh)
                self.assertEqual(len(pieces), 5)
                width, height, _ = np.ptp(mesh['p'], axis=0)
                self.assertAlmostEqual(width, .15, delta=.006)
                self.assertAlmostEqual(height, .11, delta=.006)
                wings = [t for t in pieces if abs(t[:, :, 0]).max() > .06]
                tails = [t for t in pieces if t[:, :, 1].min() < -.06]
                knot, = [t for t in pieces if abs(t[:, :, 0]).max() < .02]
                np.testing.assert_allclose((knot.min(axis=(0, 1)) +
                                            knot.max(axis=(0, 1)))/2, 0, atol=.001)
                self.assertEqual((len(wings), len(tails)), (2, 2))
                for tri in wings:
                    x = .04 * np.sign(tri[:, :, 0].mean())
                    depth = front_depth(tri, x, .004)
                    self.assertGreaterEqual(len(depth), 4)  # two layers, both thick
                    self.assertGreater(np.ptp(depth), .012)
                    # Central ridge rises above the chord between the pleat edges.
                    edges = [front_depth(tri, x, y).max() for y in (-.009, .017)]
                    self.assertGreater(depth.max() - np.mean(edges), .001)
        self.assertTrue(all(a > b for a, b in zip(counts, counts[1:])))
        self.assertLessEqual(counts[0], 1200)
        self.assertLessEqual(counts[-1], 200)

    def test_ribbon_bend_and_cut_ends(self):
        for level in range(5):
            with self.subTest(level=level):
                mesh = ribbon(level)
                tri, = closed_pieces(self, mesh)
                p = mesh['p']
                root = p[p[:, 1] > -.002]
                middle = p[(p[:, 1] < -.022) & (p[:, 1] > -.044)]
                tip = p[p[:, 1] < -.068]
                self.assertGreater(root[:, 2].mean() + .003, tip[:, 2].mean())
                self.assertGreater(middle[:, 2].mean(), root[:, 2].mean() + .003)
                # Both root and cut tip have actual faces across the thickness.
                for cap in (tri[(tri[:, :, 1] > -.002).all(axis=1)],
                            tri[(tri[:, :, 1] < -.067).all(axis=1)]):
                    self.assertGreaterEqual(len(cap), 2)
                    area = np.cross(cap[:, 1]-cap[:, 0], cap[:, 2]-cap[:, 0])
                    self.assertGreater(abs(area[:, 1]).sum(), .000007)


if __name__ == '__main__':
    unittest.main()
