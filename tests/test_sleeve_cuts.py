"""Read the real sleeve and glove cuts back from synthetic textile tubes."""
from itertools import combinations
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Z_FemaleGlamour'))
import pattern_cut
from couture_materials import ADULT_CODES
import tailoring as sewing


def tube(rows, columns):
    """Two sloping bolts with distinct UVs at the same physical seam."""
    u, angle = np.meshgrid(np.linspace(.169, .535, rows), np.linspace(0., 2*np.pi, columns+1),
                           indexing='ij')
    angle[:, -1] = angle[:, 0]
    theta = angle+.8*u
    radius = (.046-.052*(u-.17))*(1+.06*np.sin(2*theta))
    h = 1.352*radius*np.sin(theta)
    p = np.stack((u, 1.45-.91*u+h, radius*np.cos(theta)-.019), -1).reshape(-1, 3)
    n = np.stack((.91*np.sin(theta)/1.352, np.sin(theta)/1.352,
                  np.cos(theta)), -1).reshape(-1, 3)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    t = np.tile(np.array([1., -.91, 0.])/np.hypot(1., .91), (len(p), 1))
    uv = np.stack((u, angle/(2*np.pi)), -1)
    uv[:, -1, 1] = 1.
    uv = uv.reshape(-1, 2)
    start = np.arange(len(p)).reshape(u.shape)[:-1, :-1].ravel()
    end = start+columns+1
    f = np.vstack((np.column_stack((start, end, end+1)),
                   np.column_stack((start, end+1, start+1))))
    f = np.vstack((f, f[:, ::-1]+len(p)))
    ib = np.tile([0, 1, 0, 0], (2*len(p), 1)).astype('u1')
    w = np.tile([.80, .20, .0, .0], (2*len(p), 1)).astype('f')

    def both(q):
        return np.vstack((q, q*[-1, 1, 1])).astype('f')

    return (both(p), both(n), np.vstack((uv, uv)).astype('f'), f,
            ib, w, both(t), np.ones(2*len(p), 'u1'))


def orientation(p, f):
    a, b, c = p[f].transpose(1, 0, 2).astype(float)
    norm = np.cross(b-a, c-a)
    x, y, z = ((a+b+c)/3).T
    h = (y+.91*abs(x)-1.45)/1.352
    outward = np.column_stack((np.sign(x)*.91*h/1.352, h/1.352, z+.019))
    return np.sum(norm*outward, axis=1)/(np.linalg.norm(norm, axis=1)*np.linalg.norm(outward, axis=1))


PAIRS = [('027', '049'), ('023y', '113'), ('024', '091'), ('010', '091y'),
         ('033y', '091y'), ('052', '114y')]


def profile(code, level):
    # Four projected extents at each original seam station. Do not
    # include the uncut tube or any colours in the silhouette comparison.
    mesh, _, fabric = sewing.cut(code, level)
    p = mesh[0][:len(level[0])]
    active = np.isin(np.arange(len(p)), fabric)
    x, y, z = p.T
    h = (y+.91*abs(x)-1.45)/np.hypot(1, .91)
    views = np.stack((h, -h, z+.019, -(z+.019)), axis=-1)
    return (views*active[:, None]).reshape(2, 72, 49, 4).max(2)*1000


def gap(a, b):
    return min(np.sqrt(np.mean((a-x)**2)) for x in (b, b[::-1]))


def unrolled(code):
    # Compare pleating without cuff length, sleeve side, amplitude or colour.
    side = sewing.SLEEVES[code][0] or -1
    a = np.linspace(-np.pi, np.pi, 65)

    def sample(u):
        v, theta = np.broadcast_arrays(u, a)
        return np.column_stack((side*v.ravel(), (1.45-.91*v+.04056*np.sin(theta)).ravel(),
                                (.030*np.cos(theta)-.019).ravel()))

    d, e = sewing._sleeve(code, sample(.26))
    p = sample(.26-d+np.linspace(.1, .9, 41)[:, None]*(d+e))
    expansion = np.linalg.norm(sewing._fold(code, p)-p, axis=1)
    return expansion/expansion.max()


class SleeveTests(unittest.TestCase):
    def test_editions_and_single_shoulder(self):
        self.assertFalse(sewing.SLEEVES.keys() & sewing.GLOVES.keys())
        allowed = ADULT_CODES - {'022', '025', '033', '036', '039', '044', '048'}
        self.assertEqual(sewing.SLEEVES.keys() | sewing.GLOVES.keys(), allowed)
        self.assertGreaterEqual(len(sewing.SLEEVES), 24)
        self.assertTrue(all(d[0] in (-1, 0, 1)
                            for d in (*sewing.SLEEVES.values(), *sewing.GLOVES.values())))
        both = tube(15, 9)
        count = len(both[0])//2
        level = tuple(v[(v < count).all(axis=1)] if i == 3 else v[:count]
                      for i, v in enumerate(both))
        mesh, rest, cloth = sewing.cut('022', level)
        original, before, extra = pattern_cut.cut('022', level)
        for a, b in zip((*mesh, rest, cloth), (*original, before, extra)):
            np.testing.assert_array_equal(a, b)

    def test_continuous_seams(self):
        a = np.linspace(-np.pi, np.pi, 2049)
        for code, (side, *_) in sewing.SLEEVES.items():
            for sign in ([side] if side else [-1, 1]):
                p = np.column_stack((np.full(a.size, sign*.27), 1.45-.91*.27+.05408*np.sin(a),
                                     .04*np.cos(a)-.019))
                d, e = sewing._sleeve(code, p)
                self.assertGreater((.27-d).min(), .185, code)
                self.assertLessEqual((.27+e).max(), .46, code)
                self.assertGreater((d+e).min(), .035, code)
                for curve in (d, e):
                    self.assertLess(abs(curve[0]-curve[-1]), 1e-10, code)
                    self.assertLess(abs(np.diff(curve)).max(), .00025, code)

    def test_uncoloured_cuts(self):
        level = tube(72, 48)
        shapes = {code: profile(code, level) for code in sewing.SLEEVES.keys() | sewing.GLOVES.keys()}
        for a, b in PAIRS:
            rms = gap(shapes[a], shapes[b])
            print(f'{a}/{b} best mirrored profile RMS: {rms:.2f} mm')
            self.assertGreater(rms, 15, (a, b))
        nearest = min((gap(shapes[a], shapes[b]), a, b) for a, b in combinations(sewing.SLEEVES, 2))
        print(f'closest sleeve profiles: {nearest[1]}/{nearest[2]} {nearest[0]:.2f} mm')
        self.assertGreater(nearest[0], 4, nearest)

    def test_physical_volume_on_each_cut_side(self):
        level = tube(56, 32)
        before = level[0].copy()
        peaks = []
        for code, (side, *_) in sewing.SLEEVES.items():
            mesh, _, _ = sewing.cut(code, level)
            gain = np.linalg.norm(mesh[0][:len(before)]-before, axis=1)*1000
            for sign in ([side] if side else [-1, 1]):
                peak = gain[before[:, 0]*sign > 0].max()
                self.assertGreater(peak, 10, (code, sign))
                peaks.append(peak)
        print(f'{len(sewing.SLEEVES)} sleeves, {len(peaks)} active sides: '
              f'peak displacement {min(peaks):.2f}..{max(peaks):.2f} mm')

    def test_distinct_folds_after_rescaling(self):
        examples = {}
        for code, draft in sewing.SLEEVES.items():
            if draft[1] not in examples:
                examples[draft[1]] = unrolled(code)
        self.assertGreaterEqual(len(examples), 8)
        nearest = min((np.sqrt(np.mean((examples[a]-examples[b])**2)), a, b)
                      for a, b in combinations(examples, 2))
        print(f'{len(examples)} profiles normalized: {nearest[1]}/{nearest[2]} '
              f'min RMS {nearest[0]:.3f}')
        self.assertGreater(nearest[0], .10, nearest)

    def test_real_split_winding_uv_and_hands(self):
        # The sparse grids deliberately put narrow triangular slivers
        # between a fixed cut edge and a moving pleat.
        for rows, cols in [(41, 24), (26, 20), (17, 12), (12, 7), (8, 6)]:
            level = tube(rows, cols)
            original = level[0].copy()
            ends = np.flatnonzero(abs(original[:, 0]) >= .46)
            lo, hi, cosine = np.inf, 0., 1.
            for code, draft in {**sewing.GLOVES, **sewing.SLEEVES}.items():
                with self.subTest(code=code, rows=rows):
                    mesh, rest, cloth = sewing.cut(code, level)
                    p, n, uv, _, _, w, t, _ = mesh
                    side = draft[0]
                    self.assertTrue(len(cloth))
                    if side:
                        self.assertTrue(np.all(p[cloth, 0]*side > 0))
                    np.testing.assert_array_equal(p[ends], original[ends])
                    if side:
                        far = np.flatnonzero(original[:, 0]*side < 0)
                        np.testing.assert_array_equal(p[far], original[far])
                    if code in sewing.GLOVES:
                        covered = (original[ends, 0]*side >= 0)
                    else:
                        covered = np.zeros(len(ends), bool)
                        lo = min(lo, abs(p[cloth, 0]).min())
                        hi = max(hi, abs(p[cloth, 0]).max())
                    np.testing.assert_array_equal(np.isin(ends, cloth), covered)
                    np.testing.assert_array_equal(np.isin(ends, rest), ~covered)
                    sewn = np.intersect1d(rest, cloth)
                    self.assertGreater(len(sewn), 0)
                    np.testing.assert_array_equal(abs(p[sewn, 0]), uv[sewn, 0])
                    np.testing.assert_allclose(w.sum(axis=1), 1., atol=2e-6)
                    for axis in (n, t):
                        np.testing.assert_allclose(np.linalg.norm(axis, axis=1), 1., atol=2e-6)
                    self.assertLess(abs((n*t).sum(axis=1)).max(), 2e-6)
                    f = np.vstack((rest, cloth))
                    orientation_min = orientation(p, f).min()
                    self.assertGreater(orientation_min, 0)
                    cosine = min(cosine, orientation_min)
                    # Exact weld for the deliberately duplicated UV seam.
                    # Only the two original ends per bolt may remain open.
                    _, weld = np.unique(p, axis=0, return_inverse=True)
                    i, j = weld[f].ravel(), weld[f[:, [1, 2, 0]]].ravel()
                    edges = i*len(p)+j
                    self.assertEqual(np.unique(edges).size, edges.size)
                    exposed = ~np.isin(edges, j*len(p)+i)
                    self.assertEqual(exposed.sum(), 4*cols)
                    ends_x = abs(p[f.ravel()[exposed], 0])
                    self.assertTrue(np.isin(ends_x, abs(original[:, 0])[[0, -1]]).all())
            self.assertGreater(lo, .185)
            self.assertLessEqual(hi, .46)
            print(f'{rows}x{cols}, 55 cuts: X = {lo*1000:.2f}..{hi*1000:.2f} mm, '
                  f'min outward cosine = {cosine:.4f}')

    def test_material_away_from_piping(self):
        p = tube(60, 37)[0]
        order = np.random.default_rng(16).permutation(len(p))
        for code in sorted(sewing.SLEEVES.keys() | sewing.GLOVES.keys()):
            rgb, height = sewing.arm_fabric(code, p)
            self.assertEqual(rgb.dtype, np.uint8)
            self.assertEqual(rgb.shape, p.shape)
            self.assertEqual(height.shape, (len(p),))
            self.assertTrue(np.isfinite(height).all())
            for idx in np.array_split(order, 7):
                patch, raised = sewing.arm_fabric(code, p[idx])
                np.testing.assert_array_equal(patch, rgb[idx])
                np.testing.assert_array_equal(raised, height[idx])
            if code in sewing.GLOVES:
                inside = sewing._distance(code, p) > .045
            else:
                d, e = sewing._sleeve(code, p)
                inside = np.minimum(d, e) > .018
            self.assertGreater(np.ptp(rgb[inside], axis=0).max(), 15, code)
            self.assertGreater(np.std(height[inside]), .04, code)


if __name__ == '__main__':
    unittest.main()
