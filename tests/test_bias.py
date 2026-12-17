"""V8 bias acceptance on analytic garment surfaces, without game assets."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Z_FemaleGlamour"))
import bias


_REQUIRED = frozenset("""010 021x 022y 023 023y 024y 027y 031y 034 036y 048y 049 050y
    054 090y 091 092y 093 097y 099y 100 107 114 145 163""".split())
_BUDGET = [1500, 1160, 780, 450, 180]


def carrier(a, v):
    """Capture real sampler calls and return nonuniform skin weights."""
    assert a.shape == v.shape and a.ndim == 1
    p = np.column_stack((.125*np.sin(a), .96+.16*v, .10*np.cos(a)))
    i = np.broadcast_to(np.array([12, 57, 136, 212], dtype=np.uint8), (len(a), 4))
    w1 = .3+.09*np.sin(a)
    w2 = .23+.09*v
    w3 = .19+.02*np.cos(a)
    w = np.column_stack((w1, w2, w3, 1-w1-w2-w3)).astype(np.float32)
    return p, i, w


def sewn_surface(a, v):
    """A tapered, shifted garment surface with eased front and rear seams."""
    p, i, w = carrier(a, v)
    p[:, 0] = (.119+.013*v)*np.sin(a) + .003*v
    p[:, 1] += .006*np.cos(2*a)*v
    p[:, 2] = (.092+.011*v)*np.cos(a)+.003*np.sin(2*a)
    return p, i, w


def intersections(p, f):
    """Triangle SAT, with broad phase via AABB; exclude intended shared vertices."""
    tri = p[f]
    lower, upper = tri.min(1), tri.max(1)
    within = (upper[:, None] >= lower).all(2) & (lower[:, None] <= upper).all(2)
    first, second = np.nonzero(np.triu(within, k=1))
    neighbor = (f[first, :, None] == f[second, None, :]).any(axis=(1, 2))
    first, second = first[~neighbor], second[~neighbor]
    ta, tb = tri[first], tri[second]
    ea, eb = np.roll(ta, -1, axis=1)-ta, np.roll(tb, -1, axis=1)-tb
    na, nb = np.cross(ea[:, 0], ea[:, 1]), np.cross(eb[:, 0], eb[:, 1])
    edge_axes = np.cross(ea[:, :, None], eb[:, None, :]).reshape(-1, 9, 3)
    # In the coplanar case the edge×edge axes are perpendicular to the plane.
    axes = np.concatenate((na[:, None], nb[:, None], edge_axes,
                           np.cross(na[:, None], ea), np.cross(nb[:, None], eb)), axis=1)
    pa = np.einsum('nki,nvi->nkv', axes, ta-ta[:, :1])
    pb = np.einsum('nki,nvi->nkv', axes, tb-ta[:, :1])
    tol = np.linalg.norm(axes, axis=-1)*1e-8
    separated = ((pa.max(2) < pb.min(2)-tol) | (pb.max(2) < pa.min(2)-tol)).any(1)
    return list(zip(first[~separated].tolist(), second[~separated].tolist()))


def profile(code, level, size=(540, 136)):
    """Rasterise actual front/side/back cloth in unrolled angle/height, no dye."""
    p, _, _, f, _, _ = bias.geometry(code, level, carrier)
    a = np.arctan2(p[:, 0]/.125, p[:, 2]/.10)
    xy = np.column_stack(((a+np.pi)*(size[0]-1)/(2*np.pi),
                          (1.10-(p[:, 1]-.96)/.16)*(size[1]-1)/1.20))
    image = Image.new('1', size)
    draw = ImageDraw.Draw(image)
    for face in f:
        points = xy[face]
        if np.ptp(points[:, 0]) > (size[0]-1)/2:
            unwrapped = points.copy()
            unwrapped[unwrapped[:, 0] < size[0]/2, 0] += size[0]-1
            draw.polygon(list(map(tuple, unwrapped)), fill=1)
            unwrapped[:, 0] -= size[0]-1
            draw.polygon(list(map(tuple, unwrapped)), fill=1)
        else:
            draw.polygon(list(map(tuple, points)), fill=1)
    return np.asarray(image)


def normalised_grey(code):
    grey = np.asarray(bias.chart(code)[0].convert('L'), dtype=float)
    grey = grey[5:251:2, :256:2]
    grey -= grey.mean(axis=0, keepdims=True)  # remove flat dye & vertical trim
    return grey / np.sqrt(np.mean(grey**2))


class BiasTests(unittest.TestCase):
    def test_exact_code_scope(self):
        self.assertEqual(bias.CODES, _REQUIRED)
        self.assertIsInstance(bias.CODES, frozenset)
        self.assertEqual(bias.CODES, set(bias._CLOTH))

    def test_all_five_levels_are_closed_thin_weighted_cloth(self):
        caps = [0]*5
        area = np.inf
        clearance = np.inf
        for code in sorted(bias.CODES):
            for level, budget in enumerate(_BUDGET):
                with self.subTest(code=code, level=level):
                    calls = []
                    def sample(a, v):
                        self.assertTrue(np.all((-np.pi <= a) & (a < np.pi)))
                        self.assertTrue(np.all((v >= -.07000001) & (v <= 1.07000001)))
                        s = carrier(a, v)
                        calls.append((v.copy(), *s))
                        return s
                    p, n, uv, f, i, w = bias.geometry(code, level, sample)
                    self.assertLessEqual(len(f), budget)
                    caps[level] = max(caps[level], len(f))
                    self.assertGreaterEqual(len(calls), 2)
                    self.assertLessEqual(len(calls), 4)
                    self.assertEqual(i.dtype, np.uint8)
                    self.assertEqual(p.shape, n.shape)
                    self.assertEqual(uv.shape, (len(p), 2))
                    self.assertEqual(i.shape, (len(p),4))
                    self.assertEqual(w.shape, i.shape)
                    self.assertTrue(np.all((uv > 0) & (uv < 1)))
                    self.assertTrue(np.allclose(np.linalg.norm(n, axis=1), 1))
                    self.assertTrue(np.allclose(w.sum(axis=1), 1))
                    self.assertGreater(w.min(), .09)
                    self.assertGreaterEqual(f.min(), 0)
                    self.assertLess(f.max(), len(p))
                    self.assertEqual(set(f.ravel()), set(range(len(p))))
                    self.assertEqual(len({tuple(sorted(x)) for x in f}), len(f))
                    directed = Counter(zip(f.ravel(), np.roll(f, -1, axis=1).ravel()))
                    self.assertEqual(set(directed.values()), {1})
                    self.assertEqual(set(directed), {(b,a) for a,b in directed})
                    q = p[f]
                    qn = np.cross(q[:,1]-q[:,0], q[:,2]-q[:,0])
                    area = min(area, np.linalg.norm(qn, axis=1).min()/2)
                    self.assertGreater(area, 2e-8)

                    start = 0
                    spans_lower, spans_upper = [], []
                    for part, (v, sampled, bones, weights) in enumerate(calls):
                        m = len(v)
                        j, k = slice(start,start+m), slice(start+m,start+2*m)
                        neutral = p[j]-p[k]
                        thickness = np.linalg.norm(neutral, axis=1)
                        self.assertTrue(np.all((thickness >= .001) & (thickness <= .0016)))
                        np.testing.assert_array_equal(i[j], bones)
                        np.testing.assert_array_equal(i[k], bones)
                        np.testing.assert_array_equal(w[j], weights)
                        np.testing.assert_array_equal(w[k], weights)
                        np.testing.assert_array_equal(uv[j], uv[k])
                        self.assertTrue(np.all(uv[j,0] > part/4))
                        self.assertTrue(np.all(uv[j,0] < (part+1)/4))
                        fpart = (f >= start) & (f < start+2*m)
                        self.assertTrue(np.all(fpart.all(1) | ~fpart.any(1)))
                        component = f[fpart.all(1)]-start
                        self.assertGreater(len(component), 26)
                        edges = {tuple(sorted((a,b))) for a,b in zip(
                            component.ravel(), np.roll(component, -1, axis=1).ravel())}
                        self.assertEqual(2*m-len(edges)+len(component), 2)
                        triples = p[start:start+2*m][component]
                        volume = np.einsum('ni,ni->n', triples[:,0],
                                           np.cross(triples[:,1],triples[:,2])).sum()/6
                        self.assertGreater(volume, 2e-7)
                        shell = (f>=start).all(1) & (f<start+m).all(1)
                        lining = (f>=start+m).all(1) & (f<start+2*m).all(1)
                        co = q.mean(1)
                        radial = co*np.array([1/.125**2,0,1/.10**2])
                        radial /= np.linalg.norm(radial, axis=1, keepdims=True)
                        phi = (radial*qn).sum(1)/np.linalg.norm(qn,axis=1)
                        self.assertGreater(phi[shell].min(), .85)
                        self.assertLess(phi[lining].max(), -.85)
                        self.assertTrue(np.all((n[j]*neutral).sum(1)>0))
                        self.assertTrue(np.all((n[k]*neutral).sum(1)<0))
                        # A pressed ridge eases to zero in the seam; the
                        # connector root must not be pulled off the carrier.
                        roots = (v>1.05) | (v<-.05)
                        self.assertTrue(np.allclose(p[j][roots], sampled[roots], atol=2e-6))
                        glued_lo = np.count_nonzero(v < -.05) >= 2
                        glued_hi = np.count_nonzero(v > 1.05) >= 2
                        self.assertTrue(glued_lo or glued_hi)
                        spans_lower.append(glued_lo)
                        spans_upper.append(glued_hi)
                        start += 2*m
                    self.assertTrue(any(l and h for l,h in zip(spans_lower, spans_upper)))
                    # Closest points in the ellipse-normalised projection.
                    # Each triangle stays in one angular wedge; the origin is
                    # outside it, so the minimum is at an edge stationary point.
                    xy = q[:,:,[0,2]] / [.125,.10]
                    # Strict positive dot to one reference point proves the
                    # projected triangle lies in a half-plane not containing 0.
                    self.assertTrue(np.all((xy*xy[:,0:1]).sum(2)>0))
                    dxy = np.roll(xy,-1,axis=1)-xy
                    dsq = (dxy*dxy).sum(2)
                    t = np.clip(np.divide(-(xy*dxy).sum(2), dsq,
                                          out=np.zeros_like(dsq), where=dsq>0),0,1)
                    closest = np.linalg.norm(xy+t[...,None]*dxy,axis=2).min()
                    inset = (closest-1)*.10
                    clearance = min(clearance,inset)
                    self.assertGreater(inset, -.006)
                    self.assertEqual(intersections(p, f), [])
        print('Five levels: peak triangles', caps,
              f'; min triangle area {area*1e6:.4f} mm²; deepest triangle-edge stationary point {clearance*1e3:.3f} mm')

    def test_tapered_surface_has_no_sewn_intersections(self):
        for code in sorted(bias.CODES):
            for level in range(5):
                with self.subTest(code=code, level=level):
                    p, _, _, f, _, _ = bias.geometry(code, level, sewn_surface)
                    self.assertEqual(intersections(p, f), [])

    def test_open_biass_and_structural_grey_differences(self):
        codes = sorted(bias.CODES)
        shapes = {c: profile(c,0) for c in codes}
        detailed = {c: profile(c,4) for c in codes}
        for c in codes:
            for mask in (shapes[c], detailed[c]):
                rows = mask[13:-13]
                self.assertLess(rows.mean(1).max(), .57, c)
                self.assertGreater(rows.mean(), .054, c)
                self.assertTrue(np.all(rows.any(1)), c)
        # Different topology even with every pixel the same flat dye. Pick
        # representatives by their drafted construction, not by palette.
        diverse = ['010','021x','023','023y','024y','031y','093','099y','145']
        distances = [np.count_nonzero(shapes[a]^shapes[b])/np.count_nonzero(shapes[a]|shapes[b])
                     for a,b in combinations(diverse,2)]
        self.assertGreater(min(distances), .38)
        nearest = min((np.count_nonzero(shapes[a]^shapes[b])/np.count_nonzero(shapes[a]|shapes[b]), a,b)
                      for a,b in combinations(codes,2))
        self.assertGreater(nearest[0], .26)
        lod_gap = max(np.count_nonzero(shapes[c]^detailed[c])/np.count_nonzero(shapes[c]|detailed[c])
                      for c in codes)
        self.assertLess(lod_gap, .27)
        for c in codes:
            # Independently compare left/right halves after reflection, and
            # the front against the entire opposite half after rotation.
            m = shapes[c]
            flip = m[:,::-1]
            opposite = np.roll(m,m.shape[1]//2,axis=1)
            self.assertGreater((m^flip).sum()/(m|flip).sum(),.31,c)
            self.assertGreater((m^opposite).sum()/(m|opposite).sum(),.36,c)
        print(f'Undyed 9 structure exemplars: min silhouette Jaccard distance {min(distances):.4f};'
              f' nearest all 25 {nearest}; worst L0/L4 distance {lod_gap:.4f}')

    def test_chart_texels_and_light_rose_093(self):
        for code in sorted(bias.CODES):
            with self.subTest(code=code):
                im, stitches = bias.chart(code)
                self.assertGreater(np.asarray(stitches)[:,:128].max(), 150)
                self.assertEqual(im.size, (512, 256))
                self.assertEqual(im.mode, 'RGBA')
                pixels = np.asarray(im)
                p, _, uv, _, _, _ = bias.geometry(code, 4, carrier)
                rgba = pixels[np.floor(uv[:,1]*256).astype(int),np.floor(uv[:,0]*512).astype(int)]
                self.assertTrue(np.all(rgba[:,3]==255))
                self.assertGreater(np.asarray(im.convert('L'))[:,:128].std(), 17)
                self.assertGreater(len(p), 0)
        p = np.asarray(bias.chart('093')[0])[:,:128,:3].astype(float)
        r,g,b = p.mean(axis=(0,1))
        self.assertGreater(r-g, 43)
        self.assertGreater(b-g, 20)
        self.assertGreater(g, 95)
        self.assertGreater(np.count_nonzero(p[:,:,0]>214), 1800)
        diverse = ['010','021x','023','023y','024y','031y','093','099y','145']
        greys = {c: normalised_grey(c) for c in diverse}
        # Different designs survive conversion to grey and removal of mean dye.
        delta = min(np.sqrt(np.mean((greys[a]-greys[b])**2)) for a,b in combinations(diverse,2))
        self.assertGreater(delta, .23)
        print(f'Dye-normalised chart RMS min: {delta:.4f}; 093 rose fabric RGB {r:.1f}/{g:.1f}/{b:.1f}')

    def test_093_rose_piece_is_off_axis_and_physically_creased(self):
        for level in range(5):
            pieces = []
            def sample(a,v):
                pieces.append((a,v))
                return carrier(a,v)
            p, _, _, _, _, _ = bias.geometry('093',level,sample)
            a,v = pieces[0]
            p0 = carrier(a,v)[0]
            self.assertGreater(a[v<-.05].mean(),1.85)
            self.assertLess(a[v>1.05].mean(),1.40)
            self.assertGreater(a.min(),.95)
            self.assertLess(a.max(),2.21)
            rise = np.linalg.norm(p[:len(a)]-p0,axis=1)
            self.assertGreater(rise.max(),.0023)
            self.assertLess(rise.max(),.0033)
            self.assertLess(rise[(v<-.05)|(v>1.05)].max(),1e-10)
            mask = profile('093',level)
            self.assertFalse(mask[:,240:300].any())  # open along the front
            self.assertGreater(mask[:,390:432].sum(),.38*mask.sum())


if __name__ == '__main__':
    unittest.main()
