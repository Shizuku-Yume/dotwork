"""Synthetic fabric probes only. No game files, images or model data."""
from itertools import combinations
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Z_FemaleGlamour'))
import bodice_art as art


CODES = sorted("""
010 021 021x 022 022e 022x 022y 023 023q 023y 024 024y 025y 027 027y
031 031y 033y 034 034y 036y 037 037y 039y 041 044y 048y 049 049y
050 050y 052 052y 054 054y 090 090y 091 091y 092 092y 093 093y
097 097y 098 099 099y 100 107 107q 113 114 114y 145 163
""".split())


def cloth(angle, t, short=False):
    """A continuous roll with different curved upper and lower edges."""
    angle, t = [a.ravel() for a in np.broadcast_arrays(angle, t)]
    hi = 1.23 + .065*np.cos(angle)
    lo = np.full_like(hi, 1.12) if short else .945 + .035*np.sin(2*angle)
    xyz = np.column_stack((.14*np.sin(angle), lo + (hi-lo)*t, .11*np.cos(angle)))
    return tuple(a.astype(np.float32) for a in (xyz, hi, lo))


def swatch(code, *points):
    """Landmarks on a flat 300 mm panel, unfolded about the centre seam."""
    u, v = np.array(points).T
    phi = u/125.
    xyz = np.column_stack((.14*np.sin(phi), .96 + .30*(.60 + v/255.), .11*np.cos(phi)))
    n = len(phi)
    return art.shade(code, xyz.astype('f'), np.full(n, 1.26, 'f'),
                     np.full(n, .96, 'f')).astype(int)


def panel(code, height, u, v):
    """Millimetres from the centre seam and the lower edge of a real-size roll."""
    u, v = [a.ravel() for a in np.broadcast_arrays(u, v)]
    phi = u / 125.
    xyz = np.column_stack((.14*np.sin(phi), .96 + v/1000., .11*np.cos(phi)))
    hi = np.full(len(u), .96 + height/1000., 'f')
    return art.shade(code, xyz.astype('f'), hi, np.full(len(u), .96, 'f')).astype(int)


class BodiceTests(unittest.TestCase):
    def test_only_the_explicit_editions(self):
        self.assertEqual(art.CODES, set(CODES))
        empty = cloth([], [])
        for code in CODES:
            result = art.shade(code, *empty)
            self.assertEqual(result.shape, (0, 3))
            self.assertEqual(result.dtype, np.uint8)
        for code in ('025', '033', '036', '039', '044', '048',
                     '021y', '024x', 'CD_041', '041 ', '999', ''):
            with self.subTest(code=code), self.assertRaises(KeyError):
                art.shade(code, *empty)

    def test_invalid_geometry_is_not_silently_recoloured(self):
        p, hi, lo = cloth([0., .5], .5)
        for args in ((p.T, hi, lo), (p, hi[:-1], lo), (p, hi, lo[:, None]),
                     (p, hi, hi), (p, lo, hi), (p*np.nan, hi, lo),
                     (p, hi*np.inf, lo), (p, hi, lo*np.nan)):
            with self.assertRaises(ValueError):
                art.shade('041', *args)

    def test_edge_padding_and_trim_on_long_and_short_panels(self):
        angles = np.linspace(-np.pi, np.pi, 67)
        for short in (False, True):
            p, hi, lo = cloth(angles, .5, short)
            for code in CODES:
                with self.subTest(short=short, code=code):
                    for edge, direction in ((lo, -1), (hi, 1)):
                        p[:, 1] = edge
                        bound = art.shade(code, p, hi, lo)
                        for extension in (.002, .05):
                            p[:, 1] = edge + extension*direction
                            np.testing.assert_array_equal(art.shade(code, p, hi, lo), bound)
                        p[:, 1] = edge - .006*direction
                        facing = art.shade(code, p, hi, lo)
                        self.assertGreater(np.mean(np.abs(facing.astype(int)-bound)), 20.)

    def test_front_back_and_side_joins(self):
        t = np.linspace(.04, .96, 173)
        for code in CODES:
            with self.subTest(code=code):
                for arc in (0., np.pi/2, -np.pi/2, np.pi):
                    a = art.shade(code, *cloth(arc - 1e-7, t))
                    b = art.shade(code, *cloth(arc + 1e-7, t))
                    self.assertLessEqual(np.abs(a.astype(int) - b).max(), 1)
                face = art.shade(code, *cloth(0., t))
                back = art.shade(code, *cloth(np.pi, t))
                self.assertGreater(np.max(np.ptp(back, axis=0)), 90)
                self.assertGreater(np.mean(np.abs(face.astype(int) - back)), 12.)

    def test_chunk_order_dtype_and_no_writes(self):
        rng = np.random.default_rng(7104)
        data = cloth(rng.uniform(-np.pi, np.pi, 1003), rng.uniform(-.1, 1.1, 1003))
        for a in data:
            a.flags.writeable = False
        order = rng.permutation(len(data[0]))
        for code in CODES:
            with self.subTest(code=code):
                want = art.shade(code, *data)
                self.assertEqual(want.dtype, np.uint8)
                self.assertEqual(want.shape, data[0].shape)
                pieces = [art.shade(code, *(a[i] for a in data))
                          for i in np.split(order, [1, 17, 195, 889])]
                np.testing.assert_array_equal(np.concatenate(pieces), want[order])

    def test_internal_tile_boundaries(self):
        n = 65539
        args = cloth(np.linspace(-np.pi, np.pi, n), np.arange(n) % 199 / 198)
        for code in ('021x', '041', '054', '024y', '022', '022e', '022x', '022y'):
            whole = art.shade(code, *args)
            tiles = [art.shade(code, *(a[i:i+4093] for a in args))
                     for i in range(0, n, 4093)]
            np.testing.assert_array_equal(np.concatenate(tiles), whole)

    def test_silver_masque_ruby_and_dark_eye(self):
        for code in ('021', '021x'):
            ruby, eye, ear, pendant = swatch(code, (0, 2), (34, 2), (69, 12), (0, -52))
            self.assertGreater(ruby[0] - ruby[1], 145)
            self.assertLess(eye.max(), 35)
            self.assertGreater(ear.min(), 150)
            self.assertGreater(pendant[0] - pendant[1], 120)

    def test_crescent_is_not_a_symmetric_disk(self):
        for code in ('024', '024y'):
            gold, void, star = swatch(code, (-27, 0), (27, 0), (19, 9))
            self.assertGreater(gold[1], 165)
            self.assertLess(void.max(), 50)
            self.assertGreater(star[0], 190)

    def test_bow_and_two_quills(self):
        ribbon, fold, feather, second = swatch('041', (30, -4), (30, 5), (84, 44), (88, 13))
        self.assertGreater(ribbon[0] - ribbon[1], 130)
        self.assertLess(fold.max(), 50)
        self.assertGreater(min(feather.min(), second.min()), 140)

    def test_small_satin_loops_shadows_and_offset_plume(self):
        for h, scale in ((80, .80), (125, 1.), (210, 1.68)):
            with self.subTest(height=h):
                u, v = np.array([
                    (12.5, -2), (12.5, 2.45), (12.5, 5.6), (17, -8),
                    (26, 1), (-10, -27), (10, -27),
                    (35, 21.56), (36.66, 6.37), (-35, 21.56),
                ]).T
                low, tuck, high, under, field, tail, gap, quill, tip, left = panel(
                    '041', h, u*scale, .60*h + v*scale)
                # Two lit lips around a dark fold and a second recessed turn.
                self.assertGreater(min(low[0], high[0]) - tuck[0], 120)
                self.assertGreater(under[0] - field[0], 110)
                self.assertGreater(low[1], 50)  # rose satin, not signal red
                self.assertLess(field.max(), 50)  # no broad printed wings
                self.assertGreater(tail[0] - gap[0], 90)
                self.assertGreater(min(quill.min(), tip.min()), 145)
                self.assertLess(left.max(), 55)

    def test_tulle_has_two_low_contrast_bias_directions(self):
        u, v = np.meshgrid(np.arange(65, 81, .25), np.arange(56, 72, .25))
        field = panel('041', 125, u, v).mean(axis=1).reshape(u.shape)
        dv, du = np.gradient(field)
        self.assertLess(field.max(), 65)
        self.assertGreater(np.mean(du*dv > 1.5), .1)
        self.assertGreater(np.mean(du*dv < -1.5), .1)

    def test_royal_crown_shield_enamel_and_pendant_clear_both_tapes(self):
        for code in ('022', '022e', '022x', '022y'):
            for h, scale in ((80, .80), (125, 1.), (210, 1.68)):
                with self.subTest(code=code, height=h):
                    u, v = np.array([(0, 15.5), (0, 3), (0, -4), (6, 7),
                                     (0, -21), (0, -24.5)]).T
                    crown, lily, gem, black, point, drop = panel(
                        code, h, u*scale, .5*h + v*scale)
                    for gold in (crown, lily, point, drop):
                        self.assertGreater(gold[1], 100)
                        self.assertGreater(gold[0] - gold[2], 70)
                    self.assertLess(black.max(), 25)
                    self.assertGreater(gem[0] - gem[1], 55)
                    self.assertEqual(gem[2] > 110, code == '022x')

    def test_royal_thread_is_continuous_at_submillimetre_offsets(self):
        # Probe the smallest cut in both directions, including sloping
        # shield edges, leaf tips and the crown, not just a straight seam.
        u, v = np.meshgrid(np.linspace(-34, 34, 173), np.linspace(17, 63, 137))
        for code in ('022', '022e', '022x', '022y'):
            with self.subTest(code=code):
                before = panel(code, 80, u, v)
                self.assertGreater(np.count_nonzero(before[:, 1] > 100), 900)
                for dx, dy in ((.1, 0), (0, .1)):
                    after = panel(code, 80, u + dx, v + dy)
                    self.assertLess(np.abs(after - before).max(), 50)

    def test_biased_seams_alternate_thread_and_ground_between_motifs(self):
        t = np.arange(.38, .64, .01)
        seam = 118 - 22*np.exp(-((t - .30)/.28)**2) + 18*t*t
        for code in ('010', '024', '037'):
            line = panel(code, 125, seam - 7, 125*t)
            beside = panel(code, 125, seam - 5, 125*t)
            bright = (line - beside).mean(axis=1) > 35
            self.assertGreaterEqual(np.count_nonzero(np.diff(bright)), 10)

    def test_petals_lace_and_iris_landmarks(self):
        for code in ('054', '054y'):
            velvet, vein = swatch(code, (0, 22), (22, -18))
            self.assertGreater(velvet[0] - velvet[1], 110)
            self.assertGreater(vein[1] - vein[2], 80)
        for code in ('031', '031y'):
            aperture, scallop = swatch(code, (0, 31), (0, -41))
            self.assertLess(aperture.max(), 60)
            self.assertGreater(scallop.min(), 120)
        for code in ('037', '037y'):
            stem, standard, fall = swatch(code, (0, 21), (5, 23), (42, 4))
            self.assertGreater(standard[2] - stem[2], 100)
            self.assertGreater(fall[2] - fall[1], 90)

    def test_named_editions_change_the_drawing_not_just_the_palette(self):
        # A palette-only swap fits an affine recolour. Shape changes leave
        # a substantial residual in both the front field and its framing.
        args = cloth(np.linspace(-1., 1., 127)[None, :], np.linspace(.28, .91, 71)[:, None])
        for a, b in (('021', '021x'), ('024', '024y'), ('031', '031y'),
                     ('037', '037y'), ('054', '054y'), ('022', '022e'),
                     ('022', '022y'), ('022x', '022y')):
            with self.subTest(pair=(a, b)):
                first, second = (art.shade(c, *args).astype(float) for c in (a, b))
                basis = np.column_stack((first, np.ones(len(first))))
                fit = np.linalg.lstsq(basis, second, rcond=None)[0]
                self.assertGreater(np.abs(second - basis @ fit).mean(), 7.)



def _material_probes():
    u,t = np.meshgrid(np.linspace(-112.,112.,143),np.linspace(.10,.90,107))
    patches, stitches = {}, {}
    for code in CODES:
        for i,(kind,first,second,thread,bias) in enumerate(art._TAILORING[code]):
            a,b = art._pieces(kind,u,t,bias)
            patches[code,i] = (a > 0).astype('u1')+2*(b > 0)
            stitches[code,i] = art._embroidery(thread,u/125.-bias,t) > .46
    return patches,stitches


def _stitch_distance(a,b):
    return np.count_nonzero(a ^ b)/np.count_nonzero(a | b)


def _comparisons(patches,stitches,face,a,b):
    p,q = patches[a,face],patches[b,face]
    s,t = stitches[a,face],stitches[b,face]
    return (min(np.mean(p != q),np.mean(p != q[:,::-1])),
            min(_stitch_distance(s,t),_stitch_distance(s,t[:,::-1])))


class V7TextileTests(unittest.TestCase):
    def test_112_distinct_sewn_fields_in_neutral_thread(self):
        self.assertEqual(set(art._TAILORING), set(CODES))
        patches,stitches = _material_probes()
        minima = np.ones((2,2))
        across = np.ones(2)
        for a,b in combinations(CODES,2):
            rows = np.array([_comparisons(patches,stitches,face,a,b) for face in (0,1)])
            with self.subTest(a=a,b=b):
                self.assertGreater(rows[:,0].min(),.065)
                self.assertGreater(rows[:,1].min(),.39)
                self.assertGreater(rows[:,0].mean(),.15)
                self.assertGreater(rows[:,1].mean(),.64)
            minima = np.minimum(minima,rows)
            across = np.minimum(across,rows.mean(axis=0))
        print(f'\nNeutral construction: minimum different parts front/back '
              f'{minima[0,0]:.3%}/{minima[1,0]:.3%}; '
              f'minimum stitch Jaccard {minima[0,1]:.4f}/{minima[1,1]:.4f}; '
              f'minimum pair average {across[0]:.3%}/{across[1]:.4f}')

    def test_priority_pairs_use_different_drawn_material_not_just_dye(self):
        from test_necklines import FOCUS
        patches,stitches = _material_probes()
        for face in (0,1):
            angles = np.linspace(-1.,1.,119)[None,:] + face*np.pi
            args = cloth(angles,np.linspace(.18,.88,71)[:,None])
            swatches = {c:art.shade(c,*args).astype(float)
                        for c in sorted({c for pair in FOCUS for c in pair})}
            for a,b in FOCUS:
                with self.subTest(a=a,b=b,face=face):
                    seam,thread = _comparisons(patches,stitches,face,a,b)
                    self.assertGreater(seam,.39)
                    self.assertGreater(thread,.89)
                    # Retain the direct pixel assertion as well: fit the
                    # best palette-only swap in either direction.
                    errors = []
                    for before,after in ((swatches[a],swatches[b]),(swatches[b],swatches[a])):
                        rgb = np.column_stack((before,np.ones(len(before))))
                        fit = np.linalg.lstsq(rgb,after,rcond=None)[0]
                        errors.append(np.abs(after-rgb@fit).mean())
                    self.assertGreater(min(errors),10.5)
                    print(f'{a}/{b} {("front","back")[face]} parts {seam:.2%}; '
                          f'thread {thread:.4f}; affine RGB residual {min(errors):.3f}')


PAPER_X = np.linspace(-132.,132.,222)
PAPER_Y = np.linspace(1334.,1026.,260)


def _cut_paper(code, face, finish, edge_func):
    from PIL import Image

    x,y = np.meshgrid(PAPER_X,PAPER_Y)
    z = np.full_like(x,-95. if face else 95.)
    xyz = np.column_stack((x.ravel(),y.ravel(),z.ravel()))/1000
    top,bottom,_ = edge_func(code,xyz)
    inside = (xyz[:,1] <= top) & (xyz[:,1] >= bottom)
    margin = np.minimum(top-xyz[:,1],xyz[:,1]-bottom)
    sheet = np.full(len(xyz),248,np.uint8)
    if finish == 'neutral':
        kind,_,_,stitch,bias = art._TAILORING[code][face]
        point = xyz[inside]
        u = 125*np.arctan2(abs(point[:,0])*(11/14),abs(point[:,2]))
        u = np.copysign(u,point[:,0])
        t = (point[:,1]-bottom[inside])/(top[inside]-bottom[inside])
        a,b = art._pieces(kind,u,t,bias)
        partition = 176 - 52*(a > 0) - 36*(b > 0)
        shadow = np.maximum(art._ridge(a+.038,.027),art._ridge(b+.038,.026))
        seam = np.maximum(art._ridge(a,.020),art._ridge(b,.020))
        sewing = art._embroidery(stitch,u/125.-bias,t)
        sheet[inside] = np.rint(partition-19*shadow+39*seam+32*sewing)
    elif finish == 'woven':
        rgb = art.shade(code,xyz[inside],top[inside],bottom[inside])
        sheet[inside] = np.rint(rgb @ np.array([.2126,.7152,.0722]))
    else:
        sheet[inside] = 104
    sheet[inside & (margin < .0016)] = 52
    return Image.fromarray(sheet.reshape(x.shape))


def _grid_paper(out, name, label, codes, finish, edges):
    from PIL import Image, ImageDraw, ImageFont

    w,h = 489,317
    rows = (len(codes)+1)//2
    sheet = Image.new('RGB',(w*2+22,rows*h+68),'#edf0ec')
    pen = ImageDraw.Draw(sheet)
    bold = ImageFont.load_default(size=18)
    small = ImageFont.load_default(size=13)
    pen.text((19,12), name, font=bold, fill='#202b31')
    pen.text((19,38), label, font=small, fill='#364049')
    for i,code in enumerate(codes):
        x,y = (i%2)*w+10,(i//2)*h+64
        pen.rectangle((x+4,y+3,x+w-5,y+h-6),fill='#fdfefa')
        fore,rear = [f[0] for f in art._TAILORING[code]]
        pen.text((x+14,y+10),f'CD_{code}   {fore} / {rear}',font=bold,fill='#202b31')
        for j,n in ((0,'Front'),(1,'Rear')):
            left = x+14+j*230
            pen.text((left,y+31),n,font=small,fill='#364049')
            sheet.paste(_cut_paper(code,j,finish,edges),(left,y+45))
    sheet.save(out)


def flat_evidence(out):
    from pattern_cut import edges
    from test_necklines import FOCUS

    out.mkdir(parents=True,exist_ok=True)
    for i in range(0,len(CODES),8):
        _grid_paper(out/f'upper-pieces-{i//8+1:02}.png',
                    f'Upper / neutral cutting boards  {i//8+1:02}/07',
                    'Equal scales. No dye: grey regions are sewn cloth pieces; pale strokes are topstitches.',
                    CODES[i:i+8],'neutral',edges)
    priorities = ['027','049','023y','113','027y','024','091',
                  '022','022e','022x','022y']
    assert set(priorities) == {c for pair in FOCUS for c in pair}
    for i in range(0,len(priorities),6):
        _grid_paper(out/f'upper-woven-{i//6+1:02}.png',
                    'Priority cuts / drawn material in luminance',
                    'Position-only shade() on straight cloth planes. No body, lighting or source assets.',
                    priorities[i:i+6],'woven',edges)

if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--flat-evidence':
        flat_evidence(Path(sys.argv[2]))
    else:
        unittest.main()
