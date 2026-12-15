"""Opaque, position-only embroidery for the cloth panels (+Y up, +Z front).

All drafting distances below are in mm. The caller owns the cut, including
which samples belong to the cloth. No atlas, normals or per-tile statistics.
"""
from __future__ import annotations

import numpy as np


# Motif, cut, edging, satin ground, contrasting thread, metal, stone. The cut
# changes the embroidery template; editions are individual commissions.
_DESIGNS = {
    '010':  ('rose',    0, 'pearls', '801035', 'e74769', 'f5cb77', '9b123d'),
    '021':  ('masque',  0, 'piping', '20112f', '672e94', 'd5d5ef', 'd1083a'),
    '021x': ('masque',  1, 'piping', '160e26', '502175', 'c5c4ef', 'ed1642'),
    '022':  ('royal',   2, 'sprigs', '17131f', '891837', 'daa34a', 'cc2138'),
    '022e': ('royal',   0, 'piping', '241421', '9b2543', 'eeb956', 'c92340'),
    '022x': ('royal',   1, 'piping', '191623', '674567', 'd3a14c', '8a42b6'),
    '022y': ('royal',   2, 'pearls', '241928', 'a75766', 'f6d487', 'be224c'),
    '023':  ('fan',     0, 'piping', '8b1026', 'ec4948', 'f6c856', '742339'),
    '023q': ('fan',     2, 'piping', '6f0d27', 'e33352', 'f9cf75', 'c41535'),
    '023y': ('fan',     1, 'piping', '941727', 'f56947', 'eeb857', '4a3265'),
    '024':  ('moon',    0, 'sprigs', '15131f', '60487b', 'f4c664', 'ffac29'),
    '024y': ('moon',    1, 'pearls', '1a1421', '934a60', 'e7b444', 'cc4c27'),
    '025y': ('plume',   2, 'piping', '17368d', '3d91ec', 'bfddff', '3951bb'),
    '027':  ('rose',    1, 'piping', '1b1322', 'b1163f', 'dfafb3', 'ed1742'),
    '027y': ('rose',    2, 'sprigs', '221226', 'db2548', 'eeabbf', '8e0e46'),
    '031':  ('lace',    0, 'pearls', '461465', '9145bc', 'edcd98', 'bd77ee'),
    '031y': ('lace',    1, 'piping', '371256', '844ac1', 'd8b4f5', 'a250e7'),
    '033y': ('crest',   1, 'sprigs', '68112a', 'aa3352', 'e4a361', 'b42530'),
    '034':  ('bow',     0, 'piping', '6e0f30', 'd53358', 'f1b6be', '94183b'),
    '034y': ('bow',     2, 'pearls', '48142b', 'ca234c', 'e6979e', 'f72e51'),
    '036y': ('bow',     1, 'pearls', '3e1037', 'a9436b', 'f0b898', 'cb2866'),
    '037':  ('iris',    0, 'sprigs', '441335', 'ab5ad4', 'e8b960', '71309e'),
    '037y': ('iris',    1, 'pearls', '35102f', '8541bf', 'efd080', 'c475df'),
    '039y': ('plume',   1, 'sprigs', '381677', '9757e1', 'd4b2f5', '773ede'),
    '041':  ('ribbon',  0, 'piping', '17101f', 'b5123d', 'd7bfce', 'ef1c46'),
    '044y': ('laurel',  1, 'sprigs', '073d36', '238e77', '9ee3c6', '199171'),
    '048y': ('laurel',  0, 'sprigs', '0c342f', '19735a', 'e7bc57', '079666'),
    '049':  ('crest',   2, 'piping', '17131d', 'bb1236', 'bdadb5', 'da1546'),
    '049y': ('crest',   0, 'pearls', '271722', 'e22741', 'e5ad99', 'd42340'),
    '050':  ('plume',   0, 'piping', '11236f', '366bd4', 'b3ceff', '3548af'),
    '050y': ('plume',   1, 'pearls', '112d8f', '4e92f8', 'd7eeff', '1f72d1'),
    '052':  ('fan',     1, 'pearls', '0e2153', '375cb1', '9edcf5', '1788bb'),
    '052y': ('fan',     0, 'pearls', '16234e', '4168c5', 'bed4ff', '487dc9'),
    '054':  ('bud',     0, 'pearls', '650d29', 'c5254b', 'f2bf56', 'd62936'),
    '054y': ('bud',     1, 'sprigs', '500e25', 'ae2047', 'ecc46a', 'ed4250'),
    '090':  ('moon',    2, 'piping', '431362', '9755b5', 'edb64e', 'de8b2c'),
    '090y': ('moon',    0, 'pearls', '311153', '7a398e', 'fac865', 'c66adb'),
    '091':  ('rose',    2, 'pearls', '891037', 'df4470', 'f0bbad', 'bd1e57'),
    '091y': ('rose',    1, 'pearls', '710f2f', 'd3375b', 'f8c8b9', 'e8466f'),
    '092':  ('crest',   0, 'sprigs', '101c3e', '435c90', 'bacce5', '4893ca'),
    '092y': ('crest',   1, 'pearls', '191b36', '4e5181', 'c9d7ed', '686fc9'),
    '093':  ('bow',     2, 'piping', '78133c', 'bd2c6f', 'f1bbd1', 'cb1656'),
    '093y': ('bow',     1, 'sprigs', '881444', 'e25783', 'f7c3ce', '8e1346'),
    '097':  ('fan',     2, 'pearls', '231723', '9d1735', 'ecb187', 'd70530'),
    '097y': ('fan',     1, 'sprigs', '381023', 'c8233a', 'deb09d', 'b61446'),
    '098':  ('bud',     2, 'piping', '891624', 'ea5645', 'f3cb59', 'bb2424'),
    '099':  ('lace',    2, 'pearls', '161a2a', '536182', 'cedaf5', '4196af'),
    '099y': ('lace',    0, 'sprigs', '171622', '514366', 'a4bede', '8452b6'),
    '100':  ('moon',    1, 'piping', '171020', '8f173b', 'e7b64a', 'd91739'),
    '107':  ('fan',     0, 'sprigs', '971625', 'e3433c', 'efc454', '163f45'),
    '107q': ('fan',     2, 'sprigs', '720c25', 'd23533', 'f1c562', '2b644a'),
    '113':  ('laurel',  2, 'pearls', '064b3b', '2cb47b', 'f0c552', '177f6b'),
    '114':  ('lace',    1, 'pearls', '1c1221', '995574', 'dc99b0', 'b43f78'),
    '114y': ('lace',    2, 'sprigs', '271727', 'b5677c', 'ebafc6', 'd3235a'),
    '145':  ('iris',    2, 'pearls', '391037', '9649aa', 'cfaaee', 'a661df'),
    '163':  ('rose',    0, 'sprigs', '851027', 'df2d4b', 'f4b692', 'bd2142'),
}
CODES = frozenset(_DESIGNS)
_HALF = np.pi * 125.0


def _rgb(hexcode):
    return np.frombuffer(bytes.fromhex(hexcode), dtype=np.uint8).astype(float)


def _cover(distance, width=1.5):
    """Smooth coverage of the positive side of a signed distance."""
    t = np.clip(.5 + distance / width, 0., 1.)
    return t * t * (3. - 2. * t)


def _blend(rgb, dye, weight):
    rgb += weight[:, None] * (dye - rgb)


def _ridge(x, width):
    return np.exp(-np.square(x / width))


def _stroke(d, radius=1.4):
    return radius - np.abs(d)


def _segment(x, y, ax, ay, bx, by, radius=1.4):
    dx, dy = bx - ax, by - ay
    px, py = x - ax, y - ay
    t = np.clip((px * dx + py * dy) / (dx * dx + dy * dy), 0., 1.)
    return radius - np.hypot(px - t * dx, py - t * dy)


def _leaf(x, y, ax, ay, bx, by, width, bend=0):
    """A tapered, bowed lance; width and bend refer to the midpoint."""
    dx, dy = bx - ax, by - ay
    length = np.hypot(dx, dy)
    px, py = x - ax, y - ay
    t = (px * dx + py * dy) / (length * length)
    profile = 4. * t * (1. - t)
    across = (py * dx - px * dy) / length - bend * profile
    return width * profile - np.abs(across)


def _diamond(x, y, r):
    return (r - np.abs(x) - .72 * np.abs(y)) * .81


class _Needle:
    """Layer thread, shadow and raised edges on an opaque ground."""
    def __init__(self, rgb, x, y, cut, ground, silk, metal, stone):
        self.rgb, self.x, self.y, self.cut = rgb, x, y, cut
        self.ink = ground * .48
        # A coherent broad glint, not a separate crosshatch on each motif.
        flash = _ridge(np.abs(x) - 33. - y * .28, 22.)
        self.silk = silk * (.90 + .29 * flash)[:, None]
        self.metal = metal * (.84 + .28 * flash)[:, None]
        self.stone = stone

    def sew(self, d, color, strength=1.):
        _blend(self.rgb, color, strength * _cover(d))

    def applique(self, d, fill, edge):
        self.sew(d + 2.6, self.ink, .85)
        self.sew(d + 1.3, edge)
        self.sew(d - 1.3, fill)

    def gem(self, x, y, radius):
        d = _diamond(x, y, radius)
        self.applique(d, self.stone, self.metal)
        self.sew(np.minimum(d - 1., -y), self.ink, .43)
        self.sew(_diamond(x + .22 * radius, y - .42 * radius, .27 * radius),
                 self.metal)


def _masque(p):
    x, y, k = np.abs(p.x), p.y, p.cut
    # Split brow, high pointed ears, arched cheeks and two swept eye slits.
    ear = 60 + 9 * k
    brow = 22 + .44 * x - .009 * x * x
    top = np.maximum(brow, 54 + 5 * k - 1.94 * np.abs(x - ear))
    chin = -29 + .47 * x - 8 * _ridge(x - 39, 16)
    mask = np.minimum.reduce([top - y, y - chin, 76 + 4 * k - x])
    p.applique(mask, p.silk, p.metal)
    p.sew(np.minimum(mask - 5, y - brow + 2), p.ink)
    p.sew(np.minimum(mask - 4, _stroke(y - chin - 6)), p.ink)
    eye = _leaf(x, y, 12, -3, 59 + 4 * k, 15, 8, -3.5)
    p.applique(eye, p.ink, p.metal)
    for i in range(3):
        ax, ay = 69 - i * 4, 12 - 9 * i
        bx, by = 115 - i * (9 - k), 38 - 21 * i
        p.sew(_segment(x, y, ax, ay, ax + 14, ay), p.metal)
        p.sew(_segment(x, y, ax + 14, ay, bx, by), p.metal)
    p.gem(p.x, 4 - y, 9)
    p.sew(_segment(x, y, 0, -29, 0, -48), p.metal)
    p.gem(p.x, y + 52, 6)


def _flower(p, bud):
    x, y, k = np.abs(p.x), p.y, p.cut
    p.sew(_segment(x, y, 0, -67, 0, -10), p.metal)
    leaf = _leaf(x, y, 0, -59, 47 + 6*k, -26, 8, -5)
    p.applique(leaf, p.silk, p.metal)
    p.sew(_segment(x, y, 4, -57, 32, -41), p.metal)
    if bud:
        # Upright bud enclosed by a pair of turned-out petals and sepals.
        bud_tip = 52 + 5*k
        p.applique(_leaf(p.x, y, 0, -16, 0, bud_tip, 20 - 3*k), p.silk, p.metal)
        p.sew(_leaf(x, y, 2, 1, 7, 36, 3, -3), p.ink, .68)
        side = _leaf(x, y, 0, -18, 51 - 6*k, 38 + 3*k, 13, -11)
        p.applique(side, p.silk, p.metal)
        p.sew(_leaf(x, y, 0, -22, 65 - 4*k, 9, 5, -9), p.metal)
    else:
        for i in range(5 + k):
            a = i * (2 * np.pi / (5 + k))
            petal = _leaf(p.x, y - 8, 0, 0, 45*np.sin(a), 45*np.cos(a), 12, 5)
            p.applique(petal, p.silk, p.metal)
        p.gem(p.x, y - 8, 9)


def _iris(p):
    x, y, k = np.abs(p.x), p.y, p.cut
    p.sew(_segment(x, y, 0, -70, 0, 1), p.metal)
    p.sew(_leaf(x, y, 1, -69, 27 + 5*k, -35, 5, -4), p.silk)
    # Three standards, then the flared, downturned falls with gold veins.
    outer = _leaf(x, y, 1, -5, 40 + 5*k, 48 - 5*k, 12, -10)
    p.applique(outer, p.silk, p.ink)
    p.sew(_leaf(x, y, 6, 0, 38 + 5*k, 45 - 5*k, 2, -9), p.metal)
    upright = _leaf(p.x, y, 0, -4, 0, 61, 12 + 2*k)
    p.applique(upright, p.silk, p.metal)
    p.sew(_leaf(x, y, 1, 7, 2, 49, 2), p.ink)
    falls = _leaf(x, y, 0, 0, 67 + 4*k, -37 + 6*k, 16, 19)
    p.applique(falls, p.silk, p.metal)
    p.sew(_leaf(x, y, 0, 0, 56 + 4*k, -23 + 6*k, 3, 13), p.metal)
    p.sew(_leaf(x, y, 5, -6, 34, -29, 5, 2), p.silk)
    p.gem(p.x, y, 5)


def _lace(p):
    x, y, k = np.abs(p.x), p.y, p.cut
    # Pointed cathedral bay, cusped tracery, small satellite windows.
    span = 40 + 5*k
    arch = np.minimum(span + 34 - np.hypot(x + 34, y - 1), y + 32)
    p.applique(arch, p.ink, p.silk)
    p.sew(_stroke(arch - 5), p.metal)
    trefoil = np.minimum(np.hypot(x, y - 31) - 11, np.hypot(x - 12, y - 12) - 10)
    p.sew(_stroke(trefoil), p.silk)
    p.sew(_segment(x, y, 0, 3, 0, -26), p.metal)
    p.sew(_segment(x, y, 23, 4, 23, -26), p.silk)
    p.gem(p.x, y - 16, 5)
    tx = x - (span + 20)
    small = np.minimum(35 - np.hypot(np.abs(tx) + 18, y), y + 20)
    p.applique(small, p.ink, p.silk)
    p.sew(_stroke(small - 5), p.metal)
    p.sew(_stroke(np.hypot(tx, y - 6) - 5), p.silk)
    for i in range(3):
        loop = np.hypot(x - i*18, y + 32) - 9
        p.sew(np.minimum(_stroke(loop), -32 - y), p.metal)
        p.sew(_diamond(x - i*18, y + 47, 3), p.silk)


def _moon(p):
    x, y, k = p.x, p.y, p.cut
    # The moon is intentionally asymmetric; its orbital setting is not.
    ring = np.hypot(x, y)
    p.sew(_stroke(ring - 53, 1.2), p.silk)
    p.sew(_stroke(ring - 59, 1.1), p.metal, .76)
    moon = np.minimum(39 - ring, np.hypot(x - 18 - 3*k, y - 10) - 34)
    p.applique(moon, p.metal, p.ink)
    p.sew(_stroke(moon - 5, 1.1), p.ink, .46)
    star = np.maximum(_diamond(x - 19, y - 9, 9),
                      _diamond(y - 9, x - 19, 7))
    p.sew(star, p.metal)
    p.sew(_diamond(x - 19, y - 9, 3), p.stone)
    for i in range(2 + k):
        p.sew(_diamond(np.abs(x) - 72 - 12*i, y - 4*i, 5 - .7*i), p.metal)


def _feather(p, ax, ay, bx, by, width):
    x, y = np.abs(p.x), p.y
    shaft = _segment(x, y, ax, ay, bx, by, 1.3)
    vane = _leaf(x, y, ax, ay, bx, by, width, 2)
    p.sew(vane, p.silk)
    # Slant barbs toward the tip; carve only into the vane.
    for t in (.24, .40, .56, .72):
        cx, cy = ax + t*(bx - ax), ay + t*(by - ay)
        barbs = _segment(x, y, cx, cy, cx + 22, cy - 6, 1.2)
        barbs = np.maximum(barbs, _segment(x, y, cx, cy, cx - 8, cy + 23, 1.2))
        p.sew(np.minimum(barbs, vane), p.ink, .86)
    p.sew(shaft, p.metal)


def _bow(p, plumes):
    if plumes:
        return _ribbon(p)
    x, y, k = np.abs(p.x), p.y, p.cut
    tail = np.minimum(12 - np.abs(x - 8 + .44*y - 5*_ridge(y + 40, 15)),
                      np.minimum(2 - y, y + 55 + 5*k + .6*np.abs(x - 31)))
    p.applique(tail, p.silk, p.ink)
    p.sew(_stroke(tail - 4, 1.15), p.metal, .8)
    loop = np.minimum(56 + 5*k - np.hypot(x, y - 8),
                      4 + .46*x - np.abs(y - .17*x))
    p.applique(loop, p.silk, p.metal)
    p.sew(_leaf(x, y, 8, 0, 48 + 4*k, 11, 7, 2), p.ink, .88)
    p.sew(_leaf(x, y, 8, -5, 44, -4, 2, -2), p.metal)
    p.gem(p.x, y, 11)


def _quill(p, tip, rise, bend, width):
    """Pearl silk: barbs sweep along a bowed rachis, fading at the tip."""
    t = (p.x - 8) / (tip - 8)
    bow = 4*t*(1 - t)
    d = p.y - rise*t - bend*bow
    vane = width*bow - np.abs(d)
    barbs = np.cos(52*t - 2.8*np.abs(d) + .27*d)
    p.sew(np.minimum(vane + .7, tip - p.x), p.ink, .82)
    p.sew(vane, p.metal, .45 + .16*barbs + .1*np.tanh(d))
    p.sew(np.minimum(vane, _stroke(d, .50)), _rgb('ddcbd1'), .94)


def _ribbon(p):
    # Small asymmetric spray behind the knot, not two stiff outspread wings.
    _quill(p, 41, 22, 5.9, 3.2)
    _quill(p, 45, 7.7, .05, 2.2)
    x, y = np.abs(p.x), p.y
    turn = np.tanh(p.x / 4)
    # Hanging ends twist back towards the centre; recess the short end.
    drop = -y / (25 - 3*turn)
    across = x - (4 + 11*drop + 3*np.sin(5*drop) + turn)
    bias = across - 1.7*np.cos(drop*6)
    notch = 22*(1 - drop) + .8*np.abs(across) - .28*across
    tail = np.minimum(3.9 + .8*drop - np.abs(across), np.minimum(-y, notch))
    p.sew(tail + 1.5, p.ink, .56)
    body = .72 + .26*_ridge(drop - .78, .27) - .43*_ridge(bias + 1, 1.3)
    p.sew(tail, p.silk * body[:, None])
    p.sew(tail, p.metal, .37*_ridge(bias - 1.6, .95)*_ridge(drop - .61, .28))
    p.sew(_stroke(tail - 1, .48), p.metal, .19)

    # Two turns of the same bias-cut ribbon. The bottom loop peeks out
    # under the top one. Pinch each at the knot and roll the far edge over.
    for span, lift, flare in ((23 + 1.3*turn, -4.5, 3.5), (19 - 1.4*turn, 3., 6.4)):
        t = np.clip(x / span, 0., 1.)
        centre = lift*t + (1.1 - .7*turn)*np.sin(np.pi*t) - .022*p.x
        width = 2.6 + flare*t
        across = (y - centre) / width
        rolled = np.maximum(0., x - span + 5)
        loop = 5 - np.hypot(rolled, 5*across)
        # Returning lining, a deep curved tuck and a soft crossing glint.
        tuck = across - .17*np.sin(3.8*t) + .035*turn
        glint = x - .67*span + 1.8*across
        light = .68 + .57*_ridge(glint, 3.4) - .36*_ridge(tuck, .31)
        light *= 1 - .83*_ridge(tuck, .22)*_ridge(t - .62, .31)
        light *= 1 - .37*_ridge(x - 4, 2) - .19*_ridge(loop - 1.2, .7)
        p.sew(loop + 1.1, p.ink, .53)
        p.sew(loop, p.silk * light[:, None])
        p.sew(loop, p.metal, .53*_ridge(glint, 1.9)*_ridge(tuck - .54, .31))
        p.sew(_stroke(loop - .35, .4), p.metal, .28)

    # A folded satin wrap in place of a large, hard-edged jewel.
    wrap = p.x + .23*y + .02*y*y
    knot = 4.6 - np.hypot(wrap, .73*y)
    p.sew(knot + 1.1, p.ink, .78)
    p.sew(knot, p.silk * (.67 + .44*_ridge(y - .38*p.x, 3))[:, None])
    p.sew(knot, p.ink, .54*_ridge(wrap - 2, 1.25))
    p.sew(knot, p.metal, .64*_ridge(wrap + 1.5, .89)*_ridge(y - 1, 2.9))


def _laurel(p):
    x, y, k = np.abs(p.x), p.y, p.cut
    for i in range(4):
        ax, ay = 9 + 12*i, -44 + 21*i
        bx, by = ax + 38 + 4*k, ay + 15 + 3*i
        leaf = _leaf(x, y, ax, ay, bx, by, 8, -3.)
        p.applique(leaf, p.silk, p.metal)
        p.sew(_segment(x, y, ax, ay, bx - 10, by - 7), p.ink)
        p.sew(_leaf(x, y, ax, ay, ax - 6, ay + 34, 5, 3), p.silk)
    p.sew(_segment(x, y, 0, -60, 58, 41), p.metal)
    p.gem(p.x, y + 14, 11)


def _crest(p):
    x, y, k = np.abs(p.x), p.y, p.cut
    p.applique(_diamond(x, y, 39 + 3*k), p.ink, p.metal)
    p.sew(_stroke(_diamond(x, y, 29)), p.silk)
    for i in range(3):
        p.sew(_segment(x, y, 38 + 8*k, -12 - 10*i, 92 - 11*i, 31 - 12*i),
              p.metal if i == 0 else p.silk)
    p.gem(p.x, y, 14)


def _royal(p):
    """Crowned escutcheon. Work in local distances, not raster steps."""
    x, y, k = np.abs(p.x), p.y, p.cut
    # Wind a strand of gold and a paler filament around the same form.
    ray = y + .37*p.x + 1.5*np.cos(.35*p.x)
    p.metal *= (.80 + .28*_ridge(ray - 6, 3) + .25*_ridge(ray + 11, 4))[:, None]
    # A curved shield with a raised double welt and a shaded black field.
    breadth = 13 + .8*k
    shoulder = 10 + 3*_ridge(x, 6) - y
    point = y + 21 - .52*x - .045*x*x
    lower = point / np.hypot(1., .52 + .09*x)
    shield = np.minimum(np.minimum(breadth - x, lower), shoulder)
    p.sew(shield + 2, p.ink)
    p.sew(shield, p.ink * (1. + .6*_ridge(p.x + 4, 4))[:, None])
    p.sew(_stroke(shield, 1.12), p.metal)
    p.sew(_stroke(shield - .52, .40), _rgb('ffe4a3'), .65)
    p.sew(_stroke(shield - 2.7, .50), p.metal, .82)

    # Curving mantling and paired acanthus tips flank the shield.
    reach = 35 + 2*k
    stem = _leaf(x, y, 15, -13, reach, 10, 1.45, -3)
    p.sew(stem + .9, p.ink)
    p.sew(stem, p.metal)
    leaf = _leaf(x, y, 17, -10, 21 + 2*k, 11, 2.7, -2)
    p.sew(leaf, p.metal)
    p.sew(_leaf(x, y, 18, -8, 21 + 2*k, 9, .55, -1.5), p.ink, .71)
    p.sew(_leaf(x, y, 19, -11, reach, -4 - k, 1.7, -1.2), p.metal)
    p.sew(_leaf(x, y, 16, -16, reach - 6, -12, 1.3, -1.6), p.metal, .72)
    # Small coronet with a bowed band and individually set finials.
    band = 15.5 - .014*x*x
    p.sew(np.minimum(_stroke(y - band, 1.1), 11 - x), p.metal)
    p.sew(_segment(x, y, 9, 14, 12 + .7*k, 20, .88), p.metal)
    p.sew(_leaf(x, y, 3, 15, 6, 21 + k, 1.55, -.6), p.metal)
    p.sew(1.56 - np.hypot(x - 12 - .7*k, y - 20), p.metal)
    p.sew(_diamond(x, y - 21, 3.1), p.metal)
    p.sew(_diamond(x, y - 21, 1.4), p.stone)
    # A fleur-de-lis with two recurved leaves, enamel and a suspended drop.
    p.sew(_leaf(x, y, 0, -6, 0, 9, 2.25), p.metal)
    p.sew(_leaf(x, y, 1, -5, 8 + .55*k, 0, 1.8, 3.5), p.metal)
    p.sew(_leaf(x, y, 0, -5, 5, -10, 1.3, -1), p.metal)
    p.sew(_diamond(x, y + 9, 2.5), p.metal)
    stone = _diamond(x, y + 4, 3.)
    p.sew(stone + 1.2, p.metal)
    p.sew(stone, p.stone)
    p.sew(1. - np.hypot(p.x + .7, y + 3.), p.metal, .9)
    p.sew(_diamond(x, y + 24.5, 1.95), p.metal)


def _fan(p):
    x, y, k = np.abs(p.x), p.y, p.cut
    for i in range(4):
        bx, by = 18 + 21*i, 51 - (5 + k)*i*i
        p.applique(_leaf(x, y, 0, -35, bx, by, 8 + k, 6), p.silk, p.metal)
        p.sew(_segment(x, y, bx - 3, by - 4, bx - 10, by - 17), p.ink)
    p.gem(p.x, y + 34, 10)


def _plume(p):
    _feather(p, 0, -35, 73 + 6*p.cut, 54, 16)
    _feather(p, 6, -42, 99, 7 - 7*p.cut, 10)
    p.gem(p.x, p.y + 28, 10)


_FRONT = {
    'masque': _masque, 'moon': _moon, 'iris': _iris, 'lace': _lace,
    'bow': lambda p: _bow(p, False), 'ribbon': lambda p: _bow(p, True),
    'royal': _royal,
    'bud': lambda p: _flower(p, True), 'rose': lambda p: _flower(p, False),
    'laurel': _laurel, 'fan': _fan, 'crest': _crest, 'plume': _plume,
}


def _back(p):
    """A scalloped yoke, split tails and a jewelled fastening."""
    x, y, k = np.abs(p.x), p.y, p.cut
    inside = y - 3 - (35 + 4*k) * (1 - _ridge(x, 56 + 9*k)) - 100*(x/125)**4
    p.sew(inside, p.ink, .55)
    p.sew(_stroke(inside), p.silk)
    p.sew(_stroke(inside - 6, 1.1), p.metal)
    p.sew(_segment(x, y, 0, 4, 0, -85, 3), p.ink)
    p.sew(_segment(x, y, 4, -5, 4, -84, 1.1), p.silk)
    plume = _leaf(x, y, 4, -5, 54 + 8*k, -42, 7, 7)
    p.applique(plume, p.silk, p.metal)
    p.sew(_leaf(x, y, 5, 5, 37, 30, 5, 4), p.metal)
    p.gem(p.x, y, 9)
    for drop in (25, 45, 65):
        p.sew(_diamond(x, y + drop, 4), p.metal)


def _sample(design, xyz, top, bottom):
    motif, cut, edging, *colors = design
    ground, silk, metal, stone = map(_rgb, colors)
    # Local dyes only: the separate skirt chart shares the original swatches.
    if motif == 'ribbon':
        silk, metal, stone = map(_rgb, ('ab3756', 'c5aab2', 'b44162'))
    elif motif == 'royal':
        ground = .58*ground + .42*_rgb('0a0a13')
        silk *= .69
    x, y, z = xyz.T
    # Use the common 14:11 drafting ellipse. There is no -pi/+pi jump:
    # the front and back are measured from their own centre seams.
    front = 125 * np.arctan2(np.abs(x) * (11 / 14), z)
    back = _HALF - front
    side = np.minimum(front, back)
    height = 1000 * (top - bottom)
    t = np.clip(1000 * (y - bottom) / height, 0., 1.)
    # Contract the cloth's vertical layout for a cropped panel. Keep edge
    # tapes in physical units even when the seam curves through a short cut.
    v = (t - .60) * (165 + .30 * height)
    waist = _ridge(t - .30, .28)
    inner = 52 + 6*cut - 17*waist + 8*t
    outer = 118 - 6*cut - 22*waist + 18*t*t
    # Keep the inlaid cords outside the front needlework, even on taller
    # cloth. The rear yoke retains its original bias.
    fitted = motif in ('royal', 'ribbon')
    if fitted:
        scale = np.clip(height / 125, .80, 2.4)
        centre = .60 if motif == 'ribbon' else .50
        # Each successive cut takes 12 mm out of the space between the
        # two cords. Leave a visible channel for the line of stitches.
        ease = np.minimum(47*(scale - .8), 48 - 12*cut)*_ridge(t - centre, .46)
        inner += np.where(front < back, ease, 0.)
    inset = side - inner
    join = side - outer
    rib = side - (outer + 47 + 8*waist)
    # Different panels have different satin bias. Leave dark breathing
    # room at each side seam and ease the highlights into the set-in pieces.
    satin = .86 + .12*t + .08*_ridge(t - .73, .16)
    satin -= .20*_cover(side - 155, 72) + .13*_ridge(inset - 3, 6)
    sheen = .13*_ridge(inset - 19 + 7*t, 14) + .08*_ridge(join - 21, 18)
    sheen += .055*_ridge(side - 20 - 6*waist, 13)
    rgb = ground * satin[:, None]
    _blend(rgb, silk, .18*_cover(inset, 5) * _cover(-join, 8))
    _blend(rgb, ground*.54, .73*_cover(join, 5))
    _blend(rgb, metal, sheen)
    # Contour pleats sweep up from the lower front and return over the back.
    sweep = v + 72 - 25*_ridge(side - 86, 62)
    for offset in (0, 13):
        fold = sweep - offset
        rgb *= (1 + .16*_ridge(fold - 1.7, 2.6) - .23*_ridge(fold + 2.1, 3.3))[:, None]
    # Bias folds taper into a set-in seam. Use physical length for the
    # stitch pitch, so curved or shallow cuts do not squash the thread.
    grain = t * height
    dart = join + 13 + 10*_ridge(t - .26, .33)
    rgb *= (1 - .21*_ridge(dart, 3)*waist)[:, None]
    _blend(rgb, metal, .12*_ridge(dart + 6, 5)*waist)
    stitch = _ridge(join + 7, .83) * _cover(np.cos(1.35*grain + .04*side), .85)
    _blend(rgb, metal, .46*stitch)
    if motif == 'ribbon':
        # Tulle on the bias, eased over the folds. Two unequal yarns,
        # bent by the drape; ink and reflected light only, no alpha.
        warp = side + 2.7*np.sin(.12*grain + .05*side) + 3*waist
        weft = grain + 4*np.sin(.07*side - .03*grain)
        a = _ridge(np.sin(.29*warp + .19*weft), .27)
        b = _ridge(np.sin(.31*warp - .17*weft), .24)
        gauze = _cover(-join, 15) * (.45 + .55*_ridge(inset - 9, 47))
        _blend(rgb, ground*.27, gauze*(.43*a + .36*b))
        _blend(rgb, metal, gauze*(.048*a + .088*a*b))
    bone = np.minimum(np.abs(inset), np.abs(join))
    _blend(rgb, ground*.40, _cover(4.6 - bone, 2.6))
    cord = silk
    if fitted:
        cord = silk * (.51 + .35*_ridge(bone - 1.3, .8))[:, None]
    _blend(rgb, cord, _cover(2.5 - bone))
    _blend(rgb, metal, .68*_cover(_stroke(join + 3.4, 1.1)))
    _blend(rgb, silk, .52*_cover(_stroke(rib, 1.6)))
    # Place the secondary threadwork on the curved lower facing, away
    # from the crest. Short panels retain just their narrow edge tapes.
    if edging != 'piping':
        rise = t * height - 21 - 10*_ridge(side - 76, 36)
        weight = _cover(height - 122, 54)
        _blend(rgb, silk, weight * _cover(_stroke(rise, 1.25)))
        if edging == 'pearls':
            drop = np.hypot(side - 76, rise - 1)
            _blend(rgb, ground*.45, weight * _cover(8 - drop))
            _blend(rgb, metal, weight * _cover(5 - drop))
            _blend(rgb, stone, weight * _cover(2.5 - drop))
        else:
            sprig = np.maximum(_leaf(side, rise, 53, 0, 79, 10, 4, 1),
                               _leaf(side, rise, 81, 0, 111, 8, 4, -1))
            _blend(rgb, metal, weight * _cover(sprig))
    # Keep the larger of the two central ornaments well clear of side seams.
    for arc, paint in ((front, _FRONT[motif]), (back, _back)):
        region = (arc < 126) & (v > -91)
        u = np.copysign(arc[region], x[region])
        local_v = v[region]
        style = cut
        if fitted and paint is not _back:
            # Draft both axes at the same scale. Even an 80 mm cut keeps
            # both tapes clear; use local height, never a batch statistic.
            h = height[region]
            u /= scale[region]
            local_v = (t[region] - centre)*h / scale[region]
            if paint is _royal and edging == 'sprigs':
                style = 3
        panel = _Needle(rgb[region], u, local_v, style, ground, silk, metal, stone)
        paint(panel)
        rgb[region] = panel.rgb

    # Finish both edges last. Padded samples have exactly the colour of
    # the corresponding edge texel, not the untrimmed background satin.
    edge = np.minimum(t, 1 - t) * height
    if motif == 'ribbon':
        # Keep the binding a muted rose, not a white/red outline.
        metal = metal * (.53 + .24*_ridge(edge - 2, .8))[:, None]
        silk = silk * (.52 + .36*_ridge(edge - 5, 1.4))[:, None]
    _blend(rgb, ground*.44, _cover(11 - edge))
    _blend(rgb, silk, _cover(8 - edge))
    _blend(rgb, metal, _cover(_stroke(edge - 10, 1.2)))
    _blend(rgb, metal, _cover(3.2 - edge))
    return np.rint(np.clip(rgb, 0, 255)).astype(np.uint8)


def shade(code: str, xyz: np.ndarray, top: np.ndarray, bottom: np.ndarray) -> np.ndarray:
    """Return opaque uint8[N,3] sRGB. Positions and both edge heights are in metres."""
    design = _DESIGNS[code]
    xyz, top, bottom = map(np.asarray, (xyz, top, bottom))
    if xyz.ndim != 2 or xyz.shape[1] != 3 or top.shape != (len(xyz),) or bottom.shape != top.shape:
        raise ValueError('expected xyz (N, 3) and top, bottom (N,)')
    result = np.empty(xyz.shape, dtype=np.uint8)
    for i in range(0, len(xyz), 32768):
        tile = slice(i, i + 32768)
        p, hi, lo = (np.asarray(a[tile], dtype=float) for a in (xyz, top, bottom))
        if not (np.isfinite(p).all() and np.isfinite(hi).all() and np.isfinite(lo).all()):
            raise ValueError('non-finite cloth position or edge')
        if np.any(hi <= lo):
            raise ValueError('top must be above bottom')
        result[tile] = _sample(design, p, hi, lo)
    return result
