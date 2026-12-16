"""Opaque upper cloth: sewn pieces, woven fields and stitches in bind space.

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

# Per edition: the front and back each specify the sewn construction, the two
# cloth weaves, embroidery path and signed placement on the cut.
_TAILORING = {
    '010': (('scallops', 'satin', 'dobby', 'petals', -0.08), ('stepturned', 'crepe', 'faille', 'seeds', 0.19)),
    '021': (('lancet', 'satin', 'twill', 'tracery', 0.0), ('pavilion', 'slub', 'jacquard', 'reeds', -0.2)),
    '021x': (('fold', 'plisse', 'satin', 'chevrons', 0.24), ('cowl', 'faille', 'slub', 'lattice', 0.21)),
    '022': (('blade', 'twill', 'duchesse', 'fans', -0.18), ('cascade', 'satin', 'plisse', 'stars', 0.19)),
    '022e': (('coronet', 'faille', 'jacquard', 'seeds', 0.0), ('trough', 'gauze', 'duchesse', 'fans', 0.02)),
    '022x': (('lancet', 'duchesse', 'crepe', 'spines', -0.08), ('petals', 'dobby', 'plisse', 'reeds', -0.03)),
    '022y': (('cross', 'slub', 'satin', 'rails', 0.19), ('tails', 'faille', 'jacquard', 'chevrons', -0.14)),
    '023': (('fan', 'plisse', 'slub', 'fans', -0.19), ('basque', 'twill', 'jacquard', 'petals', 0.11)),
    '023q': (('foldback', 'satin', 'dobby', 'reeds', 0.16), ('stairs', 'duchesse', 'satin', 'lattice', -0.09)),
    '023y': (('stairs', 'faille', 'satin', 'tracery', -0.22), ('cascade', 'slub', 'jacquard', 'drops', 0.32)),
    '024': (('kimono', 'twill', 'slub', 'vines', -0.23), ('slit', 'gauze', 'crepe', 'petals', 0.33)),
    '024y': (('lapels', 'duchesse', 'plisse', 'drops', 0.17), ('fold', 'slub', 'faille', 'chevrons', -0.23)),
    '025y': (('facet', 'dobby', 'satin', 'spines', 0.17), ('basque', 'faille', 'gauze', 'lattice', -0.18)),
    '027': (('basque', 'gauze', 'satin', 'reeds', -0.04), ('slit', 'crepe', 'plisse', 'fans', -0.06)),
    '027y': (('petals', 'crepe', 'jacquard', 'petals', 0.03), ('pavilion', 'satin', 'twill', 'vines', -0.27)),
    '031': (('pavilion', 'faille', 'duchesse', 'rails', 0.06), ('swallow', 'gauze', 'satin', 'seeds', 0.0)),
    '031y': (('tulip', 'plisse', 'jacquard', 'vines', 0.26), ('cascade', 'crepe', 'satin', 'petals', -0.26)),
    '033y': (('lapels', 'twill', 'duchesse', 'rails', -0.07), ('tails', 'faille', 'satin', 'seeds', 0.02)),
    '034': (('lancet', 'faille', 'duchesse', 'chevrons', -0.24), ('ribs', 'slub', 'twill', 'rails', 0.2)),
    '034y': (('stairs', 'satin', 'faille', 'stars', 0.11), ('sailor', 'gauze', 'jacquard', 'lattice', -0.24)),
    '036y': (('fold', 'duchesse', 'crepe', 'spines', -0.03), ('tabard', 'slub', 'satin', 'rails', 0.18)),
    '037': (('arch', 'gauze', 'satin', 'petals', 0.0), ('heartline', 'twill', 'slub', 'drops', 0.22)),
    '037y': (('swallow', 'slub', 'faille', 'reeds', -0.19), ('basque', 'plisse', 'jacquard', 'spines', -0.13)),
    '039y': (('clerestory', 'crepe', 'jacquard', 'tracery', 0.02), ('coronet', 'plisse', 'satin', 'fans', -0.07)),
    '041': (('fan', 'gauze', 'satin', 'spines', 0.02), ('kimono', 'gauze', 'faille', 'vines', 0.13)),
    '044y': (('planes', 'twill', 'slub', 'lattice', 0.25), ('ribs', 'jacquard', 'crepe', 'chevrons', -0.17)),
    '048y': (('petals', 'satin', 'gauze', 'vines', -0.12), ('lancet', 'plisse', 'slub', 'reeds', 0.12)),
    '049': (('ribs', 'duchesse', 'twill', 'lattice', 0.03), ('blade', 'satin', 'jacquard', 'chevrons', -0.3)),
    '049y': (('blade', 'faille', 'plisse', 'drops', 0.31), ('stairs', 'duchesse', 'satin', 'spines', 0.18)),
    '050': (('wave', 'satin', 'plisse', 'drops', 0.18), ('cowl', 'crepe', 'gauze', 'reeds', -0.12)),
    '050y': (('stairs', 'faille', 'slub', 'rails', -0.11), ('coronet', 'satin', 'twill', 'seeds', 0.04)),
    '052': (('snowcap', 'duchesse', 'gauze', 'seeds', -0.06), ('snowcap', 'satin', 'crepe', 'spines', -0.08)),
    '052y': (('tails', 'slub', 'dobby', 'stars', 0.15), ('stairs', 'faille', 'satin', 'chevrons', -0.21)),
    '054': (('arch', 'crepe', 'duchesse', 'drops', -0.18), ('waterfall', 'satin', 'slub', 'vines', 0.29)),
    '054y': (('fan', 'plisse', 'jacquard', 'spines', 0.22), ('petals', 'faille', 'twill', 'tassels', -0.27)),
    '090': (('petals', 'jacquard', 'satin', 'seeds', 0.13), ('coronet', 'twill', 'slub', 'chevrons', 0.23)),
    '090y': (('blade', 'twill', 'gauze', 'stars', -0.3), ('basque', 'crepe', 'satin', 'spines', 0.15)),
    '091': (('heartline', 'satin', 'duchesse', 'petals', 0.09), ('pavilion', 'brocade', 'satin', 'rails', -0.09)),
    '091y': (('wave', 'faille', 'crepe', 'petals', 0.29), ('tails', 'plisse', 'slub', 'reeds', -0.06)),
    '092': (('sailor', 'slub', 'satin', 'basting', -0.07), ('kimono', 'faille', 'twill', 'lattice', -0.28)),
    '092y': (('kimono', 'duchesse', 'faille', 'chevrons', 0.13), ('planes', 'slub', 'gauze', 'drops', -0.13)),
    '093': (('scallops', 'jacquard', 'faille', 'seeds', -0.22), ('wave', 'crepe', 'plisse', 'petals', 0.17)),
    '093y': (('cascade', 'duchesse', 'crepe', 'petals', 0.27), ('oval', 'brocade', 'plisse', 'vines', -0.22)),
    '097': (('quill', 'duchesse', 'slub', 'reeds', -0.24), ('fold', 'faille', 'satin', 'spines', 0.26)),
    '097y': (('tailored', 'twill', 'faille', 'chevrons', -0.12), ('clerestory', 'jacquard', 'satin', 'petals', -0.2)),
    '098': (('tails', 'faille', 'duchesse', 'stars', 0.22), ('stairs', 'crepe', 'slub', 'rails', 0.27)),
    '099': (('tabard', 'gauze', 'slub', 'tracery', -0.1), ('lancet', 'satin', 'dobby', 'spines', -0.29)),
    '099y': (('fold', 'satin', 'twill', 'lattice', -0.28), ('basque', 'faille', 'jacquard', 'seeds', 0.31)),
    '100': (('switchback', 'duchesse', 'crepe', 'vines', 0.12), ('foldback', 'plisse', 'twill', 'stars', 0.31)),
    '107': (('kimono', 'satin', 'plisse', 'fans', -0.09), ('petals', 'dobby', 'satin', 'tassels', 0.31)),
    '107q': (('tails', 'jacquard', 'satin', 'spines', 0.04), ('arch', 'crepe', 'gauze', 'vines', 0.12)),
    '113': (('pavilion', 'twill', 'plisse', 'lattice', 0.24), ('facet', 'jacquard', 'slub', 'stars', -0.32)),
    '114': (('lapels', 'plisse', 'crepe', 'chevrons', -0.01), ('blade', 'twill', 'satin', 'rails', 0.32)),
    '114y': (('stairs', 'slub', 'satin', 'rails', 0.25), ('basque', 'faille', 'plisse', 'fans', -0.25)),
    '145': (('cascade', 'twill', 'duchesse', 'tracery', -0.32), ('tails', 'slub', 'jacquard', 'chevrons', 0.26)),
    '163': (('coronet', 'jacquard', 'faille', 'stars', 0.18), ('wave', 'brocade', 'satin', 'reeds', -0.29)),
}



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


_APPLIQUES = {
    'masque': _masque, 'moon': _moon, 'iris': _iris, 'lace': _lace,
    'ribbon': _ribbon, 'royal': _royal,
    'bud': lambda p: _flower(p, True), 'rose': lambda p: _flower(p, False),
}


def _pieces(kind, u, t, bias):
    """Two cloth joins in the unfolded piece, positive towards the inlay."""
    x = u/125.-bias
    arch = 4*t*(1-t)
    if kind == 'scallops':
        return .67-abs(x+.09*np.cos(8*t)), t-.34-.13*np.cos(14*x)
    if kind == 'lancet':
        return .55-.39*t-abs(x), t-.31-.56*abs(x-.06)
    if kind == 'fold':
        return x-.95*(t-.45)+.18*arch, -x-.66*(t-.65)-.19
    if kind == 'slit':
        return .21+.45*abs(t-.78)-abs(x), t-.63+.38*np.maximum(abs(x)-.17, 0.)
    if kind == 'blade':
        return x-.96*(t-.46)+.16, .08-x-.24*t
    if kind == 'cascade':
        return t-.69+.55*x-.17*x*x, t-.33-.54*x+.20*np.cos(3*x)
    if kind == 'coronet':
        return t-.56-.12*np.cos(8.6*x), .69-.24*arch-abs(x+.10*t)
    if kind == 'petals':
        right = 1-np.hypot((x-.37-.11*t)/.48, (t-.41+.22*x)/.56)
        left = 1-np.hypot((x+.34+.15*t)/.48, (t-.50-.24*x)/.63)
        return right, left
    if kind == 'cross':
        return x+.77*(t-.50)+.15, -x+.75*(t-.51)+.11
    if kind == 'tails':
        return t-.27-.68*abs(abs(x)-.39), .73-abs(x+.11-.26*t)
    if kind == 'fan':
        return x-(t-.12)*.97+.30, -x-(t-.20)*1.14+.48
    if kind == 'basque':
        return t-.63+.69*abs(x-.08), .37+.11*t-abs(x)
    if kind == 'stairs':
        step = .46+.13*np.tanh((x-.18)*13)-.14*np.tanh((x+.47)*14)
        return t-step, x+.52*np.tanh((t-.64)*14)+.25
    if kind == 'kimono':
        return x+1.04*(t-.52)+.13, -x+.38*(t-.59)-.21
    if kind == 'lapels':
        lip = abs(x)-(.91-.91*t+.10*np.sin(7*t))
        return lip, t-.51-.33*abs(x+.18)
    if kind == 'pavilion':
        return t-.72+.32*x*x, .36+.19*arch-abs(x+.07*t)
    if kind == 'ribs':
        return .30+.13*(1-arch)-abs(x), .77-.24*arch-abs(x-.06)
    if kind == 'arch':
        return t-.46-.25*x*x, t-.76+.28*np.hypot(x,.19)
    if kind == 'wave':
        return t-.38-.16*np.sin(4.8*x+.4), x+.32*np.sin(4.3*(t-.61))-.11
    if kind == 'tailored':
        return .31+.28*t-abs(x), t-.56-.40*x-.12*np.cos(6*x)
    if kind == 'tabard':
        return .29+.19*t-abs(x), t-.33+.42*np.maximum(abs(x)-.28,0.)
    if kind == 'swallow':
        return t-.59-.80*abs(x-.08)+.50*x*x, x+.45*np.cos(4.8*t)-.12
    if kind == 'sailor':
        rail = t-.66-.28*np.minimum(abs(x),.44)
        return rail, .25+.23*t-abs(x+.13)
    if kind == 'facet':
        point = .52-.52*abs(t-.58)-abs(x-.37*(t-.40))
        return point, t-.60+.59*abs(x+.14)
    if kind == 'foldback':
        return -.63+x+.92*arch, t-.72+.43*np.cos(3.5*x)
    if kind == 'switchback':
        return x+.31-.67*np.tanh((t-.54)*8), t-.36-.37*abs(x+.19)
    if kind == 'planes':
        return x+.21+1.03*(t-.47), t-.65-.42*x+.19*abs(x+.33)
    if kind == 'clerestory':
        crown = .53-.26*abs(t-.64)-abs(x)
        return crown, t-.49+1.17*abs(abs(x)-.36)
    if kind == 'heartline':
        return t-.51-.56*abs(x)+.68*x*x, .63-.49*t-abs(x)
    if kind == 'snowcap':
        shelf = .68-.18*np.cos(5.9*x)+.055*np.cos(19*x)
        return t-shelf, t-.26-.13*np.cos(11*x)
    if kind == 'tulip':
        cup = 1-np.hypot((x-.30+.57*t)/.63,(t-.43-.31*x)/.70)
        return cup, t-.67-.26*x
    if kind == 'quill':
        stem = x-.42+.78*t
        return .21+.28*arch-abs(stem), t-.38-.57*x*x
    if kind == 'stepturned':
        return .51+ .15*np.tanh(11*(x-.32))+.13*np.tanh(13*(x+.33))-t, .34-.56*t-x
    if kind == 'oval':
        return 1-np.hypot((x-.26*t)/.67, (t-.69)/.43), x+.32*t-.46
    if kind == 'trough':
        return t-.33-.43*x*x, t-.76+.22*np.cos(4.9*x)
    if kind == 'cowl':
        return t-.47-.38*np.sqrt(x*x+.034), t-.72-.30*x-.14*x*x
    if kind == 'waterfall':
        return t-.28+.79*x-.20*x*x, t-.57+.69*x+.16*x*x
    raise KeyError(kind)


def _grain(kind, x, y):
    """Natural yarn pitches in millimetres of the physical panel."""
    if kind == 'satin':
        return .50+.34*np.cos(.095*x+.038*y)+.095*np.cos(.84*x+.21*y)
    if kind == 'duchesse':
        return .45+.43*_ridge(np.sin(.13*x-.054*y), .36)
    if kind == 'faille':
        return .51+.31*np.cos(.78*y+.021*x)+.11*np.cos(1.56*y+.09*x)
    if kind == 'twill':
        return .49+.32*np.cos(.51*x-.67*y)+.09*np.sin(1.02*x-1.34*y)
    if kind == 'dobby':
        return .42+.43*_ridge(np.sin(.23*x)*np.sin(.29*y), .27)
    if kind == 'gauze':
        return .27+.32*_ridge(np.sin(.45*x+.33*y), .29)+.26*_ridge(np.sin(.45*x-.33*y), .25)
    if kind == 'crepe':
        return .48+.19*np.sin(.53*x+.77*y)*np.cos(.62*x-.62*y)+.17*np.cos(1.31*x+.37*y)
    if kind == 'jacquard':
        return .38+.48*_ridge(np.cos(.25*x+.18*y)+np.cos(.25*x-.18*y)-.46,.50)
    if kind == 'plisse':
        return .46+.34*np.cos(.37*x+.16*y)+.11*np.cos(.74*x+.32*y-1.3)
    if kind == 'slub':
        return .40+.41*_ridge(np.sin(.65*x+.29*np.sin(.26*y)),.30)+.10*np.cos(.29*y)
    if kind == 'brocade':
        return .27+.55*_ridge(np.cos(.31*x)+np.sin(.39*y)-.80,.64)
    raise KeyError(kind)


def _embroidery(kind, x, t):
    """Couched thread paths, not metallic hardware or textured silhouettes."""
    if kind == 'petals':
        r = np.hypot(x, (t-.49)*2.0)
        return _ridge(r-.49-.16*np.cos(5*np.arctan2(x,t-.49)), .027)
    if kind == 'fans':
        ray = np.arctan2(x,(.77-t)*1.9)
        r = np.hypot(x,(.77-t)*1.9)
        ribs = _ridge(np.sin(7*ray)*r,.020)*_cover(.75-r,.045)
        curl = _ridge(r-.76-.036*np.cos(9*ray),.022)
        return np.maximum(ribs,curl)*_cover(.76-t,.08)
    if kind == 'chevrons':
        return np.maximum.reduce([_ridge(t-b-.37*abs(x+.07),.015) for b in (.17,.35,.54)])
    if kind == 'lattice':
        diagonal = np.minimum(abs(np.sin(9*x-13*t)),abs(np.sin(9*x+13*t)))
        return _ridge(diagonal,.18)*_cover(.86-abs(x),.10)
    if kind == 'reeds':
        sweep = x+.26*np.sin(2.9*t)-.31*t
        return _ridge(np.sin(17*sweep),.18)*_ridge(t-.53,.30)*_cover(.86-abs(x),.12)
    if kind == 'seeds':
        node = np.hypot(np.sin(13*x),np.sin(18*t+2.5*np.cos(3*x)))
        return _ridge(node,.25)
    if kind == 'tracery':
        return np.maximum(_ridge(t-.73+.70*abs(x),.017),
                          _ridge(t-.61+.46*abs(x),.015))
    if kind == 'vines':
        stem = x-.30*np.sin(6*t+1.2)
        branch = _ridge(stem-.13*np.sin(32*t),.022)
        return np.maximum(_ridge(stem,.016),branch)*_ridge(t-.54,.36)
    if kind == 'stars':
        local = .31*np.sin(4.75*x)+.50
        return _ridge(abs(np.sin(13*x))+5.5*abs(t-local),.34)
    if kind == 'spines':
        stem = x+.39*(t-.18)
        return np.maximum(_ridge(stem,.020),
                          _ridge(np.sin(17*(t-.55*abs(stem))),.14)
                          *_cover(.39-abs(stem),.036))*_ridge(t-.55,.34)
    if kind == 'drops':
        r = np.hypot((x+.41*(t-.55))*1.30,(t-.48)*2.35)
        return np.maximum(_ridge(r-.49,.025), .72*_ridge(r-.63,.016))
    if kind == 'rails':
        return _ridge(np.sin(22*(t+.16*x-.09*x*x)),.18)*_cover(.98-abs(x),.075)
    if kind == 'basting':
        return _ridge(np.sin(11*x),.23)*_ridge(t-.53+.16*x,.037)
    if kind == 'tassels':
        falls = np.hypot(np.sin(10.6*x),4.8*(t-.43+.13*x))
        return np.maximum(_ridge(falls,.31),
                          .42*_ridge(np.sin(10.6*x),.23)*_ridge(t-.26,.13))
    raise KeyError(kind)


# The small stitched badges stay on a lining panel of their own. Their
# dimensions are in the badge's drafting frame, not offsets to the neckline.
_BADGES = {
    '010': (69, 64), '021': (117, 82), '021x': (117, 82), '024': (82, 65), '024y': (84, 69),
    '031': (90, 69), '031y': (94, 72), '037': (93, 78), '037y': (94, 78),
    '041': (105, 59), '054': (90, 75), '054y': (91, 75),
    '022': (49, 38), '022e': (51, 38), '022x': (55, 41), '022y': (48, 39),
}


def _panel(rgb, recipe, u, t, length, ground, silk, floss, opacity):
    kind, first, second, thread, bias = recipe
    a,b = _pieces(kind, u, t, bias)
    main, inset = _cover(a,.056), _cover(b,.049)
    one = _grain(first, u, length)
    two = _grain(second, u, length)
    rgb *= (1+opacity*(.28*(one-.46)*main+.36*(two-.47)*inset))[:,None]
    _blend(rgb, ground*.53, .64*main*(1-.62*inset)*opacity)
    _blend(rgb, silk*(.41+.42*two)[:,None], .69*inset*opacity)
    # Double turned edges: a tucked fold beside one continuous topstitch.
    seam = np.maximum(_ridge(a,.022),_ridge(b,.021))
    fold = np.maximum(_ridge(a+.038,.027),_ridge(b+.038,.026))
    _blend(rgb, ground*.36, .78*fold*opacity)
    _blend(rgb, floss, .82*seam*opacity)
    line = _embroidery(thread, u/125.-bias, t)
    _blend(rgb, floss, (.73+.21*two)*line*opacity)



def _sample(code, design, xyz, top, bottom):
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
    # Turn each face's sewn pieces into the common side facing before
    # the meridian. The small fitted badge sits on its own plain inset.
    for face, (arc, recipe) in enumerate(zip((front, back), _TAILORING[code])):
        region = arc < 181.
        u = np.copysign(arc[region], x[region])
        opacity = _cover(163.-arc[region], 36.)
        if face == 0 and code in _BADGES:
            width, reach = _BADGES[code]
            bx, by = u, v[region]
            if fitted:
                bx = bx/scale[region]
                by = (t[region]-centre)*height[region]/scale[region]
            # The appliqué is inset into unpatterned satin, not printed
            # over the ribs. Let the panel construction continue above,
            # below and to both sides of the central stitches.
            opacity *= np.maximum(_cover(abs(bx)-width, 12.),
                                  _cover(abs(by)-reach, 14.))
        # The narrow running stitches on the outer return remain on top
        # of the two new panels. They follow the old physical dart seam.
        opacity *= _cover(abs(join[region]+6)-3.7, 2.5)
        colors = rgb[region]
        _panel(colors, recipe, u, t[region], grain[region],
               ground, silk, metal, opacity)
        rgb[region] = colors

    if code in _BADGES:
        region = (front < 126) & (v > -91)
        u = np.copysign(front[region], x[region])
        local_v = v[region]
        style = cut
        if fitted:
            h = height[region]
            u /= scale[region]
            local_v = (t[region]-centre)*h / scale[region]
            if motif == 'royal' and edging == 'sprigs':
                style = 3
        panel = _Needle(rgb[region], u, local_v, style, ground, silk, metal, stone)
        _APPLIQUES[motif](panel)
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
        result[tile] = _sample(code, design, p, hi, lo)
    return result
