"""Modest daywear recolours for Mat_Dress garment texels, in bind-pose space.

shade(code, xyz, rgb) repaints whole garment batches: xyz[:,0] across the
body (0 = centre), xyz[:,1] metres above the soles (knee ~.48, waist ~1.02,
bust ~1.2, neck ~1.36), xyz[:,2] positive towards the front. Each code gets
a flat design colour field built from those coordinates: wrap-around skirt
panels, hem borders at the detected hemline, sleeve cuffs, collars, sashes
and small folk/brocade motifs appropriate to the character.

The original texel supplies the shading. The local median luminance of
nearby texels estimates the unshaded fabric value and the texel's relative
luminance modulates the design colour, so painted folds, seams and small
two-tone details survive the repaint. Dark linework, metal-looking braid
and painted speculars are left mostly untouched; output saturation is kept
inside cloth range. Opaque coverage is unchanged - only colour moves.
"""
import numpy as np

CODES = {'021', '021x', '024', '024y', '025', '033', '036', '039', '041',
         '044', '048', '100', '107', '107q', '163'}

_LUMA = np.array([.299, .587, .114], np.float32)


# ---------------------------------------------------------------------------
# Small mask calculus. All helpers return float arrays in [0,1] shaped (N,).
# ---------------------------------------------------------------------------

def _s(v, e, w):
    """Rising smoothstep: 0 at e, 1 at e+w."""
    t = np.clip((np.asarray(v) - e) / w, 0., 1.)
    return t * t * (3 - 2 * t)


def _w(v, a, b, s=.02):
    """Trapezoid window: 1 on [a,b], fading to 0 over s at each side."""
    return _s(v, a - s, s) * (1 - _s(v, b, s))


def _disc(d, r, s=.006):
    """Filled soft disc: 1 inside radius r, feathered over s."""
    return np.clip((r - d) / s, 0., 1.)


def _tri(t):
    """Triangle wave, 0..1, period 1, peaks at integers."""
    return np.abs((t % 1) - .5) * 2


def _grid(u, v, du, dv):
    """Centred coordinates inside a staggered (du,dv) lattice cell."""
    row = np.floor(v / dv)
    uu = (u / du + .5 * (row % 2)) % 1 - .5
    vv = (v / dv) % 1 - .5
    return uu * du, vv * dv


def _diamond(u, v, du, dv, w=.06):
    """Argyle lattice outline: 1 on the diamond edges, 0 in the cells."""
    a = np.abs((u / du) % 1 - .5) * 2
    b = np.abs((v / dv) % 1 - .5) * 2
    return _disc(np.abs(a + b - 1), w, .05)


def _lay(flat, m, c):
    """Blend colour c into the flat field where mask m says so."""
    flat += (np.asarray(c, np.float32) - flat) * np.clip(m, 0., 1.)[:, None]


class _C:
    """Per-batch geometry shared by every design."""
    __slots__ = ('x', 'y', 'z', 'ax', 'r', 'th', 'zf', 'bk', 'u', 'n', 'y0')

    def __init__(self, xyz):
        self.x, self.y, self.z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        self.ax = np.abs(self.x)
        self.r = np.hypot(self.x, self.z)
        self.th = np.arctan2(self.x, self.z)          # 0 front, ±pi back
        self.zf = _s(self.z, .0, .05)                 # front of the body
        self.bk = _s(-self.z, .0, .05)                # back of the body
        self.u = self.th * np.maximum(self.r, .14)    # wrap-around metres
        self.n = len(self.y)
        self.y0 = np.percentile(self.y, 3.) if self.n else .2   # hemline


# ---------------------------------------------------------------------------
# Wardrobe designs, one function per code. Each returns flat colours (N,3).
# ---------------------------------------------------------------------------

def _021(c, variant=''):
    """Cat-mask temple attendant: ivory shrine robe, teal over-sleeves,
    vermilion temple-checker hem. Variant x: indigo + dried-rose accents."""
    teal = (45, 84, 88) if variant != 'x' else (66, 76, 114)
    verm = (190, 80, 56) if variant != 'x' else (186, 106, 96)
    F = np.tile(np.array((233, 226, 208), np.float32), (c.n, 1))
    _lay(F, _s(c.ax, .19, .05) * _s(c.y, .68, .08), teal)          # over-sleeves
    _lay(F, _w(c.y, 1.30, 1.44, .025) * (c.ax < .27), verm)        # collar band
    pan = _w(c.ax, 0, .085, .014) * _w(c.y, c.y0 + .16, 1.00, .03) * c.zf
    _lay(F, pan, (242, 236, 220))                                 # apron panel
    edge = _disc(np.abs(c.ax - .095), .011, .007) * c.zf * _w(c.y, c.y0 + .17, .98, .02)
    _lay(F, edge, teal)
    _lay(F, _w(c.y, .955, 1.015, .015) * (c.r < .26), verm)        # waist sash
    top = c.y0 + .10 + .05 * _tri(c.th * 4.5)                      # scalloped hem
    _lay(F, _s(top - c.y, -.015, .02) * _s(c.r, .05, .07), teal)
    band = _w(c.y, c.y0 + .16, c.y0 + .27, .012)
    chk = (np.floor(c.u / .065) + np.floor(c.y / .055)) % 2 < 1
    _lay(F, chk * band, verm)                                     # fret checks
    uu, vv = _grid(c.u, c.y, .10, .10)
    dot = _disc(np.hypot(uu, vv), .011) * _w(c.y, c.y0 + .30, .92, .03)
    _lay(F, dot, np.array(teal, np.float32) * .55 + 105)          # pale dots
    return F


def _021x(c):
    return _021(c, 'x')


def _024(c, variant=''):
    """Martial envoy: navy uniform gown, brass double-breasted braid on the
    chest, epaulette shoulder band and a chevron border above the hem.
    Variant y: slate-charcoal cloth with bronze braid."""
    navy = (54, 64, 94) if variant != 'y' else (64, 68, 82)
    deep = (42, 50, 76) if variant != 'y' else (52, 56, 70)
    braid = (188, 150, 88) if variant != 'y' else (176, 130, 78)
    cream = (232, 224, 202)
    F = np.tile(np.array(navy, np.float32), (c.n, 1))
    _lay(F, _s(c.ax, .19, .05) * _s(c.y, .70, .08), deep)          # sleeves
    ep = _w(c.y, 1.28, 1.35, .02) * _w(c.ax, .13, .30, .02)
    _lay(F, ep, braid)                                            # epaulettes
    line = _disc(np.abs(c.ax - .068), .011, .007) * _w(c.y, 1.06, 1.30, .02) * c.zf
    _lay(F, line, braid)                                          # chest braid
    _lay(F, _disc(c.ax, .030, .010) * _w(c.y, 1.22, 1.33, .02) * c.zf, cream)
    pan = _w(c.ax, 0, .085, .014) * _w(c.y, c.y0 + .14, 1.00, .03) * c.zf
    _lay(F, pan, cream)                                           # front panel
    _lay(F, _disc(np.abs(c.ax - .09), .010, .006) * _w(c.y, c.y0 + .15, .99, .02) * c.zf, braid)
    _lay(F, _w(c.y, .975, 1.02, .012) * (c.r < .26), braid)        # waist line
    _lay(F, _s(c.y0 + .09 - c.y, -.01, .02) * _s(c.r, .05, .07), deep)
    chev = _tri(c.u / .10 + c.y / .10)                            # chevron row
    _lay(F, (chev > .62) * _w(c.y, c.y0 + .13, c.y0 + .24, .012), braid)
    cuff = _s(c.ax, .34, .05) * (1 - _s(c.y, .98, .06)) * _s(c.y, .70, .05)
    _lay(F, cuff, braid)                                          # sleeve cuffs
    return F


def _024y(c):
    return _024(c, 'y')


def _025(c):
    """Traveller: dusty-blue tunic dress over olive, rust neckerchief,
    stitched tuck lines and a zigzag folk border at the hem."""
    blue, deep = (98, 122, 148), (78, 98, 122)
    olive, rust, cream = (104, 110, 74), (170, 94, 58), (232, 224, 202)
    F = np.tile(np.array(blue, np.float32), (c.n, 1))
    _lay(F, _s(c.ax, .19, .05) * _s(c.y, .70, .08), olive)         # sleeves
    _lay(F, _w(c.y, 1.26, 1.42, .03) * (c.ax < .24), rust)         # kerchief
    pan = _w(c.ax, 0, .075, .014) * _w(c.y, c.y0 + .14, .98, .03) * c.zf
    _lay(F, pan, cream)                                           # apron front
    tuck = (np.abs((c.y / .065) % 1 - .5) < .10) * _w(c.y, c.y0 + .30, .95, .02)
    _lay(F, tuck * .8, deep)                                      # tuck lines
    _lay(F, _w(c.y, .975, 1.02, .012) * (c.r < .26), olive)        # waist sash
    _lay(F, _s(c.y0 + .08 - c.y, -.01, .02) * _s(c.r, .05, .07), deep)
    zig = _tri(c.u / .11)
    _lay(F, (zig > .55) * _w(c.y, c.y0 + .11, c.y0 + .23, .012), rust)
    _lay(F, (zig < .30) * _w(c.y, c.y0 + .11, c.y0 + .23, .012), cream)
    cuff = _s(c.ax, .30, .05) * _w(c.y, .70, 1.02, .05)
    _lay(F, cuff, rust)
    return F


def _033(c):
    """Mage: heather-violet day robe sprinkled with small gilt stars,
    silver-grey cuffs and a deep hem band."""
    vio, deep = (106, 98, 142), (82, 78, 116)
    grey, gilt = (178, 180, 190), (202, 174, 112)
    F = np.tile(np.array(vio, np.float32), (c.n, 1))
    _lay(F, _s(c.ax, .19, .05) * _s(c.y, .70, .08), deep)          # sleeves
    _lay(F, _w(c.y, 1.30, 1.44, .025) * (c.ax < .25), grey)        # collar
    pan = _w(c.ax, 0, .07, .014) * _w(c.y, c.y0 + .15, 1.02, .03) * c.zf
    _lay(F, pan, (120, 112, 154))
    uu, vv = _grid(c.u, c.y, .13, .115)
    d = np.hypot(uu, vv)
    a = np.arctan2(vv, uu)
    star = _disc(d, .013 * (.6 + .4 * np.cos(4 * a)), .005)        # starlets
    _lay(F, star * _w(c.y, c.y0 + .12, .98, .03), gilt)
    _lay(F, _w(c.y, .975, 1.02, .012) * (c.r < .26), grey)         # waist band
    _lay(F, _s(c.y0 + .10 - c.y, -.01, .02) * _s(c.r, .05, .07), deep)
    cuff = _s(c.ax, .28, .05) * _w(c.y, .70, 1.06, .05)
    _lay(F, cuff, grey)
    return F


def _036(c):
    """Noble: garnet bodice over a champagne damask skirt with a tonal
    lattice, umber collar and waist, a pearl-dot hem row."""
    garnet, champ = (126, 50, 62), (214, 192, 152)
    damask, umber, pearl = (192, 168, 128), (78, 58, 46), (236, 230, 216)
    F = np.tile(np.array(champ, np.float32), (c.n, 1))
    _lay(F, _s(c.y, 1.00, .04) * (c.ax < .27), garnet)             # bodice
    _lay(F, _s(c.ax, .19, .05) * _s(c.y, .70, .08), (222, 204, 168))  # sleeves
    _lay(F, _w(c.y, 1.30, 1.44, .025) * (c.ax < .24), umber)       # collar
    _lay(F, _w(c.y, .975, 1.02, .012) * (c.r < .26), umber)        # waist band
    lat = _diamond(c.u, c.y, .115, .115, .07) * _w(c.y, c.y0 + .16, .95, .03)
    _lay(F, lat * .8, damask)                                     # damask
    uu, vv = _grid(c.u, c.y, .115, .115)
    dot = _disc(np.hypot(uu, vv), .008, .004) * _w(c.y, c.y0 + .16, .95, .03)
    _lay(F, dot, umber)                                           # lattice nodes
    pan = _w(c.ax, 0, .08, .014) * _w(c.y, c.y0 + .15, .97, .03) * c.zf
    _lay(F, pan, (224, 204, 166))
    _lay(F, _s(c.y0 + .09 - c.y, -.01, .02) * _s(c.r, .05, .07), garnet)
    uu, vv = _grid(c.u, c.y, .055, .05, )
    _lay(F, _disc(np.hypot(uu, vv + .012), .009, .004)
         * _w(c.y, c.y0 + .11, c.y0 + .15, .008), pearl)           # pearl row
    return F


def _039(c):
    """Adventurer: russet quilted bodice, sand canvas skirt, moss side
    panels, a diagonal strap and dark belt."""
    russet, sand = (158, 86, 52), (206, 192, 160)
    moss, brown = (98, 108, 70), (84, 62, 44)
    F = np.tile(np.array(sand, np.float32), (c.n, 1))
    _lay(F, _s(c.y, 1.00, .04) * (c.ax < .27), russet)             # bodice
    quilt = (np.abs((c.y / .055) % 1 - .5) < .10) * _w(c.y, 1.02, 1.32, .02)
    _lay(F, quilt * .7, (138, 72, 42))                            # quilt seams
    _lay(F, _s(c.ax, .19, .05) * _s(c.y, .70, .08), moss)          # sleeves
    side = _w(np.abs(c.th), 1.0, 2.2, .3) * _w(c.y, c.y0 + .10, .95, .03)
    _lay(F, side, moss)                                           # side panels
    strap = _disc(np.abs(c.x - (1.02 - c.y) * .45), .016, .008)
    _lay(F, strap * c.zf * _w(c.y, 1.00, 1.32, .02), brown)        # strap
    _lay(F, _w(c.y, .975, 1.03, .015) * (c.r < .26), brown)        # belt
    _lay(F, _s(c.y0 + .10 - c.y, -.01, .02) * _s(c.r, .05, .07), moss)
    tick = ((c.u / .05) % 1 < .4) * _w(c.y, c.y0 + .13, c.y0 + .18, .010)
    _lay(F, tick, brown)                                          # hem ticks
    return F


def _041(c):
    """Forest: moss and bark folk dress, sage panels, a fern stem with
    leaflets down the front, scalloped hem, sparse berry dots."""
    moss, sage = (66, 88, 58), (140, 152, 118)
    bark, berry = (88, 68, 52), (150, 74, 84)
    F = np.tile(np.array(moss, np.float32), (c.n, 1))
    panels = _tri(c.th / (np.pi / 5))                             # gores
    _lay(F, (panels > .55) * _w(c.y, c.y0 + .14, .96, .03), sage)
    _lay(F, _s(c.y, 1.00, .04) * (c.ax < .27), bark)               # bodice
    _lay(F, _s(c.ax, .19, .05) * _s(c.y, .70, .08), (96, 112, 72))  # sleeves
    _lay(F, _w(c.y, 1.28, 1.44, .025) * (c.ax < .25), sage)        # collar
    sx = .018 * np.sin((c.y - .35) * 26)                          # fern stem
    stem = _disc(np.abs(c.x - sx), .006, .005) * c.zf * _w(c.y, c.y0 + .16, .92, .03)
    _lay(F, stem, sage)
    leaf = _disc(np.abs(np.abs(c.x - sx) - .022), .009, .006)
    _lay(F, leaf * c.zf * _w(c.y, c.y0 + .18, .90, .03), (112, 128, 88))
    uu, vv = _grid(c.u, c.y, .16, .14)
    dot = _disc(np.hypot(uu, vv), .008, .004) * _w(c.y, c.y0 + .18, .92, .03)
    _lay(F, dot, berry)                                           # berries
    top = c.y0 + .10 + .045 * _tri(c.th * 5)
    _lay(F, _s(top - c.y, -.015, .02) * _s(c.r, .05, .07), bark)   # scallop hem
    _lay(F, _w(c.y, .975, 1.02, .012) * (c.r < .26), sage)         # waist band
    return F


def _044(c):
    """Performer: coral bodice and saffron sash over a cream skirt, teal
    hem band with a diamond row, teal sleeves with coral cuffs."""
    coral, cream = (204, 112, 92), (236, 226, 206)
    teal, saffron = (56, 116, 114), (208, 164, 86)
    F = np.tile(np.array(cream, np.float32), (c.n, 1))
    _lay(F, _s(c.y, 1.00, .04) * (c.ax < .27), coral)              # bodice
    _lay(F, _s(c.ax, .19, .05) * _s(c.y, .70, .08), teal)          # sleeves
    cuff = _s(c.ax, .30, .05) * _w(c.y, .70, 1.04, .05)
    _lay(F, cuff, coral)
    _lay(F, _w(c.y, 1.30, 1.44, .025) * (c.ax < .24), saffron)     # collar
    _lay(F, _w(c.y, .965, 1.03, .02) * (c.r < .26), saffron)       # sash
    _lay(F, _s(c.y0 + .11 - c.y, -.01, .02) * _s(c.r, .05, .07), teal)
    band = _w(c.y, c.y0 + .14, c.y0 + .26, .012)
    dia = np.abs((c.u / .075) % 1 - .5) * 2 < .5
    _lay(F, dia * band, teal)                                     # diamond row
    uu, vv = _grid(c.u, c.y, .075, .12)
    _lay(F, _disc(np.hypot(uu, vv), .006, .004) * band, coral)    # accents
    pan = _w(c.ax, 0, .07, .014) * _w(c.y, c.y0 + .27, .96, .03) * c.zf
    _lay(F, pan, (244, 236, 218))
    return F


def _048(c):
    """Mountain warrior: pine tunic over undyed wool, a russet mountain
    -triangle hem band and a charcoal yoke."""
    pine, wool = (50, 94, 84), (224, 214, 192)
    russet, char = (162, 82, 50), (58, 58, 62)
    F = np.tile(np.array(pine, np.float32), (c.n, 1))
    _lay(F, (1 - _s(c.y, .97, .05)) , wool)                       # wool skirt
    _lay(F, _w(c.y, 1.24, 1.44, .04) * (c.ax < .30), char)         # yoke
    _lay(F, _s(c.ax, .19, .05) * _s(c.y, .70, .08), wool)          # sleeves
    _lay(F, _w(c.y, .975, 1.03, .015) * (c.r < .26), russet)       # sash
    pan = _w(c.ax, 0, .075, .014) * _w(c.y, 1.04, 1.24, .02) * c.zf
    _lay(F, pan, russet)                                          # chest panel
    peak = c.y0 + .10 + .17 * _tri(c.th * 7)
    _lay(F, _s(peak - c.y, -.01, .02) * _s(c.r, .05, .07), russet)  # peaks
    _lay(F, _s(c.y0 + .06 - c.y, -.01, .015) * _s(c.r, .05, .07), char)
    fret = ((np.floor(c.u / .05) + np.floor(c.y / .05)) % 2 < 1)
    _lay(F, fret * _w(c.y, 1.05, 1.11, .010) * c.zf * (c.ax < .2), char)
    cuff = _s(c.ax, .32, .05) * _w(c.y, .70, 1.02, .05)
    _lay(F, cuff, pine)
    return F


def _100(c):
    """Scholar: ink-blue robe with a parchment front panel ruled like
    manuscript lines, burgundy edging and brass button dots."""
    ink, parch = (48, 54, 72), (224, 212, 184)
    burg, brass, sepia = (128, 56, 66), (184, 148, 88), (142, 120, 92)
    F = np.tile(np.array(ink, np.float32), (c.n, 1))
    _lay(F, _s(c.ax, .19, .05) * _s(c.y, .70, .08), (58, 64, 84))  # sleeves
    pan = _w(c.ax, 0, .085, .014) * _w(c.y, c.y0 + .14, 1.28, .03) * c.zf
    _lay(F, pan, parch)                                           # page panel
    dash = _tri(c.x / .028) < .55
    ln = (np.abs((c.y / .034) % 1 - .5) < .09) * _w(c.ax, 0, .075, .01)
    _lay(F, ln * dash * _w(c.y, c.y0 + .18, 1.24, .03) * c.zf * .8, sepia)
    _lay(F, _disc(np.abs(c.ax - .092), .011, .006)
         * _w(c.y, c.y0 + .15, 1.27, .02) * c.zf, burg)            # trim edges
    _lay(F, _w(c.y, 1.30, 1.44, .025) * (c.ax < .25), burg)        # collar
    _lay(F, _w(c.y, .975, 1.02, .012) * (c.r < .26), burg)         # waist cord
    btn = _disc(np.abs(c.ax - .018), .008, .005) * c.zf
    btn *= (np.abs((c.y / .09) % 1 - .5) < .18) * _w(c.y, 1.04, 1.28, .02)
    _lay(F, btn, brass)                                           # buttons
    _lay(F, _s(c.y0 + .10 - c.y, -.01, .02) * _s(c.r, .05, .07), (38, 44, 60))
    return F


def _107(c, variant=''):
    """Eastern flower: plum-rosewood brocade robe scattered with gilt
    chrysanthemum medallions, a scrolling hem band and cream cuffs.
    Variant q: cream ground with rosewood medallions, same layout."""
    if variant == 'q':
        base, deep, med = (226, 208, 184), (150, 70, 76), (168, 120, 70)
        cuff = (150, 70, 76)
    else:
        base, deep, med = (138, 56, 72), (108, 46, 62), (200, 168, 102)
        cuff = (228, 218, 198)
    F = np.tile(np.array(base, np.float32), (c.n, 1))
    panels = _tri(c.th / (np.pi / 4))
    _lay(F, (panels > .6) * _w(c.y, c.y0 + .15, .95, .03), deep)   # skirt gores
    _lay(F, _s(c.ax, .19, .05) * _s(c.y, .70, .08), deep)          # sleeves
    cuff_m = _s(c.ax, .30, .05) * _w(c.y, .68, 1.10, .05)
    _lay(F, cuff_m, cuff)                                         # wide cuffs
    _lay(F, _w(c.y, 1.28, 1.44, .025) * (c.ax < .26), med)         # collar band
    _lay(F, _w(c.y, .955, 1.02, .018) * (c.r < .27), med)          # obi sash
    uu, vv = _grid(c.u, c.y, .115, .125)
    d = np.hypot(uu, vv)
    a = np.arctan2(vv, uu)
    mum = _disc(d, .034 * (.62 + .38 * np.cos(8 * a)), .006)       # chrysanthemum
    mum *= _w(c.y, c.y0 + .16, .94, .03)
    _lay(F, mum, med)
    _lay(F, _disc(d, .010, .004) * _w(c.y, c.y0 + .16, .94, .03),
         np.array(deep, np.float32) * .7 + np.array(med, np.float32) * .3)
    scroll = np.abs((c.y - c.y0 - .17) - .03 * np.sin(c.u / .02)) < .008
    _lay(F, scroll * _w(c.y, c.y0 + .13, c.y0 + .22, .010), med)   # scroll hem
    _lay(F, _s(c.y0 + .10 - c.y, -.01, .02) * _s(c.r, .05, .07), deep)
    return F


def _107q(c):
    return _107(c, 'q')


def _163(c):
    """Merchant: sand bodice and terracotta sash over a striped skirt,
    teal argyle sleeves and a coin-dot border."""
    sand, terra = (212, 194, 158), (178, 100, 62)
    teal, cream, choc = (66, 110, 114), (228, 218, 196), (76, 58, 46)
    F = np.tile(np.array(cream, np.float32), (c.n, 1))
    _lay(F, _s(c.y, 1.00, .04) * (c.ax < .27), sand)               # bodice
    stripes = (c.u / .09) % 1 < .42
    _lay(F, stripes * _w(c.y, c.y0 + .12, .97, .03), sand)         # skirt stripes
    slv = _s(c.ax, .19, .05) * _s(c.y, .70, .08)
    _lay(F, slv, teal)                                            # sleeves
    dia = _diamond(c.ax, c.y, .11, .10, .09) * slv
    _lay(F, dia * .85, terra)                                     # argyle lines
    cell = ((np.floor(c.ax / .11) + np.floor(c.y / .10)) % 2 < 1)
    _lay(F, cell * slv * .5, (86, 124, 126))                      # argyle fill
    _lay(F, _w(c.y, .955, 1.02, .018) * (c.r < .27), terra)        # sash
    _lay(F, _w(c.y, 1.30, 1.44, .025) * (c.ax < .24), choc)        # collar
    uu, vv = _grid(c.u, c.y, .06, .05)
    coin = _disc(np.hypot(uu, vv), .013, .005) * _w(c.y, c.y0 + .12, c.y0 + .17, .008)
    _lay(F, coin, (188, 150, 92))                                 # coin row
    _lay(F, _s(c.y0 + .08 - c.y, -.01, .02) * _s(c.r, .05, .07), choc)
    return F


_DESIGNS = {'021': _021, '021x': _021x, '024': _024, '024y': _024y,
            '025': _025, '033': _033, '036': _036, '039': _039, '041': _041,
            '044': _044, '048': _048, '100': _100, '107': _107,
            '107q': _107q, '163': _163}

assert set(_DESIGNS) == CODES


def _ref_luminance(xyz, lum, cell=.05):
    """Median luminance of texels sharing a ~5cm spatial cell: a local
    unshaded-fabric estimate that needs no knowledge of the old palette."""
    q = np.floor(xyz / cell + .5).astype(np.int64)
    key = (q[:, 0] * 97 + q[:, 1]) * 97 + q[:, 2]
    order = np.lexsort((lum, key))
    kk, ll = key[order], lum[order]
    new = np.r_[True, kk[1:] != kk[:-1]]
    starts = np.flatnonzero(new)
    gid = np.cumsum(new) - 1
    med = starts + np.bincount(gid) // 2
    ref = np.empty_like(ll)
    ref[order] = ll[med[gid]]
    return ref


def shade(code, xyz, rgb):
    """Repaint garment texels: (N,3) float32 metres, (N,3) uint8 base colour
    in, (N,3) uint8 out. Unknown codes pass through unchanged."""
    if code not in _DESIGNS:
        return rgb.copy()
    xyz = np.ascontiguousarray(xyz, dtype=np.float32)
    orig = np.ascontiguousarray(rgb)
    n = len(orig)
    if n == 0:
        return orig.copy()
    f = orig.astype(np.float32)
    lum = f @ _LUMA

    flat = _DESIGNS[code](_C(xyz))
    ref = _ref_luminance(xyz, lum)
    rel = np.clip(lum / np.maximum(ref, 12.), .3, 1.8)
    out = flat * rel[:, None]

    r, g, b = f[:, 0], f[:, 1], f[:, 2]
    sat = f.max(1) - f.min(1)
    # Metal and specular protection: warm gilt braid, grey steel and bright
    # specular dots keep their paint. A mostly-white batch is cloth, not
    # steel, so the grey exemption weakens there.
    gold = (r > 130) & (r - b > 30) & (r - g < 80) & (g - b > 5) & (lum > 120)
    steel = (sat < 26) & (lum > 85) & (lum < 165)
    if np.median(sat) < 40 and np.median(lum) > 150:
        steel = steel & (sat < 12)
    spec = (lum > 238) & (sat < 30)
    keep = np.clip(gold * 1. + steel * .8 + spec * .6, 0., 1.)

    m = _s(lum, 32, 46) * (1 - keep)                    # dark ink stays ink
    out = f + (np.clip(out, 0, 255) - f) * m[:, None]

    ms = out.max(1) - out.min(1)
    over = np.clip(150. / np.maximum(ms, 1.), 0., 1.)   # cloth saturation cap
    lo = out @ _LUMA
    out = lo[:, None] + (out - lo[:, None]) * over[:, None]
    return np.clip(out, 0, 255).astype(np.uint8)
