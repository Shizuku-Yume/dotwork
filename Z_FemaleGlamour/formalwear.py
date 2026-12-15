"""Formal evening repaint of Mat_Dress texels, driven by bind-pose position.

shade() coats every garment texel in a fitted jewel-tone gown treatment
(folds kept via luminance re-shading) then layers per-code couture detail:
contoured brocade plastrons, satin corset lacing, contrast side panels,
asymmetric sashes and piped skirt gores, all edged in velvet.  Metal trims
and painted black linework are preserved; nothing reads as skin.
"""
import numpy as np

#          gown            deep            panel           trim            velvet          style      side  keep
_T = {
 '010': ((30, 44, 92),  (15, 22, 52),  (70, 88, 150),  (206, 210, 228), (12, 15, 34),  'sash',    +1, .14),
 '022': ((16, 66, 46),  (9, 38, 28),   (28, 92, 60),   (198, 168, 92),  (6, 22, 16),   'panel',   +1, .14),
 '022e': ((13, 74, 78), (7, 40, 44),   (24, 104, 104), (222, 218, 198), (5, 24, 26),   'panel',   +1, .14),
 '022x': ((34, 48, 34), (18, 26, 18),  (56, 74, 48),   (120, 46, 40),   (10, 13, 9),   'panel',   +1, .14),
 '022y': ((96, 122, 92), (56, 76, 54), (130, 156, 118),(196, 148, 112), (30, 40, 28),  'panel',   +1, .14),
 '023': ((88, 24, 44),  (50, 13, 27),  (118, 34, 56),  (203, 166, 96),  (28, 7, 16),   'lacedb',  -1, .14),
 '023q': ((64, 28, 74), (36, 15, 43),  (88, 40, 100),  (188, 182, 202), (20, 8, 25),   'lacedb',  -1, .14),
 '023y': ((118, 52, 62),(70, 30, 38),  (146, 70, 80),  (235, 220, 198), (38, 15, 20),  'lacedb',  -1, .14),
 '025y': ((48, 26, 64), (27, 13, 37),  (70, 40, 90),   (216, 192, 160), (15, 8, 21),   'brocade', +1, .14),
 '027': ((46, 34, 108), (24, 17, 62),  (68, 52, 142),  (204, 176, 100), (13, 10, 32),  'panel',   -1, .14),
 '031': ((12, 66, 88),  (7, 36, 50),   (20, 92, 112),  (186, 128, 70),  (5, 20, 28),   'sash',    -1, .14),
 '031y': ((46, 94, 78), (24, 54, 44),  (64, 122, 100), (190, 122, 84),  (13, 29, 24),  'sash',    +1, .14),
 '033y': ((132, 22, 34),(76, 12, 20),  (162, 34, 44),  (208, 172, 110), (14, 12, 16),  'laced',   +1, .14),
 '034': ((34, 56, 128), (18, 30, 74),  (52, 80, 160),  (198, 204, 220), (10, 16, 40),  'brocade', -1, .14),
 '034y': ((140, 168, 202),(88, 116, 152),(164, 190, 222),(236, 240, 246),(52, 70, 96),  'brocade', +1, .14),
 '037': ((26, 26, 32),  (14, 14, 18),  (126, 30, 42),  (172, 140, 92),  (8, 8, 10),    'panel',   +1, .14),
 '037y': ((36, 32, 40), (20, 17, 23),  (118, 30, 70),  (206, 188, 200), (11, 9, 13),   'panel',   -1, .14),
 '039y': ((86, 48, 130),(48, 26, 76),  (112, 66, 158), (200, 196, 214), (26, 14, 42),  'sash',    -1, .14),
 '044y': ((188, 168, 128),(130, 112, 82),(208, 188, 148),(74, 48, 34),  (46, 30, 22),   'gore',    +1, .14),
 '048y': ((16, 52, 64), (9, 30, 38),   (24, 74, 88),   (140, 190, 196), (6, 17, 21),   'panel',   -1, .14),
 '049': ((150, 32, 30), (90, 17, 16),  (182, 46, 42),  (212, 178, 100), (16, 12, 14),  'brocade', +1, .14),
 '049y': ((122, 34, 46),(72, 18, 26),  (150, 48, 60),  (214, 178, 104), (30, 10, 16),  'brocade', -1, .60),
 '050': ((22, 82, 52),  (12, 46, 29),  (34, 108, 66),  (202, 168, 96),  (7, 26, 17),   'sash',    +1, .14),
 '050y': ((108, 112, 82),(64, 68, 48), (134, 138, 102),(182, 132, 74),  (36, 38, 27),  'sash',    -1, .14),
 '052': ((30, 40, 84),  (16, 21, 48),  (46, 58, 110),  (216, 150, 124), (9, 12, 28),   'laced',   -1, .14),
 '052y': ((94, 116, 148),(54, 70, 96), (120, 144, 178),(214, 220, 232), (28, 36, 50),  'laced',   +1, .14),
 '054': ((28, 24, 36),  (15, 13, 21),  (102, 62, 148), (176, 152, 196), (9, 8, 12),    'brocade', -1, .14),
 '090y': ((70, 72, 40), (40, 42, 22),  (94, 96, 54),   (196, 158, 92),  (23, 24, 13),  'sash',    +1, .14),
 '091': ((112, 32, 48), (66, 18, 29),  (140, 46, 62),  (238, 228, 206), (36, 10, 16),  'gore',    -1, .14),
 '091y': ((140, 96, 104),(88, 56, 62), (164, 118, 126),(70, 72, 82),    (46, 30, 34),  'gore',    +1, .14),
 '092': ((52, 42, 102), (29, 22, 60),  (74, 60, 132),  (196, 198, 216), (16, 12, 34),  'gore',    +1, .14),
 '093y': ((148, 106, 64),(94, 64, 36), (172, 128, 82), (226, 204, 160), (48, 30, 18),  'sash',    -1, .14),
 '097': ((40, 44, 102), (22, 24, 58),  (58, 62, 132),  (196, 200, 218), (12, 13, 32),  'lacedb',  +1, .14),
 '098': ((96, 30, 40),  (56, 16, 23),  (122, 40, 52),  (190, 168, 158), (14, 12, 14),  'panel',   -1, .14),
 '099': ((24, 30, 64),  (13, 16, 38),  (38, 46, 88),   (226, 230, 236), (8, 10, 22),   'brocade', +1, .14),
 '113': ((20, 84, 84),  (11, 48, 48),  (30, 110, 106), (216, 184, 116), (7, 26, 26),   'sash',    -1, .14),
 '114': ((78, 22, 34),  (45, 12, 20),  (102, 32, 46),  (240, 234, 218), (25, 7, 12),   'laced',   +1, .14),
 '145': ((78, 30, 110), (44, 16, 64),  (104, 44, 140), (206, 170, 92),  (24, 10, 36),  'panel',   +1, .14),
}
CODES = frozenset(_T)


def _band(t, c, h, f):
    """Soft box: 1 while |t-c| < h-f, ramps to 0 at |t-c| = h."""
    return np.clip((h - np.abs(t - c)) / f, 0., 1.)


def shade(code, xyz, rgb):
    """Repaint garment texels: (N,3) float32 bind-pose pos, (N,3) uint8 color."""
    gown, deep, panel, trim, vel, style, side, keep = _T[code]
    gown, deep, panel, trim, vel = (np.array(c, np.float32)
                                    for c in (gown, deep, panel, trim, vel))
    f = rgb.astype(np.float32)
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    lum = .3*f[:,0] + .6*f[:,1] + .1*f[:,2]
    mx, mn = f.max(1), f.min(1)
    sat = (mx - mn) / np.maximum(mx, 1.)
    # leave metal trims alone: gold/brass (hue ~27-63 deg, saturated, bright)
    gold = ((f[:, 0] == mx) & (f[:, 1] > f[:, 2]) & (sat > .30) & (lum > 105.)
            & ((f[:, 1] - f[:, 2]) / np.maximum(mx - mn, 1.) > .45))
    metal = gold | ((sat < .085) & (lum > 162.))
    # UV tiles are streamed separately. The same fabric must shade identically
    # on either side of a tile boundary, regardless of the local histogram.
    sh = np.clip(.47 + lum*.005, .47, 1.36)
    sh3 = sh[:, None]

    def mix(col, w):
        return (col[None, :] * sh3 - out) * w[:, None]

    # -- base coat: gown lightening above the waist, deepening toward the hem
    depth = np.clip((1.04 - y) / .85, 0., 1.) * .5
    out = (gown[None, :] * (1. - depth[:, None])
           + deep[None, :] * depth[:, None]) * sh3
    out += (f - out) * keep                       # whisper of the original dye
    dk = np.clip((34. - lum) / 14., 0., 1.) * np.clip((.20 - sat) / .10, 0., 1.)
    out += (f - out) * (dk * .45)[:, None]        # keep painted black linework
    out += np.clip(np.sin(x * 61.7 + y * 49.3 + z * 83.1), -.5, .5)[:, None] * 6.

    # -- shared masks
    wrap = (_band(y, 1.15, .205, .05) * np.clip((.27 - np.abs(x)) / .05, 0., 1.))
    front = wrap * np.clip(z / .05, 0., 1.)
    skirt = np.clip((1.02 - y) / .08, 0., 1.) * np.clip((y - .22) / .06, 0., 1.)
    sleeve = np.clip((np.abs(x) - .28) / .05, 0., 1.) * np.clip((y - .55) / .1, 0., 1.)

    # -- velvet edging: collar band, waist sash, sleeve cuffs, sleeve body
    out += mix(vel, _band(y, 1.322, .05, .022) * np.clip((.24 - np.abs(x)) / .05, 0., 1.) * .9)
    out += mix(vel, _band(y, 1.018, .023, .018) * wrap * .85)
    out += mix(vel, np.clip((np.abs(x) - .42) / .06, 0., 1.) * sleeve * .8)
    out += mix(deep, sleeve * .8)
    out += (np.sin(np.abs(x) * 30.) * sleeve * 10.)[:, None]

    # -- style detailing
    if style == 'brocade':
        dam = np.sin(x * 95. + np.sin(y * 26.) * 1.2) * np.sin(y * 44. + np.cos(x * 60.))
        broc = np.clip(dam * 2.4, 0., 1.)
        out += mix(panel, front * broc * .55)
        out += mix(trim, front * np.clip(dam - .55, 0., 1.) * .8)
        out += mix(deep, front * _band(np.abs(x), 0., .075, .025) * .35)
        # matching damask front panel on the skirt
        skf = skirt * np.clip(z / .05, 0., 1.) * _band(np.abs(x), .03, .17, .05)
        dam2 = np.sin(x * 70.) * np.sin(y * 36. + np.cos(x * 55.))
        out += mix(panel, skf * np.clip(dam2 * 2.2, 0., 1.) * .45)
    elif style in ('laced', 'lacedb'):
        sgn = 1. if style == 'laced' else -1.
        half = wrap * np.clip(sgn * z / .05, 0., 1.)
        strip = half * _band(np.abs(x), 0., .075, .03)
        out += mix(panel, strip * .75)                       # modesty panel
        st, w = .024, .045
        sl = 2. * w / st
        nrm = np.sqrt(1. + sl * sl)
        k1 = np.round((y - (x + w) / sl) / st)
        d1 = np.abs(x - (sl * (y - k1 * st) - w)) / nrm
        k2 = np.round((y - (w - x) / sl) / st)
        d2 = np.abs(x - (w - sl * (y - k2 * st))) / nrm
        lace = np.clip((.0045 - np.minimum(d1, d2)) / .0015, 0., 1.) * strip
        out += mix(trim, lace)
    elif style == 'panel':
        out += mix(panel, wrap * np.clip((np.abs(x) - .105) / .03, 0., 1.) * .8)
        sx = .105 - (y - 1.02) * .12                          # princess seams
        out += mix(trim, front * _band(np.abs(x), sx, .006, .006) * .8)
        out += mix(vel, wrap * np.clip((np.abs(x) - .215) / .03, 0., 1.) * .5)
    elif style == 'sash':
        xs = side * (.20 - (y - 1.0) * 1.1)                   # shoulder to hip
        band_ = np.clip((.045 - np.abs(x - xs)) / .02, 0., 1.) * front
        sheen = 1. + .15 * np.sin(y * 38.)
        out += (trim[None, :] * sh3 * sheen[:, None] - out) * (band_ * .85)[:, None]
        out += mix(vel, np.clip((.006 - np.abs(np.abs(x - xs) - .048)) / .006, 0., 1.) * front * .6)
        out += mix(trim, np.clip((.032 - np.abs(x - side * .155)) / .014, 0., 1.)
                   * np.clip((.99 - y) / .05, 0., 1.) * np.clip(z / .05, 0., 1.) * .7)
    elif style == 'gore':
        a = np.arctan2(x, z)
        n = 10.
        s = .5 + .5 * np.cos(a * n)
        out += mix(deep, skirt * (.5 + .5 * np.cos(a * n / 2.)) * .30)
        out += mix(trim, skirt * np.clip((.14 - s) / .12, 0., 1.) * .5)
        out += mix(trim, skirt * _band(y, .64, .010, .010) * .55)
        out += mix(panel, front * np.clip((np.abs(x) - .12) / .03, 0., 1.) * .55)
    out[metal] = f[metal]
    return np.clip(out + .5, 0, 255).astype(np.uint8)
