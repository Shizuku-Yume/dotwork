"""Closed skirt overlays (AC_840..872) on the full-leg carrier.

Each variant gets a fitted band of cloth wrapped on the actual
CD_007 Mat_Body hip contour — never a painted skirt across the legs. Panels
blend the hip and thigh roots across the full span of the cloth. The cut
uses the hem and bias from couture_materials._LOOKS plus panel-specific vents,
with bound edges, a real lining and piped facings.
"""
from __future__ import annotations

from dataclasses import replace
import numpy as np
from PIL import Image

import couture_materials as cm
import skirt_art

# A separate skirt replaces the former single-colour full-length suit.
# (dye, fabric, slit, hem); slit 'none' sweeps an unbroken ring.
# The first five keep their original AC_850..854 slots; the second wave of
# independent minis takes AC_855..872, each dye matched to the edition's own
# palette (see docs/PLAN.md), never the character family's shared colour.
_EXTRA = {
    '041': ('230f29', 'velvet', 'right', .81),
    '024': ('121321', 'satin', 'left', .81),
    '024y': ('252035', 'velvet', 'both', .81),
    '037': ('391339', 'silk', 'right', .81),
    '037y': ('301933', 'satin', 'left', .81),
    '010': ('f2eee9', 'silk', 'none', .82),
    '023': ('6b1628', 'silk', 'both', .82),
    '025y': ('4d78b8', 'velvet', 'left', .81),
    '027y': ('221d2b', 'satin', 'left', .82),
    '033y': ('4a1c26', 'satin', 'right', .82),
    '036y': ('681b31', 'satin', 'right', .82),
    '039y': ('3b1d52', 'velvet', 'left', .82),
    '044y': ('1c1a20', 'patent_wet', 'right', .80),
    '048y': ('173c32', 'velvet', 'left', .82),
    '050y': ('182b68', 'patent_wet', 'both', .81),
    '052': ('b3cfe9', 'silk', 'left', .82),
    '052y': ('a8c6e6', 'silk', 'left', .82),
    '090': ('351b45', 'satin', 'right', .81),
    '091': ('f3ebe8', 'satin', 'left', .81),
    '091y': ('eed9d5', 'satin', 'left', .81),
    '092y': ('1b2652', 'velvet', 'both', .82),
    '099y': ('eff1f6', 'silk', 'right', .82),
    '114y': ('1c1820', 'velvet', 'left', .81),
}
CODES = '021 021x 034 034y 093 093y 107 107q 145 163'.split() + list(_EXTRA)
BY_MODEL = {'CD_' + c: str(840 + i) for i, c in enumerate(CODES)}

# Preserve the existing waist attachment heights, including the yoke edition.
_WAIST_LIFT = {
    '034': .004, '034y': .004, '041': .002, '024': .002, '010': .004,
    '025y': .002, '027y': .004, '044y': .006, '050y': .004, '099y': .002,
}

# Leave a continuous waistband above the tips of the slits.
_SLIT_Y = .936
_SLIT_K = 2.64                     # wedge half-angle per metre below the apex
_WAIST_EASE = .0038                # clears the <=1.3 mm painted relief only
_HEM_EASE = .013
_LINING_IN = .0018                 # lining sits inside the shell
# Sweep directions use _Surface's elliptical angle so the slit and waistband
# land exactly where the painted versions put them (a = atan2(x*11/14, z)).
_AR = 14. / 11.
# Joints that must never carry the cloth (same exclusions as the leg carrier).
_ARM = frozenset(
    f'Jnt_{s}_{p}' for s in 'LR'
    for p in ('Arm1', 'Arm1Twist', 'Arm2', 'Arm2Twist', 'Elbow', 'Wrist',
              'Hand', 'Finger40',
              *(f'Finger{i}{j}' for i in range(1, 6) for j in range(1, 4))))
# Both lumbar joints end up on the hip in the accessory skeleton.
_LUMBAR = {'Jnt_C_Spine1': 'Jnt_C_Hip', 'Jnt_C_Spine2': 'Jnt_C_Hip'}
# Sweep table: heights x angles, finer than any LOD grid below.
_H = np.linspace(.79, .965, 36)
_NA = 96
# Reference sweep density. Keep its clearance and stride compensation
# even where a new panel has more horizontal samples than the carrier.
_DENSITY = ((64, 18), (48, 14), (36, 12), (26, 9), (18, 7))


def _smooth(t):
    t = np.clip(t, 0., 1.)
    return t * t * (3. - 2. * t)


def _top(a):
    """Waistband edge over elliptical angle a, mirroring _skirt's `top`."""
    m = np.minimum(np.abs(a), np.pi - np.abs(a))
    return .956 + .013 * _smooth((m - 1.08) / .8)


def _sides(slit):
    return {'left': (-np.pi / 2,), 'right': (np.pi / 2,),
            'both': (-np.pi / 2, np.pi / 2), 'none': ()}[slit]


# The edge is the cutting pattern, not a displacement map. Each pair fixes
# a meridian (degrees from centre front) and the drop below the .950 m line
# (mm). Pin the *turns* first: even a five-row distant mesh must retain the
# notch, the low corner of a handkerchief and the return edge of each petal.
_V = 14  # .936 m: vent apex, away from the continuous waist binding
_EDGES = {
    '010': ((-180, 58), (-140, 101), (-112, 42), (-72, 154), (-33, 57),
            (1, 124), (35, 44), (72, 138), (108, 56), (143, 93)),
    '021': ((-180, 63), (-132, 70), (-90, _V), (-69, 55), (-37, 75),
            (0, 157), (37, 75), (69, 55), (90, _V), (132, 70)),
    '021x': ((-180, 87), (-138, 124), (-83, 152), (-60, 147), (-25, _V),
             (2, 87), (40, 64), (94, 37), (151, 63)),
    '023': ((-180, 118), (-153, 126), (-126, 60), (-90, 107), (-55, _V),
            (-19, 99), (18, 60), (44, 129), (79, _V), (112, 64), (145, 71)),
    '024': ((-180, 65), (-124, 57), (-69, _V), (-42, 50), (-29, 52),
            (25, 158), (51, 90), (84, 71), (131, 56)),
    '024y': ((-180, 56), (-136, 74), (-101, _V), (-68, 129), (-42, 143),
             (-3, 39), (24, 109), (42, 102), (70, _V), (115, 60), (141, 49)),
    '025y': ((-180, 58), (-115, 44), (-68, _V), (-45, 91), (-24, 59), (-5, 112),
             (19, 47), (39, 149), (56, 68), (85, 110), (129, 58)),
    '027y': ((-180, 90), (-132, 89), (-84, _V), (-58, 62), (-33, 62), (-23, 149),
             (22, 149), (31, 66), (84, 66), (133, 89)),
    '033y': ((-180, 110), (-147, 157), (-124, 140), (-84, 74), (-21, 44),
             (44, 38), (75, _V), (116, 66), (141, 100), (167, 79)),
    '034': ((-180, 101), (-147, 116), (-117, 139), (-78, 151), (-38, 122),
            (-6, 105), (26, 69), (48, _V), (73, 106), (100, 110), (132, 36), (153, 58)),
    '034y': ((-180, 50), (-117, 59), (-85, 56), (-44, 73), (-31, 121),
             (-6, 128), (18, 136), (46, 150), (74, 143), (102, _V), (136, 43)),
    '036y': ((-180, 97), (-152, 108), (-124, 128), (-112, 81), (-77, 93),
             (-51, 102), (-23, 116), (5, 133), (34, 149), (47, _V),
             (76, 44), (111, 65), (150, 75)),
    '037': ((-180, 79), (-134, 67), (-110, 115), (-87, 78), (-65, 132),
            (-36, 88), (3, 61), (29, _V), (55, 41), (98, 62), (144, 49)),
    '037y': ((-180, 121), (-148, 73), (-110, _V), (-71, 69), (-34, 92),
             (3, 66), (38, 100), (83, 153), (116, 87), (150, 62)),
    '039y': ((-180, 43), (-150, 86), (-119, 41), (-90, _V), (-55, 82), (-30, 49),
             (0, 80), (27, 42), (58, 72), (90, 46), (121, 87), (152, 55)),
    '041': ((-180, 51), (-151, 154), (-122, 128), (-96, 73), (-71, 94),
            (-45, 60), (-18, 80), (8, 39), (31, _V), (64, 76),
            (89, 53), (110, 106), (139, 138), (155, 119)),
    '044y': ((-180, 46), (-145, 90), (-117, 143), (-85, 134), (-54, 89),
             (4, 38), (39, 63), (58, 117), (89, _V), (134, 62)),
    '048y': ((-180, 146), (-149, 54), (-121, 89), (-100, 46), (-86, 85), (-67, 134),
             (-44, _V), (-13, 80), (17, 39), (47, 117), (76, 45),
             (104, 79), (141, 42)),
    '050y': ((-180, 105), (-135, 100), (-105, _V), (-82, 148), (-54, 148),
             (-41, 73), (-27, 73), (-17, 114), (15, 114), (24, 68),
             (35, 68), (47, 134), (70, 134), (96, _V), (121, 100)),
    '052': ((-180, 77), (-137, 88), (-107, _V), (-72, 152), (-52, 157),
            (-18, 113), (4, 73), (37, 93), (78, 51), (131, 42)),
    '052y': ((-180, 79), (-137, 91), (-93, 68), (-62, _V), (-34, 63),
             (-12, 36), (11, 101), (33, 58), (54, 136), (81, 84), (107, 143), (122, 156), (147, 56)),
    '090': ((-180, 68), (-117, 88), (-94, 135), (-55, 147), (-29, 77),
            (2, 34), (46, _V), (76, 130), (112, 157), (143, 124)),
    '091': ((-180, 126), (-142, 137), (-98, 128), (-66, 78), (-45, _V),
            (-15, 110), (22, 132), (66, 107), (105, 119), (146, 111)),
    '091y': ((-180, 66), (-120, 57), (-83, _V), (-47, 46), (-20, 46), (-7, 93),
             (28, 93), (40, 144), (88, 144), (127, 118), (151, 65)),
    '092y': ((-180, 130), (-134, 71), (-106, 49), (-81, _V),
             (-53, 54), (-20, 152), (12, 115), (42, 65), (69, _V),
             (98, 54), (119, 116), (139, 73)),
    '093': ((-180, 91), (-149, 79), (-119, 90), (-87, 129), (-53, 82),
            (-29, _V), (0, 72), (37, 110), (75, 86), (108, 73), (152, 102)),
    '093y': ((-180, 76), (-148, 61), (-106, _V), (-62, 52), (-27, 73),
             (4, 41), (31, 71), (59, 121), (93, 108), (126, 61), (148, 48)),
    '099y': ((-180, 47), (-146, 146), (-98, 51), (-58, 108), (-33, 49),
             (0, 148), (25, 55), (51, 102), (81, _V), (112, 74), (150, 136)),
    '107': ((-180, 58), (-141, 69), (-103, 81), (-75, 116), (-60, 73),
            (-np.rad2deg(.82), _V), (-21, 154), (21, 154), (np.rad2deg(.82), _V),
            (60, 73), (75, 116), (103, 81), (141, 69)),
    '107q': ((-180, 47), (-127, 42), (-80, _V), (-34, 46), (-6, 68),
             (21, 42), (44, _V), (63, 92), (83, 65), (102, 156),
             (124, 80), (145, 125), (166, 44)),
    '114y': ((-180, 31), (-152, 151), (-131, 57), (-102, 44), (-77, _V),
             (-45, 66), (-19, 37), (25, 51), (70, 58), (110, 47),
             (137, 68), (154, 132)),
    '145': ((-180, 156), (-145, 85), (-102, 43), (-60, _V), (-31, 58),
            (5, 32), (54, 48), (96, 95), (138, 132), (165, 122)),
    '163': ((-180, 63), (-143, 112), (-116, 60), (-69, 155), (-55, 54), (-7, 87),
            (22, 43), (54, 132), (81, _V), (109, 143), (141, 38)),
}
_ROUNDED = frozenset('010 021x 023 024y 033y 037 037y 039y 041 052 090 091 093 093y 145'.split())


def _openings(code, look):
    return tuple(np.deg2rad(a) for a, length in _EDGES[code] if length == _V)


def _stations(code, count):
    """Distribute remaining columns by span, never dropping a pattern mark."""
    marks = np.deg2rad([a for a, _ in _EDGES[code]] + [180])
    mirror = code in ('021', '107')
    if mirror:
        marks = np.unique(np.r_[0., marks[marks > 0]])
        count //= 2
    # Spend more columns on a steep bias cut than on a level span of
    # equal angle. A 100 mm rise counts for another .4 rad of sweep.
    cut, heights = np.asarray(_EDGES[code]).T
    drop = np.interp(np.rad2deg(marks), cut, heights, period=360.)
    spans = np.hypot(np.diff(marks), .004*np.diff(drop))
    if len(spans) > count:
        raise ValueError(f'Insufficient meridians for {code} cut')
    n = np.ones(len(spans), dtype=int)
    for _ in range(count-len(n)):
        n[np.argmax(spans/n)] += 1
    a = np.concatenate([np.linspace(l, r, k, endpoint=False)
                        for l, r, k in zip(marks, marks[1:], n)])
    a = np.r_[a, np.pi]
    return np.r_[-a[:0:-1], a] if mirror else a


def _lobe(a, center, width):
    """Seam-periodic raised panel, blending back into the ground at ±width."""
    edge = np.cos(width)
    return _smooth((np.cos(a - center) - edge) / (1 - edge))


def _wave(phase):
    return .5 + .5 * np.cos(phase)


def _facet(phase):
    """Straight bias edges meeting on a point."""
    return abs((phase + np.pi) % (2*np.pi) - np.pi) / np.pi


def _roll(d, lip, width=.27):
    """A projecting frill which turns back to the panel under its lip."""
    return _smooth(1 - abs(d - lip)/width)


def _fan(a, d, hinge, reach, width, ribs):
    """Knife creases which start together, then spread with the free edge."""
    x = a - hinge - reach*d
    span = (.33 + .67*d)*width
    return _lobe(x, 0., span)*(.30 + .70*_wave(ribs*np.pi*np.sin(x)/span))


def _folds(code, a, d):
    """Outward throw in mm. d runs from 0 at the waist to 1 at the cut."""
    if code == '010':  # Five cupped lilies, with their edges rolled under.
        cup = _wave(5*a - .8*(1-d))
        return 7 + 48*cup*d + (19 + 12*cup)*_roll(d, .76 + .1*np.sin(5*a))
    if code == '021':  # Split tabard: two standing channels, one folded back.
        welt = _lobe(abs(a), .26 + .41*d, .37)
        return 5 + 32*welt + 24*_roll(d, .72)*_lobe(a, -1.2, .95)
    if code == '021x':  # The whole left panel opens into a shell.
        return 8 + 48*d*_lobe(a, -1.72, 1.6) + 41*_fan(a, d, -.92, -.75, 1.24, 4)
    if code == '023':  # A rolling rumba hem with the gathers off centre.
        curl = _roll(d, .76+.13*np.sin(4*a))
        return 11 + 32*curl + 36*d*_wave(6*a + 2*d)*_lobe(a, -.47, 2.5)
    if code == '024':  # A single diagonal kerchief with one long raised seam.
        return 3 + 31*_lobe(a, -.12 + .55*d, .45)*d + 10*_facet(a+.63)
    if code == '024y':  # Parted orchid leaves bow outward, then turn under.
        blade = _lobe(abs(a+.12), .15+.57*d, .69)
        return 4 + 45*blade + 38*blade*_roll(d, .69, .32)
    if code == '025y':  # Ice splinters: a convex press on each tapered tip.
        return 8 + 13*d + 38*d*_wave(8*a-.5)**2 + 14*_lobe(a, .7, 1.3)
    if code == '027y':  # A deep pair of inward pleats framing a square bib.
        return 3 + 40*_lobe(abs(a), .56-.11*d, .27) + 15*d*_lobe(a, 0., .57)
    if code == '033y':  # A swept riding tail kicks out below a curved bustle.
        tail = _lobe(a, -2.73, 1.63)
        return 4 + tail*(40*d + 27*_wave(4*a-3*d) + 22*_roll(d, .55))
    if code == '034':  # Fitted pencil: almost no flare except the kick pleat.
        return 2 + 33*d*d*_lobe(a, .63+.72*d, .48)
    if code == '034y':  # Pleats radiate to the lifted outer arc.
        return 7 + 41*d*_lobe(a, .92, 1.68) + 49*_fan(a, d, .17, .46, 1.6, 5)
    if code == '036y':  # Slanted knife pleats, caught up by the right vent.
        return 4 + (13+30*d)*_facet(8*a-3*d) + 24*d*_lobe(a, -1.04, 1.08)
    if code == '037':  # Crepe crest with a windward double flounce.
        wind = _lobe(a, -1.61, 1.63)
        lips = _roll(d, .5+.07*np.sin(3*a)) + _roll(d, .91, .22)
        return 7 + 12*d + wind*(37*lips + 30*_wave(6*a+1.8*d))
    if code == '037y':  # The front tier passes *under* the rear petals.
        lip = .62+.19*np.cos(a+.8)
        return 12 + 43*_roll(d, lip) + 32*d*_wave(3*a+1.1*d)
    if code == '039y':  # Short, buoyant bell; high turned scallops.
        return 14 + 29*_roll(d, .67, .43) + 35*d*_wave(6*a+1.2)
    if code == '041':  # Scalloped butterfly: lifted net between two lace wings.
        wings = _lobe(abs(a), 2.18+.27*d, 1.19)
        ruff = _roll(d, .57+.12*np.cos(4*a))
        return 9 + wings*(51*d + 31*_wave(7*a-d)) + 32*ruff
    if code == '044y':  # Two bias turns, one high and one long.
        lap = _lobe(a, .68+1.04*d, .67) + _lobe(a, -.32-1.1*d, .58)
        return 5 + 39*lap*_roll(d, .81, .43)
    if code == '048y':  # Alternating long and short leaves, twisted at the root.
        return 11 + 50*d*_wave(6*a-1.2*(1-d))*(.57+.43*_wave(3*a))
    if code == '050y':  # A pressed centre box and two projecting side boxes.
        side = _smooth((abs(a) - .62)/.24)*_smooth((1.55 - abs(a))/.27)
        return 7 + 39*d*side + 24*_lobe(a, 0., .43)
    if code == '052':  # Plumes sweep into a frothy, outward-turning left curl.
        plume = _lobe(a, -.91, 1.63)
        return 8 + 20*_wave(4*a-2*d) + plume*(41*d + 31*_roll(d, .80-.12*np.sin(4*a)))
    if code == '052y':  # Broken crystal waterfall, with a second crest in back.
        return 7 + 42*_facet(5*a - 2.1*d)**2 + 39*d*_lobe(a, 2.06, .89)
    if code == '090':  # Tulip: curled in at the centre, open at either side.
        petals = _lobe(abs(a), .4+1.19*d, 1.26)
        return 4 + 32*petals + 19*_roll(d, .6)*_lobe(a, -1.4, 1.66)
    if code == '091':  # Cocoon with a high, full crown and tightly turned hem.
        return 6 + (54 + 12*_wave(4*a+2*d))*_roll(d, .61+.05*np.sin(2*a), .47)
    if code == '091y':  # A stepped side train under two cantilevered frills.
        lip = .08*np.sin(a+.34)
        return 8 + 48*_roll(d, .46+lip, .24) + 34*_roll(d, .87-lip, .19)
    if code == '092y':  # One billowed sail crosses a much smaller, upright one.
        return 6 + 58*_lobe(a, .19-.71*d, .84) + 31*_lobe(a, 2.14, .70)*d
    if code == '093':  # Rose gathered high on the right; relaxed scallop opposite.
        fold = _fan(a, d, -.2, 1.37, 1.52, 5)
        return 5 + 54*fold + 26*_roll(d, .8)*_lobe(a, -1.51, 1.34)
    if code == '093y':  # A single broad cuff, flicked outward at the right.
        return 10 + 34*_roll(d, .73+.14*np.sin(3*a)) + 41*_lobe(a, 1.49, 1.33)*d*d
    if code == '099y':  # Offset mountain and valley folds across the front.
        diamond = abs(_facet(5*a) - _facet(2*np.pi*d))
        return 9 + 43*diamond + 14*d
    if code == '107':  # Straight, flat apron between two flared side panels.
        return 3 + 64*d*_lobe(abs(a), 1.48, .86) + 11*_lobe(abs(a), .53, .26)
    if code == '107q':  # Three plumes splaying out of a short side tail.
        return 6 + (32+39*_wave(8*a-.9))*d*_lobe(a, 1.83, 1.25)
    if code == '114y':  # Long velvet swallowtails with a deep central V.
        tails = _lobe(abs(a), 2.85-.2*d, .49)
        return 3 + tails*(12+32*d) + 9*_lobe(a, -.39, .7)
    if code == '145':  # A broad helix, turned out into a kick at the back.
        return 8 + 34*_wave(3*a-3.2*d)*d + 37*d*_lobe(a, 2.38, 1.55)
    if code == '163':  # Individual folded pages released at alternate heights.
        return 6 + (12+26*d)*_facet(4*a - 1.2*d)**2 + 14*_roll(d, .67+.09*np.sin(4*a), .34)
    raise KeyError(code)


def _pattern(code, a, d):
    """Hem lift relative to the edition's fitting line, and fold depth (mm)."""
    marks, lengths = np.asarray(_EDGES[code]).T
    angles = np.deg2rad(np.r_[marks, 180])
    depths = np.r_[lengths, lengths[0]]
    i = np.searchsorted(angles, a, side='right').clip(1, len(angles)-1)
    t = (a-angles[i-1])/(angles[i]-angles[i-1])
    if code in _ROUNDED:
        t = _smooth(t)
    drop = depths[i-1]+(depths[i]-depths[i-1])*t
    datum = _EXTRA[code][3] if code in _EXTRA else cm._LOOKS[code].hem
    return 1000*(.950-datum) - drop, _folds(code, a, d)


def _drape(code, look, tab, a, t):
    lift, fold = _pattern(code, a[:, None], 1 - t[None, :])
    hem_y = look.hem + .001*lift[:, 0]
    if look.accent == 'bias':
        r0, _, cx0, _ = tab.sample(a, np.full_like(a, look.hem), weights=False)
        hem_y += .070 * (cx0 + r0 * _AR * np.sin(a))
    for side in _openings(code, look):
        hem_y = np.maximum(hem_y, _SLIT_Y - abs(a - side) / _SLIT_K)
    return hem_y, fold


def _relief(fold, y, t, length):
    # Press short returns flat enough to keep the inward ply behind the
    # outward one even as a deep tuck crosses a high vent. The hem may
    # be only 20 mm from the band, but the waist itself stays fixed.
    short = .20 + .80*_smooth((length-.026)/.084)
    release = _smooth((.945-y)/.048)*_smooth((1-t)/.43)
    return .001*fold*short*release


def _topline(code, a):
    return _top(a) + _WAIST_LIFT.get(code, 0.)


def _segments(p, faces, wy, y):
    """Cross-section of the donor body at plane y (endpoints + weight rows)."""
    segs, wsegs = [], []
    for f in faces:
        pts, wrs, keys = [], [], set()
        for a_, b_ in ((0, 1), (1, 2), (2, 0)):
            va, vb = int(f[a_]), int(f[b_])
            ya, yb = p[va, 1], p[vb, 1]
            if (ya - y) * (yb - y) < 0:
                t = (y - ya) / (yb - ya)
                pt = p[va] + (p[vb] - p[va]) * t
                if wy is not None:
                    wr = wy[va] + (wy[vb] - wy[va]) * t
            elif ya == y != yb:
                pt = p[va]
                if wy is not None:
                    wr = wy[va]
            elif yb == y != ya:
                pt = p[vb]
                if wy is not None:
                    wr = wy[vb]
            else:
                continue
            key = tuple(np.round(pt, 6))
            if key not in keys:
                keys.add(key)
                pts.append(pt)
                if wy is not None:
                    wrs.append(wr)
        if len(pts) >= 2:
            segs.append((pts[0], pts[1]))
            if wy is not None:
                wsegs.append((wrs[0], wrs[1]))
    return segs, wsegs


def _sweep(segs, wsegs, ang):
    """Drape over a convex section, not into the valley between the legs."""
    points = np.asarray(segs).reshape(-1,3)[:,[0,2]]
    p, idx = np.unique(np.round(points,6),axis=0,return_index=True)
    def chain(order):
        stack = []
        for i in order:
            while len(stack)>1:
                a,b = p[stack[-2]],p[stack[-1]]
                dx, dz = b-a
                if dx*(p[i,1]-a[1]) > dz*(p[i,0]-a[0]):
                    break
                stack.pop()
            stack.append(i)
        return stack[:-1]
    hull = chain(range(len(p))) + chain(reversed(range(len(p))))
    p = p[hull]
    center = (p.max(0)+p.min(0))*.5
    q = p-center
    # Intersect all rays against the supporting half-planes. The minimum
    # positive exit is on a hull edge; use its interpolation for skinning.
    e = np.roll(p,-1,axis=0)-p
    normal = np.column_stack((e[:,1],-e[:,0]))
    rays = np.column_stack((_AR*np.sin(ang),np.cos(ang)))
    bound = (normal*q).sum(1)
    den = rays @ normal.T
    distances = np.divide(bound, den, out=np.full_like(den,np.inf), where=den>0)
    hit = distances.argmin(1)
    radius = distances[np.arange(len(ang)),hit]
    if not wsegs:
        return radius, None, center
    weights = np.vstack(wsegs)[idx[hull]]
    along = radius[:,None]*rays-q[hit]
    blend = np.clip((along*e[hit]).sum(1)/(e[hit]**2).sum(1),0,1)[:,None]
    w = weights[hit]*(1-blend) + weights[(hit+1)%len(p)]*blend
    return radius, w, center


class _Tab:
    """Per-LOD contour table: hit distance, weight row, centroid per (y, a)."""

    def __init__(self, y, a, r, w, cx, cz):
        self.y, self.a, self.r, self.w, self.cx, self.cz = y, a, r, w, cx, cz

    def sample(self, a, y, *, weights=True):
        """Bilinear lookup; a is periodic, y clamps to the swept band."""
        a = np.asarray(a, np.float64)
        y = np.asarray(y, np.float64)
        yi = np.clip(np.searchsorted(self.y, y) - 1, 0, len(self.y) - 2)
        ty = (y - self.y[yi]) / (self.y[yi + 1] - self.y[yi])
        fa = np.mod((a - self.a[0]) / (2 * np.pi) * len(self.a), len(self.a))
        i0 = fa.astype(int) % len(self.a)
        i1 = (i0 + 1) % len(self.a)
        ta = fa - np.floor(fa)
        w00 = (1 - ty) * (1 - ta)
        w01 = (1 - ty) * ta
        w10 = ty * (1 - ta)
        w11 = ty * ta
        r = (self.r[yi, i0] * w00 + self.r[yi, i1] * w01
             + self.r[yi + 1, i0] * w10 + self.r[yi + 1, i1] * w11)
        w = None
        if weights:
            w = (self.w[yi, i0] * w00[:, None] + self.w[yi, i1] * w01[:, None]
                 + self.w[yi + 1, i0] * w10[:, None]
                 + self.w[yi + 1, i1] * w11[:, None])
        cx = self.cx[yi] + (self.cx[yi + 1] - self.cx[yi]) * ty
        cz = self.cz[yi] + (self.cz[yi + 1] - self.cz[yi]) * ty
        return r, w, cx, cz


def _slice_table(g, raw, body, dbones, dpal, car_map, level):
    """Sweep one donor LOD for the shared hip and thigh envelope."""
    p, _, _, f, ib, w = g.read_lod_geom(raw, body, level)
    remap = np.full(256, -1, np.int32)
    for i in range(min(256, len(dpal))):
        nm = _LUMBAR.get(dbones[dpal[i]], dbones[dpal[i]])
        remap[i] = -2 if nm in _ARM else car_map.get(nm, -1)
    slots = remap[ib]
    band = (p[:, 1] > .77) & (p[:, 1] < .97)
    unknown = ((slots == -1) & (w > 0)).any(1)
    if unknown[band].any():
        joints = sorted({dbones[dpal[i]]
                         for i in np.unique(ib[band & unknown])})
        raise ValueError(f'Unmapped donor joint in the hip band: {joints}')
    # Any positive arm/unknown influence removes the face from the slices.
    skip = ((slots < 0) & (w > 0)).any(1)
    faces = f[(p[f, 1].min(1) < _H[-1]) & (p[f, 1].max(1) > _H[0])]
    faces = faces[~skip[faces].any(1)]
    ang = -np.pi + (np.arange(_NA) + .5) * (2 * np.pi / _NA)
    r = np.empty((len(_H), _NA))
    cx = np.empty(len(_H))
    cz = np.empty(len(_H))
    for j, y in enumerate(_H):
        segs, wsegs = _segments(p, faces, None, y)
        if not segs:
            raise ValueError(f'No donor slice at y={y:.3f} (LOD {level})')
        r[j], _, (cx[j], cz[j]) = _sweep(segs, wsegs, ang)
    return _Tab(_H, ang, r, None, cx, cz)


def _pressed(code, look, tab, a, y):
    """Round the relief in angle/height space, not across tilted UV rows."""
    # At a high vent, adjacent hems can differ by many rows. Evaluate
    # the original pleats on a common 2.5-degree x 5 mm reference sweep.
    # Reflect them at the cut so a rolled fold meets its piping smoothly.
    mer = np.linspace(-np.pi, np.pi, 144, endpoint=False)
    hem, _ = _drape(code, look, tab, mer, np.array([0.]))
    top = _topline(code, mer)[:, None]
    length = top - hem[:, None]
    line = np.arange(.70, 1.06, .005)
    sy = np.minimum(top, hem[:, None] + abs(line - hem[:, None]))
    d = (top - sy) / length
    throw = _relief(_folds(code, mer[:, None], d), sy, 1-d, length)

    # A 15 mm press plus half a nominal mesh interval per axis. The
    # circular kernel has no seam; larger LOD intervals cannot alias
    # narrow ridges into alternating inward and outward facets.
    va = (.015/.13)**2 + (np.pi/(len(a)-1))**2
    vy = .015**2 + (.075/(y.shape[1]-1))**2
    az = np.exp((np.cos(a[:, None]-mer)-1) / va)
    vertical = np.exp(-.5*(y[:, :, None]-line)**2 / vy)
    around = (az @ throw) / az.sum(1, keepdims=True)
    rounded = np.einsum('ij,ikj->ik', around, vertical) / vertical.sum(2)
    return rounded * _smooth((y[:, -1:]-y)/.035)


def _shell(code, look, level, tab):
    # One row's worth of triangles now rounds both bindings. Add
    # meridians near the camera; keep 041's exact yoke reservation.
    na, nr = ((82, 13), (60, 10), (48, 8), (32, 6), (28, 4))[level]
    if code == '041':
        na, nr = ((70, 15), (54, 11), (42, 9), (32, 6), (28, 4))[level]
    if level == 4 and code == '010':
        na = 24
    a = _stations(code, na)
    trow = np.linspace(0., 1., nr)
    hem_y, _ = _drape(code, look, tab, a, trow[:1])
    top = _topline(code, a)
    tt = np.tile(trow, (na + 1, 1))
    y = hem_y[:, None] + (top - hem_y)[:, None] * tt
    aa = np.repeat(a, nr)
    yy = y.ravel()
    ttf = tt.ravel()
    r, _, cx, cz = tab.sample(aa, yy, weights=False)
    ease = _WAIST_EASE + (_HEM_EASE - _WAIST_EASE) * _smooth((.945 - yy) / .15)
    # A straight span must clear the contour at its midpoint, not just
    # at its endpoints. Include the lining and the sloped hip section.
    # Adjacent pinned marks need not be equidistant. Cover the actual
    # widest chord at each column without losing the stride allowance.
    widths = np.diff(a)
    incident = np.maximum(np.r_[widths[-1], widths], np.r_[widths, widths[0]])
    half_step = np.repeat(np.maximum(.5*incident, np.pi/_DENSITY[level][0]), nr)
    ease += (r + ease) * (1 / np.cos(half_step) - 1)
    # Reserve another 4 mm at the coarsest waist for stride deformation.
    waist = _smooth((yy - .91) / .04)
    step = np.repeat((top - hem_y) / (nr - 1), nr)
    ease += (.5 * step * half_step + .004 * (18 / _DENSITY[level][0])**2) * waist
    # Only positive relief outside the eased lining. Compress it at
    # raised openings, without disturbing the shared waist compensation.
    ease += _pressed(code, look, tab, a, y).ravel()
    dx, dz = _AR * np.sin(aa), np.cos(aa)
    # Allow for the advancing thigh below the waist. Concentrate the extra
    # travel between the vents so their steep returns keep their shape.
    travel = (.016, .015, .006, .005, 0.)[level]
    ease += travel * (.4*_smooth((.91-yy)/.075)
                      + np.maximum(dz, 0)**4 * _smooth((.96-yy)/.065))
    # The short flares end directly over the socket. On distant meshes
    # a longer chord also spans the thigh during a lateral roll.
    spread = .006 if level >= 3 else 0.
    if code in ('114y','027y'):
        spread = .012
    elif code in ('021x','041','044y'):
        spread = .006
    ease += spread*_smooth((dz+.05)/.48)*_smooth((.96-yy)/.065)
    pos = np.stack((cx + (r + ease) * dx, yy, cz + (r + ease) * dz), 1)

    # Coarse thigh triangles traverse a longer chord as the knee lifts.
    # Leave the extra travel in front, fading to a fitted waistband.
    x, y, z = pos.T
    room = np.clip((.972-y)/.06,0.,1.)
    front = (.008,.009,.017,.018,.031)[level]
    rear = (.003,.003,.015,.016,.018)[level]
    z += np.clip((z+.015)/.045,-1,1)*(.003 + np.where(z>-.015,front,rear)*room)
    x += np.clip(x/.13,-1,1)*(.003 + .008*room)
    # Ease the front above the raised knee without widening the slits.
    z += .008*_smooth((z+.05)/.14)
    pos[-nr:] = pos[:nr]
    # Split on the short diagonal of the fitted quad. A fixed diagonal
    # cuts across the full rise of every other side of a slit.
    grid = np.arange(len(aa)).reshape(na+1, nr)
    left, right = grid[:-1, :-1], grid[1:, :-1]
    direct = ((pos[left]-pos[right+1])**2).sum(2)
    other = ((pos[right]-pos[left+1])**2).sum(2)
    faces = np.where((direct < other)[..., None],
                     np.stack((left, right, right+1, left, right+1, left+1), -1),
                     np.stack((left, right, left+1, right, right+1, left+1), -1))
    return pos, aa, ttf, faces.reshape(-1, 3)


def _normals(pos, faces):
    n = np.zeros_like(pos)
    fn = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]],
                  pos[faces[:, 2]] - pos[faces[:, 0]])
    np.add.at(n, faces.ravel(), np.repeat(fn, 3, axis=0))
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    return n


def _boundary(faces):
    """Boundary edges, directed as used by their single adjacent face."""
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]],
                            faces[:, [2, 0]]))
    key = np.sort(edges, axis=1)
    kk = key[:, 0] * (int(key[:, 1].max()) + 1) + key[:, 1]
    _, idx, cnt = np.unique(kk, return_index=True, return_counts=True)
    b = np.sort(idx[cnt == 1])
    return edges[b]


def _unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _sheet_normals(mid, faces, ray, rows):
    # Corner angles, not triangle area: a long oblique face should not
    # own the lighting of the small return on the other side. Accumulate
    # both sides of the UV cut before normalising.
    tri = mid[faces]
    edge = _unit(np.roll(tri, -1, axis=1) - tri)
    back = -np.roll(edge, 1, axis=1)
    angles = np.arccos(np.clip((edge*back).sum(2), -1., 1.))
    normals = _unit(np.cross(edge[:, 0], back[:, 0]))
    acc = np.zeros_like(mid)
    np.add.at(acc, faces.ravel() % (len(mid)-rows),
              (angles[..., None]*normals[:, None]).reshape(-1, 3))
    acc[-rows:] = acc[:rows]
    # Ease the highlight toward the ply separation direction where
    # the binding turns over. Lining and shell share one normal field.
    y = mid[:, 1].reshape(-1, rows)
    border = np.minimum(y-y[:, :1], y[:, -1:]-y)
    bias = .25 + .50*(1-_smooth(border/.020))
    return _unit(_unit(acc) + bias.reshape(-1, 1)*ray)


def _binding(mid, half, normal, rows):
    """Round both edges, retaining separate UVs but no split outline."""
    grid = np.arange(len(mid)).reshape(-1, rows)
    # Traverse each boundary in its sheet winding. The last vertex of
    # each loop is only a UV copy of its first.
    band = np.stack((grid[:, 0], grid[::-1, -1]))
    root, end = band[:, :-1], band[:, 1:]
    path = mid[root]
    tangent = _unit(np.roll(path, -1, axis=1) - path)
    prev = np.roll(tangent, 1, axis=1)
    forward = (tangent + prev)*.5
    turn = (tangent - prev)*.5
    # At the tip of a V, keep the mitre in the plane of both incident
    # edges. The correction tends to zero on a straight stretch.
    axis = normal[root]
    axis = axis - turn*(axis*turn).sum(-1, keepdims=True)
    crest = _unit(np.cross(forward, axis))
    # Use the thinner of the two sections perpendicular to the seam.
    d = half[root]
    width = np.minimum(np.linalg.norm(np.cross(d, tangent), axis=-1),
                       np.linalg.norm(np.cross(d, prev), axis=-1))
    # On an oblique turn the two seam tangents eat into different
    # plies. Ease the crest toward the wider half of the mitre.
    reach = (.80 + .125*(turn**2).sum(-1))*width / np.linalg.norm(forward, axis=-1)
    shift = .75*(_unit(d)*turn).sum(-1, keepdims=True)*(crest*turn).sum(-1, keepdims=True)
    peak = path + reach[..., None]*crest + shift*d

    def close(loop):
        return np.concatenate((loop, loop[:, :1]), axis=1).reshape(-1, 3)

    # Four piping chart corners per span and a shared centre row.
    # Index both plies directly so their position, normal and skinning
    # are identical to the sheet, also after inverse-shell expansion.
    size = len(mid)
    corners = np.stack((root, end, end+size, root+size), -1).ravel()
    sides = np.arange(len(corners)).reshape(*root.shape, 4)
    outer0, outer1, inner1, inner0 = np.moveaxis(sides, -1, 0)
    middle = np.arange(band.size).reshape(band.shape) + len(corners)
    m0, m1 = middle[:, :-1], middle[:, 1:]
    faces = np.stack((outer1, outer0, m0, outer1, m0, m1,
                      m1, m0, inner0, m1, inner0, inner1), -1)
    return corners, band.ravel(), close(peak), close(crest), faces.reshape(-1, 3)


def _stride_weights(pos, car_map):
    # Blend across both sockets instead of inheriting abrupt changes of
    # support at hull edges. Follow the same twist as the donor thigh on
    # the front quarters; the seat and waistband stay close to the hip.
    x, y, z = pos.T
    share = np.clip(.5 + x/.21, 0, 1)
    leg = np.clip((.96-y)/.22, 0, 1) * np.clip(.80 + 2.5*z, .55, 1)
    front = .5+.5*np.tanh((z-.020)/.040)
    leg += .16*front*np.tanh(x/.095)**2*np.exp(-((y-.89)/.094)**2)
    w = np.column_stack((1-leg, leg*share, leg*(1-share), np.zeros_like(leg)))
    hip = car_map['Jnt_C_Hip']
    slots = np.array([hip, car_map['Jnt_L_Leg1Twist'], car_map['Jnt_R_Leg1Twist'], hip], 'u1')
    # The shadow draw keeps just the two strongest influences.
    order = np.argsort(-w, axis=1)
    return slots[order], np.take_along_axis(w, order, axis=1).astype('f')


def _geom(code, look, level, tab, car_map):
    pos, aa, tt, faces = _shell(code, look, level, tab)
    rows = np.count_nonzero(aa == -np.pi)
    joints, w = _stride_weights(pos, car_map)

    # Lining: same cut, slid inward along the contour ray, reversed winding.
    n0 = len(pos)
    gap = _LINING_IN * np.stack((_AR*np.sin(aa), np.zeros_like(aa), np.cos(aa)), 1)
    gap[-rows:] = gap[:rows]
    mid = pos - .5*gap
    n_shell = _sheet_normals(mid, faces, _unit(gap), rows)
    corners, band, peak, crest, ff = _binding(mid, .5*gap, n_shell, rows)
    sheets = np.vstack((pos, pos-gap))
    normals = np.vstack((n_shell, -n_shell))
    P = np.vstack((sheets, sheets[corners], peak))
    N = np.vstack((normals, normals[corners], crest))
    I = np.vstack((faces, faces[:, ::-1] + n0, ff + 2*n0))
    edge = np.r_[corners % n0, band]
    Ib = np.vstack((joints, joints, joints[edge]))
    Wb = np.vstack((w, w, w[edge]))
    u_s = .03 + .58 * (aa + np.pi) / (2 * np.pi)
    v_s = .06 + .92 * tt
    u_l = .65 + .32 * (aa + np.pi) / (2 * np.pi)
    v_f = np.where(tt[edge] > .97, .038, .016)
    v_f[:len(corners)] += np.where(corners < n0, -.008, .008)
    UV = np.vstack((np.stack((u_s, v_s), 1),
                    np.stack((u_l, v_s), 1),
                    np.stack((u_s[edge], v_f), 1)))
    return P, N, UV, I, Ib, Wb


def _atlas(code, look, tab):
    """1024² BC: fitted cloth on the shell chart, lining chart, piped edges.

    041 also bakes a real alpha channel for the transparent lace pass: a
    solid waist tier over variable sheer mesh and a denser scalloped lace
    hem whose embroidered threads stay opaque; the lining chart is kept
    translucent so it reads as a true underlayer instead of blocking the
    lace. Every other edition stays fully opaque.
    """
    size = 1024
    us = (np.arange(size) + .5) / size
    vs = (np.arange(size) + .5) / size
    rgb = np.empty((size, size, 3), np.float32)
    rgb[:] = cm._rgb(look.skirt) * .8
    rgb[:55] = cm._rgb(look.trim)

    def chart(u_lo, u_hi, dye, fabric, inset, tailor):
        mu = (us >= u_lo-.01) & (us <= u_hi+.01)
        mv = vs >= .054
        U, V = np.meshgrid(us[mu], vs[mv])
        a = -np.pi + np.clip((U - u_lo) / (u_hi - u_lo),0.,1.) * 2 * np.pi
        t = np.clip((V - .06) / .92, 0., 1.)
        hy, fold = _drape(code, look, tab, a[0], t[:, 0])
        y = hy + t * (_topline(code, a[0]) - hy)
        r, _, cx, cz = tab.sample(a.ravel(), y.ravel(), weights=False)
        r = r.reshape(a.shape)
        cx = cx.reshape(a.shape)
        cz = cz.reshape(a.shape)
        ease = _WAIST_EASE + (_HEM_EASE - _WAIST_EASE) * _smooth((.945 - y) / .15)
        relief = _relief(fold.T, y, t, _topline(code, a[0])-hy)
        rad = r + ease + relief - inset
        xyz = np.stack((cx + rad * _AR * np.sin(a), y,
                        cz + rad * np.cos(a)), -1)
        s = cm._Surface(xyz.reshape(-1, 3), np.full(xyz.shape, 140, 'u1')
                        .reshape(-1, 3))
        cloth = cm._textile(s, dye, fabric).reshape(a.shape + (3,))
        trim = cm._textile(s, look.trim, 'satin').reshape(a.shape + (3,))
        thread = None
        if not inset:
            thread = np.zeros(a.shape, np.float32)
            if code == '041':
                trim = .55 * trim + .45 * cm._rgb('743452')
            cloth = skirt_art.decorate(code, a, t, cloth, trim, 1000*relief, thread)
        d = np.minimum(np.abs(y - hy), np.abs(_topline(code, a) - y))
        cloth = cm._mix(cloth.reshape(-1, 3), trim.reshape(-1, 3),
                        cm._step(.0018 - d.ravel(), .0014)).reshape(a.shape + (3,))
        if tailor == 'lace':
            lace = np.abs(y - hy - .006 - .002 * np.cos(24. * a)) < .0012
            cloth[lace] = trim[lace]
        elif tailor == 'mandarin':
            seam = np.abs(_topline(code, a) - .013 - y) < .0014
            cloth[seam] = trim[seam]
        rgb[np.ix_(mv,mu)] = cloth
        return mu, mv, a, t, thread

    mu_s, mv, a_sh, t_sh, thread = chart(.03, .61, look.skirt,
                                        look.skirt_fabric, 0., look.accent)
    mu_l, mv_l, a_ln, _, _ = chart(.65, .97, look.lining,
                                   look.lining_fabric, _LINING_IN, '')

    stitches = np.zeros((size, size), 'u1')
    stitches[np.ix_(mv, mu_s)] = np.rint(255*thread)
    stitches = Image.fromarray(stitches)
    if code != '041':
        return Image.fromarray(np.rint(np.clip(rgb, 0, 255))
                               .astype('u1')).convert('RGBA'), stitches

    alpha = np.full((size, size), 255., np.float32)
    # Lower ~half of the overlay: variable transparent mesh (15-30%) with a
    # denser scalloped lace band (45-65%) at the hem; embroidery opaque.
    mesh = .20 + .09 * np.sin(11 * a_sh + 2.3) * np.sin(13 * t_sh + .7)
    lace = .55 + .10 * np.cos(6 * a_sh + .4)
    # Shape the velvet-to-net transition along the embroidered stems.
    phase = skirt_art._CUTS[code][1] * (a_sh + skirt_art._CUTS[code][2] * (1-t_sh)**2)
    scallop = .51 + .055 * np.cos(phase) + .016 * np.cos(2 * phase)
    zone = mesh + (lace - mesh) * _smooth((.29 + .04*np.cos(phase) - t_sh) / .12)
    sheer = zone + (1. - zone) * _smooth((t_sh - scallop + .12) / .24)
    alpha[np.ix_(mv, mu_s)] = np.maximum(sheer, thread) * 255.
    alpha[np.ix_(mv_l, mu_l)] = (.24 + .05 * np.sin(9 * a_ln)) * 255.
    rgba = np.concatenate((rgb, alpha[:, :, None]), axis=2)
    return Image.fromarray(np.rint(np.clip(rgba, 0, 255)).astype('u1'),
                           'RGBA'), stitches


def carrier_tables(g, carrier, inv):
    """Swept hip contour and carrier slots for all five LODs.

    Shared with other overlay builders (veil) so every garment drapes over
    the same CD_007 donor sections.
    """
    from compression import zstd
    bones, m2b, _ = g.parse_bfres_all_lods(carrier)
    car_map = {bones[m2b[i]]: i for i in inv}   # joint name -> carrier palette
    raw = zstd.decompress(
        (g.BASE_ROMFS / 'Character/CD/007/CD_007.bfres.zst').read_bytes())
    dbones, dpal, dshapes = g.parse_bfres_all_lods(raw)
    body = next(s for s in dshapes if s['name'].endswith('__Mat_Body'))
    tabs = [_slice_table(g, raw, body, dbones, dpal, car_map, lv)
            for lv in range(5)]
    return tabs, car_map


def piece(code, tabs, car_map):
    look = cm._LOOKS[code]
    if code in _EXTRA:
        dye, fabric, slit, hem = _EXTRA[code]
        look = replace(look, skirt=dye, skirt_fabric=fabric, slit=slit, hem=hem)
    lods = [_geom(code, look, lv, tab, car_map) for lv,tab in enumerate(tabs)]
    return lods, _atlas(code, look, tabs[0])
