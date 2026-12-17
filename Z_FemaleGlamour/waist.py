"""Open waist cloth: independent pattern pieces, five closed meshes and a cloth atlas."""
from math import pi

import numpy as np
from PIL import Image

# Each piece specifies its vertical span and four (angle, half-width) stations
# from skirt to bodice; the final scalar is the bias cut of both short edges.
# A station is a cut line, not a displacement of the carrier.
def _cut(lo, hi, stations, bias=0.):
    return lo, hi, np.asarray(stations, dtype=float), bias


_SPAN = (-.065, 1.065)
_PATTERNS = {
    # Side-cut dress: stepped leading seam and swept, short rear facing.
    '021': (
        _cut(*_SPAN, [(.88,.24), (1.03,.16), (1.28,.15), (1.37,.22)], .010),
        _cut(.43,1.067, [(-2.86,.12),(-2.70,.21),(-2.45,.24),(-2.29,.14)])),
    # Court basque: long centre panel with a waist nip; separate rear peak.
    '022e': (
        _cut(*_SPAN, [(0,.34),(0,.13),(.02,.23),(0,.36)], -.011),
        _cut(*_SPAN, [(2.94,.13),(2.86,.28),(2.83,.16),(2.98,.20)], .009),
        _cut(-.067,.45, [(-1.07,.23),(-1.18,.20),(-1.24,.16),(-1.26,.07)])),
    # Crossed kimono hem with short reverse fold, low skirt facing at the flank.
    '023q': (
        _cut(*_SPAN, [(-.58,.23),(-.27,.17),(.10,.23),(.45,.28)], .012),
        _cut(.31,1.066, [(-.95,.08),(-.91,.14),(-.67,.17),(-.48,.21)], -.010),
        _cut(-.067,.43, [(1.83,.21),(2.00,.23),(2.11,.15),(2.16,.08)])),
    # Swallowtail at the hip: three skirt-facing tips, only the outer sash rises.
    '024': (
        _cut(*_SPAN, [(1.66,.10),(1.55,.23),(1.32,.26),(1.26,.16)], .014),
        _cut(-.068,.74, [(2.48,.07),(2.37,.19),(2.16,.25),(1.96,.12)], -.009),
        _cut(-.067,.38, [(-.47,.10),(-.43,.25),(-.24,.19),(-.12,.09)])),
    # Open front keyhole, made of two opposed bows, and a short rear petal.
    '027': (
        _cut(*_SPAN, [(-.21,.15),(-.53,.19),(-.48,.18),(-.24,.17)], -.011),
        _cut(*_SPAN, [(.24,.16),(.51,.15),(.57,.24),(.25,.18)], .008),
        _cut(.48,1.068, [(-2.92,.08),(-2.84,.24),(-2.70,.29),(-2.61,.16)])),
    # Narrow joined double peaks, plus a hooked right skirt insert.
    '031': (
        _cut(*_SPAN, [(-1.49,.24),(-1.64,.13),(-1.64,.20),(-1.42,.12)], -.013),
        _cut(*_SPAN, [(1.81,.12),(1.98,.19),(1.77,.13),(1.57,.25)], -.010),
        _cut(-.067,.35, [(2.89,.20),(2.68,.26),(2.47,.13),(2.42,.07)])),
    # Off-centre formal chevron, straight back spine.
    '033y': (
        _cut(*_SPAN, [(.37,.21),(.02,.26),(-.33,.18),(-.47,.33)], -.011),
        _cut(*_SPAN, [(-2.97,.31),(-2.94,.19),(-2.94,.15),(-2.98,.23)], -.008)),
    # One-sided fringe: a long folded sash and three graduated cloth pennants.
    '034y': (
        _cut(*_SPAN, [(-1.22,.31),(-1.04,.22),(-.85,.15),(-.67,.23)], .010),
        _cut(.40,1.067, [(.68,.08),(.64,.15),(.53,.21),(.48,.24)], -.010),
        _cut(.16,1.065, [(1.13,.075),(1.18,.13),(1.12,.15),(1.03,.21)], .010),
        _cut(-.066,.62, [(2.21,.20),(2.03,.24),(1.83,.14),(1.78,.08)], -.011)),
    # Iris petals meet the skirt at two different positions, leaving the front open.
    '037': (
        _cut(*_SPAN, [(-.80,.12),(-1.09,.31),(-1.15,.25),(-.98,.13)], .013),
        _cut(.23,1.067, [(2.00,.08),(2.20,.20),(2.44,.31),(2.52,.20)], -.011),
        _cut(-.067,.39, [(.99,.22),(1.12,.31),(1.26,.19),(1.31,.09)], .011)),
    # Vertical silk placket, diagonal back rent, separate half-length hip fold.
    '044y': (
        _cut(*_SPAN, [(-.14,.12),(-.11,.15),(-.15,.11),(-.12,.14)], -.009),
        _cut(*_SPAN, [(2.84,.18),(2.62,.28),(2.26,.19),(2.02,.25)], .009),
        _cut(.42,1.068, [(-1.85,.08),(-1.74,.13),(-1.55,.30),(-1.47,.22)])),
    # Royal pointed plastron, with two split rear tabs rooted in the skirt.
    '049y': (
        _cut(*_SPAN, [(.03,.08),(.02,.31),(-.10,.39),(-.17,.24)], .011),
        _cut(-.068,.68, [(-2.72,.25),(-2.57,.19),(-2.37,.16),(-2.29,.08)], -.010),
        _cut(-.068,.44, [(2.47,.24),(2.56,.22),(2.66,.11),(2.75,.08)], .011)),
    # Long diagonal waterline paired with a small counter-fold at the shoulderward hem.
    '050': (
        _cut(*_SPAN, [(1.75,.12),(1.50,.22),(1.02,.31),(.66,.30)], .009),
        _cut(.40,1.066, [(.02,.07),(-.19,.15),(-.40,.19),(-.59,.21)], -.010),
        _cut(*_SPAN, [(-2.57,.24),(-2.45,.12),(-2.53,.18),(-2.80,.29)], .009)),
    # Step-cut nautical tab and offset rear split.
    '052': (
        _cut(*_SPAN, [(-.54,.30),(-.70,.20),(-.40,.13),(-.45,.27)], -.012),
        _cut(-.068,.52, [(1.99,.10),(2.10,.29),(2.29,.22),(2.39,.10)], -.010),
        _cut(.57,1.069, [(2.92,.10),(2.83,.16),(2.66,.23),(2.51,.27)])),
    # Two different petals rather than bilateral hourglass cloth.
    '054y': (
        _cut(*_SPAN, [(.49,.23),(.74,.37),(.69,.22),(.49,.15)], .012),
        _cut(*_SPAN, [(-.93,.11),(-1.01,.27),(-.82,.34),(-.58,.22)], -.010),
        _cut(-.068,.37, [(2.74,.24),(2.67,.17),(2.55,.10),(2.50,.06)], .009)),
    # Bias-cut ribbon, double peaked rear panel and isolated side slit.
    '090': (
        _cut(*_SPAN, [(.72,.10),(.49,.13),(.19,.11),(-.11,.12)], .014),
        _cut(*_SPAN, [(-2.74,.27),(-2.57,.13),(-2.61,.30),(-2.91,.16)], -.010),
        _cut(.60,1.066, [(-1.24,.09),(-1.16,.15),(-1.06,.23),(-.93,.31)], .010)),
    # Navy/silver formal wrap: continuous bias underlap, raised reverse-cross
    # lapel secured at the top, and a narrow back stay. Both hips remain bare.
    '092': (
        _cut(*_SPAN, [(-.53,.26),(-.23,.25),(.14,.26),(.52,.28)], .010),
        _cut(-.063,1.066, [(.66,.11),(.30,.14),(-.11,.16),(-.52,.21)], -.012),
        _cut(*_SPAN, [(2.94,.19),(2.97,.11),(2.88,.14),(2.72,.24)], .010)),
    # Bow-shaped opening on the right flank, with a shallow skirt gusset.
    '093y': (
        _cut(*_SPAN, [(-1.31,.16),(-.94,.17),(-.91,.22),(-1.27,.19)], -.010),
        _cut(*_SPAN, [(-1.80,.18),(-2.01,.23),(-2.04,.15),(-1.75,.17)], .010),
        _cut(-.067,.35, [(.15,.21),(.24,.31),(.47,.19),(.52,.09)], .011)),
    # Folded fan-panel with an abrupt second waist, trailing rear ribbon.
    '097': (
        _cut(*_SPAN, [(-.08,.26),(.05,.34),(.37,.14),(.55,.24)], .012),
        _cut(*_SPAN, [(2.95,.13),(2.62,.13),(2.43,.18),(2.19,.10)], -.009),
        _cut(.51,1.067, [(-1.45,.07),(-1.35,.18),(-1.16,.20),(-1.03,.24)])),
    # Three asymmetric narrow channels frame a front opening rather than a belt.
    '099': (
        _cut(*_SPAN, [(-.46,.12),(-.59,.21),(-.75,.12),(-.55,.23)], .010),
        _cut(*_SPAN, [(.42,.20),(.79,.13),(.95,.23),(1.17,.14)], -.010),
        _cut(*_SPAN, [(-2.88,.18),(-2.87,.23),(-2.74,.13),(-2.62,.16)], .009)),
    # Lapped fan at the lateral waist and two unequal skirt darts.
    '107q': (
        _cut(*_SPAN, [(1.97,.23),(1.75,.36),(1.58,.19),(1.83,.25)], -.010),
        _cut(-.068,.58, [(-.28,.19),(-.13,.29),(.15,.20),(.23,.08)], .012),
        _cut(-.068,.33, [(-2.68,.24),(-2.57,.16),(-2.46,.11),(-2.40,.06)], -.010)),
    # Botanical split side-seam, long vine line in front and two upward petals.
    '113': (
        _cut(*_SPAN, [(.60,.27),(.28,.15),(.14,.13),(.25,.19)], -.012),
        _cut(.25,1.066, [(-1.03,.08),(-1.15,.16),(-1.35,.25),(-1.63,.16)], .012),
        _cut(*_SPAN, [(2.79,.21),(2.57,.26),(2.70,.17),(2.97,.16)], .009)),
    # Reverse corsage: long leaf opens behind, short prongs on the face.
    '114y': (
        _cut(*_SPAN, [(-2.69,.13),(-2.52,.31),(-2.47,.32),(-2.77,.17)], .012),
        _cut(.24,1.068, [(-.85,.08),(-.74,.15),(-.60,.27),(-.35,.20)], .010),
        _cut(-.067,.44, [(.33,.31),(.43,.22),(.50,.15),(.59,.08)], -.012)),
}

CODES = frozenset(_PATTERNS)
_STATIONS = np.linspace(0, 1, 4)
# Exact station vertices at every tier; only the top levels add intermediate rows.
_GRID = ((15, 4), (12, 4), (9, 3), (6, 3), (3, 2))
_THICKNESS = .0013


def _normalise(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _piece(code, part, level, draft, sample):
    nt, nu = _GRID[level]
    t, u = np.meshgrid(np.linspace(0, 1, nt+1), np.linspace(0, 1, nu+1),
                       indexing='ij')
    lo, hi, stations, bias = draft
    center = np.interp(t, _STATIONS, stations[:, 0])
    width = np.interp(t, _STATIONS, stations[:, 1])
    a = center + (2*u-1)*width
    # Keep the bias inside the seam allowance; skew freely at a free tip.
    lower = lo + np.copysign(min(abs(bias), lo + .07), bias)*(2*u-1)
    upper = hi + np.copysign(min(abs(bias), 1.07 - hi), bias)*(2*u-1)
    v = (1-t)*lower + t*upper
    p, i, w = sample(((a.ravel()+pi)%(2*pi))-pi, v.ravel())
    p = np.asarray(p, dtype=float).reshape(t.shape + (3,))
    # Inset along the sweep ray. A sharp change in the hem tangent can
    # otherwise fold the lining across the next strip at coarse LODs.
    ray = _normalise(np.stack((1.27*np.sin(a),np.zeros_like(a),np.cos(a)),axis=2))
    if code == '092' and part == 1:
        # Only the crossing rises above the underlap. Return both ends
        # to the actual seam so the lower tip cannot float off the waist.
        n = _normalise(np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0)))
        lift = .0046*np.clip(4*(np.minimum(t,1-t)-.04),0,1)
        p = p + lift[...,None]*n
    inner = p - _THICKNESS*ray
    stride = nu+1
    grid = np.arange(t.size).reshape(t.shape)
    ar = grid[:-1, :-1].ravel()
    front = np.column_stack((ar, ar+1, ar+stride+1, ar+stride))
    # The shorter angular diagonal follows the carrier more closely on
    # bias-cut strips, particularly the 3×2 cells in the lowest tier.
    angles = a.ravel()[front]
    backslash = np.abs(angles[:, 2]-angles[:, 0]) <= np.abs(angles[:, 3]-angles[:, 1])
    forward = front[backslash]
    reverse = front[~backslash]
    faces = np.vstack((forward[:, [0, 1, 2]], forward[:, [0, 2, 3]],
                       reverse[:, [0, 1, 3]], reverse[:, [1, 2, 3]]))
    along = np.r_[grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]]
    next_ = np.roll(along, -1)
    m = t.size
    sides = np.column_stack((next_, along, along+m, next_+m))
    f = np.vstack((faces, faces[:, ::-1]+m, sides[:, [0, 1, 2]], sides[:, [0, 2, 3]]))
    # Shared vertices keep the closure index-exact; weighted edge normals
    # retain the fine sewn rim without splitting joints or building UV seams.
    p = np.vstack((p.reshape(-1, 3), inner.reshape(-1, 3)))
    cross = np.cross(p[f[:, 1]]-p[f[:, 0]], p[f[:, 2]]-p[f[:, 0]])
    normal = np.zeros_like(p)
    for col in f.T:
        np.add.at(normal, col, cross)
    # 128px-wide atlas bays, half-texel coordinates; same cloth on both faces.
    uv = np.column_stack(((part*128 + 4.5 + 119*u.ravel())/512,
                          (4.5 + 247*t.ravel())/256))
    return p, _normalise(normal), np.tile(uv, (2, 1)), f, np.tile(i, (2, 1)), np.tile(w, (2, 1))


def geometry(code, level, sample):
    """Return closed cloth positions, normals, UVs, triangles, joints and weights."""
    pieces = [_piece(code, k, level, draft, sample)
              for k, draft in enumerate(_PATTERNS[code])]
    p, n, uv, f, i, w = zip(*pieces)
    offsets = np.cumsum((0, *(len(x) for x in p[:-1])))
    return (np.concatenate(p), np.concatenate(n), np.concatenate(uv),
            np.concatenate([x+o for x, o in zip(f, offsets)]),
            np.concatenate(i), np.concatenate(w))


# Local cloth swatches: independent of the project entry point and game assets.
# The final field is the face's weave motif; adjacent panels alternate the grain.
_TEXTILES = {
    '021': ('271337','623882','ddc9e7', 'seed'),
    '022e': ('35152a','8c2f49','edd092', 'cord'),
    '023q': ('6c1c36','a93349','f5cc81', 'reed'),
    '024': ('211a36','544775','d6b574', 'fan'),
    '027': ('351225','9b3152','eac4ca', 'petal'),
    '031': ('4a1e65','7d48a2','ebccac', 'twill'),
    '033y': ('61233c','a64052','e1ae77', 'cord'),
    '034y': ('563a56','a84b73','efba9a', 'fringe'),
    '037': ('492d61','8455a2','e4c078', 'petal'),
    '044y': ('103b3c','227561','acdec4', 'reed'),
    '049y': ('39212b','a03441','e2bb87', 'fan'),
    '050': ('1b3577','4064a4','adc6ed', 'water'),
    '052': ('182a65','325b9e','bed2e6', 'cord'),
    '054y': ('571d3b','9e3455','e9bc8a', 'petal'),
    '090': ('3e275d','8258a2','e2bf84', 'twill'),
    '092': ('101c3e','2d456e','c7d4e8', 'silver'),
    '093y': ('623049','a63f6a','f4c6bf', 'fringe'),
    '097': ('391823','932943','e6c398', 'fan'),
    '099': ('242f4a','4c618c','d0daec', 'seed'),
    '107q': ('642437','a84048','efc473', 'fan'),
    '113': ('123e35','368467','ecd196', 'reed'),
    '114y': ('3b2735','a45c6b','e6af94', 'spray'),
}


def _thread(distance, width):
    return np.maximum(1 - np.abs(distance)/width, 0)


def _embroidery(style, x, t, part):
    phase = .13 * part
    if style == 'seed':
        return _thread(np.sin(2*pi*(3*x+phase))*np.sin(2*pi*(8*t+.2*x)), .24) * .66
    if style == 'cord':
        return _thread(np.abs(x-.5)-(.17+.04*np.cos(2*pi*3*t)), .021) * .91
    if style == 'reed':
        stem = .5 + .16*np.sin(2*pi*(1.1*t+phase))
        leaf = .27 * np.abs(np.sin(2*pi*3*t))
        return np.maximum(_thread(x-stem, .019), _thread(np.abs(x-stem)-leaf, .018)*.80)
    if style == 'fan':
        rays = np.arctan2((x-.5)*.73, .11+np.mod(2.15*t+phase, 1))
        return _thread(np.sin(19*rays), .21) * (.45+.47*np.sin(pi*np.mod(2.15*t+phase, 1)))
    if style == 'petal':
        stem = .5 + .19*np.cos(2*pi*t)
        petal = (.21*np.sin(pi*np.mod(4*t+phase, 1))**1.2)
        return _thread(np.abs(x-stem)-petal, .023) * .80
    if style == 'spray':
        curve = np.mod(4*(x-.5)**2 + 5*t + phase, 1)
        dots = np.sin(2*pi*(6*x - t))*np.sin(2*pi*(17*t+x))
        return np.maximum(_thread(curve-.18, .043)*.86,
                          _thread(dots-.81, .16)*.72)
    if style == 'fringe':
        length = .18+.24*(.5+.5*np.sin(9*pi*x+phase))
        return _thread(np.cos(2*pi*11*x), .30) * (t<length) * .80
    if style == 'twill':
        return _thread(np.sin(2*pi*(2.7*np.abs(x-.5)-5*t+phase)), .26)*.70
    if style == 'water':
        return _thread(np.sin(2*pi*(6*t+.18*np.sin(2*pi*(x+phase)))), .23)*.75
    if style == 'silver':
        # 092: two continuous silver cords and short seed stitches between.
        cords = np.maximum(_thread(x-.16, .031), _thread(x-.83, .027))
        return np.maximum(cords, _thread(np.sin(2*pi*13*t), .23)*(abs(x-.51)<.052)*.72)
    raise ValueError(f'Unknown waist weave motif: {style}')


def chart(code):
    """RGBA and raised thread coverage in four edge-padded bays."""
    base, lining, yarn, motif = _TEXTILES[code]
    base, lining, yarn = [np.array(list(bytes.fromhex(c))) for c in (base, lining, yarn)]
    chart_px = np.zeros((256, 512, 4), dtype=np.uint8)
    stitches = np.zeros(chart_px.shape[:2], 'u1')
    px, py = np.meshgrid(np.arange(128), np.arange(256))
    x = np.clip((px-4)/119, 0, 1)
    t = np.clip((py-4)/247, 0, 1)
    for part in range(len(_PATTERNS[code])):
        grain = t + (.20 if part%2 == 0 else -.19)*(x-.5)
        weave = np.cos(2*pi*(32*x+19*grain))*np.cos(2*pi*37*grain)
        fold = .5+.5*np.cos(pi*(x-.51+.10*np.sin(6*t+part)))
        seam_pos = .48+.16*np.sin(2*pi*(t+.11*part))
        inset = .24+.34*(x>seam_pos)+.16*fold
        body = base + (lining-base)*inset[..., None] + (5*weave)[..., None]
        edge = np.minimum.reduce((x, 1-x, .78*t, .78*(1-t)))
        binding = .79*_thread(edge-.014,.014) + .39*_thread(edge-.043,.009)
        stitch = _thread(x-seam_pos,.012)*(.45+.52*(np.cos(2*pi*44*t)>0))
        motif_map = _embroidery(motif, x, t, part)
        strength = np.maximum.reduce((binding, stitch*.58, motif_map))*(.92+.08*weave)
        rgb = body + (yarn-body)*strength[..., None]
        bay = chart_px[:, part*128:(part+1)*128]
        bay[..., :3] = np.rint(np.clip(rgb, 0, 255)).astype(np.uint8)
        bay[..., 3] = 255
        stitches[:, part*128:(part+1)*128] = np.rint(255*strength)
    return Image.fromarray(chart_px), Image.fromarray(stitches)
