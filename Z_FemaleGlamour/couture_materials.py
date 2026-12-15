"""Shared material & cutout shader contract for Z_FemaleGlamour (59 adult + 3 youth)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

YOUTH_CODES: frozenset[str] = frozenset({'025', '039', '048'})

ADULT_CODES: frozenset[str] = frozenset({
    '010', '021', '021x', '022', '022e', '022x', '022y', '023', '023q', '023y',
    '024', '024y', '025y', '027', '027y', '031', '031y', '033', '033y', '034',
    '034y', '036', '036y', '037', '037y', '039y', '041', '044', '044y', '048y',
    '049', '049y', '050', '050y', '052', '052y', '054', '054y', '090', '090y',
    '091', '091y', '092', '092y', '093', '093y', '097', '097y', '098', '099',
    '099y', '100', '107', '107q', '113', '114', '114y', '145', '163',
})

# Exact LightSkin RGB per personal CD model (extracted from LightSkin AssetTable.bin +0x118).
LIGHTSKIN_RGB: dict[str, tuple[int, int, int]] = {
    '010': (223, 195, 178),
    '021': (225, 203, 197),
    '021x': (225, 203, 197),
    '022': (181, 161, 153),
    '022e': (181, 161, 153),
    '022x': (181, 161, 153),
    '022y': (181, 161, 153),
    '023': (199, 171, 152),
    '023q': (199, 171, 152),
    '023y': (199, 171, 152),
    '024': (208, 188, 180),
    '024y': (208, 188, 180),
    '025': (209, 183, 173),
    '025y': (210, 187, 176),
    '027': (232, 198, 182),
    '027y': (232, 198, 182),
    '031': (228, 200, 189),
    '031y': (228, 200, 189),
    '033': (208, 172, 155),
    '033y': (197, 159, 139),
    '034': (219, 207, 199),
    '034y': (218, 207, 200),
    '036': (199, 162, 140),
    '036y': (199, 162, 140),
    '037': (208, 167, 150),
    '037y': (209, 169, 153),
    '039': (201, 161, 143),
    '039y': (201, 161, 143),
    '041': (201, 182, 182),
    '044': (204, 166, 148),
    '044y': (204, 166, 148),
    '048': (207, 168, 152),
    '048y': (207, 168, 152),
    '049': (211, 172, 155),
    '049y': (211, 172, 155),
    '050': (216, 183, 182),
    '050y': (216, 183, 182),
    '052': (204, 193, 171),
    '052y': (204, 193, 171),
    '054': (208, 168, 149),
    '054y': (208, 168, 149),
    '090': (156, 122, 107),
    '090y': (156, 122, 107),
    '091': (213, 188, 179),
    '091y': (213, 188, 179),
    '092': (226, 202, 193),
    '092y': (226, 202, 193),
    '093': (154, 129, 121),
    '093y': (154, 129, 121),
    '097': (219, 191, 166),
    '097y': (219, 191, 166),
    '098': (195, 162, 135),
    '099': (227, 196, 184),
    '099y': (227, 196, 184),
    '100': (214, 191, 184),
    '107': (206, 184, 173),
    '107q': (206, 184, 173),
    '113': (208, 183, 171),
    '114': (148, 120, 106),
    '114y': (148, 120, 106),
    '145': (185, 160, 143),
    '163': (205, 176, 160),
}



@dataclass(frozen=True)
class _Look:
    main: str
    trim: str
    lining: str
    fabric: str
    neckline: str
    back: float
    hem: float = 0.  # Zero denotes a one-piece or a separate fitted top.
    waist: str = 'plain'
    slit: str = ''
    lining_fabric: str = 'satin'


# PLAN section 4, in table order. Variants share a row only where the design
# is identical. Never trim suffixes: e.g. 022y changes both hem and palette.
_ROWS = {
    '050 050y': _Look('182b68', 'c8d6f5', '142254', 'patent', 'heart', .978,
                      lining_fabric='patent'),
    '049 049y': _Look('19141b', '8e1b2d', '171219', 'patent', 'halter', .963,
                      lining_fabric='patent'),
    '054 054y': _Look('5a162b', 'e2a87a', '4a1023', 'velvet', 'halter', .954,
                      waist='side', lining_fabric='velvet'),
    '090 090y': _Look('351b45', 'd9a66b', '2e153d', 'satin', 'halter', .964, waist='crop'),
    '114 114y': _Look('1c1820', 'b86b82', '17131a', 'velvet-gloss', 'halter', .948,
                      lining_fabric='velvet-gloss'),
    '092 092y': _Look('1b2652', 'b8c6ef', '162047', 'velvet', 'heart', .992,
                      lining_fabric='velvet'),
    '039y': _Look('3b1d52', 'd9b8f0', '301544', 'velvet', 'slip', .985),
    '010': _Look('f2eee9', 'd8b66c', 'f5f1ec', 'silk', 'sweet-v', .964, waist='side'),
    '023 023q 023y': _Look('6b1628', 'e2b669', '5c1021', 'silk', 'plunge', .956, waist='crop'),

    '022y': _Look('1f1924', 'dfb866', '6c1627', 'velvet', 'plunge', .980, .80),
    '034 034y': _Look('1d1c22', 'a6233a', '6d1527', 'sleek', 'lapel', 1.046, .80),
    '031 031y': _Look('2d2038', 'c7a2d9', '2a1638', 'knit', 'window', .976, .79,
                      lining_fabric='velvet'),
    '021 021x': _Look('231a2f', 'b698df', '2b1840', 'velvet', 'halter', .976, .81,
                      slit='left'),
    '100': _Look('201826', 'deb667', '6b1829', 'velvet', 'heart', 1.005, .81),
    '097 097y': _Look('211722', '9e1e32', '731426', 'silk', 'asymmetric', .990, .82,
                      'side', 'right'),
    '098': _Look('681a24', 'dca96e', '59121e', 'satin', 'slip', .971, .81, 'crop', 'left'),
    '093 093y': _Look('64172b', 'e09aa8', '521022', 'silk', 'slip', .981, .82, 'side'),
    '048y': _Look('173c32', 'd8ba76', '1a181e', 'velvet', 'plunge', .972, .82, 'crop'),
    '033 033y': _Look('4a1c26', 'dba772', '541422', 'satin', 'off-shoulder', 1.012, .82),
    '027 027y': _Look('221d2b', 'd4c3e8', 'f4f1f8', 'satin', 'window', .977, .82),
    '091 091y': _Look('f3ebe8', 'e8b8c0', 'f6e4e7', 'satin', 'off-shoulder', 1.012, .81),
    '037 037y': _Look('f2eff4', 'd8cbe8', 'f6f3f8', 'silk', 'slip', .968, .81),
    '052 052y': _Look('b7d4ec', 'eef4fa', 'c8e0f4', 'silk', 'slip', .956, .82),
    '099 099y': _Look('eff1f6', 'b8c4dc', 'f4f5fa', 'silk', 'heart', 1.013, .82),
    '036 036y': _Look('241723', 'e2b67c', '1c141c', 'satin', 'heart', 1.013, .83, 'crop'),
    '041': _Look('261b34', 'b98cd9', '5e1628', 'velvet', 'heart', 1.005, .81),
    '044 044y': _Look('184638', '1c1a20', '143d30', 'silk', 'slip', .967, .81, 'crop',
                      lining_fabric='velvet'),
    '163': _Look('9e1d2f', 'f2ecee', '8a1526', 'satin', 'heart', 1.010, .81),
    '025y': _Look('4d78b8', 'e8eef8', 'f3f5fa', 'velvet', 'sweet-v', 1.001, .81),

    '022 022e 022x': _Look('1d1722', 'e2ba64', '741628', 'velvet', 'plunge', .952, .76,
                           slit='right'),
    '113': _Look('194c3c', 'e5be68', '1c181d', 'silk', 'plunge', .956, .775, 'crop', 'both'),
    '145': _Look('361b4a', 'cdb0e8', '2a133c', 'silk', 'off-shoulder', 1.001, .78,
                 slit='left'),
    '024 024y': _Look('f2eee8', 'dfb868', 'f7f3ee', 'silk', 'window', .968, .77, slit='both'),
    '107 107q': _Look('a61d24', 'e5be66', '1d171a', 'silk', 'window', .968, .78,
                      slit='both'),
}
_LOOKS = {code: look for codes, look in _ROWS.items() for code in codes.split()}
assert _LOOKS.keys() == ADULT_CODES

def _rgb(hex_color):
    return np.frombuffer(bytes.fromhex(hex_color), np.uint8).astype(np.float32)


def _step(d, width=.0016):
    """Smooth coverage across a signed distance in metres."""
    t = np.clip(.5 + d / width, 0., 1.)
    return t * t * (3. - 2. * t)


def _bell(d, width):
    return np.exp(-np.square(d / width))


def _mix(a, b, amount):
    return a + (b - a) * amount[:, None]


class _Surface:
    """Per-texel signals, never statistics across an arbitrary UV tile."""
    def __init__(self, xyz, rgb):
        self.x, self.y, self.z = np.asarray(xyz, np.float32).T
        # A 14 x 11 cm ellipse. Distance along the cylinder is continuous
        # across each side, including where front and back meet at z=0.
        self.arc = .125 * np.arctan2(np.abs(self.x) * (11 / 14), self.z)
        self.side = np.minimum(self.arc, np.pi * .125 - self.arc)
        self.back = _step(-self.z, .055)
        r, g, b = rgb.astype(np.float32).T
        self.fold = (.30 * r + .60 * g + .10 * b - 140.) / 140.
        # Move the specular ridge gently along the waist/hip contour.
        self.ridge = (self.side + .015 * _bell(self.y - 1.035, .088)
                      - .008 * _bell(self.y - .903, .076) + .007 * self.back)


def _textile(s, dye, fabric):
    """Bounded dye + reflected light; pale colours retain highlight headroom."""
    rim = _step(s.side - .148, .080)
    ridge = s.ridge
    if fabric in ('patent', 'velvet-gloss'):
        dark = .875 - .19 * rim
        shine = .43 * _bell(ridge - .063, .009) + .22 * _bell(ridge - .100, .0055)
        if fabric == 'velvet-gloss':
            shine = .72 * shine + .09 * rim
    elif fabric == 'velvet':
        dark = .928 - .14 * rim
        shine = .094 * rim + .021 * _bell(ridge - .084, .042)
    elif fabric == 'knit':
        dark = .96 - .14 * rim
        shine = .026 * _bell(ridge - .078, .049)
    else:
        strength, width = {
            'silk': (.142, .029), 'satin': (.188, .021), 'sleek': (.128, .014)
        }[fabric]
        dark = .955 - .17 * rim
        shine = strength * _bell(ridge - .085, width) + .022 * rim

    # A change of dye must not obliterate folds baked into the source.
    base = _rgb(dye) * (dark * (1. + .38 * np.minimum(s.fold, 0.)))[:, None]
    bright = np.maximum(s.fold, 0.)[:, None]
    base += np.minimum(255. - base, .34 * base) * bright
    return base + (255. - base) * (shine * (1. + .22 * s.fold))[:, None]


def _skin(s, skin, distance):
    # Keep the central tone close to the actual model. A shallow curved
    # clavicle, sternum and spine and a 4 mm penumbra replace hard patches.
    x, y = np.abs(s.x), s.y
    clavicle = _bell(y - 1.291 - .22 * x, .009) * _bell(x - .064, .052)
    sternum = _bell(x, .014) * _bell(y - 1.206, .073)
    spine = _bell(x, .012) * _bell(y - 1.161, .148)
    shadow = ((1. - s.back) * (.027 * clavicle + .02 * sternum)
              + s.back * .029 * spine + .064 * _bell(distance, .004))
    return np.asarray(skin, np.float32) * (1. - shadow)[:, None]


def _piped(s, color, trim, distance):
    """2.2 mm binding, inset on the fabric side of the cut."""
    band = _step(.0011 - np.abs(distance + .0014), .0012)
    thread = _rgb(trim) * (.95 + .05 * s.fold)[:, None]
    return _mix(color, thread, band)


def _cut(s, cloth, trim, skin, distance):
    bound = _piped(s, cloth, trim, distance)
    return _mix(bound, _skin(s, skin, distance), _step(distance))


def _upper(s, look):
    """Signed openings: positive = skin. Curves are in bind-space metres."""
    y, u = s.y, s.arc
    back_arc = np.pi * .125 - u
    # Separate U-shaped back and neckline. Reduce the side width for deep
    # backs, leaving the front outline independent of the back's depth.
    rise = (.218 if look.back < .980 else .177) * (back_arc / .190) ** 2
    back = (y - look.back - rise) / np.hypot(1., 2. * rise / np.maximum(.001, back_arc))
    style = look.neckline
    if style == 'window':
        # Split lobes taper to a point below the centre; keep a real closed
        # strip of cloth between the window and the narrow standing collar.
        lobes = .031 - np.hypot(u - .025, y - 1.243)
        # The point meets the outer lobe on its tangent, without side spurs.
        point = np.minimum((y - 1.143 - 1.63 * u) * .523, 1.227 - y)
        heart = np.maximum(lobes, point)
        shoulder = y - (1.239 + .148 * _bell(u, .101))
        collar = 1.323 - y
        return np.maximum(np.minimum(np.maximum(back, shoulder), collar), heart)

    if style in ('heart', 'sweet-v'):
        neckline = y - 1.220 - .044 * _bell(u - .071, .047) + .011 * _bell(u, .018)
        if style == 'sweet-v':
            neckline = np.maximum(neckline, (y - 1.128 - 2.16 * u) / 2.38)
    else:
        depth = {'plunge': 1.121, 'off-shoulder': 1.157, 'halter': 1.103,
                 'asymmetric': 1.140, 'slip': 1.130, 'lapel': 1.126}[style]
        if style == 'halter' and look.waist == 'crop':
            depth = 1.122
        slope = 1.52 if style == 'lapel' else 1.84
        vee = (y - depth - slope * u) / np.hypot(1., slope)
        rim = 1.258 - .076 * _step(u - .135, .154)
        neckline = np.maximum(vee, y - rim)
    opening = np.maximum(neckline, back)
    if style in ('slip', 'halter', 'asymmetric', 'lapel'):
        # Halters converge toward the neck; camisole straps rise nearly
        # straight. The one-shoulder variant is intentionally not mirrored.
        h = _step(y - 1.294, .151)
        if style == 'halter':
            strap = np.abs(u - (.087 - .046 * h)) - .017
        elif style == 'asymmetric':
            strap = np.abs(u - (.092 + .011 * h)) - .024
            strap = np.maximum(strap, -s.x)
        elif style == 'lapel':
            strap = np.abs(u - (.092 - .032 * h)) - .038
        else:
            strap = np.abs(u - (.085 + .016 * h)) - .006
        opening = np.minimum(opening, strap)
    if look.waist == 'side':
        side = .066 - np.hypot((s.side - .193) * .72, s.y - 1.058)
        opening = np.maximum(opening, side)
    elif look.waist == 'crop':
        lower = .942 + .020 * _step(s.side - .119, .090)
        top = 1.094 - .010 * _bell(s.side - .073, .059)
        opening = np.maximum(opening, np.minimum(y - lower, top - y))
    return opening

def _panel(s, look, skin, *, separate):
    """CD_031y has a pair of waist panels at y ≈ .82–.97 m."""
    lining = _textile(s, look.lining, look.lining_fabric)
    hip = np.clip(s.side / (.125 * np.pi / 2), 0., 1.)
    high = look.fabric in ('velvet-gloss', 'patent')
    # Keep the lining inside the hem at the centre; only the slit can reveal it.
    centre = np.maximum(.819 - .026 * s.back, look.hem + .009)
    bottom = centre * (1. - hip) + (.938 if high else .927) * hip
    top = .898 + .068 * hip + .033 * s.back * (1. - hip)
    distance = (bottom - s.y) * .85
    if separate:
        distance = np.maximum(distance, (s.y - top) * .95)
    return _cut(s, lining, look.trim, skin, distance)


def _skirt(s, look, cloth, skin, code):
    hem = look.hem
    if code in ('093', '093y'):
        hem = hem + .148 * s.x  # bias cut
    if code in ('044', '044y'):
        cloth = _textile(s, look.trim, 'patent')
    elif code == '098':
        cloth = _textile(s, look.main, 'sleek')
    distance = hem - s.y
    if look.waist == 'crop':
        distance = np.maximum(distance, s.y - (.942 + .020 * _step(s.side - .119, .090)))
    if look.slit:
        # Side seam opening narrows continuously to the top of the slit.
        seam = .125 * np.pi / 2 - s.side
        gap = (.956 - s.y) * .268 - seam
        if look.slit == 'left':
            gap = np.minimum(gap, -s.x)
        elif look.slit == 'right':
            gap = np.minimum(gap, s.x)
        distance = np.maximum(distance, gap)
    edge = _piped(s, cloth, look.trim, distance)
    under = _panel(s, look, skin, separate=True)
    return _mix(edge, under, _step(distance))


def _bytes(colors):
    return np.rint(np.clip(colors, 0., 255.)).astype(np.uint8)


def shade_adult(
    code: str,
    xyz: np.ndarray,
    rgb: np.ndarray,
    skin_rgb: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Recolour Mat_Dress in bind space; never sample another tile's histogram."""
    look = _LOOKS[code]
    s = _Surface(xyz, rgb)
    cloth = _textile(s, look.main, look.fabric)
    skin = skin_rgb if skin_rgb is not None else LIGHTSKIN_RGB[code]
    opening = _upper(s, look)
    if code in ('027', '027y'):
        cloth = _mix(cloth, _textile(s, 'f2eff5', 'silk'), _step(s.y - 1.321))
    elif code in ('091', '091y'):
        cloth = _mix(cloth, _textile(s, '8f2234', 'satin'), _step(opening + .032))
    elif code in ('036', '036y'):
        tie = np.maximum(np.abs(s.x) - .038,
                         np.abs(s.y - 1.198) - .006 - .27 * np.abs(s.x))
        cloth = _mix(cloth, _textile(s, '681b31', 'satin'), _step(-tie) * (1. - s.back))
    top = _cut(s, cloth, look.trim, skin, opening)
    if look.hem:
        lower = _skirt(s, look, cloth, skin, code)
        # Meet the low back below its lowest point but stay above side slits.
        pivot = .985 if look.waist == 'crop' else .910 + .070 * _step(s.side - .118, .075)
        join = _step(s.y - pivot, .012)
    else:
        separate = look.waist == 'crop'
        lower = _panel(s, look, skin, separate=separate)
        pivot = .993 if separate else .925 + .040 * _step(s.side - .10, .15)
        join = _step(s.y - pivot, .024)
    return _bytes(_mix(lower, top, join))


def shade_brief(
    code: str,
    xyz: np.ndarray,
    rgb: np.ndarray,
) -> np.ndarray:
    """Shade the independent donor panels, leaving invalid model IDs as KeyError."""
    look = _LOOKS[code]
    return _bytes(_panel(_Surface(xyz, rgb), look, LIGHTSKIN_RGB[code], separate=True))
