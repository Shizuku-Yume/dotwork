"""Shared material & cutout shader contract for Z_FemaleGlamour (59 adult + 3 youth)."""
from __future__ import annotations

from dataclasses import dataclass, replace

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
    '010': (227, 198, 180),
    '021': (225, 203, 197),
    '021x': (225, 203, 197),
    '022': (202, 184, 180),
    '022e': (202, 184, 180),
    '022x': (202, 184, 180),
    '022y': (202, 184, 180),
    '023': (213, 188, 173),
    '023q': (213, 188, 173),
    '023y': (213, 188, 173),
    '024': (208, 188, 180),
    '024y': (208, 188, 180),
    '025': (221, 192, 182),
    '025y': (223, 195, 183),
    '027': (232, 199, 182),
    '027y': (232, 199, 182),
    '031': (228, 200, 189),
    '031y': (228, 200, 189),
    '033': (235, 195, 179),
    '033y': (219, 181, 164),
    '034': (219, 207, 199),
    '034y': (218, 207, 200),
    '036': (219, 182, 163),
    '036y': (219, 182, 163),
    '037': (224, 184, 171),
    '037y': (225, 187, 174),
    '039': (222, 181, 167),
    '039y': (222, 181, 167),
    '041': (201, 182, 182),
    '044': (220, 184, 170),
    '044y': (220, 184, 170),
    '048': (222, 185, 172),
    '048y': (222, 185, 172),
    '049': (224, 187, 172),
    '049y': (224, 187, 172),
    '050': (216, 183, 182),
    '050y': (216, 183, 182),
    '052': (204, 193, 171),
    '052y': (204, 193, 171),
    '054': (223, 185, 170),
    '054y': (223, 185, 170),
    '090': (207, 163, 145),
    '090y': (207, 163, 145),
    '091': (213, 188, 179),
    '091y': (213, 188, 179),
    '092': (226, 202, 193),
    '092y': (226, 202, 193),
    '093': (200, 167, 160),
    '093y': (200, 167, 160),
    '097': (227, 196, 169),
    '097y': (227, 196, 169),
    '098': (216, 183, 159),
    '099': (227, 196, 184),
    '099y': (227, 196, 184),
    '100': (222, 196, 187),
    '107': (206, 184, 173),
    '107q': (206, 184, 173),
    '113': (219, 193, 180),
    '114': (88, 69, 62),
    '114y': (88, 69, 62),
    '145': (128, 113, 103),
    '163': (205, 176, 160),
}


@dataclass(frozen=True)
class _Look:
    main: str
    trim: str
    lining: str
    fabric: str
    neckline: str
    back_cut: str = 'thong'
    garters: bool = True
    sheer: float = 1.
    mesh: str = ''
    inner: str = 'micro_bra'
    hem: float = 0.
    slit: str = ''
    skirt: str = ''
    skirt_fabric: str = ''
    lining_fabric: str = 'satin'
    accent: str = ''


@dataclass(frozen=True)
class _Formal:
    """Individually patterned, continuous cloth across shell and donor seams."""
    main: str
    trim: str
    lining: str
    fabric: str
    motif: str
    back_cut: str = 'cheeky'


# V2 §4.2. Never derive the design by removing a model's suffix. Some
# versions of the same character are worn at different ages. A model shared
# with a younger appearance needs coverage on *both* material entry points.
_LOOKS = {
    '010': _Look('ab1140', 'efc574', '911335', 'satin', 'micro_bra',
                 sheer=.34, mesh='695e71', accent='pearl'),
    '021': _Look('32145b', 'c799eb', '491047', 'patent_wet', 'sheer_bodysuit', 'cheeky',
                 sheer=.36, mesh='281235', hem=.81, slit='left',
                 skirt='271037', skirt_fabric='velvet'),
    '022': _Look('17131f', 'daa34a', '90142c', 'patent_wet', 'harness_corset'),
    '023': _Look('ad1028', 'efba4b', 'a80f29', 'silk', 'micro_bra', accent='chain'),
    '024': _Look('191624', 'efc067', '17131e', 'patent_wet', 'harness_corset',
                 sheer=.34, mesh='4f4438', accent='crop', lining_fabric='patent_wet'),
    '024y': _Look('1e1723', 'e4ac49', '17131e', 'patent_wet', 'harness_corset',
                  sheer=.34, mesh='463546', accent='crop', lining_fabric='patent_wet'),
    '025y': _Look('193cba', '82b9ff', '122893', 'patent_wet', 'micro_bra', 'cheeky',
                  sheer=.32, mesh='16285c', lining_fabric='patent_wet'),
    '027': _Look('191222', 'cd203d', '261321', 'patent_wet', 'keyhole_open',
                 lining_fabric='patent_wet'),
    '031': _Look('65178c', 'ecc68d', '471062', 'satin', 'sheer_bodysuit', 'cheeky',
                 sheer=.36, mesh='321446', inner='underboob'),
    '033': _Formal('75142e', 'f1c36e', '360b24', 'velvet', 'chevron'),
    '033y': _Look('801128', 'd68b60', '6a0d22', 'patent_wet', 'harness_corset',
                  accent='crop', lining_fabric='patent_wet'),
    '034': _Look('840e2c', 'db465c', 'a11130', 'satin', 'micro_bra',
                 sheer=.38, mesh='16111d', hem=.81, slit='right',
                 skirt='171422', skirt_fabric='patent_wet'),
    '036': _Formal('60366d', 'fff0cf', '402655', 'silk', 'bow'),
    '036y': _Look('471039', 'f1a68b', '3b113a', 'satin', 'underboob', accent='tie'),
    '037': _Look('461049', 'b57ee2', '3b0f3e', 'satin', 'sheer_bodysuit',
                 sheer=.35, mesh='2a1438', inner='micro_bra'),
    '037y': _Look('371242', 'd398ed', '2f0f36', 'satin', 'sheer_bodysuit',
                  sheer=.35, mesh='291841', inner='micro_bra'),
    '039y': _Look('481595', 'cf76f2', '380e66', 'patent_wet', 'deep_sling',
                  lining_fabric='patent_wet'),
    '041': _Look('221534', 'd62652', '8c1230', 'velvet', 'keyhole_open', 'cheeky'),
    '044': _Formal('075a42', 'e7c36c', '08342f', 'silk', 'leaf'),
    '044y': _Look('075944', '171423', '15131c', 'silk', 'micro_bra',
                  garters=False, lining_fabric='patent_wet'),
    '048y': _Look('074333', 'e8b94c', '102927', 'velvet', 'underboob', 'cheeky'),
    '049': _Look('14131b', 'd11131', '160f19', 'patent_wet', 'deep_sling',
                 lining_fabric='patent_wet'),
    '050': _Look('122b93', 'afcbfc', '132174', 'patent_wet', 'harness_corset',
                 lining_fabric='patent_wet'),
    '052': _Look('102866', '8dbfe9', '102875', 'patent_wet', 'micro_bra', 'cheeky',
                 sheer=.36, mesh='51698b', lining_fabric='patent_wet'),
    '054': _Look('830f30', 'ed9a80', '97152f', 'velvet', 'deep_sling'),
    '090': _Look('521176', 'e2ad4a', '360d57', 'satin', 'micro_bra'),
    '091': _Look('b10f43', 'ee8490', '9d1238', 'satin', 'micro_bra',
                 sheer=.36, mesh='4c2034', accent='blush'),
    '092': _Look('101e48', 'b7c7e0', '111b39', 'patent_wet', 'underboob',
                 lining_fabric='patent_wet'),
    '093': _Look('9e114a', 'fc92af', 'a61034', 'silk', 'deep_sling', 'cheeky',
                 hem=.81, slit='left', skirt='851341', skirt_fabric='silk', accent='bias'),
    '097': _Look('291523', 'd81a35', 'a01130', 'silk', 'harness_corset', accent='asymmetric'),
    '098': _Look('ae1622', 'f4c458', 'a81226', 'silk', 'micro_bra', accent='chain'),
    '099': _Look('161927', 'c0cce5', '111321', 'patent_wet', 'deep_sling',
                 lining_fabric='patent_wet'),
    '100': _Look('17121b', 'e6b84e', '931128', 'velvet', 'keyhole_open',
                 sheer=.35, mesh='14121a', accent='waist'),
    '107': _Look('be1322', 'f3bd4f', '19111c', 'patent_wet', 'keyhole_open',
                 sheer=.36, mesh='170e1b', hem=.80, slit='both',
                 skirt='9d0e20', skirt_fabric='patent_wet', accent='mandarin'),
    '113': _Look('04634a', 'f7c347', '065b41', 'silk', 'deep_sling', 'cheeky',
                 sheer=.36, mesh='0c342b'),
    '114': _Look('19121e', 'd17a92', '20111e', 'patent_wet', 'harness_corset',
                 lining_fabric='patent_wet'),
    '145': _Look('451043', 'c397ee', '45113e', 'satin', 'sheer_bodysuit',
                 sheer=.36, mesh='24143a', inner='deep_sling', hem=.80, slit='left',
                 skirt='2b143f', skirt_fabric='satin'),
    '163': _Look('bb102d', 'e35872', '18111d', 'patent_wet', 'underboob',
                 sheer=.36, mesh='190e1d', hem=.80, slit='right',
                 skirt='96132d', skirt_fabric='patent_wet', accent='lace'),
}
# A separate colourway for each edition, without duplicating all the cut data.
_LOOKS.update({
    '021x': replace(_LOOKS['021'], main='271440', skirt='3d1552'),
    '022e': replace(_LOOKS['022'], main='20131e', trim='f0bb56'),
    '022x': replace(_LOOKS['022'], main='14121c', trim='c3954a'),
    '022y': replace(_LOOKS['022'], main='211a22', trim='ffcd75'),
    '023q': replace(_LOOKS['023'], main='981128'),
    '023y': replace(_LOOKS['023'], main='b91730', trim='d5993c'),
    '027y': replace(_LOOKS['027'], main='241526', trim='f12f47'),
    '031y': replace(_LOOKS['031'], main='511476', trim='d8abef'),
    '034y': replace(_LOOKS['034'], main='6e0e25', trim='f25972', skirt='211520'),
    '049y': replace(_LOOKS['049'], main='21131d', trim='f43242'),
    '050y': replace(_LOOKS['050'], main='193ab0', trim='d1e3ff'),
    '052y': replace(_LOOKS['052'], main='0c245a', trim='b3d6ff'),
    '054y': replace(_LOOKS['054'], main='681026', trim='f2b19e'),
    '090y': replace(_LOOKS['090'], main='40105d', trim='f7c964'),
    '091y': replace(_LOOKS['091'], main='990f35', trim='f3a3a5'),
    '092y': replace(_LOOKS['092'], main='121838'),
    '093y': replace(_LOOKS['093'], main='ab1353', trim='ee99c9', skirt='741543'),
    '097y': replace(_LOOKS['097'], main='471128'),
    '099y': replace(_LOOKS['099'], main='12141c'),
    '107q': replace(_LOOKS['107'], main='9c101d', skirt='800d17'),
    '114y': replace(_LOOKS['114'], main='201820', trim='e09da2'),
})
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
    t = amount[:, None]
    return a * (1. - t) + b * t


class _Surface:
    """Per-texel signals, never statistics across an arbitrary UV tile."""
    def __init__(self, xyz, rgb):
        self.x, self.y, self.z = np.asarray(xyz, np.float32).T
        # A 14 x 11 cm ellipse. Distance along the cylinder is continuous
        # across each side, including where front and back meet at z=0.
        self.arc = .125 * np.arctan2(np.abs(self.x) * (11 / 14), self.z)
        self.side = np.minimum(self.arc, np.pi * .125 - self.arc)
        self.back = _step(-self.z, .055)
        self.rim = _step(self.side - .148, .080)
        r, g, b = rgb.astype(np.float32).T
        self.fold = (.30 * r + .60 * g + .10 * b - 140.) / 140.
        # Move the specular ridge gently along the waist/hip contour.
        self.ridge = (self.side + .015 * _bell(self.y - 1.035, .088)
                      - .008 * _bell(self.y - .903, .076) + .007 * self.back)


def _textile(s, dye, fabric):
    """Keep the broad, baked fold values; don't normalise each UV tile."""
    rim, ridge = s.rim, s.ridge
    if fabric == 'patent_wet':
        dark = .82 - .24 * rim
        shine = .56 * _bell(ridge - .063, .007) + .30 * _bell(ridge - .100, .0045)
    elif fabric == 'velvet':
        dark = .91 - .17 * rim
        shine = .094 * rim + .028 * _bell(ridge - .084, .042)
    else:
        strength, width = {'silk': (.164, .030), 'satin': (.235, .019)}[fabric]
        dark = .95 - .17 * rim
        shine = strength * _bell(ridge - .085, width) + .022 * rim

    base = _rgb(dye) * (dark * (1. + .38 * np.minimum(s.fold, 0.)))[:, None]
    base += np.minimum(255. - base, .34 * base) * np.maximum(s.fold, 0.)[:, None]
    return base + (255. - base) * (shine * (1. + .22 * s.fold))[:, None]


def _skin(s, skin, distance):
    """Underpainting stays within six RGB steps, even at the seam."""
    x, y = np.abs(s.x), s.y
    clavicle = _bell(y - 1.291 - .22 * x, .009) * _bell(x - .064, .052)
    sternum = _bell(x, .014) * _bell(y - 1.206, .073)
    spine = _bell(x, .012) * _bell(y - 1.161, .148)
    contour = (1. - s.back) * (3.8 * clavicle + 2.7 * sternum) + s.back * 4.3 * spine
    shadow = np.maximum(contour, 5.5 * _bell(distance, .004))
    return np.asarray(skin, np.float32) - shadow[:, None]


def _veil(s, look, skin):
    # The atlas is RGB, not RGBA. Bake a tinted optical layer *before*
    # compositing the opaque panels to keep their highlights independent.
    alpha = look.sheer + (1. - look.sheer) * .42 * s.rim
    cloth = _textile(s, look.mesh, 'silk')
    return _mix(skin, cloth, alpha)


def _bind(s, under, cloth, trim, d):
    """All distances are positive inside; piping sits 0–2 mm inside."""
    thread = _rgb(trim) * (.94 + .055 * s.fold)[:, None]
    border = _step(.002 - d, .0012)
    return _mix(under, _mix(cloth, thread, border), _step(d, .00075))


def _line(u, y, x0, y0, x1, y1, width):
    """Capsule with physical width, including on diagonals."""
    dx, dy = x1 - x0, y1 - y0
    x, h = u - x0, y - y0
    t = np.clip((x * dx + h * dy) / (dx * dx + dy * dy), 0., 1.)
    return .5 * width - np.hypot(x - t * dx, h - t * dy)


def _cups(s):
    u, y = s.arc, s.y
    # Scalloped lower seam with a rounded, tapered crown and centre bridge.
    q = (u - .065) / .061
    bottom = (y - 1.139 - .021 * q ** 2) / np.hypot(1., .69 * q)
    top = (1.241 - .076 * q ** 2 - y) / np.hypot(1., 2.49 * q)
    return np.maximum(np.minimum(bottom, top),
                      np.minimum(.028 - u, .005 - np.abs(y - 1.163)))


def _diamond(s):
    # Half-width .063 m; slopes are normalised so gold binding doesn't
    # thicken near either tip. The void has the same sign as the opening.
    u, y = s.arc, s.y
    return np.minimum((.56 * (y - 1.060) - u) / 1.146,
                      (.682 * (1.265 - y) - u) / 1.211)


def _upper(s, look):
    u, y = s.arc, s.y
    style = look.inner if look.neckline == 'sheer_bodysuit' else look.neckline
    clasp = np.minimum(u - .093, .005 - np.abs(y - 1.170))
    if style == 'micro_bra':
        strap = _line(u, y, .065, 1.230, .102, 1.365, .007)
        if look.accent == 'chain':
            strap = _line(u, y, .065, 1.230, .031, 1.348, .007)
        d = np.maximum(np.maximum(_cups(s), strap), clasp)
    elif style == 'underboob':
        arch = _bell(u - .066, .045)
        bottom = y - 1.171 - .015 * arch
        top = 1.269 - .044 * ((u - .068) / .060) ** 2 - y
        band = np.minimum(u - .100, .005 - np.abs(y - 1.203))
        halter = _line(u, y, .079, 1.241, .032, 1.348, .014)
        d = np.maximum(np.maximum(np.minimum(bottom, top), halter), band)
    elif style in ('deep_sling', 'plunge', 'halter'):
        depth, span = {'deep_sling': (1.040, .039), 'plunge': (1.070, .067),
                       'halter': (1.060, .059)}[style]
        # A joined stem below the V, then two narrow curved bands.
        centre = span / 2 + .325 * (y - depth) - .081 * _step(y - 1.29, .165)
        d = np.minimum(span / 2 - np.abs(u - centre), np.minimum(y - depth + .004, 1.361 - y))
        stem = np.minimum(.012 + (span - .012) * _step(y - depth + .040, .080) - u,
                          np.minimum(y - .909, depth + .004 - y))
        d = np.maximum(d, stem)
        if style == 'halter':
            d = np.minimum(d, y - 1.127)
    elif style == 'keyhole_open':
        # A cut through the shell, not a contrasting patch painted on top.
        outline = .092 - .055 * _bell(y - 1.049, .076) + .027 * _bell(y - 1.192, .053)
        panel = np.minimum(outline - u, np.minimum(y - .916, 1.301 - y))
        collar = np.minimum(y - 1.295, 1.317 - y)
        d = np.maximum(np.minimum(panel, -_diamond(s)), collar)
    elif style == 'harness_corset':
        outer = .123 - .059 * _bell(y - 1.047, .083)
        plunge = (u - .34 * (y - 1.038)) / 1.056
        low = 1.088 + .017 * _bell(u - .065, .041) if look.accent in ('crop', 'asymmetric') else .915
        stays = np.minimum(np.minimum(outer - u, plunge), np.minimum(y - low, 1.177 - y))
        # Let the two 10 mm tapes traverse the centre, rather than
        # reflecting their edges into a tapered seam at the crossing.
        offset = .025 if look.accent == 'asymmetric' else 0.
        cross = np.copysign(u, s.x)
        strap = _line(cross, y, .094, 1.212, -.056 + offset, 1.333, .010)
        strap = np.maximum(strap, _line(cross, y, -.094, 1.212, .056 + offset, 1.333, .010))
        collar = .005 - np.abs(y - 1.333)
        d = np.maximum.reduce([stays, _cups(s), strap, collar])
    else:
        raise KeyError(style)
    if look.neckline == 'sheer_bodysuit':
        waist = np.minimum(.005 - np.abs(u - .069), np.minimum(y - .912, 1.198 - y))
        belt = np.minimum(.005 - np.abs(y - 1.007), .151 - u)
        d = np.maximum(d, np.maximum(waist, belt))
    elif look.accent == 'blush':
        sash = _line(u, y, .118, .941, .017, 1.155, .008)
        d = np.maximum(d, sash)
    elif look.accent == 'tie':
        bow = np.minimum(.035 - u, .005 + .27 * u - np.abs(y - 1.211))
        d = np.maximum(d, bow)
    return d


def _mesh(s, look):
    u, y = s.arc, s.y
    if look.neckline == 'sheer_bodysuit':
        # Wrap the sides, leave a deep rounded opening over the spine.
        v = np.pi * .125 - u
        back = .918 + .349 * _step(v - .133, .154) - y
        top = 1.316 - .058 * _step(u - .116, .146)
        return np.minimum(np.minimum(back, top - y), y - .913)
    if look.accent == 'waist':
        top = 1.084 - .060 * _step(u - .092, .120)
        side = .144 - .019 * _bell(y - .990, .053) - u
        return np.minimum(np.minimum(side, -_diamond(s)), np.minimum(y - .915, top - y))
    if look.accent == 'mandarin':
        side = .129 - .065 * _bell(y - 1.043, .067) - u
        return np.minimum(np.minimum(side, -_diamond(s)), np.minimum(y - .917, 1.300 - y))
    # Upper yokes leave the waist open. A low-amplitude scallop is only
    # applied along the lace edge, never across the whole mesh as a grid.
    lace = .002 * np.cos(210. * u) if look.accent in ('lace', 'blush') else 0.
    low = 1.127 + .021 * _step(u - .085, .080) + lace
    if look.neckline == 'underboob':
        low = 1.177 + .014 * _bell(u - .068, .055)
    top = 1.302 - .048 * _step(u - .102, .104) + lace
    outer = .158 - .040 * _bell(y - 1.135, .043) - .042 * _bell(y - 1.30, .028)
    return np.minimum(outer - u, np.minimum(y - low, top - y))


def _bodice(s, look, skin, facing=None):
    d = _upper(s, look)
    if facing is not None:
        d = np.maximum(d, facing)
    base = _skin(s, skin, d)
    if look.sheer < 1.:
        base = _mix(base, _veil(s, look, base), _step(_mesh(s, look)))
    cloth = _textile(s, look.main, look.fabric)
    if look.accent == 'tie':
        bow = np.minimum(.035 - s.arc, .005 + .27 * s.arc - np.abs(s.y - 1.211))
        cloth = _mix(cloth, _textile(s, look.trim, 'satin'), _step(bow))
    if look.accent == 'chain':
        chain = _step(s.y - 1.239) * _step(.078 - s.arc)
        cloth = _mix(cloth, _textile(s, look.trim, 'silk'), chain)
    return _bind(s, base, cloth, look.trim, d)


def _brief(s, look, skin, under=None):
    """One pattern, on either the outer shell or the grafted donor panel."""
    x, y, v = np.abs(s.x), s.y, s.side
    t = np.clip(v / (.125 * np.pi / 2), 0., 1.)
    # Tuck the centre under a skirt's hem instead of leaving a tiny
    # detached triangle below it. The side arch still reaches .951 m.
    floor = .805 + max(0., look.hem - .800) * _bell(v, .025)
    front = (y - floor - .146 * t ** 1.08) * .80
    if look.back_cut == 'thong':
        # Narrow spine, flaring into a small triangle under the waist tape.
        width = .014 + .037 * _step(y - .905, .070)
        seat = np.minimum(width - x, y - floor)
    elif look.back_cut == 'cheeky':
        seat = (y - floor - .144 * t ** .78) * .81
    elif look.back_cut == 'high_v':
        seat = (y - floor - .145 * t ** 1.27) * .82
    else:
        raise KeyError(look.back_cut)

    rise = _step(t - .555, .85)
    tape = .917 + .002 * s.back
    tape += (.951 - tape) * rise
    half = .0065 - .001 * s.back * (1. - rise)
    band = half - np.abs(y - tape)
    body = np.minimum(front + (seat - front) * s.back, tape - y)
    if look.accent in ('blush', 'lace'):
        # Only the curved leg edge is scalloped. Keep the 8 mm tapes
        # straight, including the portion that meets the side band.
        scallop = .0018 * np.cos(260. * v)
        body += scallop * _step(y - .815, .030) * _step(tape - y - .007)
    d = np.maximum(band, body)
    if look.garters:
        strap = .004 - np.abs(x - (.068 - .006 * s.back))
        d = np.maximum(d, np.minimum(strap, np.minimum(y - .770, .920 - y)))
    lining = _textile(s, look.lining, look.lining_fabric)
    base = _skin(s, skin, d)
    if under is not None:
        base = _mix(base, under, _step(y - .905, .008))
    return _bind(s, base, lining, look.trim, d)


def _skirt(s, look, under):
    """A separate slitted overlay; the openings reveal the actual lining."""
    hem = look.hem
    if look.accent == 'bias':
        hem = hem + .070 * s.x
    top = .933 + .025 * _step(s.side - .135, .100)
    d = np.minimum(top - s.y, s.y - hem)
    gap = (.949 - s.y) * .33 - (np.pi * .125 / 2 - s.side)
    if look.slit == 'left':
        gap = np.minimum(gap, -s.x)
    elif look.slit == 'right':
        gap = np.minimum(gap, s.x)
    d = np.minimum(d, -gap)
    cloth = _textile(s, look.skirt, look.skirt_fabric)
    return _bind(s, under, cloth, look.trim, d)


def _formal(s, look):
    """Opaque dye on the original dress. All distances use bind-space metres."""
    u, y, a = s.side, s.y, s.arc / .125
    front = 1. - s.back
    ground = _textile(s, look.main, look.fabric)
    shadow = _textile(s, look.lining, 'silk')
    thread = _textile(s, look.trim, 'velvet')

    if look.motif == 'chevron':
        # Velvet cutaway coat. The satin revers turn back into notched points;
        # the back has a shallow yoke and a single inverted box pleat.
        rise = y - 1.151
        edge = .013 + .51 * rise
        notch = .037 * _bell(y - 1.265, .009)
        outside = .036 + .95 * rise - notch - 1.78 * np.maximum(y - 1.295, 0.)
        lapel = np.minimum(u - edge, outside - u)
        bib = .021 + .16 * np.abs(rise) - u
        coat = _mix(ground, shadow, _step(np.maximum(bib, edge - u), .010))
        roll = _bell(u - edge - .010, .013)
        silk = _textile(s, 'a63248', 'satin') * (.78 + .33 * roll)[:, None]
        coat = _mix(coat, silk, _step(lapel, .009))
        braid = .78 * _bell(lapel - .003, .0046)
        for height in (1.052, 1.088, 1.124):
            cross = _line(u, np.abs(y - height), 0., 0., .035, .017, .005)
            braid = np.maximum(braid, .89 * _step(cross, .008))
        yoke = y - 1.222 - .39 * u
        back = _mix(ground, shadow, _step(np.maximum(yoke, .015 - u), .010))
        back_trim = .62 * _bell(yoke, .004) + .21 * _bell(u - .015, .005)
        coat = _mix(coat, back, s.back)
        braid = front * braid + s.back * back_trim

        # Seven central gores open from a narrow gather at the waist.
        flare = np.clip((1.018 - y) / .305, 0., 1.)
        span = .046 + .118 * flare
        phase = 7 * np.pi * np.minimum(u / span, 1.)
        fold = .5 + .5 * np.cos(phase)
        hem = y - .748 - .046 * np.sin(a)**2 + .007 * fold
        fan = _mix(shadow, ground, .13 + .87 * fold)
        fan = _mix(fan, thread, .28 * _bell(fold - .84, .18) * flare)
        fan = _mix(ground, fan, _step(span - u, .011))
        lower = _mix(shadow, ground, .42 * np.sin(8 * a)**2)
        fan = _mix(fan, lower, _step(.017 - hem, .012))
        border = .72 * _bell(hem - .017, .005) + .40 * _bell(hem + .003, .005)
        border = np.maximum(border, .70 * _bell(span - u, .005) * _step(hem - .014, .010))
        join = _step(1.016 - y, .009)
        cloth = _mix(coat, fan, join)
        braid = np.maximum(braid * (1. - join) + border * join, .66 * _bell(y - 1.016, .004))
        return _mix(cloth, thread, braid)

    if look.motif == 'bow':
        # Alternating tuck and gathered lip on each flounce. The higher
        # layer casts a soft shadow over the one below, not a stripe fill.
        lilac = _textile(s, 'b68fd2', 'silk')
        drape = _bell(y - 1.026 + .044 * np.sin(a)**2, .026)
        cloth = _mix(ground, shadow, .73 * drape)
        for height, scallops, drop, tilt in (
            (.570, 12, .029, .011), (.705, 10, .028, -.014),
            (.814, 8, .021, .022), (.935, 7, .018, -.019),
            (1.148, 9, .014, .060), (1.222, 8, .015, .058),
        ):
            phase = scallops * a
            lip = height + tilt * np.sin(a)**2 - drop * np.cos(phase)
            d = y - lip
            tuck = .5 + .5 * np.cos(3 * phase + 9 * d)
            gather = _bell(d - .024, .040)
            cloth = _mix(cloth, shadow, .74 * _bell(d + .009, .012))
            cloth = _mix(cloth, lilac, gather * (.27 + .60 * tuck) * _step(d, .010))
            piping = .76 * _bell(d - .003, .0058) + .36 * _bell(d - .018, .0048)
            cloth = _mix(cloth, thread, piping)
        # A cream silk bow with pinched loops, forked tails and a raised knot.
        h = y - 1.247
        tail = u - .012 + .39 * h - .009 * np.sin(44 * h)
        split = np.minimum(-h, h + .137 - .013 * _bell(tail, .009))
        tails = np.minimum(.019 - np.abs(tail), split)
        loops = np.minimum(.011 + .46 * u - np.abs(h - .12 * u),
                           .083 - u - 4. * h**2)
        knot = .019 - np.hypot(1.28 * u, h)
        outline = np.maximum(np.maximum(tails, loops), knot)
        cloth = _mix(cloth, shadow, .70 * front * _bell(outline, .009))
        crease = _bell(h - .04 * u, .005 + .10 * u)
        relief = .32 * crease + .18 * _bell(h - .32 * u, .0038)
        relief = np.maximum(.27 * _bell(tail + .009, .006) * _step(tails, .006), relief)
        relief = relief * _step(-knot, .006) + .35 * _bell(knot, .0045)
        bow = _mix(thread, ground, relief)
        return _mix(cloth, bow, front * _step(outline, .008))

    if look.motif == 'leaf':
        # The crossover is continuous at both sides, with the underfold
        # visible only above the bias edge. A falling vine repeats below.
        x = np.copysign(u, s.x)
        sweep = np.sin(x / .125)
        slope = np.cos(x / .125) / .125
        facing = y - 1.144 - .093 * sweep
        jade = _textile(s, '218467', 'silk')
        cloth = _mix(ground, shadow, .68 * _step(facing, .012))
        cloth = _mix(cloth, jade, _step(.025 - np.abs(facing + .035), .010))
        fluting = np.sin(9 * a + 1.6 * np.sin(2 * a) * np.cos(7 * y))**2
        cloth = _mix(cloth, jade, .41 * fluting * _step(.965 - y, .11))
        trim = .73 * _bell(facing, .007) + .40 * _bell(facing + .060, .006)
        cloth = _mix(cloth, thread, trim)
        # Staggered pairs of tapered leaves grow from the same curved stem.
        floss = _textile(s, '8cce98', 'silk')
        vine = _step(.166 - u, .035)
        for stem, gradient in ((facing - .043, .093 * slope),
                               (y - .779 + .053 * sweep, -.053 * slope)):
            cloth = _mix(cloth, thread, .62 * vine * _bell(stem, .0065))
            for sign in (-1, 1):
                t = sign * stem / .040
                axis = x + gradient * stem * .65 - .027 * t - .016 * sign
                offset = (axis + .035) % .070 - .035
                blade = .012 * np.sin(np.pi * np.clip(t, 0., 1.)) - np.abs(offset)
                leaf = _step(blade, .013) * _step(np.minimum(t, 1. - t), .30)
                vein = .72 * _bell(offset, .0056)
                cloth = _mix(cloth, _mix(floss, thread, vein), leaf * vine)
        # Broad woven sash: counter-running satin diagonals meet between
        # double gilt selvages. Leave the garment's native shading intact.
        belt = y - 1.009 + .014 * np.sin(a)**2
        warp = np.cos(20 * a) - np.cos(91 * belt)
        weave = _bell(warp, .73)
        band = _mix(shadow, jade, .18 + .62 * weave)
        brocade = .58 * _bell(np.abs(warp) - 2., .47) * _step(.034 - np.abs(belt), .017)
        band = _mix(band, thread, brocade)
        selvage = .76 * _bell(np.abs(belt) - .050, .0072)
        selvage += .43 * _bell(np.abs(belt) - .033, .0062)
        band = _mix(band, thread, selvage)
        return _mix(cloth, band, _step(.060 - np.abs(belt), .016))

    raise KeyError(look.motif)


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
    if isinstance(look, _Formal):
        return _bytes(_formal(s, look))
    skin = skin_rgb if skin_rgb is not None else LIGHTSKIN_RGB[code]
    base = _brief(s, look, skin, _bodice(s, look, skin))
    if look.hem:
        base = _skirt(s, look, base)
    return _bytes(base)


def shade_brief(
    code: str,
    xyz: np.ndarray,
    rgb: np.ndarray,
) -> np.ndarray:
    """Shade the independent donor panels, leaving invalid model IDs as KeyError."""
    look = _LOOKS[code]
    s = _Surface(xyz, rgb)
    if isinstance(look, _Formal):
        return _bytes(_formal(s, look))
    return _bytes(_brief(s, look, LIGHTSKIN_RGB[code]))
