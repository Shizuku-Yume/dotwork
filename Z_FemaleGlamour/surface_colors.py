"""Bake one continuous, adult-only bind-space layer. +Y up, +Z front, metres.

The caller supplies only the torso and legs. Never sample the old costume
atlas: its folds, armour and accessories are unrelated to this surface.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

import couture_materials as cm
import hosiery


# Approval is per independent *edition*, not per character or AC number.
# New editions and variants sharing an early costume are not opted in.
CODES = frozenset("""
010 021 021x 022 022e 022x 022y 023 023q 023y 025y 027 027y
031 031y 033y 034 034y 036y 039y 044y 048y 049 049y 050 050y
052 052y 054 054y 090 090y 091 091y 092 092y 093 093y 097 097y
098 099 099y 100 107 107q 113 114 114y 145 163
""".split())

_BATCH = 65536


def _pattern(xyz):
    """Pin the front pattern to physical widths rather than shell depth.

    V2 authors its patterns on a 140 x 110 mm ellipse. Project the centre
    front onto that drafting block: a deeper fold must not bend a 7 mm
    strap sideways. Let the fabric wrap around the actual flanks and back.
    All coordinates are local to one sample, including at UV island edges.
    """
    x, y, z = xyz.T
    a = np.abs(x)
    front = cm._step(z - .030, .050) * cm._step(.123 - a, .034)
    front *= cm._step(y - 1., .120)
    block = .110 * np.sqrt(np.maximum(0., 1. - (a / .140) ** 2))
    pattern = xyz.copy()
    pattern[:, 2] = (1. - front) * z + front * block
    return cm._Surface(pattern, np.full(xyz.shape, 140, np.uint8))


def _upper(s, look, skin):
    # Unite the facing with the outer pattern *before* binding: overlaid
    # circles would leave a second seam through the front of the garment.
    radius = np.hypot(np.abs(s.x) - .074, .78 * (s.y - 1.220))
    facing = np.minimum(.040 - radius, s.z - .025)
    style = look.inner if look.neckline == 'sheer_bodysuit' else look.neckline
    if style in ('underboob','micro_bra','deep_sling'):
        facing = np.maximum(facing, .009 - np.abs(s.y - 1.357))
    if look.neckline == 'sheer_bodysuit':
        facing = np.maximum(facing, .005 - np.abs(s.y - 1.007))
    return cm._bodice(s, look, skin, facing)


def _lower(code, s, look, legs, top):
    """Join under the *curved* V2 waist tape, not at a constant height."""
    x, y = np.abs(s.x), s.y
    rise = cm._step(s.side / (.125 * np.pi / 2) - .555, .85)
    waist = .917 + .002 * s.back
    waist += (.951 - waist) * rise
    lining = cm._textile(s, look.lining, look.lining_fabric)

    cuff = hosiery.LOOK[code].top
    if look.garters and cuff is not None:
        # Full tights have no cuff: a tape would end in mid-air.
        end = cuff - .004
        strap = .004 - np.abs(x - (.068 - .006 * s.back))
        strap = np.minimum(strap, np.minimum(y - end, waist - y))
        legs = cm._bind(s, legs, lining, look.trim, strap)

    # Reuse V2's actual leg arches, tape, pigment and anti-aliasing. The
    # separate skirt will be drawn on its own mesh, never across both legs.
    alpha = cm._step(y - waist, .006)[:, None]
    under = (1. - alpha) * legs + alpha * top
    panel = cm._brief(s, replace(look, garters=False), under, under)

    # Bridge the two arches *after* edge shading: the old inner border
    # must not cast a dark horizontal line across the continuous gusset.
    gusset = np.minimum(.016 - x, np.minimum(y - .769, .885 - y))
    return cm._mix(panel, lining, cm._step(gusset, .004))


def _sample(code, xyz, normal):
    y = xyz[:, 1]
    result = np.empty(xyz.shape, np.uint8)
    legs = y < .966
    if legs.any():
        samples = xyz[legs]
        if hosiery.LOOK[code].strap:
            # Above the cuff, V2's 2 mm one-leg tape is defined by the
            # normal alone but clipped at .895. Hold the last full row
            # on the leg copy until the curved waist covers it.
            np.minimum(samples[:, 1], .894, out=samples[:, 1])
        result[legs] = hosiery.shade(code, samples, normal[legs])
    look = cm._LOOKS[code]
    upper = ~legs
    if upper.any():
        result[upper] = cm._bytes(_upper(_pattern(xyz[upper]), look, cm.LIGHTSKIN_RGB[code]))
    join = legs & (y > .700)
    if join.any():
        s = _pattern(xyz[join])
        top = cm._bodice(s, look, cm.LIGHTSKIN_RGB[code])
        result[join] = cm._bytes(_lower(code, s, look, result[join].astype(np.float32), top))
    return result


def shade(code: str, xyz: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Return N x 3 uint8 albedo; reject unaudited editions before sampling."""
    if code not in CODES:
        raise KeyError(code)
    xyz, normal = np.asarray(xyz), np.asarray(normal)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or normal.shape != xyz.shape:
        raise ValueError('xyz and normal must be matching (N, 3) arrays')
    out = np.empty(xyz.shape, np.uint8)
    for start in range(0, len(xyz), _BATCH):
        tile = slice(start, start + _BATCH)
        p = np.asarray(xyz[tile], np.float32)
        n = np.asarray(normal[tile], np.float32)
        if not np.isfinite(p).all() or not np.isfinite(n).all():
            raise ValueError('non-finite bind-space position or normal')
        out[tile] = _sample(code, p, n)
    return out
