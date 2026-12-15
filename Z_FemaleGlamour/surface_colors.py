"""Bake fabric colours on the garment side of each geometric cut.

Off-panel samples supply mip gutters only. The game shades exposed skin.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

import couture_materials as cm
import hosiery
import bodice_art
import pattern_cut


# Approval is per independent *edition*, not per character or AC number.
# New editions and variants sharing an early costume are not opted in.
CODES = frozenset("""
010 021 021x 022 022e 022x 022y 023 023q 023y 024 024y 025y 027 027y
037 037y 041
031 031y 033y 034 034y 036y 039y 044y 048y 049 049y 050 050y
052 052y 054 054y 090 090y 091 091y 092 092y 093 093y 097 097y
098 099 099y 100 107 107q 113 114 114y 145 163
""".split())

_BATCH = 65536


def _lower(code, s, look, legs, top):
    """Join under the *curved* V2 waist tape, not at a constant height."""
    x, y = np.abs(s.x), s.y
    rise = cm._step(s.side / (.125 * np.pi / 2) - .555, .85)
    waist = .917 + .002 * s.back
    waist += (.951 - waist) * rise
    lining = cm._textile(s, look.lining, look.lining_fabric)

    cuff = hosiery.LOOK[code].top
    if look.garters and cuff is not None and cuff>.65:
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
    top, bottom, waist = pattern_cut.edges(code,xyz)
    y = xyz[:,1]
    result = np.empty(xyz.shape, np.uint8)
    # Give the two independently cut edges separate mip gutters.
    legs = y < (bottom+waist)*.5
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
        result[upper] = bodice_art.shade(code,xyz[upper],top[upper],bottom[upper])
    join = legs & (y>.690)
    if join.any():
        q = xyz[join]
        s = cm._Surface(q,np.full(q.shape,140,np.uint8))
        base = np.broadcast_to(np.asarray(cm.LIGHTSKIN_RGB[code],'f'),q.shape)
        lower = _lower(code,s,look,result[join].astype('f'),base)
        # Continue the waistband to the actual seam instead of letting a
        # strip of painted skin sit next to native skin at the waist.
        band = waist[join]-q[:,1]
        tape = cm._textile(s,look.lining,look.lining_fabric)
        tape = cm._mix(tape,cm._rgb(look.trim),cm._step(.002-abs(band-.006)))
        result[join] = cm._bytes(cm._mix(lower,tape,cm._step(.014-band)))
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
