"""Bake the colour and stitch height of both cut panels in bind space."""
from __future__ import annotations

import numpy as np

import bodice_art
import couture_materials as cm
from couture_materials import _bell, _step
import hosiery
import pattern_cut
import underlayers

# Approval is per independent edition, never inferred from a numeric prefix.
CODES = frozenset("""
010 021 021x 022 022e 022x 022y 023 023q 023y 024 024y 025y 027 027y
037 037y 041
031 031y 033y 034 034y 036y 039y 044y 048y 049 049y 050 050y
052 052y 054 054y 090 090y 091 091y 092 092y 093 093y 097 097y
098 099 099y 100 107 107q 113 114 114y 145 163
""".split())
_BATCH = 65536


def _upper(code, p, top, bottom):
    rgb = bodice_art.shade(code,p,top,bottom).astype('f')
    x,y,z = p.T
    arc = .125*np.arctan2(abs(x)*(11/14),z)
    side = np.minimum(arc,np.pi*.125-arc)
    d = np.minimum(top-y,y-bottom)
    t = np.clip((y-bottom)/(top-bottom),0,1)
    edge = _bell(d-.003,.002)+.58*_bell(d-.009,.0017)
    # The corsetry ribs follow the curved pieces instead of vertical UVs.
    dart = side-(.109-.020*_bell(t-.32,.29)+.016*t*t)
    rib = _bell(dart,.0026)
    inset = _step(d-.012,.005)
    rgb *= (1 + inset*(.13*rib-.24*_bell(dart-.004,.003)))[:,None]
    height = .45*edge + inset*(.56*rib+.25*_bell(dart+.004,.002))
    # Only the light thread of the drawn ornament is raised, not the broad
    # shadow or the colour boundary between two lengths of satin.
    embroidery = _step(rgb.max(1)-128.,100.)
    height += .43*embroidery*inset
    if code=='041':
        # The folded bow has volume inside its lobes, not only a bright rim.
        height += .85*_step(rgb[:,0]-rgb[:,2]-38,35)*_bell(arc,.075)*inset
    return rgb,height


def _sample(code, xyz, normal, relief):
    top,bottom,waist = pattern_cut.edges(code,xyz)
    y = xyz[:,1]
    result = np.empty(xyz.shape,np.uint8)
    legs = y < (bottom+waist)*.5
    if legs.any():
        samples = xyz[legs]
        if hosiery.LOOK[code].strap:
            # Continue the last tape row to the actual waist on the leg chart.
            np.minimum(samples[:,1],.894,out=samples[:,1])
        result[legs] = hosiery.shade(code,samples,normal[legs])
    upper = ~legs
    if upper.any():
        rgb,h = _upper(code,xyz[upper],top[upper],bottom[upper])
        result[upper] = cm._bytes(rgb)
        if relief is not None:
            relief[upper] = h
    join = legs & (y>.690)
    if join.any():
        q = xyz[join]
        s = cm._Surface(q,np.full(q.shape,140,np.uint8))
        rgb,h = underlayers.lower(code,s,result[join].astype('f'),waist[join])
        result[join] = cm._bytes(rgb)
        if relief is not None:
            relief[join] = h
    return result


def shade(code: str, xyz: np.ndarray, normal: np.ndarray, *, relief=None) -> np.ndarray:
    """Return N x 3 uint8 albedo and optionally write millimetre heights."""
    if code not in CODES:
        raise KeyError(code)
    xyz, normal = np.asarray(xyz), np.asarray(normal)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or normal.shape != xyz.shape:
        raise ValueError('xyz and normal must be matching (N, 3) arrays')
    out = np.empty(xyz.shape, np.uint8)
    if relief is not None:
        relief.fill(0)
    for start in range(0,len(xyz),_BATCH):
        tile = slice(start,start+_BATCH)
        p = np.asarray(xyz[tile],np.float32)
        n = np.asarray(normal[tile],np.float32)
        if not np.isfinite(p).all() or not np.isfinite(n).all():
            raise ValueError('non-finite bind-space position or normal')
        out[tile] = _sample(code,p,n,None if relief is None else relief[tile])
    return out
