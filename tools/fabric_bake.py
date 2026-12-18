"""Tileable, straight-alpha material swatches for the dotwork BC/NM/MU atlas.

BC is dyed color with straight coverage. NM packs integer slope offsets as
RGB = 128 - du, A = 128 + dv (image u right, v down). MU is (0, sheen, 255, 255).
The swatches contain texture structure, not lighting or view-dependent effects.
"""
from __future__ import annotations

from operator import index

import numpy as np
from PIL import Image


# Blender preview suggestions only; not parameters for the packed shader.
# (roughness, anisotropic, sheen weight)
PREVIEW = {
    "silk": (.43, .37, .22),
    "velvet": (.79, .14, .62),
    "satin": (.38, .52, .20),
    "organza": (.55, .23, .24),
    "chiffon": (.73, .10, .30),
    "lace": (.71, .08, .35),
    "leather": (.61, .06, .08),
    "suede": (.85, .14, .46),
    "knit": (.79, .08, .36),
    "embroidery": (.65, .24, .34),
    "hosiery": (.67, .23, .22),
    "skin": (.69, .02, .04),
    "hair": (.56, .63, .18),
    'brocade': (.54, .28, .19),
    'feather': (.62, .46, .36),
    'fur': (.84, .34, .69),
    'sequin': (.48, .12, .09),
    'patent': (.32, .08, .12),
}


def _smooth(lo, hi, value):
    t = np.clip((value - lo) / (hi - lo), 0, 1)
    return t * t * (3 - 2 * t)


def _fields(name, u, v):
    # All phase coefficients are integer lattice frequencies. A whole UV
    # offset changes neither the feature field nor the wrapped slope.
    def wave(a, b, phase=0):
        return .5 + .5 * np.cos(2 * np.pi * (a*u + b*v) + phase)

    def grain(a, b):
        return (.46*wave(a, b, 1.6) + .32*wave(a + 7, -b - 3, .8)
                + .22*wave(a - 4, b + 5, 2.3))

    # Return relief, diffuse variation around the dye, coverage, local sheen.
    if name == "silk":
        warp = wave(32, 0, wave(3, 4) * .55)
        ribs = .72*warp + .28*wave(0, 19)
        slub = wave(6, 2) * wave(3, -4)
        return 1.05*ribs, .94 + .12*ribs - .09*slub, 1, 10 + 19*warp**2
    if name == "velvet":
        nap = grain(25, 9) * (.56 + .44*wave(5, 0))
        nap_lanes = wave(9, 1, wave(2, -3))
        return .73*nap, .72 + .24*nap + .20*nap_lanes, 1, 3 + 8*nap
    if name == "satin":
        # Long flat floats separated by diagonal, narrow binding points.
        binding = wave(15, 8)**9
        floats = wave(7, 4, .4) * (.60 + .40*wave(0, 13))
        return .48*floats - .47*binding, .96 + .12*floats - .19*binding, 1, 12 + 24*floats
    if name == "organza":
        # Fine shot threads: large, high-contrast squares read as wire mesh
        # after the translucent faces of a lined panel are composited.
        warp = wave(47, 1, .6*wave(3, 2))**6
        weft = wave(1, 41, .7*wave(2, 3))**6
        thread = .62*warp + .38*weft
        glint = wave(4, 3, wave(5, -2))
        return .74*thread, .94+.13*thread+.045*glint, .24+.17*thread+.08*glint, 5+13*thread
    if name == "chiffon":
        crepe = .58*grain(21, 12) + .42*wave(13, -7, wave(5, 6)*1.1)
        gauze = wave(5, -3) * wave(7, 5)
        return .59*crepe, .87 + .17*crepe + .09*gauze, .37 + .22*crepe + .10*gauze, 3 + 11*crepe
    if name in ("lace", "embroidery"):
        x, y = (5*u % 1) - .5, (3*v % 1) - .5
        radius = np.hypot(x, y)
        angle = np.arctan2(y, x)
        rim = .22 + .063*np.cos(5*angle)
        petals = (1 - _smooth(.012, .037, np.abs(radius - rim)))
        eye = 1 - _smooth(.034, .069, radius)
        vines = np.maximum(wave(10, 6)**21, wave(10, -6)**21)
        if name == "lace":
            thread = np.maximum(np.maximum(petals, eye), .85*vines)
            return .95*thread, .91 + .16*petals - .14*vines*(1-petals), thread, 5 + 19*petals
        stitch = wave(35, 9, .5)**4
        raised = np.maximum(petals*(.62 + .38*stitch), eye)
        return 1.50*raised + .23*grain(18, 9), .83 + .29*raised - .06*vines, 1, 5 + 24*raised*stitch
    if name == "leather":
        pebbles = _smooth(.22, .78, grain(20, 13))
        pores = _smooth(.61, .87, grain(31, 16)) * (1-pebbles)
        return 1.22*pebbles - .42*pores, .83 + .20*pebbles - .12*pores + .08*wave(4, -3), 1, 6 + 14*pebbles
    if name == "suede":
        fuzz = grain(29, 8)
        brushed = wave(8, 3, 1.6*wave(3, 5))
        return .63*fuzz, .74 + .19*fuzz + .22*brushed, 1, 2 + 7*fuzz
    if name == "knit":
        x, y = np.abs((12*u % 1) - .5), (8*v % 1)
        strands = np.exp(-((x - (.093 + .20*y))/.071)**2) * np.sin(np.pi*y)**1.5
        rib = wave(12, 0)
        return 1.9*strands + .45*rib, .77 + .30*strands + .08*rib, 1, 4 + 14*strands
    if name == "hosiery":
        loop = np.maximum(wave(17, 8)**7, wave(17, -8)**7)
        wale = wave(17, 0)
        return .64*loop, .91 + .11*loop - .06*wale, .25 + .47*loop, 3 + 14*loop
    if name == "skin":
        pore = _smooth(.66, .91, grain(35, 26))
        mottling = grain(5, 3)
        return -.65*pore, .95 + .11*mottling - .09*pore, 1, 5 + 7*mottling - 3*pore
    if name == 'brocade':
        damask = wave(4, 6, 1.1*wave(7, -3))*wave(4, -6)
        yarn = _smooth(.38, .65, damask)
        return yarn+.4*wave(32, 1), .87+.27*yarn, 1, 6+29*yarn
    if name == 'feather':
        shaft = wave(3, 0)**43
        barbs = wave(0, 35, 18*np.abs(u*3 % 1-.5))
        return .8*shaft+.55*barbs, .87+.17*barbs+.10*shaft, 1, 6+13*barbs+7*shaft
    if name == 'fur':
        pile = wave(47, 3, 4*wave(3, 5))*grain(36, 2)
        return 1.3*pile, .82+.33*pile, 1, 3+5*pile
    if name == 'sequin':
        fleck = _smooth(.83, .98, grain(16, 11))
        weave = wave(30, 7)
        return .35*weave+fleck, .84+.12*weave+.28*fleck, 1, 5+34*fleck
    if name == 'patent':
        crease = wave(6, 2, wave(12, -3))**9
        return .85*crease+.20*wave(19, 12), 1-.14*crease, 1, 36-15*crease
    # Opaque longitudinal fiber swatch, with no character geometry or lighting.
    fiber = .64*wave(38, 0, .8*wave(2, 3)) + .36*wave(27, 1, 1.2*wave(3, -4))
    lock = wave(8, 1, wave(2, 2))
    return .85*fiber + .33*lock + .27*wave(7, 6), .73 + .22*fiber + .20*lock, 1, 7 + 23*fiber*lock


def _byte(value):
    return np.rint(np.clip(value, 0, 255)).astype(np.uint8)


def _slopes(relief, coverage):
    h, w = relief.shape
    # Centered wrapped derivative, scaled to a fixed UV footprint, so the
    # slopes do not grow merely because the same tile is baked larger.
    du = (np.roll(relief, -1, axis=1) - np.roll(relief, 1, axis=1)) * (w / 512)
    dv = (np.roll(relief, -1, axis=0) - np.roll(relief, 1, axis=0)) * (h / 512)
    # Open holes have no normal relief; near a thread use its actual coverage.
    return np.clip(44*du*coverage, -40, 40), np.clip(44*dv*coverage, -40, 40)


def bake(name, size=(1024, 512), *, dye=(50, 80, 125), seed=0):
    """Return {'BC', 'NM', 'MU'} as same-sized PIL RGBA images (width, height).

    Seed changes the seamless phase, not the material or dye. Keep tile edges
    periodic when adding atlas gutters; downsample BC as straight-alpha RGBA.
    For NM resizing, filter packed grayscale and alpha independently (both
    are data, not transparency). Skin and hair are neutral flat swatches.
    """
    if name not in PREVIEW:
        raise ValueError(f"unknown fabric {name!r}")
    w, h = map(index, size)
    if min(w, h) < 1:
        raise ValueError("size must contain positive dimensions")
    color = np.asarray(dye, dtype=np.float32)
    if color.shape != (3,) or not np.all(np.isfinite(color) & (color >= 0) & (color <= 255)):
        raise ValueError("dye must contain three finite values in [0, 255]")
    ox, oy = np.random.default_rng(seed).random(2, dtype=np.float32)
    u = (np.arange(w, dtype=np.float32)[None, :] + .5) / w + ox
    v = (np.arange(h, dtype=np.float32)[:, None] + .5) / h + oy
    relief, diffuse, coverage, sheen = _fields(name, u, v)
    coverage = np.broadcast_to(np.asarray(coverage, dtype=np.float32), (h, w))
    bc = np.empty((h, w, 4), np.uint8)
    # Fill hidden RGB with dye, not black. Alpha is never multiplied into RGB.
    bc[..., :3] = _byte(color * (1 + (diffuse - 1)*_smooth(0, .20, coverage))[..., None])
    bc[..., 3] = _byte(255*coverage)
    du, dv = _slopes(relief, coverage)
    nm = np.empty_like(bc)
    nm[..., :3] = _byte(128 - du)[..., None]
    nm[..., 3] = _byte(128 + dv)
    mu = np.empty_like(bc)
    mu[..., 0] = 0
    mu[..., 1] = _byte(sheen * coverage)
    mu[..., 2:] = 255
    return {key: Image.fromarray(array) for key, array in zip(("BC", "NM", "MU"), (bc, nm, mu))}
