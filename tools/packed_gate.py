#!/usr/bin/env python3
"""Validate live draws, skin-space bounds, shadows and packed texture layout.

The generator pads unused index slots with zero triangles. CD manifold and
leg-coverage checks belong to check_surface, not the accessory gate.
"""
from __future__ import annotations

import math
import struct

import numpy as np
from morph import inv_bind_palettes

EXPECTED_LODS = 5
WEIGHT_ATOL = 5e-3                # one UNORM8 step, same bar as the renderer
MIN_NORMAL_LEN = 0.5              # packed snorm10 normals decode to unit vectors
UV_LIMIT = 64.0                   # f16 sanity bound; authored UVs stay near [0, 1]
BOUND_ATOL = 1e-3                 # stored bounds match the recompute bit-close
DEGEN_CROSS = 0.5 / 10_000 ** 2   # same 0.1 mm-grid floor as check_surface


def _fail(key, scope, reason):
    raise ValueError(f'{key} {scope}: {reason}')


def _read_geom(key, li, shape, raw, g):
    ld = shape['lods'][li]
    if ld['idx_cnt'] % 3:
        _fail(key, f'LOD{li} {shape["name"]}',
              f"index count {ld['idx_cnt']} is not a triangle list")
    try:
        return g.read_lod_geom(raw, shape, li)
    except (struct.error, IndexError, ValueError, KeyError, OverflowError) as exc:
        raise ValueError(f"{key} LOD{li} {shape['name']}: cannot read geometry: {exc}") from exc


def _check_draw(key, li, shape, geom, m2b, n_bones):
    """Validate one draw; returns (live triangle rows, live vertex count)."""
    scope = f'LOD{li} {shape["name"]}'
    p, n, uv, f, idx, w = geom
    live = f[np.any(f != 0, axis=1)]  # all-zero rows are packer padding, not draws
    if not len(live):
        return live, 0
    nv = len(p)
    bad = (live < 0) | (live >= nv)
    if bad.any():
        t, c = np.argwhere(bad)[0]
        _fail(key, scope, f'triangle {t} index {int(live[t, c])} outside vertex window 0..{nv - 1}')
    used = np.unique(live)
    vp, vn, vuv, vw, vi = (a[used] for a in (p, n, uv, w, idx))
    if not np.isfinite(vp).all():
        _fail(key, scope, 'non-finite vertex position')
    tri_p = p[live]
    cross = np.cross(tri_p[:, 1] - tri_p[:, 0], tri_p[:, 2] - tri_p[:, 0])
    flat = np.flatnonzero(np.abs(cross).max(axis=1) < DEGEN_CROSS)
    if len(flat):
        _fail(key, scope, f'degenerate triangle {int(flat[0])} at {tri_p[flat[0], 0].tolist()}')
    if not np.isfinite(vn).all() or (np.linalg.norm(vn, axis=1) < MIN_NORMAL_LEN).any():
        _fail(key, scope, 'zero or non-finite vertex normal')
    if not np.isfinite(vuv).all() or (np.abs(vuv) > UV_LIMIT).any():
        _fail(key, scope, 'vertex UV non-finite or out of range')
    if not np.isfinite(vw).all() or (vw < 0).any():
        _fail(key, scope, 'negative or non-finite skin weight')
    pos = vw > 0
    over = vi[pos] >= len(m2b)
    if over.any():
        _fail(key, scope, f'palette index {int(vi[pos][over][0])} outside palette 0..{len(m2b) - 1}')
    if (m2b[vi[pos]] >= n_bones).any():
        _fail(key, scope, 'palette entry resolves outside the skeleton')
    if not np.allclose(vw.sum(axis=1), 1.0, atol=WEIGHT_ATOL):
        _fail(key, scope, 'skin weights not normalized to 1')
    return live, len(used)


def _check_bounds(key, li, shape, raw, live, geom, invs, g):
    if not len(live):
        return
    scope = f'LOD{li} {shape["name"]}'
    box_ptr = shape['box_ptr']
    if not box_ptr or not shape['rad_ptr']:
        _fail(key, scope, 'missing bounding box or radius')
    ld = shape['lods'][li]
    n_boxes = ld['sub_cnt'] + 1  # per-submesh boxes, then the whole-LOD box
    base = box_ptr + sum(shape['lods'][k]['sub_cnt'] + 1 for k in range(li)) * 24
    try:
        vals = struct.unpack_from(f'<{n_boxes * 6}f', raw, base)
        rad = struct.unpack_from('<f', raw, shape['rad_ptr'] + 4 * li)[0]
    except struct.error as exc:
        _fail(key, scope, f'bounds record outside file: {exc}')
    boxes = np.asarray(vals, np.float64).reshape(n_boxes, 2, 3)
    if not np.isfinite(boxes).all() or (boxes[:, 1] < -1e-6).any():
        _fail(key, scope, 'non-finite bounds box or negative extent')
    if not np.isfinite(rad) or rad < 0:
        _fail(key, scope, f'invalid bounding radius {rad}')
    try:
        ctr, ext, radius = g.compute_smooth_bounds(geom[0],live,geom[4],geom[5],invs)
    except KeyError as exc:
        _fail(key, scope, f'no inverse bind for slot {exc}')
    if not np.isfinite(radius):
        _fail(key, scope, 'non-finite inverse bind')
    ctr_err = float(np.abs(boxes[-1, 0] - ctr).max())
    ext_err = float(np.abs(boxes[-1, 1] - ext).max())
    if ctr_err > BOUND_ATOL or ext_err > BOUND_ATOL:
        _fail(key, scope, f'stored bounds box off by {max(ctr_err, ext_err):.4f} m')
    if abs(rad - radius) > BOUND_ATOL:
        _fail(key, scope, f'stored bounding radius off by {abs(rad - radius):.4f} m')


def _swizzled_span(w, h, bw, bh, bh_log2):
    """Block-linear (Switch 2) byte span of one mip, matching deswizzle_sw2."""
    nbx = (w + bw - 1) // bw
    nby = (h + bh - 1) // bh
    gobs_per_row = (nbx * 16 + 63) // 64
    rows = (nby + (8 << bh_log2) - 1) // (8 << bh_log2)
    return rows * gobs_per_row * (1 << bh_log2) * 512


def _check_textures(key, kind, raw, g):
    start = raw.find(b'BNTX')
    if start < 0:
        _fail(key, 'BNTX', 'no texture dictionary')
    try:
        brtis = g.bntx_find_brtis(raw, start)
    except (struct.error, IndexError, ValueError, AssertionError, OverflowError) as exc:
        _fail(key, 'BNTX', f'unreadable texture dictionary: {exc}')
    required = {f'{key}_BC'} | ({f'{key}_NM', f'{key}_MU'} if kind == 'AC' else set())
    missing = sorted(required - brtis.keys())
    if missing:
        _fail(key, 'BNTX', f'missing textures {missing}')
    out = {}
    for name, inf in sorted(brtis.items()):
        hi, lo = inf['fmt'] >> 8, inf['fmt'] & 0xFF
        if hi == 0x20:
            bw = bh = 4  # BC7
        elif hi in g.ASTC_BLOCKS:
            bw, bh = g.ASTC_BLOCKS[hi]
        else:
            _fail(key, f'BNTX {name}', f'unknown block format 0x{inf["fmt"]:04x}')
        suffix = name.rsplit('_', 1)[-1]
        if (suffix == 'BC') != (lo == 6) and suffix in ('BC', 'NM', 'MU'):
            _fail(key, f'BNTX {name}', f'sRGB flag 0x{lo:02x} inconsistent with _{suffix}')
        w, h, mips = inf['w'], inf['h'], inf['mips']
        if w < 1 or h < 1 or (w & (w - 1)) or (h & (h - 1)):
            _fail(key, f'BNTX {name}', f'non power-of-two size {w}x{h}')
        if not 1 <= mips <= int(math.log2(max(w, h))) + 1:
            _fail(key, f'BNTX {name}', f'impossible mip count {mips} for {w}x{h}')
        offs = inf['mip_offs']
        if len(offs) != mips or offs[0] < 0 or offs[0] + inf['img_sz'] > len(raw):
            _fail(key, f'BNTX {name}', 'image data outside the file')
        prev = -1
        for m in range(mips):
            end = offs[m + 1] if m + 1 < mips else offs[0] + inf['img_sz']
            mw, mh = max(1, w >> m), max(1, h >> m)
            bhl = g.mip_block_height_log2(mh, bh, inf['bh_log2'])
            want = _swizzled_span(mw, mh, bw, bh, bhl)
            if offs[m] <= prev or end - offs[m] != want:
                _fail(key, f'BNTX {name}',
                      f'mip {m} slot {end - offs[m]} != swizzled {want} for {mw}x{mh}')
            prev = offs[m]
        out[name] = {'w': w, 'h': h, 'mips': mips, 'fmt': f'0x{inf["fmt"]:04x}'}
    return out


def check_asset(key, raw, g):
    """Gate one packed BFRES; return a JSON-serializable summary dict.

    ``key`` is the asset id ('AC_850', 'CD_041', ...), ``raw`` the decompressed
    bfres bytes, ``g`` the make_female_glamour module. Raises ValueError on the
    first defect found.
    """
    kind = key.partition('_')[0]
    try:
        bones, m2b, shapes = g.parse_bfres_all_lods(raw)
        invs = inv_bind_palettes(raw)
    except (struct.error, IndexError, ValueError, KeyError, OverflowError) as exc:
        raise ValueError(f'{key} asset: cannot parse BFRES: {exc}') from exc
    visible = [s for s in shapes if 'shadow' not in s['name'].casefold()]
    shadows = [s for s in shapes if 'shadow' in s['name'].casefold()]
    if not visible:
        raise ValueError(f'{key} asset: no visible shapes')
    if not shadows:
        raise ValueError(f'{key} asset: no ShadowModel shape')
    levels = max(len(s['lods']) for s in visible)
    if levels < EXPECTED_LODS:
        raise ValueError(f'{key} asset: {levels} visible LOD levels, expected {EXPECTED_LODS}')
    m2b = np.asarray(m2b)

    lods = []
    for li in range(levels):
        tris = verts = draws = 0
        for shape in visible:
            if li >= len(shape['lods']):
                continue
            geom = _read_geom(key, li, shape, raw, g)
            live, nverts = _check_draw(key, li, shape, geom, m2b, len(bones))
            _check_bounds(key, li, shape, raw, live, geom, invs, g)
            tris += len(live)
            verts += nverts
            draws += bool(len(live))
        if li < EXPECTED_LODS and not tris:
            raise ValueError(f'{key} LOD{li}: no live triangles in any visible draw')
        lods.append({'level': li, 'tris': tris, 'verts': verts, 'draws': draws})

    sh_tris = sh_verts = 0
    for shape in shadows:
        for li in range(len(shape['lods'])):
            geom = _read_geom(key, li, shape, raw, g)
            live, nverts = _check_draw(key, li, shape, geom, m2b, len(bones))
            _check_bounds(key, li, shape, raw, live, geom, invs, g)
            sh_tris += len(live)
            sh_verts += nverts
    if not sh_tris:
        raise ValueError(f'{key} asset: ShadowModel draws are all empty')

    textures = _check_textures(key, kind, raw, g)
    return {
        'key': key,
        'kind': kind,
        'visible_shapes': len(visible),
        'shadow_shapes': len(shadows),
        'lods': lods,
        'shadow': {'tris': sh_tris, 'verts': sh_verts},
        'textures': textures,
    }
