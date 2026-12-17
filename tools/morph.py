#!/usr/bin/env python3
"""In-place spatial-falloff sculpts on FRES (Switch) character meshes.

A sculpt is a compact smooth bump: ``P' = P + w(P) * offset`` with
``w = (1 - (d/r)^2)^power`` for ``d < r`` and 0 elsewhere. Because ``w`` is a
pure function of bind-space position, coincident vertices (UV/material seam
twins) receive bit-identical displacements and seams stay welded.

Only the GPU vertex-pool bytes for ``_p0``/``_n0``/``_t0`` and the FSHP
bounding boxes/radii that embed positions are rewritten; every vertex keeps
its stride, slot and draw order. FSKL rest skeleton, bone palettes, skin
weights (``_i0``/``_w0``), UVs, vertex colour, index buffers, materials,
textures and any other payload (HD_041 carries no morph-target section; its
expression rig is the FSKL face bones, which we never touch) survive
byte-for-byte. The proof below diffs the whole file and shows every changed
byte lies inside the declared dirty spans.

Validated formats (CD_041 body + HD_041 head from the local dump):
  stride 48  _w0 float4 (0x1905) + _i0 U8x4      Body/Dress/Gradation/Face
  stride 40  _w0 unorm16x4 (0x1501) + _i0 U8x4  Eyelash/SelfShadow
  stride 40  _w0 float2 (0x1705) + _i0 U8x2     ShadowModel (skinned)
  stride 32  _i0 U8x1 only (rigid palette)      Eye/Mucous (AABB bounds)

Skinned bounds reuse ``g.compute_smooth_bounds`` (reproduces every stock
box/radius bit-exactly on both files). Rigid shapes have no usable
inverse-bind palette (NaN/zero rows), so their bounds are the plain AABB of
indexed vertices — which is exactly what stock stores.

Unsupported / limitations:
  * ``_p0`` must be float3 (0x1805), ``_n0``/``_t0`` snorm10_2 (0xe02), all
    in vertex buffer 0; anything else raises UnsupportedFormat — no decoder
    for other layouts or containers.
  * Positions only: edits needing new topology, new bones or weight changes
    are out of scope (weights/UVs/colours are never rewritten).
  * centre/offset live in each shape's own vertex space: model bind space
    for skinned shapes, rigid-bone local space for rigid ones (Eye/Mucous).
  * Sculpting one shape does not propagate to siblings covering the same
    region (e.g. ShadowModel keeps the old silhouette unless also listed).
"""
from __future__ import annotations

import struct
import sys
import tempfile
from pathlib import Path

from compression import zstd
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Z_FemaleGlamour'))
import make_female_glamour as g

WELD = 1e5          # position weld grid: 10 micrometres in these metre models
F_P3 = 0x1805       # float32x3 attribute encoding used for _p0
F_N10 = 0x0E02      # snorm10_10_10_2 used for _n0/_t0


class UnsupportedFormat(ValueError):
    pass


def inv_bind_palettes(buf) -> dict[int, np.ndarray]:
    """Only smooth-skin slots own inverse-bind rows; rigid points are local."""
    fmdl = struct.unpack_from('<Q', buf, 0x28)[0]
    fskl = struct.unpack_from('<Q', buf, fmdl + 0x18)[0]
    inv_arr = struct.unpack_from('<Q', buf, fskl + 0x20)[0]
    sc, = struct.unpack_from('<H', buf, fskl + 0x3a)
    out = {}
    for pi in range(sc):
        M = np.eye(4, dtype=np.float32)
        M[:3] = np.frombuffer(buf, np.float32, 12, inv_arr + pi * 48).reshape(3, 4)
        out[pi] = M
    return out


def radial_falloff(P: np.ndarray, center, radius: float, power: float = 2.0) -> np.ndarray:
    """Compact C1 bump ``(1 - (d/r)^2)^power``; 0 at/outside ``radius``."""
    if not radius > 0:
        raise ValueError('radius must be positive')
    d = np.linalg.norm(P - np.asarray(center, np.float32), axis=1) / float(radius)
    return np.clip(1.0 - d * d, 0.0, None) ** power


def _bend_frame(buf, sh, ld, points, weights, center, radius, power, offset):
    # Preserve the artist's facial shading. For J = I + offset ⊗ grad(w),
    # transport tangents by J, normals by its inverse transpose.
    live = weights > 0
    delta = points[live] - np.asarray(center,'f')
    grad = (-2*power/radius**2) * weights[live,None]**((power-1)/power) * delta
    det = 1 + grad @ offset
    if np.any(det <= 0):
        raise ValueError('Sculpt folds the surface; reduce displacement or widen the brush')
    for name in ('_n0','_t0'):
        if name not in sh['vb']['attrs']:
            continue
        column = _column(buf,sh,name,ld['first_v'],len(points),(1,),'<u4')[:,0]
        v, sign = g.unpack_snorm10(column[live])
        if name == '_n0':
            v -= grad * ((v @ offset)/det)[:,None]
        else:
            v += offset * np.einsum('ij,ij->i',v,grad)[:,None]
        v /= np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-8)
        column[live] = g.wardrobe._frame(v,sign.astype('u4'))


def _check_layout(sh: dict) -> dict:
    attrs = sh['vb']['attrs']
    if '_p0' not in attrs or attrs['_p0'][0] != F_P3 or attrs['_p0'][2] != 0:
        raise UnsupportedFormat(f"{sh['name']}: _p0 not float3 in buffer 0")
    for a in ('_n0', '_t0'):
        if a in attrs and (attrs[a][0] != F_N10 or attrs[a][2] != 0):
            raise UnsupportedFormat(f"{sh['name']}: {a} not snorm10_2 in buffer 0")
    return attrs


def _column(buf, sh: dict, attr: str, first: int, count: int, shape, fmt):
    """Writable strided view of one attribute column inside the vertex pool."""
    vb = sh['vb']
    off = vb['file_off'] + first * vb['stride'] + vb['attrs'][attr][1]
    return np.ndarray((count,) + shape, fmt, buf, off, (vb['stride'], np.dtype(fmt).itemsize))


def _valid_tris(I_tri: np.ndarray) -> np.ndarray:
    ok = (I_tri[:, 0] != I_tri[:, 1]) & (I_tri[:, 1] != I_tri[:, 2]) & (I_tri[:, 0] != I_tri[:, 2])
    return I_tri[ok]


def sculpt_shape(buf, sh: dict, inv_binds, center, radius: float, offset, *,
                 power: float = 2.0, shading: bool = True) -> dict:
    """Displace every LOD of ``sh`` by the radial field and refresh bounds.

    ``buf`` must be a writable buffer holding a decompressed FRES image.
    Returns ``{lod: moved_vertex_count}``.
    """
    attrs = _check_layout(sh)
    off_v = np.asarray(offset, np.float32)
    rigid = '_w0' not in attrs
    stats = {}
    box = sh['box_ptr']
    for li, ld in enumerate(sh['lods']):
        base = box
        box += 24*(ld['sub_cnt']+1)
        P, _, _, I_tri, I_b, W_b = g.read_lod_geom(buf, sh, li)
        w = radial_falloff(P, center, radius, power)
        stats[li] = int((w > 0).sum())
        if not w.any():
            continue
        P2 = P + w[:, None] * off_v
        if shading:
            _bend_frame(buf,sh,ld,P,w,center,radius,power,off_v)
        live = w > 0
        _column(buf, sh, '_p0', ld['first_v'], len(P2), (3,), '<f4')[live] = P2[live]
        # Bounds for this LOD from the NEW geometry.
        if rigid:
            q = P2[np.unique(_valid_tris(I_tri).ravel())]
            ctr, ext = 0.5 * (q.min(0) + q.max(0)), 0.5 * (q.max(0) - q.min(0))
            rad = float(np.linalg.norm(q - ctr, axis=1).max())
        else:
            ctr, ext, rad = g.compute_smooth_bounds(P2, I_tri, I_b, W_b, inv_binds)
        for k in range(ld['sub_cnt'] + 1):
            struct.pack_into('<ffffff', buf, base + 24 * k, *ctr, *ext)
        struct.pack_into('<f', buf, sh['rad_ptr'] + 4 * li, rad)
    return stats


def sculpt_bfres(raw: bytes, edits: list[dict]) -> bytearray:
    """Apply ``[{shape, center, radius, offset, ...}]`` to a decompressed FRES."""
    buf = bytearray(raw)
    inv = inv_bind_palettes(buf)
    _, _, shapes = g.parse_bfres_all_lods(buf)
    by_name = {s['name']: s for s in shapes}
    for e in edits:
        sh = by_name.get(e['shape'])
        if sh is None:
            raise KeyError(f"no shape {e['shape']!r}; have {sorted(by_name)}")
        stats = sculpt_shape(buf, sh, inv, e['center'], e['radius'], e['offset'],
                             power=e.get('power', 2.0), shading=e.get('shading', True))
        print(f"    {e['shape']}: moved {stats}")
    return buf


# ---------------------------------------------------------------------------
# Proof on real files: sculpt, repack to scratch, reread, verify invariants.
# ---------------------------------------------------------------------------

def _spans(sh) -> list[tuple[int, int]]:
    """Byte spans sculpt_shape is allowed to dirty (attr lanes + box + radii)."""
    attrs = _check_layout(sh)
    vb, spans = sh['vb'], []
    for ld in sh['lods']:
        row = vb['file_off'] + ld['first_v'] * vb['stride']
        end = vb['file_off'] + ld['end_v'] * vb['stride']
        spans.append((row,end))
    spans.append((sh['box_ptr'], sh['box_ptr'] + sum(l['sub_cnt'] + 1 for l in sh['lods']) * 24))
    spans.append((sh['rad_ptr'], sh['rad_ptr'] + len(sh['lods']) * 4))
    return spans


def _rows(buf, sh, ld) -> np.ndarray:
    vb = sh['vb']
    start = vb['file_off'] + ld['first_v'] * vb['stride']
    nv = ld['end_v'] - ld['first_v']
    return np.frombuffer(buf, np.uint8, nv * vb['stride'], start).reshape(nv, vb['stride'])


def _prove(tag: str, path: Path, edits: list[dict], scratch: Path):
    raw = zstd.decompress(path.read_bytes())
    new = bytes(sculpt_bfres(raw, edits))
    out = scratch / f'{tag}.sculpted.bfres.zst'
    out.write_bytes(zstd.compress(new))

    _, _, shapes = g.parse_bfres_all_lods(raw)
    by_name = {s['name']: s for s in shapes}
    dirty = [sp for e in edits for sp in _spans(by_name[e['shape']])]
    changed = np.nonzero(np.frombuffer(raw, np.uint8) != np.frombuffer(new, np.uint8))[0]
    outside = [o for o in changed if not any(lo <= o < hi for lo, hi in dirty)]
    assert not outside, f'{tag}: {len(outside)} bytes outside dirty spans, e.g. {outside[:8]}'

    re = zstd.decompress(out.read_bytes())          # reread the repacked file
    assert re == new
    inv = inv_bind_palettes(re)
    for e in edits:
        sh = by_name[e['shape']]
        attrs = sh['vb']['attrs']
        off_v = np.asarray(e['offset'], np.float32)
        keep = np.ones(sh['vb']['stride'], bool)    # lanes that must stay identical
        for a, wdt in (('_p0', 12), ('_n0', 4), ('_t0', 4)):
            if a in attrs:
                keep[attrs[a][1]:attrs[a][1] + wdt] = False
        n_moved = 0
        for li, ld in enumerate(sh['lods']):
            P0, N0, _, _, _, _ = g.read_lod_geom(raw, sh, li)
            P1, N1, _, I1, Ib1, Wb1 = g.read_lod_geom(re, sh, li)
            w = radial_falloff(P0, e['center'], e['radius'], e.get('power', 2.0))
            n_moved += int((w > 0).sum())
            # displacement field reproduced exactly; verts outside radius byte-identical
            assert np.array_equal(P1[w == 0], P0[w == 0]), f'{tag} lod{li} outside-radius moved'
            assert np.array_equal(P1, P0 + w[:, None] * off_v), f'{tag} lod{li} delta mismatch'
            # every untouched byte lane identical -> weights/uv/colour preserved
            r0, r1 = _rows(raw, sh, ld), _rows(re, sh, ld)
            assert np.array_equal(r0[w == 0],r1[w == 0]), f'{tag} lod{li} untouched shading changed'
            assert np.array_equal(r0[:, keep], r1[:, keep]), f'{tag} lod{li} attribute lane changed'
            # seam weld count unchanged: no split, no unexpected merge
            w0 = len(np.unique(np.round(P0 * WELD).astype(np.int64), axis=0))
            w1 = len(np.unique(np.round(P1 * WELD).astype(np.int64), axis=0))
            assert w0 == w1, f'{tag} lod{li} weld groups {w0} -> {w1}'
            # normals finite unit vectors
            assert np.isfinite(N1).all() and abs(np.linalg.norm(N1, axis=1) - 1).max() < 0.05
            # stored bounds == recomputed on the repacked geometry
            if '_w0' in attrs:
                c, x, r = g.compute_smooth_bounds(P1, I1, Ib1, Wb1, inv)
            else:
                q = P1[np.unique(_valid_tris(I1).ravel())]
                c, x = 0.5 * (q.min(0) + q.max(0)), 0.5 * (q.max(0) - q.min(0))
                r = float(np.linalg.norm(q - c, axis=1).max())
            box = sh['box_ptr'] + sum(d['sub_cnt']+1 for d in sh['lods'][:li])*24
            got = np.frombuffer(re, np.float32, 6, box)
            assert np.allclose(got[:3], c, atol=1e-6) and np.allclose(got[3:], x, atol=1e-6), \
                f'{tag} lod{li} box'
            assert abs(struct.unpack_from('<f', re, sh['rad_ptr'] + 4 * li)[0] - r) < 1e-5
        print(f'  {tag} {e["shape"]}: {n_moved} verts moved, all checks pass')
    print(f'  {tag}: repack+reread OK ({out}), changed bytes all inside dirty spans')


def main() -> int:
    scratch = Path(tempfile.mkdtemp(prefix='morph-proof-'))
    print('scratch:', scratch)
    # Body: small outward bump on the right upper-arm/hand region (bind space).
    _prove('CD_041', g.BASE_ROMFS / 'Character/CD/041/CD_041.bfres.zst',
           [dict(shape='CD_041_Body__Mat_Body',
                 center=(0.2332, 1.2612, -0.0168), radius=0.03,
                 offset=(0.006, 0.0, 0.0))], scratch)
    # Head: tiny chin push on the skinned face + same-space self-shadow,
    # plus a rigid-space nudge on Mucous to exercise the AABB path.
    _prove('HD_041', g.BASE_ROMFS / 'Character/HD/041/HD_041.bfres.zst',
           [dict(shape='Face__Mat_Face',
                 center=(0.0, 1.4188, 0.0709), radius=0.02,
                 offset=(0.0, -0.002, 0.003)),
            dict(shape='SelfShadow__Mat_Face',
                 center=(0.0, 1.4188, 0.0709), radius=0.02,
                 offset=(0.0, -0.002, 0.003)),
            dict(shape='Mucous__Mat_Face',
                 center=(0.0, 0.001, -0.0168), radius=0.02,
                 offset=(0.0, -0.002, 0.002))], scratch)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
