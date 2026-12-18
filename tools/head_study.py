#!/usr/bin/env python3
"""Non-destructive face+hair study on the local dump (default: adult 041).

Reads the real HD_/HR_ files, derives every region from actual vertex UVs,
material bindings and texture channels (no invented UV rectangles), writes
scratch maps to a fresh directory, prints numeric evidence.  Never writes to
the dump, the installed mod, or any romfs; never exports meshes.

Measured on HD_041 / HR_041:
  HD_041_BC  ASTC 8x8 sRGB  face albedo + alpha
  HD_041_EY  ASTC 8x8 lin   eye map: iris leaf, two R-channel accent spots
  HD_041_BY  BC4            eye radial mask (limbal donut, centre 0.5,0.5)
  HD_041_CM  ASTC 8x8 sRGB  R = liner mask (two eyelid-crease arcs only)
  HD_041_MU  ASTC 8x8 lin   R = lip gloss, B = line/shading mask, A = overlay
  Mat_Face params drive blush (CheekColor0/CheekAlpha — no texture mask
  exists), liner tint (MakeupColor0 over CM.R), ChangeColorR0.
  Eye UVs form a disc wrapped 1.42x over EY; expression rig = FSKL bones +
  skin weights (no morph-target section); geometry is never touched.
  HR_041 has no BNTX: Mat_Hair binds the shared 64x64
  CMN_Character_Default_HR and carries colour in matb params.  _u0 = strip
  UV, _u1 = fringe strand flow (non-unit u1.v only on the bangs band),
  _c0 = baked per-layer scalar.

Subcommands
  survey        dump all measured evidence + coverage PNGs
  face-maps     write scratch face maps (BC/EY/CM/MU edits), optional
                --inject re-encodes into a scratch .bfres.zst and proves
                every changed byte stays inside the edited texture mip slots
  neck-check    face neck ring vs shared body skin texture and LightSkin
  hair-dir      strand-direction field from _u1, channel stats, quiver PNG
  hair-tint     patch Mat_Hair colour params into a scratch .matb.zst
  hair-swap     drop-in compatibility of other HR models vs HD_041
  all           survey + neck-check + hair-dir + hair-swap + demo face-maps

Known limits (measured, not assumed):
  * PNG masters preserve alpha. ASTC recompression is confined to touched blocks.
  * BY is BC4 8-byte blocks — decode only; no local BC4 re-encode path.
  * Blush has no texture mask on this model; params only.
  * Big EY accent blob is not covered by the eye UV disc at LOD0 (0 px) —
    spare/mip art; the small blob is the reachable catchlight.
  * LOD0 masks; higher LODs share the same UV space.
  * Swap verdicts are contract checks, not in-game render tests.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Z_FemaleGlamour'))
import numpy as np
from PIL import Image
from compression import zstd
import make_female_glamour as g
from couture_materials import LIGHTSKIN_RGB

ROMFS = g.BASE_ROMFS
TEX_BNTX = ROMFS / 'Graphics/Textures/character_default.bntx.zst'
BODY_BC = 'CMN_Character_Default_BodyGirl_BC'
HAIR_TEX = 'CMN_Character_Default_HR'
# Geometry-derived mouth box for HD_041 (bind space, metres); overridable.
MOUTH_BOX = dict(y0=1.455, y1=1.492, zmin=0.085, xabs=0.05)


# ---------------------------------------------------------------------------
# Container readers (evidence; no writes back)
# ---------------------------------------------------------------------------

def fres(mid: str) -> bytes:
    kind, code = mid.split('_')
    return zstd.decompress(
        (ROMFS / 'Character' / kind / code / f'{mid}.bfres.zst').read_bytes())


def matb_bytes(mid: str) -> bytes:
    kind, code = mid.split('_')
    return zstd.decompress(
        (ROMFS / 'Character' / kind / code / f'{mid}.matb.zst').read_bytes())


def zstr(b: bytes, off: int) -> str:
    e = b.index(0, off)
    return bytes(b[off:e]).decode('utf-8', 'replace')


def matb_walk(buf: bytes) -> list[dict]:
    """Walk the material binary; every value keeps its file offset."""
    count = struct.unpack_from('<I', buf, 4)[0]
    mats, o = [], 8
    for _ in range(count):
        cnt = o + 80
        np_, nt, no, ng = struct.unpack_from('<IIII', buf, cnt)
        mat = {'name': zstr(buf, o), 'params': [], 'tex': []}
        p = cnt + 16
        for _ in range(np_):
            n = struct.unpack_from('<I', buf, p + 32)[0]
            mat['params'].append({
                'name': zstr(buf, p),
                'vals': list(struct.unpack_from(f'<{n}f', buf, p + 36)),
                'val_off': p + 36, 'n': n})
            p += 36 + 4 * n
        for _ in range(nt):
            mat['tex'].append({'name': zstr(buf, p + 4), 'off': p,
                               'shared': buf[p + 52] != 0})
            p += 128
        mats.append(mat)
        o = p + 20 * no + 36 * ng
    return mats


def patch_matb_param(buf: bytearray, mat_name: str, param: str, vals) -> dict:
    for m in matb_walk(buf):
        if m['name'] != mat_name:
            continue
        for pr in m['params']:
            if pr['name'] == param:
                old = pr['vals']
                new = [float(v) for v in
                       list(vals)[:pr['n']] + old[len(vals):]]
                struct.pack_into(f'<{pr["n"]}f', buf, pr['val_off'], *new)
                return {'param': param, 'off': pr['val_off'],
                        'old': old, 'new': new}
    raise KeyError(f'{mat_name}.{param}')


def byte_spans(a: bytes, b: bytes) -> list[tuple[int, int]]:
    d = np.nonzero(np.frombuffer(a, np.uint8) != np.frombuffer(b, np.uint8))[0]
    if not len(d):
        return []
    cuts = np.nonzero(np.diff(d) > 1)[0]
    lo = np.concatenate(([0], cuts + 1))
    hi = np.concatenate((cuts, [len(d) - 1]))
    return [(int(d[i]), int(d[j]) + 1) for i, j in zip(lo, hi)]


# ---------------------------------------------------------------------------
# UV-coverage rasterizer — all region masks come from real triangle UVs
# ---------------------------------------------------------------------------

def uv_mask(uv: np.ndarray, tris: np.ndarray, w: int, h: int) -> np.ndarray:
    """Texels covered by ``tris`` in uv space; wrapped seams are unwrapped
    per-triangle then taken mod 1, so the tiling eye UVs are handled."""
    mask = np.zeros((h, w), bool)
    tuv = uv[tris].astype(np.float64)
    t0 = tuv[:, 0:1]
    tuv = t0 + np.mod(tuv - t0 + 0.5, 1.0) - 0.5
    px = tuv * (w, h)
    for t in px:
        x0 = max(0, int(np.floor(t[:, 0].min())))
        x1 = min(w, int(np.ceil(t[:, 0].max())))
        y0 = max(0, int(np.floor(t[:, 1].min())))
        y1 = min(h, int(np.ceil(t[:, 1].max())))
        if x1 <= x0 or y1 <= y0:
            continue
        gy, gx = np.mgrid[y0:y1, x0:x1]
        q = np.stack([gx + 0.5, gy + 0.5], -1)
        A, B, C = t
        d = (B[0] - C[0]) * (A[1] - C[1]) - (A[0] - C[0]) * (B[1] - C[1])
        if abs(d) < 1e-9:
            continue
        w0 = ((B[0] - C[0]) * (q[..., 1] - C[1])
              - (A[0] - C[0]) * (q[..., 0] - C[0])) / d
        w1 = ((C[0] - A[0]) * (q[..., 1] - A[1])
              - (C[0] - B[0]) * (q[..., 0] - A[0])) / d
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w0 + w1 <= 1 + 1e-6)
        mask[gy[inside] % h, gx[inside] % w] = True
    return mask


def labels(mask: np.ndarray) -> list[np.ndarray]:
    """8-connected components, biggest first (tiny BFS, masks are small)."""
    seen = np.zeros_like(mask)
    out = []
    for y0, x0 in zip(*np.nonzero(mask & ~seen)):
        if seen[y0, x0]:
            continue
        comp = np.zeros_like(mask)
        stack = [(y0, x0)]
        seen[y0, x0] = comp[y0, x0] = True
        while stack:
            y, x = stack.pop()
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    ny, nx = y + dy, x + dx
                    if (0 <= ny < mask.shape[0] and 0 <= nx < mask.shape[1]
                            and mask[ny, nx] and not seen[ny, nx]):
                        seen[ny, nx] = comp[ny, nx] = True
                        stack.append((ny, nx))
        out.append(comp)
    return sorted(out, key=lambda m: -m.sum())


def dilate(mask: np.ndarray, px: int = 2) -> np.ndarray:
    m = mask.copy()
    for _ in range(px):
        m |= np.roll(m, 1, 0) | np.roll(m, -1, 0)
        m |= np.roll(m, 1, 1) | np.roll(m, -1, 1)
    return m


# ---------------------------------------------------------------------------
# BC4 decode (HD_041_BY; the stock deswizzle only covers 16-byte blocks)
# ---------------------------------------------------------------------------

def deswizzle(data, width, height, bw, bh, block_bytes, bh_log2):
    """Tegra block-linear, generalized to ``block_bytes``/block."""
    nbx, nby = -(-width // bw), -(-height // bh)
    blk_h = 1 << bh_log2
    gobs_per_row = -(-(nbx * block_bytes) // 64)
    n_tiles = -(-nby // (8 * blk_h))
    needed = n_tiles * gobs_per_row * blk_h * 512
    buf = np.frombuffer(data, np.uint8)
    if len(buf) < needed:
        buf = np.pad(buf, (0, needed - len(buf)))
    ys, xs = np.mgrid[0:nby, 0:nbx]
    bx, yl = xs * block_bytes, ys & 7
    tile, gin, gx = ys >> (3 + bh_log2), (ys >> 3) & (blk_h - 1), bx >> 6
    bxl = bx & 63
    in_gob = (((bxl & 0x20) << 3) | ((yl & 4) << 5) | ((bxl & 0x10) << 2)
              | ((yl & 3) << 4) | (bxl & 15))
    idx = (((tile * gobs_per_row + gx) * blk_h + gin) * 512
           + in_gob)[:, :, None] + np.arange(block_bytes)[None, None, :]
    return buf[idx].tobytes()


def decode_any(raw, name, start):
    info = g.bntx_find_brtis(raw, start)[name]
    hi = info['fmt'] >> 8
    if hi in g.ASTC_BLOCKS or hi == 0x20:
        return np.asarray(g.bntx_decode_img(raw, name, start)).astype(np.int16)
    if hi == 0x1D:  # BC4, single channel
        w, h = info['w'], info['h']
        bhl = g.mip_block_height_log2(h, 4, info['bh_log2'])
        lin = deswizzle(raw[info['mip_offs'][0]:info['mip_offs'][1]],
                        w, h, 4, 4, 8, bhl)
        g8 = np.asarray(Image.frombytes('L', (w, h), lin, 'bcn', (4,)))
        return np.stack([g8] * 3 + [np.full_like(g8, 255)], -1).astype(np.int16)
    raise ValueError(f'{name}: unsupported fmt {info["fmt"]:#x}')


# ---------------------------------------------------------------------------
# Head study
# ---------------------------------------------------------------------------

class Head:
    def __init__(self, code='041'):
        self.mid = f'HD_{code}'
        self.raw = fres(self.mid)
        self.start = self.raw.index(b'BNTX')
        self.brtis = g.bntx_find_brtis(self.raw, self.start)
        self.bones, _, shapes = g.parse_bfres_all_lods(self.raw)
        self.shapes = {s['name']: s for s in shapes}
        self.mats = matb_walk(matb_bytes(self.mid))
        self.tex = {n: decode_any(self.raw, n, self.start) for n in self.brtis}
        self.geom = {}
        for n, sh in self.shapes.items():
            self.geom[n] = g.read_lod_geom(self.raw, sh, 0)
        self._regions = None

    def regions(self, mouth_box=MOUTH_BOX):
        """Evidence-derived texel masks.  Returns {name: (tex, mask, note)}."""
        if self._regions is not None:
            return self._regions
        W = H = 512
        reg = {}
        P, _, UV, I, _, _ = self.geom['Face__Mat_Face']
        # Liner: the only texels CM.R lights at all (two eyelid arcs).
        liner = self.tex[f'{self.mid}_CM'][:, :, 0] > 0
        ly, lx = (UV[:, 1] * H).astype(int) % H, (UV[:, 0] * W).astype(int) % W
        liner_pos = P[liner[ly, lx]]
        reg['liner'] = (f'{self.mid}_CM', liner,
                        f'CM.R>0 ({liner.sum()} px); maps to '
                        f'y[{liner_pos[:,1].min():.3f},{liner_pos[:,1].max():.3f}]'
                        if len(liner_pos) else 'CM.R>0')
        # Lips: face tris whose centroid sits in the mouth box.
        c = P[I].mean(1)
        mb = mouth_box
        sel = ((c[:, 1] > mb['y0']) & (c[:, 1] < mb['y1'])
               & (c[:, 2] > mb['zmin']) & (np.abs(c[:, 0]) < mb['xabs']))
        lip = uv_mask(UV, I[sel], W, H)
        reg['lip'] = (f'{self.mid}_BC', lip,
                      f'{int(sel.sum())} tris in mouth box '
                      f'{mb} -> {int(lip.sum())} px')
        # Eyelash: the lash shape's own UV island in BC.
        _, _, UVl, Il, _, _ = self.geom['Eyelash__Mat_Face']
        lash = uv_mask(UVl, Il, W, H)
        reg['lash'] = (f'{self.mid}_BC', lash,
                       f'Eyelash UV island -> {int(lash.sum())} px')
        # Eye: UV disc (wrapped) -> EY.  Leaf = iris zone, R-blobs = accents.
        _, _, UVe, Ie, _, _ = self.geom['Eye__Mat_Eye']
        disc = uv_mask(UVe, Ie, W, H)
        leaf = disc & (self.tex[f'{self.mid}_EY'][:, :, 1] < 150)
        reg['iris'] = (f'{self.mid}_EY', leaf,
                       f'eye UV disc & EY.G<150 -> {int(leaf.sum())} px')
        # Accent blobs: R>100 connected components over the WHOLE texture,
        # biggest first; report whether the eye disc actually covers each.
        spots = labels(self.tex[f'{self.mid}_EY'][:, :, 0] > 100)
        for i, s in enumerate(spots[:4]):
            ys, xs = np.nonzero(s)
            cov = int((s & disc).sum())
            reg[f'spot{i}'] = (f'{self.mid}_EY', s,
                               f'accent blob {i}: {int(s.sum())} px at '
                               f'x[{xs.min()},{xs.max()}] y[{ys.min()},{ys.max()}]'
                               f', {cov} px covered by eye disc')
        reg['_eye_disc'] = (f'{self.mid}_EY', disc,
                            f'full wrapped disc -> {int(disc.sum())} px')
        # Blush evidence: no mask exists anywhere -> params only.
        cheek = ((np.abs(P[:, 0]) > 0.05) & (P[:, 1] > 1.47)
                 & (P[:, 1] < 1.50) & (P[:, 2] > 0.055))
        reg['_blush_evidence'] = (
            '-', None,
            f'cheek verts sample means CM.R={self.tex[f"{self.mid}_CM"][ly[cheek], lx[cheek], 0].mean():.2f}, '
            f'MU.R={self.tex[f"{self.mid}_MU"][ly[cheek], lx[cheek], 0].mean():.2f}, '
            f'MU.A={self.tex[f"{self.mid}_MU"][ly[cheek], lx[cheek], 3].mean():.2f} '
            f'-> no texture mask; tunable via Mat_Face '
            f'CheekColor0/CheekAlpha params only')
        self._regions = reg
        return reg


def retint(img: np.ndarray, mask: np.ndarray, rgb) -> np.ndarray:
    """Re-hue ``mask`` pixels to ``rgb`` keeping per-texel luminance."""
    out = img.copy()
    rgb = np.asarray(rgb, np.float32)
    lum_new = float(rgb @ (0.2126, 0.7152, 0.0722)) or 1.0
    px = img[mask, :3].astype(np.float32)
    lum = px @ (0.2126, 0.7152, 0.0722)
    out[mask, :3] = np.clip(
        rgb * (lum / lum_new)[:, None], 0, 255).astype(np.int16)
    return out


def hexrgb(s: str) -> tuple[int, int, int]:
    s = s.lstrip('#')
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def _write_local(hd, buf, name, img, changed):
    # Re-encoding a sparse packed mask changes unrelated channels. Restore
    # every original block outside the brush, including the coarse mips.
    info = hd.brtis[name]
    bw, bh = g.ASTC_BLOCKS[info['fmt'] >> 8]
    g.bntx_inject_img(buf, hd.start, name, Image.fromarray(img.astype('u1')))
    mask = Image.fromarray(changed.astype('u1') * 255)
    for mip, offset in enumerate(info['mip_offs']):
        w, h = max(1,info['w']>>mip), max(1,info['h']>>mip)
        ny, nx = (h+bh-1)//bh, (w+bw-1)//bw
        active = np.asarray(mask.resize((w,h), Image.Resampling.BOX)) > 0
        padded = np.pad(active, ((0,ny*bh-h),(0,nx*bw-w)))
        blocks = padded.reshape(ny,bh,nx,bw).any(axis=(1,3))
        linear = np.repeat(blocks.ravel(),16).astype('u1')
        layout = g.mip_block_height_log2(h,bh,info['bh_log2'])
        keep = np.frombuffer(g.swizzle_sw2(linear,w,h,bw,bh,layout), 'u1') == 0
        dst = np.frombuffer(buf, 'u1', len(keep), offset)
        np.copyto(dst, np.frombuffer(hd.raw, 'u1', len(keep), offset), where=keep)


def cmd_face_maps(a) -> int:
    hd = Head(a.code)
    reg = hd.regions()
    out = Path(a.out or tempfile.mkdtemp(prefix='head-study-face-'))
    out.mkdir(parents=True, exist_ok=True)
    edits = {f'{hd.mid}_{s}': hd.tex[f'{hd.mid}_{s}'].copy()
             for s in ('BC', 'EY', 'CM', 'MU')}
    touched = {n: np.zeros((512, 512), bool) for n in edits}
    used = []
    if a.blush or a.blush_alpha is not None:
        mat = bytearray(matb_bytes(hd.mid))
        if a.blush:
            used.append(patch_matb_param(mat, 'Mat_Face', 'CheekColor0', np.array(hexrgb(a.blush))/255))
        if a.blush_alpha is not None:
            used.append(patch_matb_param(mat, 'Mat_Face', 'CheekAlpha', [a.blush_alpha]))
        (out/f'{hd.mid}.study.matb.zst').write_bytes(zstd.compress(mat))
    if a.lash:
        m = dilate(reg['lash'][1], 1)
        edits[f'{hd.mid}_BC'] = retint(edits[f'{hd.mid}_BC'], m, hexrgb(a.lash))
        touched[f'{hd.mid}_BC'] |= m
        used.append(('lash', a.lash))
    if a.lip:
        m = dilate(reg['lip'][1], 1)
        edits[f'{hd.mid}_BC'] = retint(edits[f'{hd.mid}_BC'], m, hexrgb(a.lip))
        touched[f'{hd.mid}_BC'] |= m
        used.append(('lip', a.lip))
    if a.lip_gloss != 1.0:
        m = reg['lip'][1]
        mu = edits[f'{hd.mid}_MU'][:, :, 0].astype(np.float32)
        mu[m] = np.clip(mu[m] * a.lip_gloss, 0, 255)
        edits[f'{hd.mid}_MU'][:, :, 0] = mu.astype(np.int16)
        touched[f'{hd.mid}_MU'] |= m
        used.append(('lip_gloss', a.lip_gloss))
    if a.liner != 1.0:
        m = reg['liner'][1]
        cm = edits[f'{hd.mid}_CM'][:, :, 0].astype(np.float32)
        cm[m] = np.clip(cm[m] * a.liner, 0, 255)
        edits[f'{hd.mid}_CM'][:, :, 0] = cm.astype(np.int16)
        touched[f'{hd.mid}_CM'] |= m
        used.append(('liner', a.liner))
    if a.iris:
        m = dilate(reg['iris'][1], 1) & reg['_eye_disc'][1]
        edits[f'{hd.mid}_EY'] = retint(edits[f'{hd.mid}_EY'], m, hexrgb(a.iris))
        touched[f'{hd.mid}_EY'] |= m
        used.append(('iris', a.iris))
    for i, val in enumerate((a.spot0, a.spot1)):
        if val and f'spot{i}' in reg:
            m = reg[f'spot{i}'][1]
            edits[f'{hd.mid}_EY'] = retint(edits[f'{hd.mid}_EY'], m, hexrgb(val))
            touched[f'{hd.mid}_EY'] |= m
            used.append((f'spot{i}', val))
    report = {'regions': {k: {'tex': t, 'px': int(m.sum()) if m is not None else 0,
                              'note': n} for k, (t, m, n) in reg.items()},
              'edits': used, 'scratch': str(out)}
    sheet = Image.new('RGB', (512 * 2, 512 * ((len(reg) + 1) // 2)), (24, 24, 30))
    for i, (name, (t, m, note)) in enumerate(reg.items()):
        tile = np.asarray(hd.tex[t]).astype(np.uint8) if t != '-' else np.zeros((512, 512, 4), np.uint8)
        if m is not None:
            tile[..., 0] = np.maximum(tile[..., 0], (m * 120).astype(np.uint8))
        sheet.paste(Image.fromarray(tile), (512 * (i % 2), 512 * (i // 2)))
    sheet.save(out / 'region_masks.png')
    changed_spans = {}
    for name, img in edits.items():
        orig = hd.tex[name]
        delta = img - orig
        npix = int((delta[:, :, :3] != 0).any(-1).sum())
        alpha_d = int(np.abs(delta[:, :, 3]).max())
        Image.fromarray(img.astype(np.uint8)).save(out / f'{name}.study.png')
        report[name] = {'png': f'{name}.study.png', 'px_changed': npix,
                        'alpha_max_delta': alpha_d,
                        'rgb_max_delta': int(np.abs(delta[:, :, :3]).max())}
        print(f'{name}: {npix} px changed in scratch PNG, '
              f'alpha max delta {alpha_d} (0 = UV alpha preserved)')
        if a.inject and npix:
            changed_spans[name] = img
    if a.inject:
        buf = bytearray(hd.raw)
        for name, img in changed_spans.items():
            _write_local(hd, buf, name, img, touched[name])
        dst = out / f'{hd.mid}.study.bfres.zst'
        dst.write_bytes(zstd.compress(bytes(buf)))
        spans = byte_spans(hd.raw, bytes(buf))
        allowed = []
        for name in changed_spans:
            info = hd.brtis[name]
            allowed.append((info['mip_offs'][0], info['mip_offs'][0] + info['img_sz']))
        outside = [s for s in spans
                   if not any(lo <= s[0] and s[1] <= hi for lo, hi in allowed)]
        ok = not outside
        if not ok:
            raise ValueError(f'Unexpected change outside texture mips: {outside[:4]}')
        print(f'inject: {len(spans)} changed spans, all inside edited '
              f'texture mip slots: {ok}'
              + (f' OUTSIDE: {outside[:4]}' if outside else ''))
        # decode-level preservation: outside-mask pixels and alpha error
        re = zstd.decompress(dst.read_bytes())
        for name, img in changed_spans.items():
            dec = decode_any(re, name, re.index(b'BNTX'))
            d2 = dec - decode_any(hd.raw, name, hd.start)
            mask = dilate(touched[name], 8)  # ASTC 8x8 bleeds one block
            inm = int(np.abs(d2[mask, :3]).max()) if mask.any() else 0
            outm = int(np.abs(d2[~mask, :3]).max())
            if outm:
                raise ValueError(f'{name}: changed outside the edited texture blocks')
            print(f'  {name} decode check: in-region max|dRGB| {inm}, '
                  f'outside(dilated) {outm}, alpha max|dA| '
                  f'{int(np.abs(d2[:,:,3]).max())}')
        report['inject'] = {'file': dst.name, 'spans_ok': ok,
                            'note': 'ASTC is lossy: re-encoded mips differ by '
                                    'encoder noise; geometry/weights/UV/bones '
                                    'are byte-identical by the span check.'}
    (out / 'study_report.json').write_text(json.dumps(report, indent=1))
    print('scratch:', out)
    return 0


def cmd_survey(a) -> int:
    hd = Head(a.code)
    print(f'== {hd.mid}: {len(hd.raw)} bytes, {len(hd.bones)} FSKL bones '
          f'(expression rig; no morph-target section)')
    for n, sh in hd.shapes.items():
        attrs = {k: (hex(v[0]), v[1]) for k, v in sh['vb']['attrs'].items()}
        P, _, UV, I, _, _ = hd.geom[n]
        uw = np.mod(UV, 1.0)
        print(f'  {n}: lods={len(sh["lods"])} stride={sh["vb"]["stride"]} '
              f'v={len(P)} tri={len(I)} attrs={attrs}')
        print(f'    P y[{P[:,1].min():.4f},{P[:,1].max():.4f}] '
              f'z[{P[:,2].min():.4f},{P[:,2].max():.4f}] '
              f'UV u[{UV[:,0].min():.3f},{UV[:,0].max():.3f}] '
              f'v[{UV[:,1].min():.3f},{UV[:,1].max():.3f}]')
    for n, i in hd.brtis.items():
        print(f'  tex {n}: fmt {i["fmt"]:#06x} {i["w"]}x{i["h"]} '
              f'mips {i["mips"]}')
    for m in hd.mats:
        print(f'  mat {m["name"]}: tex '
              f'{[t["name"] + (" [shared]" if t["shared"] else "") for t in m["tex"]]}')
        for p in m['params']:
            print(f'    {p["name"]} = {[round(v, 5) for v in p["vals"]]}')
    reg = hd.regions()
    print('== regions (derived from mesh UVs):')
    for name, (t, m, note) in reg.items():
        px = int(m.sum()) if m is not None else 0
        print(f'  {name:>15}: {t} {px:>7} px  {note}')
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        for name, (t, m, _) in reg.items():
            if m is not None:
                Image.fromarray((m * 200).astype(np.uint8)).save(
                    Path(a.out) / f'mask_{name}.png')
        print('  masks written to', a.out)
    return 0


def cmd_neck_check(a) -> int:
    hd = Head(a.code)
    face = hd.geom['Face__Mat_Face']
    P, UV = face[0], face[2]
    ring = P[:, 1] < np.quantile(P[:, 1], 0.05)
    bc = hd.tex[f'{hd.mid}_BC']
    fh, fw = bc.shape[:2]
    fy, fx = (UV[ring, 1] * fh).astype(int) % fh, (UV[ring, 0] * fw).astype(int) % fw
    face_s = bc[fy, fx, :3].mean(0)
    face_p = next(m for m in hd.mats if m['name'] == 'Mat_Face')
    mul_f = np.array(next(p for p in face_p['params']
                          if p['name'] == 'BaseColorMultiplier0')['vals'])
    tex_raw = zstd.decompress(TEX_BNTX.read_bytes())
    body_img = np.asarray(g.bntx_decode_img(tex_raw, BODY_BC, 0)).astype(np.int16)
    cd = fres(f'CD_{a.code}')
    _, _, cds = g.parse_bfres_all_lods(cd)
    body = {s['name']: s for s in cds}[f'CD_{a.code}_Body__Mat_Body']
    P2, _, UV2, *_ = g.read_lod_geom(cd, body, 0)
    top = P2[:, 1] > 1.38
    by, bx = ((UV2[top, 1] * body_img.shape[0]).astype(int) % body_img.shape[0],
              (UV2[top, 0] * body_img.shape[1]).astype(int) % body_img.shape[1])
    body_s = body_img[by, bx, :3].mean(0)
    mul_b = np.array(next(p for m in matb_walk(matb_bytes(f'CD_{a.code}'))
                          if m['name'] == 'Mat_Body'
                          for p in m['params']
                          if p['name'] == 'BaseColorMultiplier0')['vals'])
    eff_f, eff_b = face_s / 255 * mul_f * 255, body_s / 255 * mul_b * 255
    skin = np.array(LIGHTSKIN_RGB.get(a.code, (0, 0, 0)), float)
    print(f'face neck-ring BC mean : {face_s.round(1)}  (n={int(ring.sum())} verts)')
    print(f'body neck-top  BC mean : {body_s.round(1)}  (n={int(top.sum())} verts, {BODY_BC})')
    print(f'effective xmul  face   : {eff_f.round(1)}')
    print(f'effective xmul  body   : {eff_b.round(1)}')
    print(f'LightSkin[{a.code}]      : {skin}')
    d_fb = np.abs(eff_f - eff_b).max()
    d_ls = np.abs(eff_f - skin).max()
    print(f'max channel delta face-vs-body {d_fb:.2f} '
          f'({"OK" if d_fb < 3 else "CHECK"}) | '
          f'face-vs-LightSkin {d_ls:.2f} '
          f'(informational; LightSkin is a separate palette entry)')
    return 0 if d_fb < 3 else 1


# ---------------------------------------------------------------------------
# Hair study
# ---------------------------------------------------------------------------

class Hair:
    def __init__(self, mid='HR_041'):
        self.mid = mid
        self.raw = fres(mid)
        self.bones, _, shapes = g.parse_bfres_all_lods(self.raw)
        self.shapes = {s['name']: s for s in shapes}
        self.mats = matb_walk(matb_bytes(mid))
        main = next(s for n, s in self.shapes.items()
                    if 'Shadow' not in n and 'Acc' not in n)
        self.main = main
        vb = main['vb']
        nv = main['lods'][0]['end_v']
        self.rows = np.frombuffer(
            self.raw, np.uint8, nv * vb['stride'],
            vb['file_off']).reshape(nv, vb['stride'])
        self.attrs = vb['attrs']

    def column(self, attr, nbytes, dt):
        o = self.attrs[attr][1]
        return self.rows[:, o:o + nbytes].copy().view(dt)


def cmd_hair_dir(a) -> int:
    hr = Hair(a.hair or f'HR_{a.code}')
    P = hr.column('_p0', 12, np.float32).reshape(-1, 3)
    U0 = hr.column('_u0', 4, np.float16).astype(np.float32).reshape(-1, 2)
    U1 = hr.column('_u1', 4, np.float16).astype(np.float32).reshape(-1, 2)
    C0 = hr.column('_c0', 8, '<u2').astype(np.float32).reshape(-1, 4) / 65535
    _, _, _, I, _, _ = g.read_lod_geom(hr.raw, hr.main, 0)
    print(f'== {hr.mid} {hr.main["name"]}: v={len(P)} tri={len(I)}')
    print(f'  _u0 (albedo strip -> {HAIR_TEX}): u[{U0[:,0].min():.3f},'
          f'{U0[:,0].max():.3f}] v[{U0[:,1].min():.3f},{U0[:,1].max():.3f}]')
    odd = np.abs(U1[:, 1] - 1.0) > 0.05
    print(f'  _u1 (fringe flow): u[{U1[:,0].min():.3f},{U1[:,0].max():.3f}] '
          f'v[{U1[:,1].min():.3f},{U1[:,1].max():.3f}] '
          f'non-unit-v verts {int(odd.sum())} at '
          f'y[{P[odd,1].min():.3f},{P[odd,1].max():.3f}] '
          f'z[{P[odd,2].min():.3f},{P[odd,2].max():.3f}] '
          f'(fringe/bangs band; v wraps = along-strand)')
    print(f'  _c0 unorm16x4: min {C0.min(0).round(3)} max {C0.max(0).round(3)} '
          f'unique ch0 {len(np.unique(C0[:,0]))} '
          f'(baked per-layer scalar, constant ch3 {C0[0,3]:.3f})')
    # direction field: per-tri gradient of u1.v in the triangle plane
    A_, B_, C_ = P[I[:, 0]], P[I[:, 1]], P[I[:, 2]]
    e1, e2 = B_ - A_, C_ - A_
    D = np.stack([U1[I[:, 1], 1] - U1[I[:, 0], 1],
                  U1[I[:, 2], 1] - U1[I[:, 0], 1]], 1)
    E = np.stack([e1, e2], 1)
    G = np.einsum('tij,tkj->tik', E, E)
    gdir = np.einsum('tij,tjk,tk->ti', np.transpose(E, (0, 2, 1)),
                     np.linalg.pinv(G), D)
    gl = np.linalg.norm(gdir, axis=1)
    ok = gl > 1e-6
    gd = gdir[ok] / gl[ok, None]
    nrm = np.cross(e1[ok], e2[ok])
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    gd -= (gd * nrm).sum(1)[:, None] * nrm
    gd /= np.linalg.norm(gd, axis=1)[:, None]
    frac_down = float((gd[:, 1] < -0.5).mean()) if len(gd) else 0.0
    print(f'  u1.v gradient over {int(ok.sum())} non-degenerate tris: '
          f'mean dir {gd.mean(0).round(3) if len(gd) else 0} '
          f'downward fraction {frac_down:.3f} '
          f'-> strand flow axis (u1.v increases down the strand)')
    if a.out:
        Path(a.out).mkdir(parents=True, exist_ok=True)
        Wp, Hp = 320, 360
        xy = (A_[ok] + B_[ok] + C_[ok])[:, :2] / 3
        sc = Hp / (P[:, 1].max() - P[:, 1].min() + 0.02)
        ox, oy = Wp / 2, Hp * 0.97
        px = np.stack([ox + xy[:, 0] * sc,
                       oy - (xy[:, 1] - P[:, 1].min()) * sc], 1)
        d2 = gd[:, :2] * np.array([1, -1])
        step = max(1, len(px) // 800)
        arr = np.full((Hp, Wp, 3), (18, 18, 26), np.uint8)
        for p_, d_ in zip(px[::step], d2[::step]):
            x0, y0 = p_
            x1, y1 = p_ + d_ * 8
            for t in np.linspace(0, 1, 6):
                xi, yi = int(x0 + (x1 - x0) * t), int(y0 + (y1 - y0) * t)
                if 0 <= xi < Wp and 0 <= yi < Hp:
                    arr[yi, xi] = (60, 220, 120) if d_[1] > 0 else (240, 200, 60)
        Image.fromarray(arr).save(Path(a.out) / 'hair_direction.png')
        print('  quiver:', Path(a.out) / 'hair_direction.png',
              '(green = flowing down in view)')
    return 0


def cmd_hair_tint(a) -> int:
    hr = Hair(a.hair or f'HR_{a.code}')
    out = Path(a.out or tempfile.mkdtemp(prefix='head-study-hair-'))
    out.mkdir(parents=True, exist_ok=True)
    orig = matb_bytes(hr.mid)
    buf = bytearray(orig)
    base = np.array(hexrgb(a.tint)) / 255
    changes = []
    # Hair colour = matb params over the shared grey detail texture.
    for param, vals in [
            ('BaseColorMultiplier0', base),
            ('HairHighlightColor',
             np.array(hexrgb(a.highlight)) / 255 if a.highlight else
             np.clip(base * 1.6, 0, 1))]:
        changes.append(patch_matb_param(buf, 'Mat_Hair', param, vals))
    if a.noise is not None:
        changes.append(patch_matb_param(buf, 'Mat_Hair', 'HairNoiseRate', [a.noise]))
    dst = out / f'{hr.mid}.tinted.matb.zst'
    dst.write_bytes(zstd.compress(bytes(buf)))
    spans = byte_spans(orig, bytes(buf))
    offs = sorted((c['off'], c['off'] + 4 * len(c['new'])) for c in changes)
    ok = all(any(lo <= s0 and s1 <= hi for lo, hi in offs) for s0, s1 in spans)
    print(f'{hr.mid} matb tint -> {dst.name}')
    for c in changes:
        print(f"  {c['param']}: {[round(v,4) for v in c['old']]} -> "
              f"{[round(v,4) for v in c['new']]} @off {c['off']}")
    print(f'  changed byte spans {spans} all inside patched params: {ok}')
    print('scratch:', out)
    return 0 if ok else 1


def cmd_hair_swap(a) -> int:
    target = a.hair or f'HR_{a.code}'
    cands = a.candidates or ['HR_041k', 'HR_031', 'HR_092']
    ref = Hair(target)
    cd_bones = set()
    raw_cd = fres(f'CD_{a.code}')
    cd_bones, _, _ = g.parse_bfres_all_lods(raw_cd)
    cd_bones = set(cd_bones)
    head = Head(a.code)
    hp = head.geom['Face__Mat_Face'][0]
    head_box = (hp.min(0), hp.max(0))
    print(f'swap compatibility vs {target} '
          f'(head bbox y[{head_box[0][1]:.3f},{head_box[1][1]:.3f}] '
          f'z[{head_box[0][2]:.3f},{head_box[1][2]:.3f}])')
    ref_p = {p['name']: p['vals'] for m in ref.mats for p in m['params']}
    ref_t = sorted(t['name'] for m in ref.mats for t in m['tex'])
    ref_attr = sorted((sh['vb']['stride'], sorted(sh['vb']['attrs']))
                      for sh in ref.shapes.values())
    for cand in cands:
        try:
            h = Hair(cand)
        except FileNotFoundError:
            print(f'  {cand}: not in dump'); continue
        extra = sorted(b for b in h.bones if b not in cd_bones
                       and 'ClothHR' not in b)
        params = {p['name']: p['vals'] for m in h.mats for p in m['params']}
        texs = sorted(t['name'] for m in h.mats for t in m['tex'])
        attr = sorted((sh['vb']['stride'], sorted(sh['vb']['attrs']))
                      for sh in h.shapes.values())
        P = h.column('_p0', 12, np.float32).reshape(-1, 3)
        same_params = set(params) == set(ref_p)
        same_vals = same_params and all(
            np.allclose(params[k], ref_p[k], atol=1e-5) for k in ref_p)
        same_tex = texs == ref_t
        same_attr = attr == ref_attr
        covers = bool((P[:, 1].min() <= head_box[1][1] + 0.03)
                      and (P[:, 1].max() >= head_box[1][1] - 0.02)
                      and (P[:, 2].max() >= head_box[1][2] - 0.03))
        root = [b for b in h.bones if b not in cd_bones and 'Cloth' not in b]
        verdict = ('drop-in' if (same_params and same_vals and same_tex
                                 and same_attr and covers)
                   else 'compatible-with-edits' if (same_tex and covers)
                   else 'mismatch')
        print(f'  {cand}: {verdict}')
        print(f'    shapes {list(h.shapes)} | attr/stride same: {same_attr}')
        print(f'    textures {texs} same: {same_tex} | '
              f'params same-names: {same_params} same-values: {same_vals}')
        print(f'    v={len(P)} lods={len(h.main["lods"])} '
              f'bbox y[{P[:,1].min():.3f},{P[:,1].max():.3f}] '
              f'z[{P[:,2].min():.3f},{P[:,2].max():.3f}] covers head: {covers}')
        print(f'    own root bones {root} | cloth bones '
              f'{sum("ClothHR" in b for b in h.bones)} | '
              f'non-CD non-cloth bones: {extra}')
    print('  note: drop-in = same material contract + layout + covers head; '
          'cloth physics bones are file-local and ride by name.')
    return 0


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--code', default='041', help='character code (adult 041)')
    ap.add_argument('--out', help='scratch output dir (default: fresh temp)')
    sub = ap.add_subparsers(dest='cmd', required=True)

    sub.add_parser('survey')
    sub.add_parser('neck-check')

    fm = sub.add_parser('face-maps')
    fm.add_argument('--blush', help='Mat_Face cheek colour, hex RGB')
    fm.add_argument('--blush-alpha', type=float, help='Mat_Face cheek strength')
    fm.add_argument('--lash', help='retint eyelash region, hex RGB')
    fm.add_argument('--lip', help='retint lip region, hex RGB')
    fm.add_argument('--lip-gloss', type=float, default=1.0, help='MU.R scale on lips')
    fm.add_argument('--liner', type=float, default=1.0, help='CM.R scale on liner mask')
    fm.add_argument('--iris', help='retint iris leaf in EY, hex RGB')
    fm.add_argument('--spot0', help='retint big accent spot (iris mark), hex RGB')
    fm.add_argument('--spot1', help='retint small accent spot (catchlight), hex RGB')
    fm.add_argument('--inject', action='store_true',
                    help='re-encode edited maps into a scratch bfres + verify spans')

    hd_ = sub.add_parser('hair-dir')
    hd_.add_argument('--hair', help='default HR_<code>')
    ht = sub.add_parser('hair-tint')
    ht.add_argument('--hair', help='default HR_<code>')
    ht.add_argument('--tint', default='2a6e4f', help='hex RGB base tint')
    ht.add_argument('--highlight', help='hex RGB highlight override')
    ht.add_argument('--noise', type=float, help='HairNoiseRate value')
    hs = sub.add_parser('hair-swap')
    hs.add_argument('--hair', help='default HR_<code>')
    hs.add_argument('candidates', nargs='*')
    sub.add_parser('all')
    a = ap.parse_args()
    if a.cmd == 'survey':
        return cmd_survey(a)
    if a.cmd == 'neck-check':
        return cmd_neck_check(a)
    if a.cmd == 'face-maps':
        return cmd_face_maps(a)
    if a.cmd == 'hair-dir':
        return cmd_hair_dir(a)
    if a.cmd == 'hair-tint':
        return cmd_hair_tint(a)
    if a.cmd == 'hair-swap':
        return cmd_hair_swap(a)
    # all
    rc = 0
    a.out = a.out or tempfile.mkdtemp(prefix='head-study-')
    rc |= cmd_survey(a)
    rc |= cmd_neck_check(a)
    a.hair = f'HR_{a.code}'
    rc |= cmd_hair_dir(a)
    a.candidates = []
    rc |= cmd_hair_swap(a)
    a.lash = a.lip = a.iris = a.spot0 = a.spot1 = None
    a.blush, a.blush_alpha = 'f38d88', .42
    a.lip = 'c65a6e'; a.liner = 1.15; a.lip_gloss = 1.2
    a.spot1 = 'ff8ad0'; a.inject = True
    print('== face-maps demo (documented demo values): '
          'lip c65a6e, liner x1.15, lip-gloss x1.2, catchlight ff8ad0')
    rc |= cmd_face_maps(a)
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
