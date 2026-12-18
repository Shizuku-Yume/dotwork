#!/usr/bin/env python3
"""Generate the Z_FemaleGlamour RomFS overlay from the local game dump.

Footwear shares AC_024's skinned accessory layout. The special Jnt_C_Head
attachment maps bones by name, so both feet use a single accessory slot.
The software renderer is for silhouette and colour checks, not shader parity.
"""

from __future__ import annotations

import concurrent.futures
import math
import os
import struct
import subprocess
import sys
import tempfile
import zlib
from collections import defaultdict
from pathlib import Path

from compression import zstd
import numpy as np
from PIL import Image, ImageDraw

import hosiery
import legwear
import couture_shoes
import skirt_panels
import veil
import fitted
import evening
import wardrobe

BASE_ROMFS = Path(os.environ.get('FEFW_BASE_ROMFS', '/home/shizuku/Games/fefw-recomp/nup_dump/base/romfs'))
LIGHTSKIN_AT = Path(os.environ.get('FEFW_LIGHTSKIN_AT', '/home/shizuku/Games/fefw-recomp/mods/LightSkin/romfs/GameData/AssetTable.bin'))
OUT_ROMFS = Path(os.environ.get('FEFW_OUT_ROMFS', str(Path(__file__).resolve().parent / 'romfs')))
ASTCENC = Path(os.environ.get('FEFW_ASTCENC', str(Path(__file__).resolve().parent / 'bin' / 'astcenc-avx2')))

ASTC_BLOCKS = {
    0x2d: (4, 4), 0x2e: (5, 4), 0x2f: (5, 5), 0x30: (6, 5), 0x31: (6, 6),
    0x32: (8, 5), 0x33: (8, 6), 0x34: (8, 8), 0x35: (10, 5), 0x36: (10, 6),
    0x37: (10, 8), 0x38: (10, 10), 0x39: (12, 10), 0x3a: (12, 12),
}

# ============================================================================
# Per-character styling
# ============================================================================
# Each row is keyed by the actual AID token, not a transcription of its display name.
# Default body, unique shoe, optional hosiery and CNzh display name.
LOOKS = {
    'AID_セオドラ': ('022x', '910', hosiery.preset('022x'), '赛奥朵拉'),
    'AID_レダ': ('023y', '920', hosiery.preset('023y'), '蕾达'),
    'AID_ダンテ': ('031', '930', hosiery.preset('031'), '丹提'),
    'AID_ノクチュラ': ('090', '942', None, '诺克裘拉'),
    'AID_ウーシュラ': ('034', '914', None, '乌修拉'),
    'AID_クレオブロス': ('100', '944', None, '克雷欧布洛斯'),
    'AID_エスメラルダ': ('033', '916', hosiery.preset('033'), '艾丝梅拉尔达'),
    'AID_ティアラ': ('025', '922', hosiery.preset('025'), '媞雅拉'),
    'AID_ヌディーヌ': ('093', '946', None, '努蒂奴'),
    'AID_アンナ': ('163', '938', hosiery.preset('163'), '安娜'),
    'AID_オリンピア': ('050y', '940', None, '奥琳琵娅'),
    'AID_フィアナ': ('037', '924', hosiery.preset('037'), '绯亚娜'),
    'AID_ニネ': ('041', '950', None, '妮涅'),
    'AID_アナトリア': ('024', '912', hosiery.preset('024'), '爱娜特莉亚'),
    'AID_ソフィア': ('091', '932', None, '索绯雅'),
    'AID_オルヘル': ('021', '954', None, '欧露赫露'),
    'AID_アレキサンドラ': ('099', '956', None, '亚历珊德拉'),
    'AID_アウロラ': ('010', '958', None, '欧若拉'),
    'AID_ルルディヤー': ('036', '960', None, '露露蒂雅'),
    'AID_ムウ': ('048y', '934', None, '穆'),
    'AID_アスワン': ('113', '962', None, '亚丝望'),
    'AID_カターニャ': ('092', '964', None, '卡塔妮雅'),
    'AID_ジャスミン': ('098', '966', None, '嘉丝敏'),
    'AID_ウルタンド': ('027', '926', None, '乌尔坦德'),
    'AID_ロレッタ': ('039', '928', hosiery.preset('039'), '罗蕾塔'),
    'AID_リリアン': ('044', '968', hosiery.preset('044'), '莉利安'),
    'AID_サラン': ('052', '918', None, '沙兰'),
    'AID_コウカ': ('107', '970', None, '红花'),
    'AID_イニオニ': ('097', '972', None, '易尼奥尼'),
    'AID_ミカエラ': ('049', '974', None, '米迦艾拉'),
    'AID_ハルヴィン': ('054', '976', None, '哈尔温'),
}
DEFAULTS = {'CD_' + body: aid for aid, (body, _, _, _) in LOOKS.items()}
# Keep the design catalogue and its slot numbering stable. Only the active
# roster is packed. BD_221 is shared by the old disguise and senior NPCs.
STOCK_BODIES = {'CD_114','CD_114y','CD_145','BD_221','BD_228c'}
PERSONAL = {'CD_'+code for code in wardrobe.CODES} - STOCK_BODIES
NATIVE = {'CD_'+code for code in wardrobe.NATIVE}
# Personal dress fallback only: never treat these as a source of skin colour.
BODY_SHOES = {'CD_022': '910', 'CD_022e': '910', 'CD_024y': '936', 'CD_048': '934',
              'CD_037y': '912', 'CD_044y': '914', 'CD_036y': '950',
              'CD_092y': '964', 'CD_099y': '956', 'CD_054y': '976',
              'CD_093y': '948', 'CD_025y': '950', 'CD_034y': '970'}
ACTIVE_SHOES = {shoe for _,shoe,_,_ in LOOKS.values()} | set(BODY_SHOES.values())

# Only shared class models still need island-based shoe removal.
CUSTOM_STRIP_YMAX = {'CD_375a': .17, 'CD_375b': .17}

# ============================================================================
# Switch 2 Tegra/Ampere Block-Linear Swizzle + BNTX ASTC Codec
# ============================================================================

def deswizzle_sw2(data: bytes | bytearray, width: int, height: int, bw: int, bh: int, block_height_log2: int) -> bytes:
    nbx = (width + bw - 1) // bw
    nby = (height + bh - 1) // bh
    blk_h = 1 << block_height_log2
    bh_mask = blk_h - 1
    bh_shift = block_height_log2
    gobs_per_row = (nbx * 16 + 63) // 64
    gob_h = 8 * blk_h
    n_y = (nby + gob_h - 1) // gob_h
    needed = n_y * gobs_per_row * blk_h * 512
    buf = np.frombuffer(data, dtype=np.uint8)
    if len(buf) < needed:
        buf = np.pad(buf, (0, needed - len(buf)))
    ys, xs = np.mgrid[0:nby, 0:nbx]
    xb = xs * 16
    tile_y = ys >> (3 + bh_shift)
    gob_in_tile = (ys >> 3) & bh_mask
    gob_x = xb >> 6
    in_gob = ((xb & 0x20) << 3) | (((ys & 4) >> 2) << 7) | (((xb & 0x10) >> 4) << 6) | ((ys & 3) << 4)
    off = ((tile_y * gobs_per_row + gob_x) * blk_h + gob_in_tile) * 512 + in_gob
    idx = off[:, :, None] + np.arange(16, dtype=np.int64)[None, None, :]
    return buf[idx].tobytes()


def swizzle_sw2(linear_astc: bytes, width: int, height: int, bw: int, bh: int, block_height_log2: int) -> bytes:
    nbx = (width + bw - 1) // bw
    nby = (height + bh - 1) // bh
    blk_h = 1 << block_height_log2
    bh_mask = blk_h - 1
    bh_shift = block_height_log2
    gobs_per_row = (nbx * 16 + 63) // 64
    gob_h = 8 * blk_h
    n_y = (nby + gob_h - 1) // gob_h
    out_sz = n_y * gobs_per_row * blk_h * 512
    out = np.zeros(out_sz, dtype=np.uint8)
    src = np.frombuffer(linear_astc, dtype=np.uint8).reshape(nby, nbx, 16)
    ys, xs = np.mgrid[0:nby, 0:nbx]
    xb = xs * 16
    tile_y = ys >> (3 + bh_shift)
    gob_in_tile = (ys >> 3) & bh_mask
    gob_x = xb >> 6
    in_gob = ((xb & 0x20) << 3) | (((ys & 4) >> 2) << 7) | (((xb & 0x10) >> 4) << 6) | ((ys & 3) << 4)
    off = ((tile_y * gobs_per_row + gob_x) * blk_h + gob_in_tile) * 512 + in_gob
    idx = off[:, :, None] + np.arange(16, dtype=np.int64)[None, None, :]
    out[idx] = src
    return out.tobytes()


def mip_block_height_log2(mip_h: int, bh: int, base_bh_log2: int) -> int:
    nby = max(1, (mip_h + bh - 1) // bh)
    bhl = base_bh_log2
    while bhl > 0 and nby <= (8 << (bhl - 1)):
        bhl -= 1
    return bhl


def astc_encode_png(png_path: Path, bw: int, bh: int, srgb: bool, quality: str = '-medium') -> bytes:
    astc_path = png_path.with_suffix('.astc')
    mode = '-cs' if srgb else '-cl'
    cmd = [ASTCENC, mode, png_path, astc_path, f'{bw}x{bh}', quality, '-silent', '-j', '3']
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
    if res.returncode != 0 or not astc_path.exists():
        raise RuntimeError(f'astcenc failed ({res.returncode}): {res.stderr.decode(errors="replace")}')
    raw = astc_path.read_bytes()
    return raw[16:]


def astc_decode_bytes(linear_astc: bytes, w: int, h: int, bw: int, bh: int, srgb: bool) -> Image.Image:
    hdr = bytes([0x13, 0xAB, 0xA1, 0x5C, bw, bh, 1,
                 w & 0xFF, (w >> 8) & 0xFF, (w >> 16) & 0xFF,
                 h & 0xFF, (h >> 8) & 0xFF, (h >> 16) & 0xFF, 1, 0, 0])
    with tempfile.TemporaryDirectory() as td:
        ap = Path(td) / 't.astc'
        # Tiny footerless TGA mips are shorter than Pillow's footer seek.
        tp = Path(td) / 't.png'
        ap.write_bytes(hdr + linear_astc)
        mode = '-ds' if srgb else '-dl'
        subprocess.run([ASTCENC, mode, ap, tp, '-silent', '-j', '2'],
                       check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30)
        with Image.open(tp) as image:
            return image.convert('RGBA')


def bntx_find_brtis(buf: bytes | bytearray, bntx_start: int = 0) -> dict[str, dict]:
    b = buf
    nx_off = bntx_start + 0x20
    cnt = struct.unpack_from('<I', b, nx_off + 4)[0]
    arr_ptr = bntx_start + struct.unpack_from('<Q', b, nx_off + 8)[0]
    res = {}
    for i in range(cnt):
        bo = bntx_start + struct.unpack_from('<Q', b, arr_ptr + i * 8)[0]
        assert b[bo : bo + 4] == b'BRTI'
        mips = struct.unpack_from('<H', b, bo + 0x16)[0]
        fmt = struct.unpack_from('<I', b, bo + 0x1C)[0]
        w, h = struct.unpack_from('<II', b, bo + 0x24)
        bh_log2 = struct.unpack_from('<I', b, bo + 0x34)[0]
        img_sz = struct.unpack_from('<I', b, bo + 0x50)[0]
        nm_p = bntx_start + struct.unpack_from('<Q', b, bo + 0x60)[0]
        nl = struct.unpack_from('<H', b, nm_p)[0]
        nm = bytes(b[nm_p + 2 : nm_p + 2 + nl]).decode('utf-8', 'replace')
        mip_arr = bntx_start + struct.unpack_from('<Q', b, bo + 0x70)[0]
        mip_offs = [bntx_start + struct.unpack_from('<Q', b, mip_arr + m * 8)[0] for m in range(mips)]
        res[nm] = {
            'brti': bo, 'fmt': fmt, 'mips': mips, 'w': w, 'h': h,
            'img_sz': img_sz, 'bh_log2': bh_log2, 'mip_offs': mip_offs,
        }
    return res


def bntx_decode_img(buf: bytes | bytearray, tex_name: str, bntx_start: int = 0, mip: int = 0) -> Image.Image:
    info = bntx_find_brtis(buf, bntx_start)[tex_name]
    hi, lo = info['fmt'] >> 8, info['fmt'] & 0xFF
    bw, bh = (4, 4) if hi == 0x20 else ASTC_BLOCKS[hi]
    srgb = (lo == 6)
    mw, mh = max(1, info['w'] >> mip), max(1, info['h'] >> mip)
    bhl = mip_block_height_log2(mh, bh, info['bh_log2'])
    off = info['mip_offs'][mip]
    end = info['mip_offs'][mip + 1] if mip + 1 < info['mips'] else (info['mip_offs'][0] + info['img_sz'])
    lin = deswizzle_sw2(buf[off:end], mw, mh, bw, bh, bhl)
    if hi == 0x20:
        return Image.frombytes('RGBA', (mw, mh), lin, 'bcn', (7, 'BC7'))
    return astc_decode_bytes(lin, mw, mh, bw, bh, srgb)


def bntx_inject_img(buf: bytearray, bntx_start: int, tex_name: str, img_rgba: Image.Image,
                    quality: str = '-medium', binary_mip: bool = False):
    """Inject RGBA image + all mipmaps into an existing BNTX ASTC texture slot in-place.
    When binary_mip=True (for Chara_Skin binary R>=0.5 masks), lower mips preserve crisp
    high-contrast silhouette/lace without drifting below 0.5 at mid-distance.
    """
    info = bntx_find_brtis(buf, bntx_start)[tex_name]
    hi, lo = info['fmt'] >> 8, info['fmt'] & 0xFF
    bw, bh = ASTC_BLOCKS[hi]
    srgb = (lo == 6)
    w, h, mips, bh_log2 = info['w'], info['h'], info['mips'], info['bh_log2']
    base_img = img_rgba.convert('RGBA')
    if base_img.size != (w, h):
        base_img = base_img.resize((w, h), Image.Resampling.LANCZOS)

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        mip_paths = []
        normal_channels = base_img.split() if tex_name.endswith('_NM') else None
        for m in range(mips):
            mw, mh = max(1, w >> m), max(1, h >> m)
            if m == 0:
                mi = base_img
            else:
                if normal_channels is not None:
                    # Alpha holds the second slope, not opacity. Premultiplication
                    # during RGBA filtering would bend the first slope at seams.
                    mi = Image.merge('RGBA', [c.resize((mw, mh), Image.Resampling.LANCZOS)
                                              for c in normal_channels])
                else:
                    mi = base_img.resize((mw, mh), Image.Resampling.LANCZOS)
                if binary_mip:
                    arr = np.asarray(mi, dtype=np.uint8).copy()
                    r = np.where(arr[:, :, 0] >= 108, 255, 0).astype(np.uint8)
                    arr[:, :, 0] = r; arr[:, :, 1] = r; arr[:, :, 2] = r; arr[:, :, 3] = 255
                    mi = Image.fromarray(arr, 'RGBA')
            p_png = td_p / f'm{m}.png'
            mi.save(p_png)
            mip_paths.append((m, mw, mh, p_png))

        def _enc_one(args):
            m, mw, mh, p_png = args
            q = quality if m == 0 else '-fast'
            lin = astc_encode_png(p_png, bw, bh, srgb, quality=q)
            bhl = mip_block_height_log2(mh, bh, bh_log2)
            return m, swizzle_sw2(lin, mw, mh, bw, bh, bhl)

        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            for m, swz in ex.map(_enc_one, mip_paths):
                off = info['mip_offs'][m]
                end = info['mip_offs'][m + 1] if m + 1 < mips else (info['mip_offs'][0] + info['img_sz'])
                slot_len = end - off
                if len(swz) > slot_len:
                    raise RuntimeError(f'{tex_name} mip {m}: swz {len(swz)} > slot {slot_len}')
                buf[off : off + len(swz)] = swz
                if len(swz) < slot_len:
                    buf[off + len(swz) : end] = bytes(slot_len - len(swz))


# ============================================================================
# BFRES Helpers: ResDic, MatbHash, Geometry, Bounds, Tangent Basis
# ============================================================================

def bstr(buf: bytes | bytearray, off: int) -> str:
    n = struct.unpack_from('<H', buf, off)[0]
    return bytes(buf[off + 2 : off + 2 + n]).decode('utf-8', 'replace')


def resdic_bit(k: bytes, bit: int) -> int:
    b = bit >> 3
    if b >= len(k):
        return 0
    return (k[len(k) - 1 - b] >> (bit & 7)) & 1


def resdic_rebuild(buf: bytearray, dic_off: int, base_off: int = 0):
    cnt = struct.unpack_from('<I', buf, dic_off + 4)[0]
    n = cnt + 1
    keys: list[bytes] = [b'']
    for i in range(1, n):
        kp = base_off + struct.unpack_from('<Q', buf, dic_off + 8 + i * 16 + 8)[0]
        kl = struct.unpack_from('<H', buf, kp)[0]
        keys.append(bytes(buf[kp + 2 : kp + 2 + kl]))
    assert len(set(keys[1:])) == cnt, f'Duplicate ResDic keys at {dic_off:#x}'

    refb = [-1] + [0] * cnt
    L = [0] * n
    R = [0] * n
    for i in range(1, n):
        k = keys[i]
        prev, child = 0, L[0]
        while refb[prev] < refb[child]:
            prev = child
            child = R[child] if resdic_bit(k, refb[child]) else L[child]
        other = keys[child]
        ml = max(len(k), len(other))
        b = 0
        while b < ml * 8 and resdic_bit(k, b) == resdic_bit(other, b):
            b += 1
        refb[i] = b
        prev, child = 0, L[0]
        while refb[prev] < refb[child] and refb[child] < b:
            prev = child
            child = R[child] if resdic_bit(k, refb[child]) else L[child]
        if resdic_bit(k, b):
            L[i], R[i] = child, i
        else:
            L[i], R[i] = i, child
        if prev == 0 or resdic_bit(k, refb[prev]) == 0:
            L[prev] = i
        else:
            R[prev] = i

    for i in range(n):
        e = dic_off + 8 + i * 16
        struct.pack_into('<iHH', buf, e, refb[i], L[i], R[i])

    for i in range(1, n):
        k = keys[i]
        prev, child = 0, L[0]
        while refb[prev] < refb[child]:
            prev = child
            child = R[child] if resdic_bit(k, refb[child]) else L[child]
        assert child == i


def rebuild_all_dics(buf: bytearray, start: int, end: int, base_off: int = 0):
    pos = start
    while True:
        o = buf.find(b'_DIC', pos, end)
        if o < 0:
            break
        if (o - base_off) % 4 == 0:
            cnt = struct.unpack_from('<I', buf, o + 4)[0]
            if 1 <= cnt <= 2048 and o + 8 + (cnt + 1) * 16 <= end:
                kp1 = struct.unpack_from('<Q', buf, o + 8 + 16 + 8)[0]
                if 0 < base_off + kp1 < end - 2:
                    resdic_rebuild(buf, o, base_off)
        pos = o + 4


def crc32_ascii(s: str) -> int:
    return zlib.crc32(s.encode('ascii')) & 0xFFFFFFFF


def matb_rename_and_fix_hashes(matb: bytearray, old_model: str, new_model: str):
    assert len(old_model) == len(new_model)
    old_id = old_model.split('_', 1)[1]
    new_id = new_model.split('_', 1)[1]
    tail = 13
    delta = (zlib.crc32(old_model.encode('ascii') + bytes(tail)) ^
             zlib.crc32(new_model.encode('ascii') + bytes(tail))) & 0xFFFFFFFF
    count = struct.unpack_from('<I', matb, 4)[0]
    o = 8
    patched = 0
    for _ in range(count):
        cnt = o + 80
        np_, nt, no, ng = struct.unpack_from('<IIII', matb, cnt)
        p = cnt + 16
        for _ in range(np_):
            p += 36 + 4 * struct.unpack_from('<I', matb, p + 32)[0]
        for _ in range(nt):
            if matb[p + 52] == 0:
                e = matb.index(0, p + 4, p + 44)
                tname = bytes(matb[p + 4 : e]).decode('ascii')
                if tname.startswith(old_model + '_'):
                    new_tname = new_model + tname[len(old_model):]
                    matb[p + 4 : p + 4 + len(new_tname)] = new_tname.encode('ascii')
                    us = new_tname.rfind('_')
                    new_set = new_tname[:us]
                    old_set = new_set[:-len(new_id)] + old_id
                    a, bb = struct.unpack_from('<II', matb, p + 44)
                    assert bb == crc32_ascii(old_set)
                    struct.pack_into('<II', matb, p + 44, (a ^ delta) & 0xFFFFFFFF, crc32_ascii(new_set))
                    patched += 1
            p += 128
        o = p + 20 * no + 36 * ng
    assert patched > 0


def bfres_rename_model(bf: bytearray, old_model: str, new_model: str):
    assert len(old_model) == len(new_model)
    bntx_start = bf.find(b'BNTX')
    assert bntx_start > 0
    ob, nb = old_model.encode('ascii'), new_model.encode('ascii')
    for region_start, region_end, base in [(0, bntx_start, 0), (bntx_start, len(bf), bntx_start)]:
        pos = region_start
        while True:
            i = bf.find(ob, pos, region_end)
            if i < 0:
                break
            bf[i : i + len(nb)] = nb
            pos = i + len(nb)
        rebuild_all_dics(bf, region_start, region_end, base_off=base)


def pack_snorm10(v: np.ndarray, w2: int = 0) -> int:
    c = np.clip(np.round(v * 511.0), -511, 511).astype(np.int32)
    return ((int(w2) & 3) << 30) | ((int(c[2]) & 0x3FF) << 20) | ((int(c[1]) & 0x3FF) << 10) | (int(c[0]) & 0x3FF)


def unpack_snorm10(arr_u32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    def s10(u):
        x = (u & 0x3FF).astype(np.int32)
        return np.where(x >= 512, x - 1024, x).astype(np.float32) / 511.0
    v = np.stack([s10(arr_u32), s10(arr_u32 >> 10), s10(arr_u32 >> 20)], axis=1)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-8
    w2 = (arr_u32 >> 30).astype(np.int32)
    return v, w2


def get_bone_inv_bind(buf: bytes | bytearray, bone_name: str) -> np.ndarray | None:
    fmdl = struct.unpack_from('<Q', buf, 0x28)[0]
    fskl = struct.unpack_from('<Q', buf, fmdl + 0x18)[0]
    bone_arr = struct.unpack_from('<Q', buf, fskl + 0x10)[0]
    m2b_arr = struct.unpack_from('<Q', buf, fskl + 0x18)[0]
    inv_arr = struct.unpack_from('<Q', buf, fskl + 0x20)[0]
    bc, sc, rc = struct.unpack_from('<HHH', buf, fskl + 0x38)
    m2b = struct.unpack_from(f'<{sc + rc}H', buf, m2b_arr)
    for pi in range(sc):
        bi = m2b[pi]
        if bstr(buf, struct.unpack_from('<Q', buf, bone_arr + bi * 0x60)[0]) == bone_name:
            m34 = np.frombuffer(buf, dtype=np.float32, count=12, offset=inv_arr + pi * 48).reshape(3, 4)
            M = np.eye(4, dtype=np.float32)
            M[:3, :] = m34
            return M
    return None


def parse_bfres_all_lods(buf: bytes | bytearray):
    buf_info = struct.unpack_from('<Q', buf, 0xB0)[0]
    pool_off = struct.unpack_from('<Q', buf, buf_info + 8)[0]
    fmdl = struct.unpack_from('<Q', buf, 0x28)[0]
    fskl = struct.unpack_from('<Q', buf, fmdl + 0x18)[0]
    fvtx_arr = struct.unpack_from('<Q', buf, fmdl + 0x20)[0]
    fshp_arr = struct.unpack_from('<Q', buf, fmdl + 0x28)[0]
    nvtx, nshp, _ = struct.unpack_from('<HHH', buf, fmdl + 0x68)

    bone_arr = struct.unpack_from('<Q', buf, fskl + 0x10)[0]
    m2b_arr = struct.unpack_from('<Q', buf, fskl + 0x18)[0]
    bc, sc, rc = struct.unpack_from('<HHH', buf, fskl + 0x38)
    bones = [bstr(buf, struct.unpack_from('<Q', buf, bone_arr + i * 0x60)[0]) for i in range(bc)]
    m2b = list(struct.unpack_from(f'<{sc + rc}H', buf, m2b_arr))

    fvtxs = []
    for vi in range(nvtx):
        fv = fvtx_arr + vi * 0x58
        ap = struct.unpack_from('<Q', buf, fv + 0x08)[0]
        sp = struct.unpack_from('<Q', buf, fv + 0x38)[0]
        mem_off = struct.unpack_from('<I', buf, fv + 0x48)[0]
        na = buf[fv + 0x4C]
        vcnt = struct.unpack_from('<I', buf, fv + 0x50)[0]
        skin = struct.unpack_from('<H', buf, fv + 0x54)[0]
        stride = struct.unpack_from('<I', buf, sp)[0]
        attrs = {}
        for ai in range(na):
            np_a, fmt, boff, bidx = struct.unpack_from('<QIHH', buf, ap + ai * 0x10)
            attrs[bstr(buf, np_a)] = (fmt, boff, bidx)
        fvtxs.append({'file_off': pool_off + mem_off, 'stride': stride, 'v_cnt': vcnt, 'skin': skin, 'attrs': attrs})

    shapes = []
    for si in range(nshp):
        fs = fshp_arr + si * 0x60
        name = bstr(buf, struct.unpack_from('<Q', buf, fs + 0x08)[0])
        fv_ptr = struct.unpack_from('<Q', buf, fs + 0x10)[0]
        mesh_arr = struct.unpack_from('<Q', buf, fs + 0x18)[0]
        bone_ptr = struct.unpack_from('<Q', buf, fs + 0x20)[0]
        box_ptr = struct.unpack_from('<Q', buf, fs + 0x38)[0]
        rad_ptr = struct.unpack_from('<Q', buf, fs + 0x40)[0]
        bone_cnt = struct.unpack_from('<H', buf, fs + 0x58)[0]
        n_lods = buf[fs + 0x5B]
        vb = fvtxs[(fv_ptr - fvtx_arr) // 0x58]
        lods = []
        for li in range(n_lods):
            mo = mesh_arr + li * 0x38
            idx_mem, prim = struct.unpack_from('<II', buf, mo + 0x20)
            idx_fmt, idx_cnt = struct.unpack_from('<II', buf, mo + 0x28)
            fv0 = struct.unpack_from('<I', buf, mo + 0x30)[0]
            sub_cnt = struct.unpack_from('<H', buf, mo + 0x34)[0]
            fv1 = struct.unpack_from('<I', buf, mo + 0x38 + 0x30)[0] if li + 1 < n_lods else vb['v_cnt']
            if fv1 <= fv0 or fv1 > vb['v_cnt']:
                fv1 = vb['v_cnt']
            lods.append({
                'idx_off': pool_off + idx_mem, 'prim': prim, 'idx_fmt': idx_fmt,
                'idx_cnt': idx_cnt, 'first_v': fv0, 'end_v': fv1, 'sub_cnt': sub_cnt,
            })
        shapes.append({
            'name': name, 'fshp_off': fs, 'vb': vb, 'lods': lods,
            'bone_ptr': bone_ptr, 'bone_cnt': bone_cnt, 'box_ptr': box_ptr, 'rad_ptr': rad_ptr,
        })
    return bones, m2b, shapes


def read_lod_geom(buf: bytes | bytearray, sh: dict, li: int = 0):
    """Oracle-fixed BFRES geometry reader (supports 0x19/0x18/0x17/0x15/0x0b weights & U8x2/U8x4 indices)."""
    vb = sh['vb']
    ld = sh['lods'][li]
    nv = ld['end_v'] - ld['first_v']
    raw_v = np.frombuffer(buf, np.uint8, nv * vb['stride'], vb['file_off'] + ld['first_v'] * vb['stride']).reshape(nv, vb['stride'])
    attrs = vb['attrs']
    oP = attrs['_p0'][1]
    P = raw_v[:, oP : oP + 12].copy().view(np.float32).reshape(nv, 3)

    if '_n0' in attrs:
        nu = raw_v[:, attrs['_n0'][1] : attrs['_n0'][1] + 4].copy().view(np.uint32).ravel()
        N, _ = unpack_snorm10(nu)
    else:
        N = np.tile([0.0, 1.0, 0.0], (nv, 1)).astype(np.float32)

    if '_u0' in attrs and (attrs['_u0'][0] >> 8) == 0x12:
        oU = attrs['_u0'][1]
        UV = raw_v[:, oU : oU + 4].copy().view(np.float16).astype(np.float32).reshape(nv, 2)
    else:
        UV = np.zeros((nv, 2), np.float32)

    I_b = np.zeros((nv, 4), np.uint8)
    W_b = np.zeros((nv, 4), np.float32)
    if '_i0' in attrs and '_w0' in attrs:
        ifmt, oI, _ = attrs['_i0']
        wfmt_full, oW, _ = attrs['_w0']
        ihi, whi = ifmt >> 8, wfmt_full >> 8
        # U8x2 is 0x0903, U8x4 is 0x0b03, U8x1 is 0x0203
        n_idx = 2 if ihi == 0x09 else (1 if ihi == 0x02 else 4)
        I_b[:, :n_idx] = raw_v[:, oI : oI + n_idx]
        if whi == 0x19:  # float4
            W_b = raw_v[:, oW : oW + 16].copy().view(np.float32).reshape(nv, 4)
        elif whi == 0x18:  # float3
            W_b[:, :3] = raw_v[:, oW : oW + 12].copy().view(np.float32).reshape(nv, 3)
        elif wfmt_full == 0x1501:  # UNORM16x4, e.g. CD_351v
            np.divide(raw_v[:, oW:oW+8].view('<u2'), 65535.0, out=W_b)
        elif whi == 0x17:  # float2
            W_b[:, :2] = raw_v[:, oW : oW + 8].copy().view(np.float32).reshape(nv, 2)
        elif whi == 0x0b:  # unorm8x4
            W_b = raw_v[:, oW : oW + 4].astype(np.float32) / 255.0
        elif whi == 0x09:  # unorm8x2
            W_b[:, :2] = raw_v[:, oW : oW + 2].astype(np.float32) / 255.0
        else:
            W_b[:, 0] = 1.0
    elif '_i0' in attrs:
        I_b[:, 0] = raw_v[:, attrs['_i0'][1]]
        W_b[:, 0] = 1.0

    dt = {0: np.uint8, 1: np.uint16, 2: np.uint32}[ld['idx_fmt']]
    I_tri = np.frombuffer(buf, dt, ld['idx_cnt'], ld['idx_off']).reshape(-1, 3).astype(np.int64).copy()
    return P, N, UV, I_tri, I_b, W_b


def find_islands(I_tri: np.ndarray, n_v: int) -> list[list[int]]:
    par = list(range(n_v))
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for a, b, c in I_tri:
        ia, ib, ic = int(a), int(b), int(c)
        if ia == ib or ib == ic or ia == ic:
            continue
        ra, rb, rc = find(ia), find(ib), find(ic)
        if ra != rb:
            par[rb] = ra
        if ra != rc:
            par[rc] = ra
    comp = defaultdict(list)
    for ti, (a, b, c) in enumerate(I_tri):
        if a != b and b != c and a != c:
            comp[find(int(a))].append(ti)
    return list(comp.values())


def compute_smooth_tangents(P: np.ndarray, N: np.ndarray, UV: np.ndarray, I_tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute MikkTSpace-style smooth vertex tangents + handedness (1 or 3 for snorm10 W)."""
    nv = len(P)
    tan1 = np.zeros((nv, 3), np.float32)
    tan2 = np.zeros((nv, 3), np.float32)
    v0, v1, v2 = I_tri[:, 0], I_tri[:, 1], I_tri[:, 2]
    e1 = P[v1] - P[v0]
    e2 = P[v2] - P[v0]
    du1 = UV[v1, 0] - UV[v0, 0]; dv1 = UV[v1, 1] - UV[v0, 1]
    du2 = UV[v2, 0] - UV[v0, 0]; dv2 = UV[v2, 1] - UV[v0, 1]
    det = du1 * dv2 - du2 * dv1
    inv_d = np.where(np.abs(det) > 1e-8, 1.0 / np.where(np.abs(det) > 1e-8, det, 1.0), 0.0)
    sdir = (dv2[:, None] * e1 - dv1[:, None] * e2) * inv_d[:, None]
    tdir = (du1[:, None] * e2 - du2[:, None] * e1) * inv_d[:, None]
    for vi in (v0, v1, v2):
        np.add.at(tan1, vi, sdir)
        np.add.at(tan2, vi, tdir)
    # Gram-Schmidt orthogonalize T against N
    dot_nt = (N * tan1).sum(axis=1, keepdims=True)
    T = tan1 - N * dot_nt
    tn = np.linalg.norm(T, axis=1, keepdims=True)
    # Fallback tangent perpendicular to N where UV area is degenerate
    fb = np.cross(np.where(np.abs(N[:, 1:2]) < 0.9, np.array([[0.0, 1.0, 0.0]], np.float32), np.array([[1.0, 0.0, 0.0]], np.float32)), N)
    fb /= np.linalg.norm(fb, axis=1, keepdims=True) + 1e-8
    T = np.where(tn > 1e-5, T / np.where(tn > 1e-5, tn, 1.0), fb)
    handed = np.where((np.cross(N, T) * tan2).sum(axis=1) < 0.0, 3, 1).astype(np.int32)
    return T.astype(np.float32), handed


def split_vertices_by_region(
    P: np.ndarray, N: np.ndarray, I_tri: np.ndarray,
    I_b: np.ndarray, W_b: np.ndarray, tri_region: np.ndarray,
    region_uv_fn,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Duplicate vertices along material-region seams `(orig_v, region)` -> ZERO cross-quadrant UV bleed!"""
    vert_map: dict[tuple[int, int], int] = {}
    new_P, new_N, new_UV, new_Ib, new_Wb = [], [], [], [], []
    new_I = np.empty_like(I_tri)

    for ti in range(len(I_tri)):
        reg = int(tri_region[ti])
        for k in range(3):
            ov = int(I_tri[ti, k])
            key = (ov, reg)
            nv = vert_map.get(key)
            if nv is None:
                nv = len(new_P)
                vert_map[key] = nv
                new_P.append(P[ov])
                new_N.append(N[ov])
                new_UV.append(region_uv_fn(P[ov], N[ov], reg))
                new_Ib.append(I_b[ov])
                new_Wb.append(W_b[ov])
            new_I[ti, k] = nv

    P2 = np.asarray(new_P, np.float32)
    N2 = np.asarray(new_N, np.float32)
    UV2 = np.asarray(new_UV, np.float32)
    Ib2 = np.asarray(new_Ib, np.uint8)
    Wb2 = np.asarray(new_Wb, np.float32)
    # Hard invariant: verify 0 cross-quadrant triangles!
    q = (UV2[:, 0] >= 0.5).astype(np.int32) + 2 * (UV2[:, 1] >= 0.5).astype(np.int32)
    tq = q[new_I]
    cross = int(((tq[:, 0] != tq[:, 1]) | (tq[:, 1] != tq[:, 2])).sum())
    assert cross == 0, f'UV quadrant bleed detected: {cross} cross-quadrant triangles!'
    return P2, N2, UV2, new_I, Ib2, Wb2


# ============================================================================
# Part 1: AC_024 Multi-Bone Skinned Carrier Patching (Oracle-Exact Spec)
# ============================================================================

# AC_024 repurposed bone IDs & palette indices matching CD_023 foot chains:
#   L: Leg1=6 (no pal), Leg2=7 (pal 2), Foot=8 (pal 3), Toe=9 (pal 4)
#   R: Leg1=12 (no pal), Leg2=13 (pal 7), Foot=14 (pal 8), Toe=15 (pal 9)
AC_BONE_PAL = {
    'Jnt_L_Leg2': 2, 'Jnt_L_Foot': 3, 'Jnt_L_Toe': 4,
    'Jnt_R_Leg2': 7, 'Jnt_R_Foot': 8, 'Jnt_R_Toe': 9,
}
FOOT_CHAIN_NAMES = ('Jnt_L_Leg2', 'Jnt_L_Foot', 'Jnt_L_Toe', 'Jnt_R_Leg2', 'Jnt_R_Foot', 'Jnt_R_Toe')


def build_ac024_foot_carrier_template(cd023_buf: bytes, *, full_leg=False, sleeves=False) -> tuple[bytes, dict[int, np.ndarray]]:
    """Patch AC_024.bfres in-place so its FSKL carries L/R Leg1->Leg2->Foot->Toe
    matching CD_023's exact SRT/flags/inverse-bind matrices with zero GPU-pool shifts.
    """
    bf = bytearray(zstd.decompress((BASE_ROMFS / 'Character/AC/024/AC_024.bfres.zst').read_bytes()))

    # Read CD_023 source bone structs & inverse-bind matrices
    c_fmdl = struct.unpack_from('<Q', cd023_buf, 0x28)[0]
    c_fskl = struct.unpack_from('<Q', cd023_buf, c_fmdl + 0x18)[0]
    c_barr = struct.unpack_from('<Q', cd023_buf, c_fskl + 0x10)[0]
    c_m2b_a = struct.unpack_from('<Q', cd023_buf, c_fskl + 0x18)[0]
    c_inv_a = struct.unpack_from('<Q', cd023_buf, c_fskl + 0x20)[0]
    c_bc, c_sc, c_rc = struct.unpack_from('<HHH', cd023_buf, c_fskl + 0x38)
    c_m2b = struct.unpack_from(f'<{c_sc + c_rc}H', cd023_buf, c_m2b_a)
    c_bname_to_id = {
        bstr(cd023_buf, struct.unpack_from('<Q', cd023_buf, c_barr + bi * 0x60)[0]): bi
        for bi in range(c_bc)
    }
    c_bname_to_pi = {
        bstr(cd023_buf, struct.unpack_from('<Q', cd023_buf, c_barr + c_m2b[pi] * 0x60)[0]): pi
        for pi in range(c_sc)
    }

    # Verify AC_024 exact offsets
    fmdl = struct.unpack_from('<Q', bf, 0x28)[0]
    fskl = struct.unpack_from('<Q', bf, fmdl + 0x18)[0]
    bone_dic = struct.unpack_from('<Q', bf, fskl + 0x08)[0]
    bone_arr = struct.unpack_from('<Q', bf, fskl + 0x10)[0]
    inv_arr = struct.unpack_from('<Q', bf, fskl + 0x20)[0]
    assert fskl == 0x400 and bone_dic == 0x1e58 and bone_arr == 0x440 and inv_arr == 0x1918

    # The full garment carrier also follows the ribs, bust and upper arm.
    extra = [(10, 6, 5, 'Jnt_L_Leg1Twist'), (11, 7, 6, 'Jnt_L_Knee'),
             (16, 12, 10, 'Jnt_R_Leg1Twist'), (18, 13, 11, 'Jnt_R_Knee'),
             (24, 4, 16, 'Jnt_L_Bust'), (26, 4, 17, 'Jnt_R_Bust')] if full_leg else []
    append_pos = 0x868c
    new_name_ptrs: dict[str, int] = {}
    cur = append_pos
    for nm in (*FOOT_CHAIN_NAMES, *(row[3] for row in extra)):
        raw_nm = nm.encode('ascii')
        new_name_ptrs[nm] = cur
        struct.pack_into('<H', bf, cur, len(raw_nm))
        bf[cur + 2 : cur + 2 + len(raw_nm)] = raw_nm
        bf[cur + 2 + len(raw_nm)] = 0
        cur += 2 + len(raw_nm) + 1
        if cur % 2 == 1:
            bf[cur] = 0
            cur += 1
    assert cur < 0x9000
    assert struct.unpack_from('<I', bf, 0x80b0)[0] == 85
    assert struct.unpack_from('<I', bf, 0xd8)[0] == 0x5ec
    assert struct.unpack_from('<I', bf, 0x2f001c)[0] == 0x868c
    struct.pack_into('<I', bf, 0x80b0, 85+len(new_name_ptrs))
    struct.pack_into('<I', bf, 0xd8, 0x5ec + cur-append_pos)
    struct.pack_into('<I', bf, 0x2f001c, cur)

    # Helper to update FSKL _DIC entry for bone index bi (note: _DIC entries 1..55 match bone IDs 0..54!)
    def set_bone_name_ptr(bi: int, new_ptr: int):
        old_ptr = struct.unpack_from('<Q', bf, bone_arr + bi * 0x60)[0]
        struct.pack_into('<Q', bf, bone_arr + bi * 0x60, new_ptr)
        # Find exact matching key ptr in FSKL _DIC
        dcnt = struct.unpack_from('<I', bf, bone_dic + 4)[0]
        hit = 0
        for di in range(1, dcnt + 1):
            ko = bone_dic + 8 + di * 16 + 8
            if struct.unpack_from('<Q', bf, ko)[0] == old_ptr:
                struct.pack_into('<Q', bf, ko, new_ptr)
                hit += 1
        assert hit == 1, f'Expected 1 FSKL _DIC hit for bone {bi} ({old_ptr:#x}), got {hit}'

    # 2. Swap existing Jnt_L_Leg1 (50) <-> 6 and Jnt_R_Leg1 (52) <-> 12 so there are ZERO duplicate keys!
    for dst_bi, old_leg1_bi, leg1_name in [(6, 50, 'Jnt_L_Leg1'), (12, 52, 'Jnt_R_Leg1')]:
        p_cloth = struct.unpack_from('<Q', bf, bone_arr + dst_bi * 0x60)[0]
        p_leg1 = struct.unpack_from('<Q', bf, bone_arr + old_leg1_bi * 0x60)[0]
        assert bstr(bf, p_leg1) == leg1_name
        # Swap name ptrs in both bone array & _DIC
        struct.pack_into('<Q', bf, bone_arr + dst_bi * 0x60, p_leg1)
        struct.pack_into('<Q', bf, bone_arr + old_leg1_bi * 0x60, p_cloth)
        dcnt = struct.unpack_from('<I', bf, bone_dic + 4)[0]
        for di in range(1, dcnt + 1):
            ko = bone_dic + 8 + di * 16 + 8
            v = struct.unpack_from('<Q', bf, ko)[0]
            if v == p_cloth:
                struct.pack_into('<Q', bf, ko, p_leg1)
            elif v == p_leg1:
                struct.pack_into('<Q', bf, ko, p_cloth)
        # Move Leg1 user data cleanly to dst_bi, clear cloth metadata on old_leg1_bi
        ud_leg1 = bytes(bf[bone_arr + old_leg1_bi * 0x60 + 0x08 : bone_arr + old_leg1_bi * 0x60 + 0x18])
        uc_leg1 = struct.unpack_from('<H', bf, bone_arr + old_leg1_bi * 0x60 + 0x32)[0]
        bf[bone_arr + dst_bi * 0x60 + 0x08 : bone_arr + dst_bi * 0x60 + 0x18] = ud_leg1
        struct.pack_into('<H', bf, bone_arr + dst_bi * 0x60 + 0x32, uc_leg1)
        bf[bone_arr + old_leg1_bi * 0x60 + 0x08 : bone_arr + old_leg1_bi * 0x60 + 0x18] = bytes(16)
        struct.pack_into('<H', bf, bone_arr + old_leg1_bi * 0x60 + 0x32, 0)
        # Copy Leg1 parent=2 (Hip) and flags/SRT from CD_023
        c_bi = c_bname_to_id[leg1_name]
        struct.pack_into('<H', bf, bone_arr + dst_bi * 0x60 + 0x2A, 2)
        bf[bone_arr + dst_bi * 0x60 + 0x34 : bone_arr + dst_bi * 0x60 + 0x60] = (
            cd023_buf[c_barr + c_bi * 0x60 + 0x34 : c_barr + c_bi * 0x60 + 0x60]
        )

    # 3. Assign the 6 foot-chain joints L[7,8,9] (pal 2,3,4) & R[13,14,15] (pal 7,8,9)
    inv_bind_by_pal: dict[int, np.ndarray] = {}
    repurpose = [
        (7,  6,  2, 'Jnt_L_Leg2'),
        (8,  7,  3, 'Jnt_L_Foot'),
        (9,  8,  4, 'Jnt_L_Toe'),
        (13, 12, 7, 'Jnt_R_Leg2'),
        (14, 13, 8, 'Jnt_R_Foot'),
        (15, 14, 9, 'Jnt_R_Toe'),
    ]
    if full_leg:
        # Spine2, neck, clavicles and arm twists retain AC_024's binds.
        m2b = struct.unpack_from('<Q', bf, fskl+0x18)[0]
        for pi in (0, 14, 24, 25, 26, 27):
            matrix = np.eye(4,dtype=np.float32)
            matrix[:3] = np.frombuffer(bf,'<f4',12,inv_arr+48*pi).reshape(3,4)
            inv_bind_by_pal[pi] = matrix
        joints = [(6,1,'Jnt_L_Leg1'), (12,12,'Jnt_R_Leg1'), (2,13,'Jnt_C_Hip'),
                  (3,18,'Jnt_C_Spine1')]
        if sleeves:
            # The carrier has unweighted Arm1/Arm2 nodes in the correct
            # hierarchy. Give them four unused mantle palette entries.
            joints.extend([(43,19,'Jnt_L_Arm1'), (45,20,'Jnt_L_Arm2'),
                           (47,21,'Jnt_R_Arm1'), (49,22,'Jnt_R_Arm2')])
        for bi, pi, name in joints:
            old = struct.unpack_from('<H',bf,m2b+2*pi)[0]
            struct.pack_into('<h',bf,bone_arr+96*old+0x2c,-1)
            struct.pack_into('<H',bf,m2b+2*pi,bi)
            struct.pack_into('<H',bf,bone_arr+96*bi+0x2c,pi)
            pos = c_inv_a + c_bname_to_pi[name]*48
            bf[inv_arr+48*pi:inv_arr+48*(pi+1)] = cd023_buf[pos:pos+48]
            matrix = np.eye(4,dtype=np.float32)
            matrix[:3] = np.frombuffer(cd023_buf,'<f4',12,pos).reshape(3,4)
            inv_bind_by_pal[pi] = matrix
        repurpose.extend(extra)
    for bi, par_bi, pal_i, nm in repurpose:
        set_bone_name_ptr(bi, new_name_ptrs[nm])
        bo = bone_arr + bi * 0x60
        # Clear stale cloth user-data pointers (+0x08..+0x17) and count (+0x32)
        bf[bo + 0x08 : bo + 0x18] = bytes(16)
        struct.pack_into('<H', bf, bo + 0x32, 0)
        # Set parent bone index (+0x2A), keep smooth index (+0x2C) intact
        struct.pack_into('<H', bf, bo + 0x2A, par_bi)
        assert struct.unpack_from('<H', bf, bo + 0x2C)[0] == pal_i
        # Copy flags + SRT (+0x34..+0x5f) from CD_023
        c_bi = c_bname_to_id[nm]
        bf[bo + 0x34 : bo + 0x60] = cd023_buf[c_barr + c_bi * 0x60 + 0x34 : c_barr + c_bi * 0x60 + 0x60]
        # Copy exact 48-byte smooth inverse-bind matrix from CD_023
        c_pi = c_bname_to_pi[nm]
        inv_bytes = cd023_buf[c_inv_a + c_pi * 48 : c_inv_a + c_pi * 48 + 48]
        bf[inv_arr + pal_i * 48 : inv_arr + pal_i * 48 + 48] = inv_bytes
        m34 = np.frombuffer(inv_bytes, dtype=np.float32).reshape(3, 4).copy()
        M = np.eye(4, dtype=np.float32)
        M[:3, :] = m34
        inv_bind_by_pal[pal_i] = M

    if sleeves:
        # Garments do not follow toes. Keep both within the 24-bone shadow list.
        del inv_bind_by_pal[4], inv_bind_by_pal[9]

    # 4. Rebuild FSKL _DIC
    resdic_rebuild(bf, bone_dic, base_off=0)
    return bytes(bf), inv_bind_by_pal


def compute_smooth_bounds(
    P: np.ndarray, I_tri: np.ndarray, I_b: np.ndarray, W_b: np.ndarray,
    inv_bind_by_pal: dict[int, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, float]:
    """Oracle-verified exact BFRES smooth-skinning bounds:
    collect `invBind[pal] * P` for EVERY nonzero weight influence of every indexed vertex!
    """
    used_v = np.unique(I_tri.ravel())
    pts_list = []
    Ph = np.concatenate([P[used_v], np.ones((len(used_v), 1), np.float32)], axis=1)
    Ib_u = I_b[used_v]
    Wb_u = W_b[used_v]
    for slot in range(Wb_u.shape[1]):
        m = Wb_u[:, slot] > 1e-6
        if not m.any():
            continue
        pals = Ib_u[m, slot]
        pts_m = Ph[m]
        for pal in np.unique(pals):
            pm = (pals == pal)
            M = inv_bind_by_pal[int(pal)]
            pts_list.append((pts_m[pm] @ M.T)[:, :3])
    all_q = np.concatenate(pts_list, axis=0)
    bmin = all_q.min(axis=0)
    bmax = all_q.max(axis=0)
    center = 0.5 * (bmin + bmax)
    extent = 0.5 * (bmax - bmin)
    radius = float(np.linalg.norm(all_q - center[None, :], axis=1).max())
    return center.astype(np.float32), extent.astype(np.float32), radius


# ============================================================================
# Part 2: Footwear materials
# ============================================================================

# Label, upper, sole, trim, lining. Keep the lightest value for small details;
# unlike a metallic shader, the colour separation survives diffuse lighting.
PALETTES = {
    '910': ('Crimson Cross', (142, 34, 53), (66, 22, 34), (213, 166, 102), (37, 28, 38)),
    '912': ('Ivory Bow', (217, 199, 173), (87, 59, 56), (184, 137, 82), (137, 65, 78)),
    '914': ('Gilded Thorn', (45, 36, 59), (109, 27, 48), (201, 156, 95), (167, 33, 57)),
    '916': ('Night Orchid', (90, 41, 85), (54, 33, 53), (206, 159, 113), (36, 27, 46)),
    '918': ('Claret', (49, 34, 45), (100, 26, 44), (194, 147, 95), (119, 36, 54)),
    '920': ('Raven', (35, 31, 42), (126, 27, 45), (206, 167, 109), (108, 42, 61)),
    '922': ('Cocoa T-Bar', (67, 43, 39), (42, 31, 30), (193, 153, 94), (124, 82, 63)),
    '924': ('Silver Spat', (189, 186, 200), (68, 60, 73), (127, 121, 144), (225, 217, 218)),
    '926': ('Garnet', (139, 39, 54), (72, 27, 34), (207, 156, 94), (52, 27, 36)),
    '928': ('Midnight Lace', (42, 39, 53), (102, 28, 48), (186, 144, 101), (96, 56, 90)),
    '930': ('Wingtip', (42, 37, 48), (54, 36, 41), (181, 147, 105), (154, 127, 112)),
    '932': ('Tulip', (140, 61, 81), (69, 33, 51), (215, 169, 117), (215, 143, 143)),
    '946': ('Iris Wings', (76,47,112), (47,34,59), (221,176,121), (206,122,159)),
    '948': ('Lilac Fan', (155,127,173), (55,36,66), (228,211,184), (43,32,58)),
    '950': ('Berry Tart', (225,205,177), (77,44,43), (189,131,79), (157,46,74)),
    '952': ('Red Crest', (144,38,39), (51,32,33), (219,166,96), (39,34,41)),
    '954': ('Paper Swan', (213,204,184), (52,64,77), (198,158,101), (79,114,162)),
    '956': ('Snowlight', (67,103,155), (45,48,69), (195,205,220), (236,228,211)),
    '958': ('Peach Heart', (226,159,139), (114,67,58), (186,120,78), (249,227,190)),
    '960': ('Damask Rose', (105,35,52), (57,25,32), (207,159,104), (212,109,133)),
    '962': ('Jade Edge', (24,68,65), (29,43,41), (209,166,97), (77,136,109)),
    '964': ('Sapphire Guard', (34,51,80), (30,29,43), (200,154,95), (122,90,52)),
    '966': ('Ivy Tower', (35,77,66), (34,32,35), (195,148,91), (141,96,60)),
    '968': ('Ash Flame', (43,39,45), (71,22,26), (210,146,92), (176,41,55)),
    '970': ('Crane', (217,203,184), (68,45,41), (205,148,83), (180,47,35)),
    '972': ('Moon Quill', (87,49,86), (50,30,54), (206,206,215), (156,158,186)),
    '974': ('Ruby Ribbon', (222,201,176), (101,43,44), (204,147,84), (166,39,50)),
    '976': ('Amber Lapel', (73,47,36), (44,35,31), (218,162,84), (165,101,46)),
    '934': ('Rose Tea', (159, 82, 94), (79, 44, 51), (241, 218, 184), (91, 35, 58)),
    '936': ('Crystal Court', (123, 155, 183), (46, 54, 82), (231, 226, 201), (55, 76, 131)),
    '938': ('Strawberry Milk', (222, 193, 171), (92, 61, 55), (113, 38, 55), (178, 65, 81)),
    '940': ('Peacock', (24, 66, 77), (32, 35, 46), (225, 179, 101), (54, 116, 115)),
    '942': ('Velvet Cascade', (50, 41, 73), (37, 29, 44), (198, 158, 98), (171, 132, 153)),
    '944': ('Saddle Oxford', (75, 45, 35), (39, 30, 29), (185, 133, 85), (208, 185, 144)),
}


def make_shoe_atlas(code: str) -> Image.Image:
    """Paint broad value changes and seams in the same local Y/Z space as region_uv."""
    _, upper, sole, trim, lining = PALETTES[code]
    atlas = Image.new('RGBA', (1024, 1024))
    atlas.paste(sole + (255,), (512, 0, 1024, 512))
    atlas.paste(trim + (255,), (0, 512, 512, 1024))
    atlas.paste(lining + (255,), (512, 512, 1024, 1024))
    # Soft painted shadows at the heel and welt, not procedural normal noise.
    axis = (np.arange(512, dtype=np.float32) + 0.5) / 1024 - 0.25
    y, z = axis[:, None] / 0.85, axis[None, :] / 0.65
    tone = 0.87 + 0.13 * np.clip(y / 0.042, 0, 1) + 0.06 * np.clip(z / 0.14, -1, 1)
    rgb = tone[:, :, None] * np.asarray(upper, np.float32)
    if code == '920':
        # Dark on dark chevron: a pink oval at the toe reads as an opening.
        seam = z - .122 - .42*y
        rgb[seam > 0] *= .68
        rgb[np.abs(seam) < .0016] = trim
    atlas.paste(Image.fromarray(rgb.astype(np.uint8)), (0, 0))
    return atlas


def fill_constant_astc(buf: bytearray, start: int, name: str, rgba: tuple[int, ...]):
    """ASTC LDR void-extent blocks are identical at every tile address and mip."""
    info = bntx_find_brtis(buf, start)[name]
    assert info['fmt'] == 0x3401 and info['img_sz'] % 16 == 0
    block = bytes.fromhex('fc fd ff ff ff ff ff ff') + struct.pack('<4H', *(c * 257 for c in rgba))
    off = info['mip_offs'][0]
    buf[off:off + info['img_sz']] = block * (info['img_sz'] // 16)


def _cloth_atlas(buf, start):
    """Repartition AC_024's three ASTC 8x8 images without moving BNTX data.

    Reserve smaller MU and NM maps for the stitch relief and a double-width
    colour/alpha chart, keeping the original mip count and relocations.
    """
    textures = bntx_find_brtis(buf,start)
    offset = textures['AC_024_BC']['mip_offs'][0]
    end = textures['AC_024_NM']['mip_offs'][0]+textures['AC_024_NM']['img_sz']
    for suffix,width,height in (('BC',2048,1024),('MU',1024,256),('NM',1024,256)):
        info = textures['AC_024_'+suffix]
        bo = info['brti']
        pointers = start + struct.unpack_from('<Q',buf,bo+0x70)[0]
        base = offset
        log = mip_block_height_log2(height,8,4)
        struct.pack_into('<II',buf,bo+0x24,width,height)
        struct.pack_into('<I',buf,bo+0x34,log)
        for mip in range(info['mips']):
            w,h = max(1,width>>mip),max(1,height>>mip)
            block = 1 << mip_block_height_log2(h,8,log)
            struct.pack_into('<Q',buf,pointers+8*mip,offset-start)
            offset += ((w+31)//32)*((h+64*block-1)//(64*block))*block*512
        struct.pack_into('<I',buf,bo+0x50,offset-base)
    if offset > end:
        raise ValueError('Garment atlas exceeds the carrier image pool')
    buf[offset:end] = bytes(end-offset)


def region_uv(p: np.ndarray, n: np.ndarray, reg: int) -> tuple[float, float]:
    """Keep projected colour coordinates away from atlas seams."""
    du = float(np.clip(p[2] * 0.65, -0.16, 0.16))
    dv = float(np.clip(p[1] * 0.85, -0.16, 0.16))
    return (0.25 + 0.5 * (reg & 1) + du, 0.25 + 0.5 * (reg >> 1) + dv)


# ============================================================================
# Part 3: Skinned footwear geometry
# ============================================================================

def skin_weights_for_pos(P: np.ndarray, side: str, z_toe_hinge: float = 0.058, y_ankle_hinge: float = 0.105) -> tuple[np.ndarray, np.ndarray]:
    """Compute smooth, anatomically accurate Foot + Toe + Leg2 skin weights in AC_024 palette space."""
    p_leg2 = AC_BONE_PAL[f'Jnt_{side}_Leg2']
    p_foot = AC_BONE_PAL[f'Jnt_{side}_Foot']
    p_toe  = AC_BONE_PAL[f'Jnt_{side}_Toe']
    n = len(P)
    Ib = np.zeros((n, 4), np.uint8)
    Wb = np.zeros((n, 4), np.float32)

    # Smooth transition across toe flex zone (z = 0.042..0.076) and ankle cuff (y = 0.095..0.135)
    w_toe = np.clip((P[:, 2] - (z_toe_hinge - 0.016)) / 0.034, 0.0, 1.0)
    w_toe = w_toe * w_toe * (3.0 - 2.0 * w_toe)
    # Heel / sole stays 100% Foot below z_toe_hinge - 0.016
    w_leg2 = np.clip((P[:, 1] - (y_ankle_hinge - 0.012)) / 0.036, 0.0, 1.0)
    w_leg2 = w_leg2 * w_leg2 * (3.0 - 2.0 * w_leg2)
    # Toe and Leg2 are mutually exclusive regions
    w_toe = np.where(P[:, 1] > 0.085, 0.0, w_toe)
    w_leg2 = np.where(P[:, 2] > 0.045, 0.0, w_leg2)
    w_foot = np.clip(1.0 - w_toe - w_leg2, 0.0, 1.0)
    s = w_foot + w_toe + w_leg2
    w_foot /= s; w_toe /= s; w_leg2 /= s

    for i in range(n):
        pairs = []
        if w_foot[i] > 1e-4: pairs.append((p_foot, float(w_foot[i])))
        if w_toe[i]  > 1e-4: pairs.append((p_toe,  float(w_toe[i])))
        if w_leg2[i] > 1e-4: pairs.append((p_leg2, float(w_leg2[i])))
        pairs.sort(key=lambda x: -x[1])
        tot = sum(w for _, w in pairs)
        for k, (bi, w) in enumerate(pairs[:4]):
            Ib[i, k] = bi
            Wb[i, k] = w / tot
    return Ib, Wb


def make_needle_heel_geometry(hx: float, hz: float, y_top: float, side: str, n_seg: int = 12,
                              shaft_reg: int = 0, tip_reg: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a crisp, unmistakably slender curved stiletto needle heel + metallic gold heel tip."""
    # Tapered sculptural stiletto curve (flares cleanly into heel cup at top, razor-slim 5mm needle at bottom!)
    levels = [
        (y_top,         0.0145, 0.0175,  0.002),
        (y_top * 0.78,  0.0092, 0.0108, -0.001),
        (y_top * 0.50,  0.0062, 0.0072, -0.003),
        (0.011,         0.0052, 0.0058, -0.004),
        (0.000,         0.0050, 0.0055, -0.004),
    ]
    P, N, tris, regs = [], [], [], []
    rings = []
    for yv, rx, rz, zoff in levels:
        ring = []
        for k in range(n_seg):
            ang = 2.0 * np.pi * k / n_seg
            dx, dz = math.cos(ang), math.sin(ang)
            ring.append(len(P))
            P.append([hx + dx * rx, yv, hz + zoff + dz * rz])
            N.append([dx, 0.0, dz])
        rings.append(ring)
    for r in range(len(rings) - 1):
        rg = tip_reg if r >= len(rings) - 2 else shaft_reg
        for k in range(n_seg):
            kn = (k + 1) % n_seg
            a, b, c, d = rings[r][k], rings[r + 1][k], rings[r + 1][kn], rings[r][kn]
            tris.append((a, b, c)); regs.append(rg)
            tris.append((a, c, d)); regs.append(rg)
    # Bottom cap
    bc_i = len(P)
    P.append([hx, 0.0, hz - 0.004])
    N.append([0.0, -1.0, 0.0])
    for k in range(n_seg):
        kn = (k + 1) % n_seg
        tris.append((bc_i, rings[-1][kn], rings[-1][k])); regs.append(tip_reg)

    P_a = np.asarray(P, np.float32)
    N_a = np.asarray(N, np.float32)
    I_a = np.asarray(tris, np.int64)
    # Enforce outward winding
    e1 = P_a[I_a[:, 1]] - P_a[I_a[:, 0]]
    e2 = P_a[I_a[:, 2]] - P_a[I_a[:, 0]]
    fn = np.cross(e1, e2)
    avg_n = N_a[I_a[:, 0]] + N_a[I_a[:, 1]] + N_a[I_a[:, 2]]
    flip = (fn * avg_n).sum(axis=1) < 0
    I_a[flip] = I_a[flip][:, [0, 2, 1]]

    Ib = np.zeros((len(P_a), 4), np.uint8)
    Wb = np.zeros((len(P_a), 4), np.float32)
    Ib[:, 0] = AC_BONE_PAL[f'Jnt_{side}_Foot']
    Wb[:, 0] = 1.0
    return P_a, N_a, I_a, Ib, Wb, np.asarray(regs, np.int32)


def _stitch_maps(stitches):
    """Match the dress shader's packed slopes and low-sheen green channel."""
    coverage = np.asarray(stitches, dtype='f') / 255
    # Turn a flat run of satin fill into a raised rim, not a shiny plate.
    # Each atlas region is a separate UV island. Don't light the packing cuts.
    dv, du = np.gradient(coverage)
    dv[127:129] = 0
    du[128:, 511:513] = 0
    normal = np.empty((*coverage.shape, 4), 'u1')
    normal[..., :3] = np.rint(128 - 84*du)[..., None]
    normal[..., 3] = np.rint(128 + 84*dv)
    mask = np.empty_like(normal)
    mask[..., 0] = 0
    mask[..., 1] = np.rint(coverage * 32 + 48*np.hypot(du, dv))
    mask[..., 2:] = 255
    return Image.fromarray(normal), Image.fromarray(mask)


def write_skinned_ac_shoe(
    new_name: str,
    carrier_bf: bytes,
    inv_bind_by_pal: dict[int, np.ndarray],
    lods_geom: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    tex_bc: Image.Image,
    *, matb: bytes | None = None, shadow_lods=None, cloth_maps: tuple[Image.Image, Image.Image] | None = None,
):
    """Pack one skinned garment with all visible LODs and a matching shadow."""
    assert len(new_name) == 6 and new_name.startswith('AC_')
    bf = bytearray(carrier_bf)
    if matb is None:
        matb = zstd.decompress((BASE_ROMFS / 'Character/AC/024/AC_024.matb.zst').read_bytes())
    mb = bytearray(matb)

    _, palette, shapes = parse_bfres_all_lods(bf)
    used_bones = sorted(palette[i] for i in inv_bind_by_pal)
    vis_sh = next(s for s in shapes if 'Shadow' not in s['name'])
    shd_sh = next(s for s in shapes if 'Shadow' in s['name'])

    # --- 1. Fill Visible Shape (5 LODs, 4-influence stride 48) ---
    vb = vis_sh['vb']
    stride = vb['stride']
    attrs = vb['attrs']
    oW, oP, oN, oT, oI, oU, oC = (
        attrs['_w0'][1], attrs['_p0'][1], attrs['_n0'][1], attrs['_t0'][1],
        attrs['_i0'][1], attrs['_u0'][1], attrs['_c0'][1],
    )
    dress_color = bytes((128, 51, 0, 255))  # CD_405a / CD_025 dress vertex channels
    box_cursor = vis_sh['box_ptr']
    for li, ld in enumerate(vis_sh['lods']):
        v_budget = ld['end_v'] - ld['first_v']
        t_budget = ld['idx_cnt'] // 3
        chosen = None
        for cand in lods_geom[min(li, len(lods_geom) - 1):]:
            if len(cand[0]) <= v_budget and len(cand[3]) <= t_budget:
                chosen = cand
                break
        if chosen is None:
            raise RuntimeError(f'{new_name} LOD{li} exceeds budget ({v_budget}v / {t_budget}t)! Never truncate!')
        P_l, N_l, UV_l, I_l, Ib_l, Wb_l = chosen
        T_l, hand_l = compute_smooth_tangents(P_l, N_l, UV_l, I_l)

        for v in range(len(P_l)):
            at = vb['file_off'] + (ld['first_v'] + v) * stride
            struct.pack_into('<ffff', bf, at + oW, float(Wb_l[v,0]), float(Wb_l[v,1]), float(Wb_l[v,2]), float(Wb_l[v,3]))
            struct.pack_into('<fff', bf, at + oP, float(P_l[v,0]), float(P_l[v,1]), float(P_l[v,2]))
            struct.pack_into('<I', bf, at + oN, pack_snorm10(N_l[v], 0))
            struct.pack_into('<I', bf, at + oT, pack_snorm10(T_l[v], int(hand_l[v])))
            bf[at + oI : at + oI + 4] = bytes(Ib_l[v])
            bf[at + oU : at + oU + 4] = np.array([UV_l[v,0], UV_l[v,1]], dtype=np.float16).tobytes()
            bf[at + oC : at + oC + 4] = dress_color

        assert ld['idx_fmt'] == 1
        flat_i = I_l.ravel().astype(np.uint16)
        padded = np.zeros(ld['idx_cnt'], dtype=np.uint16)
        padded[:len(flat_i)] = flat_i
        bf[ld['idx_off'] : ld['idx_off'] + ld['idx_cnt'] * 2] = padded.tobytes()

        # Update exact FSHP submesh + whole-mesh AABB & bounding radius for this LOD
        ctr, ext, rad = compute_smooth_bounds(P_l, I_l, Ib_l, Wb_l, inv_bind_by_pal)
        n_boxes = ld['sub_cnt'] + 1  # submesh boxes + 1 whole-LOD box (AC_024 has 1 submesh -> 2 boxes/LOD)
        for _ in range(n_boxes):
            struct.pack_into('<ffffff', bf, box_cursor,
                             float(ctr[0]), float(ctr[1]), float(ctr[2]),
                             float(ext[0]), float(ext[1]), float(ext[2]))
            box_cursor += 24
        struct.pack_into('<f', bf, vis_sh['rad_ptr'] + li * 4, rad)

    # Update FSHP[0] sorted bone ID list (+0x20, count @ +0x58)
    assert len(used_bones) <= min(vis_sh['bone_cnt'],shd_sh['bone_cnt'])
    for k, bid in enumerate(used_bones):
        struct.pack_into('<H', bf, vis_sh['bone_ptr'] + k * 2, bid)
    struct.pack_into('<H', bf, vis_sh['fshp_off'] + 0x58, len(used_bones))

    # --- 2. Fill ShadowModel Shape (1 LOD, 2-influence float2 `0x1705` + U8x2 `0x0903`) ---
    svb = shd_sh['vb']
    sld = shd_sh['lods'][0]
    sv_budget = sld['end_v'] - sld['first_v']
    st_budget = sld['idx_cnt'] // 3
    # Pick highest-detail LOD that fits ShadowModel cleanly WITHOUT truncation!
    shd_geom = None
    for cand in (lods_geom if shadow_lods is None else shadow_lods):
        if len(cand[0]) <= sv_budget and len(cand[3]) <= st_budget:
            shd_geom = cand
            break
    if shd_geom is None:
        raise RuntimeError(f'{new_name} ShadowModel exceeds budget ({sv_budget}v / {st_budget}t)!')
    Ps, Ns, _, Is, Ibs, Wbs = shd_geom
    sattrs = svb['attrs']
    soP, soW, soI = sattrs['_p0'][1], sattrs['_w0'][1], sattrs['_i0'][1]
    s_stride = svb['stride']
    # Renormalize top-2 weights for 2-influence shadow vertex buffer
    W2 = Wbs[:, :2].copy()
    ws = W2.sum(axis=1, keepdims=True)
    W2 = np.where(ws > 1e-6, W2 / np.where(ws > 1e-6, ws, 1.0), np.array([[1.0, 0.0]], np.float32))
    for v in range(len(Ps)):
        at = svb['file_off'] + (sld['first_v'] + v) * s_stride
        struct.pack_into('<fff', bf, at + soP, float(Ps[v,0]), float(Ps[v,1]), float(Ps[v,2]))
        struct.pack_into('<ff', bf, at + soW, float(W2[v,0]), float(W2[v,1]))
        bf[at + soI : at + soI + 2] = bytes(Ibs[v, :2])

    assert sld['idx_fmt'] == 1
    s_flat = Is.ravel().astype(np.uint16)
    s_pad = np.zeros(sld['idx_cnt'], dtype=np.uint16)
    s_pad[:len(s_flat)] = s_flat
    bf[sld['idx_off'] : sld['idx_off'] + sld['idx_cnt'] * 2] = s_pad.tobytes()

    s_ctr, s_ext, s_rad = compute_smooth_bounds(Ps, Is, Ibs[:, :2], W2, inv_bind_by_pal)
    sb_cur = shd_sh['box_ptr']
    for _ in range(sld['sub_cnt'] + 1):
        struct.pack_into('<ffffff', bf, sb_cur,
                         float(s_ctr[0]), float(s_ctr[1]), float(s_ctr[2]),
                         float(s_ext[0]), float(s_ext[1]), float(s_ext[2]))
        sb_cur += 24
    struct.pack_into('<f', bf, shd_sh['rad_ptr'], s_rad)
    for k, bid in enumerate(used_bones):
        struct.pack_into('<H', bf, shd_sh['bone_ptr'] + k * 2, bid)
    struct.pack_into('<H', bf, shd_sh['fshp_off'] + 0x58, len(used_bones))

    bntx_start = bf.find(b'BNTX')
    if cloth_maps is not None:
        normal, mask = cloth_maps
        if tex_bc.size != (2048,1024) or normal.size != (1024,256) or mask.size != normal.size:
            raise ValueError('Garment colour, normal and sheen charts do not match the carrier')
        _cloth_atlas(bf,bntx_start)
        bntx_inject_img(bf, bntx_start, 'AC_024_NM', normal)
        bntx_inject_img(bf, bntx_start, 'AC_024_MU', mask)
    else:
        fill_constant_astc(bf, bntx_start, 'AC_024_MU', (0, 0, 255, 255))
        fill_constant_astc(bf, bntx_start, 'AC_024_NM', (128, 128, 128, 128))
    bntx_inject_img(bf, bntx_start, 'AC_024_BC', tex_bc, quality='-medium')

    # --- 4. Rename AC_024 -> new_name in BFRES + BNTX + MATB ---
    bfres_rename_model(bf, 'AC_024', new_name)
    matb_rename_and_fix_hashes(mb, 'AC_024', new_name)

    code = new_name.split('_', 1)[1]
    out_dir = OUT_ROMFS / 'Character' / 'AC' / code
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f'{new_name}.bfres.zst').write_bytes(zstd.compress(bytes(bf)))
    (out_dir / f'{new_name}.matb.zst').write_bytes(zstd.compress(bytes(mb)))
    print(f'  Built {new_name} (LOD0: {len(lods_geom[0][0])}v/{len(lods_geom[0][3])}t, Shadow: {len(Ps)}v/{len(Is)}t)')


# ============================================================================
# Part 4: Binary-Threshold Stocking Masks (Calibrated to Chara_Skin.bfsha!)
# ============================================================================

def build_binary_stocking_masks():
    original = zstd.decompress((BASE_ROMFS / 'Graphics/Textures/character_default.bntx.zst').read_bytes())
    bntx = hosiery.write_masks(sys.modules[__name__], original)

    out_p = OUT_ROMFS / 'Graphics' / 'Textures' / 'character_default.bntx.zst'
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(zstd.compress(bytes(bntx)))
    print(f'  Wrote {out_p} ({out_p.stat().st_size:,} bytes)')


def compute_linear_preblend_rgba(skin_rgb: tuple[int, int, int], alpha: float, tint_rgb: tuple[int, int, int]) -> tuple[int, int, int, int]:
    """Exact Chara_Skin.bfsha linear-space preblend (`powf(rgb/255, 2.2)`)."""
    out = []
    for s, t in zip(skin_rgb, tint_rgb):
        sl = (s / 255.0) ** 2.2
        tl = (t / 255.0) ** 2.2
        bl = (1.0 - alpha) * sl + alpha * tl
        out.append(int(round(np.clip(bl, 0.0, 1.0) ** (1.0 / 2.2) * 255.0)))
    return (out[0], out[1], out[2], 255)


# ============================================================================
# Part 5: Surgical Shoe + Ankle-Wrap Strip & Cape Removal on Female CD Models
# ============================================================================

def model_compatibility_info(mid: str, ref_invs: dict[str, np.ndarray]) -> tuple[bool, bool]:
    """Return skeleton compatibility and whether the body has a usable forefoot."""
    kind, code = mid.split('_', 1)
    src = BASE_ROMFS / 'Character' / kind / code / f'{mid}.bfres.zst'
    if not src.exists():
        return False, False
    buf = zstd.decompress(src.read_bytes())
    for bn, ref_m in ref_invs.items():
        m = get_bone_inv_bind(buf, bn)
        if m is None or float(np.abs(m - ref_m).max()) > 2e-3:
            return False, False
    _, _, shapes = parse_bfres_all_lods(buf)
    body = next((s for s in shapes if '_Body' in s['name'] and 'Shadow' not in s['name']), None)
    if body is None:
        return True, False
    P, _, _, _, _, _ = read_lod_geom(buf, body, 0)
    fp = P[(P[:, 0] > 0.01) & (P[:, 1] < 0.14)]
    # CD_375a/b and CD_034y have ankles but no forefoot under the original boot.
    has_bare = len(fp) >= 25 and float(fp[:, 2].max()) >= 0.080
    return True, has_bare

def pitch_model(buf, bones, m2b, shapes):
    # Keep continuous socks and leggings on the same deformation as the foot.
    # A vertex buffer can be shared by several shapes; pitch it only once.
    visited = set()
    for sh in shapes:
        vb = sh['vb']
        attrs, stride, start = vb['attrs'], vb['stride'], vb['file_off']
        if start in visited or '_i0' not in attrs:
            continue
        visited.add(start)
        positions = np.ndarray((vb['v_cnt'],3), '<f4', buffer=buf, offset=start+attrs['_p0'][1], strides=(stride,4))
        indices = np.ndarray(vb['v_cnt'], 'u1', buffer=buf, offset=start+attrs['_i0'][1], strides=(stride,))
        lower = np.zeros(256, bool)
        for index, bi in enumerate(m2b[:256]):
            lower[index] = any(tag in bones[bi] for tag in ('Leg2', 'Foot', 'Toe', 'Ankle'))
        fit = lower[indices] & (positions[:,1] < .245) & (positions[:,2] < .077)
        if not fit.any():
            continue
        p = positions[fit]
        vectors = {}
        for attr in ('_n0','_t0'):
            if attr in attrs and attrs[attr][0] >> 8 == 0x0e:
                view = np.ndarray(vb['v_cnt'], '<u4', buffer=buf, offset=start+attrs[attr][1], strides=(stride,))
                vec, w = unpack_snorm10(view[fit])
                vectors[attr] = (vec, w, view)
        couture_shoes.raise_arch(p, vectors.get('_n0',(None,))[0], vectors.get('_t0',(None,))[0])
        positions[fit] = p
        for vec, w, view in vectors.values():
            xyz = np.rint(np.clip(vec,-1,1)*511).astype(np.int32).astype(np.uint32) & 1023
            view[fit] = (w.astype(np.uint32)<<30) | (xyz[:,2]<<20) | (xyz[:,1]<<10) | xyz[:,0]


def patch_female_cd_model(mid: str, strip_shoes: bool = True,
                          has_bare_feet: bool = True,
                          shoe: str | None = None, *, base_layer=None) -> bool:
    boot_cover = couture_shoes.cover_height(shoe)
    riding_boot = boot_cover > .40
    kind, code = mid.split('_', 1)
    src = BASE_ROMFS / 'Character' / kind / code / f'{mid}.bfres.zst'
    if not src.exists():
        return False
    buf = bytearray(zstd.decompress(src.read_bytes()))
    bones, m2b, shapes = parse_bfres_all_lods(buf)
    if mid in PERSONAL:
        wardrobe.fit(sys.modules[__name__], buf, code, bones, m2b, shapes, shoe, base_layer=base_layer)
        out = OUT_ROMFS / src.relative_to(BASE_ROMFS)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(zstd.compress(buf))
        return True
    y_cut = CUSTOM_STRIP_YMAX.get(mid, 0.185)
    killed_total = 0

    for sh in shapes:
        nm = sh['name']

        # Only hide skin below the shortest shaft shared by every outfit.
        if strip_shoes and (has_bare_feet or boot_cover) and '_Body' in nm and 'Shadow' not in nm:
            if boot_cover:
                # Only for bodies fully covered by a closed shaft in every outfit.
                # Leave the transition well inside the boot, below the knee.
                for li, ld in enumerate(sh['lods']):
                    p, _, _, triangles, _, _ = read_lod_geom(buf, sh, li)
                    hidden = p[triangles, 1].max(axis=1) < boot_cover
                    dtype = (np.uint8, np.uint16, np.uint32)[ld['idx_fmt']]
                    faces = np.frombuffer(buf, dtype, ld['idx_cnt'], ld['idx_off']).reshape(-1, 3)
                    faces[hidden] = 0
                    killed_total += int(hidden.sum())
                continue
            vb = sh['vb']
            if '_p0' in vb['attrs'] and '_i0' in vb['attrs'] and '_w0' in vb['attrs']:
                oP = vb['attrs']['_p0'][1]
                stride = vb['stride']
                P0, _, _, _, Ib0, Wb0 = read_lod_geom(buf, sh, 0)
                dom0 = [bones[m2b[p]] if p < len(m2b) else '' for p in Ib0[np.arange(len(P0)), Wb0.argmax(axis=1)]]
                heel_pts = P0[(P0[:, 1] < 0.06) & (P0[:, 2] < 0.015) & np.array(['Foot' in d for d in dom0])]
                if len(heel_pts) > 5 and float(heel_pts[:, 1].min()) < 0.036:
                    lift_amt = max(0.0, 0.052 - float(heel_pts[:, 1].min()))
                    for li in range(len(sh['lods'])):
                        ld = sh['lods'][li]
                        Pl, _, _, _, _, _ = read_lod_geom(buf, sh, li)
                        for side_s in (1.0, -1.0):
                            fm = (Pl[:, 0] * side_s > 0.01) & (Pl[:, 1] < 0.15)
                            if not fm.any():
                                continue
                            z_min, z_max = float(Pl[fm, 2].min()), float(Pl[fm, 2].max())
                            z_ball = z_min + 0.65 * (z_max - z_min)
                            for vi in np.nonzero(fm)[0]:
                                p = Pl[vi]
                                s = max(0.0, min(1.0, (z_ball - p[2]) / max(1e-4, z_ball - z_min)))
                                s = s * s * (3.0 - 2.0 * s)
                                t = max(0.0, min(1.0, (0.15 - p[1]) / 0.08))
                                dy = lift_amt * s * t
                                if dy > 1e-4:
                                    at = vb['file_off'] + (ld['first_v'] + int(vi)) * stride + oP + 4
                                    struct.pack_into('<f', buf, at, float(p[1] + dy))
            # Narrow the forefoot progressively inside a closed toe box. Keep the
            # topology intact: deleting whole triangles leaves a jagged opening.
            for ld in sh['lods']:
                pos = np.ndarray((ld['end_v'] - ld['first_v'], 3), '<f4', buffer=buf,
                                 offset=vb['file_off'] + ld['first_v'] * vb['stride'] + vb['attrs']['_p0'][1],
                                 strides=(vb['stride'], 4))
                mask = (pos[:, 1] < 0.080) & (pos[:, 2] > 0.058)
                x, y, z = pos[mask].T
                t = np.clip((z - 0.058) / 0.052, 0.0, 1.0)
                t *= t * (3 - 2 * t)
                pos[mask, 0] = x + (np.copysign(0.083, x) - x) * (0.38 * t)
                pos[mask, 1] = y + (0.024 - y) * (0.75 * t)
                pos[mask, 2] = z - 0.45 * np.maximum(z - 0.096, 0.0)
            continue
        # Strip old shoes AND stray ankle wraps/cuffs (e.g. CD_024 grey ankle bandages!) cleanly
        if strip_shoes and any(tag in nm for tag in ('_Dress', '_Suit', '_Jewel', 'ShadowModel')) and 'Keep' not in nm:
            for li, ld in enumerate(sh['lods']):
                if ld['prim'] != 3 or ld['idx_cnt'] == 0:
                    continue
                P, _, _, I_tri, I_b, W_b = read_lod_geom(buf, sh, li)
                if len(P) == 0:
                    continue
                dom_slot = W_b.argmax(axis=1)
                dom_pal = I_b[np.arange(len(P)), dom_slot]
                dom_name = [bones[m2b[p]] if p < len(m2b) else '' for p in dom_pal]
                islands = find_islands(I_tri, len(P))
                kill_tris = set()
                for tis in islands:
                    vs = np.unique(I_tri[tis].ravel())
                    ys = P[vs, 1]
                    has_foot = any(('Foot' in dom_name[v] or 'Toe' in dom_name[v]) for v in vs)
                    has_leg2 = any('Leg2' in dom_name[v] for v in vs)
                    has_cloth = any('Cloth' in dom_name[v] for v in vs)
                    treatment = legwear.classify(mid, nm, P[vs], {dom_name[v] for v in vs})
                    if treatment == 'join':
                        # Retain the original stocking above the vamp. For boots,
                        # bury the join in the shaft instead of cropping the shin.
                        limit = boot_cover - .022 if boot_cover else (0.083 if has_bare_feet else 0.156)
                        kill_tris.update(t for t in tis if P[I_tri[t], 1].max() < limit)
                        continue
                    if treatment == 'drop':
                        kill_tris.update(tis)
                        continue
                    if treatment == 'keep':
                        continue
                    if riding_boot and has_leg2 and not has_cloth and ys.min() < 0.40 and ys.max() < 0.495:
                        # Original shin plates otherwise break through the new shaft.
                        kill_tris.update(tis)
                        continue
                    # 1. Foot/Toe shoe islands below y_cut
                    if has_foot:
                        if ys.max() <= y_cut + 0.015:
                            kill_tris.update(tis)
                        else:
                            for ti in tis:
                                a, b_, c = int(I_tri[ti, 0]), int(I_tri[ti, 1]), int(I_tri[ti, 2])
                                if max(P[a, 1], P[b_, 1], P[c, 1]) < 0.085 and any(('Foot' in dom_name[v] or 'Toe' in dom_name[v]) for v in (a, b_, c)):
                                    kill_tris.add(ti)
                    # 2. Stray Leg2 ankle wraps/cuffs/straps (minY < 0.165, maxY <= 0.185) on bare-foot outfits
                    elif has_leg2 and not has_cloth and ys.min() < 0.165 and ys.max() <= max(0.185, y_cut):
                        if has_bare_feet or mid in CUSTOM_STRIP_YMAX:
                            kill_tris.update(tis)
                    # 3. Boot tassels/cuffs on custom boot-strip outfits (e.g. Tiara CD_025)
                    elif (has_leg2 or has_cloth) and mid in CUSTOM_STRIP_YMAX and ys.max() <= y_cut and ys.min() < 0.28:
                        kill_tris.update(tis)

                if kill_tris:
                    dtype = (np.uint8, np.uint16, np.uint32)[ld['idx_fmt']]
                    faces = np.frombuffer(buf, dtype, ld['idx_cnt'], ld['idx_off']).reshape(-1, 3)
                    faces[list(kill_tris)] = 0
                    killed_total += len(kill_tris)

    if strip_shoes:
        pitch_model(buf, bones, m2b, shapes)
    if strip_shoes or killed_total:
        out_dir = OUT_ROMFS / 'Character' / kind / code
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / f'{mid}.bfres.zst').write_bytes(zstd.compress(bytes(buf)))
        return True
    return False


# ============================================================================
# Part 6: AssetTable.bin Patcher (Complete Coverage, 4-Slot Safe, Skin-Matched)
# ============================================================================

def patch_asset_table(ref_invs: dict[str, np.ndarray]):
    """Layer shoe assignments over LightSkin, preserving native sock/tattoo records."""
    print('=== Patching GameData/AssetTable.bin (layered on LightSkin) ===')
    src_at = LIGHTSKIN_AT if LIGHTSKIN_AT.exists() else (BASE_ROMFS / 'GameData/AssetTable.bin')
    raw = src_at.read_bytes()
    orig_fsz, old_ds, old_nr, old_nl = struct.unpack_from('<IIII', raw, 0)
    assert orig_fsz == len(raw)
    old_r0 = 0x20 + old_ds
    old_l0 = old_r0 + old_nr * 8
    old_sb = old_l0 + old_nl * 8

    data = bytearray(raw[0x20 : 0x20 + old_ds])
    rels = list(struct.unpack_from(f'<{old_nr}Q', raw, old_r0))
    rel_set = set(rels)
    labels_raw = raw[old_l0:old_sb]
    str_pool = bytearray(raw[old_sb:])

    def ptr_val(off: int):
        return struct.unpack_from('<Q', data, off)[0] if off in rel_set else None

    def read_str_at(v: int | None):
        if v is None or 0x20 + v < old_sb or 0x20 + v >= len(raw):
            return None
        s0 = 0x20 + v - old_sb
        e = str_pool.index(0, s0)
        return bytes(str_pool[s0:e]).decode('utf-8', 'replace')

    def condition_groups(rec: int) -> list[list[str]]:
        p = ptr_val(rec + 0x28)
        if p is None or p >= old_ds - 16:
            return []
        ng = struct.unpack_from('<H', data, rec + 0x20)[0]
        if p + ng * 16 > old_ds:
            return []
        out = []
        for g in range(ng):
            gc = struct.unpack_from('<H', data, p + g * 16)[0]
            gp = ptr_val(p + g * 16 + 8)
            if gp is not None and gp + gc * 8 <= old_ds:
                group = []
                for k in range(gc):
                    s = read_str_at(ptr_val(gp + k * 8))
                    if s:
                        group.append(s)
                out.append(group)
        return out

    def read_conds(rec: int) -> list[str]:
        return [s for group in condition_groups(rec) for s in group]

    str_cache: dict[str, int] = {}
    for key_s in ['Heels']:
        idx = str_pool.find(key_s.encode('utf-8') + b'\x00')
        assert idx >= 0
        str_cache[key_s] = idx

    def intern_str(s: str) -> int:
        if s not in str_cache:
            off = len(str_pool)
            str_pool.extend(s.encode('utf-8') + b'\x00')
            str_cache[s] = off
        return str_cache[s]

    str_ptr_relocs: dict[int, int] = {}
    for ro in rels:
        v = struct.unpack_from('<Q', data, ro)[0]
        if v >= old_ds:
            str_ptr_relocs[ro] = (0x20 + v) - old_sb

    def set_str_ptr(data_off: int, s: str):
        soff = intern_str(s)
        if data_off not in rel_set:
            rel_set.add(data_off)
            rels.append(data_off)
        str_ptr_relocs[data_off] = soff

    def accessories(rec: int) -> list[str]:
        old_cnt = struct.unpack_from('<H', data, rec + 0x98)[0]
        old_p = ptr_val(rec + 0xa0)
        existing: list[str] = []
        if old_p is not None and old_p < old_ds and 1 <= old_cnt <= 16:
            for k in range(old_cnt):
                s = read_str_at(ptr_val(old_p + k * 8))
                if s:
                    existing.append(s)
        return existing

    table = next(at for at, name in struct.iter_unpack('<II', labels_raw)
                 if read_str_at(old_sb - 0x20 + name) == 'アセットテーブル')
    start = ptr_val(table + 0x28)
    count = struct.unpack_from('<H', data, table + 0x12)[0]
    rows = range(start, start + count * 0x180, 0x180)

    # Snapshot stock head slots before either pass writes garments. A later
    # body variant can inherit from another outfit, not just a head-only row.
    head_layers = []
    for o in rows:
        if not ptr_val(o + 0xa0):
            continue
        items = [s for s in accessories(o) if s.endswith('(Jnt_C_Head)')]
        if items:
            for group in condition_groups(o):
                if group:
                    head_layers.append((o, set(group), items))

    def inherited_head(rec: int) -> list[str]:
        if ptr_val(rec + 0x40) is not None:
            return []
        groups = condition_groups(rec)
        if not groups:
            return []
        # Match each OR branch separately. Never give a shared class the
        # head of its first wearer. An explicit null is itself a match.
        def resolve(group):
            active = set(group)
            return next((items for o, required, items in reversed(head_layers)
                         if o < rec and required <= active), [])

        first = resolve(groups[0])
        if any(resolve(group) != first for group in groups[1:]):
            raise ValueError(f'Conflicting inherited head slots at {rec:#x}')
        return first

    def append_garments(rec: int, entries: list[str]) -> bool:
        existing = accessories(rec)
        if not any(s.endswith('(Jnt_C_Head)') for s in existing):
            existing = inherited_head(rec) + existing
        if any(e.startswith('AC_9') for e in existing):
            return False
        if len(existing) + len(entries) > 4:
            return False
        new_list = existing + entries
        while len(data) % 8 != 0:
            data.append(0)
        arr_off = len(data)
        data.extend(bytes(len(new_list) * 8))
        for k, s in enumerate(new_list):
            set_str_ptr(arr_off + k * 8, s)
        struct.pack_into('<HH', data, rec + 0x98, len(new_list), 8)
        struct.pack_into('<Q', data, rec + 0xa0, arr_off)
        if (rec + 0xa0) not in rel_set:
            rel_set.add(rec + 0xa0)
            rels.append(rec + 0xa0)
        elif (rec + 0xa0) in str_ptr_relocs:
            del str_ptr_relocs[rec + 0xa0]
        return True

    # Cache model compatibility & bare-foot status
    compat_cache: dict[str, tuple[bool, bool]] = {}
    def get_compat(mid: str) -> tuple[bool, bool]:
        if mid not in compat_cache:
            compat_cache[mid] = model_compatibility_info(mid, ref_invs)
        return compat_cache[mid]

    # Skin is a colour at +0x118. Zero-alpha body rows inherit it from
    # the head record. Never borrow another character's colour for those.
    jp_to_aid = {aid[4:]: aid for aid in LOOKS}
    def owner(o):
        conds = read_conds(o)
        named = {c for c in conds if c in LOOKS}
        if len(named) == 1:
            return next(iter(named))
        if named:
            return None
        name = read_str_at(ptr_val(o+8)) or ''
        head = read_str_at(ptr_val(o+0x40)) or ''
        # A location name on a generic clerk or an age-double is not a personal outfit.
        if head.startswith('HD_') and not head[3:6].isdigit():
            return None
        # An equipment preview can contain a possessive name without showing its owner.
        matches = [a for jp,a in jp_to_aid.items() if jp in name and jp + 'の' not in name]
        return matches[0] if len(matches) == 1 and '変装' not in name else None

    source = (BASE_ROMFS / 'GameData/AssetTable.bin').read_bytes()
    stock = memoryview(source)[0x20:0x20+old_ds]
    converted = {}
    inherited = {}
    for o in rows:
        at = o + 0x118
        before, after = bytes(stock[at:at+4]), bytes(data[at:at+4])
        if not after[3]:
            continue
        aid = owner(o)
        head = read_str_at(ptr_val(o+0x40)) or ''
        if before != after and head.startswith('HD_'):
            converted[head[:6], before] = after
        if aid and head and not read_str_at(ptr_val(o+0x30)):
            later = any(s in ('3部', '３部') for s in read_conds(o))
            inherited.setdefault((aid,later), tuple(after[:3]))

    # Some exhibition, event and weapon presets repeat the original skin
    # explicitly. Match the same head family AND exact stock tone, never a
    # generic placeholder who happens to wear the same costume.
    synced = 0
    for o in rows:
        at = o + 0x118
        head = read_str_at(ptr_val(o+0x40)) or ''
        key = (head[:6], bytes(stock[at:at+4]))
        name = read_str_at(ptr_val(o+8)) or ''
        if any(tag in name for tag in ('シルエット','変装','プリレンダ','彩度下げ')):
            continue
        if head in evening.COSMETICS and '回想' not in name:
            for offset, colour in zip((0x12c, 0x130), evening.COSMETICS[head]):
                if data[o+offset+3]:
                    data[o+offset:o+offset+3] = bytes.fromhex(colour)
        if key in converted and data[at:at+4] == key[1] and owner(o):
            data[at:at+3] = converted[key][:3]
            synced += 1
    print(f'  Matched {synced} explicit event/preset tones to LightSkin')
    def skin_for(o, aid):
        at = o + 0x118
        if data[at+3]:
            return tuple(data[at:at+3])
        label = read_str_at(ptr_val(o+8)) or ''
        later = any(s in ('3部','３部') for s in read_conds(o)) or '5年後' in label
        return inherited.get((aid,later), inherited.get((aid,False)))

    preview = {}

    preset_by_name: dict[str, int] = {}
    for o in rows:
        nm = read_str_at(ptr_val(o + 0x08))
        cd = read_str_at(ptr_val(o + 0x30))
        if nm and cd and not nm.startswith('>'):
            preset_by_name[nm] = o

    touched_recs: set[int] = set()
    models_to_strip: dict[str, bool] = {}  # mid -> has_bare_feet
    styles_by_model: dict[str, set[str]] = defaultdict(set)
    model_default_shoe: dict[str, str] = {}
    patched_shoes = 0
    patched_tights = 0
    primary = {}

    def apply_style_to_rec(rec: int, aid: str | None, fallback_shoe: str = '920'):
        nonlocal patched_shoes, patched_tights
        if rec in touched_recs:
            return
        cd_raw = read_str_at(ptr_val(rec + 0x30))
        if not cd_raw or not cd_raw.startswith(('CD_', 'BD_')):
            return
        base_m = cd_raw.split('(')[0].strip()
        if base_m in STOCK_BODIES or base_m == 'CD_351v':
            return
        if base_m in ('CD_Invisible', 'CD_023w', 'CD_023p', 'CD_022w', 'CD_113w') or '#' in base_m:
            return
        ok_skel, has_bare = get_compat(base_m)
        if not ok_skel:
            return  # Automatically skips dragon CD_528 and any incompatible skeleton!

        own = owner(rec)
        # Explicit character conditions take priority over a borrowed body.
        # Never infer a tint from a shared model or the first person in an OR list.
        wearer = own or DEFAULTS.get(base_m) or aid
        sh_id, tights = fallback_shoe, None
        if wearer:
            _, sh_id, tights, _ = LOOKS[wearer]
        sh_id = BODY_SHOES.get(base_m, sh_id)
        outfit = read_str_at(ptr_val(rec+8)) or ''
        if base_m in PERSONAL:
            tights = hosiery.preset(base_m[3:]) if base_m in NATIVE else None
            # Every edition has a complete foot, including boot-only sources.
            if not wearer and base_m[:-1] in DEFAULTS and base_m not in BODY_SHOES:
                sh_id = LOOKS[DEFAULTS[base_m[:-1]]][1]
        elif base_m in legwear.TALL and sh_id not in couture_shoes.TALL_BOOTS:
            sh_id = '928'
        elif not has_bare:
            if sh_id not in couture_shoes.BOOT_CODES:
                sh_id = '918'
        elif base_m.startswith('BD_') and sh_id in couture_shoes.BOOT_CODES:
            sh_id = '922'
        # The later unmasked Orhel and Leda's dancer previews borrow
        # shared bodies. Retain their own heads, not the other wearers'.
        if base_m == 'CD_009' and own == 'AID_オルヘル':
            custom = 'CD_021x'
        elif base_m == 'CD_381b' and own == 'AID_レダ':
            custom = 'CD_023y'
        else:
            custom = None
        if custom:
            set_str_ptr(rec+0x30, custom)
        garment = custom or base_m
        entries = [f'AC_{sh_id}(Jnt_C_Head)']
        for garments in (skirt_panels.BY_MODEL, veil.BY_MODEL, fitted.BY_MODEL):
            if garment in garments:
                entries.append(f'AC_{garments[garment]}(Jnt_C_Head)')
        if not append_garments(rec, entries):
            if garment in PERSONAL:
                raise ValueError(f'No garment slots: {base_m} at {rec:#x}')
            return
        touched_recs.add(rec)
        models_to_strip[base_m] = has_bare
        styles_by_model[base_m].add(sh_id)
        model_default_shoe.setdefault(base_m, sh_id)
        if own and DEFAULTS.get(base_m) == own and 'デフォルト衣装' in read_conds(rec):
            primary[own] = sh_id
        set_str_ptr(rec + 0xd8, 'Heels')
        patched_shoes += 1

        if base_m in PERSONAL:
            skin_rgb = hosiery.LIGHTSKIN_RGB[base_m[3:]]
        else:
            skin_rgb = skin_for(rec, own)
        cur_tat = read_str_at(ptr_val(rec + 0xc8))
        applied = None
        if base_m in legwear.CONTINUE and (base_m in NATIVE or base_m not in PERSONAL):
            tights = ('Crew', 1.0, legwear.CONTINUE[base_m])
        if (tights and skin_rgb and not cur_tat and (base_m in NATIVE or
                (own and '変装' not in outfit and 'シルエット' not in outfit and base_m.startswith('CD_')
                 and (base_m not in legwear.SOCK_MODELS or base_m in legwear.CONTINUE)
                 and base_m != 'CD_381b' and legwear.uses_make(BASE_ROMFS, base_m)))):
            kind, opacity, tint = tights
            rgba = compute_linear_preblend_rgba(skin_rgb, opacity, tint)
            set_str_ptr(rec + 0xc8, hosiery.NAMES[kind])
            data[rec + 0xd0 : rec + 0xd4] = bytes(rgba)
            patched_tights += 1
            applied = (kind, opacity, tint)
        if skin_rgb and (base_m not in preview or 'デフォルト衣装' in read_conds(rec)):
            preview[base_m] = (skin_rgb, applied)

    # Pass 1: Named female personal records + presets + Trickster clown-shoe records
    for o in rows:
        conds = read_conds(o)
        aid = owner(o) or next((c for c in conds if c in LOOKS), None)
        if aid is not None:
            apply_style_to_rec(o, aid)
            for c in conds:
                if c in preset_by_name:
                    apply_style_to_rec(preset_by_name[c], aid)
        else:
            cd_raw = read_str_at(ptr_val(o + 0x30)) or ''
            if cd_raw.startswith(('CD_375a', 'CD_375b')):
                apply_style_to_rec(o, None, fallback_shoe='920')

    for po in preset_by_name.values():
        person = owner(po)
        if person:
            apply_style_to_rec(po, person)

    # Shared models also need their footwear in NPC, disguise and event rows.
    extra_covered = 0
    for o in rows:
        if o in touched_recs:
            continue
        cd_raw = read_str_at(ptr_val(o + 0x30)) or ''
        base_m = cd_raw.split('(')[0].strip()
        if base_m in models_to_strip:
            apply_style_to_rec(o, None, fallback_shoe=model_default_shoe[base_m])
            if o not in touched_recs:
                raise ValueError(f'Missing footwear on stripped model {base_m} at {o:#x}')
            extra_covered += 1

    expected = {aid: look[1] for aid, look in LOOKS.items()}
    if primary != expected or len(set(primary.values())) != len(expected):
        raise ValueError(f'Personal outfit coverage mismatch: {expected.items() - primary.items()}')
    print(f'  Verified {len(primary)} distinct personal shoes on default outfit conditions')
    # Each personal costume has parallel unclassed / default / hub
    # branches. Remove just the trailing default requirement, preserving
    # chapter and mask selectors and the ordering of later story overrides.
    # Shorten the branch, not its pooled terms (shared by other records).
    for rec in touched_recs:
        groups = condition_groups(rec)
        if (read_str_at(ptr_val(rec+0x30)) or '').split('(')[0].strip() in ('CD_021','CD_021x','CD_009'):
            # The stock senior disguise supplies a body but no accessory
            # reset. Keep it from inheriting the ordinary garment and shoes.
            for j, group in enumerate(groups):
                if 'AID_オルヘル' not in group:
                    continue
                branch = ptr_val(rec+0x28)+16*j
                terms = [tag for tag in group if tag != 'デフォルト衣装']
                terms.append('!AID_老オルヘル')
                pos = len(data)
                data.extend(bytes(8*len(terms)))
                struct.pack_into('<H',data,branch,len(terms))
                struct.pack_into('<Q',data,branch+8,pos)
                for k, tag in enumerate(terms):
                    set_str_ptr(pos+8*k,tag)
            continue
        for j, group in enumerate(groups):
            if (group and group[0] in LOOKS and group[-1] == 'デフォルト衣装'
                    and group[:-1]+['JID_無職'] in groups):
                struct.pack_into('<H', data, ptr_val(rec+0x28)+16*j, len(group)-1)

    # Rebuild AssetTable binary cleanly
    while len(data) % 8 != 0:
        data.append(0)
    new_ds = len(data)
    new_nr = len(rels)
    new_r0 = 0x20 + new_ds
    new_l0 = new_r0 + new_nr * 8
    new_sb = new_l0 + old_nl * 8
    for ro, soff in str_ptr_relocs.items():
        struct.pack_into('<Q', data, ro, (new_sb - 0x20) + soff)

    new_fsz = new_sb + len(str_pool)
    hdr = bytearray(raw[:0x20])
    struct.pack_into('<IIII', hdr, 0, new_fsz, new_ds, new_nr, old_nl)
    out_bytes = bytes(hdr) + bytes(data) + struct.pack(f'<{new_nr}Q', *rels) + labels_raw + bytes(str_pool)
    assert len(out_bytes) == new_fsz

    out_p = OUT_ROMFS / 'GameData' / 'AssetTable.bin'
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes(out_bytes)
    print(f'  Patched {patched_shoes} shoe records (+{extra_covered} extra shared-model records) & {patched_tights} linear-calibrated tights records -> {out_p} ({new_fsz:,} bytes)')
    print(f'  Fitted {len(models_to_strip)} models; {sum(not v for v in models_to_strip.values())} boot-only')
    # Shared models must fit the shortest boot, or the open shoe if worn.
    shoes = {mid: min(styles, key=lambda s: (couture_shoes.cover_height(s),s))
             for mid,styles in styles_by_model.items()}
    return models_to_strip, shoes, preview

# ============================================================================
# Part 7: Offline silhouette and palette checks
# ============================================================================

def rasterize_scene(prims: list, yaw_deg: float, pitch_deg: float, W: int, H: int,
                    y_range: tuple[float, float], x_center: float = 0.0, zoom: float = 1.0) -> np.ndarray:
    """Fast pure-NumPy perspective/ortho-hybrid Z-buffered renderer with Phong specular highlight."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32)
    R = Rx @ Ry

    ymid = 0.5 * (y_range[0] + y_range[1])
    span = (y_range[1] - y_range[0]) / zoom
    scale = (H * 0.90) / max(1e-4, span)

    img = np.full((H, W, 3), [30, 33, 40], np.float32)
    zbuf = np.full((H, W), -1e9, np.float32)

    L1 = np.array([0.45, 0.72, 0.53], np.float32); L1 /= np.linalg.norm(L1)
    L2 = np.array([-0.60, 0.35, 0.72], np.float32); L2 /= np.linalg.norm(L2)
    V  = np.array([0.0, 0.0, 1.0], np.float32)
    H1 = L1 + V; H1 /= np.linalg.norm(H1)

    for P, N, UV, I, tex, spec_pow_str in prims:
        if len(I) == 0:
            continue
        Q = P - np.array([x_center, ymid, 0.0], np.float32)
        Pr = Q @ R.T
        Nr = N @ R.T
        Nr /= np.linalg.norm(Nr, axis=1, keepdims=True) + 1e-8
        sx = Pr[:, 0] * scale + W * 0.5
        sy_ = H * 0.5 - Pr[:, 1] * scale
        sz = Pr[:, 2]

        v0, v1, v2 = I[:, 0], I[:, 1], I[:, 2]
        x0, y0, z0 = sx[v0], sy_[v0], sz[v0]
        x1, y1, z1 = sx[v1], sy_[v1], sz[v1]
        x2, y2, z2 = sx[v2], sy_[v2], sz[v2]
        area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
        valid = np.abs(area) > 0.25
        th, tw = (tex.shape[0], tex.shape[1]) if tex is not None else (0, 0)
        spec_exp, spec_gain = spec_pow_str

        for ti in np.nonzero(valid)[0]:
            ax, ay, az = float(x0[ti]), float(y0[ti]), float(z0[ti])
            bx, by, bz = float(x1[ti]), float(y1[ti]), float(z1[ti])
            cx_, cy_, cz = float(x2[ti]), float(y2[ti]), float(z2[ti])
            mnx = max(0, int(math.floor(min(ax, bx, cx_))))
            mxx = min(W - 1, int(math.ceil(max(ax, bx, cx_))))
            mny = max(0, int(math.floor(min(ay, by, cy_))))
            mxy = min(H - 1, int(math.ceil(max(ay, by, cy_))))
            if mnx > mxx or mny > mxy:
                continue
            ar = float(area[ti])
            inv_a = 1.0 / ar
            py, px = np.mgrid[mny : mxy + 1, mnx : mxx + 1]
            px = px.astype(np.float32) + 0.5
            py = py.astype(np.float32) + 0.5
            w0 = ((bx - px) * (cy_ - py) - (by - py) * (cx_ - px)) * inv_a
            w1 = ((cx_ - px) * (ay - py) - (cy_ - py) * (ax - px)) * inv_a
            w2 = 1.0 - w0 - w1
            m = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not m.any():
                continue
            zz = w0 * az + w1 * bz + w2 * cz
            sub_z = zbuf[mny : mxy + 1, mnx : mxx + 1]
            m &= (zz > sub_z)
            if not m.any():
                continue
            sub_z[m] = zz[m]

            i0, i1, i2 = int(v0[ti]), int(v1[ti]), int(v2[ti])
            n = w0[m, None] * Nr[i0] + w1[m, None] * Nr[i1] + w2[m, None] * Nr[i2]
            n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-8
            # Flip back-facing normals for thin double-sided straps/skirts
            n = np.where(n[:, 2:3] < 0, -n, n)
            nd1 = np.clip((n * L1).sum(axis=1), 0.0, 1.0)
            nd2 = np.clip((n * L2).sum(axis=1), 0.0, 1.0)
            diff = 0.34 + 0.56 * nd1 + 0.22 * nd2
            sp_h = (np.clip((n * H1).sum(axis=1), 0.0, 1.0) ** spec_exp) * spec_gain

            if tex is not None:
                uu = w0[m] * UV[i0, 0] + w1[m] * UV[i1, 0] + w2[m] * UV[i2, 0]
                vv = w0[m] * UV[i0, 1] + w1[m] * UV[i1, 1] + w2[m] * UV[i2, 1]
                tx = np.clip((uu % 1.0) * tw, 0, tw - 1).astype(np.int32)
                ty = np.clip((vv % 1.0) * th, 0, th - 1).astype(np.int32)
                base_c = tex[ty, tx, :3]
            else:
                base_c = np.full((int(m.sum()), 3), 0.78, np.float32)

            col = np.clip(base_c * diff[:, None] + sp_h[:, None], 0.0, 1.0) * 255.0
            sub_i = img[mny : mxy + 1, mnx : mxx + 1]
            sub_i[m] = col

    return img.astype(np.uint8)


def render_product_sheet(shoes):
    """Label the packed shoes with the names used by the Chinese localization."""
    from PIL import ImageFont
    w, h = 300, 222
    columns = 4
    sheet = Image.new('RGB', (columns*w, math.ceil(len(shoes)/columns)*(h+42)), (239,234,227))
    draw = ImageDraw.Draw(sheet)
    family = subprocess.check_output(['fc-match', '-f', '%{file}', 'sans-serif:lang=zh-cn'], text=True)
    font = ImageFont.truetype(family, 18)
    small = ImageFont.load_default(size=14)
    for j, (code, (name, prim)) in enumerate(sorted(shoes.items())):
        p, n, uv, tri, tex, spec = prim
        keep = (tri[:, 0] != tri[:, 1]) & (p[tri, 0].mean(axis=1) < 0)
        tri = tri[keep]
        used = p[np.unique(tri)]
        top = float(used[:, 1].max())
        span = max(0.21, top + 0.034)
        ox, oy = (j % columns) * w, (j // columns) * (h+42)
        centered = p - np.array([-0.086, 0, 0.050], np.float32)
        mid = top * 0.48
        img = rasterize_scene([(centered,n,uv,tri,tex,spec)], 56, 19, 2*w, 2*h,
                              (mid-span/2, mid+span/2))
        img[(img == [30,33,40]).all(axis=2)] = (239,234,227)
        view = Image.fromarray(img).resize((w,h), Image.Resampling.LANCZOS)
        sheet.paste(view, (ox,oy))
        draw.line((ox+18,oy+h,ox+w-18,oy+h), fill=(187,171,157), width=1)
        draw.text((ox+20,oy+h+10), code, fill=(134,60,65), font=small)
        draw.text((ox+61,oy+h+5), name, fill=(55,45,51), font=font)
        title = PALETTES[code][0]
        if font.getlength(name) + small.getlength(title) < w-90:
            draw.text((ox+w-18,oy+h+10), title, anchor='ra', fill=(113,89,82), font=small)
    sheet.save('/tmp/fefw_footwear_collection.png')


def render_closeup_verification_sheets(preview):
    """Inspect the packed meshes in neutral light, not a game shader simulation."""
    bntx_new = zstd.decompress((OUT_ROMFS / 'Graphics/Textures/character_default.bntx.zst').read_bytes())
    masks = {}

    def make_skin_tex(skin_rgb, t_preset):
        skin_f = np.array(skin_rgb, np.float32) / 255.0
        if t_preset is None:
            return skin_f.reshape(1,1,3)
        kind, opacity, tint = t_preset
        if kind not in masks:
            masks[kind] = np.asarray(bntx_decode_img(bntx_new, hosiery.NAMES[kind], mip=1).getchannel('R')) >= 128
        m_bin = masks[kind]
        tat_rgba = compute_linear_preblend_rgba(skin_rgb, opacity, tint)
        tat_f = np.array(tat_rgba[:3], np.float32) / 255.0
        tex = np.empty((*m_bin.shape, 4), np.float32)
        for c in range(3):
            tex[:, :, c] = np.where(m_bin, tat_f[c], skin_f[c])
        tex[:, :, 3] = 1.0
        return tex

    def load_model_prims(cd_id: str, ac_id: str):
        kind, code = cd_id.split('_', 1)
        cd_p = OUT_ROMFS / 'Character' / kind / code / f'{cd_id}.bfres.zst'
        if not cd_p.exists():
            cd_p = BASE_ROMFS / 'Character' / kind / code / f'{cd_id}.bfres.zst'
        cd_buf = zstd.decompress(cd_p.read_bytes())
        _, _, shapes = parse_bfres_all_lods(cd_buf)
        b0 = cd_buf.find(b'BNTX')
        tex_bc = None
        if b0 >= 0:
            brtis = bntx_find_brtis(cd_buf, b0)
            bc_name = f'{cd_id}_BC' if f'{cd_id}_BC' in brtis else next((k for k in brtis if k.endswith('_BC')), None)
            if bc_name and (brtis[bc_name]['fmt'] >> 8) in ASTC_BLOCKS:
                tex_bc = np.asarray(bntx_decode_img(cd_buf, bc_name, bntx_start=b0, mip=2), np.float32) / 255.0
        skin_tex = make_skin_tex(*preview[cd_id]) if any('_Body' in s['name'] for s in shapes) else None
        prims = []
        for sh in shapes:
            nm = sh['name']
            if 'Shadow' in nm or 'Gradation' in nm:
                continue
            P, N, UV, I, _, _ = read_lod_geom(cd_buf, sh, 0)
            if '_Body' in nm:
                prims.append((P, N, UV, I, skin_tex, (20.0, 0.12)))
            else:
                prims.append((P, N, UV, I, tex_bc, (18.0, 0.10)))

        ids = [ac_id]
        if cd_id in skirt_panels.BY_MODEL:
            ids.insert(0, 'AC_' + skirt_panels.BY_MODEL[cd_id])
        for asset in ids:
            ac_p = OUT_ROMFS / 'Character/AC' / asset[3:] / f'{asset}.bfres.zst'
            ac_buf = zstd.decompress(ac_p.read_bytes())
            _, _, ash = parse_bfres_all_lods(ac_buf)
            ab0 = ac_buf.find(b'BNTX')
            ac_tex = np.asarray(bntx_decode_img(ac_buf, f'{asset}_BC', bntx_start=ab0, mip=1), np.float32) / 255.0
            vis = next(s for s in ash if 'Shadow' not in s['name'])
            Pa, Na, UVa, Ia, _, _ = read_lod_geom(ac_buf, vis, 0)
            prims.append((Pa, Na, UVa, Ia, ac_tex, (18.0, 0.10)))
        return prims

    cases = [(body, shoe) for body, shoe, _, _ in LOOKS.values()] + [('024y','936'),('093y','948')]
    labels = {shoe: name for _, shoe, _, name in LOOKS.values()}
    labels['936'] = '爱娜特莉亚 · 后期'
    labels['948'] = '努蒂奴 · 后期'
    assert labels.keys() == ACTIVE_SHOES
    w, h = 310, 250
    sheet = Image.new('RGB', (4 * w, ((len(cases) + 1) // 2) * (h + 28)), (15, 17, 22))
    draw = ImageDraw.Draw(sheet)
    shoes = {}
    for i, (body, code) in enumerate(cases):
        prims = load_model_prims('CD_' + body, 'AC_' + code)
        shoes[code] = (labels[code], prims[-1])
        xyz, _, _, faces, _, _ = prims[-1]
        top = max(0.215, float(xyz[np.unique(faces), 1].max()) + 0.025)
        x, y = (i % 2) * 2 * w, (i // 2) * (h + 28)
        for j, (angle, pitch) in enumerate(((21, 12), (86, 5))):
            view = []
            for p, n, uv, triangles, tex, spec in prims:
                keep = (triangles[:, 0] != triangles[:, 1]) & (p[triangles, 1].min(axis=1) < top + 0.065)
                if j:
                    keep &= p[triangles, 0].mean(axis=1) < 0
                view.append((p, n, uv, triangles[keep], tex, spec))
            frame = rasterize_scene(view, angle, pitch, w, h, (-0.036, top), x_center=-0.086 if j else 0)
            sheet.paste(Image.fromarray(frame), (x + j * w, y))
        draw.text((x + 12, y + h + 7), f'{code}   {PALETTES[code][0]}    /    CD_{body}', fill=(235, 232, 224))
    sheet.save('/tmp/fefw_glamour_shoes_closeup.png')
    render_product_sheet(shoes)


def main():
    OUT_ROMFS.mkdir(parents=True, exist_ok=True)
    # Rebuilding into an existing installation must also retire old loose
    # overrides. Keep 948: the later 093 outfit still uses that boot.
    retired = {'AC_'+fitted._ACCESSORIES[m] for m in STOCK_BODIES if m in fitted._ACCESSORIES}
    retired.update('AC_'+c for c in PALETTES.keys()-ACTIVE_SHOES)
    for mid in STOCK_BODIES | retired:
        kind,code = mid.split('_')
        folder = OUT_ROMFS/'Character'/kind/code
        (folder/f'{mid}.bfres.zst').unlink(missing_ok=True)
        if kind == 'AC':
            (folder/f'{mid}.matb.zst').unlink(missing_ok=True)
    ref_cd023 = zstd.decompress((BASE_ROMFS / 'Character/CD/023/CD_023.bfres.zst').read_bytes())
    ref_invs = {bn: get_bone_inv_bind(ref_cd023, bn) for bn in FOOT_CHAIN_NAMES}
    assert all(v is not None for v in ref_invs.values())

    print('=== Step 1: Preparing the skinned carrier ===')
    carrier_bf, inv_bind_by_pal = build_ac024_foot_carrier_template(ref_cd023)
    g = sys.modules[__name__]

    print('\n=== Step 2: Building footwear ===')
    for code in sorted(ACTIVE_SHOES):
        lods = couture_shoes.build(g, code)
        write_skinned_ac_shoe('AC_' + code, carrier_bf, inv_bind_by_pal, lods, make_shoe_atlas(code))
    print('\n=== Step 3: Building binary-calibrated stocking masks ===')
    build_binary_stocking_masks()

    print('\n=== Step 4: Patching AssetTable.bin ===')
    models_to_strip, shoes, preview = patch_asset_table(ref_invs)

    print('=== Step 5: Packing continuous costumes and shared footwear ===')
    all_cd_targets = set(models_to_strip) | PERSONAL
    wardrobe._atlas(g)
    fitted.carrier(g)
    def _do_cd(mid):
        do_strip = mid in models_to_strip
        has_bare = models_to_strip.get(mid, True)
        return mid, patch_female_cd_model(mid, strip_shoes=do_strip,
                                          has_bare_feet=has_bare,
                                          shoe=shoes[mid])

    patched_cd = 0
    # Each painted garment also runs a mip encoder pool.
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as ex:
        for _, ok in ex.map(_do_cd, sorted(all_cd_targets)):
            if ok:
                patched_cd += 1
    print(f'  Patched {patched_cd}/{len(all_cd_targets)} female CD/BD BFRES models')

    print('\n=== Step 6: Rendering offline shoe comparison ===')
    render_closeup_verification_sheets(preview)
    print('\nDONE!')


if __name__ == '__main__':
    main()
