"""Recolour the same people as LightSkin in Spine sheets and packed FID icons.
Run with .portraits/bin/python (Python 3.14, numpy, scipy, Pillow, ispc_texcomp).
"""
from compression import zstd
from pathlib import Path
import hashlib
import struct
import sys

import ispc_texcomp as bc
import numpy as np
from PIL import Image
from scipy import ndimage as nd

import make_female_glamour as g
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'LightSkin'))
import make_lightskin as skin

# Independently sampled midtones and cel shadows. These are painted colours,
# not the linear-light multipliers in the 3-D appearance table.
SWATCHES = {
    # Spine midtone / shadow / menu midtone. Menu art has its own grade;
    # its shadow paint is shared with the dialogue sheet.
    '090': '835f53 4b2c2e 8a5f54',
    '093': '836b6b 4b333b 8a6b6b', '002': '836c61 4b3236 8a6d61',
    '125': 'ac9583 634548 b89f8b',
    '022': 'a49693 5e4651 afa09c', '007': 'b28f7f 664246 bd9785',
    '033': 'c29b8c 6f494d cda594', '098': 'b3937c 674445 bd9c80',
    '036': 'be927c 6d4545 c99a80', '039': 'd39f91 794a50 ddaa9a',
    '044': 'cfa291 754b4f d9aa99', '037': 'dba08e 7d4a4f e2ab97',
    '054': 'd39f91 794a50 ddaa9a', '048': 'd39f91 794a50 ddaa9a',
    '023': 'c9a895 734e52 d4b39f', '049': 'd39f91 794a50 ddaa9a',
    '025': 'd4b6aa 7b575f ddc1b4', '113': 'd8bbab 7b575f dfc3b4',
    '097': 'e8c295 855a52 eecd9f', '100': 'edcdc2 885f6b f2d6cb',
    '010': 'e7cbb5 845e64 edd7bf', '027': 'f7cab3 8d5d63 fad4bd',
    '031': 'f9d5c5 8f626d faded0',
}
LATER_SWATCHES = {
    '033': 'b98e7d 6a4245 c39782', '025': 'ddc1ae 7f5960 e4ccb8',
    '027': 'f3cbb5 8d5f65 f6d6bf', '031': 'f4d6c6 8a626e f6dbcd',
    '044': 'd09f90 764a50 d9aa99', '037': 'dba08e 775353 e2ab97',
}


def people():
    original = (g.BASE_ROMFS / 'GameData/AssetTable.bin').read_bytes()
    assert hashlib.sha256(original).hexdigest() == skin.DIGEST
    data = memoryview(original)[32:]
    def ptr(o):
        return struct.unpack_from('<Q', data, o)[0]
    def text(o):
        start = ptr(o) + 32
        return original[start:original.index(0, start)].decode()
    names = {}
    mod = g.LIGHTSKIN_AT.read_bytes()
    changes = {}
    for _, records in skin.PEOPLE:
        at = records[0] - 32
        code = text(at + 64)[3:6]
        aid = text(ptr(ptr(at + 40) + 8))
        assert aid.startswith('AID_') and code in SWATCHES
        names['FID_' + aid[4:]] = code
        for record in records:
            pos = record + skin.SKIN
            before = np.frombuffer(original,'u1',3,pos).astype('f')
            after = np.frombuffer(mod,'u1',3,pos).astype('f')
            if not mod[pos+3]:
                continue
            # Some third-act appearances (e.g. Fianna) reuse the normal
            # head ID. The condition list, not a head suffix, selects them.
            conditions = ptr(record - 32 + 40)
            later = False
            if conditions:
                count, = struct.unpack_from('<H', data, conditions)
                tokens = ptr(conditions + 8)
                later = any(text(tokens + 8*i) == '3部' for i in range(count))
            changes.setdefault((code,later),after-before)
    assert set(names.values()) == set(SWATCHES)
    return names, changes


def _paint_mask(valid, rgb, paint, icon, code, later):
    # Seed components with the actual cel paints, not arbitrary colours
    # between them. Armour, hair and even the doll carried by Jura have
    # similar browns, but very little of the exact paint in each region.
    base, shadow, menu = paint
    mid = menu if icon else base
    axis = mid - shadow
    t = ((rgb-shadow) @ axis) / (axis @ axis)
    residual = rgb - shadow - t[:,None].clip(-.17,1.07)*axis
    dist = np.sqrt((residual*residual).sum(1))
    core = np.minimum(((rgb-mid)**2).sum(1), ((rgb-shadow)**2).sum(1)) < (7 if icon else 3)**2
    if icon:
        y,x = np.nonzero(valid)
        core |= (y>=235) & (((rgb-base)**2).sum(1)<64)
        # Reflected light on the forehead can exceed the menu midtone.
        # Admit that highlight only on the face, not the gold costume trim.
        face = (x>95)&(x<240)&(y>65)&(y<215)
        if code=='093' and later:
            # The raised shoulder plates repeat the exact cheek paint.
            # Seed only from the face and neck on this 350px portrait.
            core &= (x>=110)&(x<205)&(y>=90)&(y<260)
    else:
        core |= ((rgb-(shadow-np.array([9,12,12],'f')))**2).sum(1)<16
    mask = np.zeros(valid.shape, bool)
    mask[valid] = dist < (12 if icon else 10)
    if icon:
        highlight = face & (t>1) & (t<1.24) & (dist<23)
        mask[valid] |= highlight
    groups, count = nd.label(mask)
    ids = groups[valid]
    area = np.bincount(ids, minlength=count+1)
    seeds = np.bincount(ids[core], minlength=count+1)
    seeds[0] = 0
    selected = (seeds >= (6 if icon else 5)) & (seeds >= area * (.04 if icon else .12))
    if not icon:
        # Detached chins, ears and hands use a gradient rather than flat
        # paint. Do not pick up the doll or the matching armour panels.
        if code != '002' and not (code=='093' and later):
            selected |= (seeds>=80) & (seeds>=area*.01)
        if code=='010':
            selected |= (seeds>=40) & (seeds>=area*.004) & (area<16000)
    mask[valid] = selected[ids]
    # Warm chin gradients and the deepening neck shadow run beyond the
    # two flat paints. Follow only gradients touching a selected region.
    warm = residual[:,0] - residual[:,2]
    ramp = (dist < 25) & (warm > 0) & (residual[:,1] < 6) & (t < 1.05)
    if icon:
        ramp &= (t>.45) & (y<240)
        ramp |= highlight
    growth = np.zeros_like(mask)
    growth[valid] = ramp
    nd.binary_propagation(mask, mask=mask | growth, output=mask)
    # Blended edge texels may be off-palette. Give them a short feather
    # without admitting an entire adjacent garment through a mixed pixel.
    edge = nd.maximum_filter(mask, 5)[valid]
    return np.where(mask[valid], 1, edge * ((36-dist)/24).clip(0,1))


def recolour(pixels, code, icon, delta, later=False):
    paint = LATER_SWATCHES.get(code, SWATCHES[code]) if later else SWATCHES[code]
    palette = np.frombuffer(bytes.fromhex(paint), 'u1').reshape(3,3).astype('f')
    mid = palette[2 if icon else 0]
    valid = pixels[:,:,3] > 0
    opacity = pixels[valid,3:4].astype('f') / 255
    rgb = pixels[valid,:3].astype('f') / opacity
    np.minimum(rgb, 255, out=rgb)
    if icon:
        # A black fade covers the bottom of the 350px icons. Undo it for
        # matching only; the transfer itself uses the original brightness.
        fade = 1 - .0036 * np.maximum(0, np.arange(len(valid), dtype='f')-245)
        sample = rgb / fade[np.nonzero(valid)[0],None]
    else:
        sample = rgb
    mix = _paint_mask(valid, sample, palette, icon, code, later)
    # Keep the original cel shading, coloured bounce light and blush instead
    # of flattening each sprite to a single colour. Dark outlines stay dark.
    # Transfer the installed mod's RGB change at the paint's midtone. Roll
    # off towards black and white, preserving detail in ink and highlights.
    # Compress only the portion that would clip in a highlight; never
    # reverse the ordering of light and shadow on a near-white portrait.
    lift = delta * np.clip(rgb/mid,0,1)
    room = 255-rgb
    shoulder = np.maximum(lift-room*.60,0)
    lift -= shoulder**2 / np.maximum(1,room*.40+shoulder)
    # Apply only the premultiplied difference, preserving the jaw seam.
    lift *= opacity
    rgb = pixels[valid,:3]
    result = pixels.copy()
    result[valid,:3] = np.rint(rgb + mix[:,None]*lift).clip(0,255).astype('u1')
    return result


def decode(data, t):
    assert t['fmt'] in (0x2001,0x2006) and t['mips'] == 1
    off, = t['mip_offs']
    w,h = t['w'],t['h']
    blocks = g.deswizzle_sw2(memoryview(data)[off:off+t['img_sz']],w,h,4,4,t['bh_log2'])
    return Image.frombytes('RGBA',(w,h),blocks,'bcn',(7,'BC7')), blocks


def encode(data, t, code, icon, delta, reference=None, later=False):
    im, linear = decode(data, t)
    pixels = np.asarray(im)
    if reference is None:
        result = recolour(pixels, code, icon, delta, later)
    else:
        # Both the purple filter and the black veil preserve the normal
        # pose. Transfer only relative light, preserving eyes and lighting.
        base = np.asarray(reference)
        tinted = recolour(base,code,True,delta)
        ratio = (tinted[:,:,:3].astype('f')+1).sum(2)/(base[:,:,:3].astype('f')+1).sum(2)
        result = pixels.copy()
        result[:,:,:3] = np.rint(pixels[:,:,:3]*ratio[:,:,None]).clip(0,255).astype('u1')
    w,h = im.size
    delta = np.any(pixels != result, axis=2)
    count = int(delta.sum())
    if not count:
        return 0
    # Recompress only changed 4x4 tiles; unchanged BC7 blocks including
    # unrelated eyes, clothes and transparent padding stay byte identical.
    pad = ((0,-h%4),(0,-w%4))
    blocks = np.pad(delta,pad).reshape((h+3)//4,4,(w+3)//4,4).any(axis=(1,3))
    rgba = np.pad(result, (*pad,(0,0)),mode='edge')
    tiles = rgba.reshape((h+3)//4,4,(w+3)//4,4,4).swapaxes(1,2)[blocks]
    enc = bc.BC7EncSettings.from_profile('alpha_basic')
    packed = np.frombuffer(linear,'u1').reshape(*blocks.shape,16).copy()
    slices = []
    for i in range(0,len(tiles),2048):
        chunk = tiles[i:i+2048]
        src = bc.RGBASurface(chunk.tobytes(),4,len(chunk)*4)
        slices.append(bc.compress_blocks_bc7(src,enc))
    packed[blocks] = np.frombuffer(b''.join(slices),'u1').reshape(-1,16)
    raw = g.swizzle_sw2(packed.tobytes(),w,h,4,4,t['bh_log2'])
    assert len(raw) == t['img_sz']
    off, = t['mip_offs']
    data[off:off+len(raw)] = raw
    return count


def build(output):
    names, changes = people()
    def shift(code, later):
        return changes.get((code,later),changes[code,False])
    face = g.BASE_ROMFS/'UI/Face'
    archives = g.BASE_ROMFS/'Layout/Textures'
    seen = set()
    for p in sorted(face.glob('*/*.bntx.zst')):
        code = p.parent.name[:3]
        if code in ('114','145'):
            (output / p.relative_to(g.BASE_ROMFS)).unlink(missing_ok=True)
            continue
        if code not in SWATCHES:
            continue
        data = bytearray(zstd.decompress(p.read_bytes()))
        t, = g.bntx_find_brtis(data).values()
        later = 'Later5y' in p.name
        count = encode(data,t,code,False,shift(code,later),later=later)
        print(p.parent.name,count,flush=True)
        dest = output / p.relative_to(g.BASE_ROMFS)
        if count:
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(zstd.compress(data))
            seen.add(code)
        else:
            # Remove stale overrides when rebuilding onto an older release.
            dest.unlink(missing_ok=True)
    assert seen == set(SWATCHES)
    cache = {}
    for p in sorted(archives.glob('Face*.arc.zst')):
        source = p.read_bytes()
        digest = hashlib.sha256(source).digest()
        if digest not in cache:
            data = bytearray(zstd.decompress(source))
            assert data[:4] == b'SARC' and data.count(b'BNTX') == 1
            entries = g.bntx_find_brtis(data,data.index(b'BNTX'))
            refs = {fid:decode(data,entries[fid.removesuffix(suffix)])[0]
                    for fid in entries for suffix in ('冥闘士','加護')
                    if fid.endswith(suffix) and fid.startswith(tuple(names))}
            changed = []
            for fid,t in entries.items():
                code = next((c for prefix,c in names.items() if fid.startswith(prefix)),None)
                later = fid.endswith('３部')
                if code and encode(data,t,code,True,shift(code,later),refs.get(fid),later):
                    changed.append(fid)
            print(p.name,len(changed),'untinted:',[k for k in entries if k.startswith(tuple(names)) and k not in changed],flush=True)
            cache[digest] = zstd.compress(data)
        dest = output / p.relative_to(g.BASE_ROMFS)
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(cache[digest])


if __name__ == '__main__':
    build(Path(sys.argv[1]) if len(sys.argv)>1 else g.OUT_ROMFS)
