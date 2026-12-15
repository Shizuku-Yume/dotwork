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
    '114': '765a56 422a32', '090': '825e52 4a2e2e', '093': '846a6a 4a323a',
    '002': '826e62 4a3236', '125': 'ae9682 62464a', '145': 'aa9686 62464a',
    '022': 'a69692 5e4652', '007': 'b28e7e 664246', '033': 'c29a8e 6e4a4e',
    '098': 'b28e76 664646', '036': 'be927e 6e4646', '039': 'd29e92 7a4a52',
    '044': 'cea292 764a4e', '037': 'daa28e 7e4a4e', '054': 'd29e92 7a4a52',
    '048': 'd29e92 7a4a52', '023': 'caaa96 724e52', '049': 'd29e92 7a4a52',
    '025': 'd6b6aa 7a565e', '113': 'd6b6aa 7a565e', '097': 'eac296 865a52',
    '100': 'eecec2 8a5e6a', '010': 'e6cab6 865e66', '027': 'f6cab2 8e5e62',
    '031': 'fad6c6 8e626e',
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
            head = record - 32 + 64
            later = bool(ptr(head)) and text(head).startswith('HD_' + code + 'y')
            changes.setdefault((code,later),after-before)
    assert set(names.values()) == set(SWATCHES)
    return names, changes


def recolour(pixels, code, icon, delta):
    # Operate on nontransparent texels only. The menu renderer's source art
    # has slightly warmer highlights than the separated dialogue sheets.
    mid, shadow = np.frombuffer(bytes.fromhex(SWATCHES[code]), 'u1').reshape(2,3).astype('f')
    if icon:
        mid += np.array([6,5,4]) if code != '114' else 0
        shadow += [4,3,3]
    valid = pixels[:,:,3] > (25 if icon else 0)
    rgb = pixels[valid,:3].astype('f')
    if not icon:
        # Spine stores premultiplied colour. Match the same paint on both
        # sides of a feathered face/jaw seam, regardless of layer opacity.
        opacity = pixels[valid,3:4].astype('f') / 255
        rgb /= opacity
        np.minimum(rgb, 255, out=rgb)
    axis = mid-shadow
    t = ((rgb-shadow)*axis).sum(1) / (axis @ axis)
    error = rgb - shadow - t[:,None].clip(-.12,1.19)*axis
    dist = np.sqrt((error*error).sum(1))
    # Reject disconnected warm costume colours unless the region also has
    # a core matching the measured paint. Keep separate expression pieces.
    mask = np.zeros(valid.shape, bool)
    mask[valid] = (dist < 23) & (t > -.29) & (t < 1.37)
    groups, count = nd.label(mask)
    ids = groups[valid]
    core = (dist < 9) & ((np.abs(t-1)<.18) | (np.abs(t)<.13))
    area = np.bincount(ids[core], minlength=count+1)
    area[0] = 0
    mix = ((24-dist)/12).clip(0,1) * ((t+.29)/.20).clip(0,1) * ((1.37-t)/.22).clip(0,1)
    mix *= area[ids] >= (4 if icon else 12)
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
    if not icon:
        # Apply only the premultiplied difference to the original texels.
        # Unselected colours and the artist's alpha ramp remain untouched.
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


def encode(data, t, code, icon, delta, reference=None):
    im, linear = decode(data, t)
    pixels = np.asarray(im)
    if reference is None:
        result = recolour(pixels, code, icon, delta)
    else:
        # The purple story filter replaces the original colour palette but
        # preserves the pose. Transfer the aligned normal portrait's light
        # change, not its hue, so the red eyes and blue lighting survive.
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
        if code not in SWATCHES:
            continue
        data = bytearray(zstd.decompress(p.read_bytes()))
        t, = g.bntx_find_brtis(data).values()
        count = encode(data,t,code,False,shift(code,'Later5y' in p.name))
        print(p.parent.name,count,flush=True)
        if count:
            dest = output / p.relative_to(g.BASE_ROMFS)
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(zstd.compress(data))
            seen.add(code)
    assert seen == set(SWATCHES)
    cache = {}
    for p in sorted(archives.glob('Face*.arc.zst')):
        source = p.read_bytes()
        digest = hashlib.sha256(source).digest()
        if digest not in cache:
            data = bytearray(zstd.decompress(source))
            assert data[:4] == b'SARC' and data.count(b'BNTX') == 1
            entries = g.bntx_find_brtis(data,data.index(b'BNTX'))
            refs = {fid:decode(data,entries[fid.removesuffix('冥闘士')])[0]
                    for fid in entries if fid.endswith('冥闘士') and fid.startswith(tuple(names))}
            changed = []
            for fid,t in entries.items():
                code = next((c for prefix,c in names.items() if fid.startswith(prefix)),None)
                if code and encode(data,t,code,True,shift(code,'３部' in fid),refs.get(fid)):
                    changed.append(fid)
            print(p.name,len(changed),'untinted:',[k for k in entries if k.startswith(tuple(names)) and k not in changed],flush=True)
            cache[digest] = zstd.compress(data)
        dest = output / p.relative_to(g.BASE_ROMFS)
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(cache[digest])


if __name__ == '__main__':
    build(Path(sys.argv[1]) if len(sys.argv)>1 else g.OUT_ROMFS)
