"""Shared optical model for stocking albedo and native skin-mask presets.

AC and native Dress surfaces can store continuous RGB. Chara_Skin compares
R to 0.5, so the native tattoo is a clean coverage silhouette with a single
linear-space tint, not a second RGB texture. Never dither a binary material.
"""
from __future__ import annotations

import struct
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageDraw

from couture_materials import ADULT_CODES, LIGHTSKIN_RGB, YOUTH_CODES


class Fibre(NamedTuple):
    tint: tuple[int, int, int]
    opacity: float
    lustre: float


FIBRES = {
    'sheer_black_15d': Fibre((24, 21, 29), .44, .060),
    'sheer_black_20d': Fibre((24, 20, 28), .56, .040),
    'backseam_black_20d': Fibre((24, 20, 28), .56, .040),
    'sheer_white_20d': Fibre((246, 243, 245), .25, .15),
    'sheer_white_25d': Fibre((248, 243, 239), .30, .13),
    'milk_white_30d': Fibre((251, 247, 242), .59, .023),
    'sheer_caramel_15d': Fibre((118, 73, 51), .44, .048),
    'sheer_plum_15d': Fibre((68, 40, 78), .45, .050),
    'sheer_charcoal_15d': Fibre((49, 46, 55), .46, .048),
}


class Look(NamedTuple):
    finish: str
    top: float | None       # painted cuff, independent of structural AC height
    cuff: tuple[int, int, int] | None = None
    strap: bool = False


_GROUPS = (
    ('022 022e 022x 022y 034 044 044y 050 097 097y', Look('sheer_black_15d', None)),
    ('034y', Look('sheer_charcoal_15d', .485)),
    ('050y', Look('sheer_black_15d', .57)),
    ('098', Look('sheer_black_20d', None)),
    ('031 031y', Look('backseam_black_20d', None)),
    ('021 021x 114 114y', Look('sheer_charcoal_15d', None)),
    ('054 054y', Look('sheer_plum_15d', None)),
    ('037 037y 052', Look('sheer_white_20d', None)),
    ('052y', Look('milk_white_30d', .38)),
    ('025y', Look('sheer_white_20d', .72)),
    ('010 024 024y', Look('sheer_white_25d', .73)),
    ('027 027y 099 099y', Look('sheer_white_25d', .72)),
    ('091 091y', Look('milk_white_30d', .72)),
    ('033 033y', Look('sheer_caramel_15d', .72)),
    ('113', Look('sheer_caramel_15d', .73)),
    ('039y', Look('sheer_plum_15d', .73, (60, 36, 76), True)),
    ('023 023q 023y', Look('sheer_black_20d', .73, (96, 27, 46))),
    ('049 049y', Look('sheer_black_20d', .73, (122, 27, 46))),
    ('107 107q 145', Look('sheer_black_20d', .73)),
    ('036 036y 048y 090 090y 093 093y 163', Look('sheer_black_20d', .72)),
    ('041', Look('sheer_charcoal_15d', .695, (75, 25, 48))),
    ('092 092y 100', Look('sheer_black_20d', .72, (38, 29, 44), True)),
)
LOOK = {code: look for group, look in _GROUPS for code in group.split()}
if LOOK.keys() != ADULT_CODES or sum(len(group.split()) for group, _ in _GROUPS) != len(LOOK):
    raise ValueError('Each adult needs exactly one hosiery finish')

DAY_SOCKS = {
    '025': ('Crew', 1., (243, 239, 235)),
    '033': ('Knee', 1., (246, 229, 221)),
    '036': ('Tights', 1., (63, 39, 65)),
    '039': ('Tights', 1., (245, 242, 243)),
    '044': ('Tights', 1., (35, 45, 46)),
    '048': ('Knee', 1., (34, 34, 41)),
}
STYLES = ('Crew', 'Knee', 'Tights', 'Plain', 'Seam', 'Long', 'Long73', 'LongStrap')
NAMES = {key: 'CMN_Character_Tatto_Z' + key for key in STYLES}


def preset(code):
    if code in DAY_SOCKS:
        return DAY_SOCKS[code]
    look = LOOK[code]
    fibre = FIBRES[look.finish]
    kind = 'Long' if look.top else 'Seam' if look.finish == 'backseam_black_20d' else 'Plain'
    return kind, fibre.opacity, fibre.tint


def mask_style(code):
    kind = preset(code)[0]
    if kind == 'Long':
        look = LOOK[code]
        if look.strap:
            return 'LongStrap'
        if look.top == .73:
            return 'Long73'
    return kind


def _smooth(t):
    t = np.clip(t, 0, 1)
    return t*t*(3-2*t)


def cylindrical(xyz):
    """Horizontal normals in bind space; front is +Z. Mirror about each leg."""
    x, y, z = xyz.T
    cx = np.interp(y, (.06, .32, .52, .75, .93), (.083, .087, .090, .091, .081))
    cz = np.interp(y, (.06, .32, .45, .52, .72, .93), (-.019, -.039, -.029, -.004, -.012, -.019))
    dx, dz = abs(x)-cx, z-cz
    length = np.maximum(np.hypot(dx, dz), 1e-7)
    return dx/length, dz/length


def lace_top(rgb, distance, nx, nz, cuff, grazing):
    """A 45 mm knitted stay-up. Integer repeats close at the back seam."""
    d = -distance
    phase = 16*np.arctan2(nx, nz)
    scallop = .039+.005*np.cos(phase)
    band = _smooth(d/.001)*_smooth((scallop-d)/.002)
    piping = _smooth((.006-d)/.0015)
    edge = np.exp(-((d-scallop+.0025)/.0016)**2)
    stitch = np.exp(-((abs(d-.021)-.009*np.abs(np.cos(phase*.5)))/.0014)**2)
    thread = .17+.54*piping+.48*edge+.30*stitch
    yarn = cuff*(.58-.08*grazing[:, None])
    woven = rgb+(yarn-rgb)*thread[:, None]
    gleam = np.exp(-((nx-.265)/.13)**2)*np.maximum(nz, 0)
    woven += (255-woven)*(.12*gleam*(.3+.7*stitch))[:, None]
    return rgb+(woven-rgb)*band[:, None]


def shade(code, xyz, normals=None):
    """Evaluate opaque baked albedo on actual leg samples, never on an empty UV."""
    look = LOOK[code]
    fibre = FIBRES[look.finish]
    skin = np.asarray(LIGHTSKIN_RGB[code], dtype='f')
    xyz = np.asarray(xyz, dtype='f')
    x, y, _ = xyz.T
    if normals is None:
        nx, nz = cylindrical(xyz)
    else:
        n = np.asarray(normals, dtype='f')
        length = np.maximum(np.hypot(n[:, 0], n[:, 2]), 1e-7)
        nx, nz = n[:, 0] * np.where(x < 0, -1., 1.) / length, n[:, 2]/length
    grazing = (1-np.clip(np.abs(nz), 0, 1))**1.55
    # Density increases along a grazing ray, even in a white fibre. Neutral
    # extinction prevents light dyes from turning the rim into a bright halo.
    ink = np.asarray(fibre.tint, dtype='f')
    opacity = fibre.opacity + (1-fibre.opacity)*.30*grazing[:, None]
    linear = (skin/255)**2.2*(1-opacity) + (ink/255)**2.2*opacity
    rgb = 255*linear**(1/2.2) * (1-.28*grazing[:, None])
    gloss = np.exp(-((nx-.265)/.115)**2) * np.maximum(nz, 0)
    rgb += (255-rgb) * (fibre.lustre*gloss[:, None])
    if look.finish == 'backseam_black_20d':
        seam = (nz < 0) * _smooth((.032-abs(nx))/.014)
        rgb *= 1-.46*seam[:, None]
    if code in ('022','022x','027y','033y','037y','049','049y','093y','097','107q','114y','145'):
        angle = np.arctan2(nx,nz)
        fade = _smooth((y-.105)/.05)*_smooth((.652-y)/.04)
        if code in ('022','022x','033y','097','114y'):
            # Bias knit: the two courses meet at the back of the calf.
            phase = 9*angle
            braid = np.minimum(abs(np.sin(phase+71*y)),abs(np.sin(phase-71*y)))
            stitch = _smooth((.28-braid)/.19)
        else:
            row = y/.034
            horizontal = np.sin(6*angle+.5*np.pi*np.rint(row))
            dots = np.hypot(horizontal,(row-np.rint(row))*4)
            stitch = _smooth((.38-dots)/.17)
        rgb *= 1.-.31*(stitch*fade)[:,None]
    if code in ('021','021x','031','031y','041','054','054y','034y','050y','052y'):
        # A tapered embroidered spray on the outer calf. Local coordinates
        # keep the stem on each leg, unlike a horizontal texture repeat.
        along = y - (.27 if code in ('041','034y','052y') else .36)
        angle = np.arctan2(nx,nz)
        stem = angle-1.08-.21*np.sin(23*along)
        thread = np.exp(-np.square(stem/.042))*_smooth((.122-abs(along))/.035)
        for j in range(-2,3):
            sign = (-1)**j
            h = along-j*.039
            leaf = np.hypot((stem-.15*sign-7*sign*h)/.12,h/.02)
            thread = np.maximum(thread,_smooth((1-leaf)/.38))
        accent = (np.array((241,218,182),'f') if code.startswith(('031','054'))
                  else np.array((148,66,100),'f') if code=='041' else np.array((123,102,150),'f'))
        rgb += (accent-rgb)*(.52*thread[:,None])
    if look.top is not None:
        distance = y - look.top
        cuff = np.asarray(look.cuff if look.cuff is not None else fibre.tint, dtype='f')
        rgb = lace_top(rgb, distance, nx, nz, cuff, grazing)
        pinch = .073*np.exp(-((distance-.0025)/.0037)**2)
        rgb = np.where((distance >= 0)[:, None], skin*(1-pinch[:, None]), rgb)
        rgb[distance >= .014] = skin
        if look.strap:
            # One straight 2 mm tape, only on the positive-X leg.
            tape = ((x > 0) & (nz > .5) & (distance >= -.003) & (y < .895))
            mix = tape * _smooth((.024-abs(nx-.44))/.010)
            rgb += (cuff-rgb)*mix[:, None]
    return np.clip(np.rint(rgb), 0, 255).astype('u1')


def extend_archive(g, src):
    """Append BRTI descriptors and mip storage to the dump's Ounc BNTX.

    Insert space in three places (pointer list, strings/dictionary and BRTIs).
    The original tiled image block moves as a unit, without recompression.
    Reuse the stock 1024-square tattoo descriptor for all additional textures.
    """
    textures = g.bntx_find_brtis(src)
    template = textures['CMN_Character_Tatto_GirlTightsLeg']
    names_to_add = list(NAMES.values())
    count, extra = len(textures), len(names_to_add)
    arr, pixels, dic = struct.unpack_from('<3Q', src, 0x28)
    st = struct.unpack_from('<H', src, 0x16)[0]
    first = min(t['brti'] for t in textures.values())
    reloc = struct.unpack_from('<I', src, 0x18)[0]
    proto = template['brti']
    stride = struct.unpack_from('<I', src, proto+4)[0]
    size = template['img_sz']
    assert src[st:st+4] == b'_STR' and arr+count*8 == st
    assert dic+8+16*(count+1) == first and src[pixels:pixels+4] == b'BRTD'
    assert stride == 0x2f8 and template['mips'] == 11 and size % 4096 == 0
    assert src[reloc:reloc+4] == b'_RLT' and struct.unpack_from('<I', src, reloc+8)[0] == 2

    string_shift = 8 * extra
    names = bytearray()
    keys = []
    for name in names_to_add:
        encoded = name.encode('ascii')
        keys.append(dic + string_shift + len(names))
        names.extend(struct.pack('<H', len(encoded)) + encoded + b'\0')
        if len(names) % 2:
            names.append(0)
    space = string_shift + len(names) + extra * (16+stride)
    pixel_shift = (space+4095) & ~4095
    desc_shift = pixel_shift - extra*stride
    new_st = st + string_shift
    new_dic = dic + desc_shift - extra*16
    new_pixels = pixels + pixel_shift
    new_reloc = reloc + pixel_shift + extra*size
    appended = pixels + desc_shift
    dst = bytearray(new_reloc)
    dst[:st] = src[:st]
    dst[new_st:dic+string_shift] = src[st:dic]
    dst[dic+string_shift:dic+string_shift+len(names)] = names
    dst[new_dic:new_dic+first-dic] = src[dic:first]
    dst[first+desc_shift:appended] = src[first:pixels]
    dst[new_pixels:reloc+pixel_shift] = src[pixels:reloc]
    file_name = struct.unpack_from('<I', src, 0x10)[0]
    struct.pack_into('<I', dst, 0x10, file_name+string_shift)
    struct.pack_into('<HI', dst, 0x16, new_st, new_reloc)
    struct.pack_into('<I', dst, 0x24, count+extra)
    struct.pack_into('<QQ', dst, 0x30, new_pixels, new_dic)
    length = first+desc_shift-new_st
    struct.pack_into('<IQI', dst, new_st+4, length, length, count+1+extra)
    struct.pack_into('<I', dst, new_dic+4, count+extra)
    struct.pack_into('<Q', dst, new_pixels+8, new_reloc-new_pixels)
    for j in range(count+1):
        key = struct.unpack_from('<Q', src, dic+16+j*16)[0]
        struct.pack_into('<Q', dst, new_dic+16+j*16, key+string_shift)
    for j, key in enumerate(keys):
        struct.pack_into('<Q', dst, new_dic+16+(count+1+j)*16, key)
    g.resdic_rebuild(dst, new_dic)

    def descriptor(index, t, address, name_at, data_at):
        old = t['brti']
        struct.pack_into('<Q', dst, arr+8*index, address)
        struct.pack_into('<Q', dst, address+0x60, name_at)
        for field in (0x70, 0x80, 0x88):
            p = struct.unpack_from('<Q', src, old+field)[0]
            struct.pack_into('<Q', dst, address+field, address+(p-old))
        mip = struct.unpack_from('<Q', dst, address+0x70)[0]
        for j, off in enumerate(t['mip_offs']):
            struct.pack_into('<Q', dst, mip+8*j, data_at + off-t['mip_offs'][0])

    for j, t in enumerate(textures.values()):
        old = t['brti']
        key = struct.unpack_from('<Q', src, old+0x60)[0]
        descriptor(j, t, old+desc_shift, key+string_shift, t['mip_offs'][0]+pixel_shift)
    for j, key in enumerate(keys):
        at = appended+j*stride
        dst[at:at+stride] = src[proto:proto+stride]
        descriptor(count+j, template, at, key, reloc+pixel_shift+j*size)

    # Relocation entries group consecutive structures by pointer count/stride.
    # Section 0 targets metadata, section 1 targets tiled texture data.
    n0 = struct.unpack_from('<I', src, reloc+0x24)[0]
    old_entries = list(struct.iter_unpack('<IHBB', src[reloc+64:]))
    metadata = [(0x28,1,1,0), (0x38,1,2,0), (arr,1,count+extra,0), (new_dic+16,count+extra+1,1,1)]
    metadata.extend((o+desc_shift,n,p,s) for o,n,p,s in old_entries[4:n0])
    metadata.extend([(appended+0x60,extra,3,stride//8-3), (appended+0x80,extra,2,stride//8-2)])
    images = [(0x30,1,1,0)]
    images.extend((o+desc_shift,n,p,s) for o,n,p,s in old_entries[n0+1:])
    images.append((appended+0x2a0,extra,11,stride//8-11))
    dst.extend(struct.pack('<4sIII', b'_RLT', new_reloc, 2, 0))
    dst.extend(struct.pack('<QIIII', 0, 0, new_pixels, 0, len(metadata)))
    dst.extend(struct.pack('<QIIII', 0, new_pixels, new_reloc-new_pixels, len(metadata), len(images)))
    for entry in metadata + images:
        dst.extend(struct.pack('<IHBB', *entry))
    struct.pack_into('<I', dst, 0x1c, len(dst))
    return dst


def masks(g, original):
    """Four connected UV islands, not a rectangular fill over body and hands."""
    stock = g.bntx_decode_img(original, 'CMN_Character_Tatto_GirlTightsAll', mip=1).getchannel('R')
    if stock.size != (1024, 1024):
        raise ValueError(f'Unexpected stock tattoo UV size: {stock.size}')
    islands = stock.point(lambda value: 255 if value >= 128 else 0)
    for seed in ((148, 470), (436, 470), (147, 824), (447, 824)):
        if islands.getpixel(seed) not in (255, 127):
            raise ValueError(f'Missing leg or sole island at {seed}')
        ImageDraw.floodfill(islands, seed, 127)
    v, u = np.ogrid[:1024, :1024]
    legs = (np.asarray(islands) == 127) & (u < 588) & (v < 935)
    waist = (np.asarray(stock) >= 128) & (u >= 550) & (v >= 539) & (v <= 638)
    # CD_033 measured rear centre in the two mirrored leg islands.
    rear = np.interp(v, [383,408,436,465,494,523,550,579,606,644,677,703,725],
                     [84,88,94,101,108,113,116,118,122,130,137,141,139])
    seam = (abs(np.minimum(u, 594-u) - rear) <= 1.3) & (v >= 383) & (v < 727)
    full = (legs & (v >= 279)) | waist
    # The binary shader can express the scalloped silhouette, not the RGB
    # stitches. Mirror in the two leg charts, leaving daily masks untouched.
    scallop = np.rint(1.5*(1-np.cos((np.minimum(u, 594-u)-148)*np.pi/12)))
    tape = legs & (v >= 309) & (v <= 434) & (abs(u - (190 + .075*(v-309))) < 1.1)
    patterns = {
        'Crew': legs & (v >= 600),
        'Knee': legs & (v >= 503),
        'Tights': full,
        'Plain': full,
        'Seam': full & ~seam,
        'Long': legs & (v >= 430+scallop),
        'Long73': legs & (v >= 425+scallop),
        'LongStrap': (legs & (v >= 430+scallop)) | tape,
    }
    for kind, area in patterns.items():
        yield NAMES[kind], Image.fromarray(area.astype('u1')*255).convert('RGBA')


def write_masks(g, original):
    output = extend_archive(g, original)
    for name, image in masks(g, original):
        g.bntx_inject_img(output, 0, name, image, quality='-fast', binary_mip=True)
    return output
