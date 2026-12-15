"""Extra garment masks in character_default without altering stock masks or body maps."""
import struct

import numpy as np
from PIL import Image, ImageDraw

import evening


STYLES = ('Crew', 'Knee', 'Long', 'Plain', 'Diamond', 'Petal', 'Seam', 'Dot', 'Bias', 'Lace',
          'Violet', 'Feather', 'Knit', 'Stars', 'Floret', 'Chevron',
          'Sprig', 'Argyle', 'Scallop', 'Ribbon', 'Snow', 'Rib')
NAMES = {k: 'CMN_Character_Tatto_Z' + k for k in STYLES}


def extend_archive(g, src):
    """Append BRTI descriptors and mip storage to the dump's Ounc BNTX.

    Insert space in three places (pointer list, strings/dictionary and BRTIs).
    The original tiled image block moves as a unit, without recompression.
    Reuse the stock 1024-square tattoo descriptor for all additional textures.
    """
    textures = g.bntx_find_brtis(src)
    template = textures['CMN_Character_Tatto_GirlTightsLeg']
    names_to_add = [*NAMES.values(), *(name for name, _ in evening.WAISTS.values())]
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
    """Separate the hip, leg and foot islands from the stock All torso mask."""
    stock = g.bntx_decode_img(original, 'CMN_Character_Tatto_GirlTightsAll', mip=1).getchannel('R')
    islands = stock.point(lambda value: 255 if value >= 128 else 0)
    # Isolate both legs and sole islands; exclude the palm and torso clusters.
    for x,y in [(148,470), (436,470), (147,824), (447,824)]:
        assert islands.getpixel((x,y)) in (255, 127)
        ImageDraw.floodfill(islands, (x,y), 127)
    v,u = np.ogrid[:1024,:1024]
    legs = (np.asarray(islands) == 127) & (u < 588) & (v < 935)
    # Only the lower hip portion of the right-hand island belongs to the
    # waistband. Don't touch the torso, neck, hands or nails.
    waist = (np.asarray(stock) >= 128) & (u >= 550) & (v >= 539) & (v <= 638)
    phase = np.pi * (u-5) / 24
    petals = np.cos(phase) + np.cos((v-463)*np.pi/22)
    holes = (np.abs(petals) > 1.62) & (v < 708)
    x = np.abs((u+12) % 44 - 22)
    y = np.abs((v+14) % 60 - 30)
    diamonds = (np.abs(x/22 + y/30 - 1) < .135) & (v < 709)
    # Mirrored rear centreline, sampled at ankle, calf, knee and thigh on CD_033.
    rear = np.interp(v, [383,408,436,465,494,523,550,579,606,644,677,703,725],
                     [84,88,94,101,108,113,116,118,122,130,137,141,139])
    seam = (np.abs(np.minimum(u,594-u)-rear) < 2.0) & (v < 727)
    dots = ((u + 11*((v//24)%2))%22-11)**2 + (v%24-12)**2 < 11
    bias = (np.minimum(u,594-u) + v*.68) % 40
    lace_top = 419 + 6*np.cos(phase)
    openwork = (np.cos(phase*2) * np.cos((v-lace_top)*.42) < -.20) & (v < lace_top+44)
    # Mirror the design on the two leg UVs, keeping pattern cuts off the sole.
    across = np.minimum(u,594-u)
    dx = ((across + 24*((v//52)%2)) % 48) - 24
    dy = (v % 52) - 26
    flower = np.hypot(dx,dy) < 8 + 3.2*np.cos(5*np.arctan2(dy,dx))
    star = (np.abs(dx)**.55 + np.abs(dy)**.55 < 4.0)
    chevron = ((v + .68*np.abs(across%50 - 25))%31 < 4)
    plume = (np.abs(across - rear - 19*np.sin(v*.051)) < 3) | ((np.abs(across-rear)<18) & chevron)
    cables = (np.abs(np.sin(across*.21) - .82*np.sin(v*.16)) < .23)
    violets = (np.abs(across - 173) < 54) & flower
    vine = 170 + 15*np.sin(v*.045)
    node = (v % 30) - 15
    side = 1 - 2*((v//30) % 2)
    lx = across - (170 + 15*np.sin((v-node)*.045) + side*11)
    leaf = (np.abs(side*lx*.87 - node*.5)/13 + np.abs(lx*.5 + side*node*.87)/7) < 1
    sprig = (np.abs(across - vine) < 3) | leaf
    harl = np.abs((across+14) % 56 - 28)/28 + np.abs((v+18) % 72 - 36)/36
    hem = 548 + 8*np.cos(phase*2)
    eyelets = (((u+7) % 24 - 12)**2 + (v-578)**2 < 20) | (((u+19) % 24 - 12)**2 + (v-601)**2 < 20)
    bx = np.abs((across + 20*((v//44)%2)) % 40 - 20)
    by = (v % 44) - 22
    bow = ((bx < 4) & (np.abs(by) < 4)) | ((bx >= 4) & (bx < 14) & (np.abs(by) < (bx-4)*.75))
    fx = ((across + 28*((v//56)%2)) % 56) - 28
    fy = (v % 56) - 28
    flake = np.hypot(fx,fy) < 3.5 + 10*np.abs(np.cos(3*np.arctan2(fy,fx)))
    ribs = ((across + 2*np.sin(v*.09)) % 12) < 4
    patterns = {
        'Crew': v >= 634 + 3*np.cos(phase*2),
        'Knee': v >= 541 + 4*np.cos(phase),
        'Long': v >= 430 + 5*np.cos(phase),
        'Plain': v >= 279,
        'Diamond': (v >= 279) & ~diamonds,
        'Petal': (v >= 438 + 6*np.cos(phase)) & ~holes,
        'Seam': (v >= 279) & ~seam,
        'Dot': (v >= 279) & ~(dots & (v < 716)),
        'Bias': (v >= 279) & ~(((bias < 3.5) | ((bias > 8) & (bias < 10))) & (v < 708)),
        'Lace': (v >= lace_top) & ~openwork,
        'Violet': (v >= 406+7*np.sin(phase)) & ~(violets & (v < 713)),
        'Feather': (v >= 279) & ~(plume & (v < 718)),
        'Knit': (v >= 530+6*np.cos(phase)) & ~(cables & (v < 714)),
        'Stars': (v >= 279) & ~(star & (v < 715)),
        'Floret': (v >= 428+6*np.cos(phase)) & ~(flower & (v < 711)),
        'Chevron': (v >= 279) & ~(chevron & (v < 710)),
        'Sprig': (v >= 279) & ~(sprig & (v < 712)),
        'Argyle': (v >= 279) & ~((harl < .62) & (v < 710)),
        'Scallop': (v >= hem) & ~(eyelets & (v < 640)),
        'Ribbon': (v >= 279) & ~(bow & (v < 714)),
        'Snow': (v >= 279) & ~(flake & (v < 711)),
        'Rib': (v >= 545 + 3*np.cos(phase)) & ~(ribs & (v < 716)),
    }
    for key, area in patterns.items():
        bitmap = legs & area
        if key in ('Plain', 'Diamond', 'Seam', 'Dot', 'Bias', 'Feather', 'Stars', 'Chevron',
                   'Sprig', 'Argyle', 'Ribbon', 'Snow'):
            bitmap |= waist
        yield NAMES[key], Image.fromarray(bitmap.astype(np.uint8)*255).convert('RGBA')


def write_masks(g, original):
    output = extend_archive(g, original)
    for name, image in masks(g, original):
        g.bntx_inject_img(output, 0, name, image, quality='-fast', binary_mip=True)
    for name, image in evening.waist_masks():
        g.bntx_inject_img(output, 0, name, image, quality='-fast', binary_mip=True)
    return output
