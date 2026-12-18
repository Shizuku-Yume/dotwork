"""Local, separate material edition for the game's named look-check preset."""
from compression import zstd

import numpy as np
from PIL import Image

from ac_mesh import g
import packed_gate


def _inner(code, body):
    # The ordinary garment remains unchanged. Reuse exactly the same CD
    # triangles and UV islands, but replace the inner textile on this copy.
    w = g.wardrobe
    indices, samples, gutter = w._atlas(g)
    live = (samples[:,6] < .5) & (samples[:,1] < 1.345) & (samples[:,1] > .72)
    p = samples[live,:3]
    skin = np.full(p.shape, g.hosiery.LIGHTSKIN_RGB[code], 'f')
    relief = np.zeros(len(p),'f')
    w.figure.shade(code, p, skin, relief)
    y = p[:,1]
    # Fade the base knit below the open panels, not across the entire leg.
    blend = np.clip((y-.736)/.064,0,1)
    weight = blend*blend*(3-2*blend)
    start = body.index(b'BNTX')
    key = 'CD_'+code
    bc = np.array(g.bntx_decode_img(body, key+'_BC', start))
    rgb = bc.reshape(-1,4)
    dst = indices[live]
    old = rgb[dst,:3].astype('f')
    rgb[dst,:3] = np.rint(old+(skin-old)*weight[:,None]).clip(0,255)
    height = np.zeros(len(rgb), 'f')
    height[dst] = relief
    for to, src in gutter:
        rgb[to] = rgb[src]
        height[to] = height[src]
    normal = np.array(g.bntx_decode_img(body, key+'_NM', start))
    dv,du = np.gradient(height.reshape(bc.shape[:2]))
    affected = np.zeros(len(rgb), bool)
    affected[dst] = weight > 0
    for to, src in gutter:
        affected[to] = affected[src]
    zone = affected.reshape(bc.shape[:2])
    normal[zone,:3] = np.rint(128-np.clip(du[zone]*90,-55,55))[:,None]
    normal[zone,3] = np.rint(128+np.clip(dv[zone]*90,-55,55))
    desc = g.bntx_find_brtis(body, start)[key+'_BC']
    if desc['fmt'] >> 8 == 0x20:
        w.inject_bc7(g, body, desc, Image.fromarray(bc))
    else:
        g.bntx_inject_img(body, start, key+'_BC', Image.fromarray(bc))
    g.bntx_inject_img(body, start, key+'_NM', Image.fromarray(normal))
    # Verify the two local relief zones on decoded, not pre-compression, maps.
    decoded = np.asarray(g.bntx_decode_img(body,key+'_BC',start)).reshape(-1,4)
    nm = np.asarray(g.bntx_decode_img(body,key+'_NM',start)).reshape(-1,4)
    report = {}
    for name, mask in [('upper',y>1.), ('lower',y<1.)]:
        active = mask & (relief > .1)
        region = dst[active]
        contrast = np.linalg.norm(decoded[region,:3].astype(float)-g.hosiery.LIGHTSKIN_RGB[code],axis=1)
        if not len(region) or np.max(contrast) < 15 or np.ptp(nm[region,0]) < 3:
            raise ValueError(f'{key}: no packed detail in {name} panel')
        report[name] = dict(texels=len(region), contrast=round(float(contrast.max()),2))
    return report


def build(code):
    mid = 'CD_'+code
    if mid not in g.PERSONAL or mid not in g.fitted._ACCESSORIES:
        raise ValueError(f'{mid}: no independent fitting preset')
    cloth = g.fitted._ACCESSORIES[mid]
    preview = '7'+cloth[1:]
    report = {}
    for src, target in [(mid,'CD_'+preview+code[3:]), ('AC_'+cloth,'AC_'+preview)]:
        folder = f'Character/{src[:2]}/{src[3:]}'
        raw = bytearray(zstd.decompress((g.OUT_ROMFS/folder/(src+'.bfres.zst')).read_bytes()))
        mat_root = g.BASE_ROMFS if src == mid else g.OUT_ROMFS
        matb = bytearray(zstd.decompress((mat_root/folder/(src+'.matb.zst')).read_bytes()))
        if src == mid:
            report.update(_inner(code,raw))
        else:
            start = raw.index(b'BNTX')
            image = g.bntx_decode_img(raw,src+'_BC',start)
            # Two physical sides per lined piece; a single 50% alpha per
            # side would already obscure three quarters of the underlayer.
            image.putalpha(image.getchannel('A').point(lambda a: round(a*.095)))
            g.bntx_inject_img(raw,start,src+'_BC',image)
        g.bfres_rename_model(raw,src,target)
        g.matb_rename_and_fix_hashes(matb,src,target)
        out = g.OUT_ROMFS/'Character'/target[:2]/target[3:]
        out.mkdir(parents=True,exist_ok=True)
        out.joinpath(target+'.matb.zst').write_bytes(zstd.compress(matb))
        path = out/(target+'.bfres.zst')
        path.write_bytes(zstd.compress(raw))
        packed = zstd.decompress(path.read_bytes())
        packed_gate.check_asset(target, packed, g)
        if src != mid:
            alpha = g.bntx_decode_img(packed,target+'_BC',packed.index(b'BNTX')).getchannel('A')
            report['alpha_max'] = alpha.getextrema()[1]
            if not 0 < report['alpha_max'] < 48:
                raise ValueError(f'{target}: unexpected fabric opacity')
    return report
