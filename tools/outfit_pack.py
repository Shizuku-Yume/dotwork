"""Build Blender garments against the actual reconstructed CD, never the raw torso."""
from compression import zstd
from functools import cache
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

import ac_mesh
import fabric_bake
import packed_gate
import look_legwear
import upper_fit


g = ac_mesh.g
CHANNELS = ('BC', 'NM', 'MU')
SHEER = {'lace', 'chiffon', 'organza', 'hosiery'}

def draft(code, p):
    # The support layer ends inside the new garment. The old asymmetric
    # peaks and bow would protrude through the back and arm openings.
    x, _, z = p.T
    u = np.minimum(abs(x)/.128, 1.)
    front = np.clip((z+.060)/.16, 0, 1)
    neck = 1.134 + front*(.129-.059*u**2) + .009*u
    hem = 1.048 + .012*u
    waist = look_legwear._waist(p) if look_legwear.FOUNDATIONS[code][3] is None else .928+.022*u**1.4
    return neck, hem, waist


def shade(code, p, n, arms):
    lining, _, _, top, *_ = look_legwear.FOUNDATIONS[code]
    skin = g.hosiery.LIGHTSKIN_RGB[code]
    rgb = np.full(p.shape, skin, 'u1')
    height = np.zeros(len(p), 'f')
    legs = (~arms) & (p[:,1] < 1.015)
    rgb[legs] = look_legwear.shade(code, p[legs], n[legs], skin)
    # Use the same edge field for the physical cut and the dyed binding.
    garment = (~arms) & (p[:,1] >= .720) & (p[:,1] < 1.345)
    q = p[garment]
    y = q[:,1]
    upper, lower, waist = draft(code, q)
    opening, depth, _ = g.wardrobe.underlayers._pattern(code, abs(q[:,0]), y, q[:,2], waist, top is None)
    edge = np.maximum(np.minimum(opening,depth), np.minimum(upper-y, y-lower))
    trim = np.exp(-((edge-.004)/.002)**2)
    ink = np.array(tuple(bytes.fromhex(lining)))
    rgb[garment] = np.where((edge >= 0)[:,None], ink+(255-ink)*.25*trim[:,None], rgb[garment])
    height[garment] = .65*trim
    return rgb, height


def _surface(raw):
    names, palette, shapes = g.parse_bfres_all_lods(raw)
    # Reconstructed CD partitions one continuous surface into two draw calls.
    parts = []
    for s in shapes:
        if s['name'].endswith(('_Body__Mat_Body', '_Dress__Mat_Dress')):
            parts.append(g.read_lod_geom(raw, s, 0))
    p, n, uv, f, j, w = g.fitted._join(parts)
    return dict(p=p, n=n, uv=uv, f=f[f.any(1)], j=j, w=w,
                palette=np.asarray([names[i] for i in palette]))


def _atlas(materials):
    if len(materials) > 8:
        raise ValueError('More than eight distinct garment fabrics')
    maps = [Image.new('RGBA', size, fill) for size, fill in (
        ((2048,1024), (0,0,0,0)), ((1024,256), (128,)*4), ((1024,256), (0,0,255,255)))]
    rects = {}
    for k, (fabric, color) in enumerate(materials):
        # Fixed islands across levels, aligned to ASTC blocks. Sample inside
        # the 16-pixel gutter even when the piece fills its local UV square.
        x, y = (k%4)*512, (k//4)*512
        rects[fabric, color] = (x, y)
        tiles = fabric_bake.bake(fabric, (512,512), dye=tuple(bytes.fromhex(color)))
        maps[0].paste(tiles['BC'], (x,y))
        for target, key in zip(maps[1:], CHANNELS[1:]):
            channels = [c.resize((256,128), Image.Resampling.LANCZOS) for c in tiles[key].split()]
            target.paste(Image.merge('RGBA', channels), (x//2,y//4))
    return rects, maps


def _parts(data, rects):
    opaque, sheer = [], []
    for k, key in enumerate(map(tuple, data['materials'])):
        p,n,uv,f,j,w = (data[f'{k}_{a}'] for a in ('p','n','uv','f','j','w'))
        if not ((uv >= 0) & (uv <= 1)).all() or f.min() < 0 or f.max() >= len(p):
            raise ValueError(f'Invalid local UV or index in piece {k}')
        uv = (uv * 480 + 16 + rects[key]) / (2048,1024)
        (sheer if key[0] in SHEER else opaque).append((p,n,uv,f,j,w))
    return opaque, sheer


@cache
def _carrier():
    donor = zstd.decompress((g.BASE_ROMFS/'Character/CD/023/CD_023.bfres.zst').read_bytes())
    template, inv = g.build_ac024_foot_carrier_template(donor, full_leg=True, sleeves=True)
    names, palette, _ = g.parse_bfres_all_lods(template)
    slots = {names[palette[i]]: i for i in inv}
    return template, inv, slots, g.veil.material(g)


def build(code, *, study=False):
    key = 'AC_'+g.fitted._ACCESSORIES['CD_'+code]
    template, inv, slots, material = _carrier()
    raw = zstd.decompress((g.OUT_ROMFS/f'Character/CD/{code}/CD_{code}.bfres.zst').read_bytes())
    visible, _ = ac_mesh.visible(template)
    lods, shadows = [], []
    materials = {}
    with TemporaryDirectory() as folder:
        work = Path(folder)
        np.savez(work/'body.npz', **_surface(raw), names=list(slots), slots=list(slots.values()))
        subprocess.run([os.environ['FEFW_BPY_PYTHON'], Path(__file__).with_name('blender_outfit.py'),
                        work, 'study' if study else code], check=True)
        for level in range(5):
            with np.load(work/f'{level}.npz') as data:
                materials.update(dict.fromkeys(map(tuple, data['materials'])))
        rects, maps = _atlas(materials)
        for level, ld in enumerate(visible['lods']):
            with np.load(work/f'{level}.npz') as data:
                opaque, sheer = _parts(data, rects)
            for piece in opaque + sheer:
                upper_fit.adjust(piece, slots)
            mesh = g.fitted._join(opaque + sheer)
            if len(mesh[0]) > ld['end_v']-ld['first_v'] or mesh[3].size > ld['idx_cnt']:
                raise ValueError(f'{key} LOD{level}: {len(mesh[0])}v/{len(mesh[3])}t exceeds allocation')
            lods.append(mesh)
            if level >= 3 and opaque:
                shadows.append(g.fitted._join(opaque))
            if level == 0:
                offset = 0
                panels = []
                for pos,_,_,faces,_,_ in opaque + sheer:
                    half = len(pos)//2
                    if (len(pos) == 2*half and 3 <= half <= 512 and len(faces) == 4*(half-1)
                            and np.max(np.linalg.norm(pos[:half]-pos[half:], axis=1)) < .006):
                        panels.append((offset, half))
                    offset += len(pos)
    g.write_skinned_ac_shoe(key, template, inv, lods, maps[0], matb=material,
                            shadow_lods=shadows, cloth_maps=maps[1:])
    path = g.OUT_ROMFS/f'Character/AC/{key[3:]}/{key}'
    result = zstd.decompress(path.with_suffix('.bfres.zst').read_bytes())
    packed_gate.check_asset(key, result, g)
    for i, expected in enumerate(lods):
        packed = ac_mesh.mesh(result, i)
        used, indices = np.unique(expected[3].ravel(), return_inverse=True)
        np.testing.assert_array_equal(packed['f'], indices.reshape(-1,3))
        for a, values in zip(('p','n','uv','f','j','w'), expected):
            if a == 'f':
                continue
            compare = values[used].astype('f2' if a=='uv' else 'f')
            np.testing.assert_allclose(packed[a], compare, atol=.002 if a=='n' else 0)
    record = zstd.decompress(path.with_suffix('.matb.zst').read_bytes())
    expected = bytearray(material)
    g.matb_rename_and_fix_hashes(expected, 'AC_024', key)
    if record != expected:
        raise ValueError(f'{key} material pass or texture binding mismatch')
    return panels
