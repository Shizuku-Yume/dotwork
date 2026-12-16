"""Packed outfit routing and optical hosiery regression cases."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
MOD = ROOT/'Z_FemaleGlamour'
sys.path.insert(0, str(MOD))

import couture_materials as materials
import hosiery

AUDIT = json.loads((ROOT/'data/model_geometry_audit.json').read_text())


def swatch(code, w=181, h=134, rear=False, limits=(.805,.53)):
    # Uniform screen-space samples across a projected cylinder.
    nx, y = np.meshgrid(np.linspace(-1., 1., w), np.linspace(*limits, h))
    nz = np.sqrt(np.maximum(0., 1.-nx*nx)) * (-1 if rear else 1)
    n = np.stack((nx, np.zeros_like(y), nz), axis=-1).reshape(-1, 3)
    xyz = np.stack((.091+.063*nx, y, -.012+.063*nz), axis=-1).reshape(-1, 3)
    return hosiery.shade(code, xyz, n).reshape(h, w, 3)


class HosieryTests(unittest.TestCase):
    def test_all_fibres_and_cuffs(self):
        finishes, measured = set(), {}
        self.assertEqual(set(hosiery.LOOK), materials.ADULT_CODES)
        for c, look in sorted(hosiery.LOOK.items()):
            finishes.add(look.finish)
            sample = swatch(c,limits=(.805,min(.53,look.top-.08) if look.top else .53))
            self.assertEqual(sample.dtype, np.uint8)
            luminance = sample[-1].astype(float)@[.2126, .7152, .0722]
            delta = luminance[len(luminance)//2] - max(luminance[0], luminance[-1])
            self.assertGreater(delta, 1., (c, look, delta))
            measured[look.finish] = min(delta, measured.get(look.finish, np.inf))
            if look.top:
                heights = np.array([look.top-.015, look.top-.005, look.top+.0025,
                                    look.top+.018, .801, .851])
                xyz = np.column_stack((np.full(6, .091), heights, np.full(6, .061)))
                normal = np.tile([0.,0.,1.], (6,1))
                rgb = hosiery.shade(c, xyz, normal)
                skin = np.array(materials.LIGHTSKIN_RGB[c])
                self.assertTrue(np.all(rgb[2] < skin))
                np.testing.assert_array_equal(rgb[3:], np.tile(skin, (3,1)))
                self.assertFalse(np.array_equal(rgb[0], rgb[1]))
        self.assertEqual(finishes, set(hosiery.FIBRES))
        self.assertEqual(len(finishes), 9)
        self.assertEqual({c for c in materials.ADULT_CODES if hosiery.preset(c)[0]=='Seam'},
                         {'031','031y'})
        front, back = swatch('031'), swatch('031', rear=True)
        self.assertTrue(np.all(back[-1,90] < front[-1,90]))
        np.testing.assert_array_equal(front[-1,10], back[-1,10])
        print('\nMinimum centre minus grazing luminance, by finish:')
        for key, value in sorted(measured.items()):
            print(f'  {key}: +{value:.2f}')
        print(f'All {sum(v.top is not None for v in hosiery.LOOK.values())} cuff styles: '
              'pinch below skin luminance, exposed samples exact LightSkin RGB.')

    def test_v2_pearl_and_lace(self):
        for key in ('sheer_white_20d','sheer_white_25d'):
            fibre = hosiery.FIBRES[key]
            self.assertTrue(.24 <= fibre.opacity <= .32)
            self.assertGreater(fibre.lustre, .10)
        # The two normals have identical grazing attenuation. Only the
        # production gloss lobe should raise the positive-X highlight.
        n = np.array([[.265,0,.964],[-.265,0,.964]])
        for code in ('025y','010'):
            rgb = hosiery.shade(code, np.array([[.091,.6,.055]]*2), n)
            self.assertGreater(int(rgb[0].sum()), int(rgb[1].sum()))
            fibre = hosiery.FIBRES[hosiery.LOOK[code].finish]
            self.assertLess(np.linalg.norm(rgb[1].astype(float)-materials.LIGHTSKIN_RGB[code]),
                            np.linalg.norm(rgb[1].astype(float)-fibre.tint))
        for c, look in hosiery.LOOK.items():
            if look.top is None:
                continue
            d = np.array([.046,.045,.042,.021,.005,.000,-.018])
            nx = np.sin(np.pi/16)
            normals = np.array([[0,0,1], [nx,0,np.sqrt(1-nx*nx)]])
            xyz = np.column_stack((np.full(len(d),-.091), look.top-d, np.full(len(d),.061)))
            front, scallop = [hosiery.shade(c, xyz, np.tile(normal, (len(d),1))) for normal in normals]
            np.testing.assert_array_equal(front[0], front[1])
            self.assertLess(int(front[2].sum()), int(scallop[2].sum()), c)
            self.assertLess(int(front[4].sum()), int(front[0].sum()), c)
            np.testing.assert_array_equal(front[-1], materials.LIGHTSKIN_RGB[c])
        print('Pearl opacity: 20D 0.25 / 25D 0.30; scalloped cuffs bounded to 45 mm.')

    def test_native_islands(self):
        stock = Image.new('L', (1024, 1024))
        draw = ImageDraw.Draw(stock)
        for x0, x1 in ((32, 272), (322, 562)):
            draw.rectangle((x0, 280, x1, 732), fill=255)
            draw.rectangle((x0+72, 772, x1-72, 900), fill=255)
        draw.rectangle((670, 110, 954, 642), fill=255)
        draw.rectangle((600, 704, 888, 849), fill=255)
        g = SimpleNamespace(bntx_decode_img=lambda *a, **k: stock.convert('RGBA'))
        masks = {name: np.asarray(im)[:,:,0] for name, im in hosiery.masks(g, None)}
        self.assertEqual(masks.keys(), set(hosiery.NAMES.values()))
        for kind, name in hosiery.NAMES.items():
            mask = masks[name]
            self.assertTrue(np.all(np.isin(mask, [0,255])))
            self.assertFalse(mask[700:, 600:].any())
            self.assertEqual(mask[824, 147], 255)
            self.assertEqual(mask[800, 447], 255)
            self.assertEqual(mask[550, 770] == 255, kind in ('Plain','Seam','Tights'))
            self.assertEqual(mask[330, 765], 0)
        self.assertEqual(masks[hosiery.NAMES['Seam']][465,101], 0)
        self.assertEqual(masks[hosiery.NAMES['Seam']][465,493], 0)
        self.assertEqual(masks[hosiery.NAMES['Seam']][465,106], 255)
        self.assertEqual(masks[hosiery.NAMES['Long']][426,148], 0)
        self.assertEqual(masks[hosiery.NAMES['Long73']][426,148], 255)
        for kind, base in [('Long',430), ('Long73',425)]:
            mask = masks[hosiery.NAMES[kind]]
            self.assertEqual([int(mask[base, u]) for u in (148,160,434,446)], [255,0,0,255])
            self.assertTrue(np.all(mask[base+3, 140:175] == 255))
        for kind, first in [('Crew',600), ('Knee',503), ('Tights',280)]:
            mask = masks[hosiery.NAMES[kind]]
            self.assertFalse(mask[:first,148].any())
            self.assertTrue(np.all(mask[first:733,148] == 255))


def asset_table_check(g):
    """Build a miniature AssetTable in memory. No native rows or models."""
    defaults = [(aid,'CD_'+look[0]) for aid,look in g.LOOKS.items()]
    variants = [(g.DEFAULTS['CD_044'],'CD_027y'), (g.DEFAULTS['CD_027'],'CD_027y'),
                (g.DEFAULTS['CD_049'],'CD_049y'), (g.DEFAULTS['CD_098'],'CD_049y')]
    stock = [('AID_オルヘル','BD_221'),('AID_老人女','BD_221'),('AID_トロイア','BD_228c'),
             ('AID_タホウニア','CD_114'),('AID_タホウニア','CD_114y'),('AID_トロイア','CD_145')]
    records = defaults+variants+stock
    data = bytearray(0x40+0x180*len(records))
    rel = []
    strings = bytearray('アセットテーブル\0Heels\0'.encode())
    strings_at = {}

    def pointer(offset, target):
        rel.append(offset)
        struct.pack_into('<Q', data, offset, target)

    def string(offset, value):
        strings_at[offset] = len(strings)
        strings.extend(value.encode()+b'\0')

    pointer(0x28, 0x40)
    struct.pack_into('<H', data, 0x12, len(records))
    for i, (aid, mid) in enumerate(records):
        rec = 0x40+i*0x180
        string(rec+0x30, mid)
        options = ['JID_無職','デフォルト衣装'] if i < len(defaults) else ['イベント']
        struct.pack_into('<HH', data, rec+0x20, len(options),16)
        group = len(data)
        data.extend(bytes(16*len(options)))
        pointer(rec+0x28, group)
        for j, option in enumerate(options):
            terms = len(data)
            data.extend(bytes(16))
            struct.pack_into('<HH', data, group+16*j, 2,8)
            pointer(group+16*j+8, terms)
            string(terms,aid)
            string(terms+8,option)
    base = len(data)+(len(rel)+len(strings_at))*8+8
    for offset, target in strings_at.items():
        pointer(offset, base+target)
    header = struct.pack('<IIII16x', 32+base+len(strings), len(data), len(rel), 1)
    table = header+data+struct.pack(f'<{len(rel)}Q', *rel)+bytes(8)+strings

    def compatibility(mid, _):
        return True, AUDIT[mid[3:]]['has_bare_feet']

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/'GameData').mkdir()
        (root/'GameData/AssetTable.bin').write_bytes(table)
        with (patch.object(g, 'BASE_ROMFS', root), patch.object(g,'OUT_ROMFS',root/'output'),
              patch.object(g, 'LIGHTSKIN_AT', root/'GameData/AssetTable.bin'),
              patch.object(g, 'model_compatibility_info', side_effect=compatibility),
              patch.object(g.legwear, 'uses_make', return_value=False)):
            _, fitted_shoes, _ = g.patch_asset_table({})
            out = (g.OUT_ROMFS/'GameData/AssetTable.bin').read_bytes()
        for i,(aid,_) in enumerate(records):
            rec = 32+0x40+i*0x180
            first = 32+struct.unpack_from('<Q',out,rec+0x28)[0]
            branches = []
            for j in range(struct.unpack_from('<H',out,rec+0x20)[0]):
                count,ptr = struct.unpack_from('<H6xQ',out,first+16*j)
                terms = struct.unpack_from(f'<{count}Q',out,32+ptr)
                branches.append([out[32+t:out.index(0,32+t)].decode() for t in terms])
            if i < len(defaults):
                guard = ['!AID_老オルヘル'] if aid=='AID_オルヘル' else []
                assert branches == [[aid,'JID_無職',*guard],[aid,*guard]]
            else:
                assert branches == [[aid,'イベント']]
            if i>=len(defaults)+len(variants):
                assert struct.unpack_from('<H',out,rec+0x98)[0] == 0
                assert records[i][1] not in fitted_shoes
        shoes = []
        for i in range(len(defaults),len(defaults)+len(variants)):
            rec = 32+0x40+i*0x180
            count, = struct.unpack_from('<H',out,rec+0x98)
            ptr, = struct.unpack_from('<Q',out,rec+0xa0)
            offsets = struct.unpack_from(f'<{count}Q',out,32+ptr)
            shoes.append(tuple(out[32+j:out.index(0,32+j)].decode().split('(')[0] for j in offsets))
        expected = [('AC_968','AC_858'), ('AC_926','AC_858'),
                    ('AC_974','AC_834'), ('AC_966','AC_834')]
        print('Synthetic AssetTable readback:', shoes,
              'shortest footwear:', fitted_shoes['CD_027y'], fitted_shoes['CD_049y'])
        assert shoes == expected
        assert fitted_shoes['CD_027y'] == '926' and fitted_shoes['CD_049y'] == '974'


def _label(draw, xy, text, size=18, colour='#1d3635', anchor='la'):
    draw.text(xy, text, font=ImageFont.load_default(size=size), fill=colour, anchor=anchor)


def _plate(title, subtitle, height):
    canvas = Image.new('RGB', (1560, height), '#eeefec')
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0,0,1560,118), fill='#142e31')
    _label(draw, (42,18), title, 39, '#ffffff')
    _label(draw, (44,75), subtitle, 19, '#b6d7d2')
    _label(draw, (1517,31), 'TRACK A   V2    /    81b0fbd0', 21, '#a2d9c8', 'ra')
    return canvas, draw


def preview_hosiery(path):
    canvas, draw = _plate('Hosiery   /   pearl & lace',
                          'Synthetic cylinders, front + back. Colour before lighting and texture compression.', 1290)
    examples = [
        ('050','Black 15D'), ('098','Black 20D'), ('031','Back seam 20D'),
        ('037','Pearl 20D  /  25%'), ('024','Pearl 25D  /  30%'), ('091','Milk white 30D'),
        ('033','Caramel 15D'), ('054','Plum 15D'), ('021','Charcoal 15D'),
        ('049','Crimson facing'), ('010','Ivory facing'), ('100','Single tape'),
    ]
    for i, (c, label) in enumerate(examples):
        x, y = 36+(i%3)*500, 143+(i//3)*228
        draw.rounded_rectangle((x,y,x+486,y+214), radius=13, fill='#ffffff')
        _label(draw, (x+16,y+11), label, 21)
        _label(draw, (x+469,y+13), 'CD_'+c, 16, '#54716f', 'ra')
        for rear in (False, True):
            sample = swatch(c, 221, 128, rear)
            canvas.paste(Image.fromarray(sample), (x+17+rear*230,y+45))
        look = hosiery.LOOK[c]
        if look.top is None:
            desc = 'Continuous'
        else:
            desc = f'Lace top at {look.top:.2f} m'
        _label(draw, (x+16,y+181), desc, 16, '#54716f')
        skin = materials.LIGHTSKIN_RGB[c]
        draw.rounded_rectangle((x+350,y+183,x+371,y+201), radius=3, fill=skin)
        _label(draw, (x+472,y+181), '#'+bytes(skin).hex().upper(), 16, '#54716f', 'ra')
    for i, (c, label) in enumerate([('025y','Pearl 20D'), ('049','Crimson'), ('100','Black + tape')]):
        x, y = 36+i*500, 1056
        draw.rounded_rectangle((x,y,x+486,y+160), radius=13, fill='#ffffff')
        _label(draw, (x+16,y+12), label+'   /   45 mm cuff detail', 19)
        _label(draw, (x+469,y+14), 'CD_'+c, 16, '#54716f', 'ra')
        top = hosiery.LOOK[c].top
        sample = swatch(c, 454, 100, limits=(top+.011,top-.054))
        canvas.paste(Image.fromarray(sample), (x+16,y+45))
    _label(draw, (42,1240), 'Synthetic albedo, not an in-game render. Binary skin masks retain a scalloped edge and one tint, not continuous RGB gradients.', 18)
    canvas.save(path/'hosiery-swatches-v2.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview-dir', type=Path)
    parser.add_argument('--generator', action='store_true',
                        help='Exercise the AssetTable writer on synthetic owner and event rows.')
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(
        unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if not result.wasSuccessful():
        raise SystemExit(1)
    if args.generator:
        import make_female_glamour as g
        asset_table_check(g)
    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        preview_hosiery(args.preview_dir)
