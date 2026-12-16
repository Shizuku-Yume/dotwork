#!/usr/bin/env python3
"""Lighten the skin tone of the darker-skinned playable women.

Reads the game's GameData/AssetTable.bin (update 131072), rewrites the skin
colour (RGBA at +0x118 of each 0x180-byte appearance record) of the records
listed below and writes romfs/GameData/AssetTable.bin next to this script.

The characters keep their order from dark to light. Each one's darkest stock
tone is mapped onto OUT_LO..OUT_HI (luminance): the darkest character lands on
warm beige (OUT_LO), the lightest on the game's fair skins (OUT_HI), so the darkest
change the most in absolute terms and the light ones still visibly lighten.
CURVE < 1 lifts the middle of the range. All tones of a character are scaled
by the same factor, then half-blended with a stock game tone of the same
luminance so the result is not oversaturated.

Usage: python3 make_lightskin.py [path/to/romfs]
"""
import hashlib
import struct
import sys
from pathlib import Path

DIGEST = '12e267fb5fa2b7645437428d2c478771d25478a2331830bde42cd1106f27f417'
SKIN = 0x118
OUT_LO, OUT_HI, CURVE = 170, 205, 0.85
# Stock tones (R, G, B) used for the blend: Il-Lara, Anna, Anatolia, Alexandra, Catania.
ANCHORS = [(0xb7, 0x9b, 0x86), (0xcd, 0xb0, 0xa0), (0xd0, 0xbc, 0xb4), (0xe3, 0xc4, 0xb8), (0xe2, 0xca, 0xc1)]
# Record offsets per character (from the Native Appearance catalog plus every
# record whose conditions name the character's AID_ token).
PEOPLE = [
    ('Noctula', [0xc1fc0, 0xc2440, 0x157cc0, 0x157e40, 0x1768c0, 0x176a40, 0x1aa340, 0x1aa4c0, 0x2041c0, 0x204340, 0x217e40, 0x219040]),
    ('Nydine', [0xc3c40]),
    ('Jurah', [0xcc640]),
    ('Chiara', [0xd4440]),
    ('Theodora', [0x9d6c0, 0x9f4c0, 0x14e240, 0x14e3c0, 0x14e6c0, 0x167d40, 0x167ec0, 0x16ffc0, 0x170140, 0x1a3140, 0x1a3440, 0x1fb4c0, 0x1fb640, 0x1fb940, 0x1fbac0, 0x20dc40, 0x215140, 0x240dc0]),
    ('Kalla', [0xce440]),
    ('Esmeralda', [0xad8c0, 0xadd40]),
    ('Jasmine', [0xc64c0, 0x159640, 0x1597c0, 0x159940, 0x177c40, 0x1abb40, 0x1abcc0, 0x1abe40, 0x2056c0, 0x205840, 0x218a40]),
    ('Ludia', [0xafcc0, 0xb0140]),
    ('Loretta', [0xb2240]),
    ('Lilian', [0xb65c0]),
    ('Fianna', [0xb0740, 0xb1040, 0x1528c0, 0x152bc0, 0x172cc0, 0x172e40, 0x1a65c0, 0x1a68c0, 0x1ff9c0, 0x1ffb40, 0x213340, 0x213ac0]),
    ('Halvin', [0xbddc0]),
    ('Mu', [0xb95c0, 0xb9bc0]),
    ('Leda', [0x9f640, 0x9fdc0, 0x9ff40, 0xa00c0, 0xa0b40]),
    ('Mikaela', [0xba1c0]),
    ('Tialla', [0xa7bc0, 0xa8040]),
    ('Aswan', [0xc88c0]),
    ('Inyoni', [0xc58c0]),
    ('Cleobulus', [0xc7240]),
    ('Aurora', [0xcf040]),
    ('Ultand', [0xa9240]),
    ('Dante', [0xac0c0, 0xac840]),
]


def lum(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def reference(target):
    """A stock skin tone interpolated between ANCHORS, scaled to `target` luminance."""
    anchors = sorted(ANCHORS, key=lum)
    base = anchors[0] if target <= lum(anchors[0]) else anchors[-1]
    for a, b in zip(anchors, anchors[1:]):
        if lum(a) <= target <= lum(b):
            f = (target - lum(a)) / (lum(b) - lum(a))
            base = tuple(x + (y - x) * f for x, y in zip(a, b))
            break
    return tuple(x * target / lum(base) for x in base)


def tone(rgb, k):
    s = [x * k for x in rgb]
    r = reference(lum(s))
    return tuple(min(255, round((a + b) / 2)) for a, b in zip(s, r))


def main():
    here = Path(__file__).resolve().parent
    romfs = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parents[1] / 'nup_dump/base/romfs'
    data = bytearray((romfs / 'GameData/AssetTable.bin').read_bytes())
    if hashlib.sha256(data).hexdigest() != DIGEST:
        sys.exit('AssetTable.bin is not the update 131072 original')
    stock = {name: [struct.unpack_from('<4B', data, at + SKIN) for at in offsets] for name, offsets in PEOPLE}
    darkest = {name: min(lum(c) for c in colours) for name, colours in stock.items()}
    # Anchor the scale to the stock palette, independent of which
    # characters opt out. Their original records are never rewritten.
    lo, hi = lum((0x58,0x45,0x3e)), lum((0xc2,0xa8,0x9f))
    for name, offsets in PEOPLE:
        target = OUT_LO + ((darkest[name] - lo) / (hi - lo)) ** CURVE * (OUT_HI - OUT_LO)
        k = target / darkest[name]
        for at, c in zip(offsets, stock[name]):
            struct.pack_into('<4B', data, at + SKIN, *tone(c[:3], k), c[3])
        olds = sorted({'#%02x%02x%02x' % c[:3] for c in stock[name]})
        news = sorted({'#%02x%02x%02x' % tone(c[:3], k) for c in stock[name]})
        print(f'{name:10s} {darkest[name]:5.1f} -> {target:5.1f}  {" ".join(olds)} -> {" ".join(news)}')
    out = here / 'romfs/GameData/AssetTable.bin'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    print('wrote', out)


if __name__ == '__main__':
    main()
