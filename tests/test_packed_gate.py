"""Synthetic packed-BFRES fixtures; no game inputs."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
sys.path.insert(0, str(ROOT / 'Z_FemaleGlamour'))
import packed_gate
import make_female_glamour as G

ATTRS = (('_p0', 0x1805, 0), ('_n0', 0x0e02, 12), ('_t0', 0x0e02, 16),
         ('_c0', 0x0b01, 20), ('_u0', 0x1205, 24), ('_i0', 0x0b03, 28), ('_w0', 0x1905, 32))
TAN = G.pack_snorm10(np.array([1.0, 0.0, 0.0]), 0)


def lod(scale=1.0, pad_rows=1, p=None, n=None, uv=None, f=None, idx=None, w=None):
    P = np.array([[0, 0, .2], [.1, 0, .2], [.1, .1, .2], [0, .1, .2]], 'f') * scale if p is None else np.asarray(p, 'f')
    N = np.tile([0., 0., 1.], (len(P), 1)).astype('f') if n is None else np.asarray(n, 'f')
    UV = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], 'f')[:len(P)] if uv is None else np.asarray(uv, 'f')
    F = np.vstack((np.array([[0, 1, 2], [0, 2, 3]], np.int64),
                   np.zeros((pad_rows, 3), np.int64))) if f is None else np.asarray(f, np.int64)
    Ib = np.tile(np.array([0, 1, 255, 255], 'u1'), (len(P), 1)) if idx is None else np.asarray(idx, 'u1')
    Wb = np.tile(np.array([.75, .25, 0, 0], 'f'), (len(P), 1)) if w is None else np.asarray(w, 'f')
    return P, N, UV, F, Ib, Wb


def padded(nv=4):
    P, N, UV, _, Ib, Wb = lod()
    return P, N, UV, np.zeros((3, 3), np.int64), Ib, Wb


def live_bounds(level):
    P, _, _, F, _, _ = level
    used = np.unique(F[np.any(F != 0, axis=1)])
    q = np.nan_to_num(P[used[used < len(P)]], nan=0.0, posinf=0.0, neginf=0.0)
    if not len(q):
        return np.zeros(3), np.zeros(3), 0.0
    lo, hi = q.min(0), q.max(0)
    ctr, ext = (lo + hi) / 2, (hi - lo) / 2
    rad = float(np.linalg.norm(q - ctr, axis=1).max())
    return ctr, ext, rad


def bfres(shapes, textures=(), wrong_box=False):
    """Pack a minimal BFRES the repository reader parses: 2 bones, 3 palette
    entries, identity inverse-binds; stride-48 vertices; boxes/radii stored."""
    buf = bytearray(0x80000)
    meta = iter(range(0x3800, 0x7000, 0x80))
    pool, geom = 0x8000, 0x8000
    p = lambda fmt, off, *v: struct.pack_into('<' + fmt, buf, off, *v)

    def string(s):
        off = next(meta)
        b = s.encode()
        p('H', off, len(b))
        buf[off + 2:off + 2 + len(b)] = b
        return off

    p('Q', 0xb0, 0x200)
    p('Q', 0x208, pool)
    p('Q', 0x28, 0x280)                      # FMDL
    p('QQQ', 0x298, 0x340, 0x600, 0xa00)     # FSKL, FVTX[], FSHP[]
    p('HHH', 0x2e8, len(shapes), len(shapes), 0)
    p('QQQ', 0x350, 0x420, 0x500, 0x508)     # bone[], m2b[], inv-bind[]
    p('HHH', 0x378, 2, 3, 0)                 # 2 bones, 3 smooth, 0 rigid
    p('Q', 0x420, string('pelvis'))
    p('Q', 0x480, string('knee'))
    p('3H', 0x500, 0, 1, 0)                  # m2b: pelvis, knee, pelvis
    for pi in range(3):
        p('12f', 0x508 + pi * 48, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0)

    for i, (name, levels) in enumerate(shapes):
        fv, fs, ld0 = 0x600 + i * 0x58, 0xa00 + i * 0x60, 0x1400 + i * 0x400
        attr, stride_p, bones_p = next(meta), next(meta), next(meta)
        box_base = geom
        geom += len(levels) * 2 * 24
        rad_base = geom
        geom += len(levels) * 4
        p('Q', fv + 8, attr)
        p('Q', fv + 0x38, stride_p)
        p('I', stride_p, 48)
        p('I', fv + 0x48, geom - pool)
        p('B', fv + 0x4c, len(ATTRS))
        p('I', fv + 0x50, sum(len(lv[0]) for lv in levels))
        for j, (nm, fmt, off) in enumerate(ATTRS):
            p('QIHH', attr + 16 * j, string(nm), fmt, off, 0)
        first_v = 0
        for lv in levels:                       # vertex buffer: contiguous across LODs
            P, N, UV, F, Ib, Wb = lv
            for v in range(len(P)):
                o = geom + v * 48
                p('3fII4B2e4B4f', o, *P[v], G.pack_snorm10(N[v], 0), TAN,
                  255, 255, 255, 255, *UV[v], *Ib[v], *Wb[v])
            geom += len(P) * 48
        first_v = 0
        for j, lv in enumerate(levels):
            P, N, UV, F, Ib, Wb = lv
            mo = ld0 + j * 0x38
            p('IIIIIH', mo + 0x20, geom - pool, 3, 1, F.size, first_v, 1)
            buf[geom:geom + F.size * 2] = F.astype('<u2').tobytes()
            geom += F.size * 2
            ctr, ext, rad = live_bounds(lv)
            if wrong_box:
                ctr = ctr + 0.5
            for b in range(2):
                p('6f', box_base + j * 48 + b * 24, *ctr, *ext)
            p('f', rad_base + j * 4, rad)
            first_v += len(P)
        p('QQQ', fs + 8, string(name), fv, ld0)
        p('Q', fs + 0x20, bones_p)
        p('H', fs + 0x58, 2)
        p('B', fs + 0x5b, len(levels))
        p('Q', fs + 0x38, box_base)
        p('Q', fs + 0x40, rad_base)

    if textures:
        bntx = (geom + 0xFF) & ~0xFF
        p('4s', bntx, b'BNTX')
        p('IQ', bntx + 0x24, len(textures), 0x40)
        data = bntx + 0x2000
        for t, (name, w, h, fmt, mips, bhl, slot) in enumerate(textures):
            bo = bntx + 0x80 + t * 0x100
            nm = bntx + 0x300 + t * 0x20
            p('Q', bntx + 0x40 + t * 8, bo - bntx)
            p('4s', bo, b'BRTI')
            offs = [data + m * slot for m in range(mips)]
            p('H', bo + 0x16, mips)
            p('I', bo + 0x1C, fmt)
            p('II', bo + 0x24, w, h)
            p('I', bo + 0x34, bhl)
            p('I', bo + 0x50, mips * slot)
            nb = name.encode()
            p('H', nm, len(nb))
            buf[nm + 2:nm + 2 + len(nb)] = nb
            p('Q', bo + 0x60, nm - bntx)
            p('Q', bo + 0x70, 0x400 + t * 0x40)
            for m, off in enumerate(offs):
                p('Q', bntx + 0x400 + t * 0x40 + m * 8, off - bntx)
            geom = max(geom, data + mips * slot)
    return bytes(buf[:geom])


def tex(name, w=16, h=16, fmt=0x3406, mips=2, bhl=0, slot=512):
    return (name, w, h, fmt, mips, bhl, slot)


def cd(key='CD_999', **kw):
    shapes = [(f'{key}_Dress__Mat_Dress', [lod(scale=1 + .1 * i) for i in range(5)]),
              ('ShadowModel__Mat_Dress', [lod(scale=.9)])]
    return bfres(shapes, textures=[tex(f'{key}_BC'), tex(f'{key}_NM', fmt=0x3401), tex(f'{key}_MU', fmt=0x3401)], **kw)


def ac(key='AC_999', **kw):
    shapes = [(f'{key}__Mat_Acc2', [lod(scale=1 + .1 * i) for i in range(5)]),
              ('ShadowModel__Mat_Acc2', [lod(scale=.9)])]
    return bfres(shapes, textures=[tex(f'{key}_BC'), tex(f'{key}_NM', fmt=0x3401), tex(f'{key}_MU', fmt=0x3401)], **kw)

class GateTests(unittest.TestCase):
    def check(self, key, raw):
        return packed_gate.check_asset(key, raw, G)

    def test_clean_cd_and_ac_return_summary(self):
        for key, raw in (('CD_999', cd()), ('AC_999', ac())):
            out = json.loads(json.dumps(self.check(key, raw)))
            self.assertEqual(key, out['key'])
            self.assertEqual(5, len(out['lods']))
            self.assertTrue(all(l['tris'] == 2 and l['verts'] == 4 for l in out['lods']))
            self.assertGreater(out['shadow']['tris'], 0)
            for suffix in ('BC', 'NM', 'MU'):
                self.assertIn(f'{key}_{suffix}', out['textures'])

    def test_zero_padded_draw_is_not_a_failure(self):
        shapes = [('CD_999_Dress__Mat_Dress', [lod() for _ in range(5)]),
                  ('CD_999_Gradation__Mat_Gradation', [padded() for _ in range(5)]),
                  ('ShadowModel__Mat_Dress', [lod()])]
        out = self.check('CD_999', bfres(shapes, [tex('CD_999_BC')]))
        self.assertTrue(all(l['draws'] == 1 for l in out['lods']))

    def test_fewer_than_five_lods_fail(self):
        shapes = [('CD_999_Dress__Mat_Dress', [lod() for _ in range(4)]),
                  ('ShadowModel__Mat_Dress', [lod()])]
        with self.assertRaisesRegex(ValueError, 'CD_999 asset: 4 visible LOD'):
            self.check('CD_999', bfres(shapes, [tex('CD_999_BC')]))

    def test_empty_lod_aggregate_fails(self):
        levels = [lod() for _ in range(5)]
        levels[2] = padded()
        shapes = [('CD_999_Dress__Mat_Dress', levels), ('ShadowModel__Mat_Dress', [lod()])]
        with self.assertRaisesRegex(ValueError, 'CD_999 LOD2'):
            self.check('CD_999', bfres(shapes, [tex('CD_999_BC')]))

    def test_missing_or_empty_shadow_fails(self):
        shapes = [('CD_999_Dress__Mat_Dress', [lod() for _ in range(5)])]
        with self.assertRaisesRegex(ValueError, 'no ShadowModel'):
            self.check('CD_999', bfres(shapes, [tex('CD_999_BC')]))
        shapes.append(('ShadowModel__Mat_Dress', [padded()]))
        with self.assertRaisesRegex(ValueError, 'ShadowModel draws are all empty'):
            self.check('CD_999', bfres(shapes, [tex('CD_999_BC')]))

    def test_bad_weights_and_palette_fail(self):
        for w, msg in (([[.5, 0, 0, 0]], 'normalized'), ([[-.5, 1.5, 0, 0]], 'negative')):
            raw = bfres([('AC_999__Mat_Acc2', [lod(w=np.tile(w, (4, 1))) for _ in range(5)]),
                         ('ShadowModel__Mat_Acc2', [lod()])],
                        [tex('AC_999_BC'), tex('AC_999_NM', fmt=0x3401), tex('AC_999_MU', fmt=0x3401)])
            with self.assertRaisesRegex(ValueError, f'AC_999 LOD0 .*{msg}'):
                self.check('AC_999', raw)
        raw = bfres([('AC_999__Mat_Acc2', [lod(idx=np.tile([0, 9, 255, 255], (4, 1))) for _ in range(5)]),
                     ('ShadowModel__Mat_Acc2', [lod()])],
                    [tex('AC_999_BC'), tex('AC_999_NM', fmt=0x3401), tex('AC_999_MU', fmt=0x3401)])
        with self.assertRaisesRegex(ValueError, 'palette index 9'):
            self.check('AC_999', raw)

    def test_degenerate_oob_index_and_corrupt_attributes_fail(self):
        cases = [
            (lod(f=np.array([[0, 1, 1], [0, 2, 3]], np.int64)), 'degenerate'),
            (lod(f=np.array([[0, 1, 9], [0, 2, 3]], np.int64)), 'outside vertex window'),
            (lod(p=[[float('inf'), 0, .2], [.1, 0, .2], [.1, .1, .2], [0, .1, .2]]), 'non-finite vertex position'),
            (lod(n=np.zeros((4, 3), 'f')), 'normal'),
            (lod(uv=[[1e3, 0], [1, 0], [1, 1], [0, 1]]), 'UV'),
        ]
        for lv, msg in cases:
            raw = bfres([('AC_999__Mat_Acc2', [lv] + [lod() for _ in range(4)]),
                         ('ShadowModel__Mat_Acc2', [lod()])],
                        [tex('AC_999_BC'), tex('AC_999_NM', fmt=0x3401), tex('AC_999_MU', fmt=0x3401)])
            with self.assertRaisesRegex(ValueError, f'AC_999 LOD0 .*{msg}'):
                self.check('AC_999', raw)

    def test_bounds_mismatch_fails(self):
        with self.assertRaisesRegex(ValueError, 'bounds box off'):
            self.check('CD_999', cd(wrong_box=True))
        raw = bytearray(cd())
        struct.pack_into('<f', raw, 0x508, float('nan'))
        with self.assertRaisesRegex(ValueError, 'non-finite inverse bind'):
            self.check('CD_999',raw)

    def test_texture_layout_failures(self):
        shapes = [('AC_999__Mat_Acc2', [lod() for _ in range(5)]), ('ShadowModel__Mat_Acc2', [lod()])]
        with self.assertRaisesRegex(ValueError, 'no texture dictionary'):
            self.check('AC_999', bfres(shapes))
        with self.assertRaisesRegex(ValueError, 'missing textures'):
            self.check('AC_999', bfres(shapes, [tex('AC_999_BC')]))
        with self.assertRaisesRegex(ValueError, 'impossible mip count'):
            self.check('AC_999', bfres(shapes, [tex('AC_999_BC', mips=12),
                                                tex('AC_999_NM', fmt=0x3401), tex('AC_999_MU', fmt=0x3401)]))
        with self.assertRaisesRegex(ValueError, 'mip 0 slot'):
            self.check('AC_999', bfres(shapes, [tex('AC_999_BC', slot=256),
                                                tex('AC_999_NM', fmt=0x3401), tex('AC_999_MU', fmt=0x3401)]))

if __name__ == '__main__':
    unittest.main()
