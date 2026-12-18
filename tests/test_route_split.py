"""Tests for tools/route_split.py — offline per-form shoe routing.

The synthetic AssetTable fixture mirrors the V9-generated binary layout:
0x20 header (fsz, data size, relocation count, label count), a data
section of 0x180-byte records plus pointer arrays, the relocation list, a
label table naming the アセットテーブル descriptor, and a string pool.
The builder is deliberately independent of route_split's parser so parse
bugs cannot hide inside a round trip.
"""
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'tools'))
import route_split as rs  # noqa: E402

INSTALLED_AT = Path('/home/shizuku/Games/fefw-recomp/mods/'
                    'Z_FemaleGlamour/romfs/GameData/AssetTable.bin')
BASE_ROMFS = Path('/home/shizuku/Games/fefw-recomp/nup_dump/base/romfs')

J = '(Jnt_C_Head)'


def build_table(specs) -> bytes:
    """Assemble a minimal but format-faithful AssetTable.bin.

    Each spec: {name, model, head, groups, accessories, skin, tattoo,
    tat_rgb, anim}. Returns the file bytes.
    """
    data = bytearray()
    pool = bytearray(b'\x00')          # keep offset 0 the empty string
    str_slots = {}                     # data offset -> string to point at
    data_ptrs = {}                     # data offset -> target data offset

    def ptr_str(off, s):
        str_slots[off] = s

    def ptr_data(off, target):
        data_ptrs[off] = target

    data += bytes(rs.RECORD_STRIDE)    # descriptor at data offset 0
    desc = 0
    rec_offs = []
    for _ in specs:
        rec_offs.append(len(data))
        data += bytes(rs.RECORD_STRIDE)
    struct.pack_into('<H', data, desc + rs.DESC_COUNT, len(rec_offs))
    ptr_data(desc + rs.DESC_ROWS, rec_offs[0] if rec_offs else 0)

    for ro, spec in zip(rec_offs, specs):
        if spec.get('name') is not None:
            ptr_str(ro + rs.REC_NAME, spec['name'])
        groups = spec.get('groups') or []
        struct.pack_into('<H', data, ro + rs.REC_NGROUPS, len(groups))
        if groups:
            arr = len(data)
            data += bytes(16 * len(groups))
            ptr_data(ro + rs.REC_GROUPS, arr)
            for j, group in enumerate(groups):
                struct.pack_into('<H', data, arr + 16 * j, len(group))
                terms = len(data)
                data += bytes(8 * len(group))
                ptr_data(arr + 16 * j + 8, terms)
                for k, s in enumerate(group):
                    ptr_str(terms + 8 * k, s)
        if spec.get('model') is not None:
            ptr_str(ro + rs.REC_MODEL, spec['model'])
        if spec.get('head') is not None:
            ptr_str(ro + 0x40, spec['head'])
        acc = spec.get('accessories') or []
        struct.pack_into('<H', data, ro + rs.REC_NACC, len(acc))
        if acc:
            arr = len(data)
            data += bytes(8 * len(acc))
            ptr_data(ro + rs.REC_ACC, arr)
            for k, s in enumerate(acc):
                ptr_str(arr + 8 * k, s)
        if spec.get('tattoo') is not None:
            ptr_str(ro + rs.REC_TATTOO, spec['tattoo'])
        if spec.get('tat_rgb') is not None:
            data[ro + rs.REC_TAT_RGB:ro + rs.REC_TAT_RGB + 4] = spec['tat_rgb']
        if spec.get('anim') is not None:
            ptr_str(ro + rs.REC_ANIM, spec['anim'])
        if spec.get('skin') is not None:
            data[ro + rs.REC_SKIN:ro + rs.REC_SKIN + 4] = spec['skin']

    pool_off = {}
    for s in dict.fromkeys(list(str_slots.values()) + ['アセットテーブル']):
        pool_off[s] = len(pool)
        pool += s.encode('utf-8') + b'\x00'

    rels = sorted(set(str_slots) | set(data_ptrs))
    labels = struct.pack('<II', desc, pool_off['アセットテーブル'])
    ds, nr, nl = len(data), len(rels), 1
    sb = 0x20 + ds + nr * 8 + nl * 8
    for off, s in str_slots.items():
        struct.pack_into('<Q', data, off, sb - 0x20 + pool_off[s])
    for off, target in data_ptrs.items():
        struct.pack_into('<Q', data, off, target)

    fsz = 0x20 + ds + nr * 8 + nl * 8 + len(pool)
    hdr = bytearray(0x20)
    struct.pack_into('<IIII', hdr, 0, fsz, ds, nr, nl)
    raw = bytes(hdr) + bytes(data) + struct.pack(f'<{nr}Q', *rels) + labels + bytes(pool)
    assert len(raw) == fsz
    return raw


# The fixture: two custom forms, one with an exact duplicate record; a
# native daywear form (shoe, no cloth); a shared body; elderly stock.
def fixture_specs():
    niney = {'model': 'CD_041', 'head': 'HD_041',
             'groups': [['AID_ニネ', 'JID_無職'], ['AID_ニネ']],
             'accessories': [f'AC_041{J}', f'AC_950{J}', f'AC_850{J}'],
             'skin': b'\xc9\xb6\xb6\xff', 'anim': 'Heels'}
    return [
        niney,
        dict(niney),  # duplicate route: same form, separate record
        {'model': 'CD_021', 'head': 'HD_021',
         'groups': [['AID_オルヘル', 'JID_無職', '!AID_老オルヘル'],
                    ['AID_オルヘル', '!AID_老オルヘル']],
         'accessories': [f'AC_021{J}', f'AC_954{J}', f'AC_840{J}'],
         'skin': b'\xe1\xcb\xc5\xff', 'anim': 'Heels'},
        {'model': 'CD_022x', 'name': 'セオドラ/即位後-重装槍',
         'accessories': [f'AC_022x{J}', 'S_322(Loc_L_Shield)',
                         f'AC_910{J}', f'AC_882{J}'],
         'skin': b'\xca\xb8\xb4\xff', 'anim': 'Heels',
         'tattoo': 'CMN_Character_Tatto_ZSeam', 'tat_rgb': b'\x10\x20\x30\xff'},
        {'model': 'CD_039', 'accessories': [f'null{J}', f'AC_928{J}'],
         'skin': b'\xde\xb5\xa7\xff'},                    # native daywear
        {'model': 'CD_009', 'accessories': [f'AC_009{J}', f'AC_954{J}'],
         'groups': [['AID_ユ・ファス']]},                  # shared body
        {'model': 'CD_114', 'groups': [['AID_タホウニア', 'JID_無職']]},  # stock
        {'model': 'BD_221', 'groups': [['AID_オルヘル', 'AID_老オルヘル']]},  # elderly
    ]


def acc_strings(tab, model):
    out = []
    for rec in tab.records():
        if rec['model'] == model:
            out.append([s for _, s in rec['elements']])
    return out


class DeriveTests(unittest.TestCase):
    def setUp(self):
        self.raw = build_table(fixture_specs())
        self.tab = rs.AssetTable(self.raw)

    def test_only_cloth_carrying_models_are_routes(self):
        plans, issues = rs.derive_routes(self.tab)
        self.assertEqual(set(plans), {'CD_041', 'CD_021', 'CD_022x'})
        self.assertEqual([i for i in issues if i.level == 'anomaly'], [])

    def test_derives_cloth_and_shoe_per_form(self):
        plans, _ = rs.derive_routes(self.tab)
        self.assertEqual(plans['CD_041'].cloth, '850')
        self.assertEqual(plans['CD_041'].shoe, '950')
        self.assertEqual(plans['CD_022x'].cloth, '882')
        self.assertEqual(plans['CD_022x'].shoe, '910')
        # duplicate record counts as its own route record
        self.assertEqual(plans['CD_041'].records, 2)
        self.assertEqual(len(plans['CD_041'].shoe_elements), 2)
        self.assertEqual(plans['CD_021'].records, 1)

    def test_multi_cloth_record_is_anomaly(self):
        specs = fixture_specs()
        specs[0] = dict(specs[0], accessories=[f'AC_041{J}', f'AC_950{J}',
                                             f'AC_850{J}', f'AC_851{J}'])
        plans, issues = rs.derive_routes(rs.AssetTable(build_table(specs)))
        self.assertTrue(any('multiple cloth' in i.detail for i in issues))

    def test_missing_shoe_on_custom_record_is_anomaly(self):
        specs = fixture_specs()
        specs[1] = dict(specs[1], accessories=[f'AC_041{J}', f'AC_850{J}'])
        plans, issues = rs.derive_routes(rs.AssetTable(build_table(specs)))
        self.assertTrue(any('missing its shoe' in i.detail for i in issues))


class AllocateTests(unittest.TestCase):
    def test_assigns_unique_3digit_ids(self):
        taken = {f'{n:03d}' for n in range(830, 893)} | \
                {f'{n:03d}' for n in range(910, 977)}
        ids = rs.allocate_ids([f'{i:03d}' for i in range(53)], taken)
        self.assertEqual(len(set(ids.values())), 53)
        for v in ids.values():
            self.assertRegex(v, r'^\d{3}$')
            self.assertNotIn(v, taken)
            self.assertFalse(v.startswith('8'))
        self.assertEqual(sorted(ids.values())[0], '600')

    def test_deterministic_and_band_overflow(self):
        codes = ['a', 'b', 'c']
        self.assertEqual(rs.allocate_ids(codes, set()),
                         rs.allocate_ids(codes, set()))
        with self.assertRaises(ValueError):
            rs.allocate_ids(codes, set(), band=range(600, 602))

    def test_taken_from_romfs_dirs_and_table(self):
        with tempfile.TemporaryDirectory() as d:
            ac = Path(d) / 'Character' / 'AC'
            (ac / '600').mkdir(parents=True)
            (ac / '001x').mkdir()
            tab = rs.AssetTable(build_table(fixture_specs()))
            taken = rs.taken_ac_ids(tab, [d])
        self.assertIn('600', taken)          # romfs dir
        self.assertIn('001x', taken)
        self.assertIn('950', taken)          # string referenced by the table
        self.assertIn('850', taken)


class ApplyTests(unittest.TestCase):
    def setUp(self):
        self.raw = build_table(fixture_specs())
        self.tab = rs.AssetTable(self.raw)
        self.plans, self.issues = rs.derive_routes(self.tab)
        codes = [p.code for p in self.plans.values()]
        self.ids = rs.allocate_ids(codes, taken=set())
        self.routing = rs.build_routing(self.plans, self.ids)
        self.result = rs.apply_routing(self.tab, self.routing)
        self.out = rs.AssetTable(self.result.raw)

    def test_only_shoe_elements_repointed(self):
        self.assertEqual(self.result.changed, 4)   # 2x CD_041 + CD_021 + CD_022x
        self.assertEqual(self.result.already, 0)
        self.assertEqual([i for i in self.result.issues
                          if i.level == 'anomaly'], [])
        # sorted codes: 021->600, 022x->601, 041->602
        self.assertIn(f'AC_600{J}', acc_strings(self.out, 'CD_021')[0])
        self.assertIn(f'AC_601{J}', acc_strings(self.out, 'CD_022x')[0])
        for accs in acc_strings(self.out, 'CD_041'):
            self.assertIn(f'AC_602{J}', accs)

    def test_everything_else_preserved(self):
        # head, cloth, shields, other models: unchanged
        self.assertIn(f'AC_021{J}', acc_strings(self.out, 'CD_021')[0])
        self.assertIn(f'AC_840{J}', acc_strings(self.out, 'CD_021')[0])
        self.assertIn('S_322(Loc_L_Shield)', acc_strings(self.out, 'CD_022x')[0])
        self.assertIn(f'AC_954{J}', acc_strings(self.out, 'CD_009')[0])   # shared
        self.assertIn(f'AC_928{J}', acc_strings(self.out, 'CD_039')[0])   # native
        self.assertEqual(acc_strings(self.out, 'CD_114'), [[]])           # stock
        self.assertEqual(acc_strings(self.out, 'BD_221'), [[]])           # elderly
        # conditions, skin, tattoo, animation pointers preserved
        recs = {r['offset']: r for r in self.out.records()}
        in_recs = {r['offset']: r for r in self.tab.records()}
        for off, rec in in_recs.items():
            self.assertEqual(rec['groups'], recs[off]['groups'])
        # new shoe strings interned exactly once
        for code in ('600', '601', '602'):
            self.assertEqual(self.out.pool.count(f'AC_{code}{J}'.encode()), 1)

    def test_verify_passes_on_clean_apply(self):
        res = rs.verify_tables(self.tab, self.out)
        self.assertTrue(res.ok, res.violations)
        self.assertEqual(res.changed_elements, 4)
        self.assertEqual(res.per_form['CD_021']['new'], f'AC_600{J}')
        self.assertEqual(res.per_form['CD_041']['count'], 2)

    def test_verify_catches_foreign_changes(self):
        for pos in (0x40 * 8, len(self.out.raw) - 30,  # data byte, label byte
                    0x20 + self.plans['CD_021'].shoe_elements[0] + 3):
            mut = bytearray(self.result.raw)
            mut[pos] ^= 0xFF
            res = rs.verify_tables(self.tab, rs.AssetTable(bytes(mut)))
            self.assertFalse(res.ok, f'no violation flagged at {pos:#x}')

    def test_idempotent_reapply(self):
        res2 = rs.apply_routing(self.out, self.routing)
        self.assertEqual(res2.changed, 0)
        self.assertEqual(res2.already, 4)
        self.assertEqual(res2.raw, self.result.raw)

    def test_stale_replaces_reported_not_guessed(self):
        bad = rs.RoutingTable({'041': rs.FormRoute(
            code='041', model='CD_041', shoe='700', replaces='999',
            cloth='850', records=2)})
        res = rs.apply_routing(self.tab, bad)
        self.assertEqual(res.changed, 0)
        self.assertTrue(any('not AC_999' in i.detail for i in res.issues))
        # records untouched
        for accs in acc_strings(rs.AssetTable(res.raw), 'CD_041'):
            self.assertIn(f'AC_950{J}', accs)


class RoutingTableTests(unittest.TestCase):
    def test_json_roundtrip_and_accessors(self):
        plans, _ = rs.derive_routes(rs.AssetTable(build_table(fixture_specs())))
        ids = rs.allocate_ids([p.code for p in plans.values()], set())
        rt = rs.build_routing(plans, ids)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'routes.json'
            rt.save(p)
            back = rs.load_routing(p)
        self.assertEqual(back.shoe_id('041'), '602')
        self.assertEqual(back.shoe_accessory('041'), f'AC_602{J}')
        self.assertEqual(back.forms['022x'].cloth, '882')
        self.assertEqual(back.forms['021'].replaces, '954')
        self.assertEqual(back.forms.keys(), rt.forms.keys())

    def test_rejects_foreign_json(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'x.json'
            p.write_text(json.dumps({'kind': 'other'}))
            with self.assertRaises(ValueError):
                rs.load_routing(p)


@unittest.skipUnless(INSTALLED_AT.exists(), 'installed mod table not present')
class InstalledTableTests(unittest.TestCase):
    """Focused verification on the actual installed (V9-generated) table,
    copied to scratch: covers duplicate routes and byte-level proof that
    nothing outside the shoe elements changed."""

    def setUp(self):
        self.work = Path(tempfile.mkdtemp(prefix='route-split-'))
        self.src = self.work / 'AssetTable.in.bin'
        self.dst = self.work / 'AssetTable.out.bin'
        self.src.write_bytes(INSTALLED_AT.read_bytes())
        self.tab = rs.load_table(self.src)
        self.plans, self.issues = rs.derive_routes(self.tab)

    def test_derives_exactly_53_custom_forms(self):
        anomalies = [i for i in self.issues if i.level == 'anomaly']
        self.assertEqual(anomalies, [])
        self.assertEqual(len(self.plans), 53)
        # The generator's own roster agrees: PERSONAL - NATIVE.
        sys.path.insert(0, str(REPO / 'Z_FemaleGlamour'))
        try:
            import make_female_glamour as g
            import fitted
        except ImportError:
            self.skipTest('generator package not importable here')
        self.assertEqual(set(self.plans), g.PERSONAL - g.NATIVE)
        for model, plan in self.plans.items():
            self.assertEqual(plan.cloth, fitted._ACCESSORIES[model])

    def test_full_pipeline_on_installed_copy(self):
        roots = [BASE_ROMFS, INSTALLED_AT.parents[1]]
        taken = rs.taken_ac_ids(self.tab, [r for r in roots if r.is_dir()])
        ids = rs.allocate_ids([p.code for p in self.plans.values()], taken)
        self.assertEqual(len(set(ids.values())), 53)
        for v in ids.values():
            self.assertNotIn(v, taken)
            self.assertFalse(v.startswith('8'))
        routing = rs.build_routing(self.plans, ids)
        res = rs.apply_routing(self.tab, routing)
        anomalies = [i for i in res.issues if i.level == 'anomaly']
        self.assertEqual(anomalies, [])
        self.assertEqual(res.changed, sum(p.records for p in self.plans.values()))
        self.dst.write_bytes(res.raw)
        after = rs.load_table(self.dst)
        ver = rs.verify_tables(self.tab, after)
        self.assertTrue(ver.ok, ver.violations[:8])
        self.assertEqual(ver.changed_elements, res.changed)
        # every routed model changed consistently
        for model, plan in self.plans.items():
            entry = ver.per_form[model]
            self.assertEqual(entry['old'], f'AC_{plan.shoe}{J}')
            self.assertEqual(entry['new'], f'AC_{ids[plan.code]}{J}')
            self.assertEqual(entry['count'], plan.records)

    def test_cli_scan_apply_verify(self):
        routes = self.work / 'routes.json'
        cmd = [sys.executable, str(REPO / 'tools' / 'route_split.py')]
        r = subprocess.run(cmd + ['scan', str(self.src), '--json', str(routes)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('53 custom forms', r.stdout)
        r = subprocess.run(cmd + ['apply', str(self.src), str(self.dst),
                                  '--routes', str(routes)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        r = subprocess.run(cmd + ['verify', str(self.src), str(self.dst)],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('OK', r.stdout)


if __name__ == '__main__':
    unittest.main()
