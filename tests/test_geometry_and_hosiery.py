"""Numerical checks on the audit and on independently generated meshes.

    python3 tests/test_geometry_and_hosiery.py --preview-dir /tmp/dotwork
    python3.14 tests/test_geometry_and_hosiery.py --generator --preview-dir /tmp/dotwork

The generator check uses the real BFRES readers on a synthetic vertex/index
buffer. It does not stand in for an owner build on the original RomFS.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import re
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
import daywear
import evening
import hosiery
import light_outerwear as outer
import short_cuts as cuts
import stockings
import wardrobe

AUDIT = json.loads((ROOT/'data/model_geometry_audit.json').read_text())
DENSITIES = ((64, 28), (48, 20), (24, 12), (16, 8), (8, 4))
FULL = set('010 021 021x 023 023q 025y 033y 034 039y 041 048y 049 049y 050 050y '
           '052 052y 091 091y 093y 098 100 107 107q 113 145'.split())


def decision(code, row):
    q = np.asarray(row['bbox']).reshape(2, 3)
    joints = {'Jnt_C_'+s for s in row['parts']}
    return wardrobe._island(code, code in FULL, row['shape'], q, joints)


def grid_faces(n, h, closed=True):
    start = np.arange(n*(h-1))
    if closed:
        right = np.where((start+1) % n == 0, start+1-n, start+1)
    else:
        start = start[(start+1) % n != 0]
        right = start+1
    return np.vstack((np.column_stack((start, right, start+n)),
                      np.column_stack((right, right+n, start+n))))


def skirt_mesh(code, n, h, flare):
    theta, t = np.meshgrid(2*np.pi*np.arange(n)/n, np.linspace(0, 1, h))
    low, _ = cuts.CUTS[code]
    x = (.17 + flare*(1-t)*.215)*np.sin(theta)
    z = (.13 + flare*(1-t)*.125)*np.cos(theta)
    y = low+(1.045-low)*t
    return np.stack((x, y, z), axis=-1).reshape(-1, 3).astype('f'), grid_faces(n, h)


def oriented_area(points, faces):
    a, b, c = points[faces].transpose(1, 0, 2)
    return np.sum((a+b+c)*np.cross(b-a, c-a)*[1, 0, 1], axis=1)


def cylinder(n, h):
    """A textile tube with an explicit UV seam and two distinct joint slots."""
    theta, y = np.meshgrid(np.linspace(-np.pi, np.pi, n+1), np.linspace(0, 1, h))
    z = np.zeros_like(theta)
    xyz = np.stack((.091+.049*np.sin(theta), y, -.012+.049*np.cos(theta)), -1)
    normal = np.stack((np.sin(theta), z, np.cos(theta)), -1)
    uv = np.stack((.04+.9*(theta+np.pi)/(2*np.pi), .97-.68*y), -1)
    weights = np.stack((1-y, y, z, z), -1)
    ids = np.tile([1, 2, 0, 0], ((n+1)*h, 1)).astype('u1')
    return (xyz.reshape(-1, 3).astype('f'), normal.reshape(-1, 3).astype('f'),
            uv.reshape(-1, 2).astype('f'), grid_faces(n+1, h, False), ids,
            weights.reshape(-1, 4).astype('f'))


# Match the two elbow palette slots observed in the owner's CD_031y and
# CD_033 runs. The rest of the synthetic skeleton is independent of the game.
DONOR_BONES = ['Jnt_C_Hip', 'Jnt_L_Leg1', 'Jnt_L_Leg2', 'Jnt_C_Spine1',
               'Jnt_C_Spine2', 'Jnt_L_Elbow', 'Jnt_R_Elbow', 'Jnt_L_Arm1Twist',
               'Jnt_R_Hand', 'Jnt_L_Finger21', 'Jnt_C_Unknown']
DONOR_INDICES = [0,1,2,3,4] + [0]*31 + [5] + [0]*23 + [6,7,8,9,10]
CARRIER = {name: index for index, name in enumerate(DONOR_BONES[:3])}


def low_elbow_donor(level):
    p, n, uv, tri, ids, weights = cylinder(*DENSITIES[level])
    # The last row sits above .955. L1 and L2 share a Spine2 influence
    # across the cut; L0 uses Spine1. Leave the bottom of that face on Leg2.
    above = p[:, 1] > .955
    ids[above] = [4 if level in (1, 2) else 3, 36, 60, 0]
    weights[above] = [1., 0., 0., 0.]
    if level > 2:
        return p, n, uv, tri, ids, weights
    slots = [36, 60] if level == 0 else [36, 60, 61, 62, 63]
    for slot in slots:
        sign = -1 if slot in (36, 61, 63) else 1
        a = len(p)
        p = np.vstack((p, np.array([[sign*.19, .89, .01], [sign*.18, .884, .015],
                                     [sign*.192, .91, .02]], 'f')))
        n = np.vstack((n, np.tile([0.,0.,1.], (3,1)).astype('f')))
        uv = np.vstack((uv, np.array([[0.,0.],[.01,0.],[0.,.01]], 'f')))
        tri = np.vstack((tri, [a,a+1,a+2]))
        # The elbow is deliberately not dominant. Filtering must examine
        # every positive influence, but ignore the zero-weight slots above.
        ids = np.vstack((ids, np.tile([1,slot,0,0], (3,1)).astype('u1')))
        weights = np.vstack((weights, np.tile([.90,.10,0.,0.], (3,1)).astype('f')))
    return p, n, uv, tri, ids, weights


def swatch(code, w=181, h=134, rear=False):
    # Uniform screen-space samples across a projected cylinder.
    nx, y = np.meshgrid(np.linspace(-1., 1., w), np.linspace(.805, .53, h))
    nz = np.sqrt(np.maximum(0., 1.-nx*nx)) * (-1 if rear else 1)
    n = np.stack((nx, np.zeros_like(y), nz), axis=-1).reshape(-1, 3)
    xyz = np.stack((.091+.063*nx, y, -.012+.063*nz), axis=-1).reshape(-1, 3)
    return hosiery.shade(code, xyz, n).reshape(h, w, 3)


class AuditTests(unittest.TestCase):
    def test_roster_matches_enumerated_plan_and_summary(self):
        groups = (cuts.BODY, cuts.FITTED, cuts.SLIT)
        plan = (ROOT/'docs/PLAN.md').read_text()
        self.assertEqual([len(g) for g in groups], [17, 33, 9])
        for i, group in enumerate(groups, 1):
            table = plan.split(f'### Group {i} ')[1].split('### Group ')[0]
            rows = [s.split('|')[1] for s in table.splitlines() if s.startswith('| `')]
            self.assertCountEqual(re.findall(r'`([0-9]{3}[a-z]?)`', ' '.join(rows)), group)
        self.assertEqual(AUDIT.keys(), wardrobe.CODES)
        self.assertEqual(cuts.CUTS.keys(), materials.ADULT_CODES)
        youth = {c for c, row in AUDIT.items() if row['is_minor_p1']}
        self.assertEqual(youth, {'025', '039', '048'})
        self.assertEqual(youth, materials.YOUTH_CODES)
        summary = (ROOT/'data/model_summary.txt').read_text().splitlines()[1:]
        self.assertEqual(len(summary), 62)
        for line in summary:
            c, _, minor, rgb, *_ = line.split('|')
            self.assertEqual(bool(int(minor)), c in youth)
            self.assertEqual(json.loads(rgb), AUDIT[c]['lightskin_rgb'])
            self.assertEqual(tuple(json.loads(rgb)), materials.LIGHTSKIN_RGB[c])
        self.assertEqual(outer.SLEEVE_CANDIDATES, {
            c for c in materials.ADULT_CODES
            if (a := AUDIT[c]['body_skin_zones']['arms'])['verts'] >= 1100
            and a['bbox'][0] <= -.54 and a['bbox'][3] >= .54})
        self.assertEqual(outer.COLLAR_COVER, {
            c for c in materials.ADULT_CODES if AUDIT[c]['body_skin_zones']['chest']['verts'] >= 120
            and AUDIT[c]['body_skin_zones']['back']['verts'] >= 70})

    def test_all_audited_islands_and_protected_cores(self):
        seen, protected, targets = Counter(), 0, 0
        for code, model in AUDIT.items():
            fitted, groups = [], Counter()
            for island in model['dress_islands']:
                what = decision(code, island)
                seen[what] += 1
                groups[what] += 1
                if model['is_minor_p1']:
                    self.assertIsNone(what)
                    continue
                name = island['shape']
                parts = set(island['parts'])
                cloth = set(island['cloth'])
                lo, hi = np.array(island['bbox']).reshape(2, 3)
                outer_shape = any(tag in name for tag in ('PartsA', 'PartsB', '_Mant'))
                cape = bool(cloth & {'Mt', 'Ma'}) or any(k.startswith(('CapeBack', 'Mant')) for k in parts)
                shoulder = 'ShoulderArmor' in parts
                puff = (code in outer.SLEEVE_CANDIDATES and hi[1] > 1.23 and hi[1]-lo[1] > .14
                        and any(p.startswith(('Arm', 'Elbow')) for p in parts)
                        and (lo[0] > .075 or hi[0] < -.075)
                        and not any(p.startswith('Finger') for p in parts))
                if outer_shape or cape or puff or shoulder:
                    targets += 1
                    self.assertEqual(what, 'remove', (code, island))
                # Central shells crossing from abdomen to chest and carrying
                # spine/hip joints must not be confused with a detachable cape.
                if (name.endswith('_Dress__Mat_Dress') and not cape and hi[1] > 1.20
                        and lo[1] < 1.115 and lo[0] < -.07 and hi[0] > .07
                        and any(k.startswith('Spine') for k in parts)):
                    protected += 1
                    self.assertNotEqual(what, 'remove', (code, island))
                skirt = ('Sk' in cloth or any(k.startswith(('Skirt', 'Apron')) for k in parts))
                if code in cuts.BODY and skirt and lo[1] < .91:
                    expected = {'remove', 'facing', 'bridge'}
                    if code in cuts.RIBBONS:
                        expected.add('hem')
                    self.assertIn(what, expected, (code, island))
                if code not in cuts.BODY and skirt and lo[1] < .75:
                    self.assertIn(what, ('hem', 'remove'), (code, island))
                if what == 'hem':
                    fitted.append(island)
            if model['is_minor_p1']:
                continue
            if code in cuts.FITTED or code in cuts.SLIT or code in cuts.RIBBONS:
                self.assertTrue(fitted, code)
            else:
                self.assertFalse(fitted, code)
            if code in cuts.FITTED:
                largest = max(r['verts'] for r in fitted)
                floors = [min(r['bbox'][1] for r in fitted if r['verts'] >= cutoff)
                          for cutoff in (0, largest*.25)]
                for floor in floors:
                    point = np.array([[0., floor, .20]])
                    wardrobe._hem(point, code)
                    self.assertTrue(.78 <= point[0, 1] <= .85, (code, point))
            if model['mid'] not in stockings.BY_MODEL or stockings.BY_MODEL[model['mid']] not in stockings.LINED:
                self.assertGreater(groups['brief']+groups['facing'], 0, code)
        self.assertEqual(sum(seen.values()), 19674)
        self.assertGreater(protected, 15)
        self.assertGreater(targets, 1000)
        print(f'\nAudit: 62 models / {sum(seen.values())} islands / {targets} outer targets / '
              f'{protected} central shell checks; {seen["hem"]} fitted panels.')

    def test_detached_guard_and_youth(self):
        torso = np.array([[-.15, .86, -.083], [.15, 1.362, .13]])
        sleeve = np.array([[.17, .95, -.06], [.47, 1.31, .085]])
        sleeve_joints = {'Jnt_L_Arm1', 'Jnt_L_Arm2', 'Jnt_L_Elbow'}
        for c in materials.ADULT_CODES:
            self.assertNotEqual(wardrobe._island(c, c in FULL, 'Dress', torso,
                                {'Jnt_C_Hip', 'Jnt_C_Spine2'}), 'remove')
            if c in outer.SLEEVE_CANDIDATES or c in ('027', '092'):
                self.assertEqual(outer.remove(c, 'Dress', sleeve, sleeve_joints), c in outer.SLEEVE_CANDIDATES)
        for c in materials.YOUTH_CODES:
            self.assertIsNone(wardrobe._island(c, True, 'ShadowModel_PartsB', torso, sleeve_joints))
            self.assertNotIn('CD_'+c, stockings.BY_MODEL)
            self.assertEqual(1., hosiery.preset(c)[1])
            with self.assertRaises(KeyError):
                hosiery.shade(c, torso)
        self.assertFalse(evening.DRESSES or evening.WAISTS)
        self.assertTrue(evening.COSMETICS)

    def test_full_and_accessory_slots(self):
        self.assertEqual(FULL, {m[3:] for m, ac in stockings.BY_MODEL.items() if ac in stockings.FULL})
        self.assertEqual(len(stockings.BY_MODEL), 42)
        for c, row in AUDIT.items():
            if row['mid'] not in stockings.BY_MODEL:
                self.assertIsNone(row['current_stocking_ac'])
                continue
            ac = stockings.BY_MODEL[row['mid']]
            added = {'021':'833', '021x':'833', '027y':'834', '100':'835'}
            self.assertEqual(ac, added[c] if c in added else row['current_stocking_ac'])
            self.assertLessEqual(row['max_existing_acc_slots']+2, 4)
            self.assertEqual(stockings.STYLES[ac][1] == .955, c in FULL)
            self.assertEqual(materials.LIGHTSKIN_RGB[c], materials.LIGHTSKIN_RGB[stockings.owner(ac)])

    def test_027y_and_049y_low_shoes(self):
        import couture_shoes
        for code, ac, high, low, expected in (('027y','834','968','926',.119),
                                              ('049y','828','966','974',0.)):
            mid = 'CD_'+code
            self.assertEqual(stockings.BY_MODEL[mid], ac)
            self.assertEqual(AUDIT[code]['default_shoe'], low)
            self.assertFalse(AUDIT[code]['has_bare_feet'])
            self.assertEqual(AUDIT[code]['boot_cover'], .434)
            cover = min(map(couture_shoes.cover_height, (high, low)))
            bottom = stockings.bottom_for(ac, {mid: cover})
            self.assertAlmostEqual(bottom, expected)
            for level, density in enumerate(DENSITIES):
                src = cylinder(*density)
                reader = SimpleNamespace(read_lod_geom=lambda *_: src)
                leg = stockings.clipped(reader, None, None, np.arange(3), level,
                                         stockings.ease_for(ac), stockings.STYLES[ac][1], bottom)
                self.assertAlmostEqual(float(leg[0][:,1].min()), expected, places=6)
                self.assertTrue(np.any((leg[0][:,1] > .17) & (leg[0][:,1] < .42)))
        self.assertNotIn('834', stockings.LINED)
        look = hosiery.LOOK['027y']
        self.assertEqual(look, hosiery.LOOK['027'])
        self.assertEqual((look.finish, look.top), ('sheer_white_25d', .72))
        with self.assertRaises(KeyError):
            stockings.bottom_for('834', {})

    def test_native_defect_islands(self):
        def check(code, predicate, expected, sizes):
            matches = [r for r in AUDIT[code]['dress_islands'] if predicate(r)]
            self.assertCountEqual([r['verts'] for r in matches], sizes)
            for row in matches:
                self.assertEqual(decision(code, row), expected, (code, row))

        check('100', lambda r: {'Hip','Leg1','Leg1Twist','Spine1'} <= set(r['parts'])
              and r['bbox'][1] < .6 and r['verts'] > 50, 'hem', [127,123,75,59])
        check('100', lambda r: set(r['cloth']) & {'Lc','Rc'} and r['bbox'][2] < -.25,
              'remove', [88,88,80,80])
        check('100', lambda r: set(r['cloth']) & {'Lc','Rc'} and r['bbox'][2] > -.15,
              None, [119,119])
        check('024y', lambda r: set(r['cloth']) & {'Fl','Fr'}, 'remove', [520,520,62,62])
        check('050y', lambda r: set(r['parts']) == {'Arm1','Arm1Twist'} and r['verts'] > 100,
              'remove', [431,431,394,394,175,175])
        check('034y', lambda r: set(r['parts']) == {'Arm1Twist','Clavicle','Spine2'}
              and r['bbox'][1] > 1.27, 'remove', [265,106,91,77,74,71,64,61,72,74])
        for code, size in [('024y',203), ('034y',139), ('050y',313)]:
            check(code, lambda r: r['verts'] == size and 'Hand' in r['parts'], None, [size]*2)
        check('113', lambda r: '_Keep' in r['shape'] and r['bbox'][4] < .25,
              'remove', [154,154,153,153,115,115,85,85])
        check('113', lambda r: '_Keep' in r['shape'] and r['bbox'][1] < .20
              and r['bbox'][4] > 1., 'hem', [154,154,225,224,74,72,52,52])

        # The audit lists these extra FSHPs but doesn't contain their faces.
        # Exercise the owner's bounds, with a negative control for adjacent chains.
        for code, suffix, bounds, chains, other in [
                ('037y','Ribbon__Mat_CDAcc', [[.03,.39,-.44],[.25,1.07,-.08]],
                 ['ClothCD1__Rl_00','ClothCD1__Rr_03'], 'ClothCD1__Rp_00'),
                ('097y','Acc__Mat_CDAcc', [[.12,.77,-.14],[.23,.93,.02]],
                 ['ClothCD2__A'+letter+'_01' for letter in 'bcdefg'], 'ClothCD1__Ab_01')]:
            name = 'CD_'+code+'_'+suffix
            self.assertIn(name, AUDIT[code]['shapes'])
            for bone in chains+[other]:
                action = wardrobe._island(code, False, name, np.asarray(bounds), {'Jnt_C_'+bone})
                self.assertEqual(action == 'remove', bone != other, (code, bone))

    def test_dispatch_strictness(self):
        xyz = np.array([[.01, 1.17, .085], [0, .87, .11], [.11, .53, .07]], 'f')
        rgb = np.full_like(xyz, 154, dtype='u1')
        with (patch.object(materials, 'shade_adult', wraps=materials.shade_adult) as adult,
              patch.object(materials, 'shade_brief', wraps=materials.shade_brief) as lining,
              patch.object(daywear, 'shade', wraps=daywear.shade) as daytime):
            for c in sorted(wardrobe.CODES):
                out = wardrobe._shade(c, xyz, rgb.copy(), np.arange(3))
                self.assertEqual((out.shape, out.dtype), (rgb.shape, rgb.dtype))
                if c in materials.ADULT_CODES:
                    self.assertEqual(adult.call_args.args[3], materials.LIGHTSKIN_RGB[c])
                    np.testing.assert_array_equal(out[2:], hosiery.shade(c, xyz[2:]))
            self.assertEqual((adult.call_count, lining.call_count, daytime.call_count), (59, 59, 3))
        for call in (lambda: wardrobe._shade('999', xyz, rgb, np.arange(3)),
                     lambda: wardrobe._island('999', False, 'Dress', xyz, set()),
                     lambda: wardrobe._hem(xyz.copy(), '999'),
                     lambda: hosiery.preset('999'), lambda: stockings.owner('999'),
                     lambda: stockings.ease_for(None)):
            with self.assertRaises(KeyError):
                call()
        with patch.dict(materials.LIGHTSKIN_RGB, {}, clear=True):
            with self.assertRaises(KeyError):
                wardrobe._shade('021', xyz, rgb, np.arange(3))
            with self.assertRaises(KeyError):
                hosiery.shade('021', xyz)
        for filename in ('wardrobe.py', 'short_cuts.py', 'stockings.py', 'hosiery.py',
                         'light_outerwear.py', 'evening.py'):
            tree = ast.parse((MOD/filename).read_text())
            for node in ast.walk(tree):
                self.assertNotIsInstance(node, ast.Try)
                if isinstance(node, ast.Import):
                    self.assertFalse({n.name for n in node.names} & {'formalwear', 'nocturne', 'evening_embroidery'})


def strip_mesh(a, b, joints, ya=1.32, yb=1., depth=.035, n=10):
    x = np.linspace(a, b, n)
    y = np.linspace(ya, yb, n)
    points = np.array([(xx, yy, zz) for zz in (-depth, depth) for xx, yy in zip(x,y)], 'f')
    return points, grid_faces(n, 2, False), joints


def tailor_scene(code, specs, generator=None):
    """One connected mesh per synthetic FSHP/LOD, using real U16 index buffers."""
    bones = sorted({joint for _, meshes in specs for _, _, names in meshes for joint in names})
    buf = bytearray(struct.pack(f'<{len(bones)}H', *range(len(bones))))
    shapes = []
    for name, meshes in specs:
        vb = dict(file_off=len(buf), stride=16, attrs={'_p0':(0x1805,0,0), '_i0':(0x0203,12,0)})
        sh = dict(name=name, vb=vb, lods=[], bone_ptr=0, bone_cnt=len(bones), data=[])
        shapes.append(sh)
        start = 0
        for p, f, names in meshes:
            ids = np.resize([bones.index(k) for k in names], len(p)).astype('u1')
            for point, ix in zip(p, ids):
                buf.extend(struct.pack('<fffBxxx', *point, ix))
            sh['data'].append((p, None, None, f, ids[:,None], np.ones((len(p),1))))
            sh['lods'].append(dict(first_v=start, end_v=start+len(p), idx_fmt=1, idx_cnt=f.size, prim=3))
            start += len(p)
        for ld, (_, f, _) in zip(sh['lods'], meshes):
            ld['idx_off'] = len(buf)
            buf.extend(f.astype('<u2').tobytes())
    if generator is None:
        generator = SimpleNamespace(read_lod_geom=lambda _, sh, level: sh['data'][level],
                                    find_islands=lambda faces, n: [list(range(len(faces)))])
    wardrobe._tailor(generator, buf, code, bones, list(range(len(bones))), shapes)

    def result(sh, ld):
        start = sh['vb']['file_off']+ld['first_v']*16
        p = np.ndarray((ld['end_v']-ld['first_v'], 3), '<f4', buf, start, strides=(16,4))
        faces = np.frombuffer(buf, '<u2', ld['idx_cnt'], ld['idx_off']).reshape(-1,3)
        return p, faces

    return [[result(sh, ld) for ld in sh['lods']] for sh in shapes]


def arm_scene(code, generator=None):
    # The negative side has 2048 palm vertices and two skin fragments with
    # an actual 55 mm gap. On the next level only the opposite arm is bare.
    dress = 'CD_'+code+('_Mant' if code == '022' else '_Dress')+'__Mat_Dress'
    body = 'CD_'+code+'_Body__Mat_Body'
    sleeve = lambda s: strip_mesh(.16*s, .47*s, ['Jnt_L_Arm1','Jnt_L_Arm2'])
    skin = lambda s,a,b,n: strip_mesh(a*s,b*s,['Jnt_L_Arm1','Jnt_L_Arm2'], n=n)
    hand = lambda s: strip_mesh(.461*s,.60*s,['Jnt_L_Hand'], .99,.90, n=1024)
    specs = [(dress, [sleeve(-1)]*2),
             (dress, [sleeve(1)]*2),
             ('ShadowModel_PartsA__Mat_Dress', [sleeve(-1)]*2),
             (body, [hand(-1), hand(1)]),
             (body, [skin(-1,.16,.325,11), skin(1,.16,.325,7)]),
             (body, [skin(-1,.38,.46,7), skin(1,.38,.46,5)]),
             (body, [skin(1,.16,.46,12), skin(-1,.16,.46,4)]),
             ('ShadowModel__Mat_Body', [skin(-1,.16,.46,17), skin(1,.16,.46,12)])]
    scene = tailor_scene(code, specs, generator)
    return [[bool(f.any()) for _, f in lods] for lods in scene[:3]]


def pleated_113():
    meshes = []
    for n, h in DENSITIES:
        angle, t = np.meshgrid(2*np.pi*np.arange(n)/n, np.linspace(0,1,h))
        angle += .35*t
        pleat = 1+.06*np.cos(6*angle+25*t)
        x = (.165+.237*(1-t))*np.sin(angle)*pleat
        z = (.125+.227*(1-t))*np.cos(angle)*pleat
        y = .188+.886*t
        p = np.stack((x,y,z),-1).reshape(-1,3).astype('f')
        meshes.append((p, grid_faces(n,h), ['Jnt_C_Hip','Jnt_C_ClothCD1__Sk_00']))
    return meshes


def check_113(generator=None):
    meshes = pleated_113()
    layers = [('CD_113_Keep__Mat_Dress', meshes),
              ('ShadowModel__Mat_Dress', [meshes[-1]])]
    pivot = max(float(p[:,1].max()) for p, _, _ in meshes)
    expected = min(cuts.slit_limit_113(p, f, pivot) for p, f, _ in meshes)
    assert .8 < expected < 1.
    count = 0
    for before, after in zip(layers, tailor_scene('113', layers, generator)):
        for (p, f, _), (q, new_faces) in zip(before[1], after):
            np.testing.assert_array_equal(f, new_faces)
            fitted = p.copy()
            cuts.skirt(fitted, '113', lift=expected, pivot=pivot)
            np.testing.assert_array_equal(q, fitted)
            def area(xyz):
                a,b,c = xyz[f].transpose(1,0,2)
                return np.cross(b-a, c-a)
            assert np.all((area(q)*area(p)).sum(1) > 0)
            count += len(f)
    print(f'113 synthetic pleats: {count} source vs output normal dots positive, '
          f'5 LODs + shadow, common lift {expected:.6f}.')


class GeometryTests(unittest.TestCase):
    def test_live_skin_is_side_and_level_specific(self):
        codes = '021 021x 023y 037y 050 093y 099y 107 107q 113 163 022'
        for code in codes.split():
            with self.subTest(code=code):
                self.assertEqual(arm_scene(code), [[True,False],[False,True],[True,False]])
        # Co-located outer-layer candidates are not a retained inner layer.
        sleeve = strip_mesh(.16,.46,['Jnt_L_Arm1','Jnt_L_Arm2'])
        specs = [('CD_021_Dress__Mat_Dress', [sleeve])]*2
        self.assertTrue(all(mesh[0][1].any() for mesh in tailor_scene('021', specs)))
        puff = strip_mesh(.17,.46,['Jnt_L_Arm1','Jnt_L_Arm2'],depth=.09)
        scene = tailor_scene('021', [('CD_021_PartsA__Mat_Dress',[puff]), specs[0]])
        self.assertFalse(scene[0][0][1].any())
        self.assertTrue(scene[1][0][1].any())
        print('\nArm coverage: 12 models, side swapped between L0/L1, '
              '55 mm gap retained despite 2048 palm vertices and a shadow decoy.')

    def test_retained_sleeve_can_complete_skin(self):
        for code, start, stop, end, inner in [
                ('024y',.02,.576,.252,.187), ('050y',.132,.329,.257,.177),
                ('034y',.16,.45,.373,.304)]:
            dress = 'CD_'+code+'_Dress__Mat_Dress'
            outer_name = 'CD_034y_Trans__Mat_Trans' if code == '034y' else dress
            self.assertIn(outer_name, AUDIT[code]['shapes'])
            for side in (-1,1):
                with self.subTest(code=code, side=side):
                    names = ['Jnt_L_Arm1', 'Jnt_L_Arm1Twist']
                    if code == '024y':
                        names += ['Jnt_C_ClothCD1__Fl_00','Jnt_C_Hip','Jnt_C_Spine1']
                    shell = strip_mesh(start*side,stop*side,names,
                                       1.248 if code=='024y' else 1.359,
                                       .703 if code=='024y' else 1.19, .10)
                    body = strip_mesh(.16*side,end*side,['Jnt_L_Arm1'],1.33,1.15)
                    glove = strip_mesh(inner*side,.54*side,['Jnt_L_Arm2','Jnt_L_Hand'],1.26,.96)
                    specs = [(outer_name,[shell]), ('CD_'+code+'_Body__Mat_Body',[body])]
                    self.assertTrue(tailor_scene(code, specs)[0][0][1].any())
                    specs.append((dress,[glove]))
                    for rows, outer_index, glove_index in ((specs,0,2), (specs[::-1],2,0)):
                        scene = tailor_scene(code, rows)
                        self.assertFalse(scene[outer_index][0][1].any())
                        self.assertTrue(scene[glove_index][0][1].any())

    def test_113_nested_sections_and_pleated_lods(self):
        angle, y = np.meshgrid(np.linspace(-np.pi,np.pi,41), np.linspace(.04,1.12,511))
        x,z = .402*np.sin(angle),.352*np.cos(angle)
        layers = []
        for factor in (.65, .90, 1.):
            xyz = np.stack((x*factor, y, z*factor),-1)
            wardrobe._hem(xyz.reshape(-1,3), '113')
            self.assertTrue((np.diff(xyz[:,:,1], axis=0) > 0).all())
            layers.append(xyz)
        for inner, outer in zip(layers,layers[1:]):
            np.testing.assert_allclose(inner[:,:,1], outer[:,:,1], atol=1e-12)
            self.assertTrue(np.all(np.hypot(inner[:,:,0],inner[:,:,2]) <
                                   np.hypot(outer[:,:,0],outer[:,:,2])))
        check_113()

    def test_five_density_signed_triangles(self):
        triangles = 0
        for n, h in DENSITIES:
            for flare in (0, 1):
                for code in sorted(cuts.CUTS):
                    p, faces = skirt_mesh(code, n, h, flare)
                    out = p.copy()
                    wardrobe._hem(out, code)
                    self.assertTrue(np.isfinite(out).all())
                    self.assertTrue(np.all(oriented_area(p, faces) > 0))
                    self.assertTrue(np.all(oriented_area(out, faces) > 0), (code, n, flare))
                    self.assertTrue(np.all(np.diff(out[:, 1].reshape(h, n), axis=0) > 0))
                    np.testing.assert_allclose(p[-n:], out[-n:], atol=1.e-6)
                    triangles += len(faces)
                    if code in cuts.FITTED:
                        self.assertTrue(np.all((out[:n, 1] >= .78) & (out[:n, 1] <= .85)))
                        if flare:
                            # At the hem and lower hip, every azimuth must
                            # contract, not just the left/right boundaries.
                            keep = np.arange(len(p)) < n*max(1, h//2)
                            r0 = np.hypot(p[keep, 0], p[keep, 2])
                            r1 = np.hypot(out[keep, 0], out[keep, 2])
                            self.assertTrue(np.all(r1 < r0), code)
                            self.assertLess(r1.max(), .19)
                    if code in cuts.SLIT:
                        self.assertAlmostEqual(float(out[n//4, 1]), .938, places=5)
                        other = .938 if code in cuts.DOUBLE else cuts.SLIT[code][1]
                        self.assertAlmostEqual(float(out[3*n//4, 1]), other, places=5)
                        self.assertAlmostEqual(float(out[0, 1]), float(out[n//2, 1]), places=5)
                    if code in cuts.RIBBONS:
                        self.assertTrue(out[n//4, 1] > out[0, 1]+.15)
                    if code in cuts.BODY and code not in cuts.RIBBONS:
                        self.assertGreaterEqual(float(out[:, 1].min()), .824)
        print(f'\nGeometry: 59 cuts x 2 source profiles x 5 densities; {triangles} '
              'signed triangles, 0 reversals, 0 non-finite coordinates.')

    def test_differentials_and_split_boundaries(self):
        for code in cuts.CUTS:
            p, _ = skirt_mesh(code, 48, 12, 1)
            jac = wardrobe._jacobian(wardrobe._hem, p, code)
            self.assertTrue((np.linalg.det(jac) > 0).all())
            # Duplicate seam vertices must be identical under independent
            # evaluation, including wraparound and either side of the rise.
            two = np.repeat(p[::7], 2, axis=0)
            wardrobe._hem(two, code)
            np.testing.assert_array_equal(two[::2], two[1::2])
            if code in cuts.SLIT:
                y = cuts.CUTS[code][0]
                epsilon = 1.e-6
                edge = np.array([[.30, y, z] for z in (-epsilon, 0., epsilon)])
                wardrobe._hem(edge, code)
                self.assertLess(np.ptp(edge[:, 1]), 1.e-7)
                self.assertLess(np.linalg.norm(edge[0]-edge[2]), 2.1e-6)
        for code in cuts._OPENINGS:
            p = np.column_stack([np.full(81, .145), np.linspace(.65, 1., 81), np.full(81, .073)])
            before = p.copy()
            cuts.raise_opening(p, code)
            self.assertTrue(np.all(np.diff(p[:, 1]) > 0))
            self.assertTrue(np.allclose(p[[0,-1]], before[[0,-1]]))

    def test_low_elbows_and_spine2_waist(self):
        palette = stockings.carrier_palette(DONOR_BONES, DONOR_INDICES, CARRIER)
        for level in range(3):
            with self.subTest(level=level):
                donor = low_elbow_donor(level)
                g = SimpleNamespace(read_lod_geom=lambda *args: donor)
                mesh = stockings.clipped(g, None, None, palette, level,
                                         stockings.ease_for('801'), .955, .125)
                xyz, _, _, faces, ids, weights = mesh
                self.assertLess(np.abs(xyz[:, 0]).max(), .16)
                self.assertTrue(np.all(np.isin(ids[weights > 0], [0,1,2])))
                rim = np.isclose(xyz[:, 1], .955)
                self.assertTrue(rim.any())
                self.assertTrue(np.all(np.sum(weights[rim]*(ids[rim] == 0), axis=1) > 0))
                np.testing.assert_allclose(weights.sum(1), 1., atol=1.e-6)
                # Removing the known arm triangles must yield the exact
                # original tube, down to winding, UVs and interpolated weights.
                count = len(grid_faces(DENSITIES[level][0]+1, DENSITIES[level][1], False))
                body = (*donor[:3], donor[3][:count], *donor[4:])
                clean = SimpleNamespace(read_lod_geom=lambda *args: body)
                expected = stockings.clipped(clean, None, None, palette, level,
                                             stockings.ease_for('801'), .955, .125)
                for observed, reference in zip(mesh, expected):
                    np.testing.assert_array_equal(observed, reference)
        self.assertEqual(palette[3], CARRIER['Jnt_C_Hip'])
        self.assertEqual(palette[4], CARRIER['Jnt_C_Hip'])
        self.assertTrue(np.all(palette[[36,60,61,62,63]] < 0))
        donor = low_elbow_donor(1)
        g = SimpleNamespace(read_lod_geom=lambda *args: donor)
        for v in (np.argmin(abs(donor[0][:,1] - .5)), -1):
            before = donor[4][v].copy(), donor[5][v].copy()
            donor[4][v, 2] = 64
            donor[5][v, 2] = .01
            donor[5][v, 0] -= .01
            with self.assertRaisesRegex(ValueError, r'Unmapped donor influence .*64'):
                stockings.clipped(g, None, None, palette, 1, stockings.ease_for('801'), .955, .125)
            donor[4][v], donor[5][v] = before
        with self.assertRaisesRegex(ValueError, 'Unmapped donor influence'):
            stockings.retarget(np.array([[36,60]]), np.array([[.5,.5]]), palette)

    def test_palette_and_clip(self):
        names = ['Jnt_C_Hip', 'Jnt_C_ClothCD__Sk_00', 'Jnt_C_ClothCD__Sk_01']
        self.assertEqual(cuts._palette(names, [0,1,2], {0,2})[2], 2)
        self.assertEqual(cuts._palette(names, [0,1,2], {0,1,2})[2], 1)
        with self.assertRaises(ValueError):
            stockings.carrier_palette(names, [0,1,2], {'Jnt_C_Hip': 256})
        with self.assertRaises(ValueError):
            stockings.retarget(np.array([[0,1]]), np.array([[.5,.5]]), np.array([0,-1]))
        for level, (n, h) in enumerate(DENSITIES):
            donor = cylinder(n, h)
            g = SimpleNamespace(read_lod_geom=lambda *args: donor)
            for code, top in (('833',.955), ('802',.775), ('805',.805)):
                leg = stockings.clipped(g, None, None, np.array([0,1,2]), level, stockings.ease_for(code), top, .125)
                xyz, normal, uv, faces, ids, weights = leg
                self.assertTrue(all(np.isfinite(attr).all() for attr in leg))
                self.assertGreaterEqual(xyz[:, 1].min(), .12499)
                self.assertAlmostEqual(float(xyz[:, 1].max()), top, places=6)
                self.assertTrue(np.all(np.isin(ids, [1,2])))
                self.assertLess(int(faces.max()), len(xyz))
                self.assertFalse(np.any(np.diff(np.sort(faces, axis=1), axis=1) == 0))
                np.testing.assert_allclose(weights.sum(1), 1., atol=1.e-6)
                np.testing.assert_allclose(np.linalg.norm(normal, axis=1), 1., atol=1.e-6)
                a, b, c = xyz[faces].transpose(1,0,2)
                self.assertTrue(np.all(np.linalg.norm(np.cross(b-a,c-a), axis=1) > 1e-12))


class HosieryTests(unittest.TestCase):
    def test_all_fibres_and_cuffs(self):
        finishes, measured = set(), {}
        self.assertEqual(set(hosiery.LOOK), materials.ADULT_CODES)
        self.assertEqual({c for c, look in hosiery.LOOK.items() if look.strap},
                         {'039y', '092', '092y', '100'})
        for c, look in sorted(hosiery.LOOK.items()):
            finishes.add(look.finish)
            sample = swatch(c)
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
            if look.strap:
                xyz = np.array([[.113,.79,.044], [-.113,.79,.044]])
                rgb = hosiery.shade(c, xyz, np.array([[.44,0,.898],[-.44,0,.898]]))
                self.assertFalse(np.array_equal(rgb[0], rgb[1]))
                np.testing.assert_array_equal(rgb[1], materials.LIGHTSKIN_RGB[c])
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
        self.assertEqual(masks[hosiery.NAMES['LongStrap']][361,194], 255)
        self.assertEqual(masks[hosiery.NAMES['LongStrap']][361,400], 0)

    def test_every_structural_atlas(self):
        atlas = stockings.leg_atlas(cylinder(64, 24), size=256)
        waist = np.full_like(atlas[0], np.nan)
        waist[10:37, 20:232] = [0., .87, .13]
        mask = np.isfinite(waist[..., 1])
        chart_data = (mask, waist[mask], np.full((mask.sum(), 3), 156, 'u1'))
        with patch.object(materials, 'shade_brief', wraps=materials.shade_brief) as lining:
            for ac in stockings.STYLES:
                code = stockings.owner(ac)
                image = stockings.fabric(ac, atlas, chart_data if ac in stockings.LINED else None)
                self.assertEqual(image.size, (256,256))
                self.assertEqual(image.mode, 'RGBA')
                xyz, normal = atlas
                live = np.isfinite(xyz[...,1])
                expected = hosiery.shade(code, xyz[live], normal[live])
                np.testing.assert_array_equal(np.asarray(image)[live, :3], expected)
                if hosiery.LOOK[code].top is not None:
                    check = live & (xyz[:, :, 1] > .765) & (normal[:, :, 2] < -.85)
                    self.assertGreater(check.sum(), 100)
                    self.assertTrue(np.all(np.asarray(image)[check, :3] == materials.LIGHTSKIN_RGB[code]))
            self.assertEqual(lining.call_count, len(stockings.LINED))
        with self.assertRaises(ValueError):
            stockings.fabric('833', atlas, (live, atlas[0][live], expected))
        print(f'\nBaked {len(stockings.STYLES)} synthetic AC atlases; '
              f'{len(FULL)} FULL models; {len(hosiery.NAMES)} native binary masks.')


def packed_mesh(g):
    """Pack actual generator vertex formats into five visible and one shadow range."""
    bones = ['Jnt_C_ClothCD__Sk_00', 'Jnt_C_ClothCD__Sk_01',
             'Jnt_C_ClothCD__Mt_00', 'Jnt_C_Spine2', 'Jnt_C_Hip']
    buf = bytearray(struct.pack('<5H', *range(5)))
    records, shapes = [], []
    for shadow in (False, True):
        levels = (DENSITIES[-1],) if shadow else DENSITIES
        stride = 36
        attrs = {'_p0': (0x1805, 0, 0), '_n0': (0x0e02, 12, 0),
                 '_t0': (0x0e02, 16, 0), '_u0': (0x1205, 20, 0),
                 '_i0': (0x0903, 24, 0), '_w0': (0x1705, 28, 0)}
        vb = dict(attrs=attrs, stride=stride, file_off=len(buf))
        shape = dict(name='ShadowModel__Mat_Dress' if shadow else 'CD_031_Dress__Mat_Dress',
                     bone_ptr=0, bone_cnt=len(bones), vb=vb, lods=[])
        start = 0
        indices = []
        for n, h in levels:
            p, faces = skirt_mesh('031', n, h, 1)
            torso = np.array([[-.11,1.06,-.08], [.14,1.16,.09], [.08,1.31,-.03]])
            cape = np.array([[-.24,.87,-.21], [.25,1.09,-.17], [.18,1.33,-.05]])
            points = np.vstack((p, torso, cape)).astype('f')
            extra = np.arange(len(p), len(p)+6).reshape(2,3)
            faces = np.vstack((faces,extra)).astype('<u2')
            rows = bytearray(len(points)*stride)
            for i, (x,y,z) in enumerate(points):
                angle = 2*np.pi*(i%n)/n
                normal = np.array([np.sin(angle), 0., np.cos(angle)])
                tangent = np.array([np.cos(angle), 0., -np.sin(angle)])
                ix = 1 if i < len(p) else 3 if i < len(p)+3 else 2
                struct.pack_into('<fffIIeeBBxxff', rows, i*stride, x,y,z,
                                 g.pack_snorm10(normal), g.pack_snorm10(tangent,3),
                                 (i%n)/n, (i//n)/h, ix, 0, 1., 0.)
            buf.extend(rows)
            shape['lods'].append(dict(first_v=start, end_v=start+len(points), idx_fmt=1,
                                      prim=3, idx_cnt=faces.size))
            start += len(points)
            indices.append(faces)
            records.append((shape, len(indices)-1, points.copy(), faces))
        vb['v_cnt'] = start
        for lod, faces in zip(shape['lods'], indices):
            lod['idx_off'] = len(buf)
            buf.extend(faces.tobytes())
        shapes.append(shape)
    return buf, shapes, bones, records


def donor_check(g):
    """Two disjoint four-corner swatches and a tube, never a game model."""
    xyz = np.array([[x,y,z] for z in (-.10,.08) for y in (.825,.973) for x in (-.141,.141)], 'f')
    normal = np.repeat([[0.,0.,-1.],[0.,0.,1.]], 4, axis=0).astype('f')
    uv = np.repeat([[.24,.25],[.74,.75]], 4, axis=0).astype('f')
    tri = np.array([[0,2,1],[2,3,1],[4,5,6],[5,7,6]])
    panels = (xyz, normal, uv, tri, np.zeros((8,4),'u1'), np.tile([1.,0,0,0],(8,1)))
    template = Image.new('RGB',(16,16),(95,121,147))
    ImageDraw.Draw(template).rectangle((0,0,7,7), fill=(173,127,108))
    shapes = [dict(name='test_Body__Mat_Body'), dict(name='test_Dress__Mat_Dress')]
    # The geometry reader itself is exercised on packed buffers separately.
    def read(data, sh, level=0):
        assert data == b'BNTX'
        return low_elbow_donor(level) if sh is shapes[0] else panels

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        file = root/'Character/CD/031y/CD_031y.bfres.zst'
        file.parent.mkdir(parents=True)
        file.write_bytes(g.zstd.compress(b'BNTX'))
        fixture = SimpleNamespace(
            OUT_ROMFS=root, read_lod_geom=read, find_islands=g.find_islands,
            parse_bfres_all_lods=lambda _: (DONOR_BONES, DONOR_INDICES, shapes),
            bntx_decode_img=lambda *_: template)
        build = wardrobe.full_length(fixture, CARRIER, {'CD_041': .166, 'CD_049y': 0.})
        with patch.object(materials, 'shade_brief', wraps=materials.shade_brief) as lining:
            lods, image = build('801')
            assert lining.call_count == 1 and lining.call_args.args[0] == '041'
            positions, original = lining.call_args.args[1:]
            assert np.all(original[positions[:,2] < 0] == [173,127,108])
            assert np.all(original[positions[:,2] > 0] == [95,121,147])
        assert len(lods) == 5 and image.size == (1024,1024)
        for p,n,uv,faces,ib,weights in lods:
            assert np.all(uv[-8:,1] < .20) and np.all(uv[:-8,1] >= .21)
            assert np.all(faces[-4:] >= len(p)-8) and faces.max() < len(p)
            assert np.isfinite(p).all() and np.max(ib) < len(CARRIER)
            assert np.abs(p[:, 0]).max() < .16
            np.testing.assert_allclose(weights.sum(1), 1., atol=1.e-6)
        partial = [cylinder(n,h) for n,h in DENSITIES]
        lined, _ = build('802', partial)
        assert all(len(a[0]) == len(b[0])+8 for a,b in zip(lined,partial))
        heels, _ = build('828')
        assert len(heels) == 5 and all(q[0][:,1].min() == 0. for q in heels)
    print('Synthetic graft: 5 levels, distinct front/rear donor UVs and albedo, '
          'AC_801 low elbows + Spine2, AC_802 lined partial and AC_828 to foot verified.')


def asset_table_check(g):
    """Build a miniature AssetTable in memory. No native rows or models."""
    defaults = [(aid,'CD_'+look[0]) for aid,look in g.LOOKS.items()]
    variants = [(g.DEFAULTS['CD_044'],'CD_027y'), (g.DEFAULTS['CD_027'],'CD_027y'),
                (g.DEFAULTS['CD_049'],'CD_049y'), (g.DEFAULTS['CD_098'],'CD_049y')]
    records = defaults+variants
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
        struct.pack_into('<H', data, rec+0x20, 1)
        group = len(data)
        data.extend(bytes(32))
        pointer(rec+0x28, group)
        struct.pack_into('<H', data, group, 2)
        pointer(group+8, group+16)
        string(group+16, aid)
        string(group+24, 'デフォルト衣装' if i < len(defaults) else 'イベント')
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
            _, covers, _ = g.patch_asset_table({})
            out = (g.OUT_ROMFS/'GameData/AssetTable.bin').read_bytes()
        shoes = []
        for i in range(len(defaults),len(records)):
            rec = 32+0x40+i*0x180
            count, = struct.unpack_from('<H',out,rec+0x98)
            ptr, = struct.unpack_from('<Q',out,rec+0xa0)
            offsets = struct.unpack_from(f'<{count}Q',out,32+ptr)
            shoes.append(tuple(out[32+j:out.index(0,32+j)].decode().split('(')[0] for j in offsets))
        expected = [('AC_968','AC_834'),('AC_926','AC_834'),
                    ('AC_974','AC_828'),('AC_966','AC_828')]
        print('Synthetic AssetTable readback:', shoes,
              'cover:', covers['CD_027y'], covers['CD_049y'])
        assert shoes == expected
        assert covers['CD_027y'] == .134 and covers['CD_049y'] == 0.
        assert abs(stockings.bottom_for('834', covers)-.119) < 1.e-6
        assert stockings.bottom_for('828', covers) == 0.


def generator_checks():
    """Requires the generator's native compression.zstd (Python 3.14)."""
    import make_female_glamour as g

    asset_table_check(g)
    assert arm_scene('021', g) == [[True,False],[False,True],[True,False]]
    check_113(g)
    donor_check(g)
    assert len(g.LOOKS) == 33
    assert len(g.NATIVE_SOCKS) == 21
    assert set(g.NATIVE_SOCKS).isdisjoint(stockings.BY_MODEL)
    for code in materials.ADULT_CODES:
        if 'CD_'+code in g.NATIVE_SOCKS:
            assert g.NATIVE_SOCKS['CD_'+code][0] in {'Plain', 'Long', 'Seam'}
    for body, _, preset, _ in g.LOOKS.values():
        if 'CD_'+body not in stockings.BY_MODEL:
            assert preset == hosiery.preset(body)
        else:
            assert preset is None

    buf, shapes, bones, records = packed_mesh(g)
    wardrobe._tailor(g, buf, '031', bones, list(range(len(bones))), shapes)
    for shape, level, before, original in records:
        p,n,_,f,ib,w = g.read_lod_geom(buf, shape, level)
        expected = before[:-6].copy()
        wardrobe._hem(expected, '031')
        np.testing.assert_allclose(p[:-6], expected)
        np.testing.assert_array_equal(p[-6:], before[-6:])
        np.testing.assert_array_equal(f[:-1], original[:-1])
        assert not f[-1].any()  # cape removed, not the protected central triangle
        assert np.all(ib[w>0] < len(bones))
        assert np.all(ib[:-6,0][np.any(before[:-6] != p[:-6], axis=1)] == 0)
        assert np.all(oriented_area(p,f[:-2])>0)
        np.testing.assert_allclose(np.linalg.norm(n,axis=1), 1., atol=1e-5)
        assert np.all((n[:-6]*p[:-6]*[1,0,1]).sum(1)>0)
        vb, ld = shape['vb'], shape['lods'][level]
        raw = np.ndarray(len(p), '<u4', buf, vb['file_off']+ld['first_v']*vb['stride']+16,
                         strides=(vb['stride'],))
        tangents, sign = g.unpack_snorm10(raw)
        assert np.all(sign == 3)
        assert np.max(abs(np.sum(n*tangents, axis=1))) < .005
    print('Generator checks: 33 LOOKS / 21 native presets; real read_lod_geom + find_islands '
          'on 5 synthetic buffers + shadow; packed frames, palette and winding passed.')


def _label(draw, xy, text, size=18, colour='#1d3635', anchor='la'):
    draw.text(xy, text, font=ImageFont.load_default(size=size), fill=colour, anchor=anchor)


def _plate(title, subtitle, height):
    canvas = Image.new('RGB', (1560, height), '#eeefec')
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0,0,1560,118), fill='#142e31')
    _label(draw, (42,18), title, 39, '#ffffff')
    _label(draw, (44,75), subtitle, 19, '#b6d7d2')
    _label(draw, (1517,31), 'TRACK A    /    029f2cc1', 21, '#a2d9c8', 'ra')
    return canvas, draw


def preview_hosiery(path):
    canvas, draw = _plate('Hosiery   /   material samples',
                          'Synthetic cylinders, front + back. Colour before lighting and texture compression.', 1120)
    examples = [
        ('050','Black 15D'), ('098','Black 20D'), ('031','Back seam 20D'),
        ('037','White 20D'), ('024','Pearl white 25D'), ('091','Milk white 30D'),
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
            desc = f'Cuff at {look.top:.2f} m'
        _label(draw, (x+16,y+181), desc, 16, '#54716f')
        skin = materials.LIGHTSKIN_RGB[c]
        draw.rounded_rectangle((x+350,y+183,x+371,y+201), radius=3, fill=skin)
        _label(draw, (x+472,y+181), '#'+bytes(skin).hex().upper(), 16, '#54716f', 'ra')
    _label(draw, (42,1069), 'Reference albedo, not a game render. Native binary skin masks store coverage and a single tint, not these continuous RGB gradients.', 18)
    canvas.save(path/'hosiery-swatches.png')


def preview_profiles(path):
    canvas, draw = _plate('Cut profiles   /   longitudinal sections',
                          'Identical synthetic flares, fitted with the production transforms. Labels and axes in metres.', 956)
    profiles = [('010', '01   /   Ribbon'), ('049y', '01   /   Facing'),
                ('031', '02   /   Fitted'), ('107', '03   /   Double slit')]
    key = [('#a6a8af', 'Source flare'), ('#10796e', 'Front section'), ('#a34834', 'Side section')]
    for i, (colour, text) in enumerate(key):
        x = 46+264*i
        draw.line((x,158,x+44,158), fill=colour, width=5)
        _label(draw, (x+56,144), text, 18)
    _label(draw, (1515,140), 'Vertical axis: height     /     Horizontal axis: radial distance', 18, '#47605e', 'ra')
    for i, (code, label) in enumerate(profiles):
        x, y = 34+375*i, 198
        draw.rounded_rectangle((x,y,x+362,y+662), radius=14, fill='#ffffff')
        _label(draw, (x+21,y+16), label, 23)
        _label(draw, (x+342,y+20), 'CD_'+code, 15, '#54716f', 'ra')
        # Positive half-section; use the same physical scale on both axes.
        low, _ = cuts.CUTS[code]
        px = lambda r: int(round(x+72+645*r))
        py = lambda a: int(round(y+69+645*(1.05-a)))
        for h in (.30,.40,.50,.60,.70,.80,.90,1.0):
            draw.line((px(0.),py(h),px(.409),py(h)), fill='#e0e5e3', width=1)
            _label(draw, (px(0)-9,py(h)), f'{h:.2f}', 14, '#607a76', 'rm')
        for r in (0.,.1,.2,.3,.4):
            draw.line((px(r),py(1.05),px(r),py(.30)), fill='#e0e5e3', width=1)
            _label(draw, (px(r),py(.30)+9), f'{r:.1f}', 14, '#607a76', 'ma')
        # Source is round so front/side differences in the fitted samples
        # come from the actual angular rise, not different input radii.
        radius = np.linspace(.385, .16, 512)
        heights = np.linspace(low, 1.045, len(radius))
        traces = []
        for side in (False, True):
            p = np.column_stack((radius*side, heights, radius*(not side)))
            wardrobe._hem(p, code)
            traces.append((np.hypot(p[:,0], p[:,2]), p[:,1]))
        for (r, h), (colour, _) in zip([(radius,heights), *traces], key):
            xy = [(px(ri),py(hi)) for ri, hi in zip(r,h) if hi >= .30]
            draw.line(xy, width=4, fill=colour, joint='curve')
            if h[0] >= .30:
                a,b = xy[0]
                draw.ellipse((a-5,b-5,a+5,b+5), fill=colour)
        _label(draw, (x+21,y+593), f'Front   {traces[0][1][0]:.3f} m', 17, '#10796e')
        _label(draw, (x+341,y+593), f'Side   {traces[1][1][0]:.3f} m', 17, '#a34834', 'ra')
        _label(draw, (x+21,y+623), f'Source hem   {low:.3f} m', 16, '#607a76')
    _label(draw, (40,892), 'The 049y section is an attached facing only. Separable outer panels are removed. The lower plot boundary is 0.30 m.', 18)
    canvas.save(path/'silhouette-profiles.png')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--preview-dir', type=Path)
    parser.add_argument('--generator', action='store_true',
                        help='Also exercise the generator readers (Python 3.14).')
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2, stream=sys.stdout).run(
        unittest.defaultTestLoader.loadTestsFromModule(sys.modules[__name__]))
    if not result.wasSuccessful():
        raise SystemExit(1)
    if args.generator:
        generator_checks()
    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
        preview_hosiery(args.preview_dir)
        preview_profiles(args.preview_dir)
        print('Wrote hosiery-swatches.png and silhouette-profiles.png')
