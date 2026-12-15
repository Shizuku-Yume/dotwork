"""Synthetic one-layer meshes and packed BFRES records; no game inputs."""
from __future__ import annotations

import contextlib
import importlib.util
import io
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import check_surface as surface


def body(*, missing_left=False, band_gap=False, neck_top=1.50):
    """Surface of connected cuboids: a pelvis and two legs; open at neck."""
    axes = ([-.22, -.04, .04, .22],
            [0., .12, .40, .60, .76, 1.05, 1.41, neck_top], [-.08, .08])
    cells = {(x, y, 0) for x in range(3) for y in range(7)
             if y >= 4 or (x != 1 and not (x == 0 and missing_left)
                           and not (x == 0 and y == 2 and band_gap))}
    triangles = []
    for cell in sorted(cells):
        for a in range(3):
            b, c = (a + 1) % 3, (a + 2) % 3
            for direction in (-1, 1):
                n = list(cell)
                n[a] += direction
                if tuple(n) in cells or (a == 1 and direction == 1 and n[a] == 7):
                    continue
                corners = []
                for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    p = list(cell)
                    p[a] += direction == 1
                    p[b] += u
                    p[c] += v
                    corners.append([axes[i][p[i]] for i in range(3)])
                i, j, k, l = corners
                triangles.extend(((i, j, k), (i, k, l)))
    return np.asarray(triangles, dtype=np.float32)


def part(name, tris, *, flip=False, delta=0., pad=True):
    xyz = np.asarray(tris, dtype=np.float32).reshape(-1, 3)
    f = np.arange(len(xyz), dtype=np.int64).reshape(-1, 3)
    if pad:
        f = np.vstack((f, [0, 0, 0]))
    # Different palette entries may point to the same skeleton bone.
    order, w = ([1, 2, 255, 255], [.25 + delta, .75 - delta, 0, 0]) if flip else (
        [0, 1, 255, 255], [.75, .25, 0, 0])
    return name, xyz, f, np.tile(order, (len(xyz), 1)), np.tile(w, (len(xyz), 1))


def gate(*parts):
    return surface.check_lod(parts, ['pelvis', 'knee'], [0, 1, 0])


def binary_fixture(lods):
    """Pack enough of the genuine FMDL/FSKL/FVTX/FSHP layout for the repo reader."""
    shapes = [(name, [part(name, tr, flip=(name == 'Skin')) for tr in levels]) for name, levels in lods]
    buf = bytearray(0x20000)
    meta = iter(range(0x3800, 0x8000, 0x80))
    pool = 0x8000
    geom = pool
    p = lambda fmt, off, *values: struct.pack_into('<' + fmt, buf, off, *values)

    def string(s):
        off = next(meta)
        bs = s.encode()
        p('H', off, len(bs))
        buf[off + 2:off + 2 + len(bs)] = bs
        return off

    p('Q', 0xb0, 0x200)
    p('Q', 0x208, pool)
    p('Q', 0x28, 0x280)
    p('QQQ', 0x298, 0x340, 0x600, 0xa00)
    p('HHH', 0x2e8, len(shapes), len(shapes), 0)
    p('QQ', 0x350, 0x420, 0x500)
    p('HHH', 0x378, 2, 3, 0)
    p('Q', 0x420, string('pelvis'))
    p('Q', 0x480, string('knee'))
    p('HHH', 0x500, 0, 1, 0)
    for i, (name, levels) in enumerate(shapes):
        fv, fs = 0x600 + i * 0x58, 0xa00 + i * 0x60
        ld = 0x1100 + i * 0x300
        p('QQQ', fs + 8, string(name), fv, ld)
        p('B', fs + 0x5b, len(levels))
        attr, stride = next(meta), next(meta)
        p('Q', fv + 8, attr)
        p('Q', fv + 0x38, stride)
        p('I', stride, 32)
        p('I', fv + 0x48, geom - pool)
        p('B', fv + 0x4c, 3)
        p('I', fv + 0x50, sum(len(level[1]) for level in levels))
        for j, (nm, fmt, offset) in enumerate((('_p0', 0, 0), ('_i0', 0xb03, 12), ('_w0', 0x1905, 16))):
            p('QIHH', attr + 16 * j, string(nm), fmt, offset, 0)
        for _, xyz, _, idx, weights in levels:
            for v, ii, w in zip(xyz, idx, weights):
                p('3f4B4f', geom, *v, *ii, *w)
                geom += 32
        first = 0
        for j, (_, xyz, faces, _, _) in enumerate(levels):
            p('IIIII', ld + j * 0x38 + 0x20, geom - pool, 3, 1, faces.size, first)
            raw = faces.astype('<u2').tobytes()
            buf[geom:geom + len(raw)] = raw
            geom += len(raw)
            first += len(xyz)
    return bytes(buf[:geom])


class SurfaceTests(unittest.TestCase):
    def test_split_skin_and_cloth_welds_seams_weight_order_and_matrix_aliases(self):
        a = body()
        self.assertEqual([], gate(part('Cloth', a[::2]), part('Skin', a[1::2], flip=True, delta=.002)))

    def test_weld_at_tenth_mm_collapses_sub_grid_seam(self):
        a = body()
        b = a[1::2].copy()
        b[:, :, 0] += .00004
        self.assertEqual([], gate(part('A', a[::2]), part('B', b)))

    def test_above_grid_offset_leaks(self):
        a = body()
        self.assertTrue(any('open edge' in s for s in gate(part('A', a[::2]), part('B', a[1::2] + [.00006, 0, 0]))))

    def test_neck_threshold_is_strict(self):
        self.assertTrue(any('open edge' in s for s in gate(part('body', body(neck_top=1.40)))))

    def test_one_lost_face_reports_open_edge_location(self):
        e = gate(part('body', body()[1:]))
        self.assertTrue(any('open edge outside neck at (' in s for s in e), e)

    def test_no_live_faces_are_not_a_pass(self):
        self.assertEqual(['no live visible triangles'], gate(part('empty', [])))

    def test_unreferenced_and_zero_weight_palette_indices_are_ignored(self):
        nm, xyz, f, idx, w = part('body', body())
        self.assertEqual([], gate((nm, np.vstack((xyz, [np.nan] * 3)), f, idx, w)))

    def test_different_seam_weights_fail_even_if_indices_are_valid(self):
        a = body()
        self.assertTrue(any('seam weights differ' in s for s in gate(part('A', a[::2]), part('B', a[1::2], flip=True, delta=.03))))

    def test_weight_tolerance_is_pairwise_not_just_against_first_vertex(self):
        a = body()
        self.assertTrue(any('seam weights differ' in s for s in gate(
            part('reference', a[::2]),
            part('high', a[1::2], flip=True, delta=.003),
            part('low', a[1::2], flip=True, delta=-.003),
        )))

    def test_edge_shared_by_three_distinct_faces_is_rejected(self):
        a = body()
        extra = a[:1].copy()
        extra[:, 2] += [.013, .017, .03]
        self.assertTrue(any('non-manifold edge (3 faces)' in s for s in gate(
            part('body', a), part('extra', extra),
        )))

    def test_positive_invalid_palette_index_and_invalid_mapped_bone(self):
        nm, xyz, f, idx, w = part('body', body())
        idx[0, 0] = 254
        self.assertTrue(any('positive-weight' in s for s in gate((nm, xyz, f, idx, w))))
        idx[0, 0] = 2
        self.assertTrue(any('positive-weight' in s for s in surface.check_lod([(nm, xyz, f, idx, w)], ['a', 'b'], [0, 1, 99])))

    def test_negative_or_nan_weight_is_rejected(self):
        for value in (-.01, np.nan):
            with self.subTest(value=value):
                nm, xyz, f, idx, w = part('body', body())
                w[0, 0] = value
                self.assertTrue(any('invalid weight' in s for s in gate((nm, xyz, f, idx, w))))

    def test_invalid_triangle_index_is_not_padding(self):
        nm, xyz, f, idx, w = part('body', body())
        f[-1] = (0, 0, len(xyz))
        self.assertTrue(any('out of bounds' in s for s in gate((nm, xyz, f, idx, w))))

    def test_welded_duplicate_detected_across_shapes_and_reversed_winding(self):
        a = body()
        self.assertTrue(any('duplicate face' in s for s in gate(part('body', a), part('duplicate', a[:1, ::-1]))))

    def test_nonpadding_degenerate_face_is_not_ignored(self):
        a = body()
        bad = a[:1].copy()
        bad[:, 1] = bad[:, 0]
        self.assertTrue(any('degenerate live triangle' in s for s in gate(part('body', a), part('degenerate', bad))))

    def test_disconnected_closed_fragment(self):
        p = np.asarray([[.30, .30, .01], [.31, .30, .01], [.30, .31, .01], [.30, .30, .02]])
        tet = p[[[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]]
        e = gate(part('body', body()), part('shard', tet))
        self.assertTrue(any('disconnected surface island (4 faces)' in s for s in e), e)
        self.assertFalse(any('open edge' in s for s in e), e)

    def test_closed_mesh_missing_one_leg_is_not_a_pass(self):
        e = gate(part('body', body(missing_left=True)))
        self.assertTrue(any('leg x<0 missing/cross-segment gap' in s for s in e), e)
        self.assertFalse(any('open edge' in s or 'leg x>0' in s for s in e), e)

    def test_closed_disjoint_thigh_band_is_not_a_pass(self):
        e = gate(part('body', body(band_gap=True)))
        self.assertTrue(any('disconnected surface island' in s for s in e), e)
        self.assertTrue(any('leg x<0 missing' in s for s in e), e)

    def test_clipping_cannot_borrow_y_span_from_other_leg(self):
        tri = np.asarray([[.10, .40, 0], [.10, .50, 1], [-.10, .75, 0]])
        self.assertEqual((.12, np.float64(.40)), surface.leg_coverage(tri, np.array([[0, 1, 2]]), 1))
        self.assertEqual((.12, np.float64(.61875)), surface.leg_coverage(tri, np.array([[0, 1, 2]]), -1))

    def test_invalid_code_cannot_escape_the_romfs_path(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
            surface.main(['/does-not-exist', '../093'])
        self.assertEqual(2, err.exception.code)


@unittest.skipIf(importlib.util.find_spec('compression') is None, 'Packed CLI fixtures need standard Python 3.14 zstd')
class PackedTests(unittest.TestCase):
    def test_cli_two_models_aggregates_lods_and_labels_failures(self):
        reader = surface.load_reader()
        a = body()
        shadow = a[:1].copy()
        shadow[0, 0, 0] = np.nan
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for code in ('031', '093'):
                path = Path(tmp, 'Character', 'CD', code, f'CD_{code}.bfres.zst')
                path.parent.mkdir(parents=True)
                second = a[1::2] if code == '031' else a[3::2]
                path.write_bytes(reader.zstd.compress(binary_fixture([
                    ('Cloth', [a[::2]] * 5), ('Skin', [a[1::2]] * 4 + [second]),
                    ('ShadowModel', [shadow]),
                ])))
                paths[code] = path
            cmd = [sys.executable, str(ROOT / 'tools' / 'check_surface.py'), tmp]
            good = subprocess.run(cmd + ['031'], capture_output=True, text=True)
            self.assertEqual(0, good.returncode, good.stderr)
            self.assertEqual(5, good.stdout.count('[OK] CD_031 LOD'))
            bad = subprocess.run(cmd + ['031', '093', '049'], capture_output=True, text=True)
            self.assertEqual(1, bad.returncode)
            self.assertIn('[FAIL] CD_093 LOD4: open edge outside neck at (', bad.stderr)
            self.assertIn('[OK] CD_093 LOD3', bad.stdout)
            self.assertIn('[FAIL] CD_049:', bad.stderr)
            paths['031'].write_bytes(b'not a zstd frame')
            corrupt = subprocess.run(cmd + ['031'], capture_output=True, text=True)
            self.assertEqual(1, corrupt.returncode)
            self.assertIn('[FAIL] CD_031:', corrupt.stderr)
            self.assertNotIn('Traceback', corrupt.stderr)


if __name__ == '__main__':
    unittest.main()
