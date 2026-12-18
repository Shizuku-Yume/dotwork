#!/usr/bin/env python3
"""Gate a single-layer, standard bind-pose CD surface from a packed RomFS.

Intentional prop draws (``__Mat_Prop`` shapes such as the canon prosthesis)
are checked on their own: they must be live, finite and correctly skinned,
but their open seams and separate islands are by design.

Uses the repository's BFRES reader (and thus its normal Python 3.14/NumPy/Pillow
environment). No donor files, renderer, or generator execution is required.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import re
import struct
import sys

import numpy as np


PROP_SUFFIX = '__Mat_Prop'
WELD_SCALE = 10_000  # metre coordinates -> 0.1 mm grid
NECK_Y = 1.40
WEIGHT_TOL = 1 / 255 + 1e-6  # permit one UNORM8 step across differently packed shapes
# Standard standing bind pose: check above the feet, through the knees and
# thighs. Ignore the narrow centre strip so the other leg cannot fill its gap.
LEG_LOW, LEG_TOP, LEG_X = .12, .75, .025


class SurfaceError(ValueError):
    pass


def at(point):
    return '(' + ', '.join(f'{v:.5f}' for v in point) + ') m'


def leg_coverage(points, faces, side):
    """Y intervals of real triangles clipped to that side of the midline.

    A slanted triangle that crosses the midline contributes only the part
    actually on the requested side, not its original bounding box.
    """
    xyz = points[faces]
    distance = side * xyz[:, :, 0] - LEG_X
    inside = distance >= 0
    y = xyz[:, :, 1]
    ymin = np.where(inside, y, np.inf).min(axis=1)
    ymax = np.where(inside, y, -np.inf).max(axis=1)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        cross = np.flatnonzero(inside[:, i] != inside[:, j])
        if len(cross):
            t = distance[cross, i] / (distance[cross, i] - distance[cross, j])
            hit = y[cross, i] + t * (y[cross, j] - y[cross, i])
            ymin[cross] = np.minimum(ymin[cross], hit)
            ymax[cross] = np.maximum(ymax[cross], hit)
    keep = (ymax > ymin) & (ymax > LEG_LOW) & (ymin < LEG_TOP)
    covered = LEG_LOW
    for lo, hi in sorted(zip(ymin[keep], ymax[keep])):
        if lo > covered + 1e-9:
            return covered, min(float(lo), LEG_TOP)
        covered = max(covered, float(hi))
        if covered >= LEG_TOP - 1e-9:
            return None
    return covered, LEG_TOP


def check_lod(parts, bones, matrix_to_bone, *, surface=True):
    """Return geometry failures for one LOD after merging all visible parts.

    A part is (shape name, positions, triangle indices, palette indices,
    weights). Only vertices reached by non-padding tris are inspected.
    With ``surface=False`` the part is an intentional prop: its open seams,
    welded-duplicate LOD collapse and separate islands are by design, so only
    indices, positions, weights and weld weight consistency are enforced.
    """
    welded = {}
    points = []
    raw_y_min = []
    seam_weights = []
    faces = []
    errors = []

    for name, xyz, triangles, palette, weights in parts:
        live = triangles[np.any(triangles != 0, axis=1)]
        if not len(live):
            continue
        bad = (live < 0) | (live >= len(xyz))
        if bad.any():
            tri, corner = np.argwhere(bad)[0]
            errors.append(f'{name} active triangle {tri}: vertex index {live[tri, corner]} out of bounds')
            continue
        used = np.unique(live)
        p = np.asarray(xyz[used], dtype=np.float64)
        if not np.isfinite(p).all() or np.any(np.abs(p) >= 2**62 / WELD_SCALE):
            bad_v = np.flatnonzero(np.any(~np.isfinite(p) | (np.abs(p) >= 2**62 / WELD_SCALE), axis=1))[0]
            errors.append(f'{name} vertex {used[bad_v]}: invalid position {at(p[bad_v])}')
            continue
        # Round the original metre coordinates to nearest grid point, ties to even.
        keys = np.rint(p * WELD_SCALE).astype(np.int64)
        remap = np.full(len(xyz), -1, dtype=np.int64)
        for vertex, pos, key in zip(used, p, map(tuple, keys)):
            skin = defaultdict(float)
            valid = True
            for idx, weight in zip(palette[vertex], weights[vertex]):
                if not np.isfinite(weight) or weight < 0:
                    errors.append(f'{name} vertex {vertex} {at(pos)}: invalid weight {weight}')
                    valid = False
                elif weight > 0:
                    if not 0 <= idx < len(matrix_to_bone) or not 0 <= matrix_to_bone[idx] < len(bones):
                        errors.append(f'{name} vertex {vertex} {at(pos)}: invalid positive-weight palette/bone index {idx}')
                        valid = False
                    else:
                        skin[matrix_to_bone[idx]] += float(weight)
            if key not in welded:
                welded[key] = len(points)
                points.append(key)
                raw_y_min.append(pos[1])
                seam_weights.append({})
            dst = remap[vertex] = welded[key]
            raw_y_min[dst] = min(raw_y_min[dst], pos[1])
            if valid:
                references = seam_weights[dst]
                signature = tuple(sorted(skin.items()))
                if signature not in references:
                    for other, (ref_name, ref_vertex) in references.items():
                        ref_weights = dict(other)
                        if any(abs(skin.get(b, 0) - ref_weights.get(b, 0)) > WEIGHT_TOL
                               for b in skin.keys() | ref_weights.keys()):
                            errors.append(f'{name} vertex {vertex} {at(pos)}: weld seam weights differ from {ref_name} vertex {ref_vertex}')
                            break
                    # No need to retain a signature known to fail; repeated
                    # good values also need not be compared again.
                    else:
                        references[signature] = (name, vertex)
        faces.extend(map(tuple, remap[live]))

    if not faces:
        return errors + ['no live visible triangles']
    if not surface:
        # A prop is an intentional island: coarse LODs legitimately weld
        # collapse, so only the structural vertex and seam-weight checks
        # above apply.
        return errors
    points = np.asarray(points, dtype=np.float64) / WELD_SCALE
    face_xyz = points[np.asarray(faces)]
    cross = np.cross(face_xyz[:, 1] - face_xyz[:, 0], face_xyz[:, 2] - face_xyz[:, 0])
    degenerate = np.max(np.abs(cross), axis=1) < (0.5 / WELD_SCALE**2)
    seen_faces = set()
    clean_faces = []
    edges = defaultdict(list)
    for (a, b, c), flat in zip(faces, degenerate):
        key = tuple(sorted((a, b, c)))
        if flat:
            errors.append(f'degenerate live triangle at {at(points[[a, b, c]].mean(axis=0))}')
            continue
        if key in seen_faces:
            errors.append(f'duplicate face at {at(points[[a, b, c]].mean(axis=0))}')
            continue
        seen_faces.add(key)
        i = len(clean_faces)
        clean_faces.append((a, b, c))
        for u, v in ((a, b), (b, c), (c, a)):
            edges[min(u, v), max(u, v)].append(i)

    if not clean_faces:
        return errors + ['no usable surface faces']
    parents = list(range(len(clean_faces)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for (a, b), adjacent in edges.items():
        if len(adjacent) == 1 and min(raw_y_min[a], raw_y_min[b]) <= NECK_Y:
            errors.append(f'open edge outside neck at {at(points[a])} -> {at(points[b])}')
        elif len(adjacent) > 2:
            errors.append(f'non-manifold edge ({len(adjacent)} faces) at {at(points[a])} -> {at(points[b])}')
        for i in adjacent[1:]:
            parents[root(i)] = root(adjacent[0])

    islands = defaultdict(list)
    for i in range(len(clean_faces)):
        islands[root(i)].append(i)
    ordered = sorted(islands.values(), key=len, reverse=True)
    for island in ordered[1:]:
        loc = points[list(clean_faces[island[0]])].mean(axis=0)
        errors.append(f'disconnected surface island ({len(island)} faces) at {at(loc)}')

    for side, label in ((-1, 'x<0'), (1, 'x>0')):
        # An isolated shoe/leg fragment must not fill in the main surface's gap.
        gap = leg_coverage(points, np.asarray(clean_faces)[ordered[0]], side)
        if gap is not None:
            errors.append(f'leg {label} missing/cross-segment gap at y={gap[0]:.5f}..{gap[1]:.5f} m')
    return errors


def load_reader():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Z_FemaleGlamour'))
    import make_female_glamour
    return make_female_glamour


def check_model(buf, reader):
    bones, palette, shapes = reader.parse_bfres_all_lods(buf)
    visible = [s for s in shapes if 'shadow' not in s['name'].casefold()]
    props = [s for s in visible if s['name'].endswith(PROP_SUFFIX)]
    merged = [s for s in visible if not s['name'].endswith(PROP_SUFFIX)]
    count = max((len(s['lods']) for s in visible), default=0)
    if not count:
        yield None, ['no non-Shadow LODs']
    for li in range(count):
        parts = []
        errors = []
        for sh in merged:
            if li >= len(sh['lods']):
                continue
            try:
                p, _, _, tris, idx, w = reader.read_lod_geom(buf, sh, li)
                parts.append((sh['name'], p, tris, idx, w))
            except (ValueError, KeyError, IndexError, OverflowError, struct.error) as exc:
                errors.append(f"{sh['name']}: cannot read geometry: {exc}")
        errors += check_lod(parts, bones, palette)
        for sh in props:
            # The prop is an intentional island: it still must be alive,
            # finite and correctly skinned on every level.
            if li >= len(sh['lods']):
                continue
            try:
                p, _, _, tris, idx, w = reader.read_lod_geom(buf, sh, li)
            except (ValueError, KeyError, IndexError, OverflowError, struct.error) as exc:
                errors.append(f"{sh['name']}: cannot read geometry: {exc}")
                continue
            errors += (f"{sh['name']}: {e}" for e in
                       check_lod([(sh['name'], p, tris, idx, w)], bones, palette, surface=False))
        yield li, errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('romfs', type=Path, metavar='ROMFS')
    parser.add_argument('codes', nargs='+', metavar='CD')
    args = parser.parse_args(argv)
    if any(not re.fullmatch(r'[0-9]{3}[A-Za-z]?', code) for code in args.codes):
        parser.error('CD must be three digits with an optional variant suffix, e.g. 093 or 093y')
    try:
        reader = load_reader()
    except ImportError as exc:
        print(f'Cannot load the repository BFRES reader: {exc}', file=sys.stderr)
        return 1
    failures = 0
    for code in dict.fromkeys(args.codes):
        model = f'CD_{code}'
        path = args.romfs / 'Character' / 'CD' / code / f'{model}.bfres.zst'
        try:
            buf = reader.zstd.decompress(path.read_bytes())
            for lod, errors in check_model(buf, reader):
                label = f'{model} LOD{lod}' if lod is not None else model
                if errors:
                    failures += 1
                    for error in errors[:20]:
                        print(f'[FAIL] {label}: {error}', file=sys.stderr)
                    if len(errors) > 20:
                        print(f'[FAIL] {label}: {len(errors) - 20} more errors', file=sys.stderr)
                else:
                    print(f'[OK] {label}')
        except (OSError, ValueError, KeyError, IndexError, OverflowError, struct.error, reader.zstd.ZstdError) as exc:
            failures += 1
            print(f'[FAIL] {model}: {exc}', file=sys.stderr)
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
