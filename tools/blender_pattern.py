"""Independent front/back overskirt panels for Blender background Python.

Game-space metres, +Y up and +Z front. No scene objects, textures or weights.
"""
import math
import numpy as np


# (samples around garment, rows, hard vertex cap, hard triangle cap).
_LEVELS = ((192, 16, 9000, 13000), (160, 14, 6500, 9600),
           (128, 11, 4500, 6100), (80, 9, 2300, 3000), (48, 6, 900, 1200))
_WAIST, _HIP, _HEM = 1.01, .865, .72
_STYLES = ('accordion', 'pleated', 'ruffle')


def _section(triangles, height):
    """Intersect body triangles and group connected pieces of the section."""
    a = triangles
    b = np.roll(a, -1, axis=1)
    cross = (a[..., 1] < height) != (b[..., 1] < height)
    start, end = a[cross], b[cross]
    t = (height - start[:, 1]) / (end[:, 1] - start[:, 1])
    xz = (start + t[:, None] * (end - start))[:, (0, 2)]
    points, endpoint = np.unique(xz.round(6), axis=0, return_inverse=True)
    # Body UV splits often duplicate coincident points, so join in space.
    parent = list(range(len(points)))

    def root(i):
        while parent[i] != i:
            i = parent[i]
        return i

    for v, w in endpoint.reshape(-1, 2):
        parent[root(v)] = root(w)
    pieces = {}
    for i, point in enumerate(points):
        pieces.setdefault(root(i), []).append(point)
    return [np.asarray(piece) for piece in pieces.values() if len(piece) >= 3]


def _torso(pieces, height):
    if not pieces:
        raise ValueError(f'Body has no fitting section at Y={height:.3f}')
    # Below the crotch the two thighs are disconnected. Selecting only the
    # larger cross-section shifts the entire skirt over one leg.
    if height < .87 and len(pieces) > 1:
        legs = [p for p in pieces if abs(p[:,0].mean()) < .195]
        if len(legs) > 1:
            return np.concatenate(legs)
    # Removing the arm triangles also separates the front and back arcs
    # above the armpits. Both cross the spine; neither is a full outline.
    if height > 1.20 and len(pieces) > 1:
        trunk = [p for p in pieces if p[:,0].min() < 0 < p[:,0].max()]
        if len(trunk) > 1:
            return np.concatenate(trunk)
    # At waist/hip height the torso is the broad contour, not a hand or arm.
    return max(pieces, key=lambda p: np.prod(np.ptp(p, axis=0)))


def _outline(points, center, directions, slopes):
    # Clip each radial ray against the section's sampled convex support planes.
    # Concavities (including the gap between the legs) never pull the cloth in.
    supports = np.max((points - center) @ directions.T, axis=0)
    return np.divide(supports[None, :], slopes, out=np.full_like(slopes, np.inf),
                     where=slopes > 1e-9).min(axis=1)


def _profiles(triangles, theta, rows, style):
    directions = np.column_stack((np.sin(theta), np.cos(theta)))
    slopes = directions @ directions.T
    waist = _torso(_section(triangles, _WAIST), _WAIST)
    hip = _torso(_section(triangles, _HIP), _HIP)
    center = (waist.min(axis=0) + waist.max(axis=0)) / 2
    hip_radius = _outline(hip, center, directions, slopes)
    lo, hi = hip.min(axis=0), hip.max(axis=0)

    # The eight folds stay in the same places on all five LODs.
    phase = np.mod((theta + math.pi/2) / math.tau * 8 + .125, 1)
    crest = .5 if style == 'accordion' else .27
    fold = np.minimum(phase / crest, (1 - phase) / (1 - crest))
    if style == 'ruffle':
        fold = .5 + .5 * np.cos(phase * math.tau)
    amplitude = .033 if style == 'ruffle' else .022
    # Two extra rows at the waist/hem make an actual turned band, not a texture.
    t_rows = np.r_[0., .028, np.linspace(.13, .87, rows-4), .972, 1.]
    seam = np.exp(-((np.cos(theta) / .034) ** 2))
    for i, t in enumerate(t_rows):
        y = _WAIST + (_HEM - _WAIST) * t
        pieces = _section(triangles, y)
        if y >= _HIP:
            base = _outline(_torso(pieces, y), center, directions, slopes)
        else:
            # Keep both legs where present; ignore disconnected sections away
            # from the hip footprint, e.g. a hand hanging beside the skirt.
            legs = [part for part in pieces
                    if np.all((lo <= part.mean(axis=0)) & (part.mean(axis=0) <= hi))]
            base = np.maximum(hip_radius, _outline(
                np.concatenate([hip, *legs]), center, directions, slopes))

        flare = max(0., (t - .32) / .68)
        radius = base + .009 + .068 * flare**1.25 + amplitude * t**1.4 * fold
        if style == 'ruffle':
            y = y + .008 * t**3 * np.cos(phase * math.tau)
        # Near LODs carry alternating raised stitches along the sewn side welts.
        stitches = .0011 if rows >= 11 and i % 2 else 0.
        rolled = .0020 * np.exp(-((t - .972) / .043)**2)
        rolled += .0015 * np.exp(-((t - .028) / .052)**2)
        yield center, directions, radius, y, radius + .0018 + rolled + seam * (.0012 + stitches)


def _quad(bm, uv_layer, vertices, coords):
    face = bm.faces.new(vertices)
    face.smooth = True
    for loop, uv in zip(face.loops, coords):
        loop[uv_layer].uv = uv


def _panel(bm, uv_layer, profiles, start, count, panel):
    # Build two separate fabric pieces; the coincident side edges are sewn
    # after construction. UVs remain separate at those seams.
    inner, outer = [], []
    for center, dirs, radius, y, outside in profiles:
        section = (np.arange(start, start + count + 1) % len(dirs))
        heights = np.broadcast_to(y, len(dirs))[section]
        for grid, r in ((inner, radius), (outer, outside)):
            xz = center + r[section, None] * dirs[section]
            grid.append([bm.verts.new((x, h, z)) for (x, z), h in zip(xz, heights)])
    rows = len(profiles)
    u = np.linspace(.02 + panel*.5, .48 + panel*.5, count+1)
    for grid, span, reverse in ((outer, (.07, .47), False),
                                (inner, (.53, .93), True)):
        v = np.linspace(*span, rows)
        for i in range(rows-1):
            for j in range(count):
                corners = [grid[i][j], grid[i+1][j], grid[i+1][j+1], grid[i][j+1]]
                coords = [(u[j], v[i]), (u[j], v[i+1]),
                          (u[j+1], v[i+1]), (u[j+1], v[i])]
                _quad(bm, uv_layer, corners[::-1] if reverse else corners,
                      coords[::-1] if reverse else coords)
    for i, (v1, v2) in ((0, (.02, .045)), (rows-1, (.955, .98))):
        for j in range(count):
            corners = [inner[i][j], outer[i][j], outer[i][j+1], inner[i][j+1]]
            coords = [(u[j], v1), (u[j], v2), (u[j+1], v2), (u[j+1], v1)]
            _quad(bm, uv_layer, corners, coords)


def _arrays(bm, uv_layer):
    # Export per-vertex UV: split islands, preserving the welded geometry and
    # shared normal at each side seam. Positions on the lining are distinct.
    bm.verts.index_update()
    lookup, p, n, uv, f = {}, [], [], [], []
    for face in bm.faces:
        tri = []
        for loop in face.loops:
            vertex, tex = loop.vert, tuple(loop[uv_layer].uv)
            key = (vertex.index, tex)
            if key not in lookup:
                lookup[key] = len(p)
                p.append(tuple(vertex.co))
                n.append(tuple(vertex.normal.normalized()))
                uv.append(tex)
            tri.append(lookup[key])
        f.append(tri)
    return dict(p=np.asarray(p, 'f'), n=np.asarray(n, 'f'),
                uv=np.asarray(uv, 'f'), f=np.asarray(f, 'i'))


def skirt(body, level, *, style='accordion'):
    """Return p/n/uv/f arrays for an unskinned, lined short overskirt.

    `body` accepts the ac_mesh dictionary; only positions and triangles are read.
    Styles are accordion, pleated (asymmetric knife folds), and ruffle.
    Fits the supplied rest geometry at standard heights; no drape simulation.
    """
    if level not in range(len(_LEVELS)) or style not in _STYLES:
        raise ValueError('Expected LOD 0..4 and accordion, pleated or ruffle')
    sides, rows, max_p, max_f = _LEVELS[level]
    p = np.asarray(body['p'], dtype=float)
    f = np.asarray(body['f'])
    if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()
            or f.ndim != 2 or f.shape[1] != 3 or not len(f)
            or not np.issubdtype(f.dtype, np.integer)
            or f.min() < 0 or f.max() >= len(p)):
        raise ValueError('Expected finite body positions and indexed triangles')
    theta = np.linspace(-math.pi/2, 3*math.pi/2, sides, endpoint=False)
    profiles = list(_profiles(p[f], theta, rows, style))
    import bpy  # registers the bundled bmesh module
    import bmesh
    bm = bmesh.new()
    try:
        uv_layer = bm.loops.layers.uv.new('Pattern')
        for panel in range(2):
            _panel(bm, uv_layer, profiles, panel*sides//2, sides//2, panel)
        bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-7)
        bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
        bmesh.ops.triangulate(bm, faces=list(bm.faces))
        bm.normal_update()
        result = _arrays(bm, uv_layer)
    finally:
        bm.free()
    if len(result['p']) > max_p or len(result['f']) > max_f:
        raise ValueError('Skirt LOD budget exceeded after UV seam splitting')
    return result
