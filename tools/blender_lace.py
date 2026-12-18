"""Five-LOD eyelet lace, in metres (Y up, +Z front). No Blender context required."""

from operator import index

import numpy as np


# Samples along each horizontal and vertical edge of one repeat, near to far.
_SAMPLES = ((10, 3), (8, 3), (6, 2), (4, 2), (2, 2))
_REPEATS = 5
_LENGTH, _HEIGHT = .18, .032


def lace(level):
    """Return an indexed UV-seamed triangular solid with five open eyelets."""
    level = index(level)
    if not 0 <= level < len(_SAMPLES):
        raise ValueError('lace level must be in 0..4')
    nx, ny = _SAMPLES[level]
    around = ([(i, 0) for i in range(nx)] + [(nx, j) for j in range(ny)]
              + [(i, ny) for i in range(nx, 0, -1)] + [(0, j) for j in range(ny, 0, -1)])
    front, cap, shared = [], [], {}

    def vertex(x, y, z):
        front.append((x, y, z))
        return len(front) - 1

    def band(outer, inner):
        for a, b, c, d in zip(outer, outer[1:] + outer[:1],
                              inner[1:] + inner[:1], inner):
            cap.extend(((a, b, c), (a, c, d)))

    # Each annular cell shares its end edges with its neighbours, not a stack
    # of touching rings. The outside edges form continuous scalloped hems.
    for cell in range(_REPEATS):
        outer, bead, inner = [], [], []
        cx = _LENGTH * ((cell + .5) / _REPEATS - .5)
        for i, j in around:
            key = (cell * nx + i, j)
            if key not in shared:
                crest = (1 - np.cos(2 * np.pi * i / nx)) * .5
                lo = -_HEIGHT / 2 + .005 * (1 - crest)
                hi = _HEIGHT / 2 - .002 * (1 - crest)
                shared[key] = vertex(_LENGTH * (key[0] / (_REPEATS * nx) - .5),
                                     lo + (hi - lo) * j / ny, .0006)
            o = shared[key]
            outer.append(o)

            # Map the rectangle perimeter onto a teardrop. The narrowing at
            # the top is part of the silhouette and survives without texture.
            dx, dy = i * 2 / nx - 1, j * 2 / ny - 1
            radius = np.hypot(dx, dy)
            ux, uy = dx / radius, dy / radius
            hx = cx + .0115 * ux * (1 - .23 * uy)
            hy = -.0004 + .0093 * uy
            inner.append(vertex(hx, hy, .00052))
            if level < 4:
                x, y, _ = front[o]
                bead.append(vertex(.8 * x + .2 * hx, .8 * y + .2 * hy, .00112))
        if bead:
            band(outer, bead)
            band(bead, inner)
        else:
            band(outer, inner)

    p = np.asarray(front)
    back = p * (1., 1., -1.)
    cap = np.asarray(cap, dtype=np.int32)
    ncap = np.zeros_like(p)
    tris = p[cap]
    cross = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    for corner in cap.T:
        np.add.at(ncap, corner, cross)
    ncap /= np.linalg.norm(ncap, axis=1)[:, None]

    # Mirror the raised binding, keeping the relief symmetric about Z=0.
    pos = p.tolist() + back.tolist()
    normals = ncap.tolist() + (ncap * (1., 1., -1.)).tolist()
    u = .02 + .96 * (p[:, 0] / _LENGTH + .5)
    v = .02 + .18 * (p[:, 1] / _HEIGHT + .5)
    uv = list(zip(u, v)) + list(zip(1 - u, v + .23))
    faces = cap.tolist() + (cap[:, ::-1] + len(p)).tolist()

    # Only cap boundary edges get walls: bridging internal cell edges would
    # put invisible faces through the mesh. Each wall has its own unwrapped
    # chart, split at the longitudinal seam and both lips of the cloth.
    edges = set()
    for a, b, c in cap:
        for s, t in ((a, b), (b, c), (c, a)):
            if (t, s) in edges:
                edges.remove((t, s))
            else:
                edges.add((s, t))
    following = dict(sorted(edges))
    chart = 0
    while following:
        start = next(iter(following))
        loop = [start]
        nxt = following.pop(start)
        while nxt != start:
            loop.append(nxt)
            nxt = following.pop(nxt)
        rim = p[loop]
        delta = np.roll(rim[:, :2], -1, axis=0) - rim[:, :2]
        length = np.linalg.norm(delta, axis=1)
        tangent = delta / length[:, None]
        tangent += np.roll(tangent, 1, axis=0)
        tangent /= np.linalg.norm(tangent, axis=1)[:, None]
        along = np.r_[0., np.cumsum(length)]
        along /= along[-1]
        base = len(pos)
        for k, lid in enumerate(loop + [start]):
            tx, ty = tangent[k % len(loop)]
            pos.extend((p[lid], back[lid]))
            normals.extend(((ty, -tx, 0.), (ty, -tx, 0.)))
            v0 = .49 + .08 * chart
            uv.extend(((.02 + .96 * along[k], v0 + .055),
                       (.02 + .96 * along[k], v0)))
            if k:
                a = base + 2 * (k - 1)
                faces.extend(((a, a + 1, a + 3), (a, a + 3, a + 2)))
        chart += 1
    return dict(p=np.asarray(pos, 'f4'), n=np.asarray(normals, 'f4'),
                uv=np.asarray(uv, 'f4'), f=np.asarray(faces, 'i4'))
