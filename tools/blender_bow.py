"""Pleated bow and loose ribbon in metres, Y up, +Z front. No scene state."""
from operator import index

import numpy as np


# Wing and tail longitudinal/transverse sections; knot sides and height sections.
_LOD = ((14, 5, 8, 4, 10, 4), (11, 4, 7, 4, 8, 3), (8, 4, 5, 3, 8, 3),
        (6, 4, 4, 2, 6, 2), (4, 2, 2, 2, 4, 2))


def _counts(level):
    level = index(level)
    if not 0 <= level <= 4:
        raise ValueError('level must be 0..4')
    return _LOD[level]


class _Mesh:
    def __init__(self, lanes):
        self.lanes = lanes
        self.p, self.n, self.uv, self.f = [], [], [], []
        self.offset = 0

    def island(self, p, uv, f, lane, tile, ring_size=0):
        p = p.reshape(-1, 3)
        face_n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
        normals = np.zeros_like(p)
        for corner in f.T:
            np.add.at(normals, corner, face_n)
        if ring_size:
            rings = normals.reshape(-1, ring_size, 3)
            rings[:, 0] += rings[:, -1]
            rings[:, -1] = rings[:, 0]
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        self.p.append(p)
        self.n.append(normals)
        # One lane per fabric piece. Broad surfaces and cut edges do not share UVs.
        packed = ((uv * .96 + .02 + [tile % 2, tile // 2]) / [2, 3] + [lane, 0])
        self.uv.append(packed / [self.lanes, 1])
        self.f.append(self.offset + f)
        self.offset += len(p)

    def grid(self, p, lane, tile, reverse=False, wrap=False):
        rows, cols = p.shape[:2]
        i, j = np.indices((rows - 1, cols - 1)).reshape(2, -1)
        a = i * cols + j
        f = np.vstack((np.stack((a, a + cols, a + cols + 1), axis=1),
                       np.stack((a, a + cols + 1, a + 1), axis=1)))
        uv = np.indices((rows, cols)).reshape(2, -1).T / [rows - 1, cols - 1]
        self.island(p, uv, f[:, ::-1] if reverse else f, lane, tile, cols if wrap else 0)

    def finish(self):
        return {k: np.concatenate(getattr(self, k)).astype('i4' if k == 'f' else 'f4')
                for k in ('p', 'n', 'uv', 'f')}


def _wing(u, v, side):
    # Go out along the front of a loop and come back behind its rolled lip.
    a = np.pi * u
    span = np.sin(a)
    fold = (.0028 + .0018 * span) * np.cos(1.45 * np.pi * v + .55 * u)
    return np.stack((side * (.003 + (.070 + .32 * fold) * span),
                     .008 * span + (.006 + .023 * span) * v,
                     (.0075 + .005 * span + fold) * np.cos(a)), axis=-1)


def _tail(u, v, side):
    # A loose, twisting strip; the two corners extend beyond its cut centre.
    twist = .8 * np.sin(1.55 * np.pi * u) - .26
    half = .005 + .006 * u
    return np.stack((side * (.036*u + .009*np.sin(1.5*np.pi*u) + half*v*np.cos(twist)),
                     -.069*u - .006*u**4*v**2 + .04*half*v,
                     -.003 - .004*u + .011*np.sin(1.55*np.pi*u)
                     + half*v*np.sin(twist) + .0016*(1-v*v)), axis=-1)


def _cloth(mesh, surface, side, rows, cols, lane):
    u, v = np.meshgrid(np.linspace(0, 1, rows + 1), np.linspace(-1, 1, cols + 1),
                       indexing='ij')
    p = surface(u, v, side)
    du, dv = np.gradient(p, axis=(0, 1))
    normal = np.cross(du, dv)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    front, back = p + .00055 * normal, p - .00055 * normal
    mesh.grid(front, lane, 0)
    mesh.grid(back, lane, 1, reverse=True)
    # Follow the front face boundary in winding order. Close both long hems
    # and both exposed cut ends with ruled faces, not coincident backfaces.
    edges = ((slice(None), 0), (-1, slice(None)), (slice(None, None, -1), -1),
             (0, slice(None, None, -1)))
    for tile, edge in enumerate(edges, 2):
        mesh.grid(np.stack((back[edge], front[edge]), axis=1), lane, tile)


def _knot(mesh, sides, rows):
    t, a = np.meshgrid(np.linspace(-1, 1, rows + 1),
                       np.arange(sides + 1) * (2 * np.pi / sides), indexing='ij')
    radius = 1 + .18*t*t + .065*np.cos(2*a + 2*t)
    p = np.stack((.010*radius*np.cos(a), .011*t + .0014*np.cos(a),
                  .014*radius*np.sin(a)), axis=-1)
    p[:, -1] = p[:, 0]
    mesh.grid(p, 4, 0, wrap=True)
    for cap, ring in enumerate((p[0, :-1], p[-1, :-1]), 1):
        points = np.vstack((ring, ring.mean(axis=0)))
        j = np.arange(sides)
        f = np.stack((j, (j+1) % sides, np.full(sides, sides)), axis=1)
        mesh.island(points, points[:, (0, 2)] / [.03, .04] + .5,
                    f if cap == 1 else f[:, ::-1], 4, cap)


def bow(level):
    """Two folded loops and two swallow-cut tails held by a centre wrap."""
    wr, wc, tr, tc, sides, rows = _counts(level)
    mesh = _Mesh(5)
    for i, side in enumerate((-1, 1)):
        _cloth(mesh, _wing, side, wr, wc, i)
        _cloth(mesh, _tail, side, tr, tc, i + 2)
    _knot(mesh, sides, rows)
    return mesh.finish()


def ribbon(level):
    """Standalone curved ribbon; root centred at x=0, hanging towards -Y."""
    _, _, tr, tc, _, _ = _counts(level)
    mesh = _Mesh(1)
    _cloth(mesh, _tail, 1, tr, tc, 0)
    return mesh.finish()
