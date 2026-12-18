"""One solid feather or curled petal in metres. Root pivot (0,0,0); Y up, +Z front."""
from operator import index

import numpy as np


def plume(level, *, petal=False):
    """Return an independent triangular mesh, with separate UV islands on both rims."""
    level = index(level)
    if not 0 <= level <= 4:
        raise ValueError("level must be 0..4")
    spans = (17, 13, 10, 7, 5)[level]
    # Keep a central sample even in silhouette LODs: it carries the shaft/cup.
    across = ([-1, -.55, -.13, 0, .13, .55, 1] if level < 3
              else [-1, -.22, 0, .22, 1])
    if petal:
        # Sample the outside of the roll as well as the lip that returns inward.
        across = [-1, -.9, -.45, 0, .45, .9, 1] if level < 3 else [-1, -.9, 0, .9, 1]
    t, v = np.meshgrid(np.arange(1, spans) / spans, across, indexing="ij")
    arc = np.sin(np.pi * t)
    if petal:
        # Broad distal spoon, narrower throat. The outer margins turn toward
        # the front and roll inward rather than lying in the plane of the blade.
        width = .0284 * arc**.65 * (.55 + .8*t)
        x = width * v * (1 - .22*v**6)
        mid = .011*np.sin(1.45*np.pi*t) + .012*arc*v**4
        thick = .00125 * arc**.5 * (1 - .56*v*v)
        tip_z = .011*np.sin(1.45*np.pi)
    else:
        # Narrow quill and swept unequal vanes meet on a raised, tapering rachis.
        width = .0225 * arc**1.25
        x = width * v * (1 + .13*v) + .004*t*t
        mid = .009*t*t + arc*(.0045*(1 - np.abs(v)) + .0014*v)
        thick = arc**.5 * (.00050 + .00175*np.exp(-(v/.13)**2)*(1 - .65*t))
        tip_z = .009
    y = .12*t
    front = np.stack((x, y, mid + thick), axis=-1)
    back = np.stack((x, y, mid - thick), axis=-1)
    tip = [.0 if petal else .004, .12, tip_z]

    positions, normals, texcoords, faces = [], [], [], []
    offset = 0
    # Across then up gives outward winding on the +Z face. Walk around the
    # section in that direction, closing the actual thickness at each side.
    for island, rows in enumerate((front, np.stack((front[:, -1], back[:, -1]), axis=1),
                                   back[:, ::-1], np.stack((back[:, 0], front[:, 0]), axis=1))):
        m, k = rows.shape[:2]
        p = np.vstack(([0., 0., 0.], rows.reshape(-1, 3), tip))
        ids = np.arange(1, 1 + m*k).reshape(m, k)
        j = np.arange(k-1)
        a, b = ids[:-1, :-1].ravel(), ids[1:, :-1].ravel()
        f = np.vstack((np.column_stack((np.zeros_like(j), ids[0, j+1], ids[0, j])),
                       np.column_stack((a, a+1, b+1)), np.column_stack((a, b+1, b)),
                       np.column_stack((ids[-1, j], ids[-1, j+1], np.full_like(j, len(p)-1)))))
        fn = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
        n = np.zeros_like(p)
        for corner in f.T:
            np.add.at(n, corner, fn)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        u = (np.array(across) + 1)/2 if k > 2 else [0., 1.]
        uv = np.column_stack((np.r_[.5, np.tile(u, m), .5], p[:, 1]/.12))
        positions.append(p)
        normals.append(n)
        texcoords.append((uv*.96 + .02 + [island % 2, island // 2])*.5)
        faces.append(f + offset)
        offset += len(p)
    return {key: np.concatenate(values).astype(dtype) for key, values, dtype in
            (("p", positions, "f4"), ("n", normals, "f4"),
             ("uv", texcoords, "f4"), ("f", faces, "i4"))}
