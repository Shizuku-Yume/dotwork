"""Solid, closed-toe shoe lasts in metres (+Y up, toe towards +Z)."""
import numpy as np


def _perimeter(grid):
    return np.concatenate((grid[:-1, 0], grid[-1, :-1],
                           grid[:0:-1, -1], grid[0, :0:-1]))


def last(level, *, toe="round", heel=.09):
    """Return p, n, uv and triangles for one last. heel is heel-seat height in metres."""
    if level not in range(5) or not np.isfinite(heel) or heel < 0:
        raise ValueError("level must be 0..4 and heel must be a nonnegative height")
    tip, setback, shape, roof = {
        "point": (.014, .019, 1.25, .011), "round": (.030, .015, 2., .015),
        "square": (.036, .006, 4., .018),
    }[toe]
    # Stations bounding the heel attachment exist at every LOD.
    back, seat, front, across = ((3, 6, 32, 20), (3, 5, 25, 16), (2, 4, 20, 12),
                                 (2, 3, 15, 8), (1, 2, 10, 8))[level]
    t = np.r_[np.linspace(0, .065, back, endpoint=False),
              np.linspace(.065, .19, seat, endpoint=False), np.linspace(.19, 1, front+1)]
    t, s = np.meshgrid(t, np.linspace(-1, 1, across+1), indexing="ij")
    width = np.interp(t, [0, .13, .38, .62, .75, .85, 1],
                      [.022, .031, .026, .039, .046, .044, tip])
    x = s * width
    z = -.12 + .24*t + .012*s**2*(1-t)**10 - setback*abs(s)**shape*t**9
    arch = np.clip((t-.20)/.48, 0, 1)
    floor = heel*(1-arch**2*(3-2*arch)) + .004*np.maximum((t-.88)/.12, 0)**2
    dome = np.interp(t, [0, .16, .38, .62, .82, 1], [.033, .047, .053, .032, .024, roof])
    sole = np.stack((x, floor, z), axis=-1)
    welt = np.stack((x*1.01, floor+.004, z*1.004), axis=-1)
    upper = np.stack((x*.98, floor+.008+dome*np.cos(s*np.pi/2),
                      z*.975), axis=-1)
    vertices, coords, faces = [], [], []

    def chart(points, uv):
        ids = np.arange(len(vertices), len(vertices)+points[..., 0].size)
        vertices.extend(points.reshape(-1, 3))
        coords.extend(uv.reshape(-1, 2))
        return ids.reshape(points.shape[:-1])

    def quads(a, b, c, d):
        faces.extend(np.stack((a,b,c), axis=-1).reshape(-1, 3))
        faces.extend(np.stack((a,c,d), axis=-1).reshape(-1, 3))

    def band(rings, v):
        # Duplicate the first column to keep the unwrap seam off the visible face.
        rings = np.concatenate((rings, rings[:, :1]), axis=1)
        length = np.r_[0, np.linalg.norm(np.diff(rings[-1], axis=0), axis=1).cumsum()]
        u, v = np.meshgrid(.01+.98*length/length[-1], v)
        ids = chart(rings, np.stack((u, v), axis=-1))
        quads(ids[:-1, :-1], ids[:-1, 1:], ids[1:, 1:], ids[1:, :-1])

    mount = np.s_[back:back+seat+1, across//4:3*across//4+1]
    for surf, offset in ((upper, .21), (sole, .60)):
        ids = chart(surf, np.stack((offset+3*surf[..., 0], .63+3*surf[..., 2]), axis=-1))
        a, b, c, d = ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]
        if surf is upper:
            quads(a, b, c, d)
        else:
            keep = np.ones(a.shape, dtype=bool)
            if heel > 0:
                keep[back:back+seat, across//4:3*across//4] = False
            quads(d[keep], c[keep], b[keep], a[keep])
    band(np.array([_perimeter(g) for g in (sole, welt, upper)]), [.14, .16, .24])

    if heel > 0:
        rim = _perimeter(sole[mount])
        sx = _perimeter(s[mount]) * 2
        sz = (_perimeter(t[mount])-.1275)/.0625
        # A swept, waisted heel with a rounded rectangular lift, not a separate peg.
        lift = rim.copy()
        lift[:, 0] = .009*sx*np.sqrt(1-.29*sz**2)
        lift[:, 1] = 0
        lift[:, 2] = -.094+.009*sz*np.sqrt(1-.31*sx**2)
        rings = []
        for height, flare in ((0, 0), (.16, -.09), (.6, .23), (1, 1)):
            ring = lift + flare*(rim-lift)
            ring[:, 1] = height*heel
            rings.append(ring)
        rings[-1] = rim  # identical positions on both sides of the attachment seam
        band(np.asarray(rings), [.01, .029, .082, .13])
        base = chart(lift, np.stack((.86+5*lift[:, 0], .60+5*(lift[:, 2]+.094)), axis=-1))
        center = chart(lift.mean(0), np.array([.86, .60]))
        faces.extend((int(center), j, i) for i, j in zip(base, np.roll(base, -1)))

    # Omit unused grid interiors at the mount. Smooth across UV splits by position.
    used, f = np.unique(np.asarray(faces).ravel(), return_inverse=True)
    f = f.reshape(-1, 3).astype(np.int32)
    p, uv = np.asarray(vertices)[used].astype('f4'), np.asarray(coords)[used].astype('f4')
    welded, groups = np.unique(p, axis=0, return_inverse=True)
    n = np.zeros_like(welded, dtype=float)
    a, b, c = p[f].transpose(1, 0, 2)
    area = np.cross(b-a, c-a)
    for corners in groups[f].T:
        np.add.at(n, corners, area)
    n /= np.linalg.norm(n, axis=1)[:, None]
    return dict(p=p, n=n[groups].astype('f4'), uv=uv, f=f)
