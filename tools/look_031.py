"""031: a half-tucked ivory silk shirt and charcoal pencil skirt, in metres."""
import numpy as np

from atelier import shell

# Front half columns, back columns, torso rows, yoke columns/rows,
# sleeve circumference, collar columns, skirt circumference/rows, button sides.
_CUT = ((19, 39, 18, 11, 5, 34, 25, 60, 14, 14),
        (16, 33, 15, 9, 5, 28, 23, 50, 12, 12),
        (13, 27, 12, 7, 4, 22, 19, 40, 10, 10),
        (8, 17, 8, 5, 3, 16, 13, 28, 7, 8),
        (4, 7, 6, 3, 3, 10, 9, 20, 5, 5))
_SILK, _SKIRT, _BUTTON = ('silk', 'F3EBDD'), ('suede', '36353A'), ('satin', 'D6C9B8')
_WAIST, _HEM = 1.077, .770
# Extra ease over the target/form reference. The hip is wider than the stable
# near-straight hem, not a flared skirt with folds.
_SKIRT_LEVELS = np.array((.765, .780, .890, .950, 1.011, 1.044, 1.064, _WAIST))
_SKIRT_EASE = np.array((.017, .017, .030, .031, .020, .016, .014, .014))
_FIT_HEIGHTS = np.array((.750, .770, .790, .860, .910, .950, 1.000, 1.030, 1.055,
                         1.080, 1.100, 1.150, 1.200, 1.225))
_SHOULDER = np.array(((1.250, .138, -.086, .133), (1.300, .150, -.092, .086),
                      (1.357, .160, -.077, .047)))


def _sections(body):
    """Capture front/rear and interior side clearance at the fitting heights."""
    p, f = np.asarray(body['p'], float), np.asarray(body['f'])
    if (p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all()
            or f.ndim != 2 or f.shape[1] != 3 or not len(f)
            or f.dtype.kind not in 'iu' or f.min() < 0 or f.max() >= len(p)):
        raise ValueError('031 needs a finite complete bind-pose surface')
    a = p[f].reshape(-1, 3)
    b = p[f[:, [1, 2, 0]]].reshape(-1, 3)
    sections = []
    for y in _FIT_HEIGHTS:
        cross = (a[:, 1] < y) != (b[:, 1] < y)
        aa, bb = a[cross], b[cross]
        q = aa + ((y-aa[:, 1])/(bb[:, 1]-aa[:, 1]))[:, None] * (bb-aa)
        # Exclude disconnected accessories, fingers and joint marker points.
        side_cut = .150 if y >= 1.150 else .207
        q = q[(np.abs(q[:, 0]) < side_cut) & (np.abs(q[:, 2]) < .200)]
        if len(q) < 6 or q[:, 0].min() >= 0 or q[:, 0].max() <= 0:
            raise ValueError(f'031 needs a complete fitting section at Y={y:.3f}')
        sections.append((np.max(np.abs(q[:, 0])), q[:, 2].min(), q[:, 2].max()))
    return np.vstack((np.column_stack((_FIT_HEIGHTS, sections)), _SHOULDER))


def _profile(sections, y):
    rx, rear, front = (np.interp(y, sections[:, 0], axis) for axis in sections[:, 1:].T)
    return rx, (front+rear)*.5, (front-rear)*.5


def _skirt_ease(y):
    return np.interp(y, _SKIRT_LEVELS, _SKIRT_EASE)


def _arc(sections, y, angle, ease):
    rx, cz, rz = _profile(sections, y)
    # Slightly square the arc rather than letting the pattern collapse across
    # the diagonal of a hip or the convex envelope spanning two leg sections.
    s, c = np.sin(angle), np.cos(angle)
    x = (rx+ease)*np.sign(s)*np.abs(s)**.85
    z = cz+(rz+ease)*np.sign(c)*np.abs(c)**.85
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def _wrap(grid, thickness):
    """A lined open-ended tube, with a UV-only split and separate hem charts."""
    rows, cols = grid.shape[:2]
    radial = grid - grid.mean(axis=1, keepdims=True)
    radial /= np.linalg.norm(radial, axis=2, keepdims=True)
    p = np.concatenate((grid+.5*thickness*radial, grid-.5*thickness*radial))
    idx = np.arange(rows*cols).reshape(rows, cols)
    a, b = idx[:-1], np.roll(idx[:-1], -1, axis=1)
    c, d = b+cols, a+cols
    f = np.stack((a, b, c, a, c, d), axis=-1).reshape(-1, 3)
    p = p.reshape(-1, 3)
    normal = np.cross(p[f[:, 1]]-p[f[:, 0]], p[f[:, 2]]-p[f[:, 0]])
    reverse = np.einsum('ij,ij->', normal, radial.reshape(-1, 3)[f[:, 0]]) < 0
    if reverse:
        f = f[:, ::-1]
    count = rows*cols
    faces = [f, f[:, ::-1]+count]
    for i, ring in enumerate((idx[0], idx[-1])):
        side = np.roll(ring, -1)
        forward = not (i ^ reverse)
        wall = np.column_stack((side, ring, ring+count, side, ring+count, side+count)).reshape(-1, 3)
        faces.append(wall if forward else wall[:, ::-1])

    # Accumulate shared normals before UV splitting so the sewn seam is smooth.
    tri = np.vstack(faces)
    cross = np.cross(p[tri[:, 1]]-p[tri[:, 0]], p[tri[:, 2]]-p[tri[:, 0]])
    n = np.zeros_like(p)
    for k in range(3):
        a, b = p[tri[:, (k+1) % 3]]-p[tri[:, k]], p[tri[:, (k+2) % 3]]-p[tri[:, k]]
        np.add.at(n, tri[:, k], cross / np.linalg.norm(cross, axis=1)[:, None]
                  * np.arctan2(np.linalg.norm(cross, axis=1), (a*b).sum(axis=1))[:, None])
    n /= np.linalg.norm(n, axis=1)[:, None]

    pp, nn, uv, ff, keys = [], [], [], [], {}
    charts = ((.075, .465), (.535, .925), (.025, .050), (.950, .975))
    for chart, (part, (lo, hi)) in enumerate(zip(faces, charts)):
        u = part % cols
        u = np.where((u == 0) & (u == cols-1).any(axis=1)[:, None], cols, u)
        v = ((part % count)//cols)/(rows-1) if chart < 2 else (part >= count).astype(float)
        for triangle, us, vs in zip(part, u, v):
            row = []
            for j, x, y in zip(triangle, us, vs):
                key = (int(j), int(x), chart)
                if key not in keys:
                    keys[key] = len(pp)
                    pp.append(p[j])
                    nn.append(n[j])
                    uv.append((.025 + .95*x/cols, lo + (hi-lo)*y))
                row.append(keys[key])
            ff.append(row)
    return dict(p=np.asarray(pp, 'f'), n=np.asarray(nn, 'f'),
                uv=np.asarray(uv, 'f'), f=np.asarray(ff, 'i'))


def _spread(field, widths, fn):
    pad = np.pad(field, [(w, w) for w in widths], mode='edge')
    n = field.shape
    from itertools import product
    slices = [pad[tuple(slice(o, o+m) for o, m in zip(off, n))]
              for off in product(*[range(2*w+1) for w in widths])]
    return fn(np.stack(slices), axis=0)


def _arm_clear(grid, clearance=.064):
    # A small sewing allowance around the A-pose arm at the shoulder. Work
    # in the sleeve frame so correction never pushes a seam along the arm.
    x, y, z = np.moveaxis(grid, -1, 0)
    scale = np.hypot(1., .93)
    station = (abs(x)+.93*(1.45-y))/scale**2
    ry, rz = (y-1.45+.93*abs(x))/scale, z+.019
    radii = np.hypot(ry, rz)
    ramp = np.clip((station-.119)/.025, 0, 1)
    # Above the arm axis is shoulder, not underarm: a full tube radius there
    # tents the cloth; keep only skin clearance at the crown.
    crown = np.clip(ry/.045, 0., 1.)
    minimum = ramp*np.maximum(clearance*(1.-.55*crown), .0555)
    d = np.maximum(minimum-radii, 0)
    # Lift the deficit over a broad window (edge direction wide, into the
    # panel a little): the shoulder bows smoothly over the arm instead of
    # forming a horn where the tube is first pierced.
    widths = (max(1, grid.shape[-3]//10), max(3, grid.shape[-2]//4)) if grid.ndim == 3 else (max(3, grid.shape[-2]//4),)
    lift = np.maximum(d, _spread(_spread(d, widths, np.max), widths, np.mean))*ramp
    return grid + np.stack((np.sign(x)*.93*ry/scale, ry/scale, rz), axis=-1) \
        * (lift/np.maximum(radii, 1e-9))[..., None]


def _front(sections, sign, cols, rows):
    # Nose of the tucked wing is behind the waistband, never a patch over it.
    # The opposite wing ends lower as the folds fan diagonally out of placket.
    u = np.linspace(0., 1., cols)[None, :]
    t = np.linspace(0., 1., rows)[:, None]
    a = sign*(np.pi/2*u - .030*(1-u))
    top = 1.347 - .069*np.maximum(0., 1-(u/.26)**1.2) - .012*u
    hem = (1.048 + .010*u) if sign < 0 else (1.028-.115*np.sin(.66*np.pi*u)**1.18)
    y = top*(1-t)+hem*t
    a = a - sign*.70*u**5*np.exp(-((y-1.272)/.051)**2)
    ease = .032 + .009*np.sin(3*np.pi*u+t*2)**2 * t
    if sign < 0:
        # Upper blouse releases above band; lower tongue is inside band.
        gather = np.clip((y-_WAIST)/.070, 0, 1)
        ease = (_skirt_ease(y)-.008)*(1-gather) + ease*gather
    else:
        ease = np.maximum(ease, _skirt_ease(y) + .017 + .008*np.sin(2.2*np.pi*u+1.2*t)**2)
    points = _arc(sections, y, a, ease)
    # A sewn placket ridge; the two cloth edges are not coplanar.
    points[..., 2] += (1.0 if sign < 0 else -.30)*.005*np.exp(-(u/.14)**2)
    return _arm_clear(points)


def _back(sections, cols, rows):
    u = np.linspace(-1., 1., cols)[None, :]
    t = np.interp(np.linspace(0., 1., rows), [0, .4, 1], [0, .21, 1])[:, None]
    top = 1.354 - .028*np.maximum(0., 1-(abs(u)/.26)**1.2) - .019*abs(u)
    # Raised inverted V at centre back, with neither point on the centre
    # plane; the skirt waistband is visible through the actual cut.
    point = .961 + .024*u + .017*u*u
    notch = .125*np.maximum(0., 1-abs(u)/.40)
    hem = point+notch
    hem += np.maximum(0., -u)**5*(1.058-(.961-.024+.017))
    hem += np.maximum(0., u)**5*((1.028-.115*np.sin(.66*np.pi)**1.18)-(.961+.024+.017))
    y = top*(1-t)+hem*t
    a = np.pi + np.pi/2*u - .70*u**5*np.exp(-((y-1.272)/.051)**2)
    ease = np.maximum(.029 + .014*t*np.sin(2.1*np.pi*u+.6*t)**2, _skirt_ease(y)+.015)
    gather = np.clip((y-_WAIST)/.070, 0, 1)
    join = np.maximum(-u, 0.)**5*(1-gather)
    ease = ease*(1-join)+(_skirt_ease(y)-.008)*join
    points = _arc(sections, y, a, ease)
    # Raise the back neckline to the collar stand: an unmet collar read as a
    # bar floating over the back opening.
    neck = np.exp(-(u/.38)**2)[0]
    points[0, :, 1] += .032*neck
    points[0, :, 2] = points[0, :, 2]*(1-neck) - .078*neck
    # Traverse from wearer's right (positive X) through back to left.
    return _arm_clear(points, .079)


def _edge(row, new_x):
    order = np.argsort(row[:, 0])
    xyz = row[order]
    return np.column_stack((new_x, np.interp(new_x, xyz[:, 0], xyz[:, 1]),
                            np.interp(new_x, xyz[:, 0], xyz[:, 2])))


def _yoke(front, back, sign, cols, rows):
    # A bridge from front shoulder to rear shoulder leaves a genuine neck
    # opening. At the arm its outer edge sits under the sleeve crown.
    x = sign*np.linspace(.072, min(np.max(sign*front[:, 0]), np.max(sign*back[:, 0])), cols)
    fore, aft = _edge(front, x), _edge(back, x)
    t = np.linspace(0, 1, rows)[:, None, None]
    grid = fore*(1-t)+aft*t
    grid[..., 1] += .026*np.sin(np.pi*t[..., 0])**.62
    # Pin the neck-side columns to the collar stand: the bridge's inner edge
    # sags to the band instead of arching over it.
    zl = grid[:, 0, 2]
    y_line = np.interp(zl, [zl[-1], -.028, zl[0]],
                       [grid[-1, 0, 1], 1.353, grid[0, 0, 1]])
    w = np.exp(-((np.abs(grid[..., 0])-.072)/.045)**2)
    grid[..., 1] = grid[..., 1]*(1-w) + y_line[:, None]*w
    return _arm_clear(grid)


def _collar(cols):
    # Stand stays nearly vertical, then a turned edge falls outwards; collar
    # points open toward front, following the shirt neckline rather than
    # spanning it with an opaque bib.
    s = np.linspace(0, 1, cols)
    a = np.linspace(.64, 2*np.pi-.64, cols)
    tip = np.abs(2*s-1)**6
    x = np.sin(a)*(np.array([.069, .072, .094])[:, None]+.016*tip)
    z = -.004+np.cos(a)*(np.array([.072, .071, .104])[:, None]+.027*tip)
    # The outer fold crosses the shoulder ridge; lift its side quarters
    # without lifting the tips or detaching the stand from the yoke.
    y = np.stack((1.351-.021*tip, 1.386-.007*tip,
                  1.369-.038*tip+.008*np.sin(a)**4))
    return np.stack((x, y, z), axis=-1)


def _side_seam(front, back, yoke, sign, a):
    # Sew the sleeve's first row to the sampled armhole itself. Match
    # the two side cuts, the shoulder bridge and the underarm in order
    # rather than welding unrelated nearest points across the opening.
    f, b = front[:, -1], back[:, 0 if sign > 0 else -1]
    def point(edge, y):
        return np.array([np.interp(y, edge[::-1, 1], col[::-1]) for col in edge.T])

    controls = np.vstack((
        point(f, 1.270), point(f, 1.300), f[0],
        yoke[0, -1][None], yoke[len(yoke)//2, -1][None], yoke[-1, -1][None],
        b[0], point(b, 1.270), point(b, 1.222),
        .5*(point(f, 1.207)+point(b, 1.207)), point(f, 1.222)))
    # Sort control points by true angle around the arm so interpolation
    # follows the armhole instead of stretching chords across it.
    s = np.hypot(1., .93)
    th = np.unwrap(np.arctan2(controls[:, 2]+.019,
                              (controls[:, 1]-1.45+.93*np.abs(controls[:, 0]))/s))
    order = np.argsort(th)
    th, ring = th[order], controls[order]
    aa = np.mod(np.pi/2-a-th[0], 2*np.pi)+th[0]
    th = np.concatenate(([th[-1]-2*np.pi], th, [th[0]+2*np.pi]))
    ring = np.vstack((ring[-1:], ring, ring[:1]))
    return np.column_stack([np.interp(aa, th, c) for c in ring.T])


def _sleeve(sign, cols, front, back, yoke):
    a = np.linspace(0, 2*np.pi, cols, endpoint=False)[None, :]
    # The prototype's bind arms slope down in A-pose. Sweep each row in
    # the plane normal to y = 1.45 - .93*abs(x), z = -.019; the cuff centre
    # follows this axis instead of leaving a horizontal sleeve over the arm.
    # Scoop the underarm seam away from the torso while keeping the crown
    # at the shoulder. A flat planar sleeve root would cut into the side.
    root = .148+.064*(.5-.5*np.sin(a[0]))**1.5
    station = np.vstack((root, root+.44*(.267-root),
                         np.broadcast_to(np.array((.267, .283, .302, .319))[:, None],
                                         (4, cols))))
    ry = np.array((.077, .072, .054, .060, .060, .055))[:, None]
    rz = np.array((.076, .071, .055, .062, .062, .056))[:, None]
    r = ry*np.sin(a)+.004*np.sin(3*a)*np.array((.2, 1., .65, .24, .14, 0.))[:, None]
    scale = np.hypot(1, .93)
    x = sign*(station + .93*r/scale)
    y = 1.45-.93*station+r/scale
    z = -.019+rz*np.cos(a)
    grid = np.stack((x, y, z), axis=-1)
    seam = _side_seam(front, back, yoke, sign, a[0])
    grid[0] = _arm_clear(.20*grid[0]+.80*seam, .074)
    # Let the cap overlap the armhole edge by a few millimetres near the
    # crown so the seam reads sewn instead of leaving slits at the shoulder.
    ring = grid[0]
    ry = (ring[:, 1]-1.45+.93*np.abs(ring[:, 0]))/scale
    rz = ring[:, 2]+.019
    grow = .006*np.clip(ry/.03, 0, 1)/np.maximum(np.hypot(ry, rz), 1e-9)
    grid[0] += np.stack((np.sign(ring[:, 0])*.93*ry/scale, ry/scale, rz), -1)*grow[:, None]
    return _wrap(grid, .0022)

def _skirt(sections, cols, rows):
    a = np.linspace(0, 2*np.pi, cols, endpoint=False)[None, :]
    anchors = np.array((_HEM, .900, .985, 1.053, _WAIST))
    extra = np.linspace(_HEM+.012, 1.034, rows-5)
    ys = np.sort(np.r_[anchors, extra])[:, None]
    # Turned waistband gets its actual step and keeps it at every LOD.
    waist = np.clip((ys-1.049)/.006, 0, 1)*.004
    ease = _skirt_ease(ys)+waist+.0015*np.cos(2*a)**2
    ease = ease + .0018*np.exp(-(np.cos(a)/.11)**2)
    return _wrap(_arc(sections, ys, a, ease), .0026)


def _front_depth(panels, x, y):
    # Project each front panel onto XY. Sample the outer intersection even
    # where the inner and outer plackets overlap.
    tri = np.concatenate([panel['p'][panel['f']] for panel in panels])
    a, b, c = np.moveaxis(tri, 1, 0)
    ab, ac = b-a, c-a
    det = ab[:, 0]*ac[:, 1]-ab[:, 1]*ac[:, 0]
    m = np.abs(det) > 1e-11
    a, det, ab, ac = a[m], det[m], ab[m], ac[m]
    dx, dy = x-a[:, 0], y-a[:, 1]
    u = (dx*ac[:, 1]-dy*ac[:, 0])/det
    v = (ab[:, 0]*dy-ab[:, 1]*dx)/det
    hit = (u >= 0) & (v >= 0) & (u+v <= 1)
    if not hit.any():
        raise ValueError('031 placket does not cover its button position')
    return (a[:, 2]+u*ab[:, 2]+v*ac[:, 2])[hit].max()


def _buttons(panels, sides):
    # Physical beveled fabric-covered discs. Nondegenerate central caps and
    # p/UV are shared only inside each button; nothing is painted onto silk.
    a = np.linspace(0, 2*np.pi, sides, endpoint=False)
    xy = np.column_stack((np.cos(a), np.sin(a)))
    k, l = np.arange(sides), np.roll(np.arange(sides), -1)
    f = np.vstack((np.column_stack((l, k, np.full(sides, 2*sides))),
                   np.column_stack((k, l, l+sides)), np.column_stack((k, l+sides, k+sides)),
                   np.column_stack((k+sides, l+sides, np.full(sides, 2*sides+1)))))
    pp, nn, uu, ff = [], [], [], []
    for y in (1.116, 1.159, 1.202, 1.244, 1.282):
        z = _front_depth(panels, -.002, y)
        foot = np.column_stack((xy*.0060, np.full(sides, -.002)))
        crown = np.column_stack((xy*.0051, np.full(sides, .0033)))
        p = np.vstack((foot, crown, (0, 0, -.008), (0, 0, .004)))
        pp.append(p + [-.002, y, z])
        nn.append(np.vstack((np.column_stack((xy*.8, np.full(sides, -.6))),
                             np.column_stack((xy*.6, np.full(sides, .8))),
                             (0, 0, -1), (0, 0, 1))))
        uu.append(np.vstack((xy*.31 + .5, xy*.18 + .5, (.5, .5), (.5, .5))))
        ff.append(f+(len(pp)-1)*len(p))
    return dict(p=np.vstack(pp).astype('f'), n=np.vstack(nn).astype('f'),
                uv=np.vstack(uu).astype('f'), f=np.vstack(ff).astype('i'))


def build(body, level):
    """Return independent silk top and skirt pieces for the V10 exporter."""
    if level not in range(len(_CUT)):
        raise ValueError('031 expects LOD 0..4')
    front_cols, back_cols, torso_rows, yoke_cols, yoke_rows, sleeve_cols, collar_cols, skirt_cols, skirt_rows, button_sides = _CUT[level]
    sections = _sections(body)
    left = _front(sections, -1, front_cols, torso_rows)
    right = _front(sections, 1, front_cols, torso_rows)
    back = _back(sections, back_cols, torso_rows)
    yoke_l = _yoke(left[0], back[0], -1, yoke_cols, yoke_rows)
    yoke_r = _yoke(right[0], back[0], 1, yoke_cols, yoke_rows)
    silk = [shell(left, .0015), shell(right, .0015), shell(back, .0015),
            shell(yoke_l, .0015), shell(yoke_r, .0015),
            shell(_collar(collar_cols), .0018),
            _sleeve(-1, sleeve_cols, left, back, yoke_l),
            _sleeve(1, sleeve_cols, right, back, yoke_r)]
    return [(piece, *_SILK, 'fit') for piece in silk] + [
        (_buttons(silk[:2], button_sides), *_BUTTON, 'fit'),
        (_skirt(sections, skirt_cols, skirt_rows), *_SKIRT, 'skirt')]
