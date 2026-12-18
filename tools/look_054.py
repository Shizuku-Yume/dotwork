"""054 Red Fox: an open cropped jacket, silk top and a bias-cut skirt.

Pattern coordinates are in game-space metres (Y up, Z forward). The authoring
envelope comes from the work order; blender_outfit does the named-weight fit
against the supplied bind surface after build(). No source outfit is loaded.
"""
from operator import index

import numpy as np

from atelier import shell


# Longitudinal refinement only increases sampling between the cut stations.
# The lowest LOD keeps the notch, short sleeve, side tabs and rear yoke.
_RESOLUTION = (
    # jacket rows/half arc, sleeve rows/arc, silk rows/arc,
    # skirt rows/arc, yoke rows/arc, fringe count/rows, caplet rows/cols
    (15, 29, 10, 32, 12, 42, 17, 58, 9, 19, 7, 5, 8, 15),
    (13, 25, 8, 27, 10, 36, 16, 52, 7, 17, 6, 4, 7, 13),
    (10, 19, 7, 22, 8, 30, 13, 44, 6, 14, 5, 4, 6, 11),
    (7, 14, 5, 15, 6, 22, 9, 30, 4, 10, 5, 3, 4, 8),
    (5, 9, 3, 8, 4, 14, 6, 14, 3, 7, 5, 3, 3, 4),
)
_LEATHER = '57311d'
_FACING = 'd0823f'
_SILK = 'e09a52'
_SUEDE = 'b47b42'
_FRINGE = 'a86c35'
_SKIRT_KNOTS = [0., .036, .27, .53, .84, 1.]


def _sections(body):
    """Half-width, back and front of the real bind surface per height row.

    The work-order table is only the drafting block; measure the supplied
    body so the chest and waist actually clear it. Arm-weighted vertices
    are excluded, matching the work-order measuring rule.
    """
    p = np.asarray(body['p'], float)
    names = [str(n) for n in body['palette']]
    arm = np.array([i for i, n in enumerate(names)
                    if any(k in n for k in
                           ('Arm', 'Elbow', 'Hand', 'Wrist', 'Finger', 'Clavicle'))])
    w = np.asarray(body['w'], float)
    arm_w = (w * np.isin(body['j'], arm)).sum(axis=1)
    torso = p[(arm_w <= .5) & (np.abs(p[:,0]) < .19)]
    out = []
    for y in np.arange(.66, 1.42, .02):
        band = torso[np.abs(torso[:, 1] - y) < .016]
        if len(band) < 30:
            continue
        out.append((y, np.quantile(np.abs(band[:, 0]), .985),
                    np.quantile(band[:, 2], .015),
                    np.quantile(band[:, 2], .985)))
    return np.asarray(out)


def _coords(theta, y, extra, sec):
    theta, y, extra = np.broadcast_arrays(theta, y, extra)
    width, back, front = [np.interp(y, sec[:, 0], col)
                          for col in sec[:, 1:].T]
    z = (front + back) / 2
    return np.stack(((width + extra) * np.sin(theta), y,
                     z + ((front - back) / 2 + extra) * np.cos(theta)), axis=-1)


def _stations(knots, count):
    """Densify without losing shaping stations such as the cuff roll."""
    knots = list(knots)
    while len(knots) < count:
        i = int(np.argmax(np.diff(knots)))
        knots.insert(i + 1, (knots[i] + knots[i + 1]) / 2)
    return np.array(knots)


def _tube(grid, thickness):
    """Line a circular cut; leave an explicit UV seam, not coincident walls."""
    rows, cols = grid.shape[:2]
    mesh = shell(np.concatenate((grid, grid[:, :1]), axis=1), thickness)
    cols += 1
    half = rows * cols
    first = np.arange(0, half, cols)
    last = first + cols - 1
    p, f = mesh['p'], mesh['f']
    # Both seam copies must share their position and normal. Keep the
    # original two UVs, but remove the facing walls along the joined edge.
    offset = p[first] + p[last] - p[half + first] - p[half + last]
    offset *= (.5 * thickness / np.linalg.norm(offset, axis=1))[:, None]
    centre = grid[:, 0]
    for base, sign in ((0, 1), (half, -1)):
        p[base + first] = p[base + last] = centre + sign * offset
    skin = 4 * (rows - 1) * (cols - 1)
    walls = f[skin:]
    across_seam = np.all(np.isin(walls, np.r_[first, half + first]), axis=1)
    across_seam |= np.all(np.isin(walls, np.r_[last, half + last]), axis=1)
    f = mesh['f'] = np.vstack((f[:skin], walls[~across_seam]))

    tri = p[f]
    cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n = np.zeros_like(p)
    for corner in f.T:
        np.add.at(n, corner, cross)
    for base in (0, half):
        sums = n[base + first] + n[base + last]
        n[base + first] = n[base + last] = sums
    mesh['n'] = n / np.linalg.norm(n, axis=1)[:, None]
    return mesh


def _jacket_edge(t):
    return .23 + .32 * t

def _jacket_at(theta, t, sec, lift=0.):
    a = np.abs(np.arctan2(np.sin(theta), np.cos(theta)))
    # Low side armhole, soft standing band, lightly pointed front hem.
    neck = np.interp(a, [.20, .55, 1.03, 1.50, 1.82, 2.18, 2.41, 2.60, np.pi],
                     [1.300, 1.315, 1.308, 1.236, 1.228, 1.236, 1.318, 1.333, 1.344])
    hem = 1.125 - .022 * np.exp(-(a / .76)**2)
    y = (1 - t) * hem + t * neck
    # A small turned hem is present on all five levels; the sides swing a
    # little so the jacket reads as cloth, not a carapace.
    roll = .003 * np.exp(-((t - .025) / .045)**2)
    swing = .009 * (1 - t)**1.3 * np.exp(-((a - 1.75) / .55)**2)
    # Keep the coarse chords of the open front outside the silk facing.
    chest = .011*np.exp(-((y-1.224)/.063)**2) * np.maximum(np.cos(a),0.)
    return _coords(theta, y, .022 + roll + swing + lift + chest, sec)


def _jacket_chart(rows, half_arc):
    t = _stations([0., .035, .48, .77, 1.], rows)
    # Keep the armhole dip and front fold root in the cut at each LOD.
    v = _stations([0., .20, .39, .49, .58, .67, .77, .88, 1.], half_arc)
    return t, np.r_[v, 2-v[-2::-1]]

def _jacket(rows, half_arc, sec):
    t, v = _jacket_chart(rows, half_arc)
    t = t[:, None]
    theta = _jacket_edge(t) + (np.pi - _jacket_edge(t)) * v
    return shell(_jacket_at(theta, t, sec), thickness=.0019)


def _contact(mesh, rows, cols, row, col):
    """Locate a sewn edge on the actual outer triangles, not the smooth cut."""
    i = np.minimum(np.floor(row).astype(int), rows - 2)
    j = np.minimum(np.floor(col).astype(int), cols - 2)
    v, u = row - i, col - j
    a = i*cols+j
    b, c, d = a+1, a+cols+1, a+cols
    p = mesh['p']
    # atelier.shell: two outer triangles per row-major cell.
    first = mesh['f'][2*(i*(cols-1)+j), 2]
    e, f, g, h = p[a], p[b], p[c], p[d]
    u, v = u[..., None], v[..., None]
    ac = np.where(u >= v, (1-u)*e + (u-v)*f + v*g,
                  (1-v)*e + u*g + (v-u)*h)
    bd = np.where(u + v <= 1, (1-u-v)*e + u*f + v*h,
                  (1-v)*f + (u+v-1)*g + (1-u)*h)
    return np.where((first == c)[..., None], ac, bd)


def _lapel(side, rows, sec):
    # Six stations cut the real notch; a modest return rises at its fold
    # crest so the facing reads as turned cloth, not a wedge of armour.
    knots = [.10, .32, .61, .75, .84, 1.]
    t = _stations(knots, max(rows, len(knots)))[:, None]
    width = np.interp(t, knots, [.032, .17, .44, .51, .19, .30])
    u = np.array([0., .32, .63, 1.]) if rows >= 7 else np.array([0., .32, 1.])
    lift = .0024 + np.interp(u, [0., .32, .63, 1.], [0., .011, .009, .006])
    grid = _jacket_at(side * (_jacket_edge(t) + width * u), t, sec, lift)
    return shell(grid if side == 1 else grid[:, ::-1], thickness=.0014)


def _sleeve(side, rows, arc):
    t = _stations([0., .93, 1.], rows)[:, None]
    theta = side * (np.pi + np.linspace(0, 2 * np.pi, arc, endpoint=False))
    # Use the measured A-pose centreline. The set-in cap stands nearly
    # vertical with a low rounded crown angled toward the neck; its
    # bottom tucks into the armscye so the sleeve reads sewn, not
    # detached. The cuff tilts out to stay perpendicular to the axis.
    slope = .93
    rise = np.sqrt(1. + slope**2)
    c = np.cos(theta)
    span = .168 + .140 * t + .012 * t * c
    inset = .003 + .033 * np.maximum(-c, 0.)**2 * (1 - t)**2
    # The cap ring sits at the armscye: its underarm arc tucks through the
    # leather shell edge while a low crown leans toward the collar base.
    spread = .020 * np.abs(np.sin(theta))**1.5 * (1 - t)
    lean = .006 * np.maximum(c, 0.)**2 * (1 - t)
    x = side * (span + spread - lean - (1 - t) * inset)
    roll = .002 * np.exp(-((t - .93) / .05)**2)
    r = .0626 - .011 * t + roll
    # Negative dome: a full underarm, a low crown reaching only ~1.37.
    dome = -.064 * (1 - t)
    y = 1.45 - slope * span + rise * r * (1 + dome * c) * c
    z = -.019 + r * np.sin(theta)
    return _tube(np.stack((x, y, z), axis=-1), .0020)


def _yoke(jacket, jr, ja, rows, arc):
    axis, chart = _jacket_chart(jr, ja)
    width = np.linspace(.62, 1.36, arc)
    t = np.linspace(0., 1., rows)[:, None]
    # A pointed flap over the back; its high edge follows the leather
    # exactly, even though the free edge and lining are their own mesh.
    hem = .80 - .20 * (1 - np.abs(width-1)/.32)
    row = np.interp(hem + (.98-hem)*t, axis, np.arange(jr))
    col = np.interp(width, chart, np.arange(2*ja-1))
    grid = _contact(jacket, jr, 2*ja-1, row, col)
    radial = grid[..., (0, 2)]
    radial /= np.linalg.norm(radial, axis=-1, keepdims=True)
    grid[..., (0, 2)] += radial * (.0005 + .010 * (1-t)**1.5)[..., None]
    return shell(grid, thickness=.0015)


def _silk(rows, arc, sec):
    theta = np.pi + np.linspace(0, 2 * np.pi, arc, endpoint=False)
    t = _stations([0., .48, .89, 1.], rows)[:, None]
    a = np.abs(np.arctan2(np.sin(theta), np.cos(theta)))
    # The open scoop dips over the chest; it also keeps the coarse LOD4
    # top ring off the neck hollow.
    neckline = 1.222 + .013 * np.cos(theta) - .006 * np.cos(2 * theta) \
        - .016 * np.exp(-(a / .38)**2)
    y = 1.034 + (neckline - 1.034) * t
    top_roll = .0015 * np.exp(-((1 - t) / .047)**2)
    soft = .001 * (1 + np.sin(3 * theta + 4.5 * t)) * t
    # Dip under the jacket's open edge so the coarse LOD4 shell clears it.
    drape = .0035 * np.exp(-((a - .62) / .26)**2) * t
    return _tube(_coords(theta, y, .0105 + soft + top_roll - drape, sec), .0014)


def _skirt_at(theta, t, sec, lift=0.):
    # The side rise and its offset second harmonic give distinct front and
    # back profiles. A diagonal travelling flute follows the bias cut.
    hem = .766 + .055 * np.sin(theta - .10) + .022 * np.sin(2 * theta + .45)
    y = 1.055 + (hem - 1.055) * t
    flare = .055 * t**1.85
    roll = .003 * np.exp(-((t - .037) / .061)**2)
    flute = .006 * t * (1 + np.sin(3 * theta - 3.9 * t))
    return _coords(theta, y, .028 + flare + flute + roll + lift, sec)


def _skirt(rows, arc, sec):
    theta = np.pi - np.linspace(0, 2 * np.pi, arc, endpoint=False)
    t = _stations(_SKIRT_KNOTS, rows)[:, None]
    mesh = _tube(_skirt_at(theta, t, sec), .0023)
    # Bias grain through both independent charts while retaining a margin.
    uv = mesh['uv']
    half = len(uv) // 2
    for chart, bottom, height in ((uv[:half], .02, .45), (uv[half:], .55, .41)):
        chart[:, 0] = .91 * chart[:, 0] + .045
        chart[:, 0] += .065 * ((chart[:, 1] - bottom) / height - .5)
    return mesh


def _fringe(skirt, sr, arc, count, rows, sec):
    t = np.linspace(0., 1., rows)[:, None]
    hem = _stations(_SKIRT_KNOTS, sr)
    # Real suede tabs hanging off the raised X+ seam, long and thick
    # enough to read as fringe; roots are sewn into the skirt fold.
    for theta in np.linspace(1.32, 1.78, count):
        angles = theta + np.array([.018, -.018])
        row = np.interp(.88, hem, np.arange(sr))
        col = (np.pi - angles) * arc / (2 * np.pi)
        root = _contact(skirt, sr, arc+1, row, col)
        tab = root + _skirt_at(angles + .022 * t, .88, sec, -.004 + .026 * t) \
            - _skirt_at(angles, .88, sec)
        length = .070 + .018 * np.sin(1.24 * theta + 1.8)
        tab[..., 1] -= length * t
        tab[..., 0] += .010 * t**2
        yield shell(tab, thickness=.0018)


def _caplet(jacket, sleeve, side, jr, ja, sr, sa, rows, cols):
    # A rounded shoulder yoke per side: its root sews under the collar
    # band along a = .35..1.12 and its free edge eases onto the sleeve
    # crown, so no bare shoulder shows at the armhole.
    v = np.linspace(-1., 1., rows)
    u = np.linspace(0., 1., cols)[None, :]
    axis, chart = _jacket_chart(jr, ja)
    t_row = np.interp(.955, axis, np.arange(jr))
    t_edge = _jacket_edge(.955)
    a = .86 - .26 * v
    target = a if side == 1 else 2 * np.pi - a
    inner = _contact(jacket, jr, 2 * ja - 1, np.full(rows, t_row),
                     np.interp((target - t_edge) / (np.pi - t_edge),
                               chart, np.arange(2 * ja - 1)))
    radial = inner[..., (0, 2)]
    radial /= np.linalg.norm(radial, axis=-1, keepdims=True)
    inner[..., (0, 2)] += radial * .001
    # Where the collar end dips into the armhole the root rises over the
    # shoulder instead, so the yoke still bridges to the crown.
    inner[..., 1] = np.maximum(
        inner[..., 1], 1.375 - .11 * (a - 1.55)**2 - .004 * v**2)
    stations = _stations([0., .93, 1.], sr)
    crown = _contact(sleeve, sr, sa + 1,
                     np.full(rows, np.interp(.16, stations, np.arange(sr))),
                     sa / 2 + side * v * sa * .21)
    crown[..., 1] += .006
    grid = inner[:, None, :] + (crown - inner)[:, None, :] * u[..., None]
    grid[..., 1] += (.016 * np.sin(np.pi * u)
                     - .006 * np.exp(-(u / .15)**2))
    # Over the arm the yoke rides the cap: clamp to the cylinder top.
    ax = np.abs(grid[..., 0])
    cy = 1.45 - .93 * ax
    rz = np.interp(ax, [.147, .367], [.046, .035])
    ry = np.sqrt(1. + .93**2) * rz
    q = np.clip((grid[..., 2] + .019) / rz * .6, -1., 1.)
    top = cy + ry * np.sqrt(1 - q * q) + .010
    grid[..., 1] = np.maximum(grid[..., 1],
                              np.where(ax >= .142, top, -np.inf))
    return shell(grid if side == 1 else grid[:, ::-1], thickness=.0014)


def build(body, level):
    """Return independent lined cloth pieces as (mesh, material, dye, bind)."""
    level = index(level)
    if not 0 <= level < len(_RESOLUTION):
        raise ValueError("look_054 needs a LOD between 0 and 4")
    jr, ja, sr, sa, tr, ta, kr, ka, yr, ya, count, fr, cr, ca = \
        _RESOLUTION[level]
    sec = _sections(body)
    jacket = _jacket(jr, ja, sec)
    skirt = _skirt(kr, ka, sec)
    sleeves = [_sleeve(side, sr, sa) for side in (-1, 1)]
    return [
        (jacket, 'leather', _LEATHER, 'fit'),
        *[(_lapel(side, jr, sec), 'leather', _FACING, 'fit')
          for side in (-1, 1)],
        *[(m, 'leather', _LEATHER, 'fit') for m in sleeves],
        (_yoke(jacket, jr, ja, yr, ya), 'leather', _FACING, 'fit'),
        *[(_caplet(jacket, sleeves[i], side, jr, ja, sr, sa, cr, ca),
           'leather', _FACING, 'fit')
          for i, side in enumerate((-1, 1))],
        (_silk(tr, ta, sec), 'silk', _SILK, 'fit'),
        (skirt, 'suede', _SUEDE, 'skirt'),
        *((mesh, 'suede', _FRINGE, 'skirt')
          for mesh in _fringe(skirt, kr, ka, count, fr, sec)),
    ]
