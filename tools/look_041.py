"""041 / Devil's Garden: a one-shouldered corolla and a broken petal train."""
import numpy as np

from atelier import shell
from blender_pattern import _outline


_CHERRY = ('velvet', '391426')
_BERRY = ('satin', '701e40')
_BLACK = ('velvet', '211421')
_LINING = ('silk', '4f1934')
_VEIL = ('organza', '692a4e')
_GOLD = ('embroidery', 'c28879')
_ROSE = ('satin', '9c3f66')


def _loom(rows, cols):
    return np.broadcast_arrays(np.linspace(0, 1, rows)[:, None],
                               np.linspace(-1, 1, cols)[None, :])


def _sections(body):
    # Radial profile of the actual donor section, per height and angle; the
    # stock dress is star-shaped, so an ellipse envelope would float pieces
    # over the armpit hollows and bury them in the rear flare. Arm-weighted
    # triangles in the downward A-pose are excluded before measuring.
    arm = np.array([n.rsplit('_', 1)[-1].startswith(('Arm', 'Elbow', 'Wrist', 'Hand', 'Finger'))
                    for n in body['palette']])
    arm_vertex = (arm[body['j']]*body['w']).sum(axis=1) > .5
    f = np.asarray(body['f'])
    tri = np.asarray(body['p'])[f[~arm_vertex[f].any(axis=1)]]
    nbins = 72
    heights, mids, radii = [], [], []
    for h in (.75, .865, .90, .95, 1., 1.05, 1.10, 1.15, 1.20, 1.225, 1.26, 1.30, 1.34):
        hits = tri[(tri[:, :, 1].min(1) < h) & (tri[:, :, 1].max(1) >= h)]
        if not len(hits):
            continue
        pt = []
        for tri_h in hits:
            for e in ((0, 1), (1, 2), (2, 0)):
                y0, y1 = tri_h[e[0], 1], tri_h[e[1], 1]
                if (y0 < h) != (y1 < h):
                    s = (h - y0) / (y1 - y0)
                    pt.append(tri_h[e[0]] + s*(tri_h[e[1]] - tri_h[e[0]]))
        pt = np.asarray(pt)
        mid = (pt[:, 2].min()+pt[:, 2].max())/2
        if h <= .95:
            # A skirt spans the convex support of both legs. A polar bin
            # can otherwise catch the near wall of one thigh or its seam.
            a = np.arange(nbins)*(2*np.pi/nbins)
            dirs = np.column_stack((np.sin(a), np.cos(a)))
            radii.append(_outline(pt[:,(0,2)], [0,mid], dirs, dirs @ dirs.T))
            heights.append(h)
            mids.append(mid)
            continue
        ang = np.arctan2(pt[:, 0], pt[:, 2]-mid)
        rad = np.hypot(pt[:, 0], pt[:, 2]-mid)
        b = ((ang % (2*np.pi)) * (nbins/(2*np.pi))).astype(int)
        row = np.full(nbins, np.nan)
        for k in range(nbins):
            if (b == k).any():
                row[k] = rad[b == k].max()
        present = ~np.isnan(row)
        row = np.interp(np.arange(nbins), np.flatnonzero(present), row[present],
                        period=nbins)
        heights.append(h); mids.append(mid); radii.append(row)
    return np.array(heights), np.array(mids), np.array(radii)


def _surface(section, angle, y, ease):
    h, mid, radii = section
    nbins = radii.shape[1]
    a = np.asarray(angle, float) % (2*np.pi)
    pos = a * (nbins/(2*np.pi))
    j0 = np.floor(pos).astype(int) % nbins
    frac = pos - np.floor(pos)
    j1 = (j0+1) % nbins
    y = np.asarray(y, float)
    iy = np.clip(np.interp(y, h, np.arange(len(h))), 0, len(h)-1-1e-9)
    k0 = np.floor(iy).astype(int)
    wy = iy - k0
    k1 = k0+1
    rr = ((1-frac)*((1-wy)*radii[k0, j0]+wy*radii[k1, j0])
          + frac*((1-wy)*radii[k0, j1]+wy*radii[k1, j1]))
    centre = np.interp(y, h, mid)
    return np.stack(((rr+ease)*np.sin(a), y, centre+(rr+ease)*np.cos(a)),
                    axis=-1)


def _rose(base, axis, radius, level, sepals=0, hinge=(0., 1., 0.)):
    """Scrolled heart ringed by six slender pointed petals that roll outward,
    plus optional bracts sprouting behind the heart to seat the bloom."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    across = np.cross([0., 1., 0.], axis)
    if np.linalg.norm(across) < 1e-7:
        across = np.cross([0., 0., 1.], axis)
    across /= np.linalg.norm(across)
    up = np.cross(axis, across)
    def blossom(a, r, depth):
        return (base + r[..., None]*(np.cos(a)[..., None]*across +
                                     np.sin(a)[..., None]*up) + depth[..., None]*axis)

    t, u = _loom((7, 6, 5, 4, 2)[level], (15, 14, 12, 7, 4)[level])
    turn = (u+1)*np.pi*.97 + .7*t
    r = radius*(.06+.11*(u+1)+.24*t)
    yield shell(blossom(turn, r, radius*(.14+.60*t+.06*u)), .0012)
    t, u = _loom((8, 7, 6, 4, 3)[level], (9, 8, 7, 4, 3)[level])
    for k in range(6):
        phase = k*np.pi/3 + .27
        # Angular half-width breathes open then closes: each petal ends in
        # a drawn point instead of a blunt spoon.
        spread = .42*np.sin(np.pi*(.10+.78*t))
        a = phase + u*spread + .40*t
        r = radius*(.17 + t**1.3*(.84+.07*np.sin(phase)-.20*u*u))
        lip = .26 + .22*(1-u*u) + .16*u
        depth = radius*(.02 + .48*np.sin(np.pi*t*.85) + lip*t*t)
        yield shell(blossom(a, r, depth), .0013)
    if sepals:
        # Bracts climb the hinge (toward the seam the bloom hangs from) and
        # fan around it; they never follow -axis, which would dive into the
        # torso for an inverted bloom.
        hinge = np.asarray(hinge, float) / np.linalg.norm(hinge)
        t, u = _loom((6, 5, 4, 3, 2)[level], (5, 4, 4, 3, 2)[level])
        for k in range(sepals):
            phase = (k+.5)*2*np.pi/sepals
            fan = np.cos(phase)*across + np.sin(phase)*up
            d = .80*hinge + .55*fan
            d /= np.linalg.norm(d)
            width = np.cross(d, fan)
            width /= np.linalg.norm(width)
            s = radius*(.10 + .60*t)
            w = radius*(.020 + .075*t*(1-.4*t))
            yield shell(base + d*s[..., None] + u[..., None]*w[..., None]*width
                        + .010*radius*hinge, .0011)


def build(body, level):
    section = _sections(body)
    pieces = []
    def add(grid, cloth, mode, thickness=.0016):
        pieces.append((shell(grid, thickness), *cloth, mode))

    # Five shingled bodice petals; every top edge closes in an off-centre
    # point and each later petal rides one step further out. The two back
    # petals dip low, leaving the upper back open above the waist seam.
    rows = (13, 10, 9, 7, 4)[level]
    cols = (14, 12, 9, 6, 6)[level]
    for k, (mid, half, edge, slope, tip, apex, dip) in enumerate((
            (-.90, .80, 1.152, .030,  .30, .085, (-.59, .30, .10)),
            ( .05, .80, 1.150, -.032, -.42, .110, (0, 1, 0)),
            ( 1.35, .75, 1.190, .060, -.60, .170, (.55, .36, .20)),
            ( 2.50, .70, 1.120, -.012,  .10, .062, (-.85, .28, .12)),
            ( 4.00, .85, 1.112, .014, -.25, .070, (.95, .30, .14)))):
        t, u = _loom(rows, cols)
        a = mid + half*u - .16*t + .07*t*u
        bottom = 1.010 + .010*u - .016*(1-u*u)
        # `dip` carves the armpit meridian each side petal crosses: the
        # lowered bind-pose arm hangs through it on every body envelope.
        top = (edge + slope*u + apex*np.clip(1-((u-tip)/.50)**2, 0, None)
               + .010*np.sin(a+k)
               - dip[2]*np.exp(-((u-dip[0])/dip[1])**2))
        y = bottom*(1-t) + top*t
        grid = _surface(section, a, y, .020+.004*(u+1)+.003*k+.004*t*t*(1-u*u)
                        + .008*np.clip(np.cos(a), 0, None)*t)
        add(grid, (_CHERRY, _BERRY, _BLACK, _CHERRY, _BERRY)[k], 'fit')
        # Corded gold piping traces each pointed neckline.
        if level < 4:
            c = np.linspace(-1, 1, (15, 12, 9, 6)[level])
            aa = mid + half*c - .16 + .07*c
            yy = (edge + slope*c + apex*np.clip(1-((c-tip)/.50)**2, 0, None)
                  + .010*np.sin(aa+k)
                  - dip[2]*np.exp(-((c-dip[0])/dip[1])**2))
            pipe = _surface(section, np.stack((aa, aa)),
                            np.stack((yy-.0045, yy)),
                            .031+.003*k+.004*(1-c*c)+.008*np.clip(np.cos(aa),0,None))
            add(pipe, _GOLD, 'fit', .0010)

    # Closed underdress; its top edge is tucked under the bodice hem so no
    # base corner can spike between the shingles.
    t, u = _loom((12, 10, 8, 6, 3)[level], (21, 18, 14, 9, 7)[level])
    for mid in (0., np.pi):
        a = mid + u*1.595
        y = .996 - t*(.256-.032*np.cos(a)+.022*np.sin(a))
        grid = _surface(section, a, y, .021+.045*t*t+.004*(u+1))
        add(grid, _LINING, 'skirt')

    # Broken corolla: nine narrow blades in staggered lengths. Tips draw to
    # a point and each blade sweeps over its neighbour, so the skirt reads
    # as separate petals instead of blunt flags with daylight between.
    t, u = _loom((10, 9, 7, 5, 3)[level], (8, 6, 5, 4, 3)[level])
    for k, (mid, drop, sweep) in enumerate((
            (-.30, .24, -.30), (.40, .335, .30), (1.05, .26, .44),
            (1.72, .43, .40), (2.40, .50, .30), (3.05, .575, -.26),
            (3.72, .44, -.40), (4.42, .35, -.46), (5.20, .28, -.38))):
        taper = .46*(1-.80*t**1.4) + .20*np.sin(np.pi*t)
        a = mid + sweep*t + u*taper
        y = 1.028 + .012*np.cos(mid) - t*(drop - .10*(u-.30)**2)
        flare = (.10+.09*(1-np.cos(mid))*.5)*t**1.25
        curl = .018*np.sin(np.pi*t)*(1-u*u) + .016*t*t*u
        grid = _surface(section, a, y, .034+flare+curl)
        add(grid, (_BERRY, _CHERRY, _BLACK)[k % 3], 'skirt')

    # Slender embroidered sides: an organza inset with a gold stem and
    # folded leaves on the right waist, a bare vine up the left side seam.
    def branch(t, u, width, base_a=-.88, ease=.022):
        a = base_a + .22*t + .06*np.sin(t*np.pi*2) + width*u
        return _surface(section, a, .996 + .160*t, ease+.006*np.sin(np.pi*t))
    t, u = _loom((11, 9, 8, 5, 3)[level], (5, 5, 4, 3, 2)[level])
    add(branch(t, u, .050+.22*np.sin(np.pi*t), ease=.036), _VEIL, 'fit', .0010)
    add(branch(t, u, .016, ease=.042) + [-.002, 0, .002], _GOLD, 'fit', .0010)
    lt, lu = _loom((8, 7, 6, 4, 3)[level], (4, 4, 3, 3, 2)[level])
    for start, side in ((.10, 1), (.40, -1), (.66, 1)):
        s = start + .28*lt
        leaf = branch(s, lu, .008+.050*np.sin(np.pi*lt), ease=.044)
        leaf[..., 2] += side*.032*lt
        leaf[..., 0] -= .002+.009*np.sin(np.pi*lt)*(1-lu*lu)
        add(leaf, _BERRY, 'fit', .0011)
    if level < 4:
        t, u = _loom((12, 10, 8, 6)[level], (4, 4, 3, 3)[level])
        vine = branch(t, u, .012, base_a=.95, ease=.034)
        add(vine, _GOLD, 'fit', .0010)

    # Corded waist seam covers every petal and blade root junction and
    # gives the back rose something to hang from.
    if level < 4:
        c = np.linspace(-1, 1, (26, 22, 16, 8)[level])
        a = np.pi*c
        y = 1.020 + .004*np.cos(2*a)
        cord = _surface(section, np.stack((a, a)), np.stack((y-.004, y)), .038)
        add(cord, _GOLD, 'fit', .0010)

    # Blooms pinned whole to single joints; per-lip skinning would tear a
    # rose when the arm or hip moves. The shoulder bloom faces out and up
    # in a lighter satin; the back rose hangs inverted on the waist seam,
    # proud of the train roots, with bracts gripping the cord.
    for angle, h, axis, r, dye, joint, bracts, ease, hinge in (
        (1.02, 1.300, (.55, .58, .60), .058, _ROSE, 'Jnt_C_Spine2', 0, .030,
         (0., 1., 0.)),
        (3.30, 1.095, (-.12, -.50, -.86), .072, _BERRY, 'Jnt_C_Hip', 4, .050,
         (0., .95, -.30)),
    ):
        base = _surface(section, np.asarray(angle), np.asarray(h), ease)
        pieces.extend((mesh, *dye, joint)
                      for mesh in _rose(base, axis, r, level, bracts, hinge))
    return pieces
