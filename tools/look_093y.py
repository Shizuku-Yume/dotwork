"""093y · corvid evening gown. Bias bustline, narrow knee and six fishtail gores."""
import numpy as np

from atelier import panel, shell
from blender_pattern import _section


_H = np.array([.75, .85, .90, .95, 1., 1.025, 1.05, 1.075, 1.10,
               1.15, 1.20, 1.225, 1.25, 1.275, 1.30, 1.325, 1.35])


def _block(body, heights):
    """Measure only the axial torso loop, never a neighbouring A-pose limb."""
    triangles = np.asarray(body['p'])[body['f']]
    block = []
    for y in heights:
        loops = [s for s in _section(triangles, y)
                 if s[:, 0].min() < 0 < s[:, 0].max()]
        if loops:
            loop = max(loops, key=lambda s: np.ptp(s[:, 1]))
        else:
            # Below the crotch the axial envelope is two separate thigh
            # loops; merge the near-axis pieces instead of failing.
            legs = [s for s in _section(triangles, y)
                    if abs(s[:, 0].mean()) < .195]
            if not legs:
                raise ValueError(f'No central body section at Y={y:.3f}')
            loop = np.concatenate(legs)
        # A continuous skin need not separate at the axilla. Discard its
        # outboard arm arc as well as any wholly disconnected arm section.
        ax = abs(loop[:, 0])
        arm = ((ax > .145) & (np.hypot((y-1.45+.93*ax)/1.366,
                                       loop[:, 1]+.019) < .05))
        loop = loop[~arm]
        if len(loop) < 3:
            raise ValueError(f'Insufficient torso contour at Y={y:.3f}')
        lo, hi = loop.min(axis=0), loop.max(axis=0)
        rx = (hi[0]-lo[0])/2
        cz = (hi[1]+lo[1])/2
        rz = max((hi[1]-lo[1])/2, 1e-4)
        # min/max half-extents alone let breasts, shoulder blades and the
        # lumbar saddle fall outside a fitted ellipse. Grow both radii
        # until the whole measured loop sits inside it.
        q = (loop[:, 0]/rx)**2 + ((loop[:, 1]-cz)/rz)**2
        scale = np.sqrt(q.max())
        block.append([rx*scale, rz*scale, cz])
    return np.asarray(block).T


def build(body, level):
    if level not in range(5):
        raise ValueError('Expected LOD 0..4')
    upper = _block(body, _H)
    tri = np.asarray(body['p'])[body['f']]
    lower_y = [.16, .32, .44, .525, .62, .70]
    lower = []
    for y in lower_y:
        legs = [s for s in _section(tri, y) if abs(s[:, 0].mean()) < .195]
        if not legs:
            raise ValueError(f'No leg section at Y={y:.3f}')
        s = np.concatenate(legs)
        lower.append((max(abs(s[:, 0])), np.ptp(s[:, 1])/2,
                      (s[:, 1].min()+s[:, 1].max())/2))
    heights = np.r_[lower_y, _H]
    block = np.column_stack((np.array(lower).T, upper))

    def line(y, a, extra=0):
        rx, rz, cz = [np.interp(y, heights, b) for b in block]
        # From hip to knee use a rounded rectangular envelope over BOTH legs.
        exponent = np.interp(y, [.53, .76, .94], [.68, .77, 1.])
        s, c = np.sin(a), np.cos(a)
        padding = (.012 + .006*np.clip((.94-y)/.12, 0, 1)
                   # Between coarse angular samples the chord sags inside the
                   # bust apex; carry extra radial ease across the chest band.
                   + .016*np.clip(1-np.abs(y-1.185)/.08, 0, 1))
        return np.stack(np.broadcast_arrays(
            (rx+padding+extra)*np.sign(s)*np.abs(s)**exponent, y,
            cz+(rz+padding+extra)*np.sign(c)*np.abs(c)**exponent), -1)

    count = (10, 8, 6, 4, 3)[level]  # intervals per gore; every Y seam matches
    out = []
    for half in range(2):
        a = np.linspace(half*np.pi, (half+1)*np.pi, 3*count+1)
        neckline = 1.259+.025*np.sin(a+.20)+.012*np.cos(2*a-.5)-.056*np.sin(a)**4
        grid = [line(neckline, a, .001)]
        grid.append(line(np.minimum(1.225, neckline-.011), a))
        grid += [line(y, a) for y in [1.15, 1.10, 1.05, 1., .95, .90,
                                       .78, .68, .525]]
        out.append((shell(grid, .0024), 'velvet', '292531', 'dress'))

    # Six individually cut trumpets: a narrow straight join below the knee,
    # opening into a scalloped fan. The back gores hang lower, not broader hips.
    for k in range(6):
        a = np.linspace(k*np.pi/3, (k+1)*np.pi/3, count+1)
        depth = .34+.068*(1-np.cos(a))/2
        grid = []
        for t in np.linspace(0, 1, (9, 7, 6, 5, 4)[level]):
            y = .525-depth*t+.010*t*t*np.cos(6*a)
            fold = .5-.5*np.cos(6*a)
            grow = (.153+.038*fold+.031*(1-np.cos(a))/2)*t**1.65
            grid.append(line(y, a, grow))
        out.append((shell(grid, .0024), 'satin' if k in (1, 4) else 'velvet',
                    '3c3547' if k in (1, 4) else '292531', 'skirt'))

    # Four shingled black plumes sit ON the diagonal corsage; all roots and
    # tips stay in front of the chest, clear of the lowered upper arm.
    for k, a in enumerate(np.linspace(-.74, .64, 4)):
        net = []
        for t, w in [(0, .035), (.35, .20), (.69, .16), (1, .007)]:
            az = a+.32*t+w*np.array([-1., 0, 1.])
            y = 1.184+.019*k+.078*t+np.array([.002, .006, 0])*np.sin(np.pi*t)
            q = line(y, az, .011+.010*t+.008*np.sin(np.pi*t)*np.array([0., 1., 0]))
            net.append(q*1000)
        out.append((panel(net, level), 'feather', ('171723', '343040')[k % 2], 'fit'))
    return out
