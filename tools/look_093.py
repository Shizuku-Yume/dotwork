"""093 · midnight ballet: scoop-back leotard bodice and a rear demi-skirt."""
import numpy as np

from atelier import panel, shell
from blender_pattern import _section
from couture_panels import _normals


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


def _roof(tri, x, z):
    """Vertical line at the strap, not the tallest point of the whole body."""
    a, b, c = tri.transpose(1, 0, 2)
    b, c = b-a, c-a
    det = b[:, 0]*c[:, 2] - b[:, 2]*c[:, 0]
    live = np.abs(det) > 1e-10
    a, b, c, det = a[live], b[live], c[live], det[live]
    dx, dz = x-a[:, 0], z-a[:, 2]
    s = (dx*c[:, 2]-dz*c[:, 0])/det
    t = (dz*b[:, 0]-dx*b[:, 2])/det
    y = (a[:, 1]+s*b[:, 1]+t*c[:, 1])[(s >= 0) & (t >= 0) & (s+t <= 1)]
    y = y[(y > 1.34) & (y < 1.47)]
    return max(y, default=1.35)


def build(body, level):
    if level not in range(5):
        raise ValueError('Expected LOD 0..4')
    block = _block(body, _H)
    tri = np.asarray(body['p'])[body['f']]
    tri = tri[(tri[:, :, 1].max(axis=1) > 1.34) & (tri[:, :, 1].min(axis=1) < 1.47)]

    def ring(y, theta, ease):
        rx, rz, cz = [np.interp(y, _H, v) for v in block]
        x = (rx+ease)*np.sin(theta)
        return np.stack(np.broadcast_arrays(x, y, cz+(rz+ease)*np.cos(theta)), -1)

    pieces = []
    # Each half is cut waist-front -> over shoulder -> waist-back, NOT two
    # breast patches and a cap. The centre-back edge sweeps out much earlier.
    u = np.linspace(0, 1, (13, 11, 9, 7, 4)[level])
    for sign in (-1, 1):
        halves = []
        for back in (False, True):
            heights = [1.005, 1.05, 1.10, 1.15, 1.20, 1.225, 1.25, 1.30, 1.35]
            cut = []
            for y in heights:
                if level == 4 and y == 1.15:
                    continue
                bottom = 1.10 if back else 1.225
                inner = (.54 if back else .43)*np.sqrt(
                    np.clip((y-bottom)/(1.35-bottom), 0, 1))
                outer = np.interp(y, [1.005, 1.20, 1.25, 1.30, 1.35],
                                  [np.pi/2, np.pi/2, 1.10, .82, .71])
                a = inner+(outer-inner)*u
                cut.append(ring(y, sign*(np.pi-a if back else a), .010))
            halves.append(cut)
        front, back = halves
        bridge = []
        for t in np.linspace(0, 1, (9, 7, 7, 7, 7)[level])[1:-1]:
            q = (1-t)*front[-1]+t*back[-1]
            arch = np.sin(np.pi*t)**.65
            q[:, 1] += arch*(.053-.015*u)
            q[:, 1] = np.maximum(q[:, 1], [_roof(tri, x, z)+.013 for x, _, z in q])
            bridge.append(q)
        pieces.append((shell([*front, *bridge, *reversed(back)], .0022),
                       'satin', '292441', 'fit'))

    # Opaque dance skirt all around; tulle is deliberately just the rear half.
    h = np.array([1.014, .975, .95, .90, .842])
    for start in (0, np.pi):
        a = np.linspace(start, start+np.pi, (24, 20, 16, 12, 9)[level])
        grid = [ring(y+.009*t*t*np.cos(a), a, .014+.009*t+.015*t*t)
                for t, y in zip(np.linspace(0, 1, len(h)), h)]
        pieces.append((shell(grid, .002), 'satin', '292441', 'skirt'))

    a = np.linspace(.44*np.pi, 1.56*np.pi, (37, 29, 23, 17, 13)[level])
    veil = []
    for t in np.linspace(0, 1, (9, 7, 6, 5, 3)[level]):
        rear = .5-.5*np.cos(a)
        y = 1.004-t*(.137+.098*rear)+.009*t*t*np.cos(8*a)
        veil.append(ring(y, a, .020 + (.067 + .016*np.cos(8*a))*t**1.25))
    pieces.append((shell(veil, .0014), 'organza', '6b688f', 'skirt'))

    # Short vanes radiate from the rear waist; a swept quadratic across each
    # feather gives it a spine and separate vanes without a rigid fan frame.
    grid = np.asarray(veil)
    for i, center in enumerate(np.pi+np.linspace(-1.14, 1.14, 5)):
        net = []
        for t, width in ((0, .028), (.32, .143), (.72, .113), (1, .009)):
            angle = center+.16*t*np.sin(center)+width*np.array([-1., 0., 1.])
            v = .004+(.52+.045*(i % 2))*t
            spine = np.array([0., 2.3, 0.])*np.sin(np.pi*t)
            net.append(np.stack([angle*140, np.full(3, v*200), spine], axis=1))
        vane = panel(net, level)
        # Transfer the flat cut to the actual sampled voile (including its
        # changing hip and flutes); a free Bezier chord tunnels through it.
        angle, v, relief = vane['p'].T
        angle, v = angle/.14, v/.2
        col = (angle-a[0])/(a[-1]-a[0])*(len(a)-1)
        row = v*(len(grid)-1)
        j, k = np.floor(col).astype(int), np.floor(row).astype(int)
        u, t = (col-j)[:, None], (row-k)[:, None]
        root = grid[k,j]*(1-u)+grid[k,j+1]*u
        hem = grid[k+1,j]*(1-u)+grid[k+1,j+1]*u
        du = (grid[k,j+1]-grid[k,j])*(1-t)+(grid[k+1,j+1]-grid[k+1,j])*t
        normal = np.cross(hem-root, du)
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        vane['p'] = (root*(1-t)+hem*t+normal*(.0055+.006*v-relief)[:,None]).astype('f')
        vane['n'] = _normals(vane['p'].astype(float), vane['f']).astype('f')
        pieces.append((vane, 'feather', ('252537', '3e4668', '534168')[i % 3], 'skirt'))
    return pieces
