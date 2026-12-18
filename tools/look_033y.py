"""033y · petrol peacock qipao: standing halter, bare back, two slit panels."""
import numpy as np

from atelier import panel, shell
from blender_pattern import _section
from couture_panels import _normals


_H = np.r_[np.array([.75, .85, .90, .95, 1., 1.025, 1.05, 1.075, 1.10,
               1.15, 1.20, 1.225, 1.25, 1.275, 1.30, 1.325, 1.35]), 1.37, 1.385, 1.40, 1.41, 1.425]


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
    block = _block(body, _H)
    tri = np.asarray(body['p'])[body['f']]
    # The straight skirt hangs from the full hip, not from the contour of
    # each knee. Increase ease if the two legs need a wider/deeper envelope.
    leg = []
    for y in (.16, .34, .52, .68):
        contours = [c for c in _section(tri, y) if abs(c[:, 0].mean()) < .195]
        if not contours:
            raise ValueError(f'No leg section at Y={y:.3f}')
        leg.append(np.concatenate(contours))
    legs = np.concatenate(leg)
    width = max(max(abs(legs[:, 0]))+.017, block[0, 0]+.004)
    front = max(legs[:, 1].max()+.034, .106)
    rear = min(legs[:, 1].min()-.034, -.115)

    def cloth(y, a, ease=.011):
        rx, rz, cz = [np.interp(y, _H, v) for v in block]
        hang = np.clip((.84-y)/.25, 0, 1)
        rx = rx*(1-hang)+width*hang
        rz = rz*(1-hang)+(front-rear)/2*hang
        cz = cz*(1-hang)+(front+rear)/2*hang
        s, c = np.sin(a), np.cos(a)
        power = 1-.32*hang
        return np.stack(np.broadcast_arrays(
            (rx+ease)*np.sign(s)*abs(s)**power, y,
            cz+(rz+ease)*np.sign(c)*abs(c)**power), -1)

    cols = (29, 23, 17, 11, 7)[level]
    u = np.linspace(-1, 1, cols)
    a = u*np.pi/2
    front_grid = []
    for y in (1.005, 1.05, 1.085, 1.15, 1.20, 1.225, 1.265, 1.30,
              1.35, 1.37, 1.385, 1.40):
        if level == 4 and y == 1.085:
            continue
        reach = np.interp(y, [1.005, 1.225, 1.30, 1.35, 1.37, 1.385, 1.40],
                          [np.pi/2, np.pi/2, 1.02, .65, .62, .75, np.pi/2])
        front_grid.append(cloth(y, u*reach))
    out = [(shell(front_grid, .0021), 'brocade', '195455', 'fit')]

    # The front armholes end at the same two side seams as the back scoop.
    rows = []
    for h in (1.005, 1.05, 1.085, 1.15, 1.20, 1.225):
        if level == 4 and h == 1.085:
            continue
        y = h-max(h-1.062, 0)*.91*np.cos(a)**1.35
        rows.append(cloth(y, np.pi-a))
    out.append((shell(rows, .0021), 'brocade', '195455', 'fit'))

    # An actual split mandarin stand, open at the throat; its lower front
    # seam is also the high edge of the bib. No disc or planar shoulder cap.
    theta = np.linspace(.025, 2*np.pi-.025, 2*cols-1)
    collar = [cloth(1.40+t*(.025-.009*np.maximum(np.cos(theta), 0)**12),
                    theta, .011+.001*t) for t in ((0, 1) if level == 4 else (0, .5, 1))]
    out.append((shell(collar, .0025), 'silk', '226668', 'fit'))

    for side in (0, 1):
        rows = []
        for y in (1.013, .98, .95, .90, .84, .75, .66, .54, .36, .16):
            if level == 4 and y in (.98, .66, .36):
                continue
            left = .23*np.clip((.54-y)/.38, 0, 1)
            right = .37*np.clip((.75-y)/.59, 0, 1)
            az = np.linspace(-np.pi/2+left, np.pi/2-right, cols)
            if side:
                az = np.pi-np.linspace(-np.pi/2+left, np.pi/2-right, cols)
            rows.append(cloth(y, az, .014))
        out.append((shell(rows, .0022), 'brocade', '195455', 'skirt'))

    # Three overlapping colours per ocellus, with its long quill included
    # in the outer cut. Follow the diagonal ON the fabric, not a flat decal.
    for root_y, ang in ((.58, .68), (.91, .92), (1.09, .57)):
        for start, span, breadth, dye, lift in (
                (0., 1., .31, '99a26f', .003),
                (.45, .47, .18, '409d9c', .009),
                (.57, .28, .090, '283b65', .015)):
            net = []
            for t, w in ((0, .035), (.49, .22 if start == 0 else 1.2),
                         (.76, 1.4), (1, .025)):
                v = start+span*t
                a0 = ang-.37*v+.09*np.sin(np.pi*v)
                az = a0+w*breadth*np.array([-1., 0., 1.])
                net.append(np.column_stack((az*100, np.full(3, 1000*(root_y+.139*v)),
                                            np.zeros(3))))
            # Cut on a flat tailoring chart, then lay the lined embroidery
            # on the local curvature. A free Bezier chord across the hip
            # would dip through the brocade between its control points.
            # Coarse levels sag ~7 mm between columns on the bust, so the
            # motif floats 8+ mm over the shell to stay clear of it.
            mesh = panel(net, level)
            angle, height, relief = mesh['p'].T
            mesh['p'] = cloth(height, angle*10, .019+lift+relief).astype('f')
            mesh['n'] = _normals(mesh['p'].astype(float), mesh['f']).astype('f')
            out.append((mesh, 'embroidery', dye,
                        'fit' if root_y > 1 else 'dress'))
    return out
