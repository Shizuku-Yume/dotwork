"""034y | Black satin column, rear fan train and fingered opera gloves."""
import numpy as np

from atelier import shell
from blender_pattern import _section, _torso

# column (circumference, length), fan, gauntlet and digit sampling.
_CUT = ((63, 27, 45, 16, 26, 11, 12, 9), (53, 23, 39, 14, 22, 9, 10, 7),
        (43, 18, 31, 11, 18, 8, 9, 6), (29, 13, 23, 8, 14, 7, 7, 5),
        (17, 8, 13, 4, 10, 5, 5, 3))
_H = (.746, .84, .925, .958, 1.005, 1.055, 1.096, 1.146, 1.205, 1.23, 1.273)


def _princess_lines(body):
    p, f = np.asarray(body['p']), np.asarray(body['f'])
    if 'palette' in body and 'j' in body:
        # A lowered hand reaches below the crotch on a real body; drop all
        # arm-weighted triangles so a fist never joins the hem envelope.
        arm = np.array([n.rsplit('_', 1)[-1].startswith(
            ('Arm', 'Elbow', 'Wrist', 'Hand', 'Finger'))
                        for n in body['palette']])
        skin = (arm[body['j']] * body['w']).sum(1) > .5
        f = f[~skin[f].any(1)]
    tri = p[f]
    ref = [q for q in _section(tri, .865) if q[:, 0].min() < 0 < q[:, 0].max()]
    hip = None
    if ref:
        q = max(ref, key=lambda q: np.prod(np.ptp(q, axis=0)))
        hip = q[:, 0].min(), q[:, 0].max()
    measures = []
    for h in _H:
        pieces = _section(tri, h)
        central = [q for q in pieces if q[:, 0].min() < 0 < q[:, 0].max()]
        if central:
            # Above the axilla the section splits into separate throat and
            # nape walls; the collar needs the union envelope, not
            # whichever wall is widest.
            loop = np.concatenate(central)
        elif hip is not None and h < .95:
            # Below the crotch the legs section separately; the column
            # spans their convex support, not a single thigh.
            legs = [q for q in pieces if hip[0] <= q[:, 0].mean() <= hip[1]]
            loop = np.concatenate(legs) if legs else _torso(pieces, h)
        else:
            loop = _torso(pieces, h)
        if h > 1.18:
            loop = loop[np.abs(loop[:, 0]) < np.interp(h, (1.18, 1.23, 1.273), (.145, .144, .154))]
        if len(loop) < 5 or not loop[:, 0].min() < 0 < loop[:, 0].max():
            raise ValueError(f'034y: no central waist/bust block at {h}')
        measures.append((abs(loop[:, 0]).max(), loop[:, 1].min(), loop[:, 1].max()))
    return np.array(measures).T


def _bias(block, a, y):
    x, back, front = (np.interp(y, _H, v) for v in block)
    # Taper gently around both legs at the knee, then release a bell below it.
    knee = np.clip((.77-y)/.23, 0, 1)
    sweep = np.clip((.589-y)/.433, 0, 1.17)**1.22
    rear = np.maximum(-np.cos(a), 0)**2
    flute = .5 + .5*np.cos(10*a+.42)
    rx = x + .026 - .019*knee + sweep*(.080+.030*flute)
    rz = (front-back)/2 + .026 + .005*knee + sweep*(.069+.025*flute+.088*rear)
    return np.stack(np.broadcast_arrays(rx*np.sin(a), y, (front+back)/2+rz*np.cos(a)), -1)


def _column(block, c, r):
    u = np.linspace(0, 1, c)[None]
    a = -np.pi-.043 + u*(2*np.pi+.086)
    # Plunge at centre front and lower, gently curved back. No hard rim.
    top = 1.246 + .032*np.maximum(np.cos(a), 0)*np.sin(2*a)**2 - .039*np.maximum(-np.cos(a), 0)
    hem = .156 + .045*np.cos(a) + .011*np.cos(5*a)
    knots = np.stack(np.broadcast_arrays(top,np.minimum(top-.018,1.217),1.097,.946,.735,.581,.385,hem))[:,0]
    k = np.linspace(0, 7, r)[:, None]
    lo = np.minimum(k.astype(int),6)
    y = knots[lo[:,0]]*(1-(k-lo))+knots[lo[:,0]+1]*(k-lo)
    g = _bias(block, a, y)
    g[..., 2] -= .004*u**20
    return g


def _fan(block, c, r):
    # A rear godet sewn on a curved knee line. Its corners stay at the
    # side-back seams while its centre extends out and then down into a train.
    u = np.linspace(-1, 1, c)[None]
    t = np.linspace(0, 1, r)[:, None]
    a = np.pi + u*(.83+.43*t)
    y = (.632+.045*u**2)*(1-t) + (.081+.096*u**2)*t
    g = _bias(block, a, y)
    ridges = .5+.5*np.cos(5*np.pi*u)
    g[..., 0] += .038*u*t**1.35
    g[..., 2] -= .003 + .145*t**1.4*(1-.72*u**2) + .031*t*np.sin(np.pi*t*.8)*ridges
    return g


def _frame(side, station, up, depth):
    d = np.hypot(1, .93)
    return np.stack(np.broadcast_arrays(side*(station+.93*up/d),
                                        1.45-.93*station+up/d, -.019+depth), -1)


def _gauntlet(side, c, r, palm=None):
    a = np.linspace(-.025, 2*np.pi+.025, c)[None]
    t = np.linspace(0, 1, r)[:, None]
    # Rolled lip, wrist, and widened flattened palm. The glove is cut on
    # the lowered arm axis, not on world X.
    if palm is None:
        x = np.interp(t, (0,.27,.57,.77,1), (.283,.338,.422,.449,.475))
        h = np.interp(t, (0,.12,.38,.64,.81,1), (.052,.053,.050,.043,.035,.017))
        w = np.interp(t, (0,.14,.43,.67,.83,1), (.053,.052,.049,.043,.044,.042))
        return _frame(side, x, h*np.sin(a), w*np.cos(a))
    # On a measured hand the gauntlet continues past the wrist as a shaped
    # mitten whose sections enclose the real fan, thumb root included.
    px, pcu, pcd, ph, pw = palm
    x = np.interp(t, (0,.52,1), (.283,.449,px[-1]))
    h = np.interp(x, np.r_[.28,px], np.r_[.052,ph])
    w = np.interp(x, np.r_[.28,px], np.r_[.053,pw])
    uc = np.interp(x, np.r_[.28,px], np.r_[0.,pcu])
    dc = np.interp(x, np.r_[.28,px], np.r_[0.,pcd])
    return _frame(side, x, uc+h*np.sin(a), dc+w*np.cos(a))


def _digits(body, side):
    """Measure a real hand in arm-frame coordinates.

    Returns (palm, tracks): palm is a (axis, up centre, dep centre, h, w)
    table the gauntlet continues as a shaped mitten; tracks are five
    (axis, up, dep, radius) finger bundle splines in authored order.
    None on a body without arm-weighted geometry (the sizing mandrels in
    tests are not arm-skinned).
    """
    if 'palette' not in body or 'j' not in body or 'w' not in body:
        return None
    arm = np.array([n.rsplit('_', 1)[-1].startswith(
        ('Arm', 'Elbow', 'Wrist', 'Hand', 'Finger'))
                    for n in body['palette']])
    p = np.asarray(body['p'], float)
    if not arm.any() or len(p) != len(body['j']):
        return None
    w = (arm[body['j']] * body['w']).sum(1)
    sel = (w > .5) & (p[:, 0]*side > 0)
    d = np.hypot(1, .93)
    axis = (np.abs(p[sel,0]) - .93*(p[sel,1]-1.45)) / d**2
    keep = axis > .45
    if keep.sum() < 40:
        return None
    q = p[sel][keep]
    axis = axis[keep]
    up = (q[:,1]-1.45+.93*np.abs(q[:,0]))/d
    dep = q[:,2]+.019
    # A convex ellipse section cannot dip into the web valleys, so the palm
    # cover measures the full fan at each station, thumb root included.
    palm = []
    for s in np.arange(.462, .585, .011):
        band = np.abs(axis-s) < .012
        if band.sum() < 5:
            continue
        uu, dd = up[band], dep[band]
        cu, cd = np.median(uu), np.median(dd)
        palm.append((s, cu, cd, float(np.abs(uu-cu).max()),
                     float(np.abs(dd-cd).max())))
    if len(palm) < 2:
        return None
    palm = [np.asarray(col) for col in zip(*palm)]
    palm[3] = palm[3]*1.18+.004
    palm[4] = palm[4]*1.18+.004
    # The four fingers and the thumb separate in depth at the tip; 1-D
    # k-means seeded at the authored slots keeps the chart order stable.
    tips = dep[axis > .545]
    if len(tips) < 8:
        return palm, [None]*5
    centres = np.array([-.030, -.011, .010, .030, .09])
    for _ in range(30):
        assign = np.argmin(np.abs(tips[:,None]-centres[None]), axis=1)
        new = np.array([tips[assign == k].mean() if (assign == k).any()
                        else np.nan for k in range(5)])
        centres = np.where(np.isnan(new), centres, new)
    tracks = []
    assign = np.argmin(np.abs(dep[:,None]-centres[None]), axis=1)
    for k in range(5):
        own = assign == k
        if own.sum() < 8:
            tracks.append(None)
            continue
        stations = []
        # Each ring encloses the whole wedge assigned to this finger. A
        # tube can only exist once the finger's depth range separates from
        # its neighbours; before that the web joins them and any ring
        # around a single finger would cut the valley.
        for s in np.arange(.468, axis[own].max()+.001, .011):
            band = own & (np.abs(axis-s) < .009)
            if band.sum() < 3:
                continue
            lo, hi = dep[band].min(), dep[band].max()
            others = (~own) & (np.abs(axis-s) < .012)
            joined = others.any() and (
                (dep[others] > lo-.0015) & (dep[others] < hi+.0015)).any()
            uu, dd = up[band], dep[band]
            mu, md = np.median(uu), np.median(dd)
            stations.append((s, mu, md,
                             float(np.hypot(uu-mu, dd-md).max()), joined))
        joined_at = [i for i, st in enumerate(stations) if st[4]]
        if joined_at:
            stations = stations[max(joined_at)+1:]
        if len(stations) < 2:
            tracks.append(None)
            continue
        ax, hu, hd, hr, _ = map(np.asarray, zip(*stations))
        # The cap ring floats just past the dome tail; enclose the tail's
        # measured section so the cone clears the widening pad end.
        tail = own & (axis > ax[-1]-.008)
        if tail.sum() >= 3:
            tu, td = up[tail], dep[tail]
            tmu, tmd = np.median(tu), np.median(td)
            tr = float(np.hypot(tu-tmu, td-tmd).max())
            tip = axis[tail].max()
        else:
            tmu, tmd, tr, tip = hu[-1], hd[-1], hr[-1], ax[-1]
        ax = np.r_[ax, tip+.006]
        hu = np.r_[hu, tmu]
        hd = np.r_[hd, tmd]
        hr = np.r_[hr, tr]
        tracks.append((ax, hu, hd, hr+.004))
    return palm, tracks


def _finger(side, off, length, width, thumb, sectors, rows, line=None):
    # Fourchette cut in the hand frame. A dedicated disk chart closes each
    # rounded tip; no collapsed pole ring, unbounded UV or zero-area faces.
    a = np.linspace(0, 2*np.pi, sectors+1)
    sn, cs = np.sin(a), np.cos(a)
    t = np.linspace(0, 1, rows)[:, None]
    if line is None:
        x = (.446 if thumb else .468) + t*length
        z = off + t*(.023 if thumb else .09*off)
        radius = width*(1-.12*t)*np.sqrt(1-.92*t**3)
        up = -.003*t**2
    else:
        # A measured finger: follow the real bundle's centreline and
        # enclose its envelope instead of the nominal slot.
        ax, hu, hd, hr = line
        s = np.linspace(0, 1, len(ax))
        x = np.interp(t, s, ax)
        z = np.interp(t, s, hd)
        up = np.interp(t, s, hu)
        radius = np.interp(t, s, hr)
    p = _frame(side, x, up+radius*sn, z+radius*cs)
    # Analytic radial normal, bending forward at the fingertip.
    normal = _frame(side, .55*t**4, sn, cs) - _frame(side, 0, 0, 0)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    uv = np.stack(np.broadcast_arrays(.025+.72*a/(2*np.pi), .025+.95*t), -1)
    b = np.arange((rows-1)*(sectors+1)).reshape(-1, sectors+1)[:, :-1].ravel()
    faces = np.column_stack((b, b+1, b+sectors+2, b, b+sectors+2, b+sectors+1)).reshape(-1, 3)
    count = rows*(sectors+1)
    centre = _frame(side, x[-1,0]+.001, up[-1,0], z[-1,0])
    cap = np.column_stack((count+np.arange(sectors), count+np.arange(1,sectors+1),
                           np.full(sectors, count+sectors+1)))
    positions = np.vstack((p.reshape(-1,3), p[-1], centre))
    normals = np.vstack((normal.reshape(-1,3), np.tile(np.array([side,-.93,0])/np.hypot(1,.93), (sectors+2,1))))
    tex = np.vstack((uv.reshape(-1,2), np.column_stack((.865+.10*cs,.5+.10*sn)), (.865,.5)))
    f = np.vstack((faces,cap))
    # Orient the shaft and tip independently through both mirrored gloves.
    for group in (f[:len(faces)], f[len(faces):]):
        xyz = positions[group]
        if np.sum(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0])*normals[group[:,0]]) < 0:
            group[:] = group[:,::-1]
    return dict(p=positions.astype('f'), n=normals.astype('f'), uv=tex.astype('f'), f=f.astype('i'))


def build(body, level):
    c,r,fc,fr,gc,gr,ds,dr = _CUT[level]
    block = _princess_lines(body)
    pieces = [(shell(_column(block,c,r), .0019), 'satin', '22212B', 'dress'),
              (shell(_fan(block,fc,fr), .0023), 'satin', '292733', 'train')]
    for side in (-1, 1):
        hand = _digits(body, side)
        palm, digits = (None, [None]*5) if hand is None else hand
        pieces.append((shell(_gauntlet(side,gc,gr,palm), .0017), 'satin', '25242C', 'fit'))
        for k, (off, length, width, thumb) in enumerate(
                ((-.030,.049,.0088,False),(-.011,.060,.0095,False),
                 (.010,.067,.0096,False),(.030,.061,.009,False),
                 (.032,.042,.0105,True))):
            pieces.append((_finger(side,off,length,width,thumb,ds,dr,digits[k]),
                           'satin', '25242C', 'fit'))
    return pieces
