"""Edition-specific fitting for the continuous outfit and its sleeves."""
import numpy as np

import couture_materials as cm
import pattern_cut
from couture_materials import _bell, _step, _mix, _rgb


# Side suppression at the waist, depth through the rib cage, and roll of
# the upper facing, in mm. The same block is used for the shadow silhouette.
_BLOCKS = {
    '010': (4, 2, 1), '021': (7, 4, 3), '021x': (3, 2, 2),
    '022': (5, 5, 2), '022e': (6, 2, 4), '022x': (8, 6, 1), '022y': (2, 3, 3),
    '023': (6, 3, 1), '023q': (2, 1, 3), '023y': (4, 5, 2),
    '024': (3, -2, 1), '024y': (6, 1, 2), '025y': (2, 2, 4),
    '027': (1, 0, 2), '027y': (5, 2, 3), '031': (2, 5, 4), '031y': (4, 2, 2),
    '033': (6, 4, 2), '036': (2, 1, 2), '044': (4, 3, 1),
    '033y': (7, 3, 3), '034': (8, 4, 1), '034y': (3, 0, 4), '036y': (5, 1, 4),
    '037': (1, -3, 2), '037y': (4, -2, 1), '039y': (7, 1, 3), '041': (8, 3, 4),
    '044y': (3, 4, 2), '048y': (4, -1, 3), '049': (7, 6, 1), '049y': (5, 4, 4),
    '050': (6, 6, 3), '050y': (2, 0, 4), '052': (1, -2, 3), '052y': (3, -1, 2),
    '054': (4, 6, 4), '054y': (6, 4, 2), '090': (7, 5, 1), '090y': (2, 4, 3),
    '091': (4, 1, 4), '091y': (1, 3, 2), '092': (2, 5, 1), '092y': (6, 2, 3),
    '093': (5, 3, 4), '093y': (7, 4, 1), '097': (2, 2, 1), '097y': (5, 0, 3),
    '098': (3, 6, 2), '099': (1, 1, 1), '099y': (5, 3, 2), '100': (8, 5, 1),
    '107': (4, 0, 3), '107q': (6, 3, 2), '113': (7, 2, 1), '114': (3, 5, 2),
    '114y': (5, 6, 3), '145': (2, 3, 4), '163': (4, 4, 1),
}

# Signed side (0 = pair), top in metres, slope, ground and stitched motif.
# 022 keeps its single-shoulder cut and has no additional arm piece.
GLOVES = {
    '022e': ( 0, .229, -.28, '302032', 'spire'),
    '023q': ( 1, .354,  .46, '801a30', 'fold'),
    '025y': ( 0, .323, -.35, 'b5d7f0', 'spire'),
    '033y': ( 0, .389, -.22, '501c25', 'fold'),
    '039y': ( 0, .266, -.29, '311b48', 'rose'),
    '044y': (-1, .345, -.43, '16352f', 'spire'),
    '049':  (-1, .240,  .61, '20131d', 'rose'),
    '054':  ( 1, .231, -.32, '730f26', 'fold'),
    '090y': ( 1, .248, -.46, '392042', 'plume'),
    '097y': (-1, .302,  .22, '4f1830', 'plume'),
    '099':  ( 0, .278,  .15, 'ded9ea', 'fold'),
    '100':  (-1, .231, -.22, '231622', 'spire'),
    '163':  ( 0, .398, -.25, 'e4cfc1', 'rose'),
}

# side, pattern, root, hem, +X hem offset for unequal pairs, bias (mm),
# radial ease and dye. Dimensions refer to |X| in the original textile chart.
SLEEVES = {
    '010':  ( 0, 'cap',     204, 277,    0,   6, .70, 'f2dfce'),
    '021':  ( 0, 'fan',     210, 404,    0,  -8, .94, '291738'),
    '021x': ( 1, 'slash',   215, 345,    0, -41, .79, '352049'),
    '022x': ( 1, 'wing',    204, 381,    0, -21, 1.1, '2b1d37'),
    '022y': ( 0, 'slash',   221, 405, -115,  26, .66, '231a28'),
    '023':  (-1, 'flounce', 216, 399,    0,  17, 1.1, 'b1162c'),
    '023y': ( 0, 'flounce', 203, 325,    0,   5, .94, 'c22238'),
    '024':  ( 0, 'lantern', 221, 365,    0,  -9, .68, 'e2ddd6'),
    '024y': (-1, 'slash',   207, 403,    0,  36, .81, '332336'),
    '027':  ( 0, 'bell',    208, 438,    0,   4, 1.2, '231d2a'),
    '027y': ( 0, 'petal',   215, 358,    0, -11, .93, '331c34'),
    '031':  ( 1, 'puff',    216, 359,    0,   7, .95, 'af87c7'),
    '031y': (-1, 'petal',   210, 315,    0,  17, .82, '50265c'),
    '034':  ( 0, 'tailor',  201, 421,    0,   9, .43, '451727'),
    '034y': ( 0, 'cap',     229, 314,    0, -12, .55, 'f3e6df'),
    '036y': ( 1, 'bishop',  210, 428,    0, -10, .87, '571832'),
    '037':  ( 0, 'puff',    202, 302,    0,  -5, .68, 'd2b8de'),
    '037y': ( 0, 'twist',   222, 301,  117, -14, .77, 'dab6db'),
    '041':  ( 0, 'lantern', 206, 320,    0,   7, .91, '441631'),
    '048y': ( 1, 'petal',   222, 391,    0,  14, .75, '164037'),
    '049y': ( 0, 'flounce', 212, 365,  -76, -17, .80, '821630'),
    '050':  ( 0, 'twist',   205, 373,    0,  18, .76, '193678'),
    '050y': ( 0, 'tailor',  219, 333,    0,  -3, .56, 'e1e6ef'),
    '052':  ( 0, 'puff',    199, 377,    0,  -4, 1.1, 'd3deef'),
    '052y': (-1, 'fan',     218, 342,    0,  12, .85, 'adcdea'),
    '054y': (-1, 'fan',     209, 409,    0, -18, 1.0, '701730'),
    '090':  ( 0, 'petal',   204, 421,    0,  -4, 1.0, '371847'),
    '091':  ( 0, 'petal',   204, 312,   84,  11, 1.1, 'a12042'),
    '091y': ( 0, 'flounce', 226, 426,    0,   8, .99, 'ead7ce'),
    '092':  ( 0, 'slash',   217, 338,    0,  35, .57, '192553'),
    '092y': ( 1, 'bell',    227, 382,    0, -23, .98, '142146'),
    '093':  (-1, 'puff',    206, 325,    0,  18, .89, '791833'),
    '093y': ( 0, 'twist',   210, 429,  -84,  12, 1.0, '9d2148'),
    '097':  (-1, 'wing',    210, 310,    0,  16, .76, '421423'),
    '098':  ( 0, 'bishop',  214, 346,   79,  15, .90, 'aa3821'),
    '099y': ( 1, 'fan',     201, 310,    0, -10, .73, 'd4d7e3'),
    '107':  ( 0, 'lantern', 212, 416,    0,  -3, .97, '85111f'),
    '107q': (-1, 'wing',    219, 424,    0,  13, 1.0, '8c1c20'),
    '113':  ( 1, 'wing',    211, 408,    0,   8, .83, '105a48'),
    '114':  (-1, 'tailor',  216, 410,    0, -23, .55, '261b2b'),
    '114y': ( 1, 'slash',   218, 411,    0, -38, .91, '31172c'),
    '145':  ( 0, 'bishop',  201, 432,    0,  -5, 1.1, '392146'),
}


def _angle(p):
    # Resolve the transverse direction in the sloping sleeve's own frame.
    x, y, z = p.T
    return np.arctan2(y+.91*abs(x)-1.45, 1.352*(z+.019))


def _sleeve(code, p):
    side, shape, start, end, offset, bias, _, _ = SLEEVES[code]
    x = p[:, 0]
    u = side*x if side else abs(x)
    a = _angle(p)
    sweep = bias*np.cos(a)
    hem = end + sweep
    hem[x > 0] += offset
    if shape == 'petal':
        hem += 11*np.cos(3*a-.6)
    elif shape == 'flounce':
        hem += 6*np.cos(5*a+.5)
    elif shape == 'wing':
        hem += 17*np.sin(a) + 9*np.cos(2*a+.4)
    elif shape == 'fan':
        hem += 8*np.cos(4*a)
    elif shape == 'cap':
        hem -= 14*np.sin(a)
    elif shape == 'twist':
        hem += 10*np.sin(2*a+.8)
    root = start - .28*sweep - 4*np.sin(a)
    return u-root*.001, hem*.001-u


def _drape(shape, a, t):
    """Profile and fold crest in the same coordinates for mesh and atlas."""
    if shape == 'cap':         # short, top-heavy scallop
        width = _bell(t-.43, .32)*(.72+.28*np.sin(a))
        phase = 3*a-.6
    elif shape == 'puff':      # high gathered crown and narrow return
        width = _bell(t-.29, .27)
        phase = 7*a+1.4*t
    elif shape == 'bishop':    # low bloused fullness tucked into a long cuff
        width = (.24+.83*_bell(t-.68, .235))*(1-.24*np.sin(a))*_step(.86-t, .18)
        phase = 4*a-1.6*t
    elif shape == 'bell':      # broad open flare, not a second shoulder puff
        width = .12+.96*t**2
        phase = 5*a
    elif shape == 'petal':     # three flutes run into the three long tips
        width = .18+.82*_bell(t-.69, .38)
        phase = 3*a-.6
    elif shape == 'flounce':   # narrow stem, two successive gathered falls
        width = .10+.48*_bell(t-.52, .12)+.92*_bell(t-.84, .13)
        phase = 5*a+.5
    elif shape == 'fan':
        width = (.16+.85*t)*(.75+.25*np.cos(a))
        phase = 4*a
    elif shape == 'wing':      # a lifted ridge and a flat underside
        width = (.12+.93*_bell(t-.51, .32))*(.64+.45*np.sin(a))
        phase = 3*a+1.9*t
    elif shape == 'twist':
        width = .33+.45*np.sin(np.pi*t)
        phase = 3*a-8*t
    elif shape == 'lantern':   # two rounded tiers with a pinched waist
        width = .94*_bell(t-.28, .17)+.84*_bell(t-.69, .19)
        phase = 6*a+.65*np.cos(np.pi*t)
    elif shape == 'slash':
        width = (.31+.57*t)*(.73+.36*np.cos(a-2*t))
        phase = 2*a-3*t
    elif shape == 'tailor':    # narrow column with a cut-back facing
        width = .38+.33*_step(.37-t, .3)+.61*_bell(t-.81, .085)
        phase = 2*a
    else:
        raise ValueError(shape)
    crest = .5+.5*np.cos(phase)
    return width*(.63+.37*crest), crest


def _distance(code, p):
    side, start, slope, _, motif = GLOVES[code]
    x, _, z = p.T
    across = .040*np.tanh((z+.019)/.040)
    edge = start + slope*across
    if motif == 'spire':
        edge -= .017*_bell(across-.012, .013)
    elif motif == 'rose':
        edge += .006*np.cos(across*178)
    elif motif == 'plume':
        edge += .010*np.sin(across*90)
    return (abs(x) if not side else side*x) - edge


def _fold(code, p):
    # Stay in a plane normal to the sloping axis. Ease fades to zero on
    # both sewn edges, including the cutter's 0.55 mm corner snap.
    x, y, z = p.T
    if code in SLEEVES:
        d, e = _sleeve(code, p)
        width, _ = _drape(SLEEVES[code][1], _angle(p), np.clip(d/(d+e), 0, 1))
        lift = SLEEVES[code][-2]*width*_step(np.minimum(d, e)-.014, .026)
    else:
        d = _distance(code, p)
        lift = .09*_step(d-.006, .010)*_bell(d-.015, .011)
    # 1.8281 = 1 + .91**2, the squared length of the axial direction.
    h = (y+.91*abs(x)-1.45)/1.8281
    if code in SLEEVES:
        # Ease the diagonal displacement into the X allowance without
        # flattening a fold against an axis-aligned clipping plane.
        room = np.where(h > 0, .459-abs(x), abs(x)-.186)
        lift *= room / np.hypot(room, .91*lift*h)
    return np.column_stack((x+np.sign(x)*.91*lift*h, y+lift*h, z+lift*(z+.019)))


def _seam_ease(q, moved, faces):
    # Two vertices of a clipped triangle can be pinned to the same hem.
    # Along the remaining corner's displacement, the signed projected
    # area is linear. Keep at least a third, even on a very coarse chart.
    pinned = np.all(q == moved, axis=1)
    rim = faces[pinned[faces].sum(axis=1) == 2]
    a, b, c = q[rim].transpose(1, 0, 2)
    old = np.cross(b-a, c-a)
    a, b, c = moved[rim].transpose(1, 0, 2)
    change = old-np.cross(b-a, c-a)
    # Preserve both the face's orientation and its outward projection.
    x, y, z = q[rim].mean(axis=1).T
    h = (y+.91*abs(x)-1.45)/1.8281
    outward = np.column_stack((np.sign(x)*.91*h, h, z+.019))
    # One physical corner can appear in two different UV charts.
    _, weld = np.unique(q, axis=0, return_inverse=True)
    limit = np.ones(len(q), q.dtype)
    corner = rim[~pinned[rim]]
    for view in (old, outward):
        loss = np.sum(view*change, axis=1)
        budget = (2/3)*np.sum(view*old, axis=1)
        tight = (budget > 0) & (loss > budget)
        np.minimum.at(limit, weld[corner[tight]], budget[tight]/loss[tight])
    return limit[weld, None]


def cut(code, level):
    mesh, skin, cloth = pattern_cut.cut(code, level)
    if code in SLEEVES:
        # Intersect separately: one coarse edge can cross both ends.
        def inside(p):
            return _sleeve(code, p)[0]

        def outside(p):
            return _sleeve(code, p)[1]

        mesh, arm, skin = pattern_cut._split(mesh, skin, inside(mesh[0]), inside)
        mesh, piece, hand = pattern_cut._split(mesh, arm, outside(mesh[0]), outside)
        skin = np.vstack((skin, hand))
    elif code in GLOVES:
        def field(p):
            return _distance(code, p)

        mesh, piece, skin = pattern_cut._split(mesh, skin, field(mesh[0]), field)
    else:
        return mesh, skin, cloth

    p, n, _, _, _, _, tangent, _ = mesh
    # No duplicate hand, new draw or extra shell. Transport each chart's
    # frame with the fold rather than leaving the old cylindrical lighting.
    v = np.unique(piece)
    q = p[v]
    formed = _fold(code, q)
    ease = _seam_ease(q, formed, np.searchsorted(v, piece))
    moving = np.any(q != formed, axis=1)
    v, q, formed, ease = v[moving], q[moving], formed[moving], ease[moving]
    t = tangent[v]
    b = np.cross(n[v], t)

    def along(direction):
        delta = .0001*direction
        change = _fold(code, q+delta)-_fold(code, q-delta)
        return 2*delta + ease*(change-2*delta)

    dt = along(t)
    normal = np.cross(dt, along(b))
    n[v] = normal / np.linalg.norm(normal, axis=1, keepdims=True)
    tangent[v] = dt / np.linalg.norm(dt, axis=1, keepdims=True)
    p[v] = q + ease*(formed-q)
    return mesh, skin, np.vstack((cloth, piece))


def arm_fabric(code, p):
    a = _angle(p)
    trim = _rgb(cm._LOOKS[code].trim)
    if code in SLEEVES:
        d, e = _sleeve(code, p)
        t = np.clip(d/(d+e), 0, 1)
        shape, dye = SLEEVES[code][1], SLEEVES[code][-1]
        width, crest = _drape(shape, a, t)
        # Raising the facing on the shaped edge keeps the embroidered
        # points and the scallops aligned with the actual cut.
        binding = _bell(e-.004, .0024)
        root = _bell(d-.004, .0018)
        braid = _bell(e-.014+.006*crest, .0019)*crest
        stitch = np.maximum(.60*root, np.maximum(binding, braid))
        cloth = _rgb(dye)*(.73+.22*crest+.09*width)[:, None] + 15*crest[:, None]**4
        return cm._bytes(_mix(cloth, trim, .84*stitch)), .46*stitch+.32*crest

    _, _, _, ground, motif = GLOVES[code]
    d = _distance(code, p)
    yarn = np.sin(3*a+65*d)
    if motif == 'spire':
        # Nested lancets along the grain.
        stitch = _bell(abs(np.sin(4*a))-.7*np.cos(94*d), .16)
    elif motif == 'fold':
        stitch = _bell(np.sin(3*a+6*abs(np.sin(31*d))), .23)
    elif motif == 'rose':
        bud = np.hypot(np.sin(3*a), np.sin(46*d))
        stitch = _bell(bud-.42, .14)
    elif motif == 'plume':
        stem = a-.5*np.sin(29*d)
        stitch = np.maximum(_bell(np.sin(stem), .10),
                            _bell(np.sin(86*d-4*abs(np.sin(stem))), .21)*_bell(np.sin(stem), .5))
    else:
        raise ValueError(motif)
    shine = .08*(1+np.cos(2*a-.8))+.035*(1+yarn)
    main = _rgb(ground)
    silk = main + (255-main)*shine[:, None]
    thread = np.maximum(.80*_bell(d-.005, .002), (.33+.33*_bell(d-.03, .025))*stitch)
    return cm._bytes(_mix(silk, trim, thread)), .68*thread+.27*shine


def fit(code, p):
    """Warp both sides of every cut identically without moving the skirt joint."""
    waist, depth, roll = _BLOCKS[code]
    v = np.flatnonzero((p[:,1]>1.) & (p[:,1]<1.36) & (abs(p[:,0])<.16))
    x,y,z = p[v].T
    u = abs(x)
    fall = _step(.142-u,.036)*_step(y-1.025,.05)*_step(1.325-y,.07)
    pinch = waist*.001*_bell(y-1.068,.073)*fall
    p[v,0] -= x/.12*pinch
    p[v,2] -= z/.135*pinch
    panel = _bell(u-.068,.051)*_step(z-.036,.070)*fall
    p[v,2] += .001*panel*(depth*_bell(y-1.199,.069)+roll*_bell(y-1.254,.029))
