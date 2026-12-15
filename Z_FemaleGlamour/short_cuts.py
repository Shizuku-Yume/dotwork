"""Topology-preserving cuts shared by the visible and shadow meshes."""
from __future__ import annotations

import numpy as np
from PIL import Image

import couture_materials
from light_outerwear import families

# V2: source floor and finished centre, in metres. For a welded bodice
# measure its *own* floor, not that of a discarded train or outer apron.
BODY = {
    '010': (.674, .83), '022': (.54, .82), '022e': (.54, .82), '022x': (.54, .82),
    '022y': (.08, .82), '023': (.35, .82), '023q': (.35, .82), '023y': (.14, .82),
    '024': (.19, .82), '024y': (.01, .82), '025y': (.566, .83), '027': (.66, .82),
    '027y': (.71, .82), '031': (.10, .82), '031y': (.02, .82), '033': (.698, .83),
    '033y': (.14, .82), '036': (.922, .83), '036y': (.78, .83), '037': (.03, .82),
    '037y': (.787, .82), '039y': (.748, .83), '041': (.62, .83), '044': (.823, .82),
    '044y': (.23, .82), '048y': (.24, .82), '049': (.416, .83), '049y': (.456, .83),
    '050': (.26, .83), '050y': (.01, .83), '052': (.88, .82), '052y': (.02, .82),
    '054': (.775, .83), '054y': (.45, .83), '090': (.60, .82), '090y': (.36, .82),
    '091': (.922, .82), '091y': (.270, .82), '092': (.79, .825), '092y': (.75, .83),
    '097': (.686, .82), '097y': (.751, .82), '098': (.826, .83), '099': (.70, .82),
    '099y': (.75, .82), '100': (.03, .83), '113': (.625, .82), '114': (.74, .83),
    '114y': (.435, .83),
}
MICRO_SLIT = {
    '021': (.23, .81), '021x': (.23, .81), '034': (.161, .81), '034y': (.755, .81),
    '093': (.244, .82), '093y': (.429, .82), '107': (.209, .81), '107q': (.209, .81),
    '145': (.213, .80), '163': (.661, .80),
}
CUTS = BODY | MICRO_SLIT
if CUTS.keys() != couture_materials.ADULT_CODES or len(CUTS) != len(BODY)+len(MICRO_SLIT):
    raise ValueError('Invalid or overlapping adult cuts')
DOUBLE = frozenset(('107', '107q'))
PIVOT = 1.07
SIDE = .945

# Measured native pelvis >= 80 vertices (v2_rejection_audit). The actual
# full-graft flag is evaluated separately, per model, at generation time.
PELVIS_COVER = frozenset("""
022 022e 022x 022y 023 023q 023y 024 024y 027 027y 031 031y 033 033y 036 036y
037 037y 039y 044 044y 048y 054y 090 090y 092 092y 097 097y 098 099 099y 100
114 114y 163
""".split())
# Both garment and body sides of these native seams share one transform.
_OPENINGS = {'090': .792, '093': .710, '097y': .820,
             '114y': .810, '054y': .795, '027y': .805, '054': .797}
_PANEL = frozenset('Sk Ap Af Ab Us Me Bs Sb Sc As Sa Sd Se Sf Sh Ep'.split())


def _smooth(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3.-2.*t)


def _arc(code, side):
    """A smooth angular rise, not a cut across triangle edges."""
    rise = SIDE-CUTS[code][1]
    if code in MICRO_SLIT:
        visible = abs(side) if code in DOUBLE else side
        return rise*_smooth((visible-.73)/.26)**2
    return rise*side**2


def hourglass(y):
    """C1 contour in anatomical ellipse units. Flat tangents at each knot."""
    return .85 + .08*_smooth((y-.78)/.12) - .10*_smooth((y-.90)/.14)


def _fit(x, z, y, raised):
    # In (angle, y, radius) coordinates the Jacobian is triangular. The
    # radial slope above the contour is 1/(1+18*excess)^2, never zero.
    radius = np.hypot(x/.165, z/.125)
    excess = np.maximum(radius-hourglass(raised), 0.)
    fitted = radius-excess+excess/(1.+18.*excess)
    ratio = np.divide(fitted, radius, out=np.ones_like(radius), where=radius>0.)
    scale = 1 + _smooth((PIVOT-y)/.10)*(ratio-1)
    x *= scale
    z *= scale


def _drape_113(points, lift, pivot):
    """Common projective section for the nested 113 drape and lining.

    Along a ray the distance below the waist is d/(1+k*d), times a
    positive angular term. Its derivative is positive, and the same scale
    multiplies *all* radii at a given height, preserving layer order.
    """
    low, hem = BODY['113']
    x, y, z = points.T
    d = np.maximum(pivot-y, 0.)
    # A tall apron can put the common fixed plane at 1.36. Keep the
    # radial ratio at the surviving .625 m floor at 48%, independent of
    # that plane. Compensate in Y so the centre still ends at .820 m.
    fraction = .48
    scale = 1/(1+d*(1/fraction-1)/(pivot-low))
    lateral = (x/.165)**2
    radius2 = lateral+(z/.125)**2
    side2 = np.divide(lateral, radius2, out=np.zeros_like(x), where=radius2>0.)
    height = (pivot-hem-lift*(SIDE-hem)*side2)/(fraction*(pivot-low))
    x *= scale
    z *= scale
    y += d*(1-scale*height)


def slit_limit_113(points, faces, pivot):
    """Largest shared lift with positive signed area on every source face.

    Only Y varies with lift. The dot of the new and original area vectors
    is therefore affine in lift, even on a very coarse or pleated panel.
    Reserve 2% of each unslit projected area for float32 packing.
    """
    def normals(q):
        a, b, c = q[faces].transpose(1, 0, 2)
        return np.cross(b-a, c-a)

    source = points.astype('d')
    normal = normals(source)
    oriented = np.any(normal != 0, axis=1)

    def area(lift):
        q = source.copy()
        _drape_113(q, lift, pivot)
        return np.einsum('ij,ij->i', normal, normals(q))[oriented]

    base, goal = area(0.), area(1.)
    if np.any(base <= 0):
        raise ValueError('CD_113: inverted base drape')
    limit = goal < .02*base
    return np.min(.98*base[limit]/(base[limit]-goal[limit]), initial=1.)


def skirt(points, code, *, lift=1., pivot=PIVOT):
    """Map rays of the flared source to nested, fitted ellipses in place.

    Angle is unchanged. Height is strictly monotone on each ray (even at
    slit tips) and the soft radial limit has a positive derivative. The same
    world-space function applies at every detail level and shared UV seam.
    """
    if code == '113':
        _drape_113(points, lift, pivot)
        return
    low, hem = CUTS[code]
    x, y, z = points.T
    # Keep the waist anchored and don't snap vertices under a nominal hem
    # to a common plane: fine trim and turned hems must retain thickness.
    radius = np.hypot(x/.165, z/.125)
    side = np.divide(x/.165, radius, out=np.zeros_like(x), where=radius>1e-9)
    target = hem + _arc(code, side)
    t = np.maximum((pivot-y)/(pivot-low), 0.)
    raised = np.where(y < low, target+.055*(y-low), y + (target-low)*t)
    _fit(x, z, y, raised)
    y[:] = raised


def bridge(points, code):
    """Fit retained waistband/lining islands without moving their seams in Y."""
    if code not in CUTS:
        raise KeyError(code)
    x, y, z = points.T
    _fit(x, z, y, y)


def ankle_024y(points, code):
    """Take the native .236 m hose down to the .160 m ankle after untying
    the streamers. Keep the knee fixed and the axial derivative >= 1.
    """
    y = points[:, 1]
    y -= .087*_smooth((.46-y)/.22)


def raise_opening(points, code):
    """Move the native leg opening and its matching edge together."""
    low = _OPENINGS[code]
    x, y, z = points.T
    side = _smooth((np.abs(x)-.014)/.141)
    rise = .820 + side*(SIDE-.820)
    bottom, top = min(.745, low-.049), .989
    weight = np.clip(np.minimum((y-bottom)/(low-bottom), (top-y)/(top-low)), 0., 1.)
    y += (rise-low)*weight


def classify(code, name, points, joints, full):
    """Classify bound islands. Only replace legs under a real full graft."""
    if code not in CUTS:
        raise KeyError(code)
    lo, hi = points.min(0), points.max(0)
    span = hi-lo
    part, cloth = families(joints)
    limb = any(k.startswith(('Leg', 'Knee', 'Foot', 'Toe')) for k in part)
    arm = any(k.startswith(('Arm', 'Elbow', 'Hand', 'Finger')) for k in part)
    spine = any(k.startswith(('Spine', 'Bust')) for k in part)
    hip = 'Hip' in part
    if 'Body' in name or 'Gradation' in name:
        if full and hi[1] <= .974 and lo[1] < .81 and not arm and not spine:
            return 'remove'
        if not full and limb and code in _OPENINGS and not arm:
            return 'opening'
        return None
    width = max(abs(lo[0]), abs(hi[0]))
    bodice = spine and hip and hi[1] > 1.12 and lo[1] < 1.04 and width < .20
    if arm and not bodice:
        return None
    # Some native lower layers are *also* called Dress. Recognize these
    # before testing skirt joints and never cut a long torso island in half.
    if code == '097y' and '_Acc__Mat_CDAcc' in name and not hip:
        # The CD2 medallion chains were handled by light_outerwear.
        # An unrelated CD1__Ab accessory is not a dress apron.
        return None
    panel = (any(k.startswith(('Skirt', 'Apron')) for k in part)
             or bool(cloth & _PANEL) or '_Skirt' in name)
    if lo[1] >= 1.04:
        if code in BODY and panel and hi[1] <= 1.12 and (full or code in PELVIS_COVER):
            return 'remove'
        return None
    if code in BODY and hip and spine and lo[1] < .94 and hi[1] > 1.12 and not arm:
        panel = True  # some continuous lower bodices have no dedicated skirt bone
    if code in BODY and panel and hi[1] > 1.12:
        return 'hem' if code == '113' else 'facing'
    if code == '031y':
        if 'Cl' in cloth:
            panel = True
        if 'St' in cloth or (limb and not panel and lo[1] < .2 and hip):
            return 'remove'
    if code == '024y' and 'Ac' in cloth:
        return 'remove'
    if code == '054y' and cloth & {'El', 'Er', 'Fl', 'Fr'}:
        return 'remove'
    if code == '114' and cloth & {'Ba', 'Bb', 'Bc'}:
        return 'remove'
    if code in ('049', '049y') and cloth & {'Sp', 'Br', 'Rl', 'Rr'}:
        return 'remove'
    if code in ('010', '023', '023q', '023y') and hip and not spine and not panel:
        if lo[0] > .126 or hi[0] < -.126 or (width > .18 and span[1] < .14):
            return 'remove'
    if code == '023y' and hip and limb and lo[1] < .8 and span[0] > .24:
        panel = True
    if code == '036' and ((hip and limb and span[0] > .4) or cloth & {'Rl', 'Rr'}):
        panel = True
    if code == '036y' and hip and limb and .77 < lo[1] < .81 and hi[1] > .90:
        panel = True
    if code == '097' and hip and limb and not panel and .80 < lo[1] < .85:
        return 'remove'  # AC_814 carries the same lining on both variants
    if code == '036y' and 'Rf' in cloth:
        panel = True
    if code == '025y' and cloth & {'Lr', 'Rr'}:
        panel = True
    if code == '091' and hip and lo[1] < .8:
        panel = True
    if code == '098' and hip and width > .12 and lo[1] > .74 and span[0] > .19:
        panel = True
    if code == '034y' and hip and not limb and lo[1] < .8:
        panel = True
    if code == '027' and hip and not limb and lo[1] < .8:
        panel = True
    if code == '100' and (hip or spine) and limb and lo[1] < .62 and hi[1] > 1.01:
        # Four old apron linings use Leg1/Leg2. AC_835 has its own lining.
        panel = True
    if code in ('093', '093y') and 'Sl' in cloth:
        panel = True
    if panel:
        if code in MICRO_SLIT:
            return 'hem'
        if code == '092' and lo[1] >= .80 and width < .198 and span[0] > .26:
            # AC_803 is a partial leg, not a lining. These two native
            # panels are the only closure underneath the removable skirt.
            return 'brief'
        if hi[1] <= 1.12 and (full or code in PELVIS_COVER):
            return 'remove'
        # Preserve an under-covered native pelvis (054) or a welded shell.
        return 'hem' if code == '113' else 'facing'
    if full and not spine:
        if (limb and lo[1] < .815) or hi[1] < .73:
            return 'remove'
        if .79 < lo[1] < .85 and hi[1] < .99 and hip and span[0] > .2:
            return 'remove'  # same space is now occupied by the donor panels
    if hi[1] < .95 and limb and not spine:
        if (span[1] < .065 and lo[1] > .25) or (width > .172 and span[1] < .15):
            return 'remove'
        if .60 < lo[1] < .80 and hi[1] <= .865 and code in (
                '031', '044y', '090', '092y', '099y', '097y', '027y', '054y'):
            return 'remove'
    if not full and not spine and (limb or '_Pants' in name):
        if lo[1] < .69 and hi[1] < .975:
            return 'hose'
        if not hip and span[0] < .08 and .67 < lo[1] < .82:
            return 'remove'
    if not full and width < .217 and hi[1] <= 1.14 and lo[1] >= .69:
        if hip and limb and code in _OPENINGS:
            return 'brief'
        if hip and .785 < lo[1] < .869 and hi[1] > .90 and span[0] > .075:
            return 'brief'
        if '_Pants' in name:
            return 'brief'
    if not full and 'Shadow' in name and code in _OPENINGS and limb:
        return 'opening'
    if hi[1] > .74 and width < .40 and (not limb or hip or spine):
        if np.any(np.hypot(points[:, 0]/.165, points[:, 2]/.125) > 1.05):
            return 'bridge'
    return None


def _palette(bones, palette, available):
    """Rebind trailing pivots to their own roots only within FSHP limits."""
    index = {bones[b]: i for i, b in enumerate(palette[:256]) if b in available}
    remap = np.arange(256, dtype='u1')
    for name, i in index.items():
        if '__' in name and name[-1].isdigit() and name[-1] != '0':
            parent = name[:-1]+'0'
            if parent in index:
                remap[i] = index[parent]
            elif '__Sk_' in name and name[-2].isdigit():
                skirt = 'Jnt_C_Skirt'+chr(ord('D')+int(name[-2]))+'0'
                if skirt in index:
                    remap[i] = index[skirt]
    return remap


def save_panels(g, buf, bo, key, desc, image, touched):
    # Restore every untouched ASTC block rather than recompressing unrelated
    # costume art (including the evening bodice) a second time.
    start = desc['mip_offs'][0]
    saved = bytes(buf[start:start+desc['img_sz']])
    if desc['fmt'] >> 8 == 0x20:
        from wardrobe import inject_bc7
        inject_bc7(g, buf, desc, image)
        bw, bh = 4, 4
    else:
        g.bntx_inject_img(buf,bo,key,image,quality='-fast')
        bw,bh = g.ASTC_BLOCKS[desc['fmt']>>8]
    weights = Image.fromarray(touched.astype('u1')*255)
    for j,off in enumerate(desc['mip_offs']):
        w,h = max(1,image.width>>j),max(1,image.height>>j)
        block = weights.resize(((w+bw-1)//bw,(h+bh-1)//bh),Image.Resampling.BOX)
        flags = np.repeat(np.asarray(block)>0,16).astype('u1')
        layout = g.mip_block_height_log2(h,bh,desc['bh_log2'])
        keep = np.frombuffer(g.swizzle_sw2(flags.tobytes(),w,h,bw,bh,layout),'u1')==0
        prev = np.frombuffer(saved,'u1',len(keep),off-start)
        np.copyto(np.frombuffer(buf,'u1',len(keep),off),prev,where=keep)
