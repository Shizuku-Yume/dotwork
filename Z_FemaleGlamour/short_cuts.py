"""Topology-preserving cuts shared by the visible and shadow meshes."""
from __future__ import annotations

import numpy as np
from PIL import Image

import couture_materials
from light_outerwear import families

# PLAN's *enumerated* rows are authoritative: 17 / 33 / 9, not 18 / 33 / 8.
# Each pair is (audited lower boundary in metres, target front hem).
# For a skirtless outfit the target is the edge of an attached facing;
# ordinary, separable skirts are removed instead of folded into a belt.
BODY = {
    '010': (.01, .681), '023': (.35, .766), '023q': (.35, .766), '023y': (.14, .766),
    '039y': (.57, .886), '049': (.24, .909), '049y': (.33, .909),
    '050': (.26, .909), '050y': (.01, .909), '054': (.77, .873),
    '054y': (.45, .873), '090': (.60, .878), '090y': (.36, .878),
    '092': (.79, .825), '092y': (.75, .887), '114': (.62, .894), '114y': (.435, .894),
}
FITTED = {
    '021': (.23, .81), '021x': (.23, .81), '022y': (.08, .80),
    '025y': (.16, .81), '027': (.66, .82), '027y': (.71, .82),
    '031': (.10, .79), '031y': (.02, .79), '033': (.70, .82),
    '033y': (.14, .82), '034': (.16, .80), '034y': (.755, .80),
    '036': (.34, .83), '036y': (.78, .83), '037': (.03, .81),
    '037y': (.78, .81), '041': (.62, .81), '044': (.67, .81),
    '044y': (.23, .81), '048y': (.24, .82), '052': (.25, .82),
    '052y': (.02, .82), '091': (.10, .81), '091y': (.04, .81),
    '093': (.24, .82), '093y': (.43, .82), '097': (.686, .82),
    '097y': (.751, .82), '098': (.826, .81), '099': (.70, .82),
    '099y': (.75, .82), '100': (.03, .81), '163': (.66, .81),
}
SLIT = {
    '022': (.54, .76), '022e': (.54, .76), '022x': (.54, .76),
    '024': (.19, .64), '024y': (.01, .64), '107': (.21, .78),
    '107q': (.21, .78), '113': (.19, .68), '145': (.21, .78),
}
CUTS = BODY | FITTED | SLIT
if CUTS.keys() != couture_materials.ADULT_CODES or len(CUTS) != len(BODY)+len(FITTED)+len(SLIT):
    raise ValueError('Invalid or overlapping adult cuts')
RIBBONS = frozenset(('010', '023', '023q', '023y'))
DOUBLE = frozenset(('024', '024y', '107', '107q', '113'))
# Both garment and body sides of these native seams share one transform.
_OPENINGS = {'090': .792, '093': .710, '097y': .820,
             '114y': .810, '054y': .795, '027y': .805, '054': .797}
_PANEL = frozenset('Sk Ap Af Ab Us Me Bs Sb Sc As Sa Sd Se Sf Sh Ep'.split())


def _smooth(t):
    t = np.clip(t, 0., 1.)
    return t*t*(3.-2.*t)


def _arc(code, side):
    """A smooth angular rise, not a cut across triangle edges."""
    if code in SLIT:
        visible = abs(side) if code in DOUBLE else side
        return (.938-CUTS[code][1])*_smooth((visible-.78)/.214)**2
    if code in RIBBONS:
        return (.944-CUTS[code][1])*_smooth((abs(side)-.19)/.60)
    if code in BODY:
        return (.936-CUTS[code][1])*side**2
    if code in ('093', '093y'):
        return .015*side
    if code in ('021', '021x', '097', '097y', '098'):
        return .023*_smooth((side-.74)/.26)
    return .006*side**2


def _drape_113(points, lift, pivot):
    """Common projective section for the nested 113 drape and lining.

    Along a ray the distance below the waist is d/(1+k*d), times a
    positive angular term. Its derivative is positive, and the same scale
    multiplies *all* radii at a given height, preserving layer order.
    """
    low, hem = SLIT['113']
    x, y, z = points.T
    d = np.maximum(pivot-y, 0.)
    scale = 1/(1+d*(1/(pivot-hem)-1/(pivot-low)))
    lateral = (x/.165)**2
    radius2 = lateral+(z/.125)**2
    side2 = np.divide(lateral, radius2, out=np.zeros_like(x), where=radius2>0.)
    rise = lift*(.938-hem)/(pivot-hem)*side2
    x *= scale
    z *= scale
    y += d*(1-scale*(1-rise))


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


def skirt(points, code, *, lift=1., pivot=1.045):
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
    amount = _smooth(t/.32)
    # Maximum at the hip, gently smaller at the waist and lower edge.
    limit = .969 + .047*np.exp(-((raised-.911)/.081)**2)
    if code in BODY and code not in RIBBONS:
        limit *= .968
    excess = np.maximum(radius-limit, 0.)
    fitted = radius-excess+excess/(1.+9.*excess)
    ratio = np.divide(fitted, radius, out=np.ones_like(radius), where=radius>1e-9)
    factor = 1 + amount*(ratio-1)
    x *= factor
    z *= factor
    y[:] = raised


def bridge(points, code):
    """Retain a narrow waist overlap where the native Body has no waist."""
    base, pivot = {'010': (.674, 1.10), '049': (.94, 1.045)}[code]
    x, y, z = points.T
    t = np.maximum(0., (pivot-y)/(pivot-base))
    radius = np.hypot(x/.154, z/.119)
    excess = np.maximum(radius-1, 0.)
    scale = 1 - _smooth(t/.6)*np.divide(excess*.91, radius, out=np.zeros_like(x), where=radius>0)
    x *= scale
    z *= scale
    y += (.944-base)*t


def raise_opening(points, code):
    """Move the native leg opening and its matching edge together."""
    low = _OPENINGS[code]
    x, y, z = points.T
    side = _smooth((np.abs(x)-.014)/.141)
    back = _smooth((-z-.008)/.075)
    rise = .820 + side*(.087-.025*back)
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
    if arm or lo[1] > .966:
        return None
    # Some native lower layers are *also* called Dress. Recognize these
    # before testing skirt joints and never cut a long torso island in half.
    panel = (any(k.startswith(('Skirt', 'Apron')) for k in part)
             or bool(cloth & _PANEL) or '_Skirt' in name)
    width = max(abs(lo[0]), abs(hi[0]))
    if code == '031y':
        if 'Cl' in cloth:
            return 'hem'
        if 'St' in cloth or (limb and not panel and lo[1] < .2 and hip):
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
        # Four lining panels use Leg1/Leg2 rather than skirt pivots. Fit
        # them with the enclosing skirt, never treat them as bare shins.
        panel = True
    if code == '113' and panel and hi[1] < .25:
        # Free-standing turned strips end below the two long main panels;
        # compressing these extra layers into the slit created folded fans.
        return 'remove'
    if code in ('093', '093y') and 'Sl' in cloth:
        panel = True
    if panel:
        if code == '010' and hip and .60 < lo[1] < .72 and hi[1] > 1.04 and span[0] > .45:
            return 'bridge'
        if code == '049' and hip and lo[1] > .93 and hi[1] > 1.025 and span[0] > .25:
            return 'bridge'
        if code in RIBBONS:
            # Keep only the broad attached cloth. Free tassels, side fans
            # and stacked piping must not survive as floating fragments.
            if code == '010':
                keep = ('Sk' in cloth and span[0] > .39 and hi[1] > .97
                        and lo[1] < .35 and lo[2] < 0 < hi[2])
            elif code == '023y':
                keep = 'Sb' in cloth and span[0] > .48 and lo[1] < .3
            else:
                keep = 'Sk' in cloth and span[0] > .55 and hi[1] > .9
            return 'hem' if keep else 'remove'
        if code in BODY:
            if code == '092' and lo[1] >= .80 and width < .198 and span[0] > .26:
                # The innermost native facing is the only pelvis closure.
                return 'facing'
            if hi[1] > 1.125:
                # A one-piece bodice (notably 049/049y, 114) extends all
                # the way down. Fit its lower end; never discard the top.
                return 'facing'
            return 'remove'
        return 'hem'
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
