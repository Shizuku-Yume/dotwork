"""NumPy stocking albedo on sampled surfaces, in metres (Y up, +Z front).

Both skin and dye are native 0..255 RGB, not linear floats. No character,
preset, mesh, or texture is loaded. Input samples may be in any order.
"""
import numpy as np


def _ramp(x):
    t = np.clip(x, 0., 1.)
    return t*t*(3.-2.*t)


# Black 15/20D and white 20/30D use the optical anchors from hosiery.FIBRES.
# Other weights ramp between a sheer and a more tightly knit sample.
_DENSITY = {8: (.25, .12), 12: (.36, .17), 15: (.44, .20),
            20: (.56, .25), 30: (.69, .59), 40: (.79, .70)}
_MOTIFS = ('plain', 'seam', 'rose', 'feather', 'dot', 'star', 'rib', 'jacquard')


def _chart(x, y, z):
    # Centre line from Z_FemaleGlamour/hosiery.cylindrical. Mirror position,
    # never normals or a scene-wide projection, to register each leg's yarn.
    cx = np.interp(y, (.06, .32, .52, .75, .93), (.083, .087, .090, .091, .081))
    cz = np.interp(y, (.06, .32, .45, .52, .72, .93), (-.019, -.039, -.029, -.004, -.012, -.019))
    return np.arctan2(abs(x)-cx, z-cz)


def _figure(motif, a, y):
    # a=0 front, pi/2 outward, +/-pi at back, -pi/2 medial.
    # Seam is physically centred on the rear; no wrap discontinuity.
    if motif == 'seam':
        return .48*_ramp((.075-(np.pi-abs(a)))/.05)
    if motif == 'plain':
        return np.zeros_like(a)
    outer = _ramp((a-.08)/.38)*_ramp((2.95-a)/.38)
    # mm-scale repeats on the leg-local chart. Rows are staggered for
    # isolated figures; ribs and jacquard are continuous along the yarn.
    if motif == 'rib':
        detail = (.5+.5*np.cos(28*a))**6
    elif motif == 'jacquard':
        course = (y-.15)*110
        detail = (.5+.5*np.cos(15*a+course)*np.cos(15*a-course))**4
    elif motif == 'feather':
        t = (y-.12)/.11 % 1.
        u = (a-1.1-.27*np.sin(np.pi*t))/.37
        fan = _ramp((np.sin(np.pi*t)-abs(u))/.12)
        detail = fan*np.maximum(np.exp(-(u/.095)**2),
                                (.5+.5*np.cos(50*t-10*abs(u)))**4)
    else:
        row = (y-.14)/.063
        col = (a-1.18)/.81 - .5*np.floor(row+.5)
        u = (col-np.floor(col+.5))/.34
        v = (row-np.floor(row+.5))/.34
        radius = np.hypot(u, v)
        theta = np.arctan2(v, u)
        if motif == 'rose':
            # Five lobed petals around a curled centre.
            rim = .63 + .16*np.cos(5*theta)
            detail = np.maximum(np.exp(-((radius-rim)/.145)**2),
                                np.exp(-((radius-.28-.075*np.sin(3*theta))/.12)**2))
        elif motif == 'star':
            rim = .43 + .46*(.5+.5*np.cos(5*theta-np.pi/2))**2
            detail = _ramp((rim-radius)/.13)
        else:  # dot
            detail = _ramp((.46-radius)/.14)
    return .30*outer*detail


def _rgb(color, label):
    c = np.asarray(color, dtype=float)
    if c.shape != (3,) or not np.isfinite(c).all() or ((c < 0) | (c > 255)).any():
        raise ValueError(f'{label} must be one native RGB triple in 0..255')
    return c


def shade(xyz, normals, skin, *, denier=20, dye=(38, 32, 46), top=None,
          motif="plain", heel="french", side=0):
    """Return (N,3) uint8; side restricts ornament only, not the base knit.

    top=None is a full waist at Y=.96, otherwise top is the cuff height (m).
    Provide geometric shading normals; pass None for a cylindrical normal.
    """
    if denier not in _DENSITY or motif not in _MOTIFS or heel not in ('french', 'cuban', 'plain') or side not in (-1, 0, 1):
        raise ValueError('unsupported denier, motif, heel or side')
    end = .96 if top is None else float(top)
    if not np.isfinite(end) or end <= 0:
        raise ValueError('top must be a positive finite height in metres')
    skin, ink = _rgb(skin, 'skin'), _rgb(dye, 'dye')
    p = np.asarray(xyz, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError('xyz must contain finite (N,3) positions')
    x, y, z = p.T
    a = _chart(x, y, z)
    if normals is None:
        nx, ny, nz = np.sin(a), np.zeros_like(y), np.cos(a)
    else:
        n = np.asarray(normals, dtype=float)
        if n.shape != p.shape or not np.isfinite(n).all():
            raise ValueError('normals must match xyz')
        lengths = np.linalg.norm(n, axis=1)
        if (lengths == 0).any():
            raise ValueError('zero-length normal')
        nx, ny, nz = (n / lengths[:, None]).T
        # Hosiery's viewing term uses the horizontal projection, while the
        # vertical normal distinguishes soles from uppers at equal heights.
        h = np.hypot(nx, nz)
        nx = np.divide(nx*np.where(x < 0, -1., 1.), h, out=np.zeros_like(h), where=h>0)
        nz = np.divide(nz, h, out=np.ones_like(h), where=h>0)

    grazing = (1-np.clip(abs(nz), 0., 1.))**1.55
    light = _ramp((ink @ np.array([.2126, .7152, .0722])-100.)/135.)
    dark_op, white_op = _DENSITY[denier]
    density = dark_op*(1-light) + white_op*light
    # Thin stretched knee and gather more yarn at the ankle.
    density = density*(1-.13*np.exp(-((y-.48)/.042)**2))
    density += (1-density)*.13*np.exp(-((y-.105)/.030)**2)

    foot = _ramp((.12-y)/.055)
    toe = foot*_ramp((z-.070)/.025)
    sole = foot*_ramp((.040-y)/.023)*_ramp((-ny-.12)/.58)
    rear = _ramp((-.030-z)/.024)
    heel_cap = rear*_ramp((.091-y)/.048)
    if heel != 'plain':
        # Beyond the cap: triangular pointed French heel, or straight-sided
        # square-topped Cuban heel. Both connect to the sole at their root.
        height = .160 if heel == 'cuban' else .205
        taper = np.clip((height-y)/(height-.06), 0., 1.)
        width = .36 if heel == 'cuban' else .58*taper
        extension = _ramp((width-(np.pi-abs(a)))/.065)*_ramp((height-y)/.009)
        heel_cap = np.maximum(heel_cap, rear*extension)
    reinforcement = np.maximum.reduce([.49*toe, .35*sole, .50*heel_cap])
    density += (1-density)*reinforcement

    selected = np.ones_like(y, dtype=bool) if side == 0 else side*x > 0
    # Below the facing only. Fade before the legs join; never stamp the
    # centreline, even if a supplied normal happens to point outwards.
    field = _ramp((y-.085)/.038)*_ramp((min(end-.027, .82)-y)/.030)
    ornament = _figure(motif, a, y)*selected*field*_ramp((abs(x)-.01)/.018)
    density += (1-density)*ornament
    # A broader, flatter waistband and a narrower bound stocking welt.
    depth = end-y
    band_width = .041 if top is None else .023
    band = _ramp((band_width-depth)/.008)*_ramp(depth/.003)
    density += (1-density)*(.34 if top is None else .45)*band

    # Native hosiery uses gamma 2.2 byte RGB, a linear blend, neutral limb
    # extinction even for white yarn, then a narrow fibre lustre.
    opacity = density+(1-density)*.30*grazing
    linear = (skin/255.)**2.2*(1-opacity[:, None]) + (ink/255.)**2.2*opacity[:, None]
    rgb = 255.*linear**(1./2.2)*(1-.28*grazing[:, None])
    gloss = np.exp(-((nx-.265)/.115)**2)*np.maximum(nz, 0)
    rgb += (255-rgb)*((.04+.04*light)*gloss[:, None])
    # Contact is local to the top, including a soft change to bare color.
    cover = _ramp((depth+.003)/.006)
    contact = .05*np.exp(-((depth+.0025)/.0037)**2)
    bare = skin*(1-contact[:, None])
    result = bare+(rgb-bare)*cover[:, None]
    return np.clip(np.rint(result), 0, 255).astype(np.uint8)
