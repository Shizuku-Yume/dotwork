"""099: robe à la française, divided paniers and a fly-away waist bow."""
import numpy as np

from atelier import shell
from blender_bow import bow
from blender_pattern import _outline, _section

_YBLOCK = np.array([.90, .95, .975, 1.00, 1.025, 1.05, 1.10, 1.15, 1.20, 1.225, 1.255, 1.29])


def _form(body):
    """True torso outline, arms removed; split legs and shoulders stay joined."""
    arm = np.isin(body['j'], np.flatnonzero(
        [any(w in s for w in ('Arm', 'Wrist', 'Hand', 'Finger'))
         for s in body['palette']]))
    # Cut on the section rather than fitting to the wrists at waist height.
    influence = (arm * body['w']).sum(1)
    triangles = body['p'][body['f'][influence[body['f']].mean(1) < .5]]
    angles = np.arange(64)*np.pi/32
    dirs = np.column_stack((np.sin(angles), np.cos(angles)))
    rings = []
    for h in _YBLOCK:
        pieces = _section(triangles, h)
        top = max(np.prod(np.ptp(q, axis=0)) for q in pieces)
        ring = np.concatenate([q for q in pieces
                               if np.prod(np.ptp(q, axis=0)) >= .3*top])
        rings.append(_outline(ring, np.zeros(2), dirs, dirs @ dirs.T))
    radii = np.array(rings)

    def radius(y, a):
        row = np.interp(y, _YBLOCK, np.arange(len(_YBLOCK)))
        col = np.mod(a, 2*np.pi)*32/np.pi
        i = np.minimum(row.astype(int), len(_YBLOCK)-2)
        j = col.astype(int) % 64
        u, v = col-np.floor(col), row-i
        lo = radii[i, j]*(1-u) + radii[i, (j+1) % 64]*u
        hi = radii[i+1, j]*(1-u) + radii[i+1, (j+1) % 64]*u
        return lo*(1-v) + hi*v
    return radius


def build(body, level):
    circumference, drops, wings = ((61, 19, 20), (49, 15, 16), (37, 12, 13),
                                   (25, 9, 9), (15, 6, 5))[level]
    radius = _form(body)

    def corset(a, h, ease):
        r = radius(h, a) + ease
        return np.stack((r*np.sin(a), h, r*np.cos(a)), axis=-1)

    # Back lacing overlap. Keep the two bias points over the hip and a longer
    # centre front stomacher; the fan grows out of its own sewn front facing.
    a = np.linspace(np.pi+.025, -np.pi-.025, circumference)[None, :]
    t = np.linspace(0, 1, drops)[:, None]
    top = 1.245 + .013*np.cos(2*a) - .014*np.maximum(-np.cos(a), 0)
    bottom = 1.046 - .060*np.maximum(np.cos(a), 0)**5 - .011*np.cos(2*a)
    # Keep the bust and hollow waist in the low-resolution section layout.
    y = np.interp(t, np.linspace(0, 1, 6), (1.25, 1.224, 1.183, 1.116, 1.063, 1.024))
    y = y+(top-1.25)*np.maximum(1-5*t, 0)+(bottom-1.024)*np.maximum(5*t-4, 0)
    cut = corset(a, y, .011)
    pieces = [(shell(cut, .0022), 'brocade', 'f1e6d0', 'fit')]

    # The fan is a pleated fan-shaped inset, not a strip of painted trim.
    u = np.linspace(1, -1, (39, 31, 23, 15, 9)[level])[None, :]
    v = np.linspace(0, 1, max(5, drops//2))[:, None]
    arc = u*(.22+.90*v)
    lip = 1.266-.025*u*u+.010*np.cos(4*np.pi*u)
    y = np.interp(v, (0, .25, .5, .75, 1), (1.035, 1.112, 1.185, 1.225, 1.266))
    y = y+(lip-1.266)*np.maximum(4*v-3, 0)
    cut = corset(arc, y, .015+.010*v*(.5+.5*np.cos(4*np.pi*u)))
    pieces.append((shell(cut, .0018), 'silk', 'fff4df', 'fit'))

    # The petticoat and the pair of side pads are separate patterns. The
    # petticoat hangs below the pads; its front remains comparatively flat.
    b = np.sin(a)
    z = np.cos(a)
    rx = np.interp(t, (0, .18, .38, .76, 1), (0, .205, .255, .303, .328))
    rz = np.interp(t, (0, .18, .38, .76, 1), (0, .169, .181, .200, .215))
    pleat = 1 + .036*t*np.cos(10*a+.4)
    y = 1.028 - t*(.702+.044*np.maximum(-z, 0)**2)
    # Near the waistband the gathered ring must still clear the body's own
    # hip curve; below the yoke the styled flare takes over. The wall never
    # tucks inside the widest section above it, so chords keep clear.
    styled = np.hypot(rx*b, rz*z)*pleat
    need = radius(y, a)+.014
    need = np.maximum.reduce((np.roll(need, 1, 1), need, np.roll(need, -1, 1)))
    floor = np.maximum.accumulate(need, axis=0)
    r = np.maximum(styled, floor)
    cut = np.stack((b*r, y, z*r-.017*t), -1)
    pieces.append((shell(cut, .002), 'satin', 'e8d7bb', 'train'))

    # Left and right pocket hoops are represented by fabric volumes only.
    # Raised crest, gathered root and soft cutaway expose the apron between.
    for s in (-1, 1):
        u = np.linspace(-1, 1, wings)[None, :]
        v = np.linspace(0, 1, drops)[:, None]
        arc = s*(np.pi/2+u*(.78+.28*v))
        root = corset(arc, np.ones_like(arc)*1.038, .013)
        lobe = np.sin(np.pi*v)**.85
        bulge = (.110+.038*(1-u*u))*lobe + .079*v
        x = root[..., 0]+bulge*np.sin(arc)
        zcut = root[..., 2]+(.060*lobe+.065*v)*np.cos(arc)-.012*v
        y = 1.038-v*(.337-.110*u*u+.015*np.cos(2*np.pi*u))
        pieces.append((shell(np.stack((x, y, zcut), -1), .0023),
                       'brocade', 'f1e6d0', 'train'))

    pin = bow(level)
    # Turn the loops to the rear and flatten the knot against its anchor.
    anchor = corset(np.array([np.pi]), np.array([1.046]), .022)[0]
    pin['p'] = pin['p']*[-2.12, 2.12, -1.05]
    pin['n'] = pin['n']*[-1/2.12, 1/2.12, -1/1.05]
    # The hanging tails lie over the bustle, not straight down inside it.
    below = pin['p'][:, 1] < 0
    pin['p'][below, 2] += 1.42*pin['p'][below, 1]
    pin['n'][below, 1] -= 1.42*pin['n'][below, 2]
    pin['n'] /= np.linalg.norm(pin['n'], axis=1, keepdims=True)
    pin['p'] += anchor
    pieces.append((pin, 'silk', 'be8f79', 'Jnt_C_Hip'))
    return pieces
