"""099y: pearl-front column under two long, open black-chiffon robe fronts."""
import numpy as np

from atelier import shell
from blender_pattern import _outline, _section

_HEIGHTS = np.array([.20, .32, .45, .58, .68, .76, .83, .88, .93, .99, 1.05,
                     1.10, 1.15, 1.20, 1.25, 1.30, 1.345])


def _form(body):
    """True figure outline, arms removed; the split legs count together."""
    arm = np.isin(body['j'], np.flatnonzero(
        [any(w in s for w in ('Arm', 'Wrist', 'Hand', 'Finger'))
         for s in body['palette']]))
    # Do not include the arms when choosing the waist; sleeve grain instead
    # follows the lowered arm.
    influence = (arm * body['w']).sum(1)
    triangles = body['p'][body['f'][influence[body['f']].mean(1) < .5]]
    angles = np.arange(64)*np.pi/32
    dirs = np.column_stack((np.sin(angles), np.cos(angles)))
    rings = []
    for h in _HEIGHTS:
        pieces = _section(triangles, h)
        top = max(np.prod(np.ptp(q, axis=0)) for q in pieces)
        ring = np.concatenate([q for q in pieces
                               if np.prod(np.ptp(q, axis=0)) >= .3*top])
        rings.append(_outline(ring, np.zeros(2), dirs, dirs @ dirs.T))
    radii = np.array(rings)

    def radius(y, a):
        row = np.interp(y, _HEIGHTS, np.arange(len(_HEIGHTS)))
        col = np.mod(a, 2*np.pi)*32/np.pi
        i = np.minimum(row.astype(int), len(_HEIGHTS)-2)
        j = col.astype(int) % 64
        u, v = col-np.floor(col), row-i
        lo = radii[i, j]*(1-u) + radii[i, (j+1) % 64]*u
        hi = radii[i+1, j]*(1-u) + radii[i+1, (j+1) % 64]*u
        return lo*(1-v) + hi*v
    return radius


def build(body, level):
    cols, rows, rc, sleeve = ((64,18,28,20), (54,16,24,17), (40,13,18,14),
                              (28,9,13,11), (17,6,8,8))[level]
    radius = _form(body)

    def column(a, y, ease):
        # Below the hips even a narrow slip needs a stride allowance.
        drop = np.maximum(.90-y, 0)
        r = radius(y, a)+ease+drop*(.096+.040*np.abs(np.cos(a)))
        return np.stack((r*np.sin(a), y, r*np.cos(a)), -1)

    a = np.linspace(np.pi+.02, -np.pi-.02, cols)[None, :]
    v = np.linspace(0, 1, rows)[:, None]
    v[np.rint(np.linspace(0, rows-1, 6)).astype(int), 0] = np.linspace(0, 1, 6)
    edge = 1.247+.022*np.cos(2*a)-.030*np.maximum(-np.cos(a), 0)**3
    # Cross the bust, waist and high hip at actual cutting stations. Even
    # the six-row distant mesh must not bridge straight across the chest.
    def lengthwise(top, hem):
        stations = np.array([0, .2, .4, .6, .8, 1])
        y = np.interp(v, stations, (1.29, 1.225, 1.108, .949, .69, .45))
        return (y+(top-1.29)*np.maximum(1-5*v, 0)
                + (np.minimum(1.225, top-.004)-1.225)*np.maximum(1-abs(5*v-1), 0)
                + (hem-.45)*np.maximum(5*v-4, 0))
    y = lengthwise(edge, .457+.022*np.cos(a))
    pieces = [(shell(column(a, y, .014), .0018), 'silk', '202126', 'dress')]

    # A tapered ivory plastron shows through the robe opening.
    q = np.linspace(1, -1, max(5, rc//2))[None, :]
    a = q*(.065+.70*(1-v)**1.6)
    y = (1-v)*(1.267+.003*np.cos(2*q))+v*1.009
    pieces.append((shell(column(a, y, .018), .0015), 'satin', 'f2ede2', 'fit'))

    def robe(s, u):
        # The fronts practically meet at the sash, then fly apart at the
        # knees. The upper edge scoops under each connected sleeve cap.
        lip = .43-.31*np.sin(np.pi*v)+.24*v
        a = s*(lip+(np.pi+.016-lip)*u)
        side = np.sin(a)**4
        shoulder = 1.333-.049*side-.024*np.maximum(-np.cos(a), 0)**2-.075*side**3
        hem = .263-.075*np.maximum(-np.cos(a), 0)+.120*(1-u)**2
        y = lengthwise(shoulder, hem)
        spread = .024+.095*v**2+.012*v*np.cos(5*a+1.7*v)
        cut = column(a, y, spread)
        # Under the dropped arm the front tucks in: the wall above the elbow
        # must leave the upper arm's own volume free.
        xcap = np.maximum((1.45-y)/.93-.058, .10)
        over = np.maximum(np.abs(cut[..., 0])-xcap, 0)
        cut[..., 0] -= np.sign(cut[..., 0])*.72*over
        cut[..., 2] -= .049*v**2
        return cut

    for s in (-1, 1):
        u = np.linspace(0, 1, rc)[None, :]
        pieces.append((shell(robe(s, u), .0013), 'chiffon', '25242d', 'dress'))
        # A narrow silk facing sits directly over the turned front edge.
        facing = robe(s, np.linspace(0, .046, 3)[None, :])
        facing[:, :, 0] += s*.0015
        facing[:, :, 2] += .0025
        pieces.append((shell(facing, .0011), 'satin', '45414a', 'dress'))

        # Elliptical cuts normal to the sloping arm. Slash the cuff on its
        # underside. The sleeve cap extends to the shoulder, not beyond it.
        a = np.linspace(np.pi+.02, -np.pi-.02, sleeve)[None, :]
        def sleeve_cut(t, extra=0):
            ydrop = np.sin(.5*np.pi*t)
            x = .154+.232*t+.011*t*t*np.cos(a)+.008*(1-t)**2*np.maximum(-np.cos(a), 0)
            r = .046+.011*ydrop+.020*t**3+extra
            # (0.93,1,0) lies perpendicular to the arm axis.
            return np.stack((s*(x+.681*r*np.cos(a)),
                             1.45-.93*x+.732*r*np.cos(a),
                             -.019+(.97*r)*np.sin(a)), -1)
        g = sleeve_cut(np.linspace(0, 1, max(4, rows//2))[:, None])
        pieces.append((shell(g, .0013), 'chiffon', '25242d', 'fit'))
        g = sleeve_cut(np.linspace(.918, 1, 2)[:, None], .0022)
        pieces.append((shell(g, .0014), 'satin', 'f2ede2', 'fit'))
    return pieces
