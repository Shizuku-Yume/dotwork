"""025y: an adult royal-blue rose gown with a sweetheart and three train leaves."""
import numpy as np

from atelier import panel, shell
from blender_pattern import _outline, _section

_HEIGHTS = np.array([.91, .96, .985, 1.01, 1.035, 1.055, 1.10, 1.15, 1.20, 1.225, 1.27, 1.31])


def _form(body):
    """True torso outline, arms removed; split legs and shoulders stay joined."""
    arm = np.isin(body['j'], np.flatnonzero(
        [any(w in s for w in ('Arm', 'Wrist', 'Hand', 'Finger'))
         for s in body['palette']]))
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
    cols, rows, petals = ((58,17,41),(48,15,34),(37,12,28),(25,8,21),(16,5,15))[level]
    radius = _form(body)

    def block(y, a, allow):
        r = radius(y, a)+allow
        return np.stack((r*np.sin(a), y, r*np.cos(a)), -1)

    a = np.linspace(np.pi+.025, -np.pi-.025, cols)[None, :]
    v = np.linspace(0, 1, rows)[:, None]
    f = np.maximum(np.cos(a), 0)
    front = .052*np.exp(-((np.abs(a)-.58)/.36)**2)-.014*np.exp(-(a/.21)**2)
    top = 1.252+front-.027*np.maximum(-np.cos(a), 0)**3
    bottom = 1.018-.042*f**6+.008*np.sin(a)*f
    y = np.interp(v, (0, .25, .5, .75, 1), (1.27, 1.224, 1.169, 1.091, 1.035))
    y = (y + (top-1.27)*np.maximum(1-4*v, 0)
         + (np.minimum(top-.004, 1.224)-1.224)*np.maximum(1-abs(4*v-1), 0)
         + (bottom-1.035)*np.maximum(4*v-3, 0))
    pieces = [(shell(block(y, a, .014), .0022), 'velvet', '102866', 'fit')]

    # A continuous blue bell guards the front stride; the train is NOT an
    # extension of its hem. Distinct layers root at the rear waist below.
    v = np.interp(v, (0, .25, .5, .75, 1), (0, .103, .34, .65, 1))
    # Short, scalloped front rising into the hip; the layered waterfall
    # is confined to the rear, leaving the stocking tops and shoes visible.
    drop = .285 + .062*(1-np.cos(a)) + .021*np.cos(6*a)
    y = 1.042-v*drop
    rx = np.interp(v, [0, .36, .70, 1], [0, .185, .230, .272])
    rz = np.interp(v, [0, .36, .70, 1], [0, .154, .190, .226])
    flutes = 1+.052*v*np.cos(8*a+.7*v)
    # The gathered root follows the body; below the hips the bell takes over.
    # The wall keeps the widest section above it, so chords stay outside.
    ring = np.hypot(rx*np.sin(a), rz*np.cos(a))*flutes
    need = radius(y, a)+.014
    need = np.maximum.reduce((np.roll(need, 1, 1), need, np.roll(need, -1, 1)))
    floor = np.maximum.accumulate(need, axis=0)
    r = np.maximum(ring, floor)
    skirt = np.stack((r*np.sin(a), y, r*np.cos(a)-.035*v), -1)
    pieces.append((shell(skirt, .002), 'satin', '2453aa', 'skirt'))

    # Feather the independent side and centre layers at different heights.
    # Every control row has a real width, including the waterfall's tips.
    hip = radius(1.036, np.pi/2)+.008

    def rear(x, y):
        # The z of the body's rear wall along the ray reaching each point.
        a = np.arctan2(x, -1.)
        return radius(y, a)*np.cos(a)-.014

    for s in (-1, 1):
        slip = .018 if s == 1 else 0
        net = np.array([[(.72*hip, 1.041, rear(.72*hip, 1.041)),
                         (.99*hip, 1.034, rear(.99*hip, 1.034)),
                         (hip+.009, 1.02, rear(hip+.009, 1.02))],
                        [(.13, .82, -.202), (.227, .85, -.185), (.244, .85, -.067)],
                        [(.167, .51, -.300), (.316, .52, -.260), (.288, .54, -.108)],
                        [(.060, .163+slip, -.394), (.274, .203+slip, -.359),
                         (.352, .318, -.139)]])
        net[..., 0] *= s
        pieces.append((panel(net*1000, level, 2, 5), 'organza', '8babef', 'train'))

    net = np.array([[(-.069, 1.045, rear(-.069, 1.045)), (0, 1.058, rear(0, 1.058)-.006),
                     (.068, 1.044, rear(.068, 1.044))],
                    [(-.153, .818, -.168), (.013, .821, -.218), (.142, .803, -.180)],
                    [(-.221, .411, -.320), (.045, .382, -.396), (.196, .426, -.332)],
                    [(-.172, .165, -.445), (.056, .082, -.486), (.146, .142, -.449)]])
    pieces.append((panel(net*1000, level, 3, 8), 'organza', '406dcb', 'train'))

    # A continuous rolled bias strip on the left waist: the outer lip rises
    # and falls into five petals while the heart remains a tight spiral.
    anchor = block(np.array([1.059]), np.array([.68]), .015)[0]
    s = np.linspace(0, 1, petals)[None, :]
    t = np.linspace(0, 1, (7, 6, 5, 4, 3)[level])[:, None]
    turn = 2*np.pi*(.14+1.65*s)
    r = .004+.047*s + .013*t*(.35+.65*s)
    x = r*np.cos(turn)
    y = r*np.sin(turn)
    z = -.002 + .024*t + .006*t*s*np.cos(5*turn) + .012*s*s
    normal = np.array([np.sin(.68), 0, np.cos(.68)])
    tangent = np.array([np.cos(.68), 0, -np.sin(.68)])
    rose = anchor + x[..., None]*tangent+y[..., None]*[0, 1, 0]+z[..., None]*normal
    pieces.append((shell(rose, .0014), 'silk', '487cd0', 'fit'))
    return pieces
