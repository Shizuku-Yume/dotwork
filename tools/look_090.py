"""090 · Nocturne. Independent velvet basque, organza bells and split bat tails."""
import numpy as np

from atelier import shell


# Rows/columns on each cutting grid. Keep the wing notch and the bell mouth
# in the pattern at every resolution, rather than removing pieces at distance.
_SIZES = [
    ((14, 65), (10, 49), (10, 39), (13, 25), (10, 33)),
    ((12, 49), (9, 37), (9, 33), (11, 21), (9, 25)),
    ((9, 37), (7, 29), (7, 23), (8, 17), (7, 21)),
    ((7, 25), (5, 21), (6, 17), (6, 11), (5, 13)),
    ((7, 17), (5, 17), (4, 11), (4, 7), (4, 9)),
]
_VELVET = ('velvet', '211925')
_RED = ('satin', '9e233e')
_WING = ('velvet', '382132')
_BELL = ('organza', '35243d')


def _measure(body):
    # Only garment-bearing sections; hands/arms cross these planes in A-pose.
    arm = np.array([any(k in str(n).lower() for k in ('arm', 'hand', 'finger',
                    'thumb', 'wrist', 'elbow')) for n in body['palette']])
    torso = (arm[body['j']] * body['w']).sum(1) < .5
    faces = body['f'][torso[body['f']].all(axis=1)]
    a = np.asarray(body['p'])[faces]
    b = np.roll(a, -1, axis=1)
    heights = np.array([.75, .82, .90, .95, 1., 1.05, 1.10, 1.15, 1.20, 1.225, 1.26, 1.30])
    bounds = []
    for h in heights:
        hit = (a[..., 1] < h) != (b[..., 1] < h)
        v, d = a[hit], b[hit] - a[hit]
        p = v + d * ((h-v[:, 1]) / d[:, 1])[:, None]
        bounds.append([p[:, 0].min(), p[:, 0].max(), p[:, 2].min(), p[:, 2].max()])
    bounds = np.array(bounds)
    def outline(angle, y, ease):
        x0, x1, z0, z1 = (np.interp(y, heights, col) for col in bounds.T)
        return np.stack(np.broadcast_arrays((x1+x0)/2 + ((x1-x0)/2+ease)*np.sin(angle),
                         y, (z1+z0)/2 + ((z1-z0)/2+ease)*np.cos(angle)), axis=-1)
    return outline


def _cut(size, begin, end):
    return (np.linspace(0, 1, size[0])[:, None],
            np.linspace(begin, end, size[1])[None, :])


def _bodice(size, outline):
    # Bone-shaped twin neckline peaks, low open rear and pointed front basque.
    t, a = _cut(size, -np.pi+.042, np.pi-.042)
    theta = np.abs(a)
    neck = np.interp(theta, [0, .46, 1.05, 1.65, 2.48, np.pi],
                     [1.239, 1.274, 1.243, 1.200, 1.213, 1.172])
    waist = np.interp(theta, [0, .60, 1.65, np.pi], [.974, 1.038, 1.052, 1.016])
    y = waist + t*(neck-waist)
    shaping = .0018*np.cos(8*a) + .003*(1-t)**3
    return shell(outline(a, y, .014+shaping), .0024)


def _skirts(lining_size, apron_size, wing_size, outline):
    # A blood-red underskirt lines the open tail. Its front is inset behind
    # the velvet chevron and its back is visible between the two wing tips.
    t, a = _cut(lining_size, -np.pi+.008, np.pi-.008)
    hem = .844 - .073*np.abs(np.sin(a/2)) - .044*np.sin(a/2)**2
    y = 1.043 - .093*np.minimum(2*t, 1) - (.95-hem)*np.maximum(2*t-1, 0)
    hip = np.exp(-((y-.91)/.085)**2)*np.sin(2*a)**2
    ease = .018 + .016*hip + t**2*(.022 + .006*np.cos(9*a))
    yield shell(outline(a, y, ease), .0015), *_RED, 'skirt'

    t, a = _cut(apron_size, -1.97, 1.97)
    cut = np.interp(abs(a), [0, .58, 1.28, 1.97], [.865, .795, .764, .716])
    y = 1.034 + t*(cut-1.034)
    hip = np.exp(-((y-.91)/.085)**2)*np.sin(2*a)**2
    ease = .019 + .020*hip + t**2*(.036 + .006*np.cos(7*a))
    yield shell(outline(a, y, ease), .002), *_VELVET, 'skirt'

    for side in (-1, 1):
        # Radial gores sewn at the back waist. Scalloped flight edge is cut
        # across the grain: split centre, two long points and a side spur.
        t, u = _cut(wing_size, 0, 1)
        marks = np.arange(7)/6
        u = np.interp(np.arange(u.size), np.rint(marks*(u.size-1)), marks)[None, :]
        a = side*(np.pi - (.035+.97*u)*(1-t) - (.16+1.35*u)*t)
        hem = np.interp(u, np.arange(7)/6, [.665, .425, .594, .524, .678, .626, .742])
        root = 1.071 - .034*u
        y = root + (.95-root)*np.minimum(3*t, 1) + (hem-.95)*np.maximum((3*t-1)/2, 0)
        flare = (.073+.023*np.cos(6*np.pi*u)) * t**1.55
        p = outline(a, y, .019 + flare)
        p[..., 2] -= .10*t**1.65*(1-.55*u)
        yield shell(p, .0021), *_WING, 'train'


def _sleeve(size, side):
    # Cut across planes perpendicular to the actual arm; both the cuff and
    # the narrow head stay centered on it. Open the seam on the rear side.
    t, a = _cut(size, -.5*np.pi+.012, 1.5*np.pi-.012)
    x = .203 + .192*t + .026*t**3*(1-np.cos(a))
    center = np.stack(np.broadcast_arrays(side*x, 1.45-.93*x, -.019), axis=-1)
    up = np.array([.93*side, 1., 0.])/np.hypot(.93, 1.)
    radius = .053 + .039*t**2.6 + .005*t**2*np.cos(4*a)
    return shell(center + radius[..., None]*(np.cos(a)[..., None]*up
                 + np.sin(a)[..., None]*[0, 0, 1]), .0013)


def build(body, level):
    """Return only the garment pieces in game space (metres, +Y up, +Z front)."""
    bodice, lining, apron, wings, bells = _SIZES[level]
    outline = _measure(body)
    return [(_bodice(bodice, outline), *_VELVET, 'fit'),
            *_skirts(lining, apron, wings, outline),
            *((_sleeve(bells, s), *_BELL, 'fit') for s in (-1, 1))]
