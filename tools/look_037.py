"""037 Strawberry Cream. Independent bodice and three lined bell tiers."""
from operator import index

import numpy as np

from atelier import shell
from blender_bow import bow


# Columns include a UV seam. Broad cream folds get more samples than the
# shorter strawberry overskirt even when the total budget is smallest.
_BODICE = ((54, 10), (46, 9), (36, 7), (24, 6), (12, 4))
_SKIRT = (((65, 11), (56, 9), (49, 8)),
          ((57, 9), (45, 8), (40, 7)),
          ((43, 8), (36, 7), (31, 6)),
          ((29, 5), (25, 4), (23, 4)),
          ((14, 3), (13, 3), (12, 3)))
_SLEEVE = ((23, 8), (19, 7), (16, 6), (11, 4), (8, 3))
_BERRY, _ROSE, _CREAM, _MIST = 'b5294c', 'efadc3', 'fff1df', 'fad5e0'
_Z0 = .018
_WAIST = 1.101


class _Torso:
    """Radial section envelope from the central body, not its A-pose arms."""

    def __init__(self, body):
        tri = np.asarray(body['p'], float)[body['f']]
        self.y = tri[:, :, 1]
        self.lo, self.hi = self.y.min(axis=1), self.y.max(axis=1)
        self.tri = tri
        # Interpolate a dense set of cross-sections only over the bodice and
        # hips. A ray takes the first contour along that ray, not an outermost
        # bound that would select a hand. Sloped cuts between slices are safe.
        self.height = np.r_[np.linspace(.906, 1.26, 65), 1.268, 1.276]
        self.angle = np.linspace(0, 2*np.pi, 241)
        d = np.column_stack((np.sin(self.angle), np.cos(self.angle)))
        self.radius = np.stack([self._slice(h, d) for h in self.height])

    def _slice(self, h, d):
        t = self.tri[(self.lo <= h) & (self.hi > h)]
        above = t[:, :, 1] > h
        cross = (above != np.roll(above, -1, axis=1)).nonzero()
        if not len(cross[0]):
            raise ValueError(f'037 needs a complete torso at Y={h:.3f} m')
        a = t[cross]
        b = t[cross[0], (cross[1]+1) % 3]
        p = a + ((h-a[:, 1])/(b[:, 1]-a[:, 1]))[:, None]*(b-a)
        p = p[:, (0, 2)].reshape(-1, 2, 2) - (0, _Z0)
        a, b = p.transpose(1, 0, 2)
        v = b-a
        den = d[:, None, 0]*v[:, 1] - d[:, None, 1]*v[:, 0]
        with np.errstate(divide='ignore', invalid='ignore'):
            r = (a[:, 0]*v[:, 1] - a[:, 1]*v[:, 0])/den
            u = (a[:, 0]*d[:, None, 1] - a[:, 1]*d[:, None, 0])/den
        nearest = np.where((r > .025) & (u >= -1.e-8) & (u <= 1+1.e-8), r, np.inf).min(axis=1)
        if not np.isfinite(nearest).all():
            raise ValueError(f'037 needs a closed central torso at Y={h:.3f} m')
        return nearest

    def at(self, y, angle):
        h = np.asarray(y)
        row = np.clip(self.height.searchsorted(h)-1, 0, len(self.height)-2)
        w = np.clip((h-self.height[row])/(self.height[row+1]-self.height[row]), 0, 1)
        i = (angle % (2*np.pi))*(len(self.angle)-1)/(2*np.pi)
        j = np.clip(i.astype(int), 0, len(self.angle)-2)
        v = i-j
        a = self.radius[row, j]*(1-v) + self.radius[row, j+1]*v
        b = self.radius[row+1, j]*(1-v) + self.radius[row+1, j+1]*v
        return a*(1-w)+b*w


def _xyz(r, y, a):
    return np.stack((r*np.sin(a), np.broadcast_to(y, r.shape),
                     _Z0+r*np.cos(a)), axis=-1)


def _join_seam(mesh, rows, cols):
    """Weld the shape, not its UVs; omit coincident rear cut-edge walls."""
    m = rows*cols
    f = mesh['f']
    c = f % m % cols
    mesh['f'] = f[~((c == 0).all(axis=1) | (c == cols-1).all(axis=1))]
    ia = np.arange(0, 2*m, cols)
    ib = ia+cols-1
    mesh['p'][ia] = mesh['p'][ib] = (mesh['p'][ia]+mesh['p'][ib])*.5
    n = mesh['n'][ia]+mesh['n'][ib]
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    mesh['n'][ia] = mesh['n'][ib] = n
    return mesh


def _tube(grid, thickness=.0016):
    return _join_seam(shell(grid, thickness), *grid.shape[:2])


def _coordinates(cols, rows, phase=np.pi):
    return np.meshgrid(np.linspace(phase, phase+2*np.pi, cols), np.linspace(0, 1, rows))


def _neck(a):
    front = np.maximum(np.cos(a), 0)
    return 1.243 + .023*front - .014*front**20 - .031*np.sin(a)**6


def _bodice(torso, level):
    a, s = _coordinates(*_BODICE[level])
    if level == 4:
        # With only four rings, sample the highest front contour rather than
        # bridging straight across the chest's apex between sparse rows.
        s = np.broadcast_to(np.array([0., .35, .84, 1.])[:, None], s.shape)
    y = 1.077 - .031*np.sin(a)**6 + s*(_neck(a)-1.077-.010*np.sin(a)**2)
    # Grow the chord clearance at far LODs, where the top circumference is
    # approximated by fewer sides. Radii are still body-driven at all levels.
    r = torso.at(y, a) + .009 + .002*level + .002*np.cos(6*a)*s*(1-s)
    return _tube(_xyz(r, y, a))


def _neck_flounce(torso, level):
    cols = (55, 47, 35, 25, 11)[level]
    a, s = _coordinates(cols, (4, 4, 3, 2, 2)[level])
    fold = np.cos((12, 11, 9, 7, 5)[level]*a)
    y = _neck(a) - s*(.025+.006*fold)
    r = torso.at(y, a) + .011+.002*level + s*(.017 + .007*fold)
    return _tube(_xyz(r, y, a)[::-1], .0014)


def _sleeve(side, level):
    a, s = _coordinates(*_SLEEVE[level], phase=-np.pi/2)
    x = .217 + .077*s
    # Orthogonal section plane through the *sloped* bind-pose arm. The
    # cuff returns to nearly the arm radius rather than dangling horizontally.
    radius = .058 + .029*np.sin(np.pi*s)**1.2 - .003*s
    radius += .0035*np.sin(5*a)*np.sin(np.pi*s)
    outward = .93/np.hypot(1, .93)
    up = 1/np.hypot(1, .93)
    p = np.stack((side*(x + outward*radius*np.sin(a)),
                  1.45-.93*x + up*radius*np.sin(a),
                  -.019 + radius*np.cos(a)), axis=-1)
    return _tube(p[:, ::-1] if side > 0 else p)


def _tier(torso, tier, a, s, level):
    # Broad balloon silk underlayer, secondary pinched box flounce and
    # more numerous small strawberry scallops. Different root cut lines,
    # billow profiles and fabric density; none is an offset copy.
    length, flare, lip, count, shift = (
        (.334, .204, .018, (7, 7, 7, 6, 3), .18),
        (.244, .192, .018, (11, 11, 9, 8, 4), .42),
        (.150, .158, .014, (16, 14, 11, 9, 5), .73),
    )[tier]
    root = _WAIST + (-.013, -.006, .001)[tier]
    phase = count[level]*a+shift
    wave = np.cos(phase)
    wave = wave if tier == 0 else (.72*wave + .28*np.cos(2*phase)) if tier == 1 else wave**3
    y = root - s*(length+.012*np.cos(2*a)) - lip*s**3*wave
    # Follow the expanding hip only near the root; below it, hold an
    # independent bell. Fullness ascends in separated steps over the lining.
    # The steps widen toward the hem so swung bells keep their clearance.
    waist = torso.at(root, a)
    hip = torso.at(.945, a)
    r = waist + .018 + tier*(.010 + .008*s)
    r += (hip-waist)*np.minimum(s*length/.156, 1) + flare*np.sin(1.37*s)**.92
    r += (.013, .015, .012)[tier]*s**1.5*wave
    return _xyz(r, y, a)


def _skirt(torso, tier, level):
    a, s = _coordinates(*_SKIRT[level][tier], phase=np.pi+.029*tier)
    # Concentrate rings at the waist where the flounces change angle quickly.
    return _tube(_tier(torso, tier, a, s**1.27, level)[::-1])


def _hem_lace(torso, level):
    """Pierced front hem edging: individual windows, with bound inner rims."""
    holes = (19, 16, 12, 7, 2)[level]
    cols = holes*2 + 1
    a = np.linspace(-1.19, 1.19, cols)
    # Follow the *sampled* hem, not the underlying analytic curve, so the
    # trim does not float in front of the coarse LOD chord.
    hem_a = np.linspace(-np.pi, np.pi, _SKIRT[level][0][0])
    hem = _tier(torso, 0, hem_a, np.ones_like(hem_a), level)
    edge = np.column_stack([np.interp(a, hem_a, coord) for coord in hem.T])
    y = np.linspace(-.004, .019, 4)[:, None]
    scallop = .0035*np.sin(np.pi*np.arange(cols)*.5)**2
    off = .002 + y*.88
    grid = edge[None, :, :] + np.stack((off*np.sin(a),
                                       -y-scallop*np.linspace(0, 1, 4)[:, None],
                                       off*np.cos(a)), axis=-1)
    mesh = shell(grid[::-1], .00105)
    m = 4*cols
    # atelier orders the surface triangles cell by cell, then the lining,
    # then the original exterior edge. Keep those edges, add eyelet walls.
    surf = 2*3*(cols-1)
    cut = 2*((cols-1) + np.arange(0, cols-1, 2))
    keep = np.ones(len(mesh['f']), bool)
    keep[np.r_[cut, cut+1, surf+cut, surf+cut+1]] = False
    rim = {key: [] for key in mesh}
    for k in range(holes):
        j = 2*k
        edge = np.array([cols+j, 2*cols+j, 2*cols+j+1, cols+j+1, cols+j])
        ix = np.r_[edge, edge+m]
        # Eyelet walls need their own UV islands: sharing the cloth chart
        # collapses the wall wherever its front and lining U happen to match.
        u = .02 + .96*(k + np.linspace(.05, .95, 5))/holes
        q = np.arange(4) + 2*m + 10*k
        f = np.column_stack((q+1, q, q+5, q+1, q+5, q+6)).reshape(-1, 3)
        rim['p'].append(mesh['p'][ix])
        rim['n'].append(mesh['n'][ix])
        rim['uv'].append(np.column_stack((np.tile(u, 2), np.repeat([.48,.52], 5))))
        rim['f'].append(f)
    mesh['f'] = mesh['f'][keep]
    return {key: np.concatenate([val, *rim[key]]).astype(val.dtype)
            for key, val in mesh.items()}



def _front_bow(torso, level):
    m = bow(min(4, level+1))
    m['p'] *= .81
    m['p'][:, 2] += .48*m['p'][:, 1]
    m['n'][:, 1] -= .48*m['n'][:, 2]
    m['n'] /= np.linalg.norm(m['n'], axis=1, keepdims=True)
    m['p'] += [0, 1.196, _Z0+torso.at(1.196, np.array(0.))+.019+.002*level]
    return m


def _laces(torso, level):
    """Two uninterrupted, overlapping satin bands, not painted crosses."""
    for side in (-1, 1):
        # Each half of the rope is cut as one piece, and alternates over/under
        # the crossing opposite half. Crossings are outside the silk panel.
        s, u = np.meshgrid(np.linspace(0, 1, (17, 15, 13, 9, 7)[level]),
                           np.linspace(-1, 1, (5, 4, 3, 3, 2)[level]), indexing='ij')
        a = side*.19*np.cos(3*np.pi*s) + u*.023
        y = 1.103 + .081*s
        # The side returns sew into the body of the bodice; the centres
        # rise slightly and alternate overlap at the X crossings.
        r = (torso.at(y, a) + .0098+.002*level + .0012*(1-u*u)
             + .0014*side*np.sin(3*np.pi*s))
        yield shell(_xyz(r, y, a), .0014)


def _rear_centre(torso):
    return _Z0-torso.at(_WAIST, np.array(np.pi))-.049


def _rear_wrap(torso, level):
    a, s = _coordinates((15, 13, 11, 9, 7)[level], 3)
    # Gathered centre wrap catches both stacked sets of folded wings.
    r = 1+.20*np.abs(2*s-1)
    return _tube(np.stack((.015*r*np.sin(a)+.004, 1.079+.044*s,
                           _rear_centre(torso)-.005+.030*r*np.cos(a)), axis=-1), .0014)


def _rear_loops(torso, level):
    # Wide cream backing and smaller offset berry bow share the waist knot.
    # Each wing is a folded surface, with visible air between its two cheeks.
    root = _rear_centre(torso)
    u, v = np.meshgrid(np.linspace(0, 1, (13, 11, 9, 7, 4)[level]),
                       np.linspace(-1, 1, (6, 5, 4, 3, 2)[level]), indexing='ij')
    for top in (False, True):
        wing = np.sin(np.pi*u)
        for side in (-1, 1):
            w = .085 if top else .131
            x = side*(.006 + w*wing) + (.009 if top else 0)
            y = _WAIST + ((.039 if top else .021)*wing + (.007+.022*wing)*v)
            z = root - (.016 if top else .000) - (.009 + .012*wing)*np.cos(np.pi*u)
            z -= (.002+.0015*wing)*np.cos(2*v+3*u)
            yield shell(np.stack((x, y, z), axis=-1), .0014), (_BERRY if top else _CREAM)


def _rear_ribbon(torso, long, level):
    n = (16, 13, 11, 8, 4)[level]
    s, u = np.meshgrid(np.linspace(0, 1, n), np.linspace(-1, 1, (4, 4, 3, 2, 2)[level]),
                       indexing='ij')
    drop = .261 if long else .172
    side = -1 if long else 1
    width = .009+.012*np.sin(1.25*s)
    twist = .68*np.sin(1.7*np.pi*s)+.21*side
    x = side*(.010 + .093*s + .024*np.sin(1.42*np.pi*s)) + width*u*np.cos(twist)
    # Scarf follows the rear bell, suspended outboard of the successive
    # tiers instead of ending inside the thickest fold.
    y = _WAIST-drop*s - .008*u*u*s**6
    # Short, middle and bottom tiers all flare fast: use their maximum
    # possible rear envelope at the current height, including wave peaks.
    z = np.zeros_like(x)
    for tier, length in enumerate((.334, .244, .150)):
        t = np.clip((_WAIST+(-.013, -.006, .001)[tier]-y)/(length-.028), 0, 1)
        z = np.minimum(z, _tier(torso, tier, np.full_like(t, np.pi), t, level)[..., 2]
                       - .016*t)
    z -= .028 + .022*np.sin(np.pi*s) + width*u*np.sin(twist)
    blend = np.minimum(s*5, 1)
    z = blend*z + (1-blend)*(_rear_centre(torso)-.009+width*u*np.sin(twist))
    return shell(np.stack((x, y, z), axis=-1), .0014)


def build(body, level):
    """Return only 037 clothing (no body, footwear, or hosiery)."""
    level = index(level)
    if not 0 <= level <= 4:
        raise ValueError('037 level must be in 0..4')
    torso = _Torso(body)
    pieces = [(_bodice(torso, level), 'silk', _ROSE, 'fit'),
              (_neck_flounce(torso, level), 'organza', _MIST, 'fit')]
    pieces.extend((_sleeve(side, level), 'silk', _ROSE, 'fit') for side in (-1, 1))
    pieces.extend((_skirt(torso, tier, level), fabric, dye, 'train')
                  for tier, (fabric, dye) in enumerate((('silk', _CREAM), ('organza', _ROSE),
                                                       ('satin', _BERRY))))
    pieces.append((_hem_lace(torso, level), 'lace', _CREAM, 'train'))
    pieces.append((_front_bow(torso, level), 'satin', _BERRY, 'fit'))
    pieces.extend((m, 'satin', _BERRY, 'fit') for m in _laces(torso, level))
    pieces.extend((m, 'satin', dye, 'Jnt_C_Hip') for m, dye in _rear_loops(torso, level))
    pieces.append((_rear_wrap(torso, level), 'satin', _BERRY, 'Jnt_C_Hip'))
    pieces.extend((_rear_ribbon(torso, long, level), 'satin', _BERRY, 'train')
                  for long in (True, False))
    return pieces
