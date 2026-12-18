"""090y — a wine silk night robe with a real black turnback and slim sleeves."""
import numpy as np

from atelier import shell


_Y = [.56, .75, .90, .95, 1., 1.05, 1.10, 1.15, 1.20, 1.225, 1.30, 1.35]
_X = [.160, .162, .159, .158, .139, .108, .088, .103, .117, .123, .150, .158]
_F = [.066, .064, .073, .084, .084, .080, .087, .099, .137, .147, .086, .049]
_B = [.065, .082, .115, .120, .101, .061, .054, .071, .085, .092, .092, .077]
_MAIN = ((23, 22), (21, 20), (19, 18), (15, 11), (12, 6))
_ARM = ((22, 16), (18, 13), (15, 11), (12, 8), (10, 5))


def _on_form(angle, y, ease):
    s, c = np.sin(angle), np.cos(angle)
    radius = np.where(c >= 0, np.interp(y, _Y, _F)+.019,
                      np.interp(y, _Y, _B)-.019)
    return np.stack(((np.interp(y, _Y, _X)+ease)*s,
                     y, -.019+(radius+ease)*c), axis=-1)


def _fall(rows):
    # Keep samples at bust, waist and high hip on the long continuous cut.
    return np.interp(np.linspace(0, 5, rows), range(6),
                     [0., .15, .30, .47, .66, 1.])[:, None]


def _back(cols, rows):
    a = np.linspace(np.pi/2-.023, 1.5*np.pi+.023, cols)[None, :]
    v = _fall(rows)
    upper = 1.336 - .129*np.exp(-(np.cos(a)/.48)**4)
    hem = .588 + .024*np.sin(a)**2
    y = upper*(1-v) + hem*v
    fold = np.clip((1.11-y)/.40, 0, 1)
    ease = .026 + .016*fold*(2+np.cos(6*a))
    return shell(_on_form(a, y, ease), .0021)


def _forepart(side, cols, rows, facing=False):
    v = _fall(rows)
    u = np.linspace(0, 1, cols)[None, :]
    # The centre-facing edge only crosses below the chest. Near the knee
    # its arc bends away, leaving two readable edges if they swing.
    edge = np.interp(v, [0, .18, .38, .53, .81, 1.],
                     [.81, .36, -.30, -.43, -.06, .23 if side < 0 else .13])
    # A black inner facing is cut to the curve under the silk, then
    # turned past the cut edge. It is geometry, not a dark dye border.
    if facing:
        a = side*(edge + (.19 - .32*u))
    else:
        a = side*((np.pi/2+.023)*(1-u) + edge*u)
    chest = (1.34 - .104*u**1.55 - .133*np.exp(-(u/.34)**4)
             if not facing else 1.239 - .008*u)
    hem = .612 + (.024 if side < 0 else -.010)*u**2 if not facing else (
        .612 + (.022 if side < 0 else -.011) - .009*u)
    y = chest*(1-v) + hem*v
    fold = np.clip((1.11-y)/.40, 0, 1)
    tie = .026 + .016*fold*(2+np.cos(6*a))
    offset = (.015 if side > 0 else .004)
    if facing:
        # Re-evaluate the easing of the matching shell at its opening.
        # Keep the long lining a few mm inside, and show the rolled lip.
        tie += offset - .006 + .004*u**4
    else:
        tie += offset*u**2
    return shell(_on_form(a, y, tie), .0017 if facing else .0021)


def _sleeve(side, cols, rows):
    a = np.linspace(.035, 2*np.pi-.035, cols)[None, :]
    # Resolve the steep proximal curve even in the five-row sleeve.
    v = np.interp(np.linspace(0, 1, rows), [0., .25, .50, .75, 1.],
                  [0., .09, .24, .57, 1.])[:, None]
    # Slim continuous cross-section around the lowered arm, with a
    # shallow flare at the cuff. No separate tube floating at shoulder.
    normal = np.hypot(1, .93)
    radius = np.interp(v, [0, .20, .49, .72, 1.], [.061, .060, .053, .048, .050])
    c = np.cos(a)
    cap = np.maximum(-c, 0.)*(1-v)**4
    axis = .185 + .224*v - .011*np.maximum(c, 0.)*(1-v) - .065*cap
    dist = radius*c + .009*cap
    xyz = np.stack((side*(axis-.93*dist/normal),
                    1.45-.93*axis-dist/normal,
                    -.019 + radius*np.sin(a)), axis=-1)
    return shell(xyz, .0021)


def _sash(level):
    a = np.linspace(-1.08, 1.08, (24, 21, 17, 13, 6)[level])[None, :]
    v = np.linspace(0, 1, 2 if level == 4 else 3)[:, None]
    y = 1.045 + .027*(1-v) + .008*np.sin(a)
    ease = .026 + .016*np.clip((1.11-y)/.4, 0, 1)*(2+np.cos(6*a))
    ease += .006 + .010*np.exp(-(a/.53)**2)
    return shell(_on_form(a, y, ease), .0022)


def _shoulder(side, level):
    # Separate saddle over the sleeve head: its two low edges lap into
    # the fore/aft armhole while the high centre reaches over the cap.
    v = np.linspace(0., 1., (9, 7, 6, 5, 3)[level])[:, None]
    t = np.linspace(-1., 1., (9, 7, 5, 5, 5)[level])[None, :]
    x = side*(.104 + .082*v + (.006-.012*v)*t*t)
    y = 1.244 + .009*t + (.141-.026*v)*np.sqrt(1-t*t) + .003*v
    z = -.019 + (.104-.010*v)*np.sign(t)*abs(t)**.84
    return shell(np.stack((x, y, z), axis=-1), .0019)


def build(body, level):
    cols, rows = _MAIN[level]
    sc, sr = _ARM[level]
    pieces = [(_back(10 if level == 4 else cols, rows), 'silk', '64213a', 'dress')]
    for side in (-1, 1):
        pieces += [
            (_forepart(side, cols, rows), 'silk', '64213a', 'dress'),
            (_forepart(side, 3 if level == 4 else max(3, cols//3), rows, facing=True), 'satin', '17141a', 'dress'),
            (_sleeve(side, sc, sr), 'silk', '64213a', 'fit'),
        ]
    return (pieces + [(_sash(level), 'velvet', '45162b', 'fit')]
            + [(_shoulder(side, level), 'silk', '64213a', 'fit') for side in (-1, 1)])
