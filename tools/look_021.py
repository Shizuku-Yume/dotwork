"""021 — a pointed, busked corset with two separate rear swallowtails."""
import numpy as np

from atelier import panel, shell


# Neutral fitting block in metres, front/back deliberately not symmetric.
_Y = [.74, .90, .95, 1., 1.05, 1.10, 1.15, 1.20, 1.225, 1.30, 1.35]
_X = [.162, .159, .158, .139, .108, .088, .103, .117, .123, .150, .158]
_F = [.064, .073, .084, .084, .080, .087, .099, .137, .147, .086, .049]
_B = [.082, .115, .120, .101, .061, .054, .071, .085, .092, .092, .077]
_CENTER = -.019
# Number of samples per half garment, not for the entire circumference.
_BLOCK = ((23, 24), (19, 20), (16, 16), (13, 12), (11, 5))


def _block(theta, y, air):
    theta, y, air = np.broadcast_arrays(theta, y, air)
    c = np.cos(theta)
    radius = np.where(c >= 0, np.interp(y, _Y, _F) - _CENTER,
                      np.interp(y, _Y, _B) + _CENTER)
    return np.stack(((np.interp(y, _Y, _X) + air)*np.sin(theta),
                     y, _CENTER + (radius + air)*c), axis=-1)


def _corset(side, cols, rows):
    # A tall rib near the shoulder rises from the square front; beside
    # the spine the upper edge scoops down to the high waist.
    a = np.linspace(-.008, np.pi+.008, cols)[None, :]
    v = np.linspace(0, 1, rows)[:, None]
    y = ((1-v)*np.interp(a, [0, .54, 1.01, 1.27, 1.87, 2.25, 2.69, np.pi],
                        [1.202, 1.202, 1.278, 1.207, 1.207, 1.229, 1.122, 1.074])
         + v*np.interp(a, [0, .52, 1.34, 2.2, np.pi], [.965, .994, 1.016, 1.015, 1.012]))
    air = .016 + .004*np.cos(9*a)**4 + .016*np.exp(-((a-.95)/.38)**2-((y-1.225)/.070)**2)
    return shell(_block(side*a, y, air), .0024)


def _underskirt(side, cols, rows):
    a = np.linspace(-.012, np.pi+.012, cols)[None, :]
    v = np.linspace(0, 1, rows)[:, None]
    hem = .777 + .051*(1-np.cos(a))/2 + .019*np.sin(3*a)**2
    y = (1-v)*1.024 + v*hem
    air = .020 + v*(.040 + .009*np.cos(5*a))
    return shell(_block(side*a, y, air), .0020)


def _bones(side, level):
    # Elevated soft satin strips, not lines printed on the corset.
    result = []
    for angle in (.065, .59, 1.00):
        v = np.linspace(0, 1, (17, 14, 10, 7, 5)[level])[:, None]
        a = side*(angle + np.array([-.023, .023])[None, :])
        top = np.interp(angle, [0, .54, 1.01], [1.199, 1.199, 1.273])
        foot = np.interp(angle, [0, .52, 1.34], [.978, 1.001, 1.023])
        y = top*(1-v) + foot*v
        ease = .018 + .004*np.cos(9*a)**4 + .016*np.exp(-((abs(a)-.95)/.38)**2-((y-1.225)/.070)**2)
        result.append(shell(_block(a, y, ease), .0016))
    return result


def _sprig(path, widths, level):
    # A cut ribbon, tapering but never collapsing at either end. Curves
    # are inscribed on the outer back in the block's angular coordinates.
    t = np.linspace(0, len(path)-1, (12, 10, 8, 5, 4)[level])
    idx = np.arange(len(path))
    a = np.interp(t, idx, [p[0] for p in path])
    y = np.interp(t, idx, [p[1] for p in path])
    w = np.interp(t, idx, widths)
    x, y = np.broadcast_arrays(a[:, None] + w[:, None]*np.array([-1, 1]),
                               y[:, None])
    return shell(_block(x, y, .021), .0014)


def build(body, level):
    cols, rows = _BLOCK[level]
    pieces = []
    for side in (-1, 1):
        pieces += [(_corset(side, cols, rows), 'velvet', '211724', 'fit'),
                   (_underskirt(side, cols, rows), 'velvet', '261b29', 'train')]
        pieces += [(m, 'satin', '483146', 'fit') for m in _bones(side, level)]

        # Width narrows towards the far hem: the inner corner ends high
        # and the outer corner falls to a long, diagonally cut point.
        # No shared vertices or cross-spine web between the two tails.
        asym = 29 if side < 0 else 0
        cut = [
            [(24, 1020, -95), (70, 1020, -86), (117, 1020, -63)],
            [(37, 970, -159), (121, 953, -177), (201, 966, -132)],
            [(38, 808, -190), (151, 798, -225), (235, 786, -169)],
            [(54, 705, -216), (134, 633+asym, -245), (216, 476+asym, -221)],
        ]
        tail = [[(side*x, y, z) for x, y, z in line] for line in cut]
        pieces.append((panel(tail, level, pleats=2, bulge=7),
                       'organza', '554066', 'train'))

    branches = [
        ([(3.17, 1.064), (3.10, 1.117), (3.16, 1.183), (3.11, 1.231)],
         [.020, .032, .026, .016]),
        ([(3.11, 1.115), (3.32, 1.142), (3.54, 1.154)], [.018, .029, .015]),
        ([(3.16, 1.179), (2.97, 1.199), (2.79, 1.225)], [.016, .027, .014]),
        ([(3.38, 1.147), (3.51, 1.169), (3.59, 1.183)], [.013, .072, .015]),
        ([(2.94, 1.203), (2.79, 1.218), (2.76, 1.247)], [.011, .071, .015]),
        ([(3.11, 1.231), (3.14, 1.253), (3.07, 1.276)], [.017, .086, .014]),
    ]
    return pieces + [(_sprig(path, widths, level), 'embroidery', '9c647e', 'fit')
                     for path, widths in branches]
