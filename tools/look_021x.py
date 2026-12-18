"""021x — a winged velvet jacket and a double crescent train."""
import numpy as np

from atelier import shell


_BLOCK = ((25, 18), (21, 15), (17, 12), (13, 8), (11, 4))
_SLEEVE = ((21, 15), (18, 12), (14, 10), (12, 7), (10, 5))
_Y = [.75, .90, .95, 1., 1.05, 1.10, 1.15, 1.20, 1.225, 1.30, 1.35]
_X = [.162, .159, .158, .139, .108, .088, .103, .117, .123, .150, .158]
_F = [.064, .073, .084, .084, .080, .087, .099, .137, .147, .086, .049]
_B = [.082, .115, .120, .101, .061, .054, .071, .085, .092, .092, .077]


def _curve(theta, y, drift):
    c = np.cos(theta)
    r = np.where(c > 0, np.interp(y, _Y, _F)+.019,
                 np.interp(y, _Y, _B)-.019)
    return np.stack(((np.interp(y, _Y, _X)+drift)*np.sin(theta),
                     y, -.019 + (r+drift)*c), axis=-1)


def _jacket(side, cols, rows):
    a = np.linspace(-.012, np.pi+.012, cols)[None, :]
    v = np.linspace(0, 1, rows)[:, None]
    # Stand behind the neck, plunge in front, and run directly into the
    # lowered shoulder. The back is closed where 021's scoop is open.
    collar = np.interp(a, [0, .49, .88, 1.05, 1.26, 1.93, 2.16, 2.40, np.pi],
                      [1.155, 1.288, 1.333, 1.308, 1.213, 1.210, 1.247, 1.349, 1.362])
    waist = 1.008 + .021*np.sin(a)**2 + .015*(1-np.cos(a))/2
    y = collar*(1-v) + waist*v
    air = .021 + .007*np.sin(3*a)**2 + .006*(1-v)*np.sin(a)**4
    return shell(_curve(side*a, y, air), .0024)


def _bat(side, cols, rows):
    # From the same slanted arm block as the fitter, but with a swept
    # cloth keel well below the arm at mid-span and a narrow wrist.
    a = np.linspace(.04, 2*np.pi-.04, cols)[None, :]
    # Resolve the steep proximal curve even in the five-row sleeve.
    v = np.interp(np.linspace(0, 1, rows), [0., .25, .50, .75, 1.],
                  [0., .09, .24, .57, 1.])[:, None]
    c = np.cos(a)
    q = (np.maximum(c, 0.)**2)*np.sin(np.pi*v)**1.6
    cap = np.maximum(-c, 0.)*(1-v)**4
    axis = .193 + .202*v - .018*np.maximum(c, 0.)*(1-v) - .068*cap
    flat = c*(.063 - .016*v) + .087*q + .009*cap
    x = side*(axis - .93*flat/np.hypot(1, .93))
    y = 1.45 - .93*axis - flat/np.hypot(1, .93)
    z = -.019 + (.063-.013*v+.053*np.sin(np.pi*v))*np.sin(a)-.022*q
    return shell(np.stack((x, y, z), axis=-1), .0021)


def _skirt(side, cols, rows):
    a = np.linspace(-.012, np.pi+.012, cols)[None, :]
    v = np.linspace(0, 1, rows)[:, None]
    # One sculpted A-line closes the front beneath both separate rear
    # layers; the left-to-right hem rises at the front hip, not at back.
    edge = .759 + .055*np.exp(-((a-.83)/.60)**2) + .060*(1-np.cos(a))/2
    y = 1.036*(1-v) + v*edge
    air = .020 + (.047 + .009*np.cos(7*a))*v
    return shell(_curve(side*a, y, air), .0022)


def _crescent(outer, cols, rows):
    v = np.linspace(0, 1, rows)[:, None]
    s = np.linspace(-1, 1, cols)[None, :]
    # Both bands bridge the spine; an indented mid-hem and two rounded
    # bays are one continuous outline per tier, not split tails.
    start = 1.014 if outer else 1.025
    arc = (1.17 if outer else .97) + v*(.18 if outer else .14)
    a = np.pi + arc*s
    bay = np.exp(-((np.abs(s)-.39)/.32)**2)
    tip = (.737 if outer else .592) - (.160 if outer else .177)*bay
    y = (1-v)*start + v*(tip + .028*s)
    fold = np.sin(3*np.pi*s)**2
    loose = ((.018 if outer else .015)
             + v*((.214 if outer else .145) + .026*fold))
    return shell(_curve(a, y, loose), .0016 if outer else .0023)


def _shoulder(side, level):
    # Separate saddle over the sleeve head: its two low edges lap into
    # the fore/aft armhole while the high centre reaches over the cap.
    v = np.linspace(0., 1., (9, 7, 6, 5, 3)[level])[:, None]
    t = np.linspace(-1., 1., (9, 7, 5, 5, 5)[level])[None, :]
    x = side*(.104 + .082*v + (.006+.007*v)*t*t)
    y = 1.244 + .009*t + (.141-.026*v)*np.sqrt(1-t*t) + .003*v
    z = -.019 + (.104-.010*v)*np.sign(t)*abs(t)**.84
    return shell(np.stack((x, y, z), axis=-1), .0019)


def build(body, level):
    cols, rows = _BLOCK[level]
    sc, sr = _SLEEVE[level]
    pieces = []
    for side in (-1, 1):
        pieces += [
            (_jacket(side, cols, rows), 'velvet', '211928', 'fit'),
            (_bat(side, sc, sr), 'velvet', '302038', 'fit'),
            (_skirt(side, cols, rows), 'velvet', '29212e', 'train'),
        ]
    return pieces + [
        (_crescent(False, 9 if level == 4 else cols, rows), 'satin', '4d314f', 'train'),
        (_crescent(True, 9 if level == 4 else cols, rows), 'chiffon', '644a75', 'train'),
    ] + [(_shoulder(side, level), 'velvet', '302038', 'fit') for side in (-1, 1)]
