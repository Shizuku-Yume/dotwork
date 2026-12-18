"""Honey drop-shoulder jumper above a soft, tucked-under lantern skirt."""
import numpy as np

from atelier import shell
from blender_pattern import _section


def build(body, level):
    heights = (.73, .80, .89, .95, 1., 1.05, 1.10, 1.15, 1.20, 1.225, 1.27, 1.31)
    sections = []
    tri = body["p"][body["f"]]
    for h in heights:
        ring = np.concatenate(_section(tri, h))
        ring = ring[np.abs(ring[:, 0]) < .171]
        sections.append(np.r_[ring.min(axis=0), ring.max(axis=0)])
    cut = np.asarray(sections).T

    def ellipse(a, y, fullness, loft):
        left, back, right, front = [np.interp(y, heights, k) for k in cut]
        return np.stack(((right+left)/2+((right-left)/2+fullness)*np.sin(a),
                         y, (front+back)/2+((front-back)/2+loft)*np.cos(a)), -1)

    n = (64, 52, 44, 30, 18)[level]
    a = np.linspace(np.pi+.030, -np.pi-.030, n+1)[None, :]
    u = np.linspace(0., 1., (16, 13, 10, 7, 5)[level])[:, None]
    # The far side of the boatneck slumps down; cap overhang ends where the
    # sleeve head is set. A gentle blouson eases back into the ribbed hem.
    neck = 1.282+.009*np.sin(a)-.010*np.cos(a)-.073*np.sin(a)**4
    hem = 1.034+.008*np.sin(a-.3)
    y = (1-u)*neck+u*hem
    shoulder = .022*np.abs(np.sin(a))**5*(1-u)**3
    puff = .015+.016*np.sin(np.pi*u)**1.3
    jumper = shell(ellipse(a, y, puff+shoulder, puff), .0027)
    pieces = [(jumper, "knit", "DFA74D", "fit")]

    # Rolled bateau welt follows the slanted row exactly; the lower edge
    # turns under against the knit rather than hanging as a separate collar.
    u = np.linspace(0., 1., (5, 5, 4, 3, 3)[level])[:, None]
    y = (1-.12*u)*neck+.12*u*hem
    roll = .019+.005*np.sin(np.pi*u)
    pieces.append((shell(ellipse(a, y, roll+shoulder[0]*(1-.12*u)**3, roll), .0022),
                   "knit", "EDBA67", "fit"))

    # Two individually seamed sleeves, normal to the downward arm axis.
    # The wide sleeve belly tapers all the way into a turned cuff.
    t = np.linspace(0., 1., (14, 12, 9, 6, 4)[level])[:, None]
    v = np.linspace(-np.pi-.035, np.pi+.035, (31, 25, 21, 15, 10)[level])[None, :]
    d = .930
    norm = np.hypot(1, d)
    for side in (-1, 1):
        axis = .195 + .178*t - .007*side*(1-t)
        r = .056 + .018*np.sin(np.pi*t)**1.2 - .007*t + .002*np.sin(5*v)*t*(1-t)
        x = side*(axis + r*np.cos(v)*d/norm)
        y = 1.45-d*axis+r*np.cos(v)/norm
        z = -.019+r*np.sin(v)
        grid = np.stack((x, y, z), -1)
        pieces.append((shell(grid, .0026), "knit", "DFA74D", "fit"))

    # The outer gore balloons before turning inward to a smaller gathered
    # hem. Unequal tuck depths let the skirt read as soft cloth, not a hoop.
    a = np.linspace(np.pi+.030, -np.pi-.030, (41,37,31,25,19)[level])[None, :]
    rows = (12, 10, 9, 7, 6)[level]
    u = np.interp(np.linspace(0, 1, rows), [0,.2,.48,.76,1], [0,.18,.53,.81,1])[:, None]
    y = 1.068-.355*u + .006*u**2*np.cos(6*a+.25)
    gather = (.5+.5*np.cos(7*a+.65*u))**2
    belly = np.sin(np.pi*u**1.28)**1.1
    width = .016+.034*u+.087*belly + .014*gather*u**1.5
    loft = .018+.030*u+.069*belly + .013*gather*u**1.5
    pieces.append((shell(ellipse(a, y, width, loft), .0021),
                   "silk", "E8B264", "skirt"))
    return pieces
