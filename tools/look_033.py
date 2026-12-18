"""Emerald peacock: a radiating damask stomacher and a nested, back-only sweep."""
import numpy as np

from atelier import shell
from blender_pattern import _section


def build(body, level):
    tri = body["p"][body["f"]]
    heights = (.75, .90, .95, 1., 1.05, 1.10, 1.15, 1.20, 1.225, 1.26, 1.30)
    sections = []
    for h in heights:
        ring = np.concatenate(_section(tri, h))
        # Below the crotch the section splits into two legs: the hem
        # envelope needs both; |x|>=.171 is arm, never torso or thigh.
        ring = ring[np.abs(ring[:, 0]) < .171]
        sections.append((ring[:, 0].min(), ring[:, 0].max(),
                         ring[:, 1].min(), ring[:, 1].max()))
    bounds = np.asarray(sections).T

    def surface(a, y, ease, rear=0.):
        l, r, b, f = [np.interp(y, heights, v) for v in bounds]
        return np.stack(((r+l)/2 + ((r-l)/2+ease)*np.sin(a), y,
                         (f+b)/2 + ((f-b)/2+ease)*np.cos(a)-rear), axis=-1)

    # The center back placket crosses over; it isn't a welded zero-width edge.
    n = (64, 52, 40, 28, 18)[level]
    a = np.linspace(np.pi+.035, -np.pi-.035, n+1)[None, :]
    u = np.linspace(0., 1., (14, 12, 10, 8, 5)[level])[:, None]
    rim = 1.250+.016*np.cos(2*a)
    # Keep a row on the bust break, including the most economical LOD.
    y = np.vstack((rim, (1-u)*1.225 + u*(1.027-.023*np.cos(a))))
    top = shell(surface(a, y, .010+.003*np.maximum(np.cos(a), 0)), .0023)
    pieces = [(top, "velvet", "115548", "fit")]

    # Boned woven fan. Its span grows out of one narrow joined waist seam;
    # five raised rays travel with it rather than running vertically on a tube.
    u = np.linspace(0., 1., (17, 14, 11, 7, 4)[level])[:, None]
    s = np.linspace(-1., 1., (35, 29, 23, 17, 11)[level])[None, :]
    rise = .239-.039*s**2+.006*np.cos(5*np.pi*s)
    u = np.vstack((u*((1.225-1.041)/rise), np.ones_like(s)))
    fan_a = s*(.29+.98*u**.82)
    fan_y = 1.041 + u*rise
    ribs = u*(.005+.008*(.5+.5*np.cos(5*np.pi*s))**2)
    pieces.append((shell(surface(fan_a, fan_y, .0115+.0045*u+ribs), .002),
                   "brocade", "147F66", "fit"))

    # Slender unbroken skirt front; the high-low change begins behind the hip.
    u = np.linspace(0., 1., (15, 12, 10, 7, 5)[level])[:, None]
    back = (1-np.cos(a))/2
    y = 1.050-u*(.331+.087*back**2)
    ease = .013+.023*u+.030*u**2*back
    pieces.append((shell(surface(a, y, ease), .0018), "satin", "14594F", "skirt"))

    # Separate train leaves shingle over the skirt. Inner leaf has the
    # longest fall; side leaves open sideways first and turn back at the tips.
    t = np.linspace(0., 1., (15, 12, 9, 6, 4)[level])[:, None]
    v = np.linspace(-1., 1., (19, 16, 13, 10, 5)[level])[None, :]
    for angle, half, drop, spread, depth, fabric, dye in (
            (0., .69, .523, .021, .202, "brocade", "104D50"),
            (-.72, .37, .397, -.081, .164, "silk", "208371"),
            (.72, .37, .397, .081, .164, "silk", "208371"),
            (0., .48, .308, .009, .157, "brocade", "278C79")):
        span = half*(.75+.64*np.sin(np.pi*t)-.20*t)
        theta = np.pi + angle + v*span
        y = 1.035 - drop*t + .064*t**2*v**2
        # The lining sits on the rear skirt at its root, then lifts away.
        grid = surface(theta, y, .014+.031*t,
                       t**.82*(depth+.013*np.cos(np.pi*1.7*v)))
        grid[..., 0] += spread*t
        pieces.append((shell(grid, .0018), fabric, dye, "train"))
    return pieces
