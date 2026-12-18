"""Aubergine velvet with pointed neckline, a knife-pleated mini and split tails."""
import numpy as np

from atelier import shell
from blender_pattern import _section


def build(body, level):
    h = (.74, .82, .90, .95, 1., 1.05, 1.10, 1.15, 1.20, 1.225, 1.27, 1.30)
    spans = []
    tri = body["p"][body["f"]]
    for at in h:
        ring = np.concatenate(_section(tri, at))
        ring = ring[np.abs(ring[:, 0]) < .171]
        spans.append(np.r_[ring.min(0), ring.max(0)])
    profile = np.asarray(spans).T

    def cut(theta, y, ease):
        l, b, r, f = [np.interp(y, h, s) for s in profile]
        return np.stack(((l+r)/2+((r-l)/2+ease)*np.sin(theta), y,
                         (b+f)/2+((f-b)/2+ease)*np.cos(theta)), -1)

    # Sample the ear peaks even at the billboard-distance cut. They belong
    # to the actual velvet topline, not accessories hovering over the bust.
    knots = np.array([0., .32, .66, 1.03, 1.38, 2.1, 2.65, np.pi+.023])
    top = [1.230, 1.239, 1.293, 1.221, 1.207, 1.220, 1.214, 1.206]
    divisions = (4, 3, 3, 2, 1)[level]
    pos = np.r_[np.concatenate([np.linspace(lo, hi, divisions+1)[:-1]
                                for lo, hi in zip(knots[:-1], knots[1:])]), knots[-1]]
    theta = np.r_[pos[:0:-1], -pos][None, :]
    neckline = np.interp(np.abs(theta), knots, top)
    u = np.linspace(0., 1., (16, 13, 10, 7, 5)[level])[:, None]
    waist = 1.052-.047*np.maximum(0., np.cos(theta))**4
    y = (1-u)*neckline+u*waist
    ease = .015+.003*np.sin(np.pi*u)
    pieces = [(shell(cut(theta, y, ease), .0023), "velvet", "352037", "fit")]

    # Violet inset cut on the bias narrows to the bodice's downward point.
    v = np.linspace(-1., 1., (17, 15, 11, 9, 5)[level])[None, :]
    t = np.linspace(0., 1., (12, 9, 7, 5, 3)[level])[:, None]
    angle = v*(.09+.43*(1-t))
    inset_y = (1-t)*(1.223+.010*v*v) + t*(1.012+.010*v*v)
    pieces.append((shell(cut(angle, inset_y, .0167+(.0028+.0012*(1-v*v))*np.sin(np.pi*t)), .0016),
                   "satin", "573750", "fit"))

    # Eight asymmetric knife pleats: place a vertex on each ridge and each
    # return at every level. Folds open from a smooth, close-fitting waist.
    n = (12, 10, 8, 5, 3)[level]
    sector = np.interp(np.linspace(0, 1, n+1), [0, 1/3, 2/3, 1], [0, .59, .79, 1])[:-1]
    phase = np.r_[(np.arange(8)[:, None]+sector).ravel(), 8.]
    angle = (np.pi-phase*np.pi/4)[None, :]
    t = np.linspace(0., 1., (15, 12, 9, 6, 5)[level])[:, None]
    a = angle+.038*t-.019*(phase[None, :]/4-1)
    fold = np.interp(phase % 1, [0,.59,.79,1], [.08,1.,0.,.08])[None, :]
    y = 1.057 - t*(.282+.009*np.cos(angle-.28)) + .006*t*t*fold
    radius = .015+.046*t**1.7+.036*t**1.2*fold
    pieces.append((shell(cut(a, y, radius), .0018), "brocade", "503456", "skirt"))

    # Swallowtails issue from two rear box pleats. The diagonal hem empties
    # the centre, revealing the mini rather than turning it into a long skirt.
    t = np.linspace(0., 1., (17, 13, 10, 7, 4)[level])[:, None]
    v = np.linspace(0., 1., (17, 13, 11, 8, 6)[level])[None, :]
    for side in (-1, 1):
        a = np.pi-side*(.09+.78*v+.21*t)
        y = 1.049-.383*t - .100*t*v + .027*t*v*v
        grid = cut(a, y, .015+.055*t)
        grid[..., 0] += side*t*(.021+.032*v)
        grid[..., 2] -= .113*(1-(1-t)**2)+.011*t*np.sin(2*np.pi*v)
        pieces.append((shell(grid, .002), "velvet", "322037", "train"))
    return pieces
