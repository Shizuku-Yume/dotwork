"""034 | Bias-cut emerald velvet, a double cowl and a curved ivory stole."""
import numpy as np

from atelier import shell
from blender_pattern import _section, _torso

# The wrap seam is on the wearer's left; angles start on the +Z centre front.
_SIZES = ((70, 29, 49, 11, 53, 10), (58, 24, 43, 9, 45, 8),
          (46, 19, 35, 8, 37, 7), (32, 14, 23, 6, 27, 5), (19, 10, 15, 5, 21, 5))
_Y = (.748, .850, .935, .975, 1.015, 1.055, 1.095, 1.150, 1.200, 1.227, 1.26, 1.303)


def _block(body):
    p, f = np.asarray(body['p']), np.asarray(body['f'])
    if 'palette' in body and 'j' in body:
        # A lowered hand reaches below the crotch on a real body; drop all
        # arm-weighted triangles so a fist never joins the hem envelope.
        arm = np.array([n.rsplit('_', 1)[-1].startswith(
            ('Arm', 'Elbow', 'Wrist', 'Hand', 'Finger'))
                        for n in body['palette']])
        skin = (arm[body['j']] * body['w']).sum(1) > .5
        f = f[~skin[f].any(1)]
    tri = p[f]
    ref = [q for q in _section(tri, .865) if q[:, 0].min() < 0 < q[:, 0].max()]
    if ref:
        hip = max(ref, key=lambda q: np.prod(np.ptp(q, axis=0)))
        hip = hip[:, 0].min(), hip[:, 0].max()
    else:
        hip = None
    sections = []
    for y in _Y:
        pieces = _section(tri, y)
        # On a real surface an arm merges with the ribs near the axilla and
        # can form the largest connected piece; the torso is the contour
        # that crosses the centre.
        central = [q for q in pieces if q[:, 0].min() < 0 < q[:, 0].max()]
        if central:
            # Above the axilla the section splits into separate throat and
            # nape walls; the collar needs the union envelope, not
            # whichever wall is widest.
            loop = np.concatenate(central)
        elif hip is not None and y < .95:
            # Below the crotch the legs section separately: a gown still
            # spans their convex support, so merge pieces inside the hip
            # footprint rather than fit a single thigh.
            legs = [q for q in pieces if hip[0] <= q[:, 0].mean() <= hip[1]]
            loop = np.concatenate(legs) if legs else _torso(pieces, y)
        else:
            loop = _torso(pieces, y)
        if y > 1.18:
            # Even a joined axilla contour may contain upper-arm samples.
            loop = loop[np.abs(loop[:, 0]) < np.interp(y, (1.18, 1.23, 1.303), (.150, .145, .157))]
        if len(loop) < 5 or not loop[:, 0].min() < 0 < loop[:, 0].max():
            raise ValueError(f'034: incomplete central fitting contour at {y}')
        sections.append((abs(loop[:, 0]).max(), loop[:, 1].min(), loop[:, 1].max()))
    return np.array(sections).T


def _velvet(block, a, y, ease):
    rx, back, front = [np.interp(y, _Y, v) for v in block]
    s, c = np.sin(a), np.cos(a)
    return np.stack(np.broadcast_arrays((rx+ease)*s, y, (front+back)/2 + ((front-back)/2+ease)*c), -1)


def _bodice_edge(a):
    # Front centre dips between gathered shoulder roots. Side/back sit under the stole.
    return 1.318 + .015*np.exp(-((np.cos(a)-.54)/.15)**2) - .094*np.maximum(np.cos(a), 0)**3 - .108*np.sin(a)**6 - .031*np.maximum(-np.cos(a), 0)**3


def _gown(block, cols, rows):
    u = np.linspace(0, 1, cols)[None]
    # Keep waist, hip and slit turn fixed even at distance.
    t = np.interp(np.linspace(0, 1, rows), (0, .22, .44, .66, 1), (0, .105, .235, .48, 1))[:, None]
    opening = np.clip((t-.49)/.51, 0, 1)**.85
    a = 1.14 + (2*np.pi+.17)*u - .085 + opening*(.07+.85*(.5-u))
    top = _bodice_edge(a)
    hem = .169 + .035*np.cos(a) + .012*np.sin(a-1.)
    # Keep the high hip on a real fitting station: at distance a chord from
    # waist to thigh otherwise cuts the rear hip despite clear end vertices.
    inner = np.minimum(1.211, top-.018)
    knots = np.stack(np.broadcast_arrays(top,(top+inner)/2,inner,1.096,1.013,.947,.819,.595,.385,hem))[:,0]
    ix = np.linspace(0,9,rows)[:,None]
    lo = np.minimum(ix.astype(int),8)
    y = knots[lo[:,0]]*(1-(ix-lo))+knots[lo[:,0]+1]*(ix-lo)
    flare = np.clip((.893-y)/.72, 0, 1)
    folds = .5+.5*np.cos(7*a+1.35*t)
    ease = .024 + .070*flare**1.18 + .017*flare*folds
    # Lap crossing above the opening uses two visibly separated cloth edges.
    ease = ease + .008*(u**12)*(1-opening)
    return _velvet(block, a, y, ease)


def _cowl(block, cols, rows):
    a = np.linspace(-1.04, 1.04, cols)[None]
    t = np.linspace(0, 1, rows)[:, None]
    suspend = np.cos(a/1.04*np.pi/2)**2
    y = _bodice_edge(a) + .003 - t*(.009+.052*suspend)
    # Bias grain folds into two soft arcs, not a detached hard collar.
    ease = .026 + suspend*(.011+.023*np.sin(1.75*np.pi*t+.23)**2)
    return _velvet(block, a, y, ease)


def _stole(block, cols, rows):
    u = np.linspace(0, 1, cols)[None]
    a = .55 + (2*np.pi-1.10)*u
    t = np.linspace(0, 1, rows)[:, None]
    side = np.sin(a)**2
    end = np.maximum(np.cos(a), 0)**2
    # A curved shoulder-to-shoulder cut; across the side the outside edge
    # travels *down* the A-pose cap instead of forming a rigid shelf.
    drop = .052+.080*end+.022*np.maximum(-np.cos(a), 0)
    y = 1.357-.011*side-.056*end - t*drop - .012*np.sin(a)*end
    p = _velvet(block, a, y, .042+.011*t+.004*np.sin(3*np.pi*t)**2)
    p[..., 0] += np.sin(a)*side*(-.041+.096*t)
    p[..., 2] += .014*np.cos(a)*(1-side)
    # The stole rests *on* the upper-arm mandrel rather than intersecting it.
    x, h, z = np.moveaxis(p,-1,0)
    d = np.hypot(1,.93)
    axis = (abs(x)+.93*(1.45-h))/d**2
    up, depth = (h-1.45+.93*abs(x))/d, z+.019
    radius = np.hypot(up,depth)
    target = (.066 if cols < 30 else .060)*np.clip((axis-.118)/.027,0,1)
    grow = np.maximum(target-radius,0)/np.maximum(radius,1e-7)
    return p + np.stack((np.sign(x)*.93*up/d,up/d,depth),-1)*grow[...,None]


def build(body, level):
    c, r, cc, cr, sc, sr = _SIZES[level]
    block = _block(body)
    return [(shell(_gown(block, c, r), .0024), 'velvet', '126248', 'dress'),
            (shell(_cowl(block, cc, cr), .0020), 'velvet', '126248', 'fit'),
            (shell(_stole(block, sc, sr), .0048), 'fur', 'EEE9DE', 'fit')]
