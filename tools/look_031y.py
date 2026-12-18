"""031y | Sleeveless evening waistcoat with cutaway fronts and swallowtails."""
import numpy as np

from atelier import shell
from blender_pattern import _section, _torso

# front/back cloth width/height, shoulder rows, skirt width/height, tail,
# cuff circumference/stations. Keep the cutaway, two tails and cuffs at LOD4.
_CUT = ((23, 18, 7, 55, 16, 18, 14, 25, 7), (20, 15, 7, 48, 13, 15, 12, 23, 6),
        (16, 12, 6, 40, 11, 13, 10, 19, 5), (10, 9, 4, 28, 8, 10, 7, 15, 4),
        (6, 5, 3, 17, 6, 7, 5, 9, 3))
_H = (.748, .88, .942, .973, 1.016, 1.055, 1.099, 1.151, 1.202, 1.226, 1.268, 1.307)


def _tailor(body):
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
    hip = None
    if ref:
        q = max(ref, key=lambda q: np.prod(np.ptp(q, axis=0)))
        hip = q[:, 0].min(), q[:, 0].max()
    table = []
    for y in _H:
        pieces = _section(tri, y)
        central = [q for q in pieces if q[:, 0].min() < 0 < q[:, 0].max()]
        if central:
            # Above the axilla the section splits into separate throat and
            # nape walls; the collar needs the union envelope, not
            # whichever wall is widest.
            pts = np.concatenate(central)
        elif hip is not None and y < .95:
            # Below the crotch the legs section separately; the tails and
            # underskirt span their convex support, not a single thigh.
            legs = [q for q in pieces if hip[0] <= q[:, 0].mean() <= hip[1]]
            pts = np.concatenate(legs) if legs else _torso(pieces, y)
        else:
            pts = _torso(pieces, y)
        if y > 1.18:
            limit = np.interp(y, (1.18,1.23,1.307), (.146,.143,.158))
            pts = pts[abs(pts[:,0]) < limit]
        if len(pts) < 5 or not pts[:,0].min() < 0 < pts[:,0].max():
            raise ValueError(f'031y requires central fitting contour at {y}')
        table.append((abs(pts[:,0]).max(), pts[:,1].min(), pts[:,1].max()))
    return np.array(table).T


def _arc(block, y, a, ease):
    rx, back, front = (np.interp(y, _H, v) for v in block)
    c, s = np.cos(a), np.sin(a)
    return np.stack(np.broadcast_arrays((rx+ease)*s, y, (front+back)/2 + ((front-back)/2+ease)*c), -1)


def _leaf(block, side, front, u, t):
    # Both side seams follow the same contour up to the underarm; above it
    # they peel apart. At the neckline the fronts meet in a V, not a band.
    top = 1.335 + .009*np.sin(np.pi*u) - .018*u
    hem = 1.024 - ((.079 if front else .037)*(1-u)**1.35) + .011*np.sin(np.pi*u)
    y = hem*(1-t)+top*t
    neck = np.clip((y-(1.169 if front else 1.243))/(top-(1.169 if front else 1.243)),0,1)
    arm = np.clip((y-1.165)/(top-1.165),0,1)
    inner = -.046 + (.49 if front else .42)*neck**1.28
    outer = np.pi/2 - (.68 if front else .78)*arm**.70 + .025*(1-arm)
    theta = inner*(1-u)+outer*u
    a = side*(theta if front else np.pi-theta)
    # The turned lapel swells from the same cut face and dies into the V.
    roll = (.009*np.exp(-((u-.20)/.14)**2)*neck*(1-neck*.35)) if front else 0.
    return _arc(block, y, a, .028+roll + (.004*(1-u)**6 if front and side==1 else 0.))


def _shoulder(front, back, rows):
    t = np.linspace(0, 1, rows)[:,None,None]
    p = front*(1-t)+back*t
    # The cut turns over the sloping shoulder, with its endpoints *on* both
    # garment seams. The centre rises continuously instead of a level shelf.
    p[...,1] += .060*np.sin(np.pi*t[...,0])
    p[...,0] *= 1+.035*np.sin(np.pi*t[...,0])
    return p


def _skirt(block, c, r):
    u = np.linspace(0, 1, c)[None]
    t = np.linspace(0, 1, r)[:, None]
    a = -np.pi-.025 + (2*np.pi+.05)*u
    y = 1.081 - t*(.493+.014*np.maximum(-np.cos(a),0))
    pleat = (.5+.5*np.cos(8*a))**2
    ease = .014+.054*t**1.42 + .018*t**1.6*pleat
    p = _arc(block, y, a, ease)
    p[...,2] -= .003*u**18
    return p


def _tail(block, side, c, r):
    u = np.linspace(0, 1, c)[None]
    t = np.linspace(0, 1, r)[:,None]
    # Inner edges open into a centre-back vent; neither tail is welded to
    # the skirt. The pointed hem lies nearer the vent than the side seam.
    a = side*(np.pi - (.018+.12*t + (.94+.12*t)*u))
    root = 1.008 + .019*u
    tip = (.493 if side<0 else .557) + .180*u**1.8 + .033*(1-u)**6
    y = root*(1-t)+tip*t
    skirt_ease = .014+.072*np.clip((1.081-y)/.50,0,1)**1.42
    p = _arc(block, y, a, skirt_ease+.008+.024*t)
    p[...,2] -= .006+.049*t**1.25*(1-u)+.009*t*np.sin(2*np.pi*u)**2
    return p


def _cuff(side, c, r):
    a = np.linspace(-.025, 2*np.pi+.025, c)[None]
    t = np.linspace(0, 1, r)[:,None]
    axis = .390 + t*(.040+.009*np.maximum(np.cos(a),0)**2)
    # White detachable French cuffs; the turned outside edge opens toward
    # the wrist. Their rings are cloth, cut normal to the actual arm.
    radius = .049+.004*t+.002*np.cos(2*np.pi*t)
    n = radius*np.sin(a)
    d = np.hypot(1,.93)
    return np.stack(np.broadcast_arrays(side*(axis+.93*n/d), 1.45-.93*axis+n/d,
                                        -.019+radius*np.cos(a)), -1)


def build(body, level):
    c,r,sr,kc,kr,tc,tr,cc,cr = _CUT[level]
    block = _tailor(body)
    u = np.linspace(0,1,c)[None]
    t = np.linspace(0,1,r)[:,None]
    pieces = [(shell(_skirt(block,kc,kr),.0021), 'suede', '40404B', 'skirt')]
    for side in (-1,1):
        f = _leaf(block,side,True,u,t)
        b = _leaf(block,side,False,u,t)
        for leaf in (f,b,_shoulder(f[-1],b[-1],sr)):
            pieces.append((shell(leaf,.0022), 'velvet', '24232B', 'fit'))
        pieces.append((shell(_tail(block,side,tc,tr),.0024), 'satin', '292733', 'train'))
        pieces.append((shell(_cuff(side,cc,cr),.0028), 'silk', 'F0EEE5', 'fit'))
    return pieces
