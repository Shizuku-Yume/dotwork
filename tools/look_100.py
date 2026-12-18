"""100 / Obsidian. Soft smoke ground and bias-folded black facets.
The shards are separate flat-cut facets, not solid plates or a painted motif.
"""
from operator import index

import numpy as np

from atelier import shell
from blender_pattern import _section, _torso

# y / half width / rear / fore (metres), excluding the lowered arms.
_BLOCK = np.array([
    [.68,.162,-.082,.064], [.75,.162,-.082,.064], [.90,.159,-.115,.073],
    [.95,.158,-.120,.084], [1.,.139,-.101,.084], [1.05,.108,-.061,.080],
    [1.10,.088,-.054,.087], [1.15,.103,-.071,.099], [1.20,.117,-.085,.137],
    [1.225,.123,-.092,.147], [1.30,.150,-.092,.086], [1.35,.158,-.077,.049],
    [1.385,.107,-.068,.040],
])
_DENSITY = ((15,26,10,13), (13,21,8,11), (11,17,7,9),
            (9,13,5,7), (7,10,4,5))


def build(body, level):
    level = index(level)
    if not 0 <= level < 5:
        raise ValueError("100 requires a level from 0 to 4")
    nr, nc, fr, fc = _DENSITY[level]
    hoop = _torso(_section(body["p"][body["f"]], .95), .95)
    sx = np.ptp(hoop[:, 0]) / .316
    sz = np.ptp(hoop[:, 1]) / .204

    def surface(a, y, ease):
        a, y, ease = np.broadcast_arrays(a, y, ease)
        w, b, f = [np.interp(y, _BLOCK[:, 0], v) for v in _BLOCK[:, 1:].T]
        return np.stack((sx*(w+ease)*np.sin(a), y,
                         sz*((b+f)/2 + ((f-b)/2+ease)*np.cos(a))), axis=-1)

    def ground(a, t):
        phase = np.abs(np.arctan2(np.sin(a), np.cos(a)))
        neck = np.interp(phase, [0,.66,1.,1.43,1.82,2.25,2.55,np.pi],
                         [1.298,1.333,1.315,1.232,1.226,1.299,1.35,1.344])
        hem = .755 + .026*np.sin(a+.65) - .026*np.cos(2*a-.5)
        y = (1-t)*neck + t*hem
        ease = .023 + .046*np.clip((1.01-y)/.28, 0, 1)**1.3
        return surface(a, y, ease)

    cloth = []
    grounds = []
    # Two continuous bias seams descend from the armholes, turning at the
    # waist; overlap the cuts slightly so the smoke ground remains opaque.
    t = np.linspace(0,1,nr)[:,None]
    u = np.linspace(0,1,nc)
    for a0 in (-1.48, np.pi-1.48):
        a = a0 + (np.pi+.068)*u + .09*t
        g = ground(a,t)
        grounds.append(g)
        cloth.append((shell(g, .0016), "suede", "484953", "dress"))

    def stitch(angle, y):
        # Pin to the actual tessellated ground. Sewing to a mathematically
        # smooth ellipse leaves a conspicuous air gap on coarse faceted LODs.
        top=ground(angle,0)[:,1]
        hem=ground(angle,1)[:,1]
        v=np.clip((top-y)/(top-hem),.025,.97)
        theta=(angle+1.48-.09*v)%(2*np.pi)
        sector=(theta>=np.pi).astype(int)
        u=(theta-sector*np.pi)/(np.pi+.068)
        R,C=v*(nr-1),u*(nc-1)
        i,j=R.astype(int),C.astype(int)
        V,U=(R-i)[:,None],(C-j)[:,None]
        g=np.asarray(grounds)
        a,b,c,d=g[sector,i,j],g[sector,i,j+1],g[sector,i+1,j+1],g[sector,i+1,j]
        ac=np.sum((a-c)**2,axis=1)<=np.sum((b-d)**2,axis=1)
        return np.where(ac[:,None],np.where(U>=V,(1-U)*a+(U-V)*b+V*c,
                                            (1-V)*a+U*c+(V-U)*d),
                        np.where(U+V<=1,(1-U-V)*a+U*b+V*d,(1-V)*b+(U+V-1)*c+(1-U)*d))

    # pattern: top angles, tip angle, root Y, tip Y, ridge position. Change
    # both the fall and the width of each cut. Ridges stay on actual columns.
    cuts = [
        (-1.21,.15,-.12,1.295,1.061,.38),
        (.21,1.23,.68,1.284,1.105,.64),
        (2.15,3.86,3.58,1.307,1.118,.46),
        (-1.68,-.12,-.83,1.039,.706,.38),
        (-.05,1.43,1.02,1.009,.755,.61),
        (1.56,2.95,2.53,1.028,.681,.43),
        (3.04,4.55,3.85,.999,.727,.60),
    ]
    for k, (left,right,tip,root,hem,crease) in enumerate(cuts):
        t = np.linspace(0,1,fr)[:,None]
        u = np.interp(np.linspace(0,1,fc), [0,.5,1], [0,crease,1])
        # A narrow clipped tip, not coincident vertices at a point.
        a = (1-t)*(left+(right-left)*u) + t*(tip+.25*(u-.5))
        y = (1-t)*(root+.016*(u-.5)) + t*(hem+.033*abs(u-crease))
        ridge = 1-np.where(u <= crease, (crease-u)/crease, (u-crease)/(1-crease))
        foundation = .023 + .046*np.clip((1.01-y)/.28,0,1)**1.3
        ease = foundation + .0015 + t*(.015+.021*ridge) + .005*ridge
        dye = ("23242d","302f39","252832")[k%3]
        g=surface(a,y,ease)
        g += (1-t)[...,None]**3 * (stitch(a[0],y[0])-g[0])
        cloth.append((shell(g,.0017), "satin", dye,
                      "fit" if k < 3 else "skirt"))
    # One smoked shoulder seam carries the offset upper folds. Its narrow
    # rear anchor is inset from the free points of the three folded fronts.
    u=np.linspace(0,1,max(4,fc//2))
    v=np.linspace(0,1,max(5,fr//2))[:,None]
    fa=.53+.28*u
    ba=2.70-.20*u
    fore=stitch(fa,ground(fa,0)[:,1]-.008)
    aft=stitch(ba,ground(ba,0)[:,1]-.008)
    q=(1-np.cos(np.pi*v))/2
    bridge=(1-q[...,None])*fore+q[...,None]*aft
    bridge[...,1]+=(1.409-.005*u-bridge[...,1])*np.sin(np.pi*v)**.67
    cloth.append((shell(bridge,.0016),"suede","484953","fit"))
    return cloth
