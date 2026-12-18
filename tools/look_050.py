"""050 / cropped regatta blouse, square sailor falls and an eight-pleat kick skirt."""
from operator import index

import numpy as np

from atelier import shell
from blender_pattern import _section, _torso


def build(body, level):
    level = index(level)
    if not 0 <= level < 5:
        raise ValueError("050: expected LOD 0..4")
    rows, cols, fold_rows, density = ((14, 25, 15, 4), (12, 21, 12, 3),
                                      (10, 17, 10, 2), (7, 13, 7, 2),
                                      (6, 11, 4, 1))[level]
    hip = _torso(_section(body['p'][body['f']], .951), .951)
    sx, sz = np.ptp(hip, axis=0) / [.31524, .20358]
    pieces = []

    def add(grid, mm, cloth, dye, mode):
        pieces.append((shell(grid, mm / 1000), cloth, dye, mode))

    def blouse(a, y, extra=0):
        a, y = np.broadcast_arrays(a, y)
        h = [1.07, 1.10, 1.15, 1.20, 1.225, 1.30, 1.35, 1.38]
        w = np.interp(y, h, [.121,.111,.128,.144,.151,.178,.179,.132])
        b = np.interp(y, h, [-.090,-.078,-.094,-.110,-.116,-.116,-.102,-.081])
        f = np.interp(y, h, [.107,.114,.125,.161,.172,.111,.079,.069])
        rear_dart = (.044*np.sin(a)**2*np.clip(-np.cos(a)/.33,0,1)
                     *np.clip((y-1.195)/.046,0,1)*np.clip((1.405-y)/.051,0,1))
        return np.stack((sx*(w+extra)*np.sin(a), y,
                         sz*((f+b)/2+((f-b)/2+extra)*np.cos(a)-rear_dart)), axis=-1)

    def yoke(front, u):
        return np.interp(abs(u), [0,.32,.48,.60,.70,.82,1],
                         [1.277 if front else 1.337,1.402,1.408,1.359,1.243,1.216,1.208])

    u = np.interp(np.linspace(-1,1,cols),[-1,-.75,-.5,-.25,0,.25,.5,.75,1],
                  [-1,-.77,-.48,-.32,0,.32,.48,.77,1])
    outline_u = u
    t = np.linspace(0, 1, rows)[:, None]
    for front in (True, False):
        a = (0 if front else np.pi) + 1.585*u
        high = yoke(front, u)
        y = high*(1-t) + (1.079+.011*np.cos(2*a))*t
        add(blouse(a,y,.003*t**6), 1.8, 'knit', '8acde2', 'fit')

    # The bridges join the high points on the two scooped armscyes. The
    # collar passes over each bridge rather than floating between the falls.
    for side in (-1, 1):
        width = np.linspace(.32,.48,max(3,cols//3))
        v = np.linspace(0,1,max(3,rows//2))[:,None,None]
        seams=[]
        for k,axis in ((0,side*width),(1,-side*width)):
            mesh=pieces[k][0]; half=len(mesh['p'])//2
            row=.5*(mesh['p'][:cols]+mesh['p'][half:half+cols])
            seams.append(np.stack([np.interp(axis,outline_u,h) for h in row.T],-1))
        a,b=seams
        bridge = (1-v)*a+v*b
        bridge[...,1] += .022*np.sin(np.pi*v[...,0])
        add(bridge,1.7,'knit','8acde2','fit')

    # One broad square panel on the back. Both front blades actually pass
    # over its top seam, then converge at the scarf slide.
    u = np.linspace(-1,1,max(7,cols//2))
    v = np.linspace(0,1,max(3,rows//2))[:,None]
    a = np.pi+.76*u
    y = (1.339+.065*np.minimum(abs(u)/.67,1))*(1-v)+(1.224+.009*u*u)*v
    add(blouse(a,y,.003+.005*v),1.65,'satin','edf3df','fit')
    for side in (-1,1):
        u = np.linspace(0,1,max(3,cols//4))
        v = np.linspace(0,1,max(5,rows))[:,None,None]
        back = blouse(side*(np.pi-(.51+.245*u)),1.403+.001*u,.005)
        shoulder = blouse(side*(.51+.245*u),1.402+.006*u,.004)
        # Quadratic route segmented at the shoulder; eased crown is sewn
        # to its bridge, not a straight chord through the neck.
        p = np.minimum(2*v,1)*shoulder+(1-np.minimum(2*v,1))*back
        p[...,1] += (.023*np.sin(np.pi*np.minimum(2*v,1)))[...,0]
        lift = np.maximum(2*v-1,0)[...,0]
        lower = blouse(side*((.51+.245*u)*(1-lift)+(.015+.12*u)*lift),
                       (1.402+.006*u)*(1-lift)+(1.263+.013*u)*lift,.005)
        p = np.where(v>.5,lower,p)
        add(p,1.65,'satin','edf3df','fit')

    # A compressed silk slide with a real return and two differently cut ends.
    a = np.linspace(0,2*np.pi+.09,max(8,cols//2))
    v = np.linspace(0,1,max(3,rows//3))[:,None]
    x = (.015+.006*np.sin(np.pi*v))*np.cos(a)
    y = 1.283-.029*v+.003*np.sin(a)
    z = .153+.013*np.sin(a)+.004*np.sin(np.pi*v)
    add(np.stack(np.broadcast_arrays(sx*x,y,sz*z),-1),2.2,'silk','293f6d','fit')
    for side in (-1,1):
        u = np.linspace(-1,1,max(3,cols//5))
        v = np.linspace(0,1,max(4,rows//2))[:,None]
        x = side*(.006+.036*v+(.008+.007*v)*u)
        y = 1.263-v*(.091 if side<0 else .068)+.014*v*u
        z = .159+.021*np.sin(np.pi*v)+.006*v*u
        add(np.stack(np.broadcast_arrays(sx*x,y,sz*z),-1),1.15,'silk','293f6d','fit')

    # Deliberately unequal knife pleats; every LOD samples each valley,
    # lip and shallow return. The dropped left quarter is part of the cut.
    spans = np.array([.79,.94,.67,.87,.70,.85,.73,.73])
    edges = np.r_[0, np.cumsum(spans/spans.sum()*(2*np.pi+.025))]
    corners = np.array([0,.30,.76,1.])
    phase = np.concatenate([np.linspace(a,b,density,endpoint=False)
                            for a,b in zip(corners,corners[1:])])
    s = np.r_[np.tile(phase,8),1.]
    a = np.concatenate([lo+(hi-lo)*phase for lo,hi in zip(edges,edges[1:])]+[edges[-1:]])-.50
    v = np.linspace(0,1,fold_rows)[:,None]
    fold = np.interp(s,corners,[0,1,.30,0])
    y = 1.091-v*(.315+.079*(1-np.sin(a))/2+.018*np.cos(3*a))
    ease = np.interp(y,[.66,.85,.95,1.,1.055,1.091],[.237,.200,.188,.170,.141,.123])
    radius = ease+(.002+.034*v**1.35)*fold
    depth = np.interp(y,[.66,.85,.95,1.,1.055,1.091],[.193,.151,.139,.128,.100,.097])
    z = -.009+(depth+.014+(.002+.031*v**1.35)*fold)*np.cos(a)
    add(np.stack((sx*radius*np.sin(a),y,sz*z),-1),1.9,'satin','497ba7','skirt')
    return pieces
