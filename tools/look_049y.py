"""049y / Negative-space trouser drafting with opaque contrast side insets.

Front and rear leg blocks meet at the rise (not two cylinders tucked into a
skirt). Each side-cut is closed with its own continuous curved fabric gore.
"""
from operator import index

import numpy as np

from atelier import shell
from blender_pattern import _section, _torso

_STATIONS = np.array([.148,.295,.495,.680,.810,.862,.94,1.025,1.077])
# Extra section heights: the calf and knee-back bulge sit between the design
# stations; a straight interpolation between them cuts through the leg.
_MEASURE = np.array([.148,.20,.295,.40,.495,.60,.680,.75,.81])
_RES = ((21,15,9,13,23),(18,12,7,11,20),(15,10,6,9,16),
        (12,7,5,7,13),(9,5,4,5,10))


def _leg_stations(body, side):
    tri = body['p'][body['f']]
    heights, legs = [], []
    for y in _MEASURE:
        loops = _section(tri,y)
        choices = [p for p in loops if side*np.mean(p[:,0]) > .012]
        if not choices:
            # The four low design stations are required; higher cuts may
            # already be merged into the hip on a given body.
            if y in _STATIONS[:4]:
                raise ValueError(f"049y needs a separate trouser-leg section on side {side} at {y:.3f} m")
            continue
        leg = max(choices,key=lambda p: np.prod(np.ptp(p,axis=0)))
        x,z = (leg.min(axis=0)+leg.max(axis=0))/2
        rx, rz = np.ptp(leg,axis=0)/2
        heights.append(y)
        legs.append((side*x,z,rx,rz))
    return np.asarray(heights), np.array(legs)


def build(body, level):
    level = index(level)
    if not 0 <= level < 5:
        raise ValueError("049y requires a level from 0 to 4")
    rows,cols,ic,tr,tc = _RES[level]
    hip = _torso(_section(body['p'][body['f']],.95),.95)
    sx,sz = np.ptp(hip,axis=0)/[.316,.204]
    # Maintain fly, fork and cuff stations even when only nine rows remain.
    stations = list(_STATIONS)
    while len(stations)<rows:
        i=int(np.argmax(np.diff(stations)))
        stations.insert(i+1,(stations[i]+stations[i+1])/2)
    y = np.array(stations)[:,None]
    s = np.linspace(0,1,cols)
    pieces=[]
    for side in (-1,1):
        hx,legs=_leg_stations(body,side)
        # Front and back meet the continuous saddle at different depths.
        # Flare the ankle, suppress the flare through the knee, then let out
        # at the thigh. The offset on the inseam is smaller than on the outseam.
        # Above the last measured cut the blend to the hip envelope takes over.
        cx,cz,rx,rz=[np.interp(y,hx,c) for c in legs.T]
        ease=np.interp(y,[.148,.295,.495,.680],[.029,.018,.012,.014])
        h=np.clip((y-.810)/.052,0,1)
        h=h*h*(3-2*h)
        w=sx*np.interp(y,[.74,.835,.90,.95,1.,1.05,1.077],
                          [.168,.174,.176,.176,.157,.130,.118])
        b=sz*np.interp(y,[.74,.835,.90,.95,1.,1.05,1.077],
                          [-.105,-.132,-.140,-.143,-.122,-.086,-.078])
        f=sz*np.interp(y,[.74,.835,.90,.95,1.,1.05,1.077],
                          [.092,.098,.100,.108,.107,.105,.107])

        def seam(v, front):
            # v=0 inseam/fly, 1 side. The outseam rotates down the
            # shin, while the waist front/rear curves meet at the side.
            ang=np.pi*v
            r=rx + .007 + ease*(1-np.cos(ang))/2
            x=(1-h)*(cx-r*np.cos(ang)) + h*w*np.sin(ang/2)
            z=(1-h)*(cz+front*(rz+ease)*np.sin(ang))
            z+=h*((b+f)/2+front*(f-b)/2*np.cos(ang/2))
            return np.stack((side*x,np.broadcast_to(y,x.shape),z),axis=-1)

        # Large angular boomerang on the positive side, narrow return inset
        # opposite it. Fully opaque: the negative wedge is a suede splice.
        fp = [.80,.59,.83,.53,.65,.82,.57,.75,.77] if side>0 else [
              .87,.76,.85,.72,.77,.85,.76,.82,.82]
        bp = [.86,.74,.83,.69,.72,.87,.75,.84,.83]
        cf=np.interp(y,_STATIONS,fp)
        cb=np.interp(y,_STATIONS,bp)
        mode='trouser_L' if side>0 else 'trouser_R'
        for sign,bound in ((1,cf),(-1,cb)):
            grid=seam((bound+.009)*s,sign)
            pieces.append((shell(grid[::-1],.0020),'leather','202126',mode))
        transverse=np.linspace(-1,1,ic)
        v=np.where(transverse<0,1+(1-cf)*transverse,1-(1-cb)*transverse)
        grid=np.where((transverse<0)[None,:,None],seam(v,1),seam(v,-1))
        pieces.append((shell(grid[::-1],.0019),'suede','4b515c',mode))

    # Short asymmetric funnel pullover with forward side seams. A high rear
    # yoke and dropped armholes keep the neckline distinct from 049's deep V.
    block=np.array([
        [1.02,.129,-.088,.082],[1.05,.108,-.061,.080],[1.10,.088,-.054,.087],
        [1.15,.103,-.071,.099],[1.20,.117,-.085,.137],[1.225,.123,-.092,.147],
        [1.30,.150,-.092,.086],[1.35,.158,-.077,.049],[1.385,.107,-.068,.040]])
    t=np.linspace(0,1,tr)[:,None]
    necks=[]
    for start in (-1.33,np.pi-1.33):
        a=start+(np.pi+.042)*np.linspace(0,1,tc)+.12*t
        phase=abs(np.arctan2(np.sin(a),np.cos(a)))
        neck=np.interp(phase,[0,.77,1.04,1.4,1.92,2.24,2.60,np.pi],
                       [1.332,1.345,1.318,1.230,1.223,1.285,1.355,1.348])
        hem=1.064+.018*np.sin(a-.44)
        breakline=np.minimum(1.225,neck-.018)
        height=np.where(t<=.5,neck+(breakline-neck)*2*t,
                        breakline+(hem-breakline)*(2*t-1))
        w,b,f=[np.interp(height,block[:,0],c) for c in block[:,1:].T]
        room=.022+.002*np.sin(a+.8)**2 + .005*(1-t)**5
        g=np.stack((sx*(w+room)*np.sin(a),height,
                    sz*((f+b)/2+((f-b)/2+room)*np.cos(a))),axis=-1)
        pieces.append((shell(g,.0017),'knit','292c37','fit'))
        necks.append(g[0])
    # Two shouldered top seams. Follow the polygonal opening at each LOD;
    # the offset right yoke reaches farther towards the centre back.
    def join_at(angle):
        local=(angle+1.33)%(2*np.pi)
        side=(local>=np.pi).astype(int)
        u=(local-side*np.pi)/(np.pi+.042)*(tc-1)
        j=u.astype(int); u=(u-j)[:,None]
        rims=np.asarray(necks)
        return (1-u)*rims[side,j]+u*rims[side,j+1]

    for side in (-1,1):
        u=np.linspace(0,1,max(3,tc//4))
        t=np.linspace(0,1,max(5,tr//2))[:,None]
        fore=join_at(side*(.61+.19*u))
        aft=join_at(side*((2.72 if side>0 else 2.59)-.15*u))
        q=(1-np.cos(np.pi*t))/2
        g=(1-q[...,None])*fore+q[...,None]*aft
        g[...,1]+=(1.408-.004*u-g[...,1])*np.sin(np.pi*t)**.70
        pieces.append((shell(g,.0017),'knit','292c37','fit'))
    return pieces
