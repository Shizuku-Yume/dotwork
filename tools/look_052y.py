"""Mist coat: a long open-front voile with a rear fan over a short two-piece."""
import numpy as np

from atelier import shell
from blender_pattern import _section, _torso


def build(body, level):
    if not isinstance(level, (int, np.integer)) or not 0 <= level < 5:
        raise ValueError("Expected LOD 0..4")
    columns, belt_rows, coat_rows, bridge_rows = ((51,14,24,13),(43,12,19,11),
        (33,10,15,9),(23,8,11,7),(15,5,7,5))[level]
    hip = _torso(_section(np.asarray(body['p'])[body['f']], .95), .95)
    sx, center = np.ptp(hip[:,0])/.316, (hip[:,0].min()+hip[:,0].max())*.5
    pieces=[]

    def stitch(grid,dye,fabric,binding,gauge):
        grid=np.array(grid)
        grid[...,0]=center+sx*grid[...,0]
        pieces.append((shell(grid,gauge),fabric,dye,binding))

    def foundation(a,y,flare=0):
        ys=[.70,.79,.90,.95,1.,1.05,1.10,1.15,1.20,1.225,1.28]
        w=np.interp(y,ys,[.190,.184,.178,.175,.159,.132,.114,.132,.151,.151,.161])
        f=np.interp(y,ys,[.105,.100,.099,.108,.110,.108,.117,.133,.167,.172,.161])
        b=np.interp(y,ys,[.126,.124,.137,.144,.125,.091,.085,.099,.114,.120,.117])
        return np.stack(((w+flare)*np.sin(a),y, .5*(f-b)+(.5*(f+b)+flare)*np.cos(a)),-1)

    # Two opaque pieces: a gently curved bandeau, with its lower edge caught
    # inside the separate high-rise, short wrap skirt at the natural waist.
    a=np.linspace(-np.pi-.004,np.pi+.008,columns)
    high=1.212+.022*np.cos(a)-.007*np.sin(2*a)
    low=1.053+.010*np.cos(a)
    stitch([foundation(a,high*(1-t)+low*t) for t in np.linspace(0,1,belt_rows)],
           '537f80','satin','fit',.0019)
    waist=low+.016
    hem=.798+.026*np.sin(a-.64)+.013*np.cos(2*a)
    stitch([foundation(a,waist*(1-t)+hem*t,.003+.015*t*t) for t in np.linspace(0,1,belt_rows)],
           '435e68','silk','skirt',.0022)

    # The coat has a dropped, shaped hip seam. The lower back is cut on a
    # widening fan, not glued to the two thighs. The top/hem reuse this exact seam.
    # Allocate the shoulder interval explicitly, even in the last pattern.
    pin=np.linspace(.49,.84,max(2,columns//8))
    root_angles=np.sort(np.r_[pin,np.pi-pin,np.pi+pin,2*np.pi-pin])
    candidates=np.linspace(.42,2*np.pi-.42,columns)
    free=columns-len(root_angles)
    # Fill the remaining chart by bisecting its broadest free arc. No new
    # column may land INSIDE a reserved shoulder interval.
    points=list(np.r_[candidates[0],root_angles,candidates[-1]])
    points.sort()
    for _ in range(free-2):
        arcs=np.diff(points)
        mid=(np.array(points[:-1])+points[1:])/2
        ang=np.arccos(abs(np.cos(mid)))
        arcs[(ang>=pin[0])&(ang<=pin[-1])]=0
        i=np.argmax(arcs)
        points.insert(i+1,mid[i])
    cut=(np.asarray(points)-.42)/(2*np.pi-.84)
    def angle(u):
        return .42+(2*np.pi-.84)*u

    def neckline(a):
        side=np.sin(a)
        return 1.226+.064*np.exp(-((np.abs(side)-.60)/.14)**2)-.024*side**4

    def coat(u,t,upper):
        a=angle(u)
        front=np.cos(a)
        anchor=.995+.014*front
        turn=np.exp(-(np.minimum(u,1-u)/.067)**2)
        if upper:
            y=(1-t)*neckline(a)+t*anchor
            # Front lips turn back, away from the opaque stole.
            ease=.018+.010*turn+.009*(1-t)
            return foundation(a,y,ease)
        hem=.519+.130*front + .018*np.sin(2*a-.7)
        y=(1-t)*anchor+t*hem
        spread=(.045+.071*(1-front)*.5)*t**1.2
        flutes=(.013+.013*np.cos(6*a+.54*t))*t*t*(1-front)*.5
        grid=foundation(a,y,.018+.010*turn+spread+flutes)
        grid[:,2]-=.088*t*t*((1-front)*.5)**2
        return grid

    stitch([coat(cut,t,True) for t in np.linspace(0,1,belt_rows)],
           'b5d6ca','organza','fit',.0016)
    # Three gores share meridian seams. The rear fan is an independent
    # lined panel, small enough for the official pinned-panel solver at LOD0.
    lower=np.asarray([coat(cut,t,False) for t in np.linspace(0,1,coat_rows)])
    cuts=(0,columns//3,columns-1-columns//3,columns-1)
    for start,stop in zip(cuts,cuts[1:]):
        stitch(lower[:,start:stop+1],'b5d6ca','organza','train',.0016)

    # Both shoulder facings pick up front and back intervals of the actual
    # coat neckline. They narrow gently over the shoulder, with no loose collar.
    for side in (-1,1):
        a=side*pin
        back=side*np.pi-a
        def u_for(theta):
            return (theta%(2*np.pi)-.42)/(2*np.pi-.84)
        fore, rear=coat(u_for(a),0,True),coat(u_for(back),0,True)
        bridge=[]
        for v in np.linspace(0,1,bridge_rows):
            crest=np.sin(np.pi*v)
            t=.5*(1-np.cos(np.pi*v))
            p=fore*(1-t)+rear*t
            p[:,1]+=(1.393-.5*(fore[:,1]+rear[:,1]))*crest
            p[:,0]+=side*.009*crest
            bridge.append(p)
        stitch(bridge,'91bab2','chiffon','fit',.00165)
    return pieces
