"""054y / two-vent short leather trench. Front and back are continuous
shoulder-to-hem cuts; the dark inner skirt is independent of both vents.
"""
from operator import index

import numpy as np

from atelier import shell
from blender_pattern import _section, _torso

_S = np.array([
    [.68,.162,-.082,.064],[.75,.162,-.082,.064],[.90,.159,-.115,.073],
    [.95,.158,-.120,.084],[1.,.139,-.101,.084],[1.05,.108,-.061,.080],
    [1.10,.088,-.054,.087],[1.15,.103,-.071,.099],[1.20,.117,-.085,.137],
    [1.225,.123,-.092,.147],[1.30,.150,-.092,.086],[1.35,.158,-.077,.049],
    [1.39,.100,-.057,.036]])
_RES=((15,23,10,21,8,17),(13,20,8,18,7,15),(11,16,7,15,6,12),
      (9,13,5,12,5,10),(7,10,4,9,4,8))


def build(body, level):
    level=index(level)
    if not 0<=level<5:
        raise ValueError("054y requires a level from 0 to 4")
    rows,cols,ar,ac,kr,kc=_RES[level]
    hip=_torso(_section(body['p'][body['f']],.95),.95)
    sx,sz=np.ptp(hip,axis=0)/[.316,.204]

    def surface(a,y,room):
        a,y,room=np.broadcast_arrays(a,y,room)
        w,b,f=[np.interp(y,_S[:,0],c) for c in _S[:,1:].T]
        return np.stack((sx*(w+room)*np.sin(a),y,
                         sz*((b+f)/2+((f-b)/2+room)*np.cos(a))),axis=-1)

    def coat(mid,u,t):
        # One flowing leather front and one longer rear. Below the hip their
        # side edges retreat from one another, rather than cutting a slit
        # through a third full-length coat mesh underneath.
        opening=np.clip((t-.62)/.38,0,1)
        opening=opening*opening*(3-2*opening)
        a=mid+(2*u-1)*(np.pi/2+.033-.30*opening)
        phase=abs(np.arctan2(np.sin(a),np.cos(a)))
        top=np.interp(phase,[0,.55,.88,1.09,1.42,1.81,2.16,2.47,np.pi],
                      [1.316,1.332,1.335,1.306,1.229,1.222,1.262,1.346,1.355])
        hem=(.779 if mid==0 else .749)+.034*np.sin(np.pi*(u-.5))**2
        y=top+t*(hem-top)
        ease=.032 + .043*np.clip((1.01-y)/.25,0,1)**1.3
        # Topstitch roll at the turn; no horizontal ledge at the flare.
        return surface(a,y,ease+.0023*np.exp(-((1-t)/.045)**2))

    result=[]
    for mid in (0,np.pi):
        t=np.linspace(0,1,rows)[:,None]
        u=np.linspace(0,1,cols)
        result.append((shell(coat(mid,u,t),.0026),'leather','59423b','dress'))

    # The throat of the front shield is caught into the front neckline.
    # Its diagonal closing edge stops above the waist and is not a second hem.
    t=np.linspace(0,1,max(4,rows//2))[:,None]
    u=np.linspace(0,1,max(4,cols//2))
    a=(-.55+.56*t)+(.82-.30*t)*u
    top=1.314+.016*u
    y=top-t*(.256-.054*u)
    result.append((shell(surface(a,y,.033+.009*t+.002*np.sin(np.pi*u)),.0021),
                   'leather','62483e','fit'))

    # A floating-back storm yoke: only the top is sewn; the centre back is
    # lower than the sides. Keep every edge on the rear half of the coat.
    u=np.linspace(-1,1,max(7,cols//2))
    a=np.pi+1.07*u
    t=np.linspace(0,1,max(3,rows//2))[:,None]
    top=np.interp(abs(u),[0,.62,1],[1.351,1.342,1.262])
    y=top-t*(.114-.062*abs(u))
    result.append((shell(surface(a,y,.034+.014*t**1.5),.0022),
                   'suede','71584e','fit'))

    gussets=[]
    for side in (-1,1):
        # Cuff is normal to the sloping forearm, not a tube around a
        # horizontal guide. The crown undercuts the armscye at the root.
        t=np.linspace(0,1,ar)[:,None]
        ang=side*(np.linspace(0,2*np.pi+.055,ac)+np.pi)
        c,s=np.cos(ang),np.sin(ang)
        span=.157+.204*t+.023*t*c
        rad=.058-.010*t+.0025*t**9
        x=side*(span-(1-t)*(.012*np.maximum(-c,0)**2+.011*np.maximum(s,0)+.001))
        y=1.45-.93*span+np.hypot(1,.93)*rad*c
        z=-.019+rad*s
        sleeve=np.stack((x,y,z),axis=-1)
        result.append((shell(sleeve,.0023),'leather','59423b','fit'))
        # Bias gusset between the swept front armscye and the sleeve head.
        # Both seams use actual tessellated edges rather than smooth guides.
        across=np.linspace(0,1,max(5,ac//3))
        front_angle=.92+.57*across
        front_u=(.5+side*front_angle/(np.pi+.066))*(cols-1)
        first=coat(0,np.linspace(0,1,cols),0)
        sleeve_angle=.57+1.99*across
        sleeve_u=((side*sleeve_angle-np.pi)%(2*np.pi))/(2*np.pi+.055)*(ac-1)
        a=np.column_stack([np.interp(front_u,np.arange(cols),v) for v in first.T])
        b=np.column_stack([np.interp(sleeve_u,np.arange(ac),v) for v in sleeve[0].T])
        join=np.linspace(0,1,max(3,ar//2))[:,None,None]
        bridge=(1-join)*a+join*b
        bridge[...,2]+=.003*np.sin(np.pi*join[...,0])
        gussets.append((shell(bridge,.0020),'leather','59423b','fit'))

    # The inner skirt closes the opening without bridging the two coat tails.
    for mid in (0,np.pi):
        u=np.linspace(-1,1,kc)
        t=np.linspace(0,1,kr)[:,None]
        a=mid+u*(np.pi/2+.025)
        y=1.067+t*(.747+.011*np.cos(2*a)-1.067)
        result.append((shell(surface(a,y,.017+.028*t**1.4),.0017),
                       'knit','353038','skirt'))
    return result + gussets
