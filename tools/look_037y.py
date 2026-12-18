"""037y: corded berry bodice, gathered bustle and paired falling back lappets.
The other three cuts use only the cutting buck and seam-walking utilities below;
no outfit is constructed by recolouring or passing parameters to another outfit.
"""
from operator import index

import numpy as np

from atelier import shell
from blender_pattern import _section, _torso


def lod(level):
    value = index(level)
    if not 0 <= value < 5:
        raise ValueError("garment LOD must be 0..4")
    return value


def line(n):
    return np.linspace(0., 1., n)


def xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


# Quarter-circle widths and front/back depths from the work-order cutting buck.
# Grade in X and Z separately using the target's connected central hip section.
_STATIONS = np.array([
    [.50,.162,-.082,.064],[.75,.162,-.082,.064],[.90,.159,-.115,.073],
    [.95,.158,-.120,.084],[1.,.139,-.101,.084],[1.05,.108,-.061,.080],
    [1.10,.088,-.054,.087],[1.15,.103,-.071,.099],[1.20,.117,-.085,.137],
    [1.225,.123,-.092,.147],[1.30,.150,-.092,.086],[1.35,.158,-.077,.049],
    [1.38,.097,-.053,.040]])


class Buck:
    def __init__(self, body):
        tri = body['p'][body['f']]
        hip = _torso(_section(tri,.95),.95)
        self.scale = np.ptp(hip,axis=0) / [.316,.204]
        self.offset = (hip.max(axis=0)+hip.min(axis=0))/2 - [0,-.018*self.scale[1]]

    def cloth(self,a,y,ease):
        w,b,f = (np.interp(y,_STATIONS[:,0],v) for v in _STATIONS[:,1:].T)
        return xyz(self.offset[0]+self.scale[0]*(w+ease)*np.sin(a),y,
                   self.offset[1]+self.scale[1]*((b+f)/2+((f-b)/2+ease)*np.cos(a)))


def stitch(points, grounds, lift=0.):
    """Seat a trim or a seam on the actual tessellated cloth, not the ideal spline.
    Intersect horizontal radial rays with the lined grounds. The outermost hit
    on each ray is the dress face, independent of seam winding and UV splits.
    """
    tri=np.concatenate([mesh['p'][mesh['f']] for mesh in grounds]).astype(float)
    p=np.asarray(points,float)
    result=p.copy().reshape(-1,3)
    relief=np.broadcast_to(lift,p.shape[:-1]).ravel()
    a,b,c=tri.transpose(1,0,2)
    ab,ac=b-a,c-a
    for point,offset in zip(result,relief):
        ray=point.copy(); ray[1]=0; ray/=np.linalg.norm(ray)
        h=np.cross(ray,ac); det=np.sum(ab*h,axis=1)
        inv=np.divide(1,det,out=np.zeros_like(det),where=abs(det)>1e-12)
        v=[0,point[1],0]-a
        u=np.sum(v*h,axis=1)*inv
        q=np.cross(v,ab)
        w=(q@ray)*inv
        d=np.sum(ac*q,axis=1)*inv
        hit=(abs(det)>1e-12)&(u>=-1e-6)&(w>=-1e-6)&(u+w<=1.000001)&(d>0)
        if not hit.any():
            raise ValueError(f'Stitch outside its cloth at height {point[1]:.4f}')
        point[[0,2]]=ray[[0,2]]*(d[hit].max()+offset)
    return result.reshape(p.shape)


def walk(n,m,front,back):
    """Keep actual front and back notches among samples at every LOD."""
    return np.r_[line(m+1)[:-1]*front, front+(back-front)*line(n+1)[:-1],
                 back+(np.pi-back)*line(m+1)]


def armscye(a,front,back,yf,yb,drop):
    s=np.clip((a-front)/(back-front),0,1)
    return yf+(yb-yf)*s-(drop+.027)*np.sin(np.pi*s)


def sleeve_seams(root,side,m):
    """Underarm is the actual sewn edge; crown closes behind it, neckward."""
    s=line(m+1)[:,None]
    crest=(1-s)*root[-1]+s*root[0]
    crest[:,0]+=side*.012*np.sin(np.pi*s[:,0])
    crest[:,1]+=.089*np.sin(np.pi*s[:,0])**.88
    return ((root,np.pi*(.28+1.44*line(len(root)))),
            (crest,np.pi*(1.72+.56*line(m+1))))


def arm(side,station,theta,radius):
    # Axis and two perpendicular directions of the lowered A-pose mandrel.
    d=np.hypot(1,.93)
    return xyz(side*(station+.93/d*radius*np.cos(theta)),
               1.45-.93*station+radius/d*np.cos(theta),-.019+radius*np.sin(theta))


def build(body, level):
    l=lod(level); buck=Buck(body)
    n,m,rows,sc,rc=((18,8,14,63,12),(16,7,12,53,10),(12,5,9,43,8),
                    (8,3,7,33,6),(5,2,5,19,4))[l]
    a=walk(n,m,.66,2.41)
    top=armscye(a,.66,2.41,1.329,1.343,.104)
    # Pointed front yoke, gently rising rear collar and a waist basque.
    top+=np.where(a<.66,-.038*np.maximum(0,1-a/.66)**1.4,0)
    hem=1.065-.067*np.maximum(0,np.cos(a))**5-.016*np.maximum(0,-np.cos(a))**3
    t=line(rows)[:,None]; result=[]
    for side in (-1,1):
        y=top+(hem-top)*t
        relief=.026+.004*np.cos(6*a)**6*np.sin(np.pi*t)
        cloth=buck.cloth(side*a,y,relief)
        result.append((shell(cloth,.0021),'velvet','57223b','fit'))
        # Puff is cut along the arm axis. The last two rings narrow back into
        # the cuff, not a horizontal ledge beside the torso.
        u=(1-(1-line(max(6,rows-2)))**1.75)[:,None,None]
        for seam,theta in sleeve_seams(cloth[0,m:m+n+1],side,m):
            ring=arm(side,.251,theta,.052)
            sleeve=(1-u)*seam+u*ring
            normal=arm(side,.251,theta,1.)-arm(side,.251,theta,0.)
            sleeve+=normal*(.039*np.sin(np.pi*u)**1.25)
            result.append((shell(sleeve,.0018),'velvet','57223b','fit'))
            cuff_t=line(2 if l>=3 else 3)[:,None]
            lip=arm(side,.251+.018*cuff_t,theta,.052+.004*cuff_t)
            result.append((shell(lip,.0019),'satin','b66d86','fit'))

    a=np.linspace(-np.pi-.009,np.pi+.009,sc)
    t=line(rc)[:,None]
    # The bell reaches the knee at the front; the extra length and volume
    # are concentrated behind the side seams rather than added all around.
    rear=np.maximum(-np.cos(a),0.)**2
    y=1.070-t*(.378+.073*rear)
    ease=.020+.084*t**.83+.009*t*np.cos(6*a)
    under=buck.cloth(a,y,ease)
    under[...,2]-=.028*t**1.3*rear
    result.append((shell(under,.002),'brocade','722c4c','skirt'))

    u=np.linspace(-1,1,max(9,sc//2)); a=np.pi+1.18*u
    t=line(rc)[:,None]; mid=1-u*u
    top=1.065-.044*u*u
    y=top-t*(.168+.113*mid)+.017*t*np.cos(3*np.pi*u)
    bustle=buck.cloth(a,y,.029+(.078+.033*mid)*t)
    bustle[...,2]-=mid*(.045*t+.086*np.sin(np.pi*t))
    result.append((shell(bustle,.0025),'velvet','62203e','train'))

    # Two narrower hanging leaves start UNDER the puff, not at its outer tip.
    u=np.linspace(-1,1,max(4,sc//5)); t=line(max(3,rc-1))[:,None]
    for side in (-1,1):
        x=side*(.076+.065*t+(.076-.024*t)*u)
        y=.945-.025*u*u-t*(.402-.073*u*u+.031*u)
        z=-.174-.050*(1-u*u)-.122*t+.026*t*u+.009*t*np.cos(2*np.pi*u)
        result.append((shell(xyz(x,y,z),.0022),'satin','823953','train'))
    return result
