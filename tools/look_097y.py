"""097y / single-shoulder hibiscus column; broad bias folds release into a back fan."""
from operator import index

import numpy as np

from atelier import shell
from blender_pattern import _section, _torso
from look_097 import _printed_faces  # dye transfer only; no garment or cut is shared


def build(body, level):
    level = index(level)
    if not 0 <= level < 5:
        raise ValueError("097y: expected LOD 0..4")
    rows,cols = ((22,28),(19,24),(15,19),(11,15),(7,11))[level]
    tape = _torso(_section(body['p'][body['f']],.952),.952)
    sx,sz = np.ptp(tape,axis=0)/[.31448,.20316]
    parts = []
    body_dye = '245c59'

    def add(grid,thick,mat,dye,mode):
        mesh = shell(grid,thick)
        parts.append((mesh,mat,dye,mode))
        return mesh

    def neck(x,front):
        # Run from a high, broad left shoulder diagonally across the front;
        # at the far side and across the back there is no second strap.
        return np.interp(x,[-1,-.83,-.69,-.58,-.39,-.22,0,.5,1],
                         [1.203,1.211,1.243,1.403,1.408,1.338,1.302,1.263,1.210]
                         if front else
                         [1.203,1.211,1.240,1.403,1.409,1.321,1.268,1.245,1.210])

    def stone(a,y,extra):
        h = [.24,.54,.76,.90,.95,1.,1.05,1.10,1.15,1.20,1.225,1.30,1.35,1.38]
        w = np.interp(y,h,[.235,.214,.193,.183,.180,.164,.134,.117,.133,.148,.156,.173,.179,.153])
        b = np.interp(y,h,[-.166,-.154,-.142,-.139,-.145,-.125,-.085,-.080,-.097,-.110,-.119,-.117,-.103,-.085])
        f = np.interp(y,h,[.151,.139,.122,.100,.109,.111,.107,.113,.127,.165,.174,.113,.080,.066])
        dart = (.051*np.sin(a)**2*np.clip(-np.cos(a)/.34,0,1)
                * np.clip((y-1.18)/.047,0,1)*np.clip((1.411-y)/.048,0,1))
        return np.stack((sx*(w+extra)*np.sin(a),y,
                         sz*((b+f)/2+((f-b)/2+extra)*np.cos(a)-dart)),-1)

    def gown(front,u,t):
        a = 1.599*u if front else np.pi-1.599*u
        high = neck(u,front)
        hem = (.284 if front else .246)+.012*np.cos(2*a+.5)
        y = (1-t)*high+t*hem
        drop = np.clip((1.086-y)/.80,0,1)
        # Three broad cut-on folds twist from the left hip towards the
        # right-front foot. Radius, not a horizontal tier, builds the flare.
        bias = a+.77*drop
        folds = .5+.5*np.cos(3*bias-.32)
        extra = (.004+.043*drop**.72)*folds**2+.002*drop
        extra += .019*np.exp(-((y-.95)/.10)**2)
        return stone(a,y,extra)

    u = np.interp(np.linspace(-1,1,cols),[-1,-.8,-.6,-.4,-.2,0,1],[-1,-.80,-.58,-.39,-.22,0,1])
    # Keep samples at bust, hip and high thigh even on the distant column.
    t = np.interp(np.linspace(0,1,rows),[0,.34,.60,1],[0,.13,.34,1])[:,None]
    front = add(gown(True,u,t),.00185,'silk',body_dye,'dress')
    back = add(gown(False,u,t),.00185,'silk',body_dye,'dress')
    # Stitch the one shoulder over the crown. Top edge samples match the
    # two actual cut edges (linear interpolation of the exported rows).
    us = np.linspace(-.58,-.39,max(3,cols//4))
    cross = np.linspace(0,1,max(3,rows//3))[:,None,None]
    edges = []
    for cloth in (front,back):
        h = len(cloth['p'])//2
        p = (cloth['p'][:cols]+cloth['p'][h:h+cols])/2
        edges.append(np.stack([np.interp(us,u,col) for col in p.T],-1))
    bridge = edges[0]*(1-cross)+edges[1]*cross
    bridge[...,1] += .025*np.sin(np.pi*cross[...,0])
    add(bridge,.00185,'silk',body_dye,'fit')

    # Separate opaque half-slip, shorter than the full-length floral face.
    v = np.unique(np.round(np.r_[np.linspace(0,1,max(4,rows//2)),.18,.30],8))[:,None]
    a = np.linspace(.73,2*np.pi+.76,max(15,cols+2))
    y = 1.067-v*(.566+.012*np.cos(a))
    add(stone(a,y,.003-.001*v),.00155,'knit','385d59','skirt')

    # A biased fan is sewn across the left-back waist and releases at the
    # knee. Its central trough is longer; the outside edges sweep sideways.
    v = np.linspace(0,1,max(5,rows//2))[:,None]
    w = np.linspace(-1,1,max(5,cols//2))
    a = np.pi+.72+.43*w+v*(-.26+.48*w)
    y = 1.039+.023*w-v*(.813-.091*w*w+.023*w)
    fan = .008+.062*v**1.2+(.006+.032*v)*(.5+.5*np.cos(np.pi*(1.65*w-.26*v)))**2
    add(stone(a,y,fan),.00155,'satin','316c62','train')

    # The diagonal spray and smaller rear bloom are actual dye silhouettes:
    # separate broad hibiscus petals with an offset pollen eye. They remain
    # printed onto the same draped triangles, not suspended flat flower pins.
    for fabric,marks in ((front,((.33,.37,.065),(.62,.68,.084))),
                         (back,((.52,.60,.056),))):
        petals,eyes = [],[]
        for cx,cy,r in marks:
            for i in range(5):
                theta = .34+i*2*np.pi/5
                axis = np.array([np.cos(theta),.56*np.sin(theta)])*r
                normal = np.array([-np.sin(theta),.56*np.cos(theta)])*r
                origin = np.array([cx,cy])
                petals.append([origin+.14*axis,origin+.48*axis+.32*normal,
                               origin+.91*axis+.22*normal,origin+axis-.07*normal,
                               origin+.69*axis-.29*normal])
            a = np.linspace(0,2*np.pi,7)[:-1]
            eyes.append(np.stack((cx+r*.20*np.cos(a),cy+.56*r*.20*np.sin(a)),-1))
        for masks,dye in ((petals,'e98b76'),(eyes,'f0c471')):
            parts.append((_printed_faces(fabric,(rows,cols),masks),'silk',dye,'dress'))
    return parts
