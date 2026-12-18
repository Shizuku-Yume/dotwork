"""091y: a continuous porcelain-white tea dress, cobalt transfers and one flounce."""
import numpy as np

from atelier import shell
from look_037y import Buck, arm, armscye, line, lod, sleeve_seams, stitch, walk


def build(body, level):
    l=lod(level); buck=Buck(body)
    n,m,r,sc,rc=((17,8,17,75,9),(14,7,14,61,8),(11,5,12,49,6),
                 (8,4,9,37,4),(5,2,7,17,3))[l]
    a=walk(n,m,.54,2.55)
    top=armscye(a,.54,2.55,1.340,1.345,.114)
    top-=.009*np.where(a<.54,np.cos(np.pi/2*a/.54)**2,0)
    end=.752-.024*np.cos(2*a)+.048*np.cos(a)
    def ease(y,angle):
        flare=np.clip((1.06-y)/.32,0,1)
        return .029+flare**1.22*(.081+.008*np.cos(4*angle))
    result=[]
    t=line(r)[:,None]
    for side in (-1,1):
        y=top+(end-top)*t
        g=buck.cloth(side*a,y,ease(y,a))
        result.append((shell(g,.0023),'silk','e3e2df','dress'))
        # Petal sleeves descend toward the outer cuff instead of gathering
        # back into a puff. Crown and underarm share their cut edges.
        for seam,theta in sleeve_seams(g[0,m:m+n+1],side,m):
            v=(1-(1-line(max(3,r//3)))**(1.7 if l<4 else 1.0))[:,None,None]
            station=.290+.038*np.cos(theta)
            ring=arm(side,station,theta,.078+.009*np.cos(3*theta))
            cap=(1-v)*seam+v*ring
            result.append((shell(cap,.0019),'brocade','41648b','fit'))

    # One ruffle and no underlying duplicate bell: the dress is the lining up
    # to its sewing line. Carry the same four-gore profile through that line.
    a=np.linspace(-np.pi-.007,np.pi+.007,sc); t=line(rc)[:,None]
    y0=.752-.024*np.cos(2*a)+.048*np.cos(a)
    wave=np.cos((12,12,10,8,6)[l]*a)
    # Porcelain bell: a short front and a single swept-back fluted edge.
    drop=.183+.020*wave-.097*np.cos(a)
    width=.071+.026*wave-.038*np.cos(a)
    y=y0-t*drop
    g=buck.cloth(a,y,ease(y0,a)+t*width)
    result.append((shell(g,.0021),'satin','cad5de','skirt'))
    lip=line(2 if l>=3 else 3)[:,None]
    rim=buck.cloth(a,y[-1]-.009*lip,ease(y0,a)+width+.003*lip)
    result.append((shell(rim,.0016),'silk','32557d','skirt'))

    # Blue-and-white pottery decoration is a shaped on-cloth appliqué, not
    # a blue recolour. Two winding stems carry lobed five-petal roundels.
    # Their angular coordinates grade with the same buck as the dress.
    t=line(max(6,n+2))[:,None]
    u=line(2 if l>=2 else 3)
    for side in (-1,1):
        y=1.235-.321*t+.002*u
        alpha=side*(.17+.30*np.sin(np.pi*1.15*t)+.024*u)
        g=buck.cloth(alpha,y,ease(y,alpha)+.0023)
        g=stitch(g,[result[i][0] for i in (0,3)],.0003+.0004*u)
        result.append((shell(g,.0015),'embroidery','446a93','dress'))
    for yc,ac,d in ((1.195,.35,.023),(1.126,-.46,.021),(.965,.38,.028)):
        a=np.linspace(.01,2*np.pi+.025,(39,33,27,21,13)[l])
        rr=(.75+.25*np.cos(5*a))[None,:]
        ring=(.40+.60*line(3 if l<3 else 2)[:,None])*rr
        angle=ac+d*ring*np.sin(a)/.142
        y=yc+d*ring*np.cos(a)
        rose=buck.cloth(angle,y,ease(y,angle)+.004+.002*ring)
        rose=stitch(rose,[result[i][0] for i in (0,3)],.0002+.0006*ring)
        result.append((shell(rose,.0014),'embroidery','32557d','dress'))
    return result
