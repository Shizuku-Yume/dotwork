"""163: red service jacket with cloth buttons, knife pleats, bib apron and purse."""
import numpy as np

from atelier import shell
from look_037y import Buck, arm, armscye, line, lod, sleeve_seams, walk, xyz


def build(body, level):
    l=lod(level); buck=Buck(body)
    n,m,r,c,k=((15,7,13,79,10),(13,6,11,67,8),(10,5,9,55,7),
               (7,3,7,37,5),(6,2,5,19,3))[l]
    a=walk(n,m,.71,2.39)
    top=armscye(a,.71,2.39,1.341,1.343,.110)
    top-=np.where(a<.71,.056*(1-a/.71),0)
    result=[]
    for side in (-1,1):
        t=line(r)[:,None]
        hem=1.036-.026*np.cos(a)**4+.006*side*np.maximum(np.cos(a),0)
        y=top+(hem-top)*t
        grid=buck.cloth(side*a,y,.028+.009*t**1.5)
        result.append((shell(grid,.0024),'suede','993c39','fit'))
        for seam,theta in sleeve_seams(grid[0,m:m+n+1],side,m):
            v=line(max(3,r//2))[:,None,None]
            ring=arm(side,.300,theta,.059)
            cap=(1-v)*seam+v*ring
            cap+=(arm(side,.30,theta,1)-arm(side,.30,theta,0))*.018*np.sin(np.pi*v)
            result.append((shell(cap,.0023),'suede','993c39','fit'))
        # Cream notched revers turn back toward each button line. Stitch the
        # inner edge to the red field; the notch is defined by the pattern.
        v=line(max(4,r//2))[:,None]; u=line(3 if l>=3 else 6)
        alpha=side*(.69*(1-v)+.11*v+u*np.interp(v,[0,.30,.48,1],[.22,.31,.18,.045]))
        y=1.332-.17*v-.020*u*(1-v)
        rev=buck.cloth(alpha,y,.030+.008*u)
        result.append((shell(rev,.0018),'brocade','f0d9ae','fit'))

    # Two columns of *domed cloth*, not hardware or dots painted on the jacket.
    b=line((7,7,5,5,3)[l])*2-1
    ux,uy=np.meshgrid(b,b)
    px=ux*np.sqrt(1-uy**2/2); py=uy*np.sqrt(1-ux**2/2)
    for yy in (1.178,1.122,1.068):
        for side in (-1,1):
            y=yy+.0084*py
            alpha=side*.287+.0084*px/.15
            top_button=buck.cloth(alpha,y,.033+.006*(1-px*px-py*py))
            result.append((shell(top_button,.003),'velvet','d4af92','fit'))

    def room(y,a):
        t=np.clip((1.045-y)/.360,0,1)
        # A knife fold has a long flat and a short return, unlike a bell wave.
        phase=np.mod((9 if l==4 else 12)*a/(2*np.pi)+.18,1)
        ridge=np.minimum(phase/.72,(1-phase)/.28)
        return .024+.081*t+.020*t*ridge
    a=np.linspace(-np.pi-.009,np.pi+.009,c)
    t=line(k)[:,None]; y=1.049-.357*t+.005*t*np.cos(3*a)
    result.append((shell(buck.cloth(a,y,room(y,a)),.0021),'brocade','873535','skirt'))

    # The apron is a separate cut, not a white centre gore in the pleated
    # skirt. A narrow pinned root opens into a broad, round-cornered shield.
    u=line(max(7,c//3))*2-1; t=line(max(4,k))[:,None]
    a=u*(.69+.30*np.sin(np.pi/2*t)-.045*t**6)
    y=1.042-t*(.257-.040*abs(u)**4)
    apron=buck.cloth(a,y,room(y,a)+.014+.006*t*np.cos(2*np.pi*u))
    result.append((shell(apron,.0022),'knit','eddeb9','skirt'))

    # Fold a curved leather wallet around its lower edge and close both ends
    # with matching gussets. Its suspender lies on the right hip, never the arm.
    anchor=buck.cloth(1.44,.946,room(.946,1.44)+.007)
    x0,_,z0=anchor
    s=line(max(5,c//7)); u=line(max(3,k//2))*2-1
    px=np.interp(s,[0,.33,.50,.65,1],[0,.005,.021,.033,.035])
    py=np.interp(s,[0,.33,.50,.65,1],[0,-.070,-.083,-.073,-.017])
    edge=xyz(x0+px[:,None]+.004*(1-u*u),.946+py[:,None]+.005*u*u,
             z0+.048*u+.006*s[:,None])
    result.append((shell(edge,.0021),'leather','71433c','Jnt_C_Hip'))
    for sign in (-1,1):
        # Side gussets end in a narrow bottom fold; retain its real width.
        t=line(max(3,k//2))[:,None]; u=line(3)
        result.append((shell(xyz(x0+.003+.031*u-.009*t*(2*u-1),
                                 .949-.079*t-.013*u*(1-t),
                                 z0+sign*.048+.006*u),.0017),'leather','71433c','Jnt_C_Hip'))
    t=line(max(3,k//2))[:,None]; u=line(max(5,c//8))*2-1
    flap=xyz(x0+.034+.008*np.sin(np.pi*t)+.003*u*u,
             .942-t*(.040-.012*u*u),z0+.006+.050*u)
    result.append((shell(flap,.0021),'suede','a15646','Jnt_C_Hip'))
    t=line(max(3,k//2))[:,None]; u=line(3)*2-1
    strap=buck.cloth(1.44+.069*u,1.041-.100*t,.037+.019*t)
    result.append((shell(strap,.0022),'leather','71433c','Jnt_C_Hip'))
    return result
