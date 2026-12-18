"""044y: plum serving dress with capped puff sleeves, porcelain bib and hip apron."""
import numpy as np

from atelier import shell
from blender_pattern import _section, _torso


def build(body, level):
    n, m, cap = ((65,21,25),(51,17,21),(39,14,17),(27,10,11),(15,8,8))[level]
    hip = _torso(_section(body['p'][body['f']], .95), .95)
    sx, sz = np.ptp(hip, axis=0)/[.316,.204]
    # Joint princess bodice and five-lobed bell; no waist shelf. Reuse
    # the SAME surface chart under the detachable bib and the side apron.
    def surface(a,y,offset=0):
        c,s=np.cos(a),np.sin(a)
        w=np.interp(y,[.68,.76,.84,.94,1.,1.065,1.12,1.18,1.235,1.30,1.36],
                    [.280,.277,.258,.213,.164,.126,.115,.133,.146,.161,.149])
        d=np.interp(y,[.68,.79,.87,.96,1.02,1.09,1.16,1.225,1.29,1.36],
                    [.214,.207,.187,.147,.114,.099,.116,.165,.121,.091])
        t=np.clip((1.052-y)/.34,0,1)
        fold=.010*np.exp(-((y-1.225)/.06)**2)+.017*t**1.4*np.cos(5*a+.36*t)
        ease = .002*np.exp(-((y-1.13)/.026)**2)
        # Princess ease over the collarbone-bust hollow, shared by the gown,
        # bib and apron so the layered fronts stay registered on the body.
        bust = (.026+.0065*level)*np.maximum(c,0)*np.exp(
            -((y-1.21)/.075)**2-((np.abs(s)-.64)/.28)**2)
        return np.stack(np.broadcast_arrays(sx*(w+ease+fold+bust+offset)*s,y,
                          -.012+sz*(d+ease+fold+bust+offset)*c),axis=-1)
    a=np.linspace(np.pi+.018,-np.pi-.018,n)[None,:]
    neck=1.335-.058*np.maximum(np.cos(a),0)**3-.049*abs(np.sin(a))**6
    neck += (1.203-neck)*abs(np.sin(a))**8
    hem=.718+.012*np.cos(5*a+.36)+.014*np.cos(a)
    crest=np.minimum(neck-.014,1.226)
    gy=np.concatenate((np.linspace(neck,crest,2,endpoint=False),
                       np.linspace(crest,hem,m-2)))[:,0,:]
    gown=surface(a,gy)
    pieces=[(shell(gown,.0024),'velvet','312336','dress')]
    # Porcelain bib follows the dress from its front neck seam. A curved
    # shield point meets the waist; the outer corners are not floating.
    u=np.linspace(-1,1,(24,20,15,11,7)[level])[None,:]
    t=np.linspace(0,1,(11,9,8,6,4)[level])[:,None]
    ba=u*(.65-.24*t+.065*np.sin(np.pi*t))
    bn=1.335-.058*np.cos(ba)**3-.049*abs(np.sin(ba))**6
    by=(1-t)*(bn+.001)+t*(1.068+.044*u*u)
    pieces.append((shell(surface(ba,by,.005),.0019),'satin','eee9df','fit'))
    # A half-apron tied at the right side, cut in a rounded oblique arc.
    # Its anchored waist crosses the princess seams, skirt weight below.
    k=np.linspace(-1,1,(29,23,19,13,8)[level])[None,:]
    t=np.linspace(0,1,(12,10,8,6,5)[level])[:,None]
    ap=.95+.90*k+.11*k*t-.12*t
    ay=(1-t)*(1.047-.022*k)+t*(.775+.036*k+.077*k**4)
    pieces.append((shell(surface(ap,ay,.011+.005*np.sin(np.pi*t)),.0022),
                   'silk','d8c7c9','skirt'))
    for side in (-1,1):
        q=np.linspace(0,1,(11,9,7,6,5)[level])[:,None]
        th=np.linspace(-np.pi-.023,np.pi+.023,cap)[None,:]
        c,s=np.cos(th),np.sin(th)
        axis=(.166-.051*c)*(1-q)+.240*q
        # A gathered cap sewn into the shoulder; far edge returns to the
        # upper arm, keeping a puff rather than an open bell.
        fullness=np.sin(np.pi*q)**1.2
        r=.058-.006*q + (.030+.003*np.cos(6*th))*fullness
        g=np.stack(np.broadcast_arrays(side*(axis+.681*r*c),
                   1.45-.93*axis+.732*r*c,-.019+r*s),-1)
        pieces.append((shell(g,.0024),'velvet','41304b','fit'))
    return pieces
