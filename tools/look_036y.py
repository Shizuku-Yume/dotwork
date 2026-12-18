"""036y: amber cardigan, two narrow shoulder straps and a bias silk slip."""
import numpy as np

from atelier import shell
from blender_pattern import _section, _torso


def build(body, level):
    n, m, arm = ((55,19,25),(45,16,19),(35,13,15),(25,9,11),(15,7,8))[level]
    hip = _torso(_section(body['p'][body['f']], .95), .95)
    sx, sz = np.ptp(hip, axis=0)/[.316,.204]
    a = np.linspace(np.pi+.025,-np.pi-.025,n)[None,:]
    t = np.linspace(0,1,m)[:,None]
    c,s=np.cos(a),np.sin(a)
    # Cut the top on a catenary between the two strap bases, not a solid
    # vest. Four bias godets twist slightly towards the calf.
    neckline=1.227+.048*np.exp(-((abs(s)-.61)/.29)**2)-.036*(1-c)/2
    crest = np.minimum(neckline-.012,1.226)
    y = np.concatenate((np.linspace(neckline,crest,2,endpoint=False),
                        np.linspace(crest,.594+.040*np.cos(a-.64),m-2)))[:,0,:]
    width=np.interp(y,[.55,.67,.79,.94,1.,1.08,1.15,1.23,1.29],
                    [.229,.214,.192,.177,.161,.126,.121,.145,.16])
    depth=np.interp(y,[.55,.80,.95,1.,1.08,1.15,1.225,1.28],
                    [.164,.133,.135,.12,.10,.11,.166,.135])
    godet=.009*np.exp(-((y-1.221)/.054)**2)+.018*t**2*(.5+.5*np.cos(4*a-.6+1.5*t))
    def slip_point(y, s, c, w, d):
        # Bias ease over the collarbone-bust hollow: silk and its cardigan
        # share this chart, so both clear the same concavity together.
        bust = ((.022+.009*level)*np.maximum(c,0)*np.exp(
            -((y-1.212)/.065)**2-((np.abs(s)-.66)/.28)**2)
            + (.005+.004*level)*np.maximum(-c,0)*np.exp(
            -((y-.95)/.08)**2-((np.abs(s)-.5)/.3)**2))
        return np.stack(np.broadcast_arrays(sx*(w+bust)*s,y,-.009+sz*(d+bust)*c),-1)
    pieces=[(shell(slip_point(y,s,c,width+godet,depth+godet),.0014),
             'silk','c58d74','dress')]
    # Both straps run from the actual front neckline, over the shoulder
    # ridge, and down into the back neckline. Keep their edges bound.
    for side in (-1,1):
        s0=side*.61
        c0=np.sqrt(1-.61**2)
        ys=[1.227+.048-.036*(1-c0)/2,
            1.311,1.367,1.378,1.375,1.347,1.227+.048-.036*(1+c0)/2]
        xs=np.array([.16*.61,.103,.107,.107,.105,.101,.15*.61])[:,None]
        zs=np.array([-.009+.145*c0,.080,.030,-.009,-.042,-.073,-.009-.164*c0])[:,None]
        dx=np.array([-.008,.008])[None,:]
        strap=np.stack(np.broadcast_arrays(side*sx*(xs+dx),np.array(ys)[:,None],
                                            zs*sz),axis=-1)
        pieces.append((shell(strap,.0015),'silk','c58d74','fit'))
    # The shawl-front cardigan fastens only at the waist. Its V opening
    # both reveals the silk and produces two pointed, staggered front ends.
    u=np.linspace(0,1,(12,10,8,6,5)[level])[:,None]
    v=np.linspace(0,1,(47,39,29,19,11)[level])[None,:]
    gap=np.interp(u,[0,.25,.66,1],[.92,.70,.13,.39])
    theta=gap+(2*np.pi-2*gap)*v
    cc,ss=np.cos(theta),np.sin(theta)
    jtop=1.346-.031*abs(ss)**2-.022*np.maximum(cc,0)
    jtop += (1.201-jtop)*abs(ss)**7
    h=(1-u)*jtop+u*(
        .972+.047*(1-cc)/2-.039*np.maximum(cc,0)**5-.023*ss)
    w=np.interp(h,[.9,.96,1.03,1.1,1.17,1.23,1.3,1.36],
                [.213,.200,.174,.146,.157,.165,.178,.158])
    d=np.interp(h,[.9,.96,1.04,1.11,1.18,1.23,1.30,1.36],
                [.163,.159,.144,.121,.153,.182,.137,.104])
    roll=.005*np.exp(-(np.minimum(v,1-v)/.055)**2)
    pieces.append((shell(slip_point(h,ss,cc,w+roll,d+roll),.0035),
                   'knit','8c5942','fit'))
    for side in (-1,1):
        q=np.linspace(0,1,(11,9,7,5,4)[level])[:,None]
        phi=np.linspace(-np.pi-.03,np.pi+.03,arm)[None,:]
        cs,sn=np.cos(phi),np.sin(phi)
        axis=(.166-.054*cs)*(1-q)+.408*q
        # Ribbed garment cuffs gather below the elbow and close to .045m.
        r=np.interp(q,[0,.38,.66,.82,.90,1],[.060,.065,.063,.057,.046,.045])
        cuff=np.stack(np.broadcast_arrays(side*(axis+.681*r*cs),
                      1.45-.93*axis+.732*r*cs,-.019+r*sn),axis=-1)
        pieces.append((shell(cuff,.003),'knit','8c5942','fit'))
    return pieces
