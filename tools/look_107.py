"""Kouka: slipped vermilion kosode, three bias-cut hems and a bunko obi."""
import numpy as np

from atelier import shell
from blender_pattern import _section, _torso


def build(body, level):
    if level not in range(5):
        raise ValueError("Expected level 0..4")
    # Take connected torso sections rather than including the lowered arms in
    # the tape measure. Keep the bust and the asymmetric Z centre at each cut.
    levels = [.752,.9,.95,1.,1.05,1.1,1.15,1.20,1.225,1.30,1.35,1.37]
    # At the shoulder the arm may share triangles with the trunk. Discard
    # arm-dominant faces by named influence before resolving the section.
    faces = np.asarray(body['f'])
    limb = np.array([any(k in name for k in ('_Arm','_Hand','_Finger'))
                     for name in body['palette']])
    arm_mass = (limb[body['j']]*body['w']).sum(axis=1)
    tri = np.asarray(body['p'])[faces[arm_mass[faces].mean(axis=1)<.5]]
    outline = [_torso(_section(tri,y),y) for y in levels]
    lo = np.array([o.min(0) for o in outline])
    hi = np.array([o.max(0) for o in outline])

    def around(a,y,ease):
        def at(v):
            return np.interp(y,levels,v)
        x = at((hi[:,0]+lo[:,0])/2) + (at((hi[:,0]-lo[:,0])/2)+ease)*np.sin(a)
        z = at((hi[:,1]+lo[:,1])/2) + (at((hi[:,1]-lo[:,1])/2)+ease)*np.cos(a)
        return np.stack((x, y+0*a, z),axis=-1)

    def samples(n):
        return np.linspace(0,1,n[level])

    # A single bolt winds from one lapel around the back to the other lapel.
    # The V is an opening until the two ends actually cross at the sternum.
    ts = ([0,.085,.18,.28,.36,.46,.56,.7,.82,1],
          [0,.1,.23,.36,.46,.56,.7,.84,1],[0,.12,.23,.36,.48,.6,.79,1],
          [0,.13,.24,.38,.53,.68,1],[0,.21,.39,.55,.72,1])[level]
    vs = np.array(ts)[:,None]
    us = samples((40,36,29,23,17))[None,:]
    def bolt(v,u):
        lapel = .63-1.69*np.minimum(1,v/.56)
        a = lapel+(2*np.pi-2*lapel)*u
        sa = np.sin(a)
        # Left lapel lies on top; the right shoulder is deliberately dropped.
        start = .63+(2*np.pi-1.26)*u
        crown = 1.361-.085*np.maximum(np.sin(start),0)**2-.014*np.cos(start)
        zside = around(start,1.285,0)[...,2]+.019
        notch = np.clip((.083-np.abs(zside))/.026,0,1)*np.abs(np.sin(start))**.6
        back = np.clip((-np.cos(start)-.54)/.30,0,1)
        crown = (1-back)*crown+back*(1.318+.012*np.sin(start)**2)
        notch *= np.clip((np.abs(np.sin(start))-.30)/.46,0,1)
        crown = (1-notch)*crown + notch*1.216
        hem = .883+.045*sa+.023*np.cos(2*a+.4)
        chest = np.minimum(crown-.018,1.226)
        y = (crown+(chest-crown)*np.minimum(v/.24,1)+
             (1.102-chest)*np.clip((v-.24)/.31,0,1)+(hem-1.102)*np.clip((v-.55)/.45,0,1))
        ease = .021 + .012*u + .017*np.exp(-((y-1.222)/.055)**2) + .031*v**2 + .007*v**2*np.cos(6*a)
        ease += .057*np.clip((1.06-y)/.11,0,1)
        return around(a,y,ease)

    pieces = [(shell(bolt(vs,us)), 'brocade','ba392b','dress')]
    # Separate folded selvages track the actual edges of the crossed cloth.
    for edge in (0,1):
        u = np.array([[0.,.023]]) if edge==0 else np.array([[.977,1.]])
        g = bolt(vs,u)
        a = (.63-1.69*np.minimum(1,vs/.56))*(1-2*u)+2*np.pi*u
        g[...,0] += .0024*np.sin(a)
        g[...,2] += .0024*np.cos(a)
        pieces.append((shell(g,.0013),'silk','f0bb8d','dress'))

    # The two lower bolts each have a different falling corner and a real
    # underlap at the back. Longer bolt sits *inside* the one above it.
    a = np.pi-.06+samples((37,33,27,22,15))[None,:]*(2*np.pi+.14)
    t = samples((7,6,5,4,3))[:,None]
    for k,ink in enumerate(('702a39','de6844')):
        hem = .741+.052*k + .052*np.sin(a-.52*k) + .020*np.cos(2*a+.7*k)
        top = 1.017-.011*k
        y = top*(1-t)+hem*t
        e = .024+.030*k+.017*t**1.2+.004*t*np.cos(6*a+.8*k)
        e += .005*(a-a.min())/(a.max()-a.min())
        pieces.append((shell(around(a,y,e)), 'silk',ink,'train'))

    # Furisode bags hang from the underside, not from a horizontal cuff axis.
    t = samples((12,10,8,6,4))[:,None]
    u = samples((28,24,18,14,10))[None,:]
    a = np.pi-.09 + (2*np.pi+.18)*u
    for side in (-1,1):
        def cut(x,t):
            ray = (.056+.010*t+.003*u)*np.cos(a)
            drop = (.034+.083*t**.75)*np.maximum(-np.cos(a),0)**1.3
            y = 1.45-.93*x + ray/np.hypot(1,.93)-drop
            # The crown rolls into the sloping shoulder rather than extending
            # the arm axis above the clavicle at its medial end.
            y = np.minimum(y,1.371-.009*np.maximum(np.sin(a),0))
            z = -.019+(.062+.016*t+.005*u)*np.sin(a)
            return np.broadcast_arrays(side*(x+.93*ray/np.hypot(1,.93)),y,z)

        # Half of the sleeve root IS the bodice's U-shaped armhole. On the
        # other half the root runs across the shoulder to complete the collar.
        # Sample the actual polygonal seam at this LOD, not an offset spline.
        ab = np.linspace(.63,2*np.pi-.63,us.size)
        edge = bolt(0.,us)[0]
        def seam(angle):
            angle = np.mod(side*angle,2*np.pi)
            return np.stack([np.interp(angle,ab,v) for v in edge.T],axis=-1)
        arch = np.mod(a,2*np.pi)
        theta = 1.69-1.036*np.sin(a)
        rim = seam(theta)
        collar = around(side*theta,1.367+.009*np.cos(arch),.012)
        # Front/back ends of the shoulder join the cut on the same bolt.
        mix = np.maximum(np.cos(a),0)**.85
        height = (1-mix)*rim[...,1]+mix*collar[...,1]
        delta = rim-around(side*theta,rim[...,1],0)
        allowance = side*delta[...,0]*np.sin(theta)+delta[...,2]*np.cos(theta)
        shoulder = around(side*theta,height,allowance*(1-mix)+.010*mix)
        shoulder += (rim-around(side*theta,rim[...,1],allowance))*(1-mix[...,None])
        if side == 1:
            # This opening rides down the upper arm, leaving the shoulder
            # bare. Keep the underarm attached to the same dropped lapel.
            shoulder[...,0] += .073*mix
            shoulder[...,1] -= .058*mix
        rim = np.where((mix>0)[...,None],shoulder,rim)
        axis = ((side*rim[...,0]-.93*(rim[...,1]-1.45))/(1+.93**2))
        station = axis*(1-t)+.324*t
        arm = np.stack(cut(station,t),axis=-1)
        # Let the short sleeve taper smoothly from the broad armhole to
        # the elbow, before the long hanging return drops under the forearm.
        blend = np.minimum(t/.50,1.)
        p = rim*(1-blend[...,None])+arm*blend[...,None]
        # Ease the bend between scye and sleeve, including the polygonal
        # chord allowance of the distant cuts. Preserve the armhole seam.
        for _ in range(2):
            x,y,z = p.transpose(2,0,1)
            centre = np.interp(y,levels,(hi[:,1]+lo[:,1])/2)
            centre_x = np.interp(y,levels,(hi[:,0]+lo[:,0])/2)
            wx = np.interp(y,levels,(hi[:,0]-lo[:,0])/2)+.019+.006*level
            wz = np.interp(y,levels,(hi[:,1]-lo[:,1])/2)+.019+.006*level
            d = np.maximum(1,1/np.hypot((x-centre_x)/wx,(z-centre)/wz))-1
            p[...,0] += d*(x-centre_x)
            p[...,2] += d*(z-centre)
            normal_y = (.93*side*x+y-1.45)/(1+.93**2)
            reach = (side*x-.93*(y-1.45))/(1+.93**2)
            dz = p[...,2]+.019
            r = np.hypot(normal_y*np.hypot(1,.93),dz)
            d = np.maximum(0,(.055+.003*level)*np.clip((reach-.106)/.031,0,1)/r-1)
            p[...,0] += side*.93*d*normal_y
            p[...,1] += d*normal_y
            p[...,2] += d*dz
        pieces.append((shell(p,.002), 'brocade','ba392b','fit'))

    u = samples((40,34,27,20,14))[None,:]
    a = np.pi-.04+(2*np.pi+.12)*u
    t = samples((7,6,5,4,3))[:,None]
    y = 1.121-.085*t + .008*np.cos(a)
    g = around(a,y,.065+.006*np.sin(np.pi*t)+.004*u)
    pieces.append((shell(g,.002), 'brocade','373350','fit'))

    # Pleated bow wings double back under the central tie. Neither end is a
    # flat plaque: the fabric makes a teardrop loop in the rear projection.
    u = samples((12,10,8,5,3))[None,:]
    t = samples((17,14,11,8,5))[:,None]
    z0 = float(around(np.pi,1.087,.073)[2])
    for side in (-1,1):
        reach = np.sin(np.pi*t)
        x = side*(.009+.126*reach + .009*(u-.5)*reach)
        y = 1.084+.019*reach+(u-.5)*(.031+.069*reach)-.011*t
        z = z0-.019-.047*np.sin(np.pi*t/2)**2-.013*reach*np.cos(2*np.pi*u)
        pieces.append((shell(np.stack((x,y,z),axis=-1),.002), 'brocade','373350','fit'))
    t = samples((14,12,9,7,5))[:,None]
    u = np.array([[0.,1.]])
    a = -.28+(2*np.pi-.04)*t
    p = np.stack((.039*(u-.5)+.006*np.cos(a),1.078+.029*np.cos(a)+0*u,
                  z0-.029+.043*np.sin(a)+0*u),axis=-1)
    pieces.append((shell(p,.0018), 'silk','ecb572','fit'))
    return pieces
