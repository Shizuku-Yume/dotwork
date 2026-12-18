"""White nagajuban over a garnet underrobe; long split okumi and a blade knot."""
import numpy as np

from atelier import shell
from blender_pattern import _section, _torso


def build(body, level):
    if level not in range(5):
        raise ValueError("Expected level 0..4")
    heights = (.755,.90,.95,1.0,1.05,1.10,1.15,1.20,1.225,1.30,1.35,1.37,1.38)
    # At the shoulder the arm may share triangles with the trunk. Discard
    # arm-dominant faces by named influence before resolving the section.
    faces = np.asarray(body['f'])
    limb = np.array([any(k in name for k in ('_Arm','_Hand','_Finger'))
                     for name in body['palette']])
    arm_mass = (limb[body['j']]*body['w']).sum(axis=1)
    triangles = np.asarray(body['p'])[faces[arm_mass[faces].mean(axis=1)<.5]]
    sections = [_torso(_section(triangles,y),y) for y in heights]
    corners = np.array([[a.min(0),a.max(0)] for a in sections])
    cx,cz = corners.mean(axis=1).T
    wx,wz = (.5*(corners[:,1]-corners[:,0])).T

    def cloth(a,y,allowance):
        x = np.interp(y,heights,cx)+(np.interp(y,heights,wx)+allowance)*np.sin(a)
        z = np.interp(y,heights,cz)+(np.interp(y,heights,wz)+allowance)*np.cos(a)
        return np.stack([x,y+0*a,z],axis=-1)

    def axis(count):
        return np.linspace(0,1,count[level])

    # Independent red underrobe visible at the deep throat, below the diagonal
    # slit and through the lateral stride vents. Higher backed than the white.
    u = axis((44,38,32,23,15))[None,:]
    a = np.pi-.07+(2*np.pi+.14)*u
    v = np.array(([0,.08,.155,.19,.29,.35,.43,.5,.59,.7,.85,1],
                  [0,.11,.17,.20,.3,.36,.44,.54,.7,.85,1],
                  [0,.12,.19,.29,.36,.45,.58,.78,1],[0,.13,.20,.34,.45,.60,.80,1],
                  [0,.18,.32,.46,.66,1])[level])[:,None]
    top = 1.351-.060*np.sin(a)**2-.031*np.maximum(np.cos(a),0)**2
    scye = np.clip((.090-np.abs(cloth(a,1.285,0)[...,2]+.019))/.03,0,1)
    top = (1-scye)*top+scye*1.208
    bottom = .631+.023*np.sin(a)
    chest = np.minimum(top-.016,1.226)
    y = (top+(chest-top)*np.minimum(v/.17,1)+(1.09-chest)*np.clip((v-.17)/.18,0,1)
         +(bottom-1.09)*np.clip((v-.35)/.65,0,1))
    red = cloth(a,y,.014+.016*v+.003*u+.002*level+.007*np.exp(-((y-1.223)/.07)**2))
    pieces = [(shell(red,.0016),'silk','772438','dress')]

    # The centre-back seam joins two unequal lengths, each cut continuously
    # from its raised nape down to its sweeping front corner. The front edges
    # cross above the sash, but reopen at the shin instead of forming a tube.
    u = axis((29,26,21,16,9))[None,:]
    v = np.array(([0,.08,.137,.17,.22,.27,.32,.40,.47,.52,.62,.74,.88,1],
                  [0,.08,.15,.22,.28,.34,.41,.49,.62,.78,1],
                  [0,.10,.16,.24,.32,.41,.52,.68,.85,1],
                  [0,.11,.17,.26,.34,.46,.60,.80,1],[0,.14,.26,.40,.57,.80,1])[level])[:,None]
    armscyes = {}
    for side in (-1,1):
        def length(v,u):
            near = np.interp(v,[0,.25,.42,.73,1],[.74,-.63,-.92,-.63,.17 if side<0 else -.26])
            a = side*(near+(np.pi-near)*u)
            start = side*(.74+(np.pi-.74)*u)
            top = 1.371-.039*np.maximum(np.cos(start),0)-.042*np.sin(start)**4
            scye = np.clip((.084-np.abs(cloth(start,1.285,0)[...,2]+.019))/.026,0,1)*np.abs(np.sin(start))**.6
            # Back neckline dips toward the nape, without a centre-back peak.
            back = np.clip((-np.cos(start)-.54)/.30,0,1)
            top = (1-back)*top+back*(1.323+.012*np.sin(start)**2)
            scye *= np.clip((np.abs(np.sin(start))-.30)/.46,0,1)
            top = (1-scye)*top+scye*1.187
            # The right slit rides higher. Back seam has identical coordinates.
            bottom = .438+.045*np.cos(a)+.11*np.sin(a)**4+.013*np.sin(a)
            chest = np.minimum(top-.017,1.226)
            y = (top+(chest-top)*np.minimum(v/.16,1)+
                 (1.10-chest)*np.clip((v-.16)/.16,0,1)+
                 (.95-1.10)*np.clip((v-.32)/.18,0,1)+(bottom-.95)*np.clip((v-.50)/.50,0,1))
            width = (.032 + .012*np.cos(a)**2*np.exp(-((y-1.224)/.083)**2) + .025*v + .019*v**2*(1+np.cos(5*a+.7*v)) +
                     (.008 if side==1 else .001)*(1-u))
            width -= .013*np.clip((y-1.280)/.052,0,1)
            return cloth(a,y,width), a
        g,a = length(v,u)
        armscyes[side] = (np.abs(a[0]),g[0])
        pieces.append((shell(g,.0018), 'silk','f4eee0','dress'))
        # Double-fold han'eri facings run to the obi. Same source cut line.
        vv = v[v[:,0] <= (.47 if side==1 else .137)]
        if len(vv) < 2:
            vv = np.array([[0.],[.12]])
        uu = np.array([[0,.044]])
        p,a = length(vv,uu)
        p[...,0] += .0028*np.sin(a)
        p[...,2] += .0028*np.cos(a)
        pieces.append((shell(p,.0013),'embroidery','d1ae92','fit'))

    # Tubular, long narrow sleeves with a turned-back vermilion lining at
    # each opening. The axis follows the lowered arm through the elbow.
    u = axis((27,23,18,14,9))[None,:]
    a = 2*np.pi*u-.04+.09*u
    for side in (-1,1):
        def tube(x,s):
            r = .061-.008*s+.009*s**6+.003*u
            drop = .034*(.65+.35*s)*np.maximum(-np.sin(a),0)**2
            h = r*np.sin(a)/np.hypot(1,.93)
            y = np.minimum(1.45-.93*x+h-drop,1.373-.007*np.cos(a)**2)
            return np.broadcast_arrays(side*(x+.93*h),y,-.019+(r+.005)*np.cos(a))

        # Match the polygonal armhole of THIS robe half; each sleeve crown
        # makes the remaining journey across the shoulder. The tapered cuff
        # then follows the actual arm, instead of flaring out from the neck.
        cutangle,edge = armscyes[side]
        theta = 1.745-1.003*np.cos(a)
        rim = np.stack([np.interp(theta,cutangle,q) for q in edge.T],axis=-1)
        crown = cloth(side*theta,1.364+.007*np.sin(a),.011)
        blend = np.maximum(np.sin(a),0)**.85
        y = rim[...,1]*(1-blend)+crown[...,1]*blend
        bare = cloth(side*theta,rim[...,1],0)
        delta = rim-bare
        allowance = side*delta[...,0]*np.sin(theta)+delta[...,2]*np.cos(theta)
        shoulder = cloth(side*theta,y,allowance*(1-blend)+.010*blend)
        shoulder += (rim-cloth(side*theta,rim[...,1],allowance))*(1-blend[...,None])
        rim = np.where((blend>0)[...,None],shoulder,rim)
        root_station = (side*rim[...,0]-.93*(rim[...,1]-1.45))/(1+.93**2)
        def sleeve(s):
            station = (1-s)*root_station+s*.396
            regular = np.stack(tube(station,s),axis=-1)
            amt = np.minimum(1,s/.46)
            p = (1-amt[...,None])*rim+amt[...,None]*regular
            for _ in range(2):
                x,y,z = p.transpose(2,0,1)
                ox,oz = np.interp(y,heights,cx),np.interp(y,heights,cz)
                pad = .018+.004*level
                r = np.hypot((x-ox)/(np.interp(y,heights,wx)+pad),
                             (z-oz)/(np.interp(y,heights,wz)+pad))
                slack = np.maximum(0,1/r-1)
                p[...,0] += (x-ox)*slack
                p[...,2] += (z-oz)*slack
                dy = (side*.93*x+y-1.45)/(1+.93**2)
                station = (side*x-.93*(y-1.45))/(1+.93**2)
                dz = p[...,2]+.019
                slack = np.maximum(0,(.056+.005*level)*np.clip((station-.106)/.031,0,1)/
                                   np.hypot(dy*np.hypot(1,.93),dz)-1)
                p[...,0] += side*.93*dy*slack
                p[...,1] += dy*slack
                p[...,2] += dz*slack
            return p
        p = sleeve(axis((12,10,9,6,4))[:,None])
        pieces.append((shell(p,.0019),'silk','f4eee0','fit'))
        p = sleeve(np.array([[.952],[1.008]]))
        p[...,0] += side*.002*.93/np.hypot(1,.93)*np.sin(a)
        p[...,1] += .002/np.hypot(1,.93)*np.sin(a)
        p[...,2] += .002*np.cos(a)
        pieces.append((shell(p,.0013),'silk','772438','fit'))

    u = axis((40,34,26,19,13))[None,:]
    a = np.pi-.10+(2*np.pi+.16)*u
    v = axis((6,5,4,3,2))[:,None]
    y = 1.092-.056*v+.014*np.sin(a-.6)
    belt = cloth(a,y,.060+.004*u+.003*np.sin(v*np.pi))
    pieces.append((shell(belt,.002), 'satin','9c4356','fit'))

    # Katabasami: a wrapped left hip, NOT a second bilateral bow. A long
    # folded blade descends from the tuck; a short blade returns over it.
    v = axis((17,14,10,7,4))[:,None]
    u = axis((9,8,6,4,2))[None,:]
    for short in (False,True):
        a = -2.72+.31*v + (.18 if short else -.36)*v + (.37+.12*v)*(u-.5)
        y = 1.087-(.119 if short else .275)*v + (.028*u-.014)*v
        relief = .065+.026*np.sin(v*np.pi*.76)+.013*np.abs(u-.50)*2
        if short:
            relief = relief+.015*np.sin(v*np.pi/2)
        g = cloth(a,y,relief)
        pieces.append((shell(g,.0018),'satin','9c4356','train'))
    return pieces
