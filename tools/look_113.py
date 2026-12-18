"""Aswan: pleated one-shoulder crossover, silk trousers and slit voile lanterns."""
import numpy as np

from atelier import shell
from blender_pattern import _section, _torso


def build(body, level):
    if level not in range(5):
        raise ValueError("Expected level 0..4")
    # At the shoulder the arm may share triangles with the trunk. Discard
    # arm-dominant faces by named influence before resolving the section.
    faces = np.asarray(body['f'])
    limb = np.array([any(k in name for k in ('_Arm','_Hand','_Finger'))
                     for name in body['palette']])
    arm_mass = (limb[body['j']]*body['w']).sum(axis=1)
    tri = np.asarray(body['p'])[faces[arm_mass[faces].mean(axis=1)<.5]]
    h = [.752,.83,.90,.95,1.,1.05,1.10,1.15,1.20,1.225,1.30,1.35,1.37,1.39]
    sections = [_torso(_section(tri,y),y) for y in h]
    bounds = np.array([(s.min(0),s.max(0)) for s in sections])
    cx,cz = bounds.mean(1).T
    rx,rz = (.5*(bounds[:,1]-bounds[:,0])).T
    def torso(a,y,e):
        return np.stack((np.interp(y,h,cx)+(np.interp(y,h,rx)+e)*np.sin(a),
                         y+0*a,np.interp(y,h,cz)+(np.interp(y,h,rz)+e)*np.cos(a)),axis=-1)

    def samples(n):
        return np.linspace(0,1,n[level])

    # A whole breadth of pleated silk. The high side crosses the shoulder
    # ridge from front to back; at the opposite armhole it falls below the arm.
    # Surplus length runs diagonally from that high gather to the far hip.
    u = samples((49,43,35,27,15))[None,:]
    v = samples((18,16,12,8,5))[:,None]
    def drape(t,w):
        start = -.88-.66*t
        a = start+w*(2*np.pi-.68+.23*t-start)
        high = .5+.5*np.sin(a)
        # At the shoulder, both long edges travel OVER the ridge. The cloth
        # spans its width rather than continuing down through the arm.
        bridge = high**1.5
        top = 1.191+.199*high
        base = (1-bridge)*(1.037+.032*high)+bridge*1.372
        y = (1-t)*top+t*base
        flute = .5+.5*np.cos(2*np.pi*(3.1*t-.33*np.sin(a)))
        relief = (.010+.033*(1-bridge)+.008*w+.016*flute*np.sin(np.pi*t)**.8+
                  (.021+.00065*level**2)*np.exp(-((y-1.226)/.079)**2))
        # The wrap passes the arm root: ease a shoulder dart over the arm's
        # top-rear bulge, which pokes through a plain torso ellipse.
        relief += .030*np.exp(-((y-1.31)/.06)**2)*np.abs(np.sin(a))**3
        # The front cut rides over the clavicle: a torso ellipse chords
        # across the throat, so give the front band its own allowance.
        relief += .020*np.exp(-((y-1.245)/.05)**2)*np.clip(np.cos(a),0,1)**2
        relief -= .017*(1-bridge)*t**1.5
        return torso(a,y,relief),a
    # An independent matte underbodice closes the underlap. The lower
    # front of the overbodice crosses back over this at the high hip.
    a = np.pi-.07+(2*np.pi+.14)*u
    t = (np.array([0.,.32,1.]) if level==4 else samples((10,9,7,5,3)))[:,None]
    top = 1.212+.065*np.cos(a)**2
    base = 1.038+.007*np.sin(a)
    chest = np.minimum(top-.009,1.226)
    y = top+(chest-top)*np.minimum(1,t/.32)+(base-chest)*np.clip((t-.32)/.68,0,1)
    inner = torso(a,y,.014+.003*u+.002*level+.010*np.exp(-((y-1.223)/.084)**2)+
                  .012*np.exp(-((y-1.26)/.06)**2)*np.abs(np.sin(a))**3+
                  .014*np.exp(-((y-1.245)/.05)**2)*np.clip(np.cos(a),0,1)**2)
    pieces = [(shell(inner,.0016),'silk','17435a','fit')]
    g,a = drape(v,u)
    pieces.append((shell(g,.0019),'satin','117080','fit'))
    # A narrow woven selvedge follows the visible working edge of the wrap.
    g,a = drape(v,np.array([[0,.032]]))
    g[...,0] += .0026*np.sin(a)
    g[...,2] += .0026*np.cos(a)
    pieces.append((shell(g,.0012),'brocade','c6a660','fit'))

    # Both long under-trouser legs grow into a half-hip section above the
    # crotch. The inside seam runs back to front close to the midline.
    # Below that fork the outer/inner allowances are intentionally unequal.
    # Measure the independent lower legs, not the arms crossing hip height.
    leg_h = [.255,.35,.40,.42,.48,.59,.67]
    leg_bounds = {}
    for y in leg_h:
        rings = _section(tri,y)
        for side in (-1,1):
            candidates = [r for r in rings if side*np.mean(r[:,0])>0]
            if not candidates:
                raise ValueError(f'Missing trouser leg section at Y={y:.3f}')
            leg = min(candidates,key=lambda r: abs(side*.08-np.mean(r[:,0])))
            leg_bounds.setdefault(side,[]).append((leg.min(0),leg.max(0)))

    v = np.array(([0,.09,.18,.30,.39,.44,.50,.58,.69,.79,.89,.97,1],
                  [0,.14,.24,.37,.43,.50,.59,.70,.83,.95,1],
                  [0,.16,.30,.39,.47,.56,.68,.84,1],[0,.18,.36,.45,.55,.75,1],
                  [0,.31,.43,.56,.78,1])[level])[:,None]
    for side in (-1,1):
        bounds = np.array(leg_bounds[side])
        mx,mz = bounds.mean(1).T
        ax,az = (.5*(bounds[:,1]-bounds[:,0])).T
        def leg(u,y,extra):
            # Waist: a HALF circle, front fork to back fork. Ankle: a FULL
            # circle whose two ends meet on the inseam. No internal plane
            # bridges the crotch or cuts through the abdomen.
            hip = np.clip((y-.625)/.095,0,1)
            # The inseam columns rise through a narrowing gap between the
            # thighs: lead in Z toward the front/back fork while the X pull
            # to the midline lags, so the gusset rounds the thigh tops
            # instead of shearing across them.
            hipx = hip**1.45
            hipz = hip**.5
            a = -np.pi/2+2*np.pi*u
            raw = np.interp(y,leg_h,ax)
            # The unposed inner leg clearance is only a few millimetres.
            # Put the extra width into the lateral balloon, not the next leg.
            inner = np.minimum(raw+.005+np.minimum(extra,.009),side*np.interp(y,leg_h,mx)-.001)
            w = np.where(np.sin(a)>0,raw+.009+extra,inner)
            xleg = np.interp(y,leg_h,mx)+side*w*np.sin(a)
            calf = np.clip(1-abs(y-.40)/.13,0,1)
            rear = .012*calf*np.maximum(0,-np.cos(a))
            zleg = np.interp(y,leg_h,mz)+(np.interp(y,leg_h,az)+.013+extra+rear)*np.cos(a)
            xhip = np.interp(y,h,cx)+side*(np.interp(y,h,rx)+.025+.42*extra)*np.sin(np.pi*u)
            zhip = np.interp(y,h,cz)+(np.interp(y,h,rz)+.032+.42*extra)*np.cos(np.pi*u)
            return np.stack(((1-hipx)*xleg+hipx*xhip, y+0*u,
                             (1-hipz)*zleg+hipz*zhip),axis=-1)

        # Each leg binds to its own thigh chain (Hip + Leg1Twist/Leg1/Leg2):
        # never let one skirt binding wrap both legs across the fork.
        leg_mode = 'trouser_L' if side == 1 else 'trouser_R'
        u = samples((32,28,23,16,9))[None,:]
        y = (1-v)*.999+v*.269
        pieces.append((shell(leg(u,y,.005),.0016),'silk','17435a',leg_mode))

        # Two silk-voile breadths have separate, finished lateral edges.
        # Those edges fall apart around the knee and gather at the calf.
        w = samples((17,15,12,8,5))[None,:]
        gap = .012+.077*np.sin(v*np.pi)**.65
        for rear in (False,True):
            u = (.5+gap if rear else 0)+(.5-gap)*w
            a = 2*np.pi*u-np.pi/2
            y = .997*(1-v)+.292*v+.006*np.sin(2*a)*v**2
            ease = (.014 + .079*np.sin(v**1.58*np.pi)**1.3 +
                    .011*np.sin(np.pi*v)**.6*(1+np.cos(7*a+.5*v)))
            pieces.append((shell(leg(u,y,ease),.0014),'chiffon','30969c',leg_mode))
    # One soft, slightly tilted hip yoke covers the fork and tucks the upper
    # drape into the trousers. No rigid jewellery or attached foundation.
    u = samples((39,34,27,20,12))[None,:]
    t = samples((9,8,6,4,2))[:,None]
    a = np.pi-.04+(2*np.pi+.12)*u
    y = 1.079-.108*t+.009*np.sin(a)
    sash = torso(a,y,.047-.011*t+.006*np.sin(t*np.pi)+.003*u)
    pieces.append((shell(sash,.002),'brocade','215662','fit'))
    return pieces
