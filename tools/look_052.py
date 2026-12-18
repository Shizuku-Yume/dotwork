"""Water lily: suspended silk cowl, water-rolled bias hem and floating petals."""
import numpy as np

from atelier import shell
from blender_pattern import _section, _torso


def build(body, level):
    if not isinstance(level, (int, np.integer)) or not 0 <= level < 5:
        raise ValueError("Expected LOD 0..4")
    widths, length, pin_rows = ((31,26,15),(27,21,12),(20,17,10),(14,12,7),(9,8,5))[level]
    hip = _torso(_section(np.asarray(body['p'])[body['f']], .95), .95)
    sx = np.ptp(hip[:,0])/.316
    x0 = .5*(hip[:,0].min()+hip[:,0].max())
    clothes = []

    def sew(grid, fabric, colour, mode, thickness):
        grid = np.array(grid)
        grid[...,0] = x0+sx*grid[...,0]
        clothes.append((shell(grid, thickness), fabric, colour, mode))

    # Front and back are separate cut lengths, meeting on the two side seams.
    # Localised peaks anchor the cowl; it goes slack BETWEEN these anchors.
    def neck(a, front):
        peak = np.exp(-((abs(a)-.71)/.25)**2)
        return 1.211+.064*peak+.019*np.cos(a)*(1 if not front else -.10)

    def cut(a, v, front):
        h = neck(a,front)
        sine, cosine = np.sin(a), np.cos(a)
        hem = .761+.034*np.cos(3*a+.7)+.023*sine
        waist = 1.004
        if v <= .46:
            y = h+(waist-h)*v/.46
        else:
            y = waist+(hem-waist)*(v-.46)/.54
        marks = [.67,.78,.9,.95,1,1.05,1.1,1.15,1.20,1.225,1.29]
        rx = np.interp(y,marks,[.218,.208,.183,.182,.162,.137,.117,.133,.151,.157,.167])
        rear = np.interp(y,marks,[.158,.139,.140,.147,.128,.091,.089,.100,.117,.124,.121])
        fore = np.interp(y,marks,[.137,.118,.108,.113,.114,.109,.119,.137,.167,.173,.153])
        # A broad bias fold, not a separate painted collar or rigid trim.
        if front:
            pocket = np.maximum(cosine,0)**2
            fore += .049*pocket*np.exp(-((v-(.047+.035*cosine))/.066)**2)
        roll = .016*np.exp(-((v-.963)/.033)**2) + .004*v**6
        ripple = .013*v**4*np.sin(4*a-.6+1.2*v)
        sign = 1 if front else -1
        return np.stack(((rx+roll+ripple)*sine, y+.004*v**9,
                         .5*(fore-rear)+sign*(.5*(fore+rear)+roll+ripple)*cosine),-1)

    # A turned hem needs both a crest and the return even at distant LODs.
    upper = max(3,round(length*.46))
    grain = np.r_[np.linspace(0,.46,upper),np.linspace(.46,.83,length-upper-1)[1:],.963,1.]
    pin = np.linspace(.54,.86,max(2,widths//6))
    angle = np.linspace(-np.pi/2,np.pi/2,widths)
    angle = np.sort(np.r_[angle[(abs(angle)<.54)|(abs(angle)>.86)], -pin, pin])
    for front in (True, False):
        a = angle
        if not front:
            a = a[::-1]
        sew([cut(a, v, front) for v in grain], 'silk','84ada6','dress',.0019)

    for side in (-1,1):
        u=pin*side
        front=cut(u,0,True)
        back=cut(u,0,False)
        bridge=[]
        for w in np.linspace(0,1,pin_rows):
            crown=np.sin(np.pi*w)
            t=.5*(1-np.cos(np.pi*w))
            p=(1-t)*front+t*back
            p[:,0] += side*.011*crown
            p[:,1] += (1.397-.5*(front[:,1]+back[:,1]))*crown
            p[:,2] -= .010*crown
            bridge.append(p)
        sew(bridge,'silk','84ada6','fit',.0019)

    # Three broad independent petals spiral from the left high hip. Their
    # scooped margins stand away from the skirt; every tip retains a turnback.
    along = np.r_[angle, (np.pi-angle[::-1])[1:]]
    seam = np.vstack((cut(angle,.46,True),cut(angle[::-1],.46,False)[1:]))
    for base, reach, twist, dye in ((-.62,.215,-.22,'c2d8c9'),(-1.36,.187,-.46,'94c1b7'),
                                    (-2.06,.228,-.52,'c2d8c9')):
        petal=[]
        u=np.linspace(-1,1,max(5,widths//2))
        root_a = (base+.145*u+np.pi/2)%(2*np.pi)-np.pi/2
        pin_line = np.stack([np.interp(root_a,along,x) for x in seam.T],axis=-1)
        slip = None
        for t in np.linspace(0,1,pin_rows):
            a=base+twist*t+(.145*(1-t)+.47*np.sin(np.pi*t)**.9+.022*t)*u
            y=1.004-reach*t-.012*u*(1-t)+.016*(u*u)*np.sin(np.pi*t)
            h=np.array([.72,.78,.90,.95,1.,1.03])
            rx=np.interp(y,h,[.232,.221,.193,.190,.166,.149])
            zf=np.interp(y,h,[.153,.135,.121,.125,.116,.117])
            zb=np.interp(y,h,[.175,.157,.154,.160,.131,.112])
            lift=.003+.015*t+.012*(1-u*u)*np.sin(np.pi*t)
            p = np.stack(((rx+lift)*np.sin(a),y,
                         (zf-zb)*.5+((zf+zb)*.5+lift)*np.cos(a)),-1)
            if slip is None:
                slip = pin_line-p
            petal.append(p+slip*(1-t)**4)
        sew(petal,'organza',dye,'skirt',.0014)
    return clothes
