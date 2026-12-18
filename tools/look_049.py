"""049: a single revers on an ink-leather waistcoat, a three-seam plaid kilt."""
from operator import index

import numpy as np

from atelier import shell
from blender_pattern import _section, _torso

# Arc and height on a tailoring hoop, not the limb envelope.
_S = np.array([
    [.68,.162,-.082,.064],[.75,.162,-.082,.064],[.90,.159,-.115,.073],
    [.95,.158,-.120,.084],[1.,.139,-.101,.084],[1.05,.108,-.061,.080],
    [1.10,.088,-.054,.087],[1.15,.103,-.071,.099],[1.20,.117,-.085,.137],
    [1.225,.123,-.092,.147],[1.30,.150,-.092,.086],[1.35,.158,-.077,.049],
    [1.39,.100,-.057,.036]])
_RES = ((12,24,11,18),(10,20,9,15),(9,16,8,12),(7,13,6,9),(5,10,5,7))


def _face(grid, v, u):
    """Point on the actual short-diagonal garment triangle, including at LOD4."""
    rows, cols = grid.shape[:2]
    v, u = np.broadcast_arrays(v*(rows-1), u*(cols-1))
    i, j = np.minimum(v.astype(int),rows-2), np.minimum(u.astype(int),cols-2)
    v, u = (v-i)[...,None], (u-j)[...,None]
    a,b,c,d = grid[i,j],grid[i,j+1],grid[i+1,j+1],grid[i+1,j]
    ac = np.sum((a-c)**2,axis=-1,keepdims=True) <= np.sum((b-d)**2,axis=-1,keepdims=True)
    return np.where(ac, np.where(u>=v,(1-u)*a+(u-v)*b+v*c,(1-v)*a+u*c+(v-u)*d),
                    np.where(u+v<=1,(1-u-v)*a+u*b+v*d,(1-v)*b+(u+v-1)*c+(1-u)*d))


def build(body, level):
    level = index(level)
    if not 0 <= level < 5:
        raise ValueError("049 requires a level from 0 to 4")
    rows, cols, sr, sc = _RES[level]
    hip = _torso(_section(body['p'][body['f']],.95),.95)
    scale = np.ptp(hip,axis=0)/[.316,.204]

    def cut(a,y,ease):
        a,y,ease = np.broadcast_arrays(a,y,ease)
        w,b,f = [np.interp(y,_S[:,0],v) for v in _S[:,1:].T]
        return np.stack(((w+ease)*np.sin(a)*scale[0],y,
                         ((b+f)/2+((f-b)/2+ease)*np.cos(a))*scale[1]),axis=-1)

    t = np.linspace(0,1,rows)[:,None]
    u = np.linspace(0,1,cols)
    pieces = []
    shoulders = []
    for side in (-1,1):
        # One side crosses the placket at the waist; neck and armhole remain
        # separate high/low stations, not a floating revolved collar.
        edge = (.13 if side==1 else -.19) + .28*t**1.6
        a = side*(edge+(np.pi+.022-edge)*u)
        aa = abs(a)
        top = np.interp(aa,[0,.39,.73,1.,1.39,1.84,2.22,2.53,np.pi],
                        [1.185,1.255,1.334,1.324,1.232,1.222,1.263,1.343,1.326])
        hem = 1.057+.027*abs(np.sin(a))-.022*np.exp(-((aa-.29)/.32)**2)
        grid = cut(a,hem+(top-hem)*t,.022+.002*(1-t)**5)
        pieces.append((shell(grid,.0024),'leather','27262b','fit'))
        # Join the high points on the front and back with an actual shoulder
        # saddle. The centre rises over the shoulder instead of spanning the
        # body on a flat chord. Both ends start within the leather turnback.
        across=np.linspace(0,1,max(4,cols//3))
        along=np.linspace(0,1,max(5,rows//2))[:,None]
        e=float(edge[-1,0]); span=np.pi+.022-e
        front=_face(grid,.990,(.66+.21*across-e)/span)
        rear=_face(grid,.990,(2.60-.17*across-e)/span)
        travel=(1-np.cos(np.pi*along))/2
        saddle=(1-travel[...,None])*front+travel[...,None]*rear
        crown=np.sin(np.pi*along)
        saddle[...,1]+=(1.406-.005*across-saddle[...,1])*crown**.70
        saddle[...,0]+=side*.005*crown
        shoulders.append((shell(saddle,.0023),'leather','27262b','fit'))
        if side==1:
            # Trace the convex breakline on this exact cut before folding the
            # actual facing outward. The single revers narrows above its notch.
            v = np.linspace(.12,.996,max(6,rows))[:,None]
            width = np.interp(v,[.12,.44,.68,.81,.85,.996],[.001,.105,.187,.165,.093,.12])
            s = np.array([0.,.44,1.])
            root = _face(grid,v,width*s)
            outward = root[..., [0,2]].copy()
            outward /= np.linalg.norm(outward,axis=-1,keepdims=True)
            root[..., [0,2]] += outward * (.0013 + .010*np.minimum(s/.44,(1-s)/.56)
                                             + .003*s)[...,None]
            pieces.append((shell(root,.0016),'suede','69524f','fit'))

    # Under-placket bib: closes the narrow opening; the V comes from the
    # two leather fronts above it, not a dark triangle painted on a vest.
    height = np.array([1.048,1.10,1.16,1.20,1.225,1.25,1.28])[:,None]
    a = np.linspace(-.62,.64,max(6,cols//2))
    bib = cut(a,height + .008*np.cos(a*3)*((height-1.225)/.055).clip(0,1),
              .012+.015*(abs(a)/.64)**5)
    pieces.append((shell(bib,.0016),'knit','34323b','fit'))

    def gore(start, end, left_len, right_len, tilt, k):
        v = np.linspace(0,1,sr)[:,None]
        s = np.linspace(0,1,sc)
        a = start + (end-start)*s + tilt*v
        hem = left_len+(right_len-left_len)*s-.032*np.sin(np.pi*s)
        y = 1.066 + .009*np.sin(a) + v*(hem-1.066)
        ease = .023 + .042*v**1.45 + .009*v*np.cos(3*np.pi*s+k)
        return cut(a,y,ease)

    # Overlapping left front, long plaid quadrant, shorter rear blade. Each
    # skewed hem and wrap edge can be read with the dyes switched off.
    swatches = [(-1.77,-.06,.758,.817,.08,'suede','443942'),
                (-.20,1.80,.800,.686,.11,'brocade','65515c'),
                (1.66,4.66,.738,.775,-.01,'leather','333038')]
    for k,(a,b,l,r,skew,mat,dye) in enumerate(swatches):
        grid = gore(a,b,l,r,skew,k)
        pieces.append((shell(grid,.0019),mat,dye,'skirt'))
        if k!=1:
            continue
        # Overcheck: actual narrow bonded warp and weft tapes matching the
        # diagonal plaid insert's local grain. Dyes are reused across LODs.
        for vertical, at in ((True,.24),(True,.64),(False,.37),(False,.69)):
            if vertical:
                v=np.linspace(.013,.987,sr)[:,None]
                s=at+np.array([-.014,.014])
            else:
                v=at+np.array([-.009,.009])[:,None]
                s=np.linspace(.013,.987,sc)
            band = _face(grid,v,s)
            outward = band[..., [0,2]].copy()
            outward /= np.linalg.norm(outward,axis=-1,keepdims=True)
            band[..., [0,2]] += (.0009 if vertical else .0013)*outward
            pieces.append((shell(band,.0008), 'silk', 'ba9b94' if vertical else '362f40','skirt'))
    return pieces + shoulders
