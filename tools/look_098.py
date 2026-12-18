"""098 夜来香. Four bias-cut bodice gores, a swept wrap skirt and jasmine stitchwork."""
import numpy as np
from atelier import shell


# Bind-pose tailoring stations (m): height, half breadth, back and front.
_STATIONS = np.array([
    (.45,.158,-.080,.077), (.75,.162,-.082,.064), (.9,.159,-.115,.073),
    (.95,.158,-.120,.084), (1.,.139,-.101,.084), (1.05,.108,-.061,.080),
    (1.10,.088,-.054,.087), (1.15,.103,-.071,.099), (1.20,.117,-.085,.137),
    (1.225,.123,-.092,.147), (1.26,.137,-.092,.125), (1.30,.150,-.092,.086),
    (1.35,.158,-.077,.049), (1.375,.063,-.051,.046), (1.402,.055,-.047,.043)])
_PI = np.pi


from blender_pattern import _section, _torso


def _tailor(body):
    """Measure horizontal slices below the arms, including *both* legs below the hip."""
    stations = _STATIONS.copy()
    tri = np.asarray(body['p'])[np.asarray(body['f'])]
    for row in stations[:11]:
        y = row[0]
        pieces = _section(tri, y)
        # The lower slice has two leg loops. Above the hip the largest
        # connected section is the torso, not the lowered forearms.
        hits = np.vstack(pieces) if y < .86 else _torso(pieces, y)
        row[1] = max(row[1], np.max(abs(hits[:,0])))
        row[2] = min(row[2], hits[:,1].min())
        row[3] = max(row[3], hits[:,1].max())
    return stations


def _edge(y):
    return np.interp(y,[.99,1.18,1.24,1.30,1.375,1.402],
                     [.94,.94,.83,.40,-.32,-.38])


def build(body, level):
    if level not in range(5):
        raise ValueError('098 level must be 0..4')
    stations = _tailor(body)
    count = (13,11,9,7,4)[level]
    pieces = []

    def xyz(theta,y,ease=0.):
        theta,y = np.broadcast_arrays(theta,y)
        rx,lo,hi = (np.interp(y,stations[:,0],col) for col in stations.T[1:])
        flare = .060*np.clip((.97-y)/.49,0,1)**1.3
        # Squared-off hip/chest sections give space to the lining at facet midpoints.
        def rounded(v):
            return np.sign(v)*abs(v)**.80
        gap = .018 + flare + ease
        x = (rx+gap)*rounded(np.sin(theta))
        z = (hi+lo)/2+((hi-lo)/2+gap)*rounded(np.cos(theta))
        return np.stack((x,y,z),axis=-1)

    def add(grid, material='silk', color='105754', bind='fit', thickness=.002):
        pieces.append((shell(grid,thickness),material,color,bind))

    # Continue each gore down to its own swept hem. A separate overlapping
    # skirt used to stand proud of the torso by a centimetre at the hip.
    heights = np.array([1.000,1.055,1.102,1.161,1.200,1.225,1.252,
                        1.278,1.304,1.327,1.350,1.375,1.402])
    if level == 4:
        heights = np.delete(heights, [1,5,7])
    for sector in range(4):
        ys = heights[:,None]
        arm = np.interp(ys,[1.23,1.26,1.30,1.33,1.35,1.375],[0,.36,.72,.69,.48,0])
        eye = np.interp(ys,[1.161,1.200,1.225,1.252,1.278,1.304,1.327,1.350],
                        [0,.17,.30,.36,.32,.22,.10,0])
        # Measurements above are in radians about the cutting form.
        left = (_edge(ys)-.045,_PI/2+arm-.01,_PI+eye-.009,1.5*_PI+arm-.01)[sector]
        right = (_PI/2-arm+.01,_PI-eye+.009,1.5*_PI-arm+.01,2*_PI+_edge(ys)+.045)[sector]
        u = np.linspace(0,1,count)
        a = left*(1-u)+right*u
        y = ys+.008*np.sin(a)*np.clip((ys-1.35)/.052,0,1)
        edge = a[0:1]
        hem = .618+.144*np.sin(edge)-.021*np.cos(edge)
        rows = (13,11,9,7,4)[level]
        rise = np.linspace(0,1,rows-1,endpoint=False)[:,None]
        bottom = hem+(.95-hem)*rise
        below = np.vstack((bottom,np.full_like(edge,.95)))
        dye_gap = (.001,.003,.001,.005)[sector]
        sweep = .007*np.sin(6*edge+4*rise)*(1-rise)**1.5
        ease = dye_gap + np.vstack((sweep,np.zeros_like(edge)))
        gore = np.concatenate((xyz(edge,below,ease),xyz(a,y,dye_gap)))
        add(gore,bind='dress')
        add(xyz(edge,hem+np.array([.0,.007])[:,None],ease[0]+.0018),
            'brocade','37877C','skirt',.0014)

    # Offset collar edge and frog closures sit on the overlap, not on a flat chest plane.
    def stitch(a,y,width,color,relief):
        a,y = np.broadcast_arrays(a,y)
        # A strip in the local developed pattern, offset across its tangent.
        dx,dy=np.gradient(a)*.13,np.gradient(y)
        length=np.hypot(dx,dy)
        w = np.array([-.5,.5])*width
        add(xyz(a[:,None]-dy[:,None]/length[:,None]*w/.13,
                y[:,None]+dx[:,None]/length[:,None]*w,relief),'embroidery',color,thickness=.0014)

    # Bound the actual cut edges. Trace both lips as one continuous stitch,
    # slightly outside the cut so its contrasting facing reads from the rear.
    h = np.array([1.161,1.200,1.225,1.252,1.278,1.304,1.327,1.350])
    w = np.array([0,.17,.30,.36,.32,.22,.10,0])
    if level==4:
        h,w=h[[0,1,3,5,7]],w[[0,1,3,5,7]]
    stitch(_PI+np.r_[w,-w[-2::-1]],np.r_[h,h[-2::-1]],.005,'37877C',.006)
    y = heights
    stitch(_edge(y)+.046,y,.004,'76B5A1',.008)
    for h in (1.246,1.286,1.333):
        # Paired cord ends on the underlap; a narrow throat opens around
        # the knot on the opposite lap. The middle is genuinely open.
        t = np.linspace(-_PI,_PI,(23,19,15,11,7)[level])
        base = _edge(h)+.046
        a = base+.16*np.cos(t)
        dy = .0048*np.sin(t)*(1+.76*np.cos(t)) + .0006*t
        stitch(a,h+dy,.0024,'D3BC82',.011)
        bead = np.linspace(-1,1,3)
        add(xyz(base+.085+bead[:,None]*.021,
                h+np.array([-.0025,.0025])[None,:],
                .013+.002*(1-bead[:,None]**2)),
            'embroidery','D3BC82',thickness=.0025)

    # Side-waist climbing embroidery and individual five-lobed jasmine flowers.
    s=np.linspace(0,1,(18,16,12,10,5)[level])
    stitch(-1.11+.23*np.sin(s*_PI*1.55),1.035+.106*s,.0038,'76B5A1',.007)

    def jasmine(a0,h,r):
        # One continuous, fluted corolla with a raised centre and five rounded petals.
        # Joined radial fans avoid zero-area poles and holes through the flower.
        k=(35,30,25,20,10)[level]
        t=np.arange(k)*2*_PI/k
        lobes=.73+.27*np.cos(5*t)
        rim=xyz(a0+r*lobes*np.cos(t)/.13,h+r*lobes*np.sin(t),.010)
        front=xyz(a0,h,.016)
        back=xyz(a0,h,.006)
        p=np.vstack((front,rim,back))
        j=np.arange(k)+1
        nxt=np.roll(j,-1)
        f=np.vstack((np.column_stack((np.zeros(k,int),j,nxt)),
                     np.column_stack((np.full(k,k+1),nxt,j))))
        # Split front/back charts at the rim.
        tri = p[f]
        faces = np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        n = np.zeros_like(p)
        for corner in f.T:
            np.add.at(n,corner,faces)
        n /= np.linalg.norm(n,axis=1,keepdims=True)
        angle=np.stack((np.cos(t),np.sin(t)),axis=1)
        uv=np.vstack(([.25,.50],[.25,.50]+angle*lobes[:,None]*[.22,.44]))
        indices=np.r_[0,j,k+1,j]
        f[k:]=np.column_stack((np.full(k,k+1),nxt+k+1,j+k+1))
        pieces.append((dict(p=p[indices].astype('f'),n=n[indices].astype('f'),
                            uv=np.vstack((uv,uv+[.5,0])).astype('f'),f=f.astype('i')),
                       'embroidery','E9DFC5','fit'))

    jasmine(_PI-.28,1.337,.012)
    jasmine(-.885,1.08,.011)
    jasmine(-1.19,1.131,.008)
    return pieces
