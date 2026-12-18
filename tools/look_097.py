"""097 / coral crossed halter over an opaque slip and a knotted sea-leaf sarong."""
from operator import index

import numpy as np

from atelier import shell
from blender_pattern import _section, _torso


def _printed_faces(cloth, shape, outlines):
    """Transfer flat dye polygons onto the actual tessellated outside of a shell.

    Geometry-only delivery has no per-look texture slot. Clip the ink against
    each cloth triangle in pattern coordinates, then transfer barycentrically:
    prints follow the crease even when a distant LOD switches its diagonal.
    Outlines must be convex (compose the print from individual brush strokes).
    No new cloth wall or differently weighted stiff decoration is introduced.
    """
    rows, cols = shape
    total = rows*cols
    chart = cloth['uv'][:total].astype(float)
    chart = (chart-chart.min(axis=0))/np.ptp(chart,axis=0)
    local = cloth['f'][:2*(rows-1)*(cols-1)]
    xy = chart[local]
    low, high = xy.min(axis=1), xy.max(axis=1)
    mid = (cloth['p'][:total]+cloth['p'][total:])*.5
    offset = cloth['p'][:total]-mid
    radial = np.sum((mid[:,0]*offset[:,0]+(mid[:,2]+.016)*offset[:,2]))
    outer = cloth['p'][:total] if radial>0 else cloth['p'][total:]
    # Bias the ink's carrier by a fraction of a millimetre against depth
    # fighting; shared points use the same direction on adjacent triangles.
    norm = outer-mid
    norm = norm/np.linalg.norm(norm,axis=1,keepdims=True)
    outer = outer+.00032*norm
    vertices, normals, uv, faces = [], [], [], []

    def det(a,b):
        return a[0]*b[1]-a[1]*b[0]

    for outline in outlines:
        polygon = np.asarray(outline,float)
        candidates = np.where(np.all((high>=polygon.min(0)) & (low<=polygon.max(0)),axis=1))[0]
        for tri in candidates:
            coord = xy[tri]
            clipped = list(polygon)
            rotate = np.roll(coord,-1,axis=0)
            for a,b in zip(coord,rotate):
                if not clipped:
                    break
                ring, clipped = clipped, []
                s = ring[-1]
                ds = det(b-a,s-a)
                for e in ring:
                    de = det(b-a,e-a)
                    if (ds>=0)!=(de>=0):
                        clipped.append(s+(e-s)*(ds/(ds-de)))
                    if de>=0:
                        clipped.append(e)
                    s,ds = e,de
            if len(clipped)<3:
                continue
            ids = local[tri]
            d1,d2 = coord[1]-coord[0],coord[2]-coord[0]
            for j in range(1,len(clipped)-1):
                q = np.array([clipped[0],clipped[j],clipped[j+1]])
                area = det(q[1]-q[0],q[2]-q[0])
                if abs(area)<1e-7:  # below a texel on the material atlas
                    continue
                ab = np.linalg.solve(np.stack((d1,d2),axis=1),(q-coord[0]).T).T
                w = np.column_stack((1-ab.sum(axis=1),ab))
                pos = w@outer[ids]
                nn = w@norm[ids]
                nn /= np.linalg.norm(nn,axis=1,keepdims=True)
                face = np.arange(len(vertices),len(vertices)+3)
                if np.dot(np.cross(pos[1]-pos[0],pos[2]-pos[0]),nn.mean(0))<0:
                    face = face[::-1]
                faces.append(face)
                vertices.extend(pos); normals.extend(nn); uv.extend(.02+.96*q)
    if not faces:
        raise ValueError("print does not meet the cloth chart")
    return dict(p=np.asarray(vertices,'f'),n=np.asarray(normals,'f'),
                f=np.asarray(faces,'i'),uv=np.asarray(uv,'f'))


def build(body, level):
    level = index(level)
    if not 0 <= level < 5:
        raise ValueError("097: expected LOD 0..4")
    nr, nc, rr, rc = ((13,37,15,55),(11,31,12,45),(9,25,10,37),
                       (7,19,7,27),(4,15,5,17))[level]
    gauge = _torso(_section(body['p'][body['f']],.949),.949)
    sx,sz = np.ptp(gauge,axis=0)/[.31604,.20368]
    parts = []

    def add(grid, mm, mat, dye, mode):
        obj = shell(grid*np.array([sx,1,sz]), mm*.001)
        parts.append((obj,mat,dye,mode))
        return obj

    def cut(a,y,ease):
        a,y = np.broadcast_arrays(a,y)
        h = [.62,.85,.95,1.,1.05,1.10,1.15,1.20,1.225,1.3,1.35,1.383]
        w = np.interp(y,h,[.204,.171,.159,.141,.112,.093,.106,.120,.126,.154,.160,.118])
        rear = np.interp(y,h,[-.133,-.117,-.121,-.102,-.062,-.055,-.072,-.086,-.094,-.094,-.080,-.060])
        front = np.interp(y,h,[.111,.081,.086,.086,.082,.089,.101,.140,.150,.089,.051,.043])
        return np.stack(((w+ease)*np.sin(a),y,(front+rear)/2+((front-rear)/2+ease)*np.cos(a)),-1)

    u = np.linspace(0,1,nc)
    v = np.linspace(0,1,nr)[:,None]
    a = np.pi+u*(2*np.pi+.033)
    cap_v = np.sort(np.r_[v.ravel(),.21,.46])[:,None]
    y = (1.235+.036*np.cos(a))*(1-cap_v)+1.044*cap_v
    add(cut(a,y,.030),1.7,'knit','cc675a','fit')

    # Two separate swathes from opposite waist darts, crossing above the
    # ribs and circling to a *common back-neck seam*. No painted X.
    u = np.linspace(0,1,max(4,nc//4))
    v = np.linspace(0,1,nr+2)
    # Preserve the bend at the nape; omit a regular row if it nearly
    # coincides with a shaping station in the coarse pattern.
    stations = np.array([.08,.18,.27,.34])
    v = np.sort(np.r_[v[np.min(abs(v[:,None]-stations),axis=1)>.026], stations])[:,None]
    for side in (-1,1):
        center = np.interp(v,[0,.19,.40,.63,.82,1],[np.pi,1.14,.60,.05,-.45,-.92])
        width = np.interp(v,[0,.22,.55,1],[.10,.13,.44,.64])
        a = side*(center+(2*u-1)*width)
        yc = np.interp(v,[0,.19,.40,.63,.82,1],[1.405,1.409,1.309,1.228,1.145,1.058])
        y = yc+.013*(2*u-1)*np.sin(np.pi*v)
        extra = .029-.006*v**3+.004*np.sin(np.pi*u)+(.004 if side==1 else 0)*np.sin(np.pi*v)
        # Narrow to the neck column instead of spanning the whole shoulder
        # width at chin height. Keep the rear scarf over the nape.
        grid = cut(a,y,extra)
        nape = np.clip((.34-v)/.13,0,1)
        # Upright band behind the neck, easing into the crossed fronts.
        # Its width runs up the nape, not horizontally off the shoulders.
        theta = side*center
        drape = (np.pi-np.abs(theta))/(np.pi-1.14)
        grid[...,0] += nape*(.065*np.sin(theta)-grid[...,0])
        grid[...,1] += nape*(1.428-.006*drape + .012*(2*u-1) - y)
        grid[...,2] += nape*(-.013+.074*np.cos(theta)-grid[...,2])
        grid[...,2] += .032*np.exp(-((v-.278)/.066)**2)
        add(grid,1.5,'silk','ed8975' if side<0 else 'e67b69','fit')

    # The inner separate is opaque all the way around the wrap slit.
    u = np.linspace(0,1,nc)
    v = np.linspace(0,1,max(4,nr//2))[:,None]
    a = -.6+u*(2*np.pi+.034)
    y = 1.062-v*(.302+.012*np.cos(a+.6))
    add(cut(a,y,.020+.007*v),1.7,'knit','a34f54','skirt')

    u = np.linspace(0,1,rc)
    v = np.linspace(0,1,rr)[:,None]
    a = 1.59-.30*(1-u)**8+u*(2*np.pi+.19)+.29*v*(2*u-1)
    edges = np.abs(2*u-1)**4
    y = 1.034+.014*edges - v*(.375-.170*edges+.041*np.cos(a+.4))
    ease = .037+.016*v+.011*np.sin(3*a+v)**2*v+.018*(u**8)
    wrap = add(cut(a,y,ease),1.12,'chiffon','31958b','skirt')

    # A repeat of diagonal pairs of brush-printed banana leaves on the
    # gauze itself. The print is not part of the underlying opaque skirt.
    leaves = []
    for i,(cx,cy) in enumerate(((.20,.53),(.42,.70),(.65,.50),(.82,.70))):
        for branch in (-1,1):
            axis = np.array([branch*.031,-.059]); cross = np.array([.011,branch*.012])
            root = np.array([cx,cy+.002*i])
            leaves.append([root,root+.43*axis+cross,root+axis,root+.56*axis-cross])
    parts.append((_printed_faces(wrap,(rr,rc),leaves),'chiffon','d7dd9d','skirt'))

    # Cloth knot is a compressed, swept crossing, not a metal torus.
    # Both trailing ends start in its throat; the longer one hangs forward.
    u = np.linspace(-1,1,max(4,nc//5)); v = np.linspace(0,1,max(5,nr))[:,None]
    phase = -.96*np.pi+1.96*np.pi*v
    x = .158+.020*np.cos(phase)+.006*u*np.sin(phase)
    y = 1.046+.016*np.sin(phase)+.009*u*np.cos(phase)
    z = -.017+.047*(v-.5)+.003*u
    add(np.stack(np.broadcast_arrays(x,y,z),-1),2.6,'silk','367f78','skirt')
    for side in (-1,1):
        lock = .82 if side>0 else .18
        ph = -.96*np.pi+1.96*np.pi*lock
        x = .158+.020*np.cos(ph)+.006*u*np.sin(ph)+.045*np.sin(.75*np.pi*v)
        y = 1.046+.016*np.sin(ph)+.009*u*np.cos(ph)-v*(.144 if side>0 else .101)+.010*u*v
        z = -.017+.047*(lock-.5)+.003*u+side*(.054+.012*u)*v
        add(np.stack((x,y,z),-1),1.2,'chiffon','31958b','train')
    return parts
