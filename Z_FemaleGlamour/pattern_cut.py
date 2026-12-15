"""Split a continuous donor into skin and textile along real garment edges."""
from __future__ import annotations

import struct
import numpy as np

import couture_materials as cm
import hosiery

# Front centre, high point, back, lower edge. Heights are in bind metres.
# The two sides share the cut vertices, not just sampled colour values.
_BLOCKS = {
    'micro_bra':       (1.191, 1.276, 1.177, 1.112),
    'underboob':       (1.235, 1.293, 1.182, 1.119),
    'sheer_bodysuit':  (1.189, 1.275, 1.143, 1.076),
    'deep_sling':      (1.149, 1.301, 1.146, 1.072),
    'harness_corset':  (1.179, 1.279, 1.155, 1.065),
    'keyhole_open':    (1.162, 1.286, 1.147, 1.082),
}
_EDITION = {
    '021': (1.170, 1.282, 1.136, 1.055), '021x': (1.196, 1.273, 1.147, 1.099),
    '022': (1.179, 1.285, 1.135, 1.060), '022e': (1.189, 1.276, 1.142, 1.091),
    '022x': (1.155, 1.288, 1.154, 1.050), '022y': (1.169, 1.277, 1.144, 1.086),
    '024': (1.191, 1.291, 1.172, 1.074), '024y': (1.213, 1.280, 1.164, 1.067),
    '027y': (1.187, 1.279, 1.162, 1.104), '033y': (1.152, 1.286, 1.141, 1.061),
    '031': (1.242, 1.285, 1.180, 1.065), '031y': (1.187, 1.281, 1.163, 1.094),
    '037': (1.222, 1.284, 1.174, 1.085), '037y': (1.202, 1.293, 1.159, 1.082),
    '041': (1.231, 1.287, 1.181, 1.041),
    '050': (1.165, 1.287, 1.143, 1.048), '050y': (1.193, 1.278, 1.159, 1.102),
    '097y': (1.192, 1.277, 1.160, 1.103), '100': (1.167, 1.273, 1.143, 1.068),
    '107': (1.182, 1.281, 1.158, 1.093), '107q': (1.155, 1.292, 1.138, 1.050),
    '114': (1.198, 1.278, 1.162, 1.099), '114y': (1.164, 1.283, 1.132, 1.053),
    '145': (1.164, 1.287, 1.154, 1.073),
    '054': (1.176, 1.294, 1.162, 1.078), '054y': (1.196, 1.282, 1.170, 1.103),
}


def edges(code, xyz):
    look = cm._LOOKS[code]
    center, peak, back, low = _EDITION.get(code, _BLOCKS[look.neckline])
    x, _, z = xyz.T
    u = abs(x)
    # A physical curve across the front avoids pinching the neckline where
    # the depth changes. The back drops to the centre instead of mirroring it.
    # Round the point of the sweetheart and ease out into the underarm.
    # Narrow scallops belong on the binding, not in the structural edge.
    radius = .009 if code == '041' else .005
    a = np.minimum((np.hypot(x,radius)-radius)/(np.hypot(.074,radius)-radius),1.)
    lip = center + (peak-center)*a*(2-a) - .048*cm._step(u-.103,.058)
    rear = back + (1.224-back)*cm._step(u-.062,.124)
    front = cm._step(z+.002, .102)
    top = rear + (lip-rear)*front
    if look.accent == 'asymmetric' or code in ('024y','037y','031y'):
        top += .019*np.tanh(x/.061)
    curve = np.clip(u/.128,0,1)**1.4
    bottom = low + .025*curve
    if look.neckline == 'harness_corset':
        # Basque point in front, swept-up flanks and a narrow back.
        bottom += .037*curve + .027*(1-front)*(1-curve)
    elif look.neckline == 'keyhole_open':
        if code == '041':
            # A shallow inverse arch, continuous into the side of the corset.
            bottom += .021*np.exp(-(x/.052)**2)*front
        else:
            bottom += .026*np.exp(-(x/.039)**2)*front
    elif look.neckline == 'sheer_bodysuit':
        bottom += .016*np.sin(x*22) + .018*(1-front)
    waist = .988 + .012*curve if hosiery.LOOK[code].top is None else .928 + .022*curve
    return top,bottom,waist


def _interpolate(mesh, a, b, h):
    """Add edge samples, interpolating influences in joint space."""
    p,n,uv,_,ib,w,t,hand = mesh
    def interp(values, unit=False):
        extra = values[a] + (values[b]-values[a])*h
        if unit:
            extra /= np.linalg.norm(extra,axis=1,keepdims=True)
        return np.vstack((values,extra))
    weights = np.zeros((len(a),256),'f')
    rows = np.arange(len(a))[:,None]
    np.add.at(weights,(rows,ib[a]),w[a]*(1-h))
    np.add.at(weights,(rows,ib[b]),w[b]*h)
    ids = np.argsort(-weights,axis=1,kind='stable')[:,:4]
    extra = np.take_along_axis(weights,ids,axis=1)
    extra /= extra.sum(1,keepdims=True)
    return (interp(p),interp(n,True),interp(uv),None,np.vstack((ib,ids.astype('u1'))),
            np.vstack((w,extra)),interp(t,True),np.concatenate((hand,hand[a])))


def _refine(code, level):
    """Bisect donor edges whose chord visibly flattens the pattern.

    Decide per edge, including across UV charts. Split its incident faces
    together so a refined dart never terminates in a T-junction.
    """
    p,faces = level[0],level[3]
    a = faces.ravel()
    b = faces[:,[1,2,0]].ravel()
    mid = (p[a]+p[b])*.5
    near = np.flatnonzero((abs(mid[:,0])<.14)&(mid[:,1]>1.)&(mid[:,1]<1.35))
    q = mid[near]
    divide = np.zeros(len(q),bool)
    for edge,height in zip(edges(code,p)[:2],edges(code,q)[:2]):
        chord = (edge[a[near]]+edge[b[near]])*.5
        divide |= (abs(height-q[:,1])<.035)&(abs(height-chord)>.0007)
    select = near[divide]
    # A single very long donor edge can span an entire curved leg opening.
    # Resolve the facing before lifting it; leave the untouched legs alone.
    detail = (mid[:,1]>.79)&(mid[:,1]<.957)&(abs(mid[:,0])<.135)
    if code=='041':
        # Refine the bow interior only. Leave the boundary and the narrow
        # central dart to the curvature-based splits above.
        detail |= (mid[:,1]>1.105)&(mid[:,1]<1.202)&(abs(mid[:,0])<.052)&(mid[:,2]>.069)
    selected = np.flatnonzero(detail)
    length = np.linalg.norm(p[a[selected]]-p[b[selected]],axis=1)
    select = np.union1d(select,selected[length>.009])
    if not len(select):
        return level,faces
    links = np.sort(np.column_stack((a[select],b[select])))
    links,index = np.unique(links,axis=0,return_inverse=True)
    mids = np.full(faces.shape,-1)
    mids.flat[select] = len(p)+index
    count = (mids>=0).sum(1)
    out = [faces[count==0]]
    for k in (1,2,3):
        take = count==k
        # Rotate so AB is divided for one split, and BC, CA for two.
        m = mids[take]
        start = m.argmin(1) if k==2 else m.argmax(1)
        order = (start[:,None]+[0,1,2])%3
        a,b,c = np.take_along_axis(faces[take],order,axis=1).T
        x,y,z = np.take_along_axis(m,order,axis=1).T
        if k==1:
            pieces = ((a,x,c),(x,b,c))
        elif k==2:
            pieces = ((a,b,y),(a,y,z),(z,y,c))
        else:
            pieces = ((a,x,z),(x,b,y),(z,y,c),(x,y,z))
        out.extend(np.column_stack(piece) for piece in pieces)
    return _interpolate(level,*links.T,.5),np.vstack(out)


def _split(mesh, faces, d, field=None):
    """Clip both halves in one pass, sharing each intersection."""
    p = mesh[0]
    # Snap near an existing corner rather than producing subpixel slivers.
    d[abs(d)<.00055] = 0
    sdf = d[faces]
    outer = sdf.min(1)>=0
    inner = (sdf.max(1)<=0) & ~outer
    crossing = faces[~(inner|outer)]
    if not len(crossing):
        return mesh,faces[outer],faces[inner]
    links = {}
    segments = []
    parts = ([],[])
    for face in crossing:
        polys = ([],[])
        cut = []
        for prev,cur in zip((face[2],face[0],face[1]),face):
            if d[prev]*d[cur] < 0:
                edge = (prev,cur) if d[prev]>0 else (cur,prev)
                idx = links.setdefault(edge,len(p)+len(links))
                cut.append(idx)
                polys[0].append(idx)
                polys[1].append(idx)
            if d[cur]>=0:
                polys[0].append(cur)
            if d[cur]<=0:
                polys[1].append(cur)
        if len(cut)==2:
            segments.append(cut)
        for out,poly in zip(parts,polys):
            for k in range(2,len(poly)):
                out.append((poly[0],poly[k-1],poly[k]))
    a,b = np.asarray(list(links)).T
    if field is None:
        h = (d[a]/(d[a]-d[b]))[:,None]
    else:
        # Solve on the donor segment, rather than vertically projecting a
        # linear approximation (which can turn adjacent slivers inside out).
        lo,hi = np.zeros_like(a,dtype=p.dtype),np.ones_like(a,dtype=p.dtype)
        origin,delta = p[a],p[b]-p[a]
        for _ in range(14):
            mid = (lo+hi)*.5
            inside = field(origin+delta*mid[:,None])>0
            lo = np.where(inside,mid,lo)
            hi = np.where(inside,hi,mid)
        h = ((lo+hi)*.5)[:,None]
    mesh = _interpolate(mesh,a,b,h)
    # Successive clips on a coarse triangle can intersect both sides of a
    # narrow wedge at the same 0.1 mm position. Collapse that cut segment on
    # both panels, never across independent UV charts.
    left,right = (np.asarray(part) for part in parts)
    if segments:
        pairs = np.asarray(segments)
        points = mesh[0][pairs]
        if field is not None:
            same = pairs[np.linalg.norm(points[:,0]-points[:,1],axis=1)<.00018]
        else:
            keys = np.rint(points.astype(float)*10000)
            same = pairs[(keys[:,0]==keys[:,1]).all(1)]
        if len(same):
            for src,dst in same:
                if field is not None:
                    # The short segment may end on a chart boundary. Move
                    # every copy of that corner without merging their UVs.
                    twins = np.all(mesh[0]==mesh[0][src],axis=1)
                    for values in (mesh[0],mesh[4],mesh[5]):
                        values[twins] = values[dst]
                    # A following segment may refer to the retired index.
                    same[same==src] = dst
                for panel in (left,right):
                    panel[panel==src] = dst
            def live(tri):
                a,b,c = tri.T
                return tri[(a!=b)&(b!=c)&(c!=a)]
            left,right = live(left),live(right)
    return mesh,np.vstack((faces[outer],left)),np.vstack((faces[inner],right))


def _bind(code, mesh, skin, cloth):
    """Lift the textile and turn its free edges down to the skin.

    The side wall uses the original cut UVs and weights at both heights.
    Only the cloth faces move to the raised row; there is no body underneath.
    """
    p,n,uv,_,ib,w,t,hand = mesh
    fabric = np.unique(cloth)
    # UV seams may put adjacent faces in different vertex fans. Identify
    # the actual interface by welded edges, not common vertex indices.
    _,group = np.unique(p,axis=0,return_inverse=True)
    def boundary(faces):
        a,b = faces.ravel(),faces[:,[1,2,0]].ravel()
        u,v = group[a],group[b]
        return a,b,np.minimum(u,v)*len(p)+np.maximum(u,v)
    a,b,key = boundary(cloth)
    shared = np.isin(key,boundary(skin)[2])
    a,b = a[shared],b[shared]
    rim = np.unique(np.r_[a,b])
    raised = np.arange(len(p))
    raised[rim] = len(p)+np.arange(len(rim))
    outer = raised[fabric]
    # A smooth radial field is identical on both sides of a UV split,
    # even at the centre dart where donor normals point in opposite directions.
    panel = p[fabric]
    x,y,z = panel.T
    lift = np.column_stack((x,np.zeros_like(y),1.5*(z-.01)))
    lift /= np.linalg.norm(lift,axis=1,keepdims=True)
    top,bottom,waist = edges(code,panel)
    inset = np.minimum(abs(y-waist),np.minimum(abs(y-bottom),abs(y-top)))
    thickness = .0016*cm._step(y-.88,.080) + .0018*cm._step(.006-inset,.012)
    if code=='041':
        # Sculpt the knot and both rolled lobes in the same local frame as
        # the embroidered ribbon. The mirrored chart seam shares this crest.
        scale = np.clip((top-bottom)/.125,.8,2.4)
        u = .125*np.arctan2(abs(x)*(11/14),z)/scale
        v = (y-bottom-.60*(top-bottom))/scale
        knot = cm._bell(u,.005)*cm._bell(v,.007)
        fold = cm._bell(u-.014,.008)*cm._bell(v-.002,.009)
        thickness += .0055*knot+.0042*fold
    thickness[np.isin(fabric,rim)] = .0034
    xyz = np.vstack((p,p[rim]))
    xyz[outer] += lift*thickness[:,None]
    # Blend the outward face of the turned edge into the bound crest.
    side = np.cross(p[b]-p[a],xyz[raised[a]]-p[a])
    normal = np.vstack((n,n[rim]))
    wall = np.zeros_like(n)
    np.add.at(wall,group[a],side)
    np.add.at(wall,group[b],side)
    wall = wall[group[rim]]
    wall /= np.maximum(np.linalg.norm(wall,axis=1,keepdims=True),1e-12)
    normal[raised[rim]] += .70*wall
    normal[raised[rim]] /= np.linalg.norm(normal[raised[rim]],axis=1,keepdims=True)
    def extend(values):
        return np.concatenate((values,values[rim]))
    mesh = xyz,normal,extend(uv),None,extend(ib),extend(w),extend(t),extend(hand)
    return mesh,skin,np.vstack((raised[cloth],np.column_stack((a,b,raised[b])),
                                np.column_stack((a,raised[b],raised[a]))))


def cut(code, level):
    # Arms fall beside the torso in bind pose. Exclude them by a continuous
    # lateral boundary, not by material name, triangle centre or VB capacity.
    def neckline(p):
        x,y,_ = p.T
        side = .128 + .32*np.maximum(1.23-y,0.) - abs(x)
        side[y<.98] = np.maximum(side[y<.98],.18-abs(x[y<.98]))
        return np.minimum(edges(code,p)[0]-y,side)
    def hem(p):
        return p[:,1]-edges(code,p)[1]
    def waistband(p):
        return p[:,1]-edges(code,p)[2]
    mesh,faces = _refine(code,level)
    mesh,cloth,skin = _split(mesh,faces,neckline(mesh[0]),neckline)
    mesh,bodice,lower = _split(mesh,cloth,hem(mesh[0]),hem)
    mesh,waist,lower = _split(mesh,lower,waistband(mesh[0]),waistband)
    return _bind(code,mesh,np.vstack((skin,waist)),np.vstack((bodice,lower)))


def single_shoulder(level):
    """CD_022 has no right arm. Close the shoulder on the shared skin mesh."""
    p = level[0]
    plane = p[:,0]+.153+np.clip(1.16-p[:,1],0,.050)
    mesh,faces,_ = _split(level,level[3],plane)
    p,n,uv,_,ib,w,t,hand = mesh
    # The plane crosses a single convex arm section. Reverse each cut edge
    # in the cap, keeping both copies of every UV seam on the original rim.
    rim = np.r_[plane==0, np.ones(len(p)-len(plane),bool)]
    border = faces[rim[faces].sum(1)==2]
    j = (~rim[border]).argmax(1)
    a,b = border[np.arange(len(j))[:,None],(j[:,None]+[1,2])%3].T
    return cap_section(mesh,faces,a,b,[-1.,0.,0.],.019)


def cap_section(mesh, faces, a, b, normal, rise):
    p,n,uv,_,ib,w,t,hand = mesh
    center = p[a].mean(0) + np.asarray(normal,dtype=p.dtype)*rise
    tangent = t[a].mean(0)
    tangent -= np.dot(tangent,normal)*np.asarray(normal)
    tangent /= np.linalg.norm(tangent)
    weights = np.bincount(ib[a].ravel(),w[a].ravel())
    ids = np.argsort(-weights)[:4]
    cap = np.column_stack((b,a,np.full_like(a,len(p))))
    return (np.vstack((p,center)),np.vstack((n,normal)),np.vstack((uv,uv[a].mean(0))),
            np.vstack((faces,cap)),np.vstack((ib,ids.astype(ib.dtype))),
            np.vstack((w,weights[ids]/weights[ids].sum())),np.vstack((t,tangent)),
            np.append(hand,hand[a[0]]))


def _span(first, second, need):
    """Allocate in the two original GPU spans, never over a third draw."""
    lo,end = first
    start,limit = second
    if end+7 < start:
        if need[0]<=end-lo and need[1]<=limit-start:
            return lo,start
        # A smaller body slot can borrow the large dress allocation, even
        # when an unrelated vertex stream lives in the gap between them.
        lo = start
    if lo+sum(need)>limit:
        raise ValueError(f'Insufficient contiguous pool: {need} > {limit-lo}')
    return lo,lo+need[0]


def layout(buf, skin, cloth, levels):
    """Retain FVTX formats and FSHP relocations; repack only pooled payloads."""
    shapes = (skin,cloth)
    info = struct.unpack_from('<Q',buf,0xb0)[0]
    pool = struct.unpack_from('<Q',buf,info+8)[0]
    counts = [[len(np.unique(l[k])) for l in levels] for k in (1,2)]
    sizes = [[(l[k].size*2+7)&~7 for l in levels] for k in (1,2)]
    starts,indices,needs = [],[],[]
    for i,sh in enumerate(shapes):
        vb = sh['vb']
        starts.append((vb['file_off'],vb['file_off']+vb['v_cnt']*vb['stride']))
        needs.append((sum(counts[i])*vb['stride']+7)&~7)
        first,last = sh['lods'][0],sh['lods'][-1]
        indices.append((first['idx_off'],(last['idx_off']+last['idx_cnt']*2+7)&~7))
    vertex = _span(*starts,needs)
    index = _span(*indices,list(map(sum,sizes)))
    for i,sh in enumerate(shapes):
        vb = sh['vb']
        fv,ma = struct.unpack_from('<QQ',buf,sh['fshp_off']+16)
        size = struct.unpack_from('<Q',buf,fv+0x30)[0]
        vb['file_off'],vb['v_cnt'] = vertex[i],sum(counts[i])
        struct.pack_into('<I',buf,fv+0x48,vertex[i]-pool)
        struct.pack_into('<I',buf,fv+0x50,vb['v_cnt'])
        struct.pack_into('<I',buf,size,vb['v_cnt']*vb['stride'])
        v,off = 0,index[i]
        for j,ld in enumerate(sh['lods']):
            if ld['idx_fmt']!=1 or ld['sub_cnt']!=1:
                raise ValueError(f"Unexpected index layout: {sh['name']}")
            rec = ma+56*j
            sub,_,_,size = struct.unpack_from('<4Q',buf,rec)
            count = levels[j][i+1].size
            struct.pack_into('<I',buf,sub+4,count)
            struct.pack_into('<I',buf,size,count*2)
            struct.pack_into('<I',buf,rec+0x20,off-pool)
            struct.pack_into('<II',buf,rec+0x2c,count,v)
            ld.update(idx_off=off,idx_cnt=count,first_v=v,end_v=v+counts[i][j])
            v += counts[i][j]
            off += sizes[i][j]
