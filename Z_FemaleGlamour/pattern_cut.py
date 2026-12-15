"""Split a continuous donor into skin and textile along real garment edges."""
from __future__ import annotations

import struct
import numpy as np

import couture_materials as cm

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
    a = np.clip(u/.074, 0, 1)
    lip = center + (peak-center)*a*(2-a) - .048*np.clip((u-.074)/.052,0,1)**2
    rear = back + (1.224-back)*np.clip(u/.115,0,1)**1.65
    front = cm._step(z+.002, .102)
    top = rear + (lip-rear)*front
    if look.accent == 'asymmetric' or code in ('024y','037y','031y'):
        top += .019*np.tanh(x/.061)
    if code in ('031','031y','041'):
        top += .004*np.cos(205*x)*front
    curve = np.clip(u/.128,0,1)**1.4
    bottom = low + .025*curve
    if look.neckline == 'harness_corset':
        # Basque point in front, swept-up flanks and a narrow back.
        bottom += .037*curve + .027*(1-front)*(1-curve)
    elif look.neckline == 'keyhole_open':
        bottom += .026*np.exp(-(x/.039)**2)*front
    elif look.neckline == 'sheer_bodysuit':
        bottom += .016*np.sin(x*22) + .018*(1-front)
    waist = .928 + .022*curve
    return top,bottom,waist


def _split(mesh, faces, d):
    """Clip both halves in one pass. Interpolate weights in joint space."""
    p,n,uv,_,ib,w,t,hand = mesh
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
    h = (d[a]/(d[a]-d[b]))[:,None]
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
    mesh = (interp(p),interp(n,True),interp(uv),None,np.vstack((ib,ids.astype('u1'))),
            np.vstack((w,extra)),interp(t,True),np.concatenate((hand,hand[a])))
    # Successive clips on a coarse triangle can intersect both sides of a
    # narrow wedge at the same 0.1 mm position. Collapse that cut segment on
    # both panels, never across independent UV charts.
    left,right = (np.asarray(part) for part in parts)
    if segments:
        pairs = np.asarray(segments)
        points = np.rint(mesh[0][pairs].astype(float)*10000)
        same = pairs[(points[:,0]==points[:,1]).all(1)]
        if len(same):
            for panel in (left,right):
                for src,dst in same:
                    panel[panel==src] = dst
            def live(tri):
                a,b,c = tri.T
                return tri[(a!=b)&(b!=c)&(c!=a)]
            left,right = live(left),live(right)
    return mesh,np.vstack((faces[outer],left)),np.vstack((faces[inner],right))


def cut(code, level):
    # Arms fall beside the torso in bind pose. Exclude them by a continuous
    # lateral boundary, not by material name, triangle centre or VB capacity.
    p = level[0]
    top,_,_ = edges(code,p)
    side = .128 + .32*np.maximum(1.23-p[:,1],0.) - abs(p[:,0])
    side[p[:,1]<.98] = np.maximum(side[p[:,1]<.98],.18-abs(p[p[:,1]<.98,0]))
    mesh,cloth,skin = _split(level, level[3], np.minimum(top-p[:,1],side))
    mesh, bodice, lower = _split(mesh,cloth,mesh[0][:,1]-edges(code,mesh[0])[1])
    mesh, waist, lower = _split(mesh,lower,mesh[0][:,1]-edges(code,mesh[0])[2])
    return mesh,np.vstack((skin,waist)),np.vstack((bodice,lower))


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
