"""Refit footwear without changing the original costume above the legs."""
import struct
import numpy as np
import pattern_cut

# Stock body holes stop at different heights inside each boot. These planes
# intersect a complete skin loop above the hole, before the legs join.
_JOIN = {'036': .686, '039': .641, '044': .687}


def _read(g, buf, sh, j):
    p,n,uv,f,i,w = g.read_lod_geom(buf,sh,j)
    vb,ld = sh['vb'],sh['lods'][j]
    off = vb['file_off'] + ld['first_v']*vb['stride']
    def attr(key,dt):
        return np.ndarray(len(p),dt,buf,off+vb['attrs'][key][1],strides=(vb['stride'],)).copy()
    t,hand = g.unpack_snorm10(attr('_t0','<u4'))
    return (p,n,uv,f,i,w,t,hand), attr('_c0','<u4')


def _join_legs(body, donor, height, slots):
    # Two explicit section loops joined with a triangle strip, rather than
    # depending on the game loading an AC at exactly the same LOD.
    top,upper,_ = pattern_cut._split(body, body[3], body[0][:,1]-height)
    bottom,lower,_ = pattern_cut._split(donor, donor[3], height-.024-donor[0][:,1])
    ids = slots[bottom[4]]
    if (ids[np.unique(lower)][bottom[5][np.unique(lower)]>0]<0).any():
        raise ValueError('Missing lower-limb joint')
    bottom = (*bottom[:4],np.where(bottom[5]>0,ids,0).astype('u1'),*bottom[5:])
    offset = len(top[0])
    mesh = tuple(np.concatenate((a,b)) if k!=3 else None for k,(a,b) in enumerate(zip(top,bottom)))
    p = mesh[0]
    def ring(faces,h,sign):
        v = np.unique(faces)
        v = v[(abs(p[v,1]-h)<.0006)&(sign*p[v,0]>0)]
        _,ix = np.unique(np.rint(p[v]*10000).astype(int),axis=0,return_index=True)
        v = v[ix]
        x,_,z = p[v].T
        angle = np.arctan2(x-(x.max()+x.min())*.5,z-(z.max()+z.min())*.5)
        order = np.argsort(angle)
        return v[order],angle[order]
    strips = []
    lower = lower+offset
    for side in (-1,1):
        a,u = ring(upper,height,side)
        b,v = ring(lower,height-.024,side)
        i=j=0
        while i<len(a) or j<len(b):
            if j==len(b) or (i<len(a) and u[i]<v[j]):
                strips.append((a[i-1],b[j-1],a[i]))
                i+=1
            else:
                strips.append((b[j-1],b[j],a[i-1]))
                j+=1
    return mesh,np.vstack((upper,lower,strips))


def _elbow(mesh):
    # The right bracer of CD_039 doubles as the outer elbow. Find the true
    # open perimeter after welding UV seams, then reuse its directed edges.
    p,n,_,faces = mesh[:4]
    _,ids = np.unique(np.rint(p.astype(float)*10000),axis=0,return_inverse=True)
    edges = np.vstack((faces[:,[0,1]],faces[:,[1,2]],faces[:,[2,0]]))
    edges = edges[(p[edges,0]<-.16).all(1)]
    _,idx,count = np.unique(np.sort(ids[edges],axis=1),axis=0,return_index=True,return_counts=True)
    a,b = edges[idx[count==1]].T
    normal = n[a].mean(0)
    return pattern_cut.cap_section(mesh,faces,a,b,normal/np.linalg.norm(normal),.013)


def _keep(g, code, name, mesh, names):
    p,_,_,f,ib,w = mesh[:6]
    main = names[ib[np.arange(len(p)),w.argmax(1)]]
    keep = np.ones(len(f),bool)
    for group in g.find_islands(f,len(p)):
        v = np.unique(f[group]); q = p[v]; lo,hi = q.min(0),q.max(0)
        parts = set(main[v])
        x,y,z = (lo+hi)*.5
        # Arm ornaments on top of intact skin. The opposite arm of 039 and
        # the forearm of 044 rely on their sleeve for the actual silhouette.
        if ((code=='033' and .207<abs(x)<.25 and parts=={'Arm1Twist'}) or
            (code=='039' and x<-.16 and lo[1]>.93) or
            (code=='044' and .15<x<.22 and parts=={'Arm1Twist'} and hi[1]<1.33 and hi[0]-lo[0]<.06) or
            (code=='044' and -.26<x<-.164 and parts=={'Arm1Twist'} and hi[1]<1.30) or
            (code=='044' and -.11<x<-.07 and y>1.32 and z>.03 and hi[0]-lo[0]<.075) or
            (code=='036' and y>1.36 and z<-.05 and hi[0]-lo[0]<.04)):
            keep[group] = False
            continue
        leg = any(b.startswith(('Foot','Toe','Leg','Knee')) for b in parts)
        if leg and all(b.startswith(('Foot','Toe','Leg','Knee')) for b in parts):
            # The pleated shorts and their facing are weighted like boots.
            if (code=='039' and lo[1]>.61) or (code=='048' and hi[1]>.3):
                continue
            if hi[1]<.825 and hi[0]-lo[0]<.20:
                keep[group] = False
        elif code in ('025','033','048') and lo[1]>.94 and hi[1]<1.12 and np.min(abs(q[:,0]))>.34:
            if all(b.startswith(('Arm','Hand')) for b in parts):
                keep[group] = False
        # The coarse shadow sometimes welds the two shoes to a larger panel.
        if 'Shadow' in name and leg:
            keep[group] &= p[f[group],1].max(1)>.13
    return f[keep]


def fit(g, wardrobe, buf, code, bones, palette, shapes, shoe):
    skin,dress = shapes[:2]
    names = np.asarray([bones[k][6:] for k in palette])
    slots = {bones[b]:k for k,b in enumerate(palette)}
    _,donor_names,donor = wardrobe._source(g)
    donor_slots = np.full(256,-1,'i')
    for k,name in donor_names.items():
        if name in slots:
            donor_slots[k] = slots[name]
    pairs = []
    levels = []
    used = set()
    for j in range(5):
        body,_ = _read(g,buf,skin,j)
        if code=='039':
            body = _elbow(body)
        cloth,colors = _read(g,buf,dress,j)
        bf = body[3]
        if code in _JOIN:
            body,bf = _join_legs(body,donor[j],_JOIN[code],donor_slots)
        df = _keep(g,code,dress['name'],cloth,names)
        levels.append((body,bf,df))
        pairs.append((cloth,colors))
        for mesh,f in ((body,bf),(cloth,df)):
            v = np.unique(f)
            used.update(np.unique(mesh[4][v][mesh[5][v]>0]))
    for sh in shapes[2:]:
        if 'Shadow' not in sh['name']:
            continue
        for j,ld in enumerate(sh['lods']):
            mesh = g.read_lod_geom(buf,sh,j)
            faces = _keep(g,code,sh['name'],mesh,names)
            out = np.frombuffer(buf,('<u1','<u2','<u4')[ld['idx_fmt']],ld['idx_cnt'],ld['idx_off'])
            out[:faces.size] = faces.ravel(); out[faces.size:] = 0
    # A few stock skin draws omit both knee bones. Extend the metadata
    # section into its alignment gap, not into the bounds array after FSHP.
    if code in _JOIN:
        bones_used = sorted({palette[k] for k in used})
        reloc = struct.unpack_from('<I',buf,0x18)[0]
        info = struct.unpack_from('<Q',buf,0xb0)[0]
        pool = struct.unpack_from('<Q',buf,info+8)[0]
        start = (struct.unpack_from('<I',buf,reloc+28)[0]+7)&~7
        end = start+2*len(bones_used)
        if end>pool or any(buf[start:end]):
            raise ValueError(f'CD_{code}: insufficient metadata padding')
        struct.pack_into('<I',buf,reloc+28,end)
        struct.pack_into(f'<{len(bones_used)}H',buf,start,*bones_used)
        struct.pack_into('<Q',buf,skin['fshp_off']+32,start)
        struct.pack_into('<H',buf,skin['fshp_off']+88,len(bones_used))
    inv = {k:g.get_bone_inv_bind(buf,bones[palette[k]]) for k in used}
    identity = np.arange(256,dtype='u1')
    pattern_cut.layout(buf,skin,dress,levels)
    for j,(body,bf,df) in enumerate(levels):
        cloth,colors = pairs[j]
        wardrobe._pack(g,buf,skin,j,body,bf,identity,inv,shoe)
        wardrobe._pack(g,buf,dress,j,cloth,df,identity,inv,None,colors=colors)
