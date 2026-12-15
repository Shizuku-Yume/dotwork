"""Reshape existing skirt panels and briefs, retaining their original topology."""
import struct

import numpy as np
from PIL import Image

import light_outerwear

# Original hem, new hem, rise of the original leg opening (metres), satin, thread.
CUTS = {
    '090':  (.60, .796, .792, '301b36', 'dea45f'),
    '093':  (.24, .853, .710, '361a31', 'd08296'),
    '092y': (.75, .868, None, '291b46', 'bc96ec'),
    '099y': (.75, .856, None, 'f3dee1', 'aa4566'),
    '036y': (.78, .868, .795, '361630', 'eca360'),
    '097y': (.69, .862, .820, '481528', 'e3ac7d'),
    '114y': (.435,.835, .810, '241522', 'ad5c79'),
    '054y': (.45, .828, .795, '561c4a', 'f394ac'),
    '027y': (.71, .866, .805, '2d1748', 'db9d68'),
}


def classify(code, name, points, joints):
    """Separate overlapping panels by joint family, not world height alone."""
    lo, hi = points.min(0), points.max(0)
    extent = max(abs(lo[0]), abs(hi[0]))
    if lo[1] > .94 or extent > .39 or hi[1] < .20:
        return None
    leg = any('Leg1' in k for k in joints)
    if '_Body' in name:
        return 'leg' if leg and extent < .23 and CUTS[code][2] is not None else None
    if '_Keep' in name or '_Mant' in name or '_Parts' in name:
        return None
    if any('__Mt_' in k or 'Mant' in k or 'Arm' in k for k in joints):
        return None
    if any('Skirt' in k or 'Apron' in k or 'ClothCD' in k for k in joints):
        if code == '036y' and any('__Wp_' in k for k in joints):
            return None  # scabbard and its suspension, not the hem
        return 'skirt'
    if extent > .231 or hi[1] > 1.12 or lo[1] < .42:
        return None
    if 'Shadow' in name and leg and lo[1] < .665:
        return 'leg'
    if code in ('092y', '099y'):
        # The thigh straps and wide hanging tapes are separate from both
        # the fitted triangle panels and the new tattoo-layer suspenders.
        if leg and lo[1] > .674:
            return 'remove'
        if .79 < lo[1] < .85 and hi[1] > .96 and extent < .16 and np.ptp(points[:,0]) > .21:
            return 'brief'
        return None
    if leg and hi[1] < .801 and code in ('090','097y','054y','027y'):
        return 'remove'
    if code == '054y' and leg and np.ptp(points[:,0]) < .032 and lo[1] < .81:
        return 'remove'
    if leg and lo[1] > CUTS[code][2]-.036 and lo[1] < .89:
        return 'brief'
    if code == '093' and .81 < lo[1] < .85 and hi[1] > .96 and extent > .14:
        return 'satin'
    if code == '054y' and .815 < lo[1] < .85 and hi[1] > .94 and extent < .11:
        return 'brief'
    if code == '036y' and .905 < lo[1] < .93 and extent < .18 and hi[1] > 1:
        return 'satin'
    if code != '054y' and lo[1] < .80 and 'Jnt_C_Hip' in joints:
        return 'skirt'
    return None


def raise_opening(points, code):
    # The upper thigh and the stitched leg opening share this continuous
    # deformation. A separate lift on just the cloth would open the leg seam.
    low = CUTS[code][2]
    if low is None:
        return
    x, y, z = points.T
    side = np.clip((np.abs(x)-.014)/.141, 0, 1)
    back = np.clip((-z-.008)/.075, 0, 1)
    rise = .819 + side*(.106-.031*back)
    original = low + {'027y':.05, '036y':.056, '097y':.017, '054y':.021}.get(code,0)*side
    if code == '093':
        rise = .823 + side*(.094-.021*back)
    bottom = min(.745, low-.049)
    weight = np.clip(np.minimum((y-bottom)/(original-bottom), (.989-y)/(.989-original)),0,1)
    y += (rise-original)*weight
    if code == '036y':
        x -= np.sign(x)*np.maximum(abs(x)-.128,0)*.48*weight


def skirt(points, code):
    original, hem = CUTS[code][:2]
    x, y, z = points.T
    # Keep the waist fixed. Preserve the closed underside of each turned hem
    # and the shadow surface by remapping all its layers with the same curve.
    side = np.clip((abs(x)-.06)/.14,0,1)
    arc = .024*side - .017*np.clip(-z/.12,0,1)
    if code in ('093','097y'):
        arc += .021*np.clip(x/.16,-1,1)
    # Keep each bend clear of narrow waistband pleats on coarser meshes.
    pivot = {'054y': .926, '093': .990}.get(code, .975)
    t = np.maximum(0, (pivot-y)/(pivot-original))
    y += (hem-original+arc)*t


def _palette(bones, palette, available):
    # A raised hem must not swing around the ankle-length skirt's last pivot.
    index = {bones[bi]:j for j,bi in enumerate(palette)}
    mapping = np.arange(256,dtype='u1')
    for k,j in index.items():
        if '__' not in k or not k.endswith(('1','2')):
            continue
        group = k.split('__')[-1].split('_')[0]
        if group not in ('Sk','Sl','Ap','Fl','Fr','El','Er'):
            continue
        parent = k[:-1]+'0'
        if parent not in index and group == 'Sk':
            parent = 'Jnt_C_Skirt'+chr(ord('D')+int(k[-2]))+'0'
        if parent in index and palette[index[parent]] in available:
            mapping[j] = index[parent]
    return mapping


def _paint(g, buf, code, panels):
    """Project a scalloped lace facing and a centre bow onto the existing UVs."""
    bo = buf.index(b'BNTX')
    key = ('DA_' if code=='097y' else 'CD_')+code+'_BC'
    desc = g.bntx_find_brtis(buf,bo)[key]
    image = g.bntx_decode_img(buf,key,bo)
    rgba = np.array(image)
    touched = np.zeros(rgba.shape[:2],bool)
    satin, trim = [np.frombuffer(bytes.fromhex(c), 'u1').astype('f') for c in CUTS[code][3:]]
    for xyz, uv, faces in panels:
        uv = uv*np.array(image.size,'f')
        for tri in faces:
            a,b,c = uv[tri]
            v, w = b-a, c-a
            det = v[0]*w[1]-v[1]*w[0]
            if abs(det)<.01:
                continue
            x0,y0 = np.maximum(0,np.floor(uv[tri].min(0)).astype(int)-1)
            x1,y1 = np.minimum(image.size,np.ceil(uv[tri].max(0)).astype(int)+1)
            yy,xx = np.ogrid[y0:y1,x0:x1]
            du,dv = xx+.5-a[0],yy+.5-a[1]
            s,t = (du*w[1]-dv*w[0])/det, (dv*v[0]-du*v[1])/det
            mask = (s>=-.01)&(t>=-.01)&(s+t<=1.01)
            if not mask.any():
                continue
            p,q,r = xyz[tri]
            x,y,z = (p+s[mask,None]*(q-p)+t[mask,None]*(r-p)).T
            X = abs(x)
            line = y - (.826+.61*X-.027*np.clip(-z/.10,0,1))
            edge = line-.007*np.sin(176*X)
            mesh = (abs(np.cos(270*x)+np.cos(247*y))>1.22)&(edge<.049)
            lace = (abs(edge)<.005) | (abs(line-.039)<.0028) | mesh
            bow = (X<.036)&(abs(y-.94)<.004+.41*X)&(z>.02)
            grain = .85 + .12*np.cos(x*62) - .10*np.cos(y*88)
            color = np.where((bow|lace)[:,None],trim,satin)*grain[:,None]
            rgba[y0:y1,x0:x1,:3][mask] = np.clip(color,0,255).astype('u1')
            touched[y0:y1,x0:x1] |= mask
    if not touched.any():
        raise ValueError(f'No brief surface found for {code}')
    save_panels(g, buf, bo, key, desc, Image.fromarray(rgba), touched)


def save_panels(g, buf, bo, key, desc, image, touched):
    # Restore every untouched ASTC block rather than recompressing unrelated
    # costume art (including the evening bodice) a second time.
    start = desc['mip_offs'][0]
    saved = bytes(buf[start:start+desc['img_sz']])
    if desc['fmt'] >> 8 == 0x20:
        from wardrobe import inject_bc7
        inject_bc7(g, buf, desc, image)
        bw, bh = 4, 4
    else:
        g.bntx_inject_img(buf,bo,key,image,quality='-fast')
        bw,bh = g.ASTC_BLOCKS[desc['fmt']>>8]
    weights = Image.fromarray(touched.astype('u1')*255)
    for j,off in enumerate(desc['mip_offs']):
        w,h = max(1,image.width>>j),max(1,image.height>>j)
        block = weights.resize(((w+bw-1)//bw,(h+bh-1)//bh),Image.Resampling.BOX)
        flags = np.repeat(np.asarray(block)>0,16).astype('u1')
        layout = g.mip_block_height_log2(h,bh,desc['bh_log2'])
        keep = np.frombuffer(g.swizzle_sw2(flags.tobytes(),w,h,bw,bh,layout),'u1')==0
        prev = np.frombuffer(saved,'u1',len(keep),off-start)
        np.copyto(np.frombuffer(buf,'u1',len(keep),off),prev,where=keep)


def fit(g, buf, code, bones, palette, shapes):
    panels = []
    for sh in shapes:
        name,vb = sh['name'],sh['vb']
        available = set(struct.unpack_from(f"<{sh['bone_cnt']}H",buf,sh['bone_ptr']))
        mapping = _palette(bones,palette,available)
        for level,ld in enumerate(sh['lods']):
            if ld['prim'] != 3 or not ld['idx_cnt']:
                continue
            p,_,uv,faces,ib,w = g.read_lod_geom(buf,sh,level)
            dominant = ib[np.arange(len(p)),w.argmax(1)]
            groups = {'skirt':[], 'leg':[], 'brief':[], 'satin':[], 'remove':[]}
            for island in g.find_islands(faces,len(p)):
                vs = np.unique(faces[island])
                joints = {bones[palette[k]] for k in np.unique(dominant[vs]) if k<len(palette)}
                pts = p[vs]
                if '_Body' not in name and light_outerwear.remove(code,name,pts,joints):
                    kind = 'remove'
                else:
                    kind = classify(code,name,pts,joints)
                if kind:
                    groups[kind].extend(island)
            if groups['remove']:
                dt = (np.uint8,np.uint16,np.uint32)[ld['idx_fmt']]
                tris = np.frombuffer(buf,dt,ld['idx_cnt'],ld['idx_off']).reshape(-1,3)
                tris[groups['remove']] = 0
            stride = vb['stride']
            start = vb['file_off']+ld['first_v']*stride
            pos = np.ndarray(p.shape,'<f4',buf,start+vb['attrs']['_p0'][1],strides=(stride,4))
            for kind in ('skirt','leg','brief'):
                if not groups[kind]:
                    continue
                v = np.unique(faces[groups[kind]])
                q = p[v]
                if kind=='skirt':
                    skirt(q,code)
                    fmt,offset,_ = vb['attrs']['_i0']
                    count = {2:1,9:2,11:4}[fmt>>8]
                    idx = np.ndarray((len(p),count),'u1',buf,start+offset,strides=(stride,1))
                    idx[v] = mapping[idx[v]]
                else:
                    raise_opening(q,code)
                pos[v] = q
                p[v] = q
            if level==0 and 'Shadow' not in name:
                paint = groups['brief']+groups['satin']
                if paint:
                    panels.append((p,uv,faces[paint]))
    _paint(g,buf,code,panels)
