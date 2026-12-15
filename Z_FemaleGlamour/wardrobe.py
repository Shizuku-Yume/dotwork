"""Tailor dedicated CD outfits in bind space. Never edit a shared class body."""
from compression import zstd
from functools import cache
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
from PIL import Image

import daywear
import formalwear
import nocturne
import short_cuts
import stockings

CODES = set(daywear.CODES) | set(formalwear.CODES)
# Lowest original panel, new hem, radial contraction of the train.
HEMS = {
    '010': (.01,.816,.31), '022': (.54,.777,.02), '022x': (.54,.777,.02),
    '022e': (.54,.777,.02), '022y': (.08,.682,.23), '023': (.35,.827,.22),
    '023q': (.35,.827,.22), '023y': (.14,.59,.20), '025y': (.16,.788,.09),
    '027': (.71,.79,0), '031': (.10,.765,-.31), '031y': (.02,.72,-.38),
    '033y': (.14,.835,.14), '034': (.16,.745,.06), '037': (.03,.732,.24),
    '044y': (.23,.69,.13), '048y': (.24,.806,.14), '049': (.24,.815,.15),
    '049y': (.33,.837,.13), '050': (.26,.804,.18), '050y': (.01,.796,.28),
    '052': (.25,.82,.08), '052y': (.02,.810,.22), '090y': (.36,.735,.14),
    '091': (.10,.778,.21), '091y': (.04,.804,.23), '093y': (.43,.831,.06),
    '097': (.64,.78,0), '099': (.70,.778,0), '113': (.04,.80,.31),
    '114': (.62,.766,0), '145': (.21,.815,.13),
}

# Side rise, diagonal bias and waist pivot. Paired pleats and their shadows
# use exactly the same continuous curve at every viewing distance.
SCALLOPS = {
    '010': (.064, .014,1.08), '048y': (.064,-.028,.99), '025y': (.064,.018,1.055),
    '049': (.064,-.032,.99), '050': (.020,.02015,1.015), '050y': (.064,-.029,.99),
    '052y': (.064,-.016,1.1), '091': (.064,-.014,.99), '091y': (.05,.027,.99),
    '113': (.05,.024,.99), '145': (.064,-.042,1.035), '052': (.064,-.019,.99),
    '093y': (.064,.020,.99), '049y': (.064,.012,1.035), '023': (.04,-.035,.99),
    '023q': (.064,-.035,1.08), '033y': (.064,.026,.99),
}


def full_length(g, mapping, covers, masks):
    """Replace incomplete calves under long gowns with one skinned waist-to-foot piece."""
    donor = zstd.decompress((g.OUT_ROMFS/'Character/CD/031y/CD_031y.bfres.zst').read_bytes())
    bones, pal, shapes = g.parse_bfres_all_lods(donor)
    hip = mapping['Jnt_C_Hip']
    palette = np.full(256, hip, 'i')
    for i,b in enumerate(pal):
        palette[i] = mapping.get(bones[b], hip)
    body = next(s for s in shapes if '_Body__' in s['name'])
    dress = next(s for s in shapes if '_Dress__' in s['name'])
    p,n,_,tri,ib,w = g.read_lod_geom(donor,dress)
    # The two original satin panels close the seam between the thigh islands.
    # They have their own UV patch above the stocking atlas, away from the foot.
    panels = []
    for group in g.find_islands(tri,len(p)):
        v = np.unique(tri[group])
        q = p[v]
        if .81 < q[:,1].min() < .83 and .96 < q[:,1].max() < .98 and np.ptp(q[:,0]) > .26:
            panels.extend(group)
    if not panels:
        raise ValueError('Missing CD_031y waist panels')
    v,faces = np.unique(tri[panels].ravel(),return_inverse=True)
    uv = np.column_stack((.5+p[v,0]*2.6, 1.01-p[v,1]))
    waist = p[v],n[v],uv,faces.reshape(-1,3),palette[ib[v]].astype('u1'),w[v]

    @cache
    def geometry(top,bottom):
        result = []
        for j in range(4):
            leg = stockings.clipped(g,donor,body,palette,j,None,top,bottom)
            result.append(tuple(np.vstack((a,b+len(leg[0]) if i==3 else b))
                                for i,(a,b) in enumerate(zip(leg,waist))))
        return result

    @cache
    def atlas(top):
        # All boot heights use the same UVs above the knee. Project from the
        # highest detail donor once, including the two separate waist islands.
        pos,_,uv,faces,_,_ = geometry(top,0)[0]
        positions = np.zeros((1024,1024,3),'f')
        _project(pos,uv,faces[pos[faces,1].max(1)>.49],(1024,1024),positions)
        return positions

    def build(code):
        models,top,pattern,base,trim = stockings.STYLES[code]
        bottom = max(0,min(covers['CD_'+m] for m in models.split())-.015)
        mask = masks[g.hosiery.NAMES[pattern]]
        silk,thread = (np.frombuffer(bytes.fromhex(x),'u1') for x in (base,trim))
        rgb = np.where(mask[:,:,None]>127,silk,thread)
        nocturne.stockings(models.split()[0],atlas(top),rgb)
        return geometry(top,bottom),Image.fromarray(rgb).convert('RGBA')
    return build


def inject_bc7(g, buf, desc, image):
    # The 107 outfit is BC7 rather than ASTC. Use the same isolated codec as
    # portraits.py, so the main generator doesn't require its Python ABI.
    python = Path(os.environ.get('FEFW_PORTRAIT_PYTHON', str(Path(__file__).parent / '.portraits/bin/python')))
    packed = subprocess.run([python, str(Path(__file__).with_name('bc7_mips.py')), str(desc['w']),
                             str(desc['h']), str(desc['mips'])], input=image.tobytes(),
                            stdout=subprocess.PIPE,check=True).stdout
    cursor = 0
    for i,off in enumerate(desc['mip_offs']):
        w,h = max(1,image.width>>i),max(1,image.height>>i)
        size = ((w+3)//4)*((h+3)//4)*16
        layout = g.mip_block_height_log2(h,4,desc['bh_log2'])
        swz = g.swizzle_sw2(memoryview(packed)[cursor:cursor+size],w,h,4,4,layout)
        end = desc['mip_offs'][i+1] if i+1<desc['mips'] else desc['mip_offs'][0]+desc['img_sz']
        if len(swz)>end-off:
            raise ValueError('BC7 mip exceeds allocation')
        buf[off:off+len(swz)] = swz
        cursor += size


def _project(xyz, uv, faces, size, atlas):
    """Rasterize position, not color: mirrored UVs must be shaded only once."""
    xy = uv*np.array(size,'f')-.5
    t = xy[faces]
    origin = t[:,0]
    b,c = t[:,1]-origin,t[:,2]-origin
    det = b[:,0]*c[:,1]-b[:,1]*c[:,0]
    lo = np.maximum(0,np.ceil(t.min(1)).astype('i'))
    hi = np.minimum(size,np.floor(t.max(1)).astype('i')+1)
    width,height = np.maximum(0,hi-lo).T
    areas = width*height
    areas[abs(det)<.01] = 0
    offsets = np.cumsum(areas)
    # Bound temporary storage even on the 2048-square gowns.
    start = 0
    while start<len(faces):
        base = int(offsets[start-1]) if start else 0
        end = max(start+1,np.searchsorted(offsets,base+300000,side='right'))
        tri = np.repeat(np.arange(start,end,dtype='i'),areas[start:end])
        start = end
        if not len(tri):
            continue
        flat = np.arange(len(tri)) + base + areas[tri]-offsets[tri]
        y,x = np.divmod(flat,width[tri])
        x += lo[tri,0]; y += lo[tri,1]
        dx,dy = x.astype('f')-origin[tri,0],y.astype('f')-origin[tri,1]
        s = (dx*c[tri,1]-dy*c[tri,0])/det[tri]
        t = (dy*b[tri,0]-dx*b[tri,1])/det[tri]
        inside = (s>=0)&(t>=0)&(s+t<=1)
        a,b1,c1 = faces[tri[inside]].T
        pa = xyz[a]
        atlas[y[inside],x[inside]] = pa+s[inside,None]*(xyz[b1]-pa)+t[inside,None]*(xyz[c1]-pa)


def _paint(g,buf,code,shapes):
    key = f'CD_{code}_BC'
    bo = buf.index(b'BNTX')
    desc = g.bntx_find_brtis(buf,bo)[key]
    image = g.bntx_decode_img(buf,key,bo)
    atlas = np.zeros((image.height,image.width,3),'f')
    for sh in shapes:
        if 'Shadow' in sh['name'] or not sh['name'].endswith('__Mat_Dress'):
            continue
        p,_,u,f,_,_ = g.read_lod_geom(buf,sh)
        f = f[(f[:,0]!=f[:,1]) & (p[f,1].max(1)>.21)]
        if len(f):
            _project(p,u,f,image.size,atlas)
    touched = (atlas[:,:,1]>.21)&(atlas[:,:,1]<1.43)&(abs(atlas[:,:,0])<.56)
    if code in short_cuts.CUTS:
        # Preserve the existing skirt, ribbons and separate brief texture.
        touched &= (atlas[:,:,1]>.992)&(atlas[:,:,1]<1.355)&(abs(atlas[:,:,0])<.175)
    if not touched.any():
        raise ValueError(f'No dress surface: {code}')
    rgba = np.array(image)
    shader = daywear if code in daywear.CODES else formalwear
    rows = image.height if shader is daywear else 128
    for start in range(0,image.height,rows):
        sl = slice(start,start+rows)
        use = touched[sl]
        if use.any():
            rgb = rgba[sl,:,:3]
            xyz = atlas[sl][use]
            colors = rgb[use]
            if code not in short_cuts.CUTS:
                colors = shader.shade(code,xyz,colors)
            if code in nocturne.SETS:
                upper = (xyz[:,1]>.992)&(xyz[:,1]<1.355)&(abs(xyz[:,0])<.175)
                if upper.any():
                    colors[upper] = nocturne.bodice(code,xyz[upper],colors[upper])
            rgb[use] = colors
    short_cuts.save_panels(g,buf,bo,key,desc,Image.fromarray(rgba),touched)


def _island(code, full, name, q, joints):
    lo,hi = q.min(0),q.max(0)
    if not joints:
        return None
    if 'Body' in name or 'Gradation' in name:
        return 'remove' if full and hi[1]<.96 and lo[1]<.8 else None
    parts = {s[6:] for s in joints}
    cloth = {s.split('__')[1].split('_')[0] for s in parts if '__' in s}
    # Detached pieces previously held by the mantle or the long train.
    if code=='052y' and parts=={'Spine2'} and hi[2]<-.15:
        return 'remove'
    if code in ('050','050y') and cloth.intersection(('Ql','Qr')):
        return 'remove'
    if code in ('023','023q') and 'We' in cloth:
        return 'remove'
    if code=='049y' and parts=={'Hip'} and (lo[0]>.143 or hi[0]<-.143):
        return 'remove'
    if code=='091' and ('Cp' in cloth or 'Nc' in cloth or
                        (parts <= {'Arm1Twist','Spine2'} and lo[1]>1.12 and lo[2]>.05 and hi[0]-lo[0]>.085)):
        return 'remove'
    if code=='010' and ('Mt' in cloth or parts=={'CapeBack0'}):
        return 'remove'
    if code=='039y' and 'Mt' in cloth:
        return 'remove'
    if code=='052' and cloth.intersection(('Ma','Ml','Mr')):
        return 'remove'
    if code in ('048y','090y') and 'PartsB' in name:
        return 'remove'  # freestanding side frames, including ShadowModel_PartsB
    if code=='025y' and cloth.intersection(('Ws','Xs','Ys','Zs')):
        return 'remove'
    if code=='031y' and parts <= {'Hip','Leg1','Leg1Twist','Leg2','Knee'} and lo[1]<.2:
        return 'remove'  # long cord formerly sewn into the train
    if code in ('031','044y') and parts <= {'Leg1','Leg1Twist'} and .60<lo[1]<.8 and hi[1]<.86:
        return 'remove'
    if code in ('039y','098','034','037y','092','099','025y','093y','050y','113'):
        if parts <= {'Arm1Twist','Clavicle','ShoulderArmor'} and lo[1]>1.245 and hi[1]>1.32:
            return 'remove'
    if code=='114' and ('PartsA' in name or 'Mt' in cloth):
        return 'remove'
    if code=='145' and 'Ma' in cloth:
        return 'remove'
    if code=='033y' and 'Ma' in cloth:
        return 'remove'
    if code=='052y' and cloth.intersection(('Ml','Mr')):
        return 'remove'
    if code=='025y' and 'Mt' in cloth:
        return 'remove'
    if lo[1]>.94 or any(k.startswith(('Hand','Finger','Arm','Elbow')) for k in parts):
        return None
    if code=='023y' and 'St' in cloth:
        return None  # sleeve beads, not the apron
    if code=='031y' and 'Cl' in cloth:
        return 'train'
    panel = any(k.startswith(('Skirt','Apron')) for k in parts) or bool(cloth & {
        'Sk','Ap','Af','Ab','Us','Me','Bs','Sb','Sc','As','Cl','St','Ql','Qr','Lr','Ll','Rl','Rr'})
    if full and not panel and (hi[1]<.70 or (lo[1]<.80 and any(k.startswith(('Leg','Knee','Toe','Foot')) for k in parts))):
        return 'remove'
    if code not in HEMS or 'PartsB' in name or 'Mant' in name:
        return None
    if panel or (full and lo[1]<.81 and parts <= {'Hip','Spine1','Spine2'}):
        return 'hem'
    return None


def _hem(q,code,train=False):
    low,new,taper = HEMS[code]
    x,y,z = q.T
    # These pleats wrap above the belt at medium and far distances.
    side,bias,pivot = SCALLOPS.get(code,(0,0,{'037':1.065,'090y':1.05}.get(code,.99)))
    t = np.maximum(0,(pivot-y)/(pivot-low))
    # Fold in the long train and keep a little extra fabric at the back.
    # Fitted ankle skirts need extra clearance at thigh height. The separate
    # rear train is already wide, so fold that layer in instead.
    if train:
        scale = 1-.14*t
    elif taper<0:
        scale = 1-taper*np.minimum(1,2.1*t)
    else:
        scale = 1-taper*t
    x *= scale
    z *= scale
    if side:
        arc = .055*z + side*np.minimum(abs(x)/.215,1)**2 + bias*np.clip(x/.18,-1,1)
    else:
        arc = .064*z
    y += t*(new-low+arc)


def _tailor(g,buf,code,bones,palette,shapes):
    full = stockings.BY_MODEL.get('CD_'+code) in stockings.FULL
    for sh in shapes:
        name,vb = sh['name'],sh['vb']
        used = set(struct.unpack_from(f"<{sh['bone_cnt']}H",buf,sh['bone_ptr']))
        remap = short_cuts._palette(bones,palette,used)
        index = {bones[b]:i for i,b in enumerate(palette) if b in used}
        for k,i in index.items():
            if '__' in k and k[-1].isdigit() and k[-1]!='0':
                remap[i] = index.get(k[:-1]+'0',remap[i])
        for j,ld in enumerate(sh['lods']):
            p,_,_,f,ib,w = g.read_lod_geom(buf,sh,j)
            dom = ib[np.arange(len(p)),w.argmax(1)]
            hem,train,remove = [],[],[]
            for island in g.find_islands(f,len(p)):
                vs = np.unique(f[island])
                if len(vs)<3:
                    continue
                joints = {bones[palette[k]] for k in np.unique(dom[vs]) if k<len(palette)}
                group = _island(code,full,name,p[vs],joints)
                if group=='remove':
                    remove.extend(island)
                elif group=='hem':
                    hem.extend(island)
                elif group=='train':
                    train.extend(island)
            if remove:
                dtype = (np.uint8,np.uint16,np.uint32)[ld['idx_fmt']]
                tris = np.frombuffer(buf,dtype,ld['idx_cnt'],ld['idx_off']).reshape(-1,3)
                tris[remove] = 0
            if not hem and not train:
                continue
            stride = vb['stride']
            start = vb['file_off']+ld['first_v']*stride
            pos = np.ndarray(p.shape,'<f4',buf,start+vb['attrs']['_p0'][1],strides=(stride,4))
            fmt,offset,_ = vb['attrs']['_i0']
            idx = np.ndarray((len(p),{2:1,9:2,11:4}[fmt>>8]),'u1',buf,start+offset,strides=(stride,1))
            for group in (hem,train):
                if group:
                    v = np.unique(f[group])
                    q = p[v]
                    _hem(q,code,group is train)
                    pos[v] = q
                    idx[v] = remap[idx[v]]


def fit(g,buf,code,bones,palette,shapes):
    if code in formalwear.CODES:
        _tailor(g,buf,code,bones,palette,shapes)
    _paint(g,buf,code,shapes)
