"""Repack a continuous skinned surface into the original CD draw calls."""
from __future__ import annotations

from compression import zstd
from functools import cache
import os
import sys
from pathlib import Path
import struct
import subprocess

import numpy as np
from PIL import Image

import couture_materials as cm
import hosiery
import couture_shoes
import daywear
import native_fit
import pattern_cut
import prosthesis
import surface_colors
import underlayers
import fitted
import figure
import tailoring

CODES = cm.ADULT_CODES | cm.YOUTH_CODES
# Retain the original early-chapter outfits, separate from their later cuts.
NATIVE = frozenset(hosiery.DAY_SOCKS)
CONTINUOUS = CODES - NATIVE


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


@cache
def _source(g):
    raw = zstd.decompress((g.BASE_ROMFS/'Character/CD/007/CD_007.bfres.zst').read_bytes())
    bones, palette, shapes = g.parse_bfres_all_lods(raw)
    body = next(s for s in shapes if s['name'].endswith('__Mat_Body'))
    vb = body['vb']
    levels = []
    for j, lod in enumerate(body['lods']):
        p, n, uv, f, ib, w = g.read_lod_geom(raw, body, j)
        # The source has two coincident folds: separate the two vertex fans
        # at the centre dart; re-triangulate the sole side of each pinched
        # toe quad. Preserve the UV seams and all silhouette edges.
        if j == 0:
            p[[1182,1191],0] += .00025
            p[[1184,5041],0] -= .00025
        if j == 4:
            for a,b,x,y in ((457,446,455,458),(497,498,495,499)):
                pair = (f==a).any(1) & (f==b).any(1)
                f[pair] = ((x,a,y),(y,b,x))
        start = vb['file_off'] + lod['first_v']*vb['stride']
        tangent, sign = g.unpack_snorm10(np.ndarray(len(p), '<u4', raw,
            start+vb['attrs']['_t0'][1], strides=(vb['stride'],)))
        # Same UV seam, same position and weight, even after skinning. Do not
        # weld the UVs themselves: hands, arms, chest and legs have own charts.
        _, first, group = np.unique(np.rint(p*10000).astype('i'), axis=0,
                                    return_index=True, return_inverse=True)
        ref = first[group]
        p, ib, w = p[ref], ib[ref], w[ref]
        ib[w == 0] = 0
        levels.append((p, n, uv, f, ib, w, tangent, sign))
    names = {int(slot): bones[palette[slot]] for level in levels
             for slot in np.unique(level[4][level[5]>0])}
    return raw, names, levels


@cache
def _detailed(g):
    # Subdivide the same anatomical landmarks once for all costume cuts.
    return [pattern_cut.contours(level,j) for j,level in enumerate(_source(g)[2])]


@cache
def _atlas(g):
    # Build a single sample map, including gutters for mip filtering. Map
    # limbs by the actual donor UV charts, not by height in a T-pose.
    p, n, uv, f, *_ = _source(g)[2][0]
    arms = np.zeros(len(p), 'f')
    for island in g.find_islands(f, len(p)):
        v = np.unique(f[island])
        if np.abs(p[v, 0]).min() > .12 and p[v, 1].min() > .8:
            arms[v] = 1
    size = 2048
    atlas = np.zeros((size, size, 7), 'f')
    _project(np.column_stack((p,n,arms)), uv, f, (size,size), atlas)
    used = np.any(atlas[:,:,3:6] != 0, axis=2)
    indices = np.flatnonzero(used)
    samples = atlas.reshape(-1,7)[indices]
    del atlas
    # Dilation indices are independent of the outfit, including at corners.
    gutter = []
    for _ in range(12):
        spread = used.copy()
        for axis in (0,1):
            for delta in (-1,1):
                edge = np.roll(used,delta,axis=axis) & ~spread
                if axis:
                    edge[:,0 if delta>0 else -1] = False
                else:
                    edge[0 if delta>0 else -1] = False
                spread |= edge
                dst = np.flatnonzero(edge)
                gutter.append((dst, dst - delta*(1 if axis else size)))
        used = spread
    return indices, samples, gutter


def _maps(g, code, base_layer=None):
    indices, samples, gutter = _atlas(g)
    rgb = np.empty((2048*2048, 3), 'u1')
    height = np.zeros(2048*2048,'f')
    rgb[:] = cm.LIGHTSKIN_RGB[code]
    for i in range(0,len(indices),131072):
        part = samples[i:i+131072]
        xyz, normal = part[:,:3], part[:,3:6]
        take = indices[i:i+len(part)]
        if base_layer is not None:
            rgb[take], height[take] = base_layer.shade(code, xyz, normal, part[:,6] > .5)
            continue
        active = (part[:,6]<.5) & (xyz[:,1]<1.345)
        dst = take[active]
        h = np.empty(len(dst),'f')
        rgb[dst] = surface_colors.shade(code,xyz[active],normal[active],relief=h)
        height[dst] = h
        if code in tailoring.GLOVES or code in tailoring.SLEEVES:
            hand = (part[:,6]>.5) & (np.abs(xyz[:,0])>.17)
            rgb[take[hand]],height[take[hand]] = tailoring.arm_fabric(code,xyz[hand])
    if base_layer is None:
        yield 'Lace', fitted.separate(code,indices,samples,gutter,rgb,height)
    for dst,src in gutter:
        rgb[dst] = rgb[src]
        height[dst] = height[src]
    yield 'BC', Image.fromarray(rgb.reshape(2048,2048,3)).convert('RGBA')
    del rgb
    height = height.reshape(2048,2048)
    # Stock NM stores signed -dH/du as grey RGB and +dH/dv in alpha.
    # Filter the thread profile before differentiation so an 8x8 ASTC block
    # sees both sides of a welt instead of a single noisy texel.
    soft = (height*4 + np.roll(height,1,0) + np.roll(height,-1,0)
            + np.roll(height,1,1) + np.roll(height,-1,1))*.125
    packed = np.empty((2048,2048,4),'u1')
    for axis,scale in ((1,-90.),(0,90.)):
        slope = np.gradient(soft,axis=axis)
        channel = np.rint(128+np.clip(slope*scale,-55,55)).astype('u1')
        if axis==1:
            packed[:,:,:3] = channel[:,:,None]
        else:
            packed[:,:,3] = channel
    yield 'NM', Image.fromarray(packed)
    # Keep the cloth non-metallic, confining specular response to the
    # raised stitching. Blue and alpha retain the original opacity mask.
    mask = np.empty_like(packed)
    mask[:,:,0] = 0
    mask[:,:,1] = np.rint(np.clip(soft*74,0,118))
    mask[:,:,2:] = 255
    yield 'MU', Image.fromarray(mask)


def _palette(g, buf, bones, palette, shadow):
    raw, names, _ = _source(g)
    model = struct.unpack_from('<Q',buf,0x28)[0]
    skel = struct.unpack_from('<Q',buf,model+0x18)[0]
    barr, table, inv = struct.unpack_from('<3Q',buf,skel+0x10)
    smooth = struct.unpack_from('<H',buf,skel+0x3a)[0]
    slots = {bones[b]:i for i,b in enumerate(palette[:smooth])}
    # Some stock outfits never draw a thigh/knee, so their skeleton has
    # these joints but no matrix slots. Reuse only retired cloth matrices.
    free = (i for i,bone in enumerate(palette[:smooth]) if '_Cloth' in bones[bone])
    remap = np.zeros(256, 'u1')
    inverses = {}
    retired = set()
    for src,name in names.items():
        if name not in slots:
            dst = next(free)
            bone = bones.index(name)
            matrix = g.get_bone_inv_bind(raw,name)
            struct.pack_into('<h',buf,barr+96*palette[dst]+0x2c,-1)
            struct.pack_into('<h',buf,barr+96*bone+0x2c,dst)
            struct.pack_into('<H',buf,table+2*dst,bone)
            buf[inv+48*dst:inv+48*(dst+1)] = matrix[:3].tobytes()
            palette[dst] = bone
            slots[name] = dst
            retired.add(dst)
        dst = slots[name]
        remap[src] = dst
        inverses[dst] = np.frombuffer(buf,'<f4',12,inv+48*dst).reshape(3,4)
    # The shadow had the entire rig. Share that sorted, relocated ID list
    # between the two visible draws, whose old lists often omit whole limbs.
    ids = sorted(palette[k] for k in inverses)
    if len(ids)>shadow['bone_cnt']:
        raise ValueError('Skeleton exceeds the shadow palette allocation')
    struct.pack_into(f'<{len(ids)}H',buf,shadow['bone_ptr'],*ids)
    # Some bodies (notably 037) tilt the neck and translate the head.
    # Preserve the host rig shared with the face, and move the donor seam
    # into its bind pose instead of changing the animation matrices.
    corrections = {}
    for name in ('Jnt_C_Neck','Jnt_C_Head'):
        slot = slots[name]
        source = g.get_bone_inv_bind(raw,name)
        target = inverses[slot]
        if not np.array_equal(source[:3],target):
            corrections[slot] = np.linalg.solve(target[:,:3],source[:3]-target)
    src_by_name = {name:src for src,name in names.items()}
    return remap, inverses, corrections, src_by_name, retired


def _fits(ld, faces):
    return faces.size<=ld['idx_cnt'] and len(np.unique(faces))<=ld['end_v']-ld['first_v']


def _frame(v, handed):
    x,y,z = (np.rint(np.clip(v,-1,1)*511).astype('i').astype('u4') & 1023).T
    return (handed<<30) | (z<<20) | (y<<10) | x


def _fit_shaft(p, shoe):
    # A cut height is not a cuff height: the calf can be wider than the
    # shaft well above the last triangle hidden by a shared riding boot.
    cuff = couture_shoes.cuff_height(shoe)
    y = p[:,1]
    take = (y>.096) & (y<cuff+.092)
    x,y,z = p[take].T
    cx,cz,rx,rz = couture_shoes.shaft_profile(shoe,y)
    dx,dz = abs(x)-cx,z-cz
    # Keep clear of the lining even on the coarsest polygonal section.
    # Include the 2.6 mm return, interpolation between calf stations and
    # the chord of each faceted boot section, not just the outer ellipse.
    radius = np.hypot(dx/(rx-.007),dz/(rz-.007))
    ease = cm._step(y-.119,.046)*cm._step(cuff+.056-y,.072)
    scale = 1 - ease*(1-1/np.maximum(1.,radius))
    p[take,0] = np.copysign(cx+dx*scale,x)
    # The forefoot moves back up the sloped footbed during the ankle tuck.
    # Raise nearby sole vertices together, rather than flattening them onto
    # the floor (which would create coincident seams on the outsole).
    foot = p[:,1] < .080
    z = p[foot,2]
    lift = .009*cm._step(.065-z,.032)*cm._step(z+.016,.046)
    p[foot,1] += lift*cm._step(.049-p[foot,1],.055)
    p[take,2] = cz+dz*scale


def _pack(g, buf, shape, li, level, faces, remap, inv, shoe, colors=None, *, corrections=None):
    ld, vb = shape['lods'][li],shape['vb']
    v, idx = np.unique(faces.ravel(), return_inverse=True)
    p,n,uv,ib,w,t,sign = (level[j][v] for j in (0,1,2,4,5,6,7))
    ib = remap[ib]
    if not np.allclose(w.sum(1),1.,atol=1e-5):
        raise ValueError(f"{shape['name']} LOD{li}: unnormalised weights")
    if corrections:
        # Evaluate every influence from the original vertex, including
        # shadow vertices before reducing them to the two strongest bones.
        for slot, delta in corrections.items():
            rows, cols = np.nonzero(ib==slot)
            rot = delta[:,:3].T
            weight = w[rows,cols,None]
            p[rows] += weight*(level[0][v[rows]]@rot + delta[:,3])
            n[rows] += weight*(level[1][v[rows]]@rot)
            t[rows] += weight*(level[6][v[rows]]@rot)
    if vb['skin']==2:
        ib, w = ib[:,:2],w[:,:2]
        w /= w.sum(1,keepdims=True)
    # The donor is flat-footed. Fit the foot inside the common closed last
    # before applying the same arch transform as the shoes. No deleted toes.
    x,y,z = p.T
    foot = np.clip((.13-y)/.066,0,1)
    heel = np.clip((.065-z)/.110,0,1)
    x += (np.copysign(.085,x)-x)*foot*.33
    y += (.010+.045*heel-.33*y)*foot
    z -= .40*np.maximum(z-.088,0)*foot
    if shoe in couture_shoes.BOOT_CODES:
        tuck = .26*np.clip((couture_shoes.cover_height(shoe)+.035-y)/.05,0,1)
        x += (np.copysign(.091,x)-x)*tuck
        z += (-.023-z)*tuck
        _fit_shaft(p,shoe)
    couture_shoes.raise_arch(p,n,t)
    stride = vb['stride']
    start = vb['file_off']+ld['first_v']*stride
    def store(attr, dtype, count, values):
        offset = start+vb['attrs'][attr][1]
        out = np.ndarray((len(v),count),dtype,buf,offset,strides=(stride,np.dtype(dtype).itemsize))
        out[:] = values
    store('_p0','<f4',3,p)
    store('_n0','<u4',1,_frame(n,0)[:,None])
    store('_t0','<u4',1,_frame(t,sign.astype('u4'))[:,None])
    store('_i0','u1',ib.shape[1],ib)
    store('_w0','<f4',w.shape[1],w)
    store('_u0','<f2',2,uv)
    store('_c0','u1',4,(128,13,0,255) if colors is None else colors[v].view('u1').reshape(-1,4))
    dt = ('u1','<u2','<u4')[ld['idx_fmt']]
    np.frombuffer(buf,dt,idx.size,ld['idx_off'])[:] = idx
    ctr,ext,rad = g.compute_smooth_bounds(p,idx,ib,w,inv)
    start_box = sum(row['sub_cnt']+1 for row in shape['lods'][:li])
    for j in range(ld['sub_cnt']+1):
        struct.pack_into('<6f',buf,shape['box_ptr']+24*(start_box+j),*ctr,*ext)
    struct.pack_into('<f',buf,shape['rad_ptr']+4*li,rad)


def fit(g,buf,code,bones,palette,shapes,shoe, *, base_layer=None):
    bo = buf.index(b'BNTX')
    key = f'CD_{code}_BC'
    if code in NATIVE and (base_layer is None or code in daywear.CODES):
        native_fit.fit(g,sys.modules[__name__],buf,code,bones,palette,shapes,shoe)
        daywear.sculpt(g,sys.modules[__name__],buf,code,bones,palette,shapes)
        # Dye the intact garment, preserving its folds and material detail.
        image = g.bntx_decode_img(buf,key,bo)
        pixels = np.array(image)
        rgb = pixels[:,:,:3]
        atlas = np.zeros((image.height,image.width,3),'f')
        for sh in shapes:
            if sh['name'].endswith('__Mat_Dress') and 'Shadow' not in sh['name']:
                p,_,uv,f,_,_ = g.read_lod_geom(buf,sh)
                _project(p,uv,f,image.size,atlas)
        live = atlas[:,:,1]>0
        # The ceremonial editions retain the original sleeves and panels;
        # their dedicated opaque patterns use these native UVs, not CD_007.
        dye = daywear.shade if code in daywear.CODES else cm.shade_adult
        rgb[live] = dye(code,atlas[live],rgb[live])
        g.bntx_inject_img(buf,bo,key,Image.fromarray(pixels),quality='-fast')
        return
    skin = next(s for s in shapes if s['name'].endswith('_Body__Mat_Body'))
    dress = next(s for s in shapes if s['name'].endswith('_Dress__Mat_Dress'))
    shadow = next(s for s in shapes if s['name'].startswith('ShadowModel__'))
    # V10 keeps a model's canon prosthesis; the V9 default still retires it.
    props = prosthesis.props(shapes) if base_layer is not None else []
    retired_names = {s['name'] for s in props}
    remap, inv, corrections, src_by_name, retired = _palette(g,buf,bones,palette,shadow)
    for prop in props:
        held = prosthesis.slots_used(g, buf, prop)
        if held & retired:
            raise ValueError(
                f"{prop['name']}: live matrix slots {sorted(held & retired)} reclaimed")
    for sh in shapes:
        if sh['name'] in retired_names:
            continue
        for ld in sh['lods']:
            np.frombuffer(buf,('u1','<u2','<u4')[ld['idx_fmt']],ld['idx_cnt'],ld['idx_off']).fill(0)
    for sh in (skin,dress,shadow):
        struct.pack_into('<Q',buf,sh['fshp_off']+0x20,shadow['bone_ptr'])
        struct.pack_into('<H',buf,sh['fshp_off']+0x58,len(inv))
    levels = _detailed(g)
    # The donor's right arm must not double a prosthesis or the canon stump.
    if code == '022' or any(prosthesis.replaces_right_arm(s) for s in props):
        levels = prosthesis.amputate(levels)
    if base_layer is None:
        panels = [tailoring.cut(code, level) for level in levels]
    else:
        panels = [pattern_cut.cut(code, level, draft=base_layer.draft) for level in levels]
    pattern_cut.refine_limbs(skin,dress,panels)
    pattern_cut.layout(buf,skin,dress,panels)
    for j,(level,body,cloth) in enumerate(panels):
        if base_layer is None:
            underlayers.shape_lower(code,level,cloth)
        figure.sculpt(code,level)
        tailoring.fit(code,level[0])
        _pack(g,buf,skin,j,level,body,remap,inv,shoe,corrections=corrections)
        _pack(g,buf,dress,j,level,cloth,remap,inv,shoe,corrections=corrections)
    if props:
        silhouette, faces = prosthesis.shadow_level(
            g, buf, levels, props, shadow['lods'][0], src_by_name, bones, palette,
            tailor=lambda p: tailoring.fit(code, p))
    else:
        level = next(l for l in levels if _fits(shadow['lods'][0],l[3]))
        silhouette = (level[0].copy(), *level[1:])
        tailoring.fit(code,silhouette[0])
        faces = silhouette[3]
    _pack(g,buf,shadow,0,silhouette,faces,remap,inv,shoe,corrections=corrections)
    textures = g.bntx_find_brtis(buf,bo)
    for suffix,image in _maps(g,code,base_layer):
        if suffix == 'Lace':
            fitted.write(g,code,buf,image)
            continue
        name = f'CD_{code}_{suffix}'
        desc = textures[name]
        if desc['fmt'] >> 8 == 0x20:
            inject_bc7(g,buf,desc,image)
        else:
            g.bntx_inject_img(buf,bo,name,image,quality='-medium' if suffix=='BC' else '-fast')
