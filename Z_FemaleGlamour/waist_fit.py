"""Fit independent waist pieces to the donor's cross-sections and skinning."""
from compression import zstd

import numpy as np

import pattern_cut
import skirt_panels as skirt
import tailoring


def tables(g,slots):
    raw = zstd.decompress((g.BASE_ROMFS/'Character/CD/007/CD_007.bfres.zst').read_bytes())
    bones, palette, shapes = g.parse_bfres_all_lods(raw)
    body = next(s for s in shapes if s['name'].endswith('__Mat_Body'))
    heights = np.linspace(.90,1.245,47)
    angles = np.linspace(-np.pi,np.pi,96,endpoint=False)
    mapping = np.array([slots.get(bones[k],-1) for k in palette])
    result = []
    for level in range(5):
        p,_,_,f,i,w = g.read_lod_geom(raw,body,level)
        joint = mapping[i]
        valid = (abs(p[:,0])<.179) & ~((joint<0)&(w>0)).any(1)
        f = f[valid[f].all(1)]
        weights = np.zeros((len(p),max(slots.values())+1),'f')
        np.add.at(weights,(np.arange(len(p))[:,None],joint),w)
        lo,hi = p[f,1].min(1),p[f,1].max(1)
        rings = []
        for y in heights:
            faces = f[(lo<=y)&(hi>=y)]
            segs,skin = skirt._segments(p,faces,weights,y)
            rings.append(skirt._sweep(segs,skin,angles))
        radius,skin,center = map(np.array,zip(*rings))
        # Filter the envelope without sharpening the joins at the hip bones.
        for field in (radius,skin,center):
            field[1:-1] = .25*field[:-2]+.50*field[1:-1]+.25*field[2:]
        result.append(skirt._Tab(heights,angles,radius,skin,*center.T))
    return result


def sampler(code, level, table):
    # Smooth out small decorative teeth. Following every notch would fold
    # diagonal cloth back on itself where an edge crosses the same dart twice.
    angle = table.a
    r,_,cx,cz = table.sample(angle,np.full_like(angle,1.08),weights=False)
    anchor = np.column_stack((cx+r*skirt._AR*np.sin(angle),np.ones_like(r),cz+r*np.cos(angle)))
    _,high,low = pattern_cut.edges(code,anchor)
    for _ in range(6):
        high = (np.roll(high,1)+2*high+np.roll(high,-1))*.25
    if 'CD_'+code in skirt.BY_MODEL:
        low = np.maximum(low,skirt._topline(code,angle))
    span = high-low

    def sample(a, v):
        y = np.interp(a,angle,low,period=2*np.pi)
        y += v*np.interp(a,angle,span,period=2*np.pi)
        r,w,cx,cz = table.sample(a,y)
        r += (.0068,.0075,.0085,.010,.014)[level]
        # The waist pivots against the hip on a forward stride. Open the
        # bottom of the facing while keeping the upper seam on its anchor.
        r += (.0025,.0025,.0035,.0045,.0065)[level]*np.clip((1.10-y)/.085,0,1)
        p = np.column_stack((cx+r*skirt._AR*np.sin(a),y,cz+r*np.cos(a)))
        tailoring.fit(code,p)
        i = np.argsort(-w,axis=1)[:,:4]
        weights = np.take_along_axis(w,i,axis=1)
        weights /= weights.sum(1,keepdims=True)
        return p,i.astype('u1'),weights.astype('f')
    return sample
