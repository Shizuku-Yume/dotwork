"""Skinned leg carriers and baked optical hosiery, shared by all five LODs."""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from PIL import Image

import couture_materials
import hosiery

# Structural height and *painted* height differ. Even a partial AC reaches
# beyond its cuff to let the fading pressure shadow meet the native thigh.
_CARRIERS = {
    '800': ('093', .775), '801': ('041', .955), '802': ('027', .775),
    '803': ('092 092y', .800), '804': ('099 099y', .775), '805': ('114', .805),
    '806': ('036', .775), '807': ('054', .796), '808': ('107 107q', .955),
    '809': ('034', .955), '810': ('010', .955), '811': ('048y', .955),
    '812': ('090', .775), '813': ('054y', .805), '814': ('097 097y', .805),
    '815': ('114y', .805), '816': ('036y', .775), '817': ('025y', .955),
    '818': ('049', .955), '819': ('050', .955), '820': ('050y', .955),
    '821': ('052y', .955), '822': ('091', .955), '823': ('091y', .955),
    '824': ('113', .955), '825': ('145', .955), '826': ('052', .955),
    '827': ('093y', .955), '828': ('049y', .955), '829': ('039y', .955),
    '830': ('098', .955), '831': ('023 023q', .955), '832': ('033y', .955),
    # 027y keeps its native waist panels; sharing 802 would add a second
    # lining. The physical join sits above the painted .720 white cuff.
    '833': ('021 021x', .955), '834': ('027y', .775), '835': ('100', .955),
}
BY_MODEL = {'CD_'+mid: ac for ac, (body, _) in _CARRIERS.items() for mid in body.split()}
FULL = frozenset(ac for ac, (_, top) in _CARRIERS.items() if top == .955)
# These three partial accessories have no separate native lining on at least
# one of their CD variants. Reuse the same waist charts, not another slot.
LINED = FULL | {'802', '814', '816'}
# With the last flounce removed, these bodices start at 1.014–1.046 m.
# A .973 m lining and a .955 m leg alone would leave a midriff gap.
HIGH_JOIN = frozenset({'810', '811', '821', '826'})  # 010, 048y, 052y, 052
STYLES = {ac: (body, top, hosiery.LOOK[body.split()[0]].finish)
          for ac, (body, top) in _CARRIERS.items()}


def owner(ac):
    """One AC stores one albedo: unequal variants require separate slots."""
    codes = STYLES[ac][0].split()
    signatures = {(hosiery.LOOK[c], couture_materials.LIGHTSKIN_RGB[c]) for c in codes}
    if len(signatures) != 1:
        raise ValueError(f'Incompatible skin or finish in AC_{ac}: {codes}')
    return codes[0]


def bottom_for(ac, covers):
    """An AC shared by multiple costumes must meet the shortest shaft."""
    return max(0., min(covers['CD_'+c] for c in STYLES[ac][0].split())-.015)


# Negative markers cannot become U8 carrier indexes. Keep known non-leg
# influences distinct from a truly unknown positive-weight donor joint.
_UPPER_LIMB = -2
_ARM_JOINTS = frozenset(
    f'Jnt_{side}_{part}' for side in 'LR'
    for part in ('Arm1', 'Arm1Twist', 'Arm2', 'Arm2Twist', 'Elbow', 'Wrist', 'Hand',
                 'Finger40', *(f'Finger{i}{j}' for i in range(1, 6) for j in range(1, 4)))
)


def carrier_palette(bones, palette, mapping):
    """Only referenced influences must be transferable. Never wrap a U8."""
    if min(mapping.values()) < 0 or max(mapping.values()) > 255:
        raise ValueError('Carrier palette exceeds U8')
    result = np.full(256, -1, dtype='i')
    for i, b in enumerate(palette[:256]):
        name = bones[b]
        if name in _ARM_JOINTS:
            result[i] = _UPPER_LIMB
        elif name in ('Jnt_C_Spine1', 'Jnt_C_Spine2'):
            # Both lumbar joints can influence the .955 waist cut at L1/L2.
            result[i] = mapping['Jnt_C_Hip']
        elif name in mapping:
            result[i] = mapping[name]
    return result


def retarget(ib, weights, palette):
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError('Invalid skin weights')
    mapped = palette[ib]
    active = weights > 0
    if np.any((mapped[active] < 0) | (mapped[active] > 255)):
        raise ValueError(f'Unmapped donor influence {np.unique(ib[active & (mapped < 0)])}')
    return np.where(active, mapped, 0).astype('u1')


def strip(buf, g, sh, bones, palette, mid):
    """Cut only skinned leg surfaces. Never cut a skirt, tail, or hand by height."""
    if BY_MODEL[mid] in FULL:
        # Whole-leg replacements also need the skirt and its merged shadow
        # separated from the old trousers. wardrobe.fit handles both together.
        return
    from wardrobe import _island

    top = STYLES[BY_MODEL[mid]][1]
    leg = np.zeros(256, bool)
    for i,b in enumerate(palette[:256]):
        leg[i] = bones[b].endswith(('_Leg1','_Leg1Twist','_Leg2','_Knee','_Foot','_Toe'))
    for j,ld in enumerate(sh['lods']):
        if ld['prim'] != 3 or not ld['idx_cnt']:
            continue
        p,_,_,tri,ib,w = g.read_lod_geom(buf,sh,j)
        ids = ib[np.arange(len(p)), w.argmax(1)]
        dominant = leg[ids]
        on_leg = dominant[tri].all(1)
        height = p[tri,1].max(1)
        # Keep a small overlap into the original skin at the top. Detached
        # armour and folded boot cuffs must disappear as complete islands.
        cut = on_leg & (height < top-.035)
        if '_Body' not in sh['name']:
            for island in g.find_islands(tri,len(p)):
                vertices = np.unique(tri[island])
                pts = p[vertices]
                joints = {bones[palette[k]] for k in np.unique(ids[vertices])}
                kind = _island(mid[3:], False, sh['name'], pts, joints)
                if kind in ('hem', 'facing', 'brief', 'bridge'):
                    # A few skirts use Leg1/Leg2 pivots instead of cloth bones.
                    cut[island] = False
                    on_leg[island] = False
                    continue
                if not on_leg[island].all():
                    continue
                if pts[:,1].max() <= top and np.ptp(pts[:,0]) < .19:
                    cut[island] = True
        faces = np.frombuffer(buf, (np.uint8,np.uint16,np.uint32)[ld['idx_fmt']], ld['idx_cnt'], ld['idx_off']).reshape(-1,3)
        faces[cut] = 0
        # Ease the old edge under the new fabric, including its shadow.
        edge = np.unique(tri[on_leg & ~cut])
        edge = edge[(p[edge,1] < top+.008) & (np.abs(p[edge,0]) < .18)]
        if not len(edge):
            continue
        vb = sh['vb']
        pos = np.ndarray((len(p),3), '<f4', buffer=buf, strides=(vb['stride'],4),
                         offset=vb['file_off']+ld['first_v']*vb['stride']+vb['attrs']['_p0'][1])
        x,y,z = p[edge].T
        centre_z = np.interp(y,[.4,.45,.51,.6,.75],[-.036,-.029,-.004,-.006,-.012])
        tuck = np.clip((top+.008-y)/.032,0,1)*.26
        pos[edge,0] += (np.copysign(.091,x)-x)*tuck
        pos[edge,2] += (centre_z-z)*tuck


class Ease(NamedTuple):
    shell: float
    rim: float
    side: bool


def ease_for(ac):
    if ac not in STYLES:
        raise KeyError(ac)
    if ac in FULL:
        return Ease(.001, -.006, False)
    return Ease(.002, .011 if ac == '805' else .001 if ac in ('804', '802') else .006, ac == '805')


def clipped(g, donor, sh, palette, level, profile, top, bottom):
    """Intersect source edges with the two hem planes, interpolating all weights."""
    p,n,u,tri,ib,w = g.read_lod_geom(donor,sh,level)
    y = p[tri,1]
    tri = tri[(y.min(1)<top) & (y.max(1)>bottom) & (tri[:,0]!=tri[:,1])]
    tri = tri[(abs(p[tri,0]) < .21).all(1)]
    # CD_031y and CD_033 elbows enter the waist crop on L0-L2. A single
    # non-dominant arm influence is enough to exclude a face. Never hide
    # unknown positive influences, even on mixed faces: retarget must fail.
    slots = palette[ib]
    upper = ((slots == _UPPER_LIMB) & (w > 0)).any(1)
    unknown = ((slots == -1) & (w > 0)).any(1)
    tri = tri[~upper[tri].any(1) | unknown[tri].any(1)]
    if not len(tri):
        raise ValueError(f'No donor faces in [{bottom}, {top}] at LOD {level}')
    # Unrelated torso/hand weights never enter the carrier.
    active = np.unique(tri)
    mapped = retarget(ib[active], w[active], palette)
    # Carry weights in palette space while slicing: adjacent vertices need
    # not use the same ordering of joint slots.
    weights = np.zeros((len(p), max(4, max(palette)+1)), np.float32)
    np.add.at(weights, (active[:, None], mapped), w[active])
    a = np.column_stack((p,n,u,weights))
    for plane,sign in ((top,-1),(bottom,1)):
        inside = (a[:,1]-plane)*sign >= 0
        hits = inside[tri].sum(1)
        edges,extra,faces = {},[],[]
        for face in tri[(hits>0)&(hits<3)]:
            poly = []
            for prev,cur in zip(face[[2,0,1]],face):
                if inside[prev] != inside[cur] and a[prev,1] != plane and a[cur,1] != plane:
                    key = min(prev,cur),max(prev,cur)
                    if key not in edges:
                        start,end = a[prev],a[cur]
                        v = start + (end-start)*((plane-start[1])/(end[1]-start[1]))
                        v[1] = plane
                        edges[key] = len(a)+len(extra)
                        extra.append(v)
                    poly.append(edges[key])
                if inside[cur]:
                    poly.append(cur)
            for k in range(1,len(poly)-1):
                faces.append([poly[0],poly[k],poly[k+1]])
        tri = tri[hits==3]
        if extra:
            a = np.vstack((a,extra))
        if faces:
            tri = np.vstack((tri, faces))
    if not len(tri):
        raise ValueError(f'Empty donor slice at LOD {level}')
    used,idx = np.unique(tri.ravel(),return_inverse=True)
    a = a[used]
    pos,norm,uv,weights = a[:,:3],a[:,3:6],a[:,6:8],a[:,8:]
    norm /= np.maximum(np.linalg.norm(norm,axis=1,keepdims=True),1e-6)
    joints = np.argsort(-weights,axis=1)[:,:4]
    w = np.take_along_axis(weights,joints,axis=1)
    if np.any(w.sum(1) <= 0):
        raise ValueError('Unweighted clipped vertex')
    w /= w.sum(1,keepdims=True)
    joints[w == 0] = joints[:, :1].repeat(4, axis=1)[w == 0]
    # Slight textile ease over the body; tuck the lower edge inside the boot.
    h = pos[:,1]
    # Allow for the donor and target thighs having different cross-sections.
    # Return the top edge inward to meet the underlying skin, rather than
    # tapering the visible wall through it and exposing triangles of skin.
    ease = np.clip((h-top+.135)/.10,0,1)
    if profile.side:
        pos[:,0] += np.copysign(.007*ease,pos[:,0])
        pos[:,2] += .008*ease
    offset = profile.shell + profile.rim*ease
    if bottom>0:
        offset -= .012*np.clip((bottom+.095-h)/.095,0,1)
    pos[:,[0,2]] += norm[:,[0,2]]*offset[:,None]
    idx = idx.reshape(-1,3)
    border = np.flatnonzero(h==top)
    remap = np.full(len(pos),-1)
    remap[border] = len(pos)+np.arange(len(border))
    edges = np.concatenate([idx[:,[0,1]],idx[:,[1,2]],idx[:,[2,0]]])
    edges = edges[(remap[edges]>=0).all(1)]
    # A plane coincident with a donor ring may include internal edges.
    # Return only boundary edges, never coincident pairs of opposite faces.
    _, inv, counts = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True, return_counts=True)
    left,right = edges[counts[inv.ravel()] == 1].T
    idx = np.vstack((idx,np.column_stack((right,left,remap[left])),
                     np.column_stack((right,remap[left],remap[right]))))
    inner = pos[border].copy()
    inner[:,[0,2]] -= norm[border][:,[0,2]]*.022
    inner[:,1] -= .005
    def extend(field):
        return np.vstack((field,field[border]))
    return np.vstack((pos,inner)),extend(norm),extend(uv),idx,extend(joints).astype('u1'),extend(w)


def leg_atlas(leg, size=1024):
    """Project the same UVs the carrier actually packs, not a generic UV grid."""
    from wardrobe import _project
    p, n, uv, faces, _, _ = leg
    xyz = np.full((size, size, 3), np.nan, 'f')
    normal = np.zeros_like(xyz)
    _project(p, uv, faces, (size, size), xyz)
    _project(n, uv, faces, (size, size), normal)
    if not np.isfinite(xyz[:, :, 1]).any():
        raise ValueError('No projected stocking texels')
    return xyz, normal


def extended_waist(waist):
    """Lengthen just the existing upper lining, keeping its lower seam,
    split UVs, skin weights and topology. det(J) = scale² (1 + .10 t').
    """
    p, n, uv, faces, ib, w = waist
    q, normals = p.copy(), n.copy()
    u = np.clip((p[:,1]-.881)/.074, 0., 1.)
    t, dt = u*u*(3-2*u), 6*u*(1-u)/.074
    scale = 1-.12*t
    q[:,::2] *= scale[:,None]
    q[:,1] += .10*t
    normals[:,::2] /= scale[:,None]
    normals[:,1] += .12*dt*(normals[:,::2]*p[:,::2]).sum(1)
    normals[:,1] /= 1+.10*dt
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return q, normals, uv, faces, ib, w


def fabric(ac, atlas, waist=None):
    """Opaque BC atlas, including the actual donor panels on full carriers."""
    code = owner(ac)
    xyz, normal = atlas
    used = np.isfinite(xyz[..., 1])
    base = np.array(couture_materials.LIGHTSKIN_RGB[code], dtype='u1')
    rgb = np.empty_like(xyz, dtype='u1')
    rgb[:] = base
    rgb[used] = hosiery.shade(code, xyz[used], normal[used])
    if ac in LINED:
        if waist is None:
            raise ValueError(f'Missing waist atlas for AC_{ac}')
        mask, positions, colors = waist
        if not mask.any() or np.any(mask & used):
            raise ValueError(f'Empty or overlapping waist UVs for AC_{ac}')
        rgb[mask] = couture_materials.shade_brief(code, positions, colors.copy())
        used |= mask
    # Pad the mapped edges in colour space for bilinear/mipmap sampling.
    for _ in range(3):
        spread = used.copy()
        for axis in (0, 1):
            for delta in (-1, 1):
                edge = np.roll(used, delta, axis=axis) & ~spread
                border = 0 if delta > 0 else -1
                if axis == 0:
                    edge[border, :] = False
                else:
                    edge[:, border] = False
                rgb[edge] = np.roll(rgb, delta, axis=axis)[edge]
                spread |= edge
        used = spread
    return Image.fromarray(rgb).convert('RGBA')


def build(g, carrier, inv, covers):
    from compression import zstd
    from wardrobe import full_length

    donor = zstd.decompress((g.OUT_ROMFS/'Character/CD/033/CD_033.bfres.zst').read_bytes())
    bones, pal, shapes = g.parse_bfres_all_lods(donor)
    sh = next(s for s in shapes if '_Body' in s['name'] and 'Shadow' not in s['name'])
    names, idx, _ = g.parse_bfres_all_lods(carrier)
    mapping = {names[idx[i]]: i for i in inv}
    palette = carrier_palette(bones, pal, mapping)
    full = full_length(g, mapping, covers)
    for ac, (_, top, _) in STYLES.items():
        if ac in FULL:
            lods, image = full(ac)
        else:
            bottom = bottom_for(ac, covers)
            lods = [clipped(g, donor, sh, palette, j, ease_for(ac), top, bottom) for j in range(5)]
            if ac in LINED:
                lods, image = full(ac, lods)
            else:
                image = fabric(ac, leg_atlas(lods[0]))
        g.write_skinned_ac_shoe('AC_'+ac, carrier, inv, lods, image)
