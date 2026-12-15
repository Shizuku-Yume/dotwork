"""Tailor only the audited personal models, in their original bind space."""
from __future__ import annotations

from collections import defaultdict
from functools import cache, partial
import os
from pathlib import Path
import struct
import subprocess

import numpy as np
from PIL import Image

import couture_materials
import daywear
import hosiery
import light_outerwear
import short_cuts
import stockings

CODES = couture_materials.ADULT_CODES | couture_materials.YOUTH_CODES
HEMS = short_cuts.CUTS


def _waist(g, donor, dress, palette):
    """CD_031y has two complementary native panels, not a tubular skirt."""
    p, n, source_uv, tri, ib, w = g.read_lod_geom(donor, dress)
    panels = []
    for group in g.find_islands(tri, len(p)):
        v = np.unique(tri[group])
        q = p[v]
        if .81 < q[:, 1].min() < .83 and .96 < q[:, 1].max() < .98 and np.ptp(q[:, 0]) > .26:
            panels.append((q[:, 2].mean(), group))
    if len(panels) != 2 or not min(z for z, _ in panels) < 0 < max(z for z, _ in panels):
        raise ValueError('Missing front or rear CD_031y waist panel')
    # Keep separate charts for front/back so asymmetric facing details do
    # not alias. The upper 20% of the stocking atlas belongs to these charts.
    result, original = [], []
    for centre, (_, group) in zip((.25, .75), sorted(panels)):
        v, faces = np.unique(tri[group].ravel(), return_inverse=True)
        uv = np.column_stack((centre+p[v, 0]*1.48, 1.008-p[v, 1]))
        joints = stockings.retarget(ib[v], w[v], palette)
        result.append((p[v], n[v], uv, faces.reshape(-1, 3), joints, w[v]))
        original.append(source_uv[v])
    return _join(*result), np.vstack(original)


def _join(first, second):
    return tuple(np.vstack((a, b+len(first[0]) if i == 3 else b))
                 for i, (a, b) in enumerate(zip(first, second)))


def full_length(g, mapping, covers):
    """Build five skinned detail levels with the same closed waist and UV layout."""
    from compression import zstd

    donor = zstd.decompress((g.OUT_ROMFS/'Character/CD/031y/CD_031y.bfres.zst').read_bytes())
    bones, pal, shapes = g.parse_bfres_all_lods(donor)
    palette = stockings.carrier_palette(bones, pal, mapping)
    body = next(s for s in shapes if '_Body__' in s['name'])
    dress = next(s for s in shapes if '_Dress__' in s['name'])
    panels, source_uv = _waist(g, donor, dress, palette)
    image = g.bntx_decode_img(donor, 'CD_031y_BC', donor.index(b'BNTX'))

    @cache
    def waist_layer(high):
        waist = stockings.extended_waist(panels) if high else panels
        chart = np.full((1024, 1024, 5), np.nan, 'f')
        _project(np.column_stack((waist[0], source_uv)), waist[2], waist[3], (1024, 1024), chart)
        # Shade using the final geometry but the actual donor albedo and UVs.
        mask = np.isfinite(chart[..., 1])
        samples = np.mod(chart[..., 3:][mask], 1.)
        u, v = (samples*np.array(image.size)).astype('i').T
        return waist, (mask, chart[..., :3][mask], np.asarray(image)[v, u, :3])

    @cache
    def geometry(top, bottom, profile):
        legs = []
        for level in range(5):
            leg = stockings.clipped(g, donor, body, palette, level, profile, top, bottom)
            leg[2][:, 1] = .21 + .78*leg[2][:, 1]
            legs.append(leg)
        return legs

    @cache
    def atlas(top, profile):
        # The highest detail includes the whole foot; short boots must not
        # dictate the source texels for a taller boot's lower mip levels.
        return stockings.leg_atlas(geometry(top, 0., profile)[0])

    def build(ac, partial=None):
        if ac not in stockings.LINED:
            raise KeyError(ac)
        _, top, _ = stockings.STYLES[ac]
        if ac in stockings.FULL:
            bottom = stockings.bottom_for(ac, covers)
            profile = stockings.ease_for(ac)
            legs = geometry(top, bottom, profile)
            projected = atlas(top, profile)
        else:
            if partial is None:
                raise ValueError(f'Missing native AC_{ac} leg geometry')
            legs = partial
            for leg in legs:
                leg[2][:, 1] = .21 + .78*leg[2][:, 1]
            projected = stockings.leg_atlas(legs[0])
        waist, lining = waist_layer(ac in stockings.HIGH_JOIN)
        lods = [_join(leg, waist) for leg in legs]
        return lods, stockings.fabric(ac, projected, lining)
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


def _island(code, full, name, q, joints):
    if code in couture_materials.YOUTH_CODES:
        return None
    if code not in couture_materials.ADULT_CODES:
        raise KeyError(code)
    if light_outerwear.remove(code, name, q, joints):
        return 'remove'
    if not joints:
        return None
    return short_cuts.classify(code, name, q, joints, full)


def _hem(q, code):
    short_cuts.skirt(q, code)


def _jacobian(transform, points, code):
    """Differential for transporting SNORM10 frame vectors, not positions."""
    cols = []
    for delta in np.eye(3)*1e-6:
        left, right = points-delta, points+delta
        transform(left, code)
        transform(right, code)
        cols.append((right-left)/2e-6)
    jac = np.stack(cols, axis=2)
    if not np.isfinite(jac).all() or np.any(np.linalg.det(jac) <= 0):
        raise ValueError(f'Non-positive garment transform for {code}')
    return jac


def _frames(g, buf, source, vb, start, selected, jac):
    """Transform normals by inverse transpose and tangents by the differential."""
    for key in ('_n0', '_t0'):
        if key not in vb['attrs']:
            continue
        fmt, offset, _ = vb['attrs'][key]
        if fmt >> 8 != 0x0e:
            raise ValueError(f'Unexpected packed {key} format {fmt:#x}')
        n = int(selected.max()) + 1
        args = dict(offset=start+offset, strides=(vb['stride'],))
        original = np.ndarray(n, '<u4', source, **args)
        dest = np.ndarray(n, '<u4', buf, **args)
        vectors, hand = g.unpack_snorm10(original[selected])
        matrix = np.linalg.inv(jac).transpose(0, 2, 1) if key == '_n0' else jac
        vectors = np.einsum('ijk,ik->ij', matrix, vectors)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        x, y, z = (np.rint(vectors*511).astype('i').astype('u4') & 1023).T
        dest[selected] = (hand.astype('u4') << 30) | (z << 20) | (y << 10) | x


def _move(g, buf, source, vb, ld, p, vertices, code, transform, remap=None):
    stride = vb['stride']
    start = vb['file_off']+ld['first_v']*stride
    pos = np.ndarray(p.shape, '<f4', buf, start+vb['attrs']['_p0'][1], strides=(stride, 4))
    original = p[vertices]
    new = original.copy()
    transform(new, code)
    if not np.isfinite(new).all():
        raise ValueError(f'Non-finite cut for {code}')
    changed = np.any(new != original, axis=1)
    if not changed.any():
        return
    selected = vertices[changed]
    pos[selected] = new[changed]
    if '_n0' in vb['attrs'] or '_t0' in vb['attrs']:
        jac = _jacobian(transform, original[changed], code)
        _frames(g, buf, source, vb, start, selected, jac)
    if remap is not None and '_i0' in vb['attrs']:
        fmt, offset, _ = vb['attrs']['_i0']
        shape = (len(p), {2: 1, 9: 2, 11: 4}[fmt >> 8])
        old = np.ndarray(shape, 'u1', source, start+offset, strides=(stride, 1))
        ids = np.ndarray(shape, 'u1', buf, start+offset, strides=(stride, 1))
        ids[selected] = remap[old[selected]]


def _tailor(g, buf, code, bones, palette, shapes):
    if code not in couture_materials.ADULT_CODES:
        raise KeyError(code)
    model = 'CD_'+code
    full = model in stockings.BY_MODEL and stockings.BY_MODEL[model] in stockings.FULL
    # Multiple FSHPs can reference one vertex buffer. Always read the original
    # coordinates for decisions and transforms, never a previously raised hem.
    source = bytes(buf)
    material_faces = {}
    arm_slots = np.zeros(256, bool)
    for i, bone in enumerate(palette[:256]):
        arm_slots[i] = light_outerwear.arm_joint(bones[bone])
    coverage = defaultdict(light_outerwear.ArmCoverage)
    fitted_sleeves = []
    deletions = []
    drapes = []
    for sh in shapes:
        name, vb = sh['name'], sh['vb']
        used = set(struct.unpack_from(f"<{sh['bone_cnt']}H", source, sh['bone_ptr']))
        remap = short_cuts._palette(bones, palette, used)
        for level, ld in enumerate(sh['lods']):
            if ld['prim'] != 3 or not ld['idx_cnt']:
                continue
            p, _, _, faces, ib, w = g.read_lod_geom(source, sh, level)
            dominant = ib[np.arange(len(p)), w.argmax(1)]
            if np.any(ib[w > 0] >= len(palette)):
                raise ValueError(f'{name} LOD{level}: source palette out of bounds')
            on_arm = (arm_slots[ib] & (w > 0)).any(1)
            shadow = 'Shadow' in name
            layer = (level, shadow)
            body = name.endswith('__Mat_Body') and not shadow
            if body:
                # Real skin underlies both render passes. Retained sleeves
                # in one pass must not erase their own copy in the other.
                coverage[layer].add(p, faces)
                coverage[level, True].add(p, faces)
            sleeves = []
            ankles = []
            groups = {key: [] for key in ('remove', 'hem', 'facing', 'bridge', 'opening', 'brief', 'hose')}
            for island in g.find_islands(faces, len(p)):
                v = np.unique(faces[island])
                joints = {bones[palette[k]] for k in np.unique(dominant[v])}
                q = p[v]
                group = _island(code, full, name, q, joints)
                parts, cloth = light_outerwear.families(joints)
                lo, hi = q.min(0), q.max(0)
                puff = group == 'remove' and light_outerwear.puff(code, lo, hi, parts, cloth)
                decor = group == 'remove' and light_outerwear.ornament(code, name, lo, hi, parts, cloth)
                cape = (bool(cloth & {'Mt', 'Mh', 'Ma', 'Ml', 'Mr', 'Cp'})
                        or any(k.startswith(('Cape', 'Mant')) for k in parts)
                        or ('Mant' in name and ((q[:, 0].min() < -.05 and q[:, 0].max() > .05)
                                                or bool(parts & {'Neck', 'Spine2'})
                                                or bool(cloth & {'Rl', 'Rr'})))
                        or (code == '027y' and 'PartsA' in name))
                arm = not decor and (puff or (not cape and (on_arm[v].any() or '_Sleeve' in name
                       or '_Trans__Mat_Trans' in name or (code == '024y' and cloth & {'Fl','Fr'}))))
                inner = arm and not puff and not body and light_outerwear.inner_sleeve(name, q, joints)
                if group == 'remove' and arm:
                    span = lo[0], hi[0]
                    if inner:
                        fitted_sleeves.append((layer, span, p, faces[island], groups['remove'], island))
                    else:
                        sleeves.append((island, span, v if puff else None))
                elif group is not None:
                    groups[group].extend(island)
                    if code == '024y' and group == 'hose' and {'Hip', 'Knee'} <= parts:
                        ankles.extend(island)
                elif inner:
                    coverage[layer].add(p, faces[island])
                elif full and ('Body' in name or 'Shadow' in name or 'Gradation' in name):
                    # Coarse shadow LODs may weld the old legs into the torso.
                    # A face must be wholly below the graft and between the arms.
                    local = p[faces[island]]
                    below = ((local[:, :, 1].max(1) < .942) &
                             (local[:, :, 1].min(1) < .89) &
                             (abs(local[:, :, 0]).max(1) < .207) &
                             ~on_arm[faces[island]].any(1))
                    groups['remove'].extend(np.asarray(island)[below])
            deletions.append((layer, vb, ld, p, groups['remove'], sleeves))
            hem = groups['hem']+groups['facing']
            if hem and code == '113':
                drapes.append((vb, ld, p, faces[hem], remap))
            elif hem:
                v = np.unique(faces[hem])
                _move(g, buf, source, vb, ld, p, v, code, _hem, remap)
            waist = groups['bridge']
            if code not in short_cuts._OPENINGS:
                waist = waist+groups['brief']
            if waist:
                v = np.unique(faces[waist])
                _move(g, buf, source, vb, ld, p, v, code, short_cuts.bridge, remap)
            if ankles:
                v = np.unique(faces[ankles])
                _move(g, buf, source, vb, ld, p, v, code, short_cuts.ankle_024y)
            opening = groups['opening']+groups['brief']
            if opening and code in short_cuts._OPENINGS:
                v = np.unique(faces[opening])
                _move(g, buf, source, vb, ld, p, v, code, short_cuts.raise_opening)
            if level == 0 and 'Shadow' not in name:
                material_faces[id(sh)] = groups
    if drapes:
        # All five LODs, the shadow and each layer use the same angular
        # coefficient so twins on UV seams and adjacent panels stay joined.
        # Put the fixed plane above every drape triangle. No pleat crosses
        # the boundary between the projective section and the fixed torso.
        pivot = max(short_cuts.PIVOT, max(float(p[f, 1].max()) for _, _, p, f, _ in drapes))
        lift = min(short_cuts.slit_limit_113(p, f, pivot) for _, _, p, f, _ in drapes)
        transform = partial(short_cuts.skirt, lift=lift, pivot=pivot)
        for vb, ld, p, f, remap in drapes:
            _move(g, buf, source, vb, ld, p, np.unique(f), code, transform, remap)
    # The body or fitted inner layer can appear *after* the candidate in
    # the FSHP list. Resolve thin layers together, so two proposed removals
    # cannot vouch for one another. Only guaranteed survivors support puffs.
    retained = []
    for layer, span, p, faces, remove, island in fitted_sleeves:
        if coverage[layer].covers(*span):
            remove.extend(island)
        else:
            retained.append((layer, p, faces))
    for layer, p, faces in retained:
        coverage[layer].add(p, faces)
    for layer, vb, ld, p, remove, sleeves in deletions:
        for island, span, puff_vertices in sleeves:
            shoulder = code == '050' and puff_vertices is not None and min(abs(x) for x in span) < .16
            if coverage[layer].covers(*span, shoulder=shoulder):
                remove.extend(island)
            elif puff_vertices is not None:
                # No continuous inner surface: tailor the outer itself.
                # Never use a second proposed removal as a coverage witness.
                _move(g, buf, source, vb, ld, p, puff_vertices, code, light_outerwear.slim_arm)
        if remove:
            dtype = (np.uint8, np.uint16, np.uint32)[ld['idx_fmt']]
            tris = np.frombuffer(buf, dtype, ld['idx_cnt'], ld['idx_off']).reshape(-1, 3)
            tris[remove] = 0
    return material_faces


def _shade(code, xyz, colors, regions):
    if code in couture_materials.YOUTH_CODES:
        return daywear.shade(code, xyz, colors)
    if code not in couture_materials.ADULT_CODES:
        raise KeyError(code)
    skin_rgb = couture_materials.LIGHTSKIN_RGB[code]
    output = couture_materials.shade_adult(code, xyz, colors, skin_rgb)
    # Body-albedo extensions and garment lining can occupy the same vertical
    # range as the outer skirt. Route by mesh/UV provenance, not y alone.
    lining = ((regions == 1) & (xyz[:, 1] <= .978)) | ((regions == 2) & (xyz[:, 1] >= .824) & (xyz[:, 1] <= .978))
    if lining.any():
        output[lining] = couture_materials.shade_brief(code, xyz[lining], colors[lining])
    hose = (regions == 2) & (xyz[:, 1] < .824)
    if hose.any():
        output[hose] = hosiery.shade(code, xyz[hose])
    return output


def _paint(g, buf, code, shapes, material_faces):
    key = ('DA_' if code == '097y' else 'CD_')+code+'_BC'
    bo = buf.index(b'BNTX')
    desc = g.bntx_find_brtis(buf, bo)[key]
    image = g.bntx_decode_img(buf, key, bo)
    atlas = np.zeros((image.height, image.width, 4), 'f')
    for sh in shapes:
        if 'Shadow' in sh['name'] or not sh['name'].endswith('__Mat_Dress'):
            continue
        p, _, uv, faces, _, _ = g.read_lod_geom(buf, sh)
        region = np.zeros(len(p), 'f')
        if code in couture_materials.ADULT_CODES:
            groups = material_faces[id(sh)]
            region[faces[groups['brief']+groups['facing']]] = 1
            region[faces[groups['hose']]] = 2
        faces = faces[(faces[:, 0] != faces[:, 1]) & (p[faces, 1].max(1) > .02)]
        if len(faces):
            _project(np.column_stack((p, region)), uv, faces, image.size, atlas)
    touched = ((atlas[:, :, 1] > .02) & (atlas[:, :, 1] < 1.43) & (abs(atlas[:, :, 0]) < .56))
    if not touched.any():
        raise ValueError(f'No dress surface: {code}')
    rgba = np.array(image)
    rows = image.height if code in couture_materials.YOUTH_CODES else 128
    for start in range(0, image.height, rows):
        sl = slice(start, start+rows)
        use = touched[sl]
        if use.any():
            rgb = rgba[sl, :, :3]
            samples = atlas[sl][use]
            rgb[use] = _shade(code, samples[:, :3], rgb[use], np.rint(samples[:, 3]))
    short_cuts.save_panels(g, buf, bo, key, desc, Image.fromarray(rgba), touched)


def fit(g, buf, code, bones, palette, shapes):
    if code not in CODES:
        raise KeyError(code)
    regions = {}
    if code in couture_materials.ADULT_CODES:
        regions = _tailor(g, buf, code, bones, palette, shapes)
    _paint(g, buf, code, shapes, regions)
