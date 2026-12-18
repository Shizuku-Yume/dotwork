"""Local batch of isolated garment trials. Never installs or launches the game."""
import argparse
import hashlib
import json
import os
import sys
from compression import zstd
from pathlib import Path
from tempfile import mkdtemp

repo = Path(__file__).resolve().parents[1]
mod = Path.home() / 'Games/fefw-recomp/mods/Z_FemaleGlamour'
sys.path[:0] = [str(repo / 'Z_FemaleGlamour'), str(repo / 'tools')]
os.environ.setdefault('FEFW_ASTCENC', str(mod / 'bin/astcenc-avx2'))
os.environ.setdefault('FEFW_PORTRAIT_PYTHON', str(mod / '.portraits/bin/python'))
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
from PIL import Image
import make_female_glamour as g
import check_surface
import ac_mesh
import cut_review
import drape_probe
import packed_gate
import verify_mod


def packed(key, metrics):
    kind, code = key.split('_')
    path = g.OUT_ROMFS / 'Character' / kind / code / (key + '.bfres.zst')
    raw = zstd.decompress(path.read_bytes())
    metrics[key] = packed_gate.check_asset(key, raw, g)
    if kind == 'CD':
        for level, errors in check_surface.check_model(raw, g):
            if errors:
                raise ValueError(f'{key} LOD{level}: {errors[:4]}')
    start = raw.index(b'BNTX')
    tex = np.asarray(g.bntx_decode_img(raw, key + '_BC', start))
    sheer = key.startswith('AC_8')
    if sheer:
        nm = np.asarray(g.bntx_decode_img(raw, key + '_NM', start))
        gloss = np.asarray(g.bntx_decode_img(raw, key + '_MU', start))[:, :, 1]
    _, _, shapes = g.parse_bfres_all_lods(raw)
    for shape in shapes:
        if 'Shadow' in shape['name'] or 'Gradation' in shape['name']:
            continue
        p, n, uv, f, _, _ = g.read_lod_geom(raw, shape, 0)
        f = f[np.any(f != 0, axis=1)]
        if len(f):
            image = tex
            if '_Body__Mat_Body' in shape['name']:
                image = np.array([[g.hosiery.LIGHTSKIN_RGB[code]]], 'u1')
            elif shape['name'].endswith('_EvilArm__Mat_Prop'):
                image = np.asarray(g.bntx_decode_img(raw, 'EvilArm_BC', start))
            detail = None
            if sheer:
                vb = shape['vb']
                offset = vb['file_off'] + shape['lods'][0]['first_v']*vb['stride'] + vb['attrs']['_t0'][1]
                tangent, sign = g.unpack_snorm10(np.ndarray(len(p), '<u4', raw, offset, (vb['stride'],)))
                side = np.cross(n, tangent) * np.where(sign[:, None] == 3, -1., 1.)
                detail = nm, gloss, tangent, side
            yield p, n, uv, f, image, detail


def view(parts, angle, width=640, height=800, *, center=.7425, span=1.65):
    # Draw opaque surfaces first, then composite the garment from back to front.
    s, c = np.sin(np.radians(angle)), np.cos(np.radians(angle))
    rot = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], 'f')
    out = np.full((2, height * width, 3), [30, 33, 40], 'f')
    depth = np.full(height * width, -np.inf, 'f')
    for p, n, uv, f, tex, detail in parts:
        xyz = p @ rot
        xy = (xyz[:, :2] - [0,center]) * [height/span, -height/span] + [width/2, height/2]
        a, b, d = xy[f].transpose(1, 0, 2)
        b, d = b-a, d-a
        det = b[:, 0]*d[:, 1] - b[:, 1]*d[:, 0]
        lo = np.clip(np.floor(xy[f].min(1)), 0, (width, height)).astype(int)
        hi = np.clip(np.ceil(xy[f].max(1)), 0, (width, height)).astype(int)
        count = (hi-lo).prod(1)
        count[abs(det) < 1e-6] = 0
        t = np.repeat(np.arange(len(f)), count)
        offset = np.arange(len(t)) - (count.cumsum()-count)[t]
        dy, dx = divmod(offset, hi[t, 0]-lo[t, 0])
        x, y = lo[t, 0]+dx, lo[t, 1]+dy
        u, v = x+.5-a[t, 0], y+.5-a[t, 1]
        r = (u*d[t, 1]-v*d[t, 0])/det[t]
        h = (v*b[t, 0]-u*b[t, 1])/det[t]
        inside = (r >= 0) & (h >= 0) & (r+h <= 1)
        pixels = (y*width+x)[inside]
        tri = f[t[inside]]
        bary = np.stack((1-r[inside]-h[inside], r[inside], h[inside]), 1).astype('f')
        st = np.einsum('ij,ijk->ik', bary, uv[tri]) % 1
        tx, ty = (st * tex.shape[1::-1]).astype(int).T
        rgba = tex[ty, tx]
        z = np.einsum('ij,ij->i', bary, xyz[tri, 2])
        keep = z > depth[pixels]
        candidates = np.flatnonzero(keep)
        order = candidates[np.lexsort((z[candidates], pixels[candidates]))]
        ids, first, counts = np.unique(pixels[order], return_index=True, return_counts=True)
        last = first + counts - 1
        nearest = order[last]
        depth[ids] = z[nearest]
        normal = np.einsum('ij,ijk->ik', bary[nearest], n[tri[nearest]]) @ rot
        light = (.44 + .56*np.maximum(0, normal @ [.42, .65, .63]))[:, None]
        out[0, ids] = 220*light
        if detail is None:
            out[1, ids] = rgba[nearest, :3]*light
            continue
        # The untextured clay pass includes clear geometry (pre-depth and
        # outline can still see it). Skip only its zero-alpha colour work.
        order = order[rgba[order,3] != 0]
        ids, first, counts = np.unique(pixels[order], return_index=True, return_counts=True)

        nm, gloss, tangent, side = detail
        x0, y0 = (st[order] * nm.shape[1::-1]).astype(int).T
        du, dv = ((nm[y0,x0][:, (0,3)].astype('f') - 128)/127).T
        def interpolate(attr):
            return np.einsum('ij,ijk->ik', bary[order], attr[tri[order]])
        # The texture stores +dH/dv; the UV-derived bitangent points along +V.
        lit = interpolate(n) + du[:,None]*interpolate(tangent) - dv[:,None]*interpolate(side)
        lit /= np.maximum(np.linalg.norm(lit, axis=1, keepdims=True), 1e-7)
        lit = lit @ rot
        diffuse = .44 + .56*np.maximum(0, lit @ [.42, .65, .63])
        spec = gloss[y0,x0]*np.maximum(0, lit @ [.23, .36, .90])**28
        colour = np.minimum(255, rgba[order,:3]*diffuse[:,None] + spec[:,None])
        alpha = rgba[order,3:4].astype('f')/255
        for layer in range(counts.max(initial=0)):
            active = counts > layer
            k = first[active] + layer
            dst = ids[active]
            out[1,dst] += (colour[k] - out[1,dst])*alpha[k]
    return out.reshape(2*height, width, 3).astype('u1')


def fit(codes, baseline, refine, atelier=None):
    routes = {mid[3:]:g.fitted._ACCESSORIES[mid] for mid in sorted(g.PERSONAL-g.NATIVE)}
    promoted = {'CD_'+code for code in codes} & g.fitted.ATELIER_ONLY.keys() if atelier == 'look' else set()
    unknown = set(codes) - routes.keys() - {mid[3:] for mid in promoted}
    if unknown:
        raise SystemExit(f'Not a custom outfit: {sorted(unknown)}')
    if refine < 0 or (refine and not os.environ.get('FEFW_BPY_PYTHON')):
        raise SystemExit('Positive --refine needs FEFW_BPY_PYTHON')
    if atelier and (refine or not os.environ.get('FEFW_BPY_PYTHON')):
        raise SystemExit('--atelier needs FEFW_BPY_PYTHON and authors its own five LODs; omit --refine')
    verify_mod.preflight()
    work = Path(mkdtemp(prefix='fit-', dir='/tmp'))
    g.OUT_ROMFS = work / 'romfs'
    print(work, flush=True)
    donor = zstd.decompress((g.BASE_ROMFS/'Character/CD/023/CD_023.bfres.zst').read_bytes())
    binds = {name:g.get_bone_inv_bind(donor,name) for name in g.FOOT_CHAIN_NAMES}
    _, shoes, _ = g.patch_asset_table(binds)
    table = Path('GameData/AssetTable.bin')
    source = (baseline/table).read_bytes()
    if (g.OUT_ROMFS/table).read_bytes() != source:
        raise ValueError('Garment-only trial changed AssetTable; review routing separately')
    template, inv = g.build_ac024_foot_carrier_template(donor, full_leg=atelier=='look')
    # Reject an incompatible baseline before building any candidate meshes.
    refs = cut_review.read_baseline(baseline,routes)
    if promoted:
        g.patch_asset_table(binds, atelier_forms=promoted)
        source = (g.OUT_ROMFS/table).read_bytes()
        for mid in promoted:
            code = mid[3:]
            routes[code] = g.fitted.ATELIER_ONLY[mid]
            raw = zstd.decompress((baseline/f'Character/CD/{code}/{mid}.bfres.zst').read_bytes())
            _, _, shapes = g.parse_bfres_all_lods(raw)
            dress = next(s for s in shapes if s['name'].endswith('_Dress__Mat_Dress'))
            pos, _, _, faces, *_ = g.read_lod_geom(raw, dress)
            refs[code] = cut_review.silhouette(pos, faces[faces.any(axis=1)])
    assets, outfits, masks = {}, {}, {}
    base_layer = None
    if atelier:
        import outfit_pack
        base_layer = outfit_pack
    if atelier == 'look':
        import look_routes
        import pilot_shoes
        import preview_layer
        batch = look_routes.plan(source, codes)
    for code in dict.fromkeys(codes):
        body = 'CD_'+code
        ac = routes[code]
        if atelier == 'look':
            shoe = batch.shoe_id(code)
            host = pilot_shoes.host_shoe(code)
        else:
            shoe = host = shoes[body]
        if not g.patch_female_cd_model(body, shoe=host, base_layer=base_layer):
            raise FileNotFoundError(body)
        panels = None
        if atelier:
            panels = outfit_pack.build(code, study=atelier=='study')
        if atelier == 'look':
            lods, atlas = pilot_shoes.build(g, code, shoe, leg1=True)
            g.write_skinned_ac_shoe('AC_'+shoe, template, inv, lods, atlas)
        elif 'AC_'+shoe not in assets:
            g.write_skinned_ac_shoe('AC_'+shoe, template, inv, g.couture_shoes.build(g, shoe), g.make_shoe_atlas(shoe))
        if refine:
            path = g.OUT_ROMFS/f'Character/AC/{ac}/AC_{ac}.bfres.zst'
            edited = ac_mesh.trial(path, os.environ['FEFW_BPY_PYTHON'], refine)
            edited.replace(path)
        keys = [body, 'AC_'+shoe, 'AC_'+ac]
        parts = [part for key in keys for part in packed(key, assets)]
        outer, = [part for part in parts if part[-1] is not None]
        masks[code] = cut_review.silhouette(outer[0],outer[3])
        reference = None if body in promoted else baseline
        motion = drape_probe.run(code,g.OUT_ROMFS,baseline_root=reference,panels=panels)
        if not motion['ok']:
            raise ValueError(f"{body} motion: {motion['failures']}")
        image = f'{code}-fit.png'
        angles = (0,45,90,135,180,225,270,315) if atelier else (0,90,180)
        Image.fromarray(np.hstack([view(parts, angle) for angle in angles])).save(work/image)
        result = dict(assets=keys, sheet=image, motion=motion, visual='pending')
        if atelier:
            import clip_gate
            clips = clip_gate.run(code, g.OUT_ROMFS, baseline_root=reference)
            if not clips['ok']:
                raise ValueError(f"{body} animation: {clips['failures']}")
            result['animation'] = clips
            result['details'] = f'{code}-details.png'
            crops = [view(parts, angle, 512, 448, center=y, span=span)
                     for y, span in ((1.22,.45), (.94,.49), (.27,.59))
                     for angle in (20,160)]
            Image.fromarray(np.hstack(crops)).save(work/result['details'])
        if atelier == 'look':
            import contact_probe
            result['contact'] = contact_probe.run(code, g.OUT_ROMFS)
            result['preview'] = preview_layer.build(code)
        outfits[code] = result
        del parts, outer
    routing = None
    if atelier == 'look':
        routed, routing = look_routes.bind(source, batch, g.OUT_ROMFS)
        (g.OUT_ROMFS/table).write_bytes(routed)
    comparisons = cut_review.compare(masks,refs,work)
    for code, result in outfits.items():
        result['cut'] = comparisons[code]
        print(code, 'nearest', result['cut']['nearest'], 'review:',
              result['motion']['review'] + result['cut']['review'] +
              (result['animation']['review'] if atelier else []))
    files = {}
    for path in sorted(work.rglob('*')):
        if path.is_file():
            with path.open('rb') as stream:
                files[str(path.relative_to(work))] = hashlib.file_digest(stream,'sha256').hexdigest()
    report = dict(technical='passed', reference=str(baseline.resolve()), refine=refine, routing=routing,
                  assets=assets, outfits=outfits, reference_count=len(refs), files=files)
    (work/'quality.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('Offline checks passed; visual review pending:', work/'quality.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('codes', nargs='+')
    parser.add_argument('--baseline', type=Path, default=mod/'romfs')
    parser.add_argument('--refine', type=int, default=0)
    parser.add_argument('--atelier', choices=('study','look'))
    args = parser.parse_args()
    fit(args.codes,args.baseline,args.refine,args.atelier)
