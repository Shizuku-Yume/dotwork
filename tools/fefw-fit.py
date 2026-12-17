"""Local scratch build: python3 fefw-fit.py 041. Reads the working tree, never installs."""
import os
import sys
from compression import zstd
from pathlib import Path
from tempfile import mkdtemp

repo = Path(os.environ.get('FEFW_WORK', Path(__file__).resolve().parents[1]))
mod = Path.home() / 'Games/fefw-recomp/mods/Z_FemaleGlamour'
sys.path[:0] = [str(repo / 'Z_FemaleGlamour'), str(repo / 'tools')]
os.environ.setdefault('FEFW_ASTCENC', str(mod / 'bin/astcenc-avx2'))
os.environ.setdefault('FEFW_PORTRAIT_PYTHON', str(mod / '.portraits/bin/python'))
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import numpy as np
from PIL import Image
import make_female_glamour as g
import check_surface


def packed(key):
    kind, code = key.split('_')
    path = g.OUT_ROMFS / 'Character' / kind / code / (key + '.bfres.zst')
    raw = zstd.decompress(path.read_bytes())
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
    _, palette, shapes = g.parse_bfres_all_lods(raw)
    for shape in shapes:
        if 'Shadow' in shape['name'] or 'Gradation' in shape['name']:
            continue
        for j in reversed(range(len(shape['lods']))):
            p, n, uv, f, idx, w = g.read_lod_geom(raw, shape, j)
            f = f[np.any(f != 0, axis=1)]
            if not len(f):
                continue
            v = np.unique(f)
            if (not all(np.isfinite(a[v]).all() for a in (p, n, uv, w)) or
                    not np.allclose(w[v].sum(1), 1, atol=.005) or
                    (idx[v][w[v] > 0] >= len(palette)).any()):
                raise ValueError(f"{shape['name']} LOD{j}: invalid geometry or skinning")
            if j == 0:
                image = tex
                if '_Body__Mat_Body' in shape['name']:
                    image = np.array([[g.hosiery.LIGHTSKIN_RGB[code]]], 'u1')
                detail = None
                if sheer:
                    vb = shape['vb']
                    offset = vb['file_off'] + shape['lods'][0]['first_v']*vb['stride'] + vb['attrs']['_t0'][1]
                    tangent, sign = g.unpack_snorm10(np.ndarray(len(p), '<u4', raw, offset, (vb['stride'],)))
                    side = np.cross(n, tangent) * np.where(sign[:, None] == 3, -1., 1.)
                    detail = nm, gloss, tangent, side
                yield p, n, uv, f, image, detail


def view(parts, angle, width=640, height=800):
    # Draw opaque surfaces first, then composite the garment from back to front.
    s, c = np.sin(np.radians(angle)), np.cos(np.radians(angle))
    rot = np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]], 'f')
    out = np.full((2, height * width, 3), [30, 33, 40], 'f')
    depth = np.full(height * width, -np.inf, 'f')
    for p, n, uv, f, tex, detail in parts:
        xyz = p @ rot
        xy = xyz[:, :2] * [height / 1.65, -height / 1.65] + [width / 2, height * .95]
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
        if detail is not None:
            keep &= rgba[:, 3] > 0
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


def fit(code):
    body = 'CD_' + code
    if body not in g.PERSONAL - g.NATIVE:
        raise SystemExit('Expected a custom outfit ID, not a stock or native costume')
    work = Path(mkdtemp(prefix=f'fit-{code}-', dir='/tmp'))
    g.OUT_ROMFS = work / 'romfs'
    print(work, flush=True)
    donor = zstd.decompress((g.BASE_ROMFS/'Character/CD/023/CD_023.bfres.zst').read_bytes())
    binds = {name: g.get_bone_inv_bind(donor, name) for name in g.FOOT_CHAIN_NAMES}
    _, shoes, _ = g.patch_asset_table(binds)
    shoe = shoes[body]
    g.patch_female_cd_model(body, shoe=shoe)
    template, inv = g.build_ac024_foot_carrier_template(donor)
    g.write_skinned_ac_shoe('AC_'+shoe, template, inv, g.couture_shoes.build(g, shoe), g.make_shoe_atlas(shoe))
    keys = [body, 'AC_'+shoe, 'AC_'+g.fitted._ACCESSORIES[body]]
    parts = [part for key in keys for part in packed(key)]
    sheet = np.hstack([view(parts, angle) for angle in (0, 90, 180)])
    Image.fromarray(sheet).save(work / 'fit.png')
    print(*keys, work / 'fit.png')


if __name__ == '__main__':
    fit(sys.argv[1])
