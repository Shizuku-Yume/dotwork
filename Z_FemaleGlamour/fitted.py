"""Fitted two-piece textiles on the native transparent accessory pass."""
from functools import cache
from compression import zstd

import numpy as np
from PIL import Image

import couture_materials as cm
from couture_materials import _step, _bell, _mix
import hosiery
import pattern_cut
import underlayers
import veil


# Width of the central inset in mm and the two fabric densities.
_CUTS = {
    '023q': ('830', 'wrap',   21, .39, .53),
    '023y': ('831', 'flame',  10, .28, .38),
    '027':  ('832', 'lily',   36, .62, .55),
    '049':  ('833', 'sabre',  14, .27, .34),
    '049y': ('834', 'tango',  25, .36, .47),
    '090y': ('835', 'lunar',   9, .33, .40),
    '092':  ('836', 'sail',   29, .46, .58),
    '099':  ('837', 'glass',  32, .53, .63),
    '100':  ('838', 'coil',   35, .52, .60),
    '113':  ('839', 'plume',  17, .37, .44),
}
BY_MODEL = {'CD_' + code: spec[0] for code, spec in _CUTS.items()}


def _inset(cut, x, t):
    """Signed distance across the border of each satin inset, in mm."""
    u = abs(x)
    if cut == 'wrap':
        return 34 + 51*t - abs(x + 26 - 67*t)
    if cut == 'flame':
        return 31 + 37*t + 23*np.sin(5*t) - abs(u - 52*t)
    if cut == 'lily':
        return 54 + 26*np.sin(np.pi*t) - u
    if cut == 'sabre':
        return 27 + 32*t - abs(u - 77*t)
    if cut == 'tango':
        return 52 + 15*np.sin(np.pi*t) - abs(x + 52*t - 20)
    if cut == 'lunar':
        return 54 - np.hypot(x - 27, 73*(t - .5))
    if cut == 'sail':
        return 26 + 66*t - u
    if cut == 'glass':
        return 88 - 43*abs(2*t - 1) - u
    if cut == 'coil':
        return 57 - abs(x - 39*np.sin(5*t))
    if cut == 'plume':
        return 33 + 37*np.sin(2.7*t) - abs(u - 53*t)
    raise KeyError(cut)


def _separate(code, p, normal, cloth, height):
    """Move textile colour onto the transparent draw, retaining the lining below."""
    _, cut, width, top_density, low_density = _CUTS[code]
    top, bottom, waist = pattern_cut.edges(code, p)
    look = cm._LOOKS[code]
    x, y, z = p.T
    upper = y > 1.015
    t = np.clip((y-bottom)/(top-bottom), 0, 1)
    edge = np.minimum(top-y, y-bottom)
    facing = _inset(cut, x*1000, t)
    # A return at the edges keeps the tape opaque even at a grazing angle.
    tape = _step(.008-edge, .006)
    silk = _step(facing, 6.) * _step(z, .056)
    embroidery = _step(height-.25, .4)
    density = top_density + (1-top_density)*np.maximum(.83*silk, embroidery)
    alpha = np.maximum(tape, density)
    base = np.broadcast_to(np.asarray(cm.LIGHTSKIN_RGB[code], 'f'), cloth.shape).copy()
    facing_line = _bell(facing, 2.2)
    base = _mix(base, cm._rgb(look.lining), .68*silk + .25*facing_line)
    base *= (1-.13*_bell(edge-.006,.005))[:,None]
    yarn = _bell(facing-3, 1.65)
    lower = ~upper
    if lower.any():
        q = p[lower]
        leg = hosiery.shade(code, q, normal[lower]).astype('f')
        s = cm._Surface(q, np.full(q.shape, 140, 'u1'))
        tights = hosiery.LOOK[code].top is None
        if tights:
            leg, _ = underlayers._stocking(code, s, leg, waist[lower])
        opening, depth, back = underlayers._pattern(code, abs(s.x), s.y, s.z, waist[lower], tights)
        dist = np.minimum(opening, depth)
        covered = _step(dist-.001, .003)
        border = _step(.009-dist, .006)
        # A bias-cut satin gusset, a separate lace wing, then a rolled binding.
        inset = width - 1000*abs(s.x) + 15*back + 8*np.cos(52*depth)
        lining = _step(inset, 4.)
        cord = _bell(inset, 1.7)
        # The continuous base carries the softer inner folds; the embroidery
        # and opaque seam are on the second draw, not printed twice.
        u = abs(s.x)
        arc = _bell(depth-.031,.027)*_step(s.z-.016,.045)
        facing = _bell(u-.53*width*.001,.0045)*arc
        centre = _bell(u,.0035)*arc
        body = _mix(leg, cm._rgb(look.lining), (.40+.23*low_density)*lining)
        body *= (1-.24*centre+.12*facing)[:,None]
        base[lower] = _mix(cloth[lower], body, covered)
        alpha[lower] = covered*np.maximum(border, low_density + (1-low_density)*np.maximum(.42*lining, cord))
        yarn[lower] = cord
    outer = _mix(cloth.astype('f'), cm._rgb(look.trim), .76*yarn)
    return cm._bytes(base), np.column_stack((cm._bytes(outer), np.rint(255*alpha).astype('u1')))


def separate(code, indices, samples, gutter, rgb, height):
    # Use the CD UVs on both draws, including identical dilation across seams.
    pixels = np.zeros((2048*2048,4), 'u1')
    active = (samples[:,6]<.5) & (samples[:,1]>.725) & (samples[:,1]<1.345)
    rows = np.flatnonzero(active)
    for start in range(0, len(rows), 65536):
        part = rows[start:start+65536]
        dst = indices[part]
        q = samples[part]
        rgb[dst],pixels[dst] = _separate(code,q[:,:3],q[:,3:6],rgb[dst],height[dst])
    for dst,src in gutter:
        pixels[dst] = pixels[src]
    return Image.fromarray(pixels.reshape(2048,2048,4))


@cache
def _carrier(g):
    donor = zstd.decompress((g.BASE_ROMFS/'Character/CD/023/CD_023.bfres.zst').read_bytes())
    carrier, inv = g.build_ac024_foot_carrier_template(donor, full_leg=True)
    names, palette, _ = g.parse_bfres_all_lods(carrier)
    return carrier,inv,{names[palette[i]]:i for i in inv},veil.material(g)


def write(g, code, buf, chart):
    carrier,inv,slots,material = _carrier(g)
    names,palette,shapes = g.parse_bfres_all_lods(buf)
    dress = next(s for s in shapes if s['name'].endswith('_Dress__Mat_Dress'))
    skin = next(s for s in shapes if s['name'].endswith('_Body__Mat_Body'))
    lods = []
    for j in range(5):
        p,n,uv,f,i,w = g.read_lod_geom(buf,dress,j)
        body = g.read_lod_geom(buf,skin,j)[0]
        # Exclude the inward-facing return of the opaque binding. The exposed
        # surface uses the final packed joints, not re-interpolated weights.
        _,group = np.unique(np.vstack((p,body)),axis=0,return_inverse=True)
        wall = np.isin(group[:len(p)],group[len(p):])
        torso = (np.abs(p[f,0])<.18).all(1)
        f = f[torso & (p[f,1].max(1)>.755) & ~wall[f].any(1)]
        v,tri = np.unique(f,return_inverse=True)
        pos = p[v].copy()
        radial = pos.copy()
        radial[:,1] = 0
        radial[:,2] = 1.5*(radial[:,2]-.01)
        radial /= np.linalg.norm(radial,axis=1,keepdims=True)
        pos += .0018*radial
        joints = np.zeros_like(i[v])
        for k in np.unique(i[v][w[v]>0]):
            joints[i[v]==k] = slots[names[palette[k]]]
        lods.append((pos,n[v],uv[v],tri.reshape(-1,3),joints,w[v]))
    g.write_skinned_ac_shoe('AC_'+BY_MODEL['CD_'+code],carrier,inv,lods,chart,matb=material)
