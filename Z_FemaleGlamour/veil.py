"""Open-front organza wraps on the skinned skirt carrier, using AC_041's lace pass."""
from __future__ import annotations

from compression import zstd
import struct

import numpy as np
from PIL import Image

import skirt_panels as skirt
import bodice_art
import pattern_cut


_WRAPS = {code: ac for ac, codes in (
    ('880', '022 022e 022x 022y'),
    ('881', '031 031y 050'),
    ('882', '054 054y 097 097y 098 114'),
) for code in codes.split()}
BY_MODEL = {'CD_'+code: str(880+i) for i,code in enumerate(_WRAPS)}

# Ground, floss, highlight; embroidered repeats across the open arc.
_SILKS = {
    '880': ((34, 21, 44), (182, 110, 47), (255, 222, 134), 12),
    '881': ((129, 111, 187), (163, 180, 237), (242, 248, 255), 10),
    '882': ((93, 12, 39), (218, 52, 82), (255, 177, 162), 9),
}


def material(g) -> bytes:
    """Re-key the stock hat lace, including its transparent depth/outline passes.

    Both models use Chara/Dress_ColorMask and the same local BC, MU, NM
    bindings. Keep the carrier's FMAT key; only substitute the MATB record.
    """
    stock = zstd.decompress((g.BASE_ROMFS / 'Character/AC/041/AC_041.matb.zst').read_bytes())
    start = stock.index(b'Mat_Trans\0')
    if (struct.unpack_from('<II', stock) != (0x10002, 2)
            or stock[start+32:start+48].rstrip(b'\0') != b'Chara'
            or stock[start+48:start+80].rstrip(b'\0') != b'Dress_ColorMask'
            or struct.unpack_from('<4I', stock, start+80) != (6, 3, 1, 3)
            or struct.unpack_from('<16sI', stock, len(stock)-128) != (b'blend'.ljust(16, b'\0'), 2)):
        raise ValueError('Unexpected AC_041 lace material layout')
    # The lace is the final record. Preserve every parameter and option.
    mb = bytearray(struct.pack('<4sI32s', stock[:4], 1, b'Mat_Acc2') + stock[start+32:])
    g.matb_rename_and_fix_hashes(mb, 'AC_041', 'AC_024')
    return bytes(mb)


def _wrap(ac, level, tab):
    """Sweep one continuous, lined panel. No fabric bridges the moving knees."""
    cols, rows = ((88, 24), (72, 20), (54, 16), (38, 12), (24, 9))[level]
    u = np.linspace(0., 1., cols+1)
    # The pointed fronts rise towards the waistband; the open back scoop on
    # the red edition leaves only a yoke connecting the two side sashes.
    if ac == '880':
        angle = .32 + 5.25*u
        drop = .128 + .025*np.sin(angle) - .028*np.cos(2*np.pi*u)
        drop -= .036*skirt._smooth((-np.cos(angle)-.46)/.48)
    elif ac == '881':
        angle = .63 + 5.20*u
        drop = .135 + .012*np.cos(4*np.pi*u) - .022*np.sin(angle)
        drop -= .018*skirt._smooth((-np.cos(angle)-.57)/.4)
    else:
        angle = .71 + 4.86*u
        drop = .036 + .122*np.sin(angle)**4
    reaches = skirt._smooth(np.minimum(u, 1-u)/.135)
    repeats = _SILKS[ac][3]
    scallop = .005*np.cos(2*np.pi*repeats*u)
    drop = .029 + (drop - .029 - scallop)*reaches
    top = .950 + .010*np.sin(angle)**2
    t = np.tile(np.linspace(0., 1., rows), cols+1)
    y = np.repeat(top, rows) - np.repeat(drop, rows)*(1-t)
    a = np.repeat(angle, rows)
    u = np.repeat(u, rows)
    r, w, cx, cz = tab.sample(a, y)
    # Let each fold grow outwards from a fitted waist. The low LODs sweep
    # longer chords over the hip, so leave them more travel during a stride.
    fall = skirt._smooth((.954-y)/.13)
    flutes = .5 + .5*np.cos(2*np.pi*repeats*u + .8*(1-t))
    ease = .009 + (.014 + .012*flutes)*fall + (.0, .001, .003, .005, .009)[level]
    dx, dz = skirt._AR*np.sin(a), np.cos(a)
    p = np.column_stack((cx+(r+ease)*dx, y, cz+(r+ease)*dz))
    # Coarser body triangles bridge the thigh root with fewer twist weights.
    # Expand in front rather than widening the waist into the arms.
    travel = (.003, .004, .017, .018, .032)[level]
    p[:, 2] += travel*skirt._smooth(dz/.50)*skirt._smooth((.957-y)/.04)
    grid = np.arange(len(p)).reshape(-1, rows)
    lo, hi = grid[:-1, :-1], grid[1:, :-1]
    faces = np.stack((lo, hi, hi+1, lo, hi+1, lo+1), axis=-1).reshape(-1, 3)
    n = skirt._normals(p, faces)
    inner = p.copy()
    inner[:, 0] -= .0014*dx
    inner[:, 2] -= .0014*dz
    # Duplicate the rim vertices for the hard normal and a narrow facing
    # chart. Positions and weight rows still weld exactly to both surfaces.
    i, j = skirt._boundary(faces).T
    edge = np.column_stack((i, j, j+len(p), i+len(p))).ravel()
    shell = np.vstack((p, inner))
    rim = shell[edge]
    quad = np.arange(len(edge)).reshape(-1, 4)
    binding = quad[:, [1, 0, 3, 1, 3, 2]].reshape(-1, 3)
    pos = np.vstack((shell, rim))
    norm = np.vstack((n, -n, skirt._normals(rim, binding)))
    tris = np.vstack((faces, faces[:, ::-1]+len(p), binding+len(shell)))
    chart = np.column_stack((.02 + .96*u, .08 + .36*t))
    piping = np.tile(((.1, .02), (.13, .02), (.13, .04), (.1, .04)), (len(i), 1))
    uv = np.vstack((chart, chart + (0., .5), piping))
    # Prune after contour interpolation, before duplicating the lining.
    slots = np.argsort(-w, axis=1)[:, :4].astype('u1')
    weights = np.take_along_axis(w, slots, axis=1).astype('f')
    weights /= weights.sum(axis=1, keepdims=True)
    slots = np.where(weights > 0, slots, slots[:, :1])
    return (pos, norm, uv, tris, np.vstack((slots, slots, slots[edge % len(p)])),
            np.vstack((weights, weights, weights[edge % len(p)])))


def _atlas(ac):
    """Straight-alpha silk, openwork and raised threads, not skin premixes."""
    ground, floss, glint, count = _SILKS[ac]
    pixels = np.empty((1024, 1024, 4), 'u1')
    pixels[:] = (*floss, 216)
    u = np.clip(((np.arange(1024, dtype='f')+.5)/1024-.02)/.96, 0, 1)
    t = np.clip(((np.arange(64, 472, dtype='f')[:, None]+.5)/1024-.08)/.36, 0, 1)
    # Distances in horizontal repeat units. A little thread relief survives
    # the ASTC blocks, and the interior net thins out between the motifs.
    x = (u*count % 1) - .5
    wave = np.cos(2*np.pi*x)
    y = t*2.05
    scallop = .17 - .11*wave
    def stitch(d, width=.022):
        return np.clip((width+.014-np.abs(d))/.028, 0, 1)

    if ac == '880':
        # Fluted gold fans and a row of seed pearls.
        radius = np.hypot(x, y-.15)
        ray = np.arctan2(x, y-.15)
        fan = stitch(radius-.43-.035*np.cos(12*ray))
        spokes = stitch(np.sin(6*ray)*radius, .016)*(radius < .43)
        motif = np.maximum(fan, spokes)*(y > .15)
        motif = np.maximum(motif, stitch(np.hypot(x, y-.74), .048))
    elif ac == '881':
        # Six-petal silver blossoms; the curls meet at each repeat.
        radius = np.hypot(x, y-.50)
        petal = .225 + .125*np.cos(6*np.arctan2(x, y-.50))
        motif = np.maximum(stitch(radius-petal), stitch(radius, .066))
        motif = np.maximum(motif, stitch(y-.68-.23*wave, .016))
    else:
        # Twining rose stems, pointed leaves and double flower whorls.
        stem = y-.55-.16*np.sin(2*np.pi*x)
        leaf = np.hypot((np.abs(x)-.29)*1.7, (stem+.12)*.88)
        rose = np.hypot(x, y-.76) - .033*np.cos(5*np.arctan2(x, y-.76))
        motif = np.maximum.reduce((stitch(stem), stitch(leaf-.14),
                                   stitch(rose-.19), stitch(rose-.08)))

    rim = np.minimum(np.minimum(y, 2.05-y), np.minimum(u, 1-u)*count)
    border = np.maximum.reduce((stitch(rim, .036), stitch(rim-.09, .012),
                                stitch(y-scallop), stitch(y-1.88+.048*wave)))
    thread = np.maximum(motif, border)
    diamond = stitch((np.abs(x)*4+y*3) % 1-.5, .075)
    diamond = np.maximum(diamond, stitch((np.abs(x)*4-y*3) % 1-.5, .075))
    knots = stitch(np.hypot(x, y-1.57), .043)
    thread = np.maximum(thread, knots)
    weave = .5 + .5*np.cos(2*np.pi*u*count + .8*(1-t))
    gleam = .46 + .27*wave + .21*np.sin(19*y)
    silk = np.array(ground, 'f')*(.8 + .36*weave[..., None]) + 18*diamond[..., None]
    metallic = np.array(floss, 'f') + np.subtract(glint, floss)*gleam[..., None]
    rgb = silk + (metallic-silk)*thread[..., None]
    alpha = 38 + 26*weave + 29*diamond + 154*thread
    pixels[64:472, :, :3] = np.clip(rgb, 0, 255)
    pixels[64:472, :, 3] = np.clip(alpha, 0, 255)
    pixels[576:984, :, :3] = np.clip(rgb*.81, 0, 255)
    pixels[576:984, :, 3] = np.clip(alpha*.70, 0, 255)
    return Image.fromarray(pixels)


def _yoke_chart(code):
    """Fine mesh over satin. The front stays light enough to read the crest."""
    _,cut,_,base,silk,metal,_ = bodice_art._DESIGNS[code]
    ground,floss,thread = (bodice_art._rgb(c).astype('f') for c in (base,silk,metal))
    a = np.clip(((np.arange(1024,dtype='f')+.5)/1024-.025)/.95,0,1)*np.pi
    t = np.clip(((np.arange(696,1024,dtype='f')[:,None]+.5)/1024-.70)/.28,0,1)
    side = np.minimum(a,np.pi-a)
    column = side*(12+2*cut)
    scallop = .120+.056*np.cos(column)
    facing = np.minimum(t,1-t)
    edge = np.exp(-((facing-.027)/.015)**2)
    loop = np.exp(-((facing-scallop)/.011)**2)
    petals = np.hypot(1.15*np.sin(column), (facing-.11)/.060)
    lace = np.maximum(loop,np.exp(-((petals-.62)/.16)**2))
    # Bias net plus staggered seed stitches. Use a symmetric chart on each
    # side so the front and rear meridians never cross a wrap discontinuity.
    wave = 34*side
    net = np.minimum(abs(np.sin(wave+35*t)),abs(np.sin(wave-35*t)))
    net = np.clip((.26-net)/.20,0,1)
    beads = np.exp(-18*(np.sin(column)**2+np.sin(6*np.pi*t)**2))
    ornament = np.maximum(edge, lace, out=lace)
    np.maximum(ornament, beads, out=ornament)
    sheen = .5+.5*np.cos(8*a-3*t)
    rgb = ground+(floss-ground)*(.15+.22*sheen+.22*net)[:,:,None]
    rgb += (thread-rgb)*(.78*ornament)[:,:,None]
    alpha = 24+18*sheen+40*net+150*ornament+16*np.sin(a)**2
    pixels = np.empty((*alpha.shape,4),'u1')
    pixels[:,:,:3] = rgb
    pixels[:,:,3] = alpha
    return Image.fromarray(pixels)


def with_yoke(g, carrier, code, lods, image):
    """Share one attachment and transparency pass with the skirt or wrap.

    Read the finished bodice so that its tessellation and bone weights match
    even on the lowest LOD. The inside return at the binding stays opaque.
    """
    names, palette, _ = g.parse_bfres_all_lods(carrier)
    slots = {names[k]:i for i,k in enumerate(palette)}
    key = 'CD_'+code
    raw = zstd.decompress((g.OUT_ROMFS/f'Character/CD/{code}/{key}.bfres.zst').read_bytes())
    bones, indices, shapes = g.parse_bfres_all_lods(raw)
    body = next(s for s in shapes if s['name'].endswith('_Body__Mat_Body'))
    dress = next(s for s in shapes if s['name'].endswith('_Dress__Mat_Dress'))
    result = []
    for j,lower in enumerate(lods):
        p,n,_,f,ib,w = g.read_lod_geom(raw,dress,j)
        f = f[p[f,1].min(1)>1.02]
        skin = g.read_lod_geom(raw,body,j)[0]
        _,group = np.unique(np.vstack((p,skin)),axis=0,return_inverse=True)
        wall = np.isin(group[:len(p)],group[len(p):])
        f = f[~wall[f].any(1)]
        v,tri = np.unique(f,return_inverse=True)
        pos = p[v].copy()
        top, bottom, _ = pattern_cut.edges(code,pos)
        x,y,z = pos.T
        t = np.clip((y-bottom)/(top-bottom),0,1)
        a = np.arctan2(abs(x)*11/14,z)/np.pi
        uv = np.column_stack((.025+.95*a,.70+.28*t))
        radial = np.column_stack((x,np.zeros_like(y),1.5*(z-.01)))
        radial /= np.linalg.norm(radial,axis=1,keepdims=True)
        pos += .0022*radial
        bind = np.zeros_like(ib[v])
        for k in np.unique(ib[v][w[v]>0]):
            bind[ib[v]==k] = slots[bones[indices[k]]]
        lp,ln,lu,lf,li,lw = lower
        result.append((np.vstack((lp,pos)),np.vstack((ln,n[v])),
                       np.vstack((lu*(1.,.68),uv)),np.vstack((lf,tri.reshape(-1,3)+len(lp))),
                       np.vstack((li,bind)),np.vstack((lw,w[v]))))
    chart = Image.new('RGBA',(1024,1024))
    chart.paste(image.resize((1024,696),Image.Resampling.LANCZOS))
    chart.paste(_yoke_chart(code),(0,696))
    return result,chart


def build(g, carrier, inv, tabs):
    """Share the wrap cut, not the independently tailored upper surface."""
    lace = material(g)
    for ac in _SILKS:
        lods = [_wrap(ac, lv, tab) for lv, tab in enumerate(tabs)]
        image = _atlas(ac)
        for code,style in _WRAPS.items():
            if style==ac:
                layers,chart = with_yoke(g,carrier,code,lods,image)
                g.write_skinned_ac_shoe('AC_'+BY_MODEL['CD_'+code],carrier,inv,layers,chart,matb=lace)
