"""Three garment layers, one transparent draw and one accessory slot."""
from functools import cache
from compression import zstd

import numpy as np
from PIL import Image

import couture_materials as cm
from couture_materials import _step, _bell, _mix
import couture_panels
import figure
import garden
import opera
import prism
import skirt_panels
import winds
import hosiery
import pattern_cut
import underlayers
import veil
import waist
import bias
import waist_fit


PANELS = opera.PANELS | garden.PANELS | winds.PANELS | prism.PANELS
BY_MODEL = {'CD_'+code: str(830+i) for i,code in enumerate(
    ('023q','023y','027','049','049y','090y','092','099','100','113'))}
ATELIER_ONLY = {'CD_033':'873', 'CD_036':'874', 'CD_044':'875'}
_ACCESSORIES = BY_MODEL | skirt_panels.BY_MODEL | veil.BY_MODEL | ATELIER_ONLY
_WAISTS = {code: module for module in (waist,bias) for code in module.CODES}

# Inset path, width in mm, ground opacity on top and bottom. Bindings and
# raised embroidery are denser than the ground and remain solid at the edge.
_CUTS = {
    '010': ('lily', 29,.46,.39), '021': ('glass',15,.31,.36),
    '021x': ('sail',34,.50,.28), '022': ('wrap',24,.37,.43),
    '022e': ('plume',30,.44,.35), '022x': ('lunar',13,.29,.33),
    '022y': ('tango',18,.33,.27), '023': ('flame',16,.39,.45),
    '023q': ('wrap',21,.39,.53), '023y': ('flame',10,.28,.38),
    '024': ('lily',35,.51,.42), '024y': ('coil',14,.35,.32),
    '025y': ('sail',28,.48,.44), '027': ('lily',36,.49,.41),
    '027y': ('tango',19,.35,.38), '031': ('plume',24,.39,.34),
    '031y': ('glass',20,.35,.40), '033y': ('sabre',11,.31,.33),
    '034': ('coil',23,.32,.38), '034y': ('lily',35,.47,.48),
    '036y': ('wrap',27,.45,.37), '037': ('plume',32,.48,.51),
    '037y': ('sail',25,.40,.34), '039y': ('glass',24,.41,.43),
    '041': ('lily',18,.33,.32), '044y': ('flame',16,.37,.29),
    '048y': ('lunar',23,.46,.38), '049': ('sabre',14,.27,.34),
    '049y': ('tango',25,.36,.47), '050': ('sail',22,.33,.41),
    '050y': ('lunar',16,.39,.31), '052': ('wrap',32,.48,.44),
    '052y': ('plume',24,.35,.36), '054': ('flame',12,.29,.35),
    '054y': ('tango',16,.42,.31), '090': ('plume',25,.42,.36),
    '090y': ('lunar',9,.33,.40), '091': ('wrap',29,.48,.42),
    '091y': ('lily',17,.36,.35), '092': ('sail',29,.46,.43),
    '092y': ('glass',21,.34,.35), '093': ('sabre',14,.32,.27),
    '093y': ('coil',27,.43,.36), '097': ('lunar',22,.37,.43),
    '097y': ('flame',11,.28,.32), '098': ('tango',20,.41,.35),
    '099': ('glass',32,.45,.49), '099y': ('sail',21,.36,.32),
    '100': ('coil',35,.38,.44), '107': ('sabre',14,.30,.32),
    '107q': ('wrap',24,.36,.39), '113': ('plume',17,.37,.44),
    '114': ('coil',13,.34,.28), '114y': ('lunar',21,.39,.41),
    '145': ('sabre',26,.41,.34), '163': ('lily',27,.45,.37),
}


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
    """Split the textile from the physical surface under it."""
    cut, width, top_density, low_density = _CUTS[code]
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
    density = top_density + (1-top_density)*np.maximum(.30*silk, .60*embroidery)
    alpha = np.maximum(tape, density)
    base = np.broadcast_to(np.asarray(cm.LIGHTSKIN_RGB[code], 'f'), cloth.shape).copy()
    facing_line = _bell(facing, 2.2)
    base = _mix(base, cm._rgb(look.lining), .14*silk + .18*facing_line)
    base *= (1-.13*_bell(edge-.006,.005))[:,None]
    # The turned-back binding has no overlying triangles.
    base = _mix(base, cloth, tape)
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
        # Paint the turned edge on the host, so the cut faces meet cloth
        # rather than exposing skin through a transparent silhouette pass.
        covered = _step(dist-.006, .004)
        border = _step(.009-dist, .006)
        # A bias-cut satin gusset, a separate lace wing, then a rolled binding.
        inset = width - 1000*abs(s.x) + 15*back + 8*np.cos(52*depth)
        lining = _step(inset, 4.)
        cord = _bell(inset, 1.7)
        body = _mix(leg, cm._rgb(look.lining), .14*lining)
        base[lower] = _mix(cloth[lower], body, covered)
        alpha[lower] = covered*np.maximum(border, low_density + (1-low_density)*np.maximum(.19*lining, .67*cord))
        yarn[lower] = cord
    # Keep the cloth relief separate from the body shaping below.
    stitches = np.maximum(yarn, embroidery) * np.minimum(1., alpha*2.)
    stitches[alpha < .5/255] = 0
    figure.shade(code, p, base, height)
    outer = _mix(cloth.astype('f'), cm._rgb(look.trim), .76*yarn)
    layer = np.column_stack((cm._bytes(outer), np.rint(255*alpha).astype('u1')))
    return cm._bytes(base), layer, np.rint(255*stitches).astype('u1')


def separate(code, indices, samples, gutter, rgb, height):
    # Use the CD UVs on both draws, including identical dilation across seams.
    pixels = np.zeros((2048*2048,4), 'u1')
    stitches = np.zeros(len(pixels), 'u1')
    active = (samples[:,6]<.5) & (samples[:,1]>.725) & (samples[:,1]<1.345)
    rows = np.flatnonzero(active)
    for start in range(0, len(rows), 65536):
        part = rows[start:start+65536]
        dst = indices[part]
        q = samples[part]
        relief = height[dst]
        rgb[dst],pixels[dst],stitches[dst] = _separate(code,q[:,:3],q[:,3:6],rgb[dst],relief)
        height[dst] = relief
    for dst,src in gutter:
        pixels[dst] = pixels[src]
        stitches[dst] = stitches[src]
    crop = (0,0,2048,1280)
    return (Image.fromarray(pixels.reshape(2048,2048,4)).crop(crop),
            Image.fromarray(stitches.reshape(2048,2048)).crop(crop))


@cache
def carrier(g):
    donor = zstd.decompress((g.BASE_ROMFS/'Character/CD/023/CD_023.bfres.zst').read_bytes())
    template, inv = g.build_ac024_foot_carrier_template(donor, full_leg=True)
    tabs, slots = skirt_panels.carrier_tables(g, template, inv)
    return template, inv, slots, tabs, veil.material(g), waist_fit.tables(g,slots)


def _join(parts):
    offset = 0
    faces = []
    for p,_,_,f,_,_ in parts:
        faces.append(f + offset)
        offset += len(p)
    p,n,uv,i,w = (np.vstack([part[k] for part in parts]) for k in (0,1,2,4,5))
    return p,n,uv,np.vstack(faces),i,w


def _lining(code, mesh, wall):
    """Cut the lower overlay to its fabric edge, not a horizontal thigh band."""
    p,_,_,f,_,_ = mesh
    f = f[(abs(p[f,0]) < .18).all(1) & ~wall[f].any(1)]
    upper = f[p[f,1].min(1) > 1.015]
    lower = f[(p[f,1].max(1) < 1.008) & (p[f,1].max(1) > .766)]
    tights = hosiery.LOOK[code].top is None

    def margin(q):
        x,y,z = q.T
        waist = pattern_cut.edges(code,q)[2]
        opening,depth,_ = underlayers._pattern(code,abs(x),y,z,waist,tights)
        return np.minimum(opening,depth)-.004

    v = np.unique(lower)
    d = np.zeros(len(p),p.dtype)
    d[v] = margin(p[v])
    mesh, sewn, _ = pattern_cut._split(mesh,lower,d,margin)
    return (*mesh[:3],np.vstack((upper,sewn)),*mesh[4:])


def write(g, code, buf, chart):
    template,inv,slots,tabs,material,sections = carrier(g)
    key = 'CD_'+code
    panels = PANELS[code]
    # The usable donor charts end at v=.593. Keep their gutters and spend
    # the remaining two quadrants on the skirt and free drapery respectively.
    atlas = Image.new('RGBA',(2048,1024))
    stitches = Image.new('L',(1024,256))

    def place(pair, x, y, w, h):
        colour, thread = pair
        atlas.paste(colour.resize((w,h),Image.Resampling.LANCZOS),(x,y))
        stitches.paste(thread.resize((w//2,h//4),Image.Resampling.LANCZOS),(x//2,y//4))

    place(chart,0,0,2048,512)
    skirt = None
    if key in skirt_panels.BY_MODEL:
        skirt,image = skirt_panels.piece(code,tabs,slots)
    elif key in veil.BY_MODEL:
        skirt,image = veil.piece(code,tabs,slots)
    if skirt is not None:
        place(image,0,512,1024,512)
    art = couture_panels.chart(panels)
    belt = _WAISTS.get(code)
    art_height = 304 if belt else 512
    place(art,1024,512,1024,art_height)
    if belt:
        place(belt.chart(code),1024,832,1024,192)
    names,palette,shapes = g.parse_bfres_all_lods(buf)
    dress = next(s for s in shapes if s['name'].endswith('_Dress__Mat_Dress'))
    skin = next(s for s in shapes if s['name'].endswith('_Body__Mat_Body'))
    lods = []
    shadows = []
    for j in range(5):
        mesh = g.read_lod_geom(buf,dress,j)
        p = mesh[0]
        body = g.read_lod_geom(buf,skin,j)[0]
        # Omit the folded side walls. Even fully clear triangles participate
        # in the accessory depth/outline pass and can mark the bare thighs.
        _,group = np.unique(np.vstack((p,body)),axis=0,return_inverse=True)
        wall = np.isin(group[:len(p)],group[len(p):])
        p,n,uv,f,i,w = _lining(code,mesh,wall)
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
        parts = [(pos,n[v],uv[v]*(1.,.8),tri.reshape(-1,3),joints,w[v])]
        if skirt is not None:
            p0,n0,u0,f0,i0,w0 = skirt[j]
            parts.append((p0,n0,u0*.5+(0.,.5),f0,i0,w0))
        p1,n1,u1,f1,i1,w1 = couture_panels.geometry(panels,j,slots)
        parts.append((p1,n1,u1*(.5,art_height/1024)+.5,f1,i1,w1))
        if belt:
            sample = waist_fit.sampler(code,j,sections[j])
            p2,n2,u2,f2,i2,w2 = belt.geometry(code,j,sample)
            parts.append((p2,n2,u2*(.5,.1875)+(.5,.8125),f2,i2,w2))
        # ShadowModel carries no UV. The CD already casts the body silhouette;
        # copying the fitted shell or lace would cast opaque wedges on the legs.
        if j >= 3:
            opaque_skirt = key in skirt_panels.BY_MODEL and code != '041'
            shadow_parts = parts[1:] if opaque_skirt else parts[1+int(skirt is not None):]
            shadows.append(_join(shadow_parts))
        lods.append(_join(parts))
    g.write_skinned_ac_shoe('AC_'+_ACCESSORIES[key],template,inv,lods,atlas,
                            matb=material,shadow_lods=shadows,cloth_maps=g._stitch_maps(stitches))
