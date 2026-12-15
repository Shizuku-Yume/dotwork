"""Open-front organza wraps on the skinned skirt carrier, using AC_041's lace pass."""
from __future__ import annotations

from compression import zstd
import struct

import numpy as np
from PIL import Image

import skirt_panels as skirt
import bodice_art
import pattern_cut


# Opening angles (right/left, degrees from the front) at waist and hem;
# (angle, drop in mm) cut-board marks; rounded or straight seams;
# number and bias of the radial pleats. The wearer’s left is 270°.
_WRAPS = {
    # 022: one broad left-hand gold fan.
    '022': ((31, 52), (48, 22),
            ((0, 24), (65, 30), (108, 41), (162, 49), (209, 69),
             (247, 134), (269, 150), (295, 116), (331, 38), (360, 25)),
            True, 9, .13),
    # 022e: two long rear points, separated by a high centre notch.
    '022e': ((23, 23), (55, 55),
             ((0, 29), (94, 42), (128, 67), (154, 151), (180, 51),
              (206, 150), (232, 64), (266, 40), (360, 29)),
             False, 5, -.10),
    # 022x: a short front and a rear screen of three feather tips.
    '022x': ((21, 20), (42, 39),
             ((0, 25), (82, 37), (112, 73), (142, 134), (160, 110),
              (179, 155), (198, 114), (219, 141), (250, 72), (294, 40), (360, 25)),
             False, 11, -.08),
    # 022y: the right fan hangs low; the opposite bias hem is high.
    '022y': ((37, 22), (25, 64),
             ((0, 27), (49, 52), (77, 112), (105, 132), (131, 106),
              (179, 75), (226, 39), (270, 27), (360, 23)),
             False, 8, .21),
    # 031: two small rounded petals, with a shallow back and front.
    '031': ((36, 36), (47, 47),
            ((0, 22), (57, 34), (76, 68), (98, 84), (125, 48), (180, 32),
             (235, 48), (262, 84), (284, 68), (303, 34), (360, 22)),
            True, 7, .06),
    # 031y: an offset iris, rising quickly into the short opposite side.
    '031y': ((49, 24), (62, 29),
             ((0, 25), (92, 40), (155, 52), (186, 75), (218, 130),
              (239, 156), (254, 118), (286, 52), (360, 27)),
             True, 4, -.18),
    # 050: a single pitching wave, with a tight reverse curve at its crest.
    '050': ((25, 51), (62, 37),
            ((0, 24), (70, 44), (98, 66), (125, 116), (146, 147),
             (159, 83), (178, 57), (208, 69), (250, 41), (360, 26)),
            True, 6, .29),
    # 054: one oblique cascade falls towards the left front corner.
    '054': ((41, 18), (65, 16),
            ((0, 23), (96, 27), (150, 39), (196, 54), (235, 76),
             (266, 105), (298, 153), (323, 116), (341, 44), (360, 25)),
            False, 10, -.27),
    # 054y: two rounded cup rims at different heights.
    '054y': ((29, 47), (43, 42),
             ((0, 25), (60, 49), (96, 133), (133, 81), (182, 43),
              (218, 51), (252, 94), (282, 61), (314, 27), (360, 24)),
             True, 8, .09),
    # 097: a single, narrow right quill, not a second rear tail.
    '097': ((17, 68), (39, 76),
            ((0, 23), (59, 30), (74, 75), (91, 142), (106, 79),
             (122, 35), (170, 34), (247, 29), (360, 22)),
            False, 5, .15),
    # 097y: the longer left crescent has an arcing rather than pointed hem.
    '097y': ((49, 29), (59, 45),
             ((0, 25), (101, 33), (152, 39), (188, 62), (216, 115),
              (238, 140), (258, 145), (281, 126), (301, 77), (360, 25)),
             True, 6, -.23),
    # 098: three successive points along a diagonal, cut into the cloth.
    '098': ((63, 23), (41, 61),
            ((0, 24), (84, 47), (110, 87), (130, 47), (159, 111),
             (182, 60), (213, 139), (236, 62), (271, 43), (360, 23)),
            False, 6, .24),
    # 114: a long, straight left-back bias blade with a short return edge.
    '114': ((24, 64), (22, 75),
            ((0, 25), (80, 33), (137, 36), (185, 44), (216, 86),
             (248, 149), (263, 45), (293, 26), (360, 22)),
            False, 3, -.25),
}
BY_MODEL = {'CD_'+code: str(880+i) for i,code in enumerate(_WRAPS)}

# Ground, floss, highlight and gauze repeat count. The cut and stitches are
# cut-board geometry and alpha respectively; dye is not the style selector.
_SILKS = {
    '022': ('22152c', 'b66e2f', 'ffde86', 18),
    '022e': ('301b3d', 'b28257', 'ffe9b1', 16),
    '022x': ('201e2b', '746b86', 'dfd5ee', 21),
    '022y': ('332132', 'ba7868', 'ffddaa', 17),
    '031': ('8173bb', 'b6b9ea', 'f2f8ff', 16),
    '031y': ('695389', 'b5a2dc', 'f8def8', 19),
    '050': ('173875', '3e80cb', 'bfeafb', 20),
    '054': ('5d0c27', 'd03b5b', 'ffb1a2', 17),
    '054y': ('60243d', 'c5687a', 'f9c7b3', 16),
    '097': ('222c3b', '668c99', 'dcf2e7', 20),
    '097y': ('34294a', '9d7eb1', 'f0dbf3', 18),
    '098': ('512d28', 'b28560', 'fee0a8', 16),
    '114': ('221f36', '817994', 'e9daf0', 23),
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


def _wrap(code, level, tab):
    """A continuous, lined cut with two open front edges and a closed facing."""
    cols, rows = ((88, 24), (72, 20), (54, 16), (38, 12), (24, 9))[level]
    waist, hem, outline, rounded, folds, bias = _WRAPS[code]
    degrees, depth = np.asarray(outline, dtype=float).T

    # Bias only the opening edges, leaving the sculpted inner marks above
    # their own hem points. A long tooth must not sweep into the next one.
    start, stop = hem[0], 360-hem[1]
    fixed = degrees[(degrees > max(waist[0], hem[0])) &
                    (degrees < 360-max(waist[1], hem[1]))]

    def opening_sweep(angles):
        right = np.maximum(fixed[0]-angles, 0.)/(fixed[0]-start)
        left = np.maximum(angles-fixed[-1], 0.)/(stop-fixed[-1])
        return right*(waist[0]-hem[0])+left*(hem[1]-waist[1])

    # Pin every cut-board mark into the hem. Divide each span using the
    # wider of its waist and hem lengths; a narrow hem opening can fan
    # into a much wider one at the waist.
    marks = np.r_[start, degrees[(degrees > start) & (degrees < stop)], stop]
    width = np.maximum(np.diff(marks), np.diff(marks+opening_sweep(marks)))
    shares = width/width.sum()*(cols+1-len(marks))
    spans = shares.astype(int)+1
    spare = cols-spans.sum()
    spans[np.argsort(-(shares-np.floor(shares)), kind='stable')[:spare]] += 1
    hem_angle = np.r_[np.concatenate([
        np.linspace(left, right, n, endpoint=False)
        for left, right, n in zip(marks[:-1], marks[1:], spans)
    ]), stop]
    u = ((hem_angle-start)/(stop-start))[:, None]
    t = np.linspace(0., 1., rows)[None, :]
    angle = hem_angle[:, None]+opening_sweep(hem_angle)[:, None]*t
    band = np.searchsorted(degrees, angle)-1
    mix = (angle-degrees[band])/(degrees[band+1]-degrees[band])
    if rounded:
        mix = skirt._smooth(mix)
    drop = .001*(depth[band]+(depth[band+1]-depth[band])*mix)
    a = np.deg2rad(angle)
    top = .950+.010*np.sin(a)**2
    y = (top-drop*(1-t)).ravel()
    a = a.ravel()
    # Solely outward drape and forward-biased stride room. Apply both along
    # the sampled elliptical ray so the two plies share the same projection.
    r, w, cx, cz = tab.sample(a, y)
    dx, dz = skirt._AR*np.sin(a), np.cos(a)
    fall = skirt._smooth((.954-y)/.13)
    flutes = (.5+.5*np.cos(2*np.pi*folds*(u+bias*(1-t)**2))).ravel()
    ease = .009+(.014+.012*flutes)*fall+(0., .001, .003, .005, .009)[level]
    travel = (.003, .004, .017, .018, .032)[level]
    ease += travel*skirt._smooth(dz/.50)*skirt._smooth((.957-y)/.04)
    grid = np.arange(len(a)).reshape(-1, rows)
    lo, hi = grid[:-1, :-1], grid[1:, :-1]
    faces = np.stack((lo, hi, hi+1, lo, hi+1, lo+1), axis=-1).reshape(-1, 3)
    # The lining clears by its straight chord, not its vertices alone.
    # Allow for the widest incident face after the bias seams open out.
    half_chord = np.zeros_like(a)
    np.maximum.at(half_chord, faces.ravel(), np.repeat(.5*np.ptp(a[faces], axis=1), 3))
    ease += (r+ease-.0014)*(1/np.cos(half_chord)-1)
    p = np.column_stack((cx+(r+ease)*dx, y, cz+(r+ease)*dz))
    n = skirt._normals(p, faces)
    inner = np.column_stack((cx+(r+ease-.0014)*dx, y, cz+(r+ease-.0014)*dz))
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
    chart = np.column_stack((.02+.96*np.repeat(u.ravel(), rows),
                             .08+.36*np.tile(t.ravel(), cols+1)))
    piping = np.tile(((.1, .02), (.13, .02), (.13, .04), (.1, .04)), (len(i), 1))
    uv = np.vstack((chart, chart + (0., .5), piping))
    # Prune after contour interpolation, before duplicating the lining.
    slots = np.argsort(-w, axis=1)[:, :4].astype('u1')
    weights = np.take_along_axis(w, slots, axis=1).astype('f')
    weights /= weights.sum(axis=1, keepdims=True)
    slots = np.where(weights > 0, slots, slots[:, :1])
    return (pos, norm, uv, tris, np.vstack((slots, slots, slots[edge % len(p)])),
            np.vstack((weights, weights, weights[edge % len(p)])))


def _atlas(code):
    """Straight-alpha organza with cut-specific openwork and embroidery."""
    base, thread_rgb, shine, count = _SILKS[code]
    ground, floss, glint = (np.array(list(bytes.fromhex(rgb)), 'f')
                           for rgb in (base, thread_rgb, shine))
    pixels = np.empty((1024, 1024, 4), 'u1')
    pixels[:] = (*floss, 216)
    u = np.clip(((np.arange(1024, dtype='f')+.5)/1024-.02)/.96, 0, 1)
    t = np.clip(((np.arange(64, 472, dtype='f')[:, None]+.5)/1024-.08)/.36, 0, 1)

    def stitch(distance, width=.022):
        return np.clip((width+.009-np.abs(distance))/.018, 0, 1)

    def fan(at, apex, width, height, ribs, lean):
        y = (apex-t)/height
        x = (u-at)/width-lean*y
        r, ray = np.hypot(x, y), np.arctan2(x, y)
        ribs = stitch(np.sin(ribs*ray)*r, .017)*(r < .95)
        lip = stitch(r-.94-.055*np.cos(9*ray), .035)
        return np.maximum(ribs, lip)*(y > .04)*(np.abs(ray) < 1.13)

    def feather(at, tilt, width, low, high):
        y = (t-low)/(high-low)
        x = (u-at-tilt*y)/width
        span = np.clip(y, 0, 1)
        edge = (4*span*(1-span))**.75
        shaft = stitch(x, .085)
        barbs = stitch(np.sin(7*np.pi*(y-.24*np.abs(x))), .19)
        return np.maximum(shaft, barbs)*(np.abs(x) < edge)*(y > 0)*(y < 1)

    if code == '022':
        # The ribs open into one gilded pleat fan over the long left panel.
        motif = fan(.78, .81, .22, .73, 8, -.16)
    elif code == '022e':
        # Two pointed, double-couched rear tails; open centre remains plain.
        motif = np.maximum.reduce([
            stitch(t-.13-.57*np.abs((u-c)/.110)-bend, .030)
            * (np.abs(u-c) < .106) * (t < .86)
            for c in (.405, .595) for bend in (0., .125)
        ])
    elif code == '022x':
        motif = np.maximum.reduce([
            feather(c, shift, .047, low, .89)
            for c, shift, low in ((.32, .12, .24), (.43, .064, .15),
                                  (.50, 0., .10), (.57, -.064, .15), (.68, -.12, .24))
        ])
    elif code == '022y':
        # An oblique, combed fan with the point above the high-short side.
        motif = fan(.36, .78, .31, .77, 6, -.54)
        motif = np.maximum(motif, stitch(t-.82+.41*u, .018)*(u > .47))
    elif code == '031':
        # Two paired rosettes: petal outlines, seed centres and no solid fill.
        blooms = []
        for c in (.211, .786):
            x, y = (u-c)/.13, (t-.40)/.30
            r = np.hypot(x, y)
            lip = .71+.17*np.cos(6*np.arctan2(x, y))
            blooms.append(np.maximum(stitch(r-lip, .045), stitch(r-.15, .065)))
        motif = np.maximum.reduce(blooms)
    elif code == '031y':
        # One long iris, sewn from tapered nested lobes and a parted stem.
        x, y = (u-.616+.073*t)/.156, (t-.49)/.389
        stem = stitch(x-.12*np.sin(3*y), .050)*(abs(y) < 1.12)
        tips = np.maximum.reduce([
            stitch(np.hypot(x+d-.20*y, (y+h)*1.25)-.61, .043)
            for d, h in ((-.33, .01), (.34, .07), (-.04, -.34))
        ])
        motif = np.maximum(stem, tips)
    elif code == '050':
        # A single rolled crest. The offset dash follows its foam, not another wave.
        x, y = (u-.31)/.245, (t-.45)/.42
        r, turn = np.hypot(x, y), np.mod(np.arctan2(y, x)+4.9, 2*np.pi)
        spiral = .14+.115*turn
        motif = np.maximum(stitch(r-spiral, .044),
                           stitch(r-spiral-.113, .021)*(turn > 1.1))
    elif code == '054':
        # Slanted liquid lines and the round end of the longest hanging drop.
        drift = t-.13-2.12*(u-.73)-.052*np.sin(8*u)
        r = np.hypot((u-.848)/.051, (t-.21)/.165)
        motif = np.maximum.reduce([stitch(drift-d, .024)*(u > .575)*(u < .95)
                                   for d in (-.02, .15, .32)] + [stitch(r-.60, .071)])
    elif code == '054y':
        # Contrasting sizes and heights, with paired parallel cup seams.
        motif = np.maximum.reduce([
            stitch(np.hypot((u-at)/width, (t-y)/height)-rad, .038)*(t < y)
            for at, y, width, height in ((.23, .63, .184, .51), (.758, .80, .174, .35))
            for rad in (.73, .93)
        ])
    elif code == '097':
        motif = feather(.168, .09, .094, .09, .93)
    elif code == '097y':
        # Couched crescent with a single short interior echo.
        x, y = (u-.71)/.233, (t-.50)/.44
        outer = np.hypot(x, y)
        inner = np.hypot(x-.31, y+.35)
        motif = np.maximum(stitch(outer-.91, .037)*(inner > .76),
                           stitch(inner-.76, .037)*(outer < .91))
    elif code == '098':
        # Each descending hem tooth has its own chevron and twisted end.
        motif = np.maximum.reduce([
            stitch(t-step-.70*abs((u-c)/.12), .025)*(abs(u-c) < .110)
            for c, step in ((.238, .38), (.437, .28), (.645, .18))
        ])
    elif code == '114':
        # A narrow, straight bias blade, pinched at its returning diagonal.
        x = (u-.792+.081*t)/.124
        taper = np.minimum(1.12*t, .59*(1-t))
        motif = np.maximum(stitch(abs(x)-taper, .075), stitch(x, .038))*(t < .91)

    # Net diamonds have actual open cells. Opaque floss follows the motif
    # and the bound perimeter, while the facing and lining keep their charts.
    warp = np.abs(np.sin(np.pi*(u*count+7*t)))
    weft = np.abs(np.sin(np.pi*(u*count-7*t)))
    yarn = np.clip((.36-np.minimum(warp, weft))/.36, 0, 1)
    rim = np.minimum(np.minimum(t, 1-t), 3.7*np.minimum(u, 1-u))
    border = np.maximum(stitch(rim, .010), stitch(rim-.036, .006))
    thread = np.maximum(motif, border)
    sheen = .5+.5*np.cos(2*np.pi*(u*count-1.3*t))
    silk = ground*(.88+.25*sheen[..., None])+13*yarn[..., None]
    embroidery = floss+(glint-floss)*(.36+.52*sheen[..., None])
    rgb = silk+(embroidery-silk)*thread[..., None]
    alpha = np.where((warp > .72) & (weft > .72), 0., 17+41*yarn)
    alpha = np.rint(alpha+(228-alpha)*thread).astype('u1')
    pixels[64:472, :, :3] = np.clip(rgb, 0, 255)
    pixels[64:472, :, 3] = alpha
    pixels[576:984, :, :3] = np.clip(rgb*.81, 0, 255)
    # Round seven tenths once in byte space so a clear cell stays clear
    # and a one-count filament does not disappear from the lining.
    pixels[576:984, :, 3] = (7*alpha.astype('u2')+5)//10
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
        f = f[(p[f,1].min(1)>1.02) & (abs(p[f,0]).max(1)<.18)]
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
    """Build each cut and bind it to its unchanged per-edition yoke and AC."""
    lace = material(g)
    for model, ac in BY_MODEL.items():
        code = model.removeprefix('CD_')
        lods = [_wrap(code, lv, tab) for lv, tab in enumerate(tabs)]
        layers, chart = with_yoke(g, carrier, code, lods, _atlas(code))
        g.write_skinned_ac_shoe('AC_'+ac, carrier, inv, layers, chart, matb=lace)
