"""Independent, lined Bézier overskirts and shoulder drapes, in seam-to-hem order."""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw


# Samples across × along. Two skins and a bound perimeter cost 4*(cols*rows-1)
# triangles per piece, including the root seam, even at the last level.
_GRID = ((20, 10), (16, 8), (10, 7), (6, 6), (4, 4))
_SIZE = (1024, 512)
_PAD = 12  # texels extended in the binding colour on every side of an island


def _unit(v):
    lengths = np.linalg.norm(v, axis=-1, keepdims=True)
    if not np.all(lengths > 0):
        raise ValueError('Degenerate couture panel')
    return v / lengths


def _cloth(rows, u, v, pleats, bulge):
    """Sample in mm. Positive relief follows the patch, not a world axis."""
    a, b = 1-u, 1-v
    across = np.stack((a*a, 2*a*u, u*u), axis=1)
    along = np.stack((b**3, 3*b*b*v, 3*b*v*v, v**3), axis=1)
    p = np.einsum('ri,ijc,sj->rsc', along, np.asarray(rows, float), across)
    # Fade out only the transverse frequencies the coarser grid cannot resolve.
    # The smoothstep holds both the root position and its tangent on the seam.
    strength = np.clip((len(u)-1 - 2*pleats) / 2, 0., 1.)
    if pleats and bulge and strength:
        dv, du = np.gradient(p, axis=(0, 1))
        wave = np.sin(2*np.pi*pleats*u)
        rise = v*v*(3-2*v)
        p += (strength*bulge*rise[:, None]*wave)[..., None] * _unit(np.cross(du, dv))
    return p


def _topology(p):
    rows, cols = p.shape[:2]
    grid = np.arange(cols*rows).reshape(rows, cols)
    a = grid[:-1, :-1].ravel()
    b = a + 1
    c, d = b+cols, a+cols
    diag_ac = np.column_stack((a, b, c, a, c, d))
    diag_bd = np.column_stack((a, b, d, b, c, d))
    xyz = p.reshape(-1, 3)
    # Short diagonals avoid long sliver triangles on twisted flounces.
    prefer_ac = np.sum((xyz[a]-xyz[c])**2, 1) <= np.sum((xyz[b]-xyz[d])**2, 1)
    skin = np.where(prefer_ac[:, None], diag_ac, diag_bd).reshape(-1, 3)
    # One loop, corners included once. Every boundary edge is traversed
    # oppositely by its facing. Share indices: no coordinate weld required.
    rim = np.r_[grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]]
    nxt = np.roll(rim, -1)
    n = grid.size
    facing = np.column_stack((nxt, rim, rim+n, nxt, rim+n, nxt+n)).reshape(-1, 3)
    return np.vstack((skin, skin[:, ::-1]+n, facing))


def _normals(p, faces):
    """Angle weights keep the narrow binding rounded next to wide satin faces."""
    tri = p[faces]
    cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    normal = _unit(cross)
    area2 = np.linalg.norm(cross, axis=1)
    n = np.zeros_like(p)
    for j in range(3):
        a, b = tri[:, j-1]-tri[:, j], tri[:, (j+1) % 3]-tri[:, j]
        angle = np.arctan2(area2, np.sum(a*b, axis=1))
        np.add.at(n, faces[:, j], normal*angle[:, None])
    return _unit(n)


def _lined(net, u, v, pleats, bulge):
    # Offset the actual triangulation, not the smooth control surface. At
    # tight returns the two normals can point to opposite sides of a fold.
    count = 2*(len(u)-1)*(len(v)-1)
    for amount in (1., .72, .44, .24, .1, 0.):
        grid = _cloth(net, u, v, pleats, bulge*amount)
        topology = _topology(grid)
        face = topology[:count]
        p = grid.reshape(-1, 3)
        n = _normals(p, face)

        def normals(x):
            a,b,c = x[face].transpose(1,0,2)
            return _unit(np.cross(b-a, c-a))

        # Project each shared offset into the cone of its incident faces.
        ref = normals(p)
        for _ in range(10):
            d = np.einsum('ijk,ik->ij', n[face], ref)
            i,k = np.nonzero(d < .18)
            if not len(i):
                break
            np.add.at(n, face[i,k], ref[i]*(.20-d[i,k,None]))
            n = _unit(n)
        if np.einsum('ijk,ik->ij', n[face], ref).min() < .06:
            continue
        # Keep the requested pleat depth before reducing its amplitude.
        # Thin sharp folds only as far as the 0.1 mm weld grid permits.
        for half in (.60, .40, .26, .16, .11):
            outer, inner = p+half*n, p-half*n
            if all(np.einsum('ijk,ik->ij', n[face], normals(q)).min() > .04
                   for q in (outer, inner)):
                return np.vstack((outer,inner)), topology
    raise ValueError('Panel folds back through its lining')


def _islands(count):
    # Align island boundaries with 8x8 mip blocks. With 12 texels of bleed,
    # the UV edge samples exactly the centre of a solid binding at mip 3.
    cuts = [8*round(k*(_SIZE[0]//8)/count) for k in range(count+1)]
    return zip(cuts, cuts[1:])


def geometry(panels, level, slots):
    """Return positions (m), normals, UVs, faces, palette slots and weights."""
    cols, rows = _GRID[level]
    u = np.linspace(0., 1., cols)
    v = np.linspace(0., 1., rows)
    grid = np.stack(np.meshgrid(u, v), axis=-1).reshape(-1, 2)
    stride = 2*cols*rows
    triangles = []
    positions, islands, joints = [], [], []
    for panel, (left, right) in zip(panels, _islands(len(panels))):
        joint, _, _, _, _, pleats, bulge, net = panel
        pair, faces = _lined(net, u, v, pleats, bulge)
        triangles.append(faces+len(positions)*stride)
        positions.append(pair)
        # The lining reuses its own piece's motif. A two-texel turn-under
        # gives the facing nonzero UV area entirely inside the opaque binding.
        size = np.array((right-left, _SIZE[1]))
        for inset in (_PAD+.5, _PAD+2.5):
            islands.append(grid*(size-2*inset) + (left+inset, inset))
        joints.append(slots['Jnt_C_'+joint])

    pos = np.vstack(positions) * .001
    tri = np.vstack(triangles)
    uv = np.vstack(islands) / _SIZE
    indices = np.repeat(np.asarray(joints, np.uint8), stride)
    indices = np.repeat(indices[:, None], 4, axis=1)
    weights = np.zeros(indices.shape, dtype=np.float32)
    weights[:, 0] = 1
    return pos, _normals(pos, tri), uv, tri, indices, weights


# Embroidery is drawn on a 150 × 480 dressmaker's chart before resampling.
# Greys are thread coverage, not fixed colours. All styles take both dyes.
class _Needle:
    def __init__(self, width, height):
        self.scale = np.array((width/150, height/480)) * 3
        self.mask = Image.new('L', (3*width, 3*height))
        self.draw = ImageDraw.Draw(self.mask)

    def line(self, xy, tone=240, width=1):
        self.draw.line(list(map(tuple, np.asarray(xy)*self.scale)), tone,
                       max(1, round(3*width)), joint='curve')

    def fill(self, xy, tone):
        self.draw.polygon(list(map(tuple, np.asarray(xy)*self.scale)), tone)

    def leaf(self, base, tip, width, tone=200):
        # Two unequal edges give the embroidery a direction of growth.
        axis = np.subtract(tip, base)
        side = _unit(np.array([-axis[1], axis[0]]))
        t = np.linspace(0, 1, 15)[:, None]
        stem = base + t*axis
        petal = 4*t*(1-t)*width*side
        self.fill(np.vstack((stem+petal, (stem-.55*petal)[::-1])), tone)
        self.line(stem+.2*petal, 255, .65)


def _petal(pen):
    # Drooping iris sprays alternate sides of an undulating stem.
    y = np.linspace(30, 464, 120)

    def stem(t):
        return 75+21*np.sin(t*.031)

    pen.line(np.column_stack((stem(y), y)), 188, 1.6)
    for i, root in enumerate((95, 190, 292, 395)):
        sign = (-1)**i
        x = stem(root)
        pen.leaf((x, root), (x+sign*32, root-56), 6, 116)
        pen.leaf((x, root), (x-sign*38, root+34), 7, 150)
        for dx, dy in ((-36, -14), (31, -21), (12, -48), (-17, -37), (1, -27)):
            pen.leaf((x, root), (x+sign*dx, root+dy), 13, 156 if abs(dx) > 20 else 211)
        for dx in (-13, -4, 7):
            pen.leaf((x, root+3), (x+sign*dx, root-17), 2.8, 246)
    for x in (26, 75, 124):
        pen.leaf((x, 462), (x, 431), 8, 166)


def _plume(pen):
    # Curled rachis, individually swept barbs and breaks between vane groups.
    y = np.arange(34, 465)

    def shaft(t):
        return 72+18*np.sin(t*.013-1.2)

    pen.line(np.column_stack((shaft(y), y)), 240, 2.3)
    t = np.linspace(0, 1, 24)
    for j, root in enumerate(range(61, 441, 6)):
        reach = 45*np.sin(np.pi*(root-51)/393)**.76
        for sign in (-1, 1):
            if (j+3*sign) % 13 == 0:
                continue
            dy = (root-36)*.5 if root < 136 else 50+12*np.sin(j*.17+sign)
            v = root-dy*t**1.42
            u = shaft(v)+sign*reach*(1-(1-t)**1.75)
            barb = np.column_stack((u, v))
            pen.line(barb, 118+20*(j % 4), 2.9)
            pen.line(barb[:19], 208, .7)
    pen.leaf((shaft(76), 76), (shaft(28), 22), 7, 239)


def _brocade(pen):
    # Interlocking ogives with a three-part damask bud in each recess.
    for x in (37, 112):
        for root in range(-46, 560, 108):
            y = root+(54 if x > 75 else 0)
            for sign in (-1, 1):
                t = np.linspace(0, np.pi, 36)
                edge = np.column_stack((x+sign*35*np.sin(t)**1.7, y-54+108*t/np.pi))
                pen.line(edge, 124, 1.5)
                pen.leaf((x, y+16), (x+sign*19, y-5), 5, 151)
            pen.leaf((x, y+16), (x, y-34), 8, 197)
            pen.fill([(x-4, y+24), (x, y+18), (x+4, y+24), (x, y+31)], 247)


def _ribbon(pen):
    # Folded bias sash, pale selvedges and tiny alternating pick stitches.
    for k in range(-1, 3):
        y = 54 + 194*k
        pen.fill([(8, y), (142, y+117), (142, y+162), (8, y+40)], 110)
        pen.fill([(8, y+40), (142, y+162), (142, y+175), (8, y+45)], 49)
        pen.line([(8, y+6), (142, y+123)], 243, 1.7)
        pen.line([(8, y+35), (142, y+156)], 189, 1)
    # Gather under the centre stripe, with the reverse showing at the fold.
    for side in (-1, 1):
        a = 75+side*54
        b = 75+side*33
        pen.fill([(75, 218), (a, 182), (b, 246), (75, 230)], 87)
        pen.fill([(75, 224), (b, 246), (a, 252), (75, 234)], 180)
        pen.line([(75, 218), (a, 182), (b, 246)], 227, 1.4)
        pen.line([(75, 222), (b, 205)], 177, 1)
    pen.fill([(65, 216), (84, 212), (86, 235), (66, 238)], 230)
    for x in (12, 138):
        pen.line([(x, 0), (x, 480)], 229, 2.2)
        for y in range(10, 475, 9):
            pen.line([(x-2, y), (x+2, y+4)], 253, .85)


def _fan(pen):
    # Fold alternation, ribs, double scalloped leaf and pierced finials.
    apex = np.array((75, 16))
    tips = np.linspace(8, 142, 11)
    y = 457-.008*(tips-75)**2
    points = np.column_stack((tips, y))
    for k, (a, b) in enumerate(zip(points, points[1:])):
        if k % 2:
            pen.fill([apex, a, b], 54)
        t = np.linspace(0, 1, 25)[:, None]
        arc = a+(b-a)*t + np.sin(np.pi*t)*[0, 10]
        for r in (.69, .71, .91, 1.):
            pen.line(apex+(arc-apex)*r, 225, 1.2)
        pen.leaf(apex+((a+b)/2-apex)*.74, (a+b)/2, 3.5, 147)
    for p in points:
        pen.line([apex, p], 208, 1.35)


def _lace(pen):
    # Open net with embroidered fern leaves and a scalloped hem.
    for k in range(-6, 21):
        for sign in (-1, 1):
            pen.line([(0, 30*k), (150, 30*k+sign*180)], 87, .7)
    for x in range(15, 150, 30):
        pen.leaf((x, 449), (x, 348), 5, 128)
        for step in range(4):
            y = 437-step*16
            for sign in (-1, 1):
                pen.leaf((x, y), (x+sign*12, y-24), 2.8, 201)
        t = np.linspace(0, np.pi, 28)
        edge = np.column_stack((x-15*np.cos(t), 448+19*np.sin(t)))
        pen.line(edge, 249, 2.1)
        pen.line(edge-(0, 7), 160, .85)
        for p in edge[2::4]:
            pen.line([p, p+(0, 4)], 242, 1.2)


_MOTIFS = {'petal': _petal, 'plume': _plume, 'brocade': _brocade,
           'ribbon': _ribbon, 'fan': _fan, 'lace': _lace}


def chart(panels):
    """Paired colour and thread charts, with matching seam gutters."""
    atlas = Image.new('RGBA', _SIZE)
    stitches = np.zeros(_SIZE[::-1], 'u1')
    for panel, (left, right) in zip(panels, _islands(len(panels))):
        _, style, dye, trim, opacity, pleats, _, _ = panel
        width = right-left-2*_PAD
        height = _SIZE[1]-2*_PAD
        pen = _Needle(width, height)
        _MOTIFS[style](pen)
        mask = pen.mask.resize((width, height), Image.Resampling.LANCZOS)
        thread = np.asarray(mask, np.float32)/255
        y, x = np.indices((height, width), dtype=np.float32)
        edge = np.minimum(np.minimum(x, width-1-x), np.minimum(y, height-1-y))
        thread[edge < 5] = 1.
        thread[edge == 7] = .82
        u, v = x/(width-1), y/(height-1)
        phase = 2*np.pi*(u*max(pleats, 1)+.13*np.sin(v*5))
        light = .89 + .11*np.cos(phase) + .12*np.cos(phase+.65)**8
        pigment = np.array(list(bytes.fromhex(dye)), np.float32)
        silk = np.array(list(bytes.fromhex(trim)), np.float32)
        cloth = light[..., None]*pigment
        glint = .92+.14*np.sin(16*u+6*v)**4
        rgb = cloth+(silk*glint[..., None]-cloth)*thread[..., None]
        alpha = 255*(opacity+(1-opacity)*thread)
        rgba = np.dstack((rgb, alpha))
        # Extend, don't clear, the mip gutters. Alpha stays solid at the rim.
        rgba = np.pad(np.rint(rgba).clip(0, 255).astype(np.uint8),
                      ((_PAD, _PAD), (_PAD, _PAD), (0, 0)), mode='edge')
        atlas.paste(Image.fromarray(rgba), (left, 0))
        stitches[:, left:right] = np.pad(np.rint(thread*255).astype('u1'), _PAD, mode='edge')
    return atlas, Image.fromarray(stitches)
