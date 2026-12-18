"""Closed court shoes, ribbon shoes, lace-up boots. Last dimensions are in mm."""
import math

import numpy as np


TALL_BOOTS = {'928', '966', '968'}
MID_BOOTS = {'924', '952', '956', '964', '972'}
BOOT_DETAILS = {'948','950','964','966','968','970','972','976'}
BOOT_CODES = TALL_BOOTS | MID_BOOTS | BOOT_DETAILS | {'918', '926', '942', '960'}
ROUND_TOES = {'916', '922', '930', '934', '938', '944', '946', '950', '958', '960', '974'}
HEEL_RISE = 0.034


def cover_height(code):
    if code in TALL_BOOTS:
        return .434
    if code in MID_BOOTS:
        return .276
    if code == '926':
        return .134
    return .166 if code in BOOT_CODES else 0.


def raise_arch(p, normals=None, tangents=None):
    """Pitch shoes, socks and feet together. Leave the forefoot and shin fixed.

    The surface transform is a vertical shear. Use its Jacobian for tangents
    and the inverse transpose for normals; keep skin weights in bind space.
    """
    y, z = p[:, 1], p[:, 2]
    u = np.clip((0.077 - z) / 0.104, 0, 1)
    v = np.clip((0.245 - y) / 0.144, 0, 1)
    arch = u*u*(3 - 2*u)
    fade = v*v*(3 - 2*v)
    if normals is not None:
        dy = 1 - HEEL_RISE * arch * 6*v*(1-v) / 0.144
        dz = -HEEL_RISE * fade * 6*u*(1-u) / 0.104
        normals[:, 1] /= dy
        normals[:, 2] -= normals[:, 1] * dz
        normals[:] = _normalize(normals)
        if tangents is not None:
            tangents[:, 1] = tangents[:, 1]*dy + tangents[:, 2]*dz
            tangents[:] = _normalize(tangents)
    y += HEEL_RISE * arch * fade


def _normalize(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8)


class Last:
    def __init__(self, level):
        self.level = level
        self.points = []
        self.faces = []
        self.regions = []

    def row(self, points):
        start = len(self.points)
        self.points.extend(points)
        return list(range(start, len(self.points)))

    def face(self, a, b, c, region):
        self.faces.append((a, b, c))
        self.regions.append(region)

    def join(self, a, b, region):
        """Stitch indexed rows; shared ends form triangles, not collapsed quads."""
        for x, y, z, w in zip(a, b, b[1:], a[1:]):
            if x != y:
                self.face(x, y, z, region)
            if z != w:
                self.face(x, z, w, region)

    def loop(self, a, b, region, returning=False):
        # Across close-fitting surfaces the two walls must share a diagonal.
        # Reversing the walk to come back down reverses the diagonal as well.
        if returning:
            for x, y, z, w in zip(a, b, b[1:]+b[:1], a[1:]+a[:1]):
                self.face(x, y, w, region)
                self.face(y, z, w, region)
        else:
            self.join(a + a[:1], b + b[:1], region)

    def grid(self, rows, region, reverse=False):
        grid = np.asarray(rows, np.float32)
        i = len(self.points)
        self.points.extend(grid.reshape(-1, 3))
        n, m = grid.shape[:2]
        for r in range(n - 1):
            for c in range(m - 1):
                a = i + r*m + c
                b, d = a+m, a+1
                if reverse:
                    b, d = d, b
                self.faces.extend(((a, b, a+m+1), (a, a+m+1, d)))
                self.regions.extend((region, region))

    def ribbon(self, path, width, axis, region):
        """Two-sided cut ribbon with an explicit width vector at each sample."""
        p = np.asarray(path, np.float32)
        v = _normalize(np.asarray(axis, np.float32)) * (width / 2)
        rows = np.stack((p-v, p+v), axis=1)
        self.grid(rows, region)
        self.grid(rows, region, True)

    def jewel(self, center, radius, region=2):
        # Faceted marquise with the long axis pointing down the vamp.
        center = np.asarray(center)
        x, y, z = np.diag(radius)
        ring = [x, y, -x, -y, x]
        for i in range(4):
            self.grid([[center+ring[i], center+z], [center-z, center+ring[i+1]]], region)

    def side(self, g, side):
        p = np.asarray(self.points, np.float32) * 0.001
        i = np.asarray(self.faces, np.int64)
        if side == 'R':
            p[:, 0] *= -1
            i = i[:, ::-1]
        a, b, c = p[i].transpose(1, 0, 2)
        fn = np.cross(b-a, c-a)
        use = np.linalg.norm(fn, axis=1) > 1e-10
        i = i[use]
        n = np.zeros_like(p)
        for k in range(3):
            np.add.at(n, i[:, k], _normalize(fn[use]))
        ib, wb = g.skin_weights_for_pos(p, side)
        raise_arch(p, n)
        return g.split_vertices_by_region(p, _normalize(n), i, ib, wb,
                                          np.asarray(self.regions, np.int32)[use], g.region_uv)


def _join(parts):
    offsets = np.cumsum([0] + [len(p[0]) for p in parts[:-1]])
    return tuple(np.concatenate([p[k] + off if k == 3 else p[k] for p, off in zip(parts, offsets)])
                 for k in range(6))


# Longitudinal stations: depth, centre X, half width, sole height,
# crown height, throat half angle, rim height. The toe closes ahead of the
# original forefoot cut. The throat is shared with the lining or the shaft.
_PROFILE = [
    (-69, 87,  1, 54, 94,  0, 94), (-65, 87, 19, 51, 95, 48, 94),
    (-56, 87, 30, 47, 94, 65, 89), (-42, 87, 36, 42, 92, 75, 79),
    (-22, 86, 37, 38, 85, 81, 68), ( -2, 86, 38, 32, 77, 84, 58),
    ( 18, 86, 39, 24, 72, 82, 47), ( 38, 86, 43, 14, 64, 80, 37),
    ( 55, 85, 46,  5, 60, 74, 33), ( 68, 85, 46,  1, 56, 60, 37),
    ( 77, 85, 46,  0, 52, 41, 43), ( 83, 84, 45,  0, 48, 20, 46),
    ( 87, 84, 44,  0, 46,  0, 46), (100, 83, 42,  0, 44,  0, 44),
    (117, 82, 36,  0, 40,  0, 40), (136, 81, 27,  2, 34,  0, 34),
    (157, 80, 15,  6, 26,  0, 26), (174, 79,  6, 10, 20,  0, 20),
    (180, 79,  1, 12, 18,  0, 18),
]


def _sample(knots, at):
    """Monotone cubic through the last's landmarks, including flat tangents at extrema."""
    t, values = knots[:, 0], knots[:, 1:]
    slope = np.diff(values, axis=0) / np.diff(t)[:, None]
    a, b = slope[:-1], slope[1:]
    d = np.zeros_like(values)
    np.divide(2*a*b, a+b, where=a*b > 0, out=d[1:-1])
    d[0] = slope[0]
    at = np.clip(at, t[0], t[-1])
    i = np.searchsorted(t[1:-1], at)
    h = (t[i+1] - t[i])[:, None]
    u = (at - t[i])[:, None] / h
    return ((1-u)**2 * ((1+2*u)*values[i] + u*h*d[i])
            + u**2 * ((3-2*u)*values[i+1] - (1-u)*h*d[i+1]))


def _cuff(code, angle):
    if code in TALL_BOOTS:
        y = 479
    elif code in MID_BOOTS:
        y = 365
    else:
        y = 194 if code == '926' else 235
    if code in ('966', '972', '948'):
        return y + 9*np.cos(3*angle)
    if code in ('968', '964', '976'):
        # A smooth side crest; the back seam stays at full height.
        return y + 16*np.sin(angle)**2 + 3*(1-np.cos(angle))
    return y + (8 if code in MID_BOOTS else 9)*np.cos(2*angle)


def cuff_height(code):
    """Minimum height of the folded boot opening, in metres before arch lift."""
    return float(_cuff(code, np.array([0, np.pi/2, np.pi])).min()) / 1000


def _profiles(code):
    # Height, centre x/z and outer radii. The collar follows the terminal
    # section vertically so that a scallop doesn't also cut into the calf.
    last = cuff_height(code)*1000 - 7
    rows = [(88, 86, -8, 39, 61), (104, 86, -14, 38, 53.5), (117, 86, -19, 36, 46)]
    if code in MID_BOOTS:
        rows.extend([(150,88,-20,34,40), (216,90,-23,35,42),
                     (284,92,-25,44,51), (last,94,-29,55,65)])
    elif code == '926':
        rows.extend([(144,86,-19,34,43), (last,89,-23,35,46)])
    elif code in TALL_BOOTS:
        rows.extend([(149,88,-20,33,41), (190,90,-21,33,40), (235,92,-23,36,42),
                     (305,93,-24,40,48), (358,94,-27,43,53), (400,95,-36,46,61),
                     (438,95,-33,47,62), (last,93,-24,49,63)])
    else:
        rows.extend([(149,88,-20,33,41), (190,90,-21,33,40), (last,92,-23,36,42)])
    return np.asarray(rows, float)


def shaft_profile(code, y):
    """Positive-X boot's outer (cx, cz, rx, rz); input and output in pre-lift metres."""
    return tuple((_sample(_profiles(code), np.asarray(y)*1000) / 1000).T)


def _pump(m, code):
    # Each side is a continuous loft from the edge of the sole to the throat.
    # The softer ivory style has a shorter almond toe; the others taper to a point.
    stations = np.array(_PROFILE, dtype=float)
    if code in ('912', '936', '942', '948', '954', '956', '970', '972'):
        stations[-4:, 0] = [134, 147, 155, 158]
        stations[-4:, 2] = [32, 23, 13, 1]
    if code in ROUND_TOES:
        stations[-4:, 0] = [129, 141, 148, 151]
        stations[-4:, 2] = [35, 29, 19, 1]
        stations[-4:, 6] = [39, 35, 29, 22]
    if code == '934':
        stations[-5:, 6] += [4, 5, 5, 4, 3]
    elif code == '938':
        stations[-4:, 0] += [3, 4, 4, 4]
        stations[6:11, 6] += [4, 6, 7, 6, 4]
    elif code == '944':
        stations[-4:, 2] = [35, 32, 24, 1]
        stations[5:12, 6] += [7, 11, 14, 16, 15, 11, 6]
    elif code == '940':
        stations[0:5, 6] += [19, 17, 13, 9, 5]
    if code in ('946','958','974'):
        stations[6:12, 6] += [4, 6, 8, 8, 5, 3]
    if code in ('954','962'):
        stations[2:7, 6] += [13, 11, 6, 2, 0]
    if code in ('950','960'):
        stations[-4:, 2] = [36, 31, 20, 1]
        stations[-4:, 0] += [4, 5, 6, 6]
    if code == '932':
        stations[8:13, 6] += [6, 10, 8, 2, -2]
    if code in ('910', '914'):
        stations[3:9, 6] -= [3, 8, 11, 10, 7, 3]
    if code == '920':
        stations[:6, 6] += [13, 12, 8, 5, 2, 0]
    # A continuous vamp sits over the whole forefoot. Straps and bows are
    # decoration only; even the coarsest LOD closes before the toe joint.
    stations[:,5] = np.minimum(stations[:,5],np.interp(stations[:,0],[18,38,55,68],[82,55,25,0]))
    stations[:,6] = np.maximum(stations[:,6],np.interp(stations[:,0],[0,38,55,68,87,117,180],[0,64,59,54,46,40,18]))
    thickness = 14 if code in ('934', '950', '958') else (9 if code in ROUND_TOES else 5)
    stations[:, 6] = np.maximum(stations[:, 6], stations[:, 3] + thickness + 2)

    # The opening actually ends at z=68. Beyond it, both halves of the vamp
    # share a single crown vertex. Keep the heel socket shoulders at every LOD.
    count = (22, 18, 12, 8, 6)[m.level]
    neck = np.linspace(0, 9, count+1)
    for k in (1, 4):
        neck[np.argmin(abs(neck-k))] = k
    toe = np.linspace(9, 18, (24, 19, 13, 8, 6)[m.level])[1:]
    stations = _sample(np.column_stack((np.arange(len(stations)), stations)), np.r_[neck, toe])
    steps = (10, 8, 6, 4, 3)[m.level]
    cross, seat = [], []
    for z, x, w, base, _, angle, rim in stations:
        # Walk the entire section clockwise, lip to lip, including the welt.
        a = math.radians(angle)
        theta = np.linspace(a, math.pi/2, steps+1)
        dx = w*np.sin(theta)
        y = base+thickness + (rim-base-thickness)*np.cos(theta)/math.cos(a)
        right = list(zip(x+dx, y, [z]*len(y)))
        left = list(zip(x-dx[::-1], y[::-1], [z]*len(y)))
        sole = [(x+w*.94, base, z), (x-w*.94, base, z)]
        row = m.row(right + sole + (left if angle else left[:-1]))
        if not angle:
            row.append(row[0])
        cross.append(row)
        if -65 <= z <= -22:
            seat.append(row[steps+1:steps+3])

    for j, (a, b) in enumerate(zip(cross, cross[1:])):
        m.join(a[:steps+1], b[:steps+1], 0)
        m.join(a[steps:steps+2], b[steps:steps+2], 1)
        if not -65 <= stations[j, 0] < -22:
            m.join(a[steps+1:steps+3], b[steps+1:steps+3], 1)
        m.join(a[steps+2:steps+4], b[steps+2:steps+4], 1)
        m.join(a[steps+3:], b[steps+3:], 0)
    m.seat = [r for r, l in seat] + [l for r, l in reversed(seat)]

    # Close the exact curved section, not a rectangle intersecting its sides.
    for j in (0, -1):
        z, x, _, base, _, _, rim = stations[j]
        centre, = m.row([(x, (base+rim)/2, z)])
        cap = cross[j] if j == 0 else cross[j][::-1]
        for a, b in zip(cap, cap[1:]):
            m.face(centre, a, b, 0)

    opening = [r[0] for r in cross[:count+1]] + [r[-1] for r in cross[count-1:0:-1]]
    x, y, z = np.asarray(m.points)[opening].T
    axis = np.interp(z, stations[:, 0], stations[:, 1])
    if code in BOOT_CODES:
        edge = _shaft(m, opening, code)
        material = 3
    else:
        edge = opening
        material = 3 if code in ('920', '916', '922') else 2
    # Turn down into the actual footbed. No horizontal sheet through the vamp.
    lip = m.row(zip(axis + (x-axis)*.94, y-1, z*.96))
    m.loop(edge, lip, material, returning=code in BOOT_CODES)
    height = np.interp(z*.91, stations[:, 0], stations[:, 3]) + thickness + 1
    bed = m.row(zip(axis + (x-axis)*.82, height, z*.91))
    m.loop(lip, bed, 3)
    m.join(bed[:count+1], bed[:1] + bed[:count-1:-1], 3)


def _heel(m, g, code):
    # The seat and the heel are a single manifold. Keep the generator's
    # curved shank and tip, but seat the top rim flush in the sloping sole.
    n = (20, 16, 12, 8, 6)[m.level]
    shape = np.asarray(m.points)[m.seat]
    z, y = shape[:len(shape)//2, [2, 1]].T
    height = np.interp(-46, z, y) / 1000 + HEEL_RISE
    p, _, faces, _, _, regions = g.make_needle_heel_geometry(
        .087, -.048, height, 'L', n_seg=n, shaft_reg=0, tip_reg=1)
    if code in ROUND_TOES:
        scale = np.interp(p[:, 1], [0, .012, .044, height], [2.55, 2.2, 1.5, 1.12])
    else:
        scale = .86
    p[:, 0] = .087 + (p[:, 0]-.087)*scale
    p[:, 2] = -.048 + (p[:, 2]+.048)*scale
    # Entire heel is in the constant-lift zone. Last.side mirrors it with
    # the upper and assigns the same 100% Foot weights as the generator.
    p[:, 1] -= HEEL_RISE
    p *= 1000
    p[:n, 2] = -46 + (p[:n, 2]+46)*.92
    p[:n, 1] = np.interp(p[:n, 2], z, y)
    start = len(m.points)
    m.points.extend(p)
    m.faces.extend(faces + start)
    m.regions.extend(regions)

    # Join the rectangular seat boundary to the elliptical top ring in
    # cyclic order, with no hidden cap or intersecting heel cylinder.
    mid = (shape + np.roll(shape, -1, axis=0)) / 2
    azimuth = np.arctan2(mid[:, 2]+46, mid[:, 0]-87)
    at = np.rint(azimuth * n/(2*np.pi)).astype(int) % n
    for j, a in enumerate(m.seat):
        b = m.seat[(j+1) % len(m.seat)]
        k = at[j]
        m.face(a, b, start+k, 1)
        for step in range((at[(j+1) % len(at)]-k) % n):
            m.face(b, start+(k+step+1) % n, start+(k+step) % n, 1)


def _shaft(m, opening, code):
    # Each row begins at the shared rear seam and passes the front once.
    angle = np.arange(len(opening)) * (2*np.pi/len(opening))
    sin, cos = np.sin(angle), np.cos(angle)
    knots = _profiles(code)
    levels = knots[2:, 0]
    if m.level == 0:
        levels = np.sort(np.r_[levels, (levels[1:]+levels[:-1])/2])
    elif m.level >= 3:
        if code in TALL_BOOTS:
            levels = levels[[0, 2, 4, 6, -1]]
        elif m.level == 4:
            levels = levels[[0, 2, -1]] if code in MID_BOOTS else levels[[0, -1]]

    # The first row rises over the heel but sweeps down over the instep.
    # All subsequent rows use the same sections as the fitting API.
    outer, inner = [], []
    for y in [96+8*cos, *(np.full_like(angle, h) for h in levels)]:
        x, z, rx, rz = _sample(knots, y).T
        outer.append(np.column_stack((x+rx*sin, y, z-rz*cos)))
        inner.append(np.column_stack((x+(rx-2.6)*sin, y, z-(rz-2.6)*cos)))
    top = _cuff(code, angle)
    front = len(opening)//2
    m.front = np.array([m.points[opening[front]], *(r[front] for r in outer),
                        (x[front], top[front], z[front]+rz[front])])
    edge = opening
    for row in outer:
        next_edge = m.row(row)
        m.loop(edge, next_edge, 0)
        edge = next_edge

    # Roll the leather over, then line the shaft right down to the footbed.
    if m.level < 3:
        fold = [(0, 0), (1.7, 0), (2.35, .28), (2.6, .8)]
    else:
        fold = [(0, 0), (2.6, 0)]
    for inset, drop in fold:
        next_edge = m.row(zip(x+(rx-inset)*sin, top-drop, z-(rz-inset)*cos))
        m.loop(edge, next_edge, 0)
        edge = next_edge
    for row in reversed(inner):
        next_edge = m.row(row)
        m.loop(edge, next_edge, 3, returning=True)
        edge = next_edge
    return edge


def _trim(m, code, sign):
    # A single front panel tapers to the point; no encircling decorations.
    panel = []
    for j, (x, y, z) in enumerate(m.front):
        w = 1 if j == 0 else (12 if code != '924' else 18)
        panel.append([(x, y, z+1.2), (x+sign*w, y-2, z-0.5)])
    m.grid(panel, 3, sign > 0)
    if code in ('926', '928', '918') and m.level < 4:
        # Extra smoothing rows must not add extra laces.
        levels = _profiles(code)[2:-1, 0]
        if code in TALL_BOOTS and m.level == 3:
            levels = levels[::2]
        y = np.r_[m.front[1, 1], levels, m.front[-1, 1]]
        lace = np.column_stack([np.interp(y, m.front[:, 1], v) for v in m.front.T])
        for a, b in zip(lace, lace[1:]):
            p = [(a[0]+sign*11,a[1],a[2]+2),
                 ((a[0]+b[0])/2,(a[1]+b[1])/2,(a[2]+b[2])/2+3),
                 (b[0]-sign*11,b[1],b[2]+2)]
            m.ribbon(p, 3.2, [1,sign*.5,0], 2)
    if code == '924':
        _bow(m, 86+sign*23, 108, 22, .58, 2)


def _instep(m, z, skew, width, region):
    # A bridge over the instep, terminating in the sidewall on both sides.
    path = []
    for t in np.linspace(-1, 1, [17,15,13,11,9][m.level]):
        depth = z + skew*t
        arch = max(0, 1-t*t)**.45
        height = np.interp(depth, [17, 32, 48, 65, 78], [119, 100, 84, 69, 59])
        # Follow the taper of the sole so each end embeds in the upper, even
        # on the diagonal straps where the two ends are at different depths.
        sidewall = np.interp(depth, [20, 38, 55, 70], [38,42,45,45])
        floor = np.interp(depth, [20, 38, 55, 70], [37,28,23,24])
        path.append([85+sidewall*t, floor + (height-floor)*arch, depth])
    m.ribbon(path, width, [0,-.62,1], region)


def _bow(m, x, y, z, size, region):
    for side in (-1, 1):
        # Folded silk loops: narrow at the knot, wide at the outer fold.
        path = []
        for dx, dy, dz, r in [(0,0,0,3), (10,6,-2,6), (22,8,0,10),
                               (26,5,3,9), (22,2,6,8), (12,-1,5,5), (0,0,1,3)]:
            path.append([(x+size*dx*side, y+size*(dy+s*r*.65), z+size*(dz-s*r*.76)) for s in (-1,1)])
        m.grid(path, region)
        m.grid(path, region, True)
        tail = [(x+size*side*dx, y+dy*size, z+dz*size) for dx,dy,dz in [(1,0,0),(10,-3,8),(19,-9,16)]]
        m.ribbon(tail, 7*size, [side, .4, -.6], region)
    m.jewel([x,y+3,z+3], np.array([5,6,5])*size)


def _frill(m, z, y, width, region):
    # Pleats have real depth and a scalloped outer edge, not a painted stripe.
    rows = []
    for t in np.linspace(-1, 1, [33, 25, 17, 13, 9][m.level]):
        fold = math.cos(8 * math.pi * t)
        h = y - 9*t*t
        rows.append([(84 + t*width, h, z),
                     (84 + t*(width+4), h+5+fold*2, z+6),
                     (84 + t*(width+7), h+3+fold*3, z+13+fold*2)])
    m.grid(rows, region)
    m.grid(rows, region, True)


def _adorn(m, code):
    if code == '910':
        _instep(m, 47, 22, 9, 3)
        _instep(m, 47, -22, 9, 3)
        m.jewel((85, 85, 48), (6, 7, 5))
    elif code == '912':
        _bow(m, 84, 47, 96, 1.0, 3)
    elif code == '914':
        # Swept gilded leaves frame the point, with no band across the ankle.
        for s in (-1, 1):
            leaf = [[(83+s*dx,y,z), (83+s*ex,ey,ez)] for dx,y,z,ex,ey,ez in [
                (0,45,105, 0,45,105), (9,46,96, 12,43,111), (22,43,88, 24,39,102),
                (35,38,80, 35,33,88), (42,35,69, 42,35,69)]]
            m.grid(leaf, 2, s < 0)
            m.grid(leaf, 2, s > 0)
        m.jewel((83,46,106), (6,5,9), 3)
        if m.level < 3:
            for z in [118, 128, 138]:
                m.jewel((82, 41-(z-118)*.29, z), (2.5,2.5,3))
    elif code == '920':
        # A dark fan at the heel, outside the existing shin armour.
        for s in (-1, 1):
            for k in range(3 if m.level < 3 else 2):
                path = [(86+s*x, y, z) for x,y,z in [(23,64,-57), (33,79,-52),
                        (38,88+k*6,-46-k*7), (36,94+k*10,-41-k*13)]]
                m.ribbon(path, 10, [s*.2,1,-.65], 3 if k % 2 == 0 else 0)
            m.jewel((86+s*35,81,-51), (4,7,6))
    elif code == '916':
        _instep(m, 44, 2, 9, 3)
        _instep(m, 64, 2, 8, 3)
        _bow(m, 85, 48, 95, 1.24, 3)
        for x in (70, 78, 86, 94, 102):
            m.jewel((x, 43-abs(x-86)*.2, 110), (2.7,2.7,3.0), 2)
    elif code == '922':
        _instep(m, 49, 0, 13, 0)
        m.ribbon([(85,82,49),(85,65,65),(85,51,79),(85,46,96)], 11, [1,0,0], 0)
        m.jewel((85,47,95), (8,6,9))
    elif code == '924':
        m.jewel((85,74,64), (10,9,8), 2)
    elif code == '926':
        _bow(m, 85, 88, 54, .87, 3)
    elif code == '930':
        for z in [42, 54, 66]:
            _instep(m, z, 0, 7, 3)
        for s in (-1, 1):
            m.ribbon([(85,43,113), (85+s*16,42,103), (85+s*32,36,95), (85+s*42,23,88)],
                     5, [0,.5,-1], 3)
    elif code == '932':
        for s in (-1,1):
            petal = [[(84+s*x,y,z),(84+s*r,h,d)] for x,y,z,r,h,d in [
                (0,46,95,1,46,95),(7,55,88,19,46,99),(19,62,78,31,46,90),(35,59,69,36,58,69)]]
            m.grid(petal, 3, s < 0)
            m.grid(petal, 3, s > 0)
        m.jewel((84,49,94),(5,7,6))
    elif code == '934':
        # Rose tea: ivory pleats above a broad stacked sole.
        _instep(m, 52, 0, 14, 0)
        _frill(m, 94, 46, 28, 2)
        _bow(m, 85, 54, 97, .94, 3)
    elif code == '936':
        # A faceted centre stone, flanked by two graduated crystal sprays.
        for s in (-1, 1):
            for i in range(3 if m.level < 3 else 2):
                x = s * (12 + i*8)
                m.jewel((84+x, 46-i*3, 98-i*6), (5, 7-i, 7), 2)
        m.jewel((84, 53, 96), (10, 11, 13), 3)
        m.jewel((84, 60, 101), (4, 5, 6), 2)
    elif code == '938':
        _instep(m, 53, 0, 11, 3)
        _bow(m, 85, 82, 54, .89, 3)
        _bow(m, 84, 47, 98, .72, 2)
        if m.level < 3:
            _frill(m, 110, 42, 23, 3)
    elif code == '940':
        # Swept fan on the outer quarter; mirror it onto the opposite foot.
        for j in range(5 if m.level < 3 else 3):
            z = -28-12*j
            y = 129-3*j
            blade = [[(113,69,-36),(114,70,-34)], [(121,85,-35-j*4),(123,87,-26-j*4)],
                     [(126,y-12,z-5),(127,y-11,z+5)], [(124,y,z),(125,y,z+1)]]
            m.grid(blade, (0,3)[j%2])
            m.grid(blade, (0,3)[j%2], True)
        m.jewel((123,84,-34), (5,10,7))
    elif code == '942':
        # Ivory-front ankle boot with a cascading velvet bow.
        _bow(m, 86, 123, 27, 1.10, 3)
        for s in (-1,1):
            m.ribbon([(86,123,28),(86+12*s,110,38),(86+16*s,90,55),
                      (86+22*s,72,64)], 8, [1,0,0], 3)
    elif code == '944':
        # Tailored Oxford tongue, open-ended flat laces and a contrasting toe.
        for s in (-1, 1):
            flap = [[(85+s*34,36,81),(85+s*44,28,61)],
                    [(85+s*12,59,73),(85+s*38,53,53)],
                    [(85+s*9,85,46),(85+s*34,74,35)]]
            m.grid(flap, 3, s<0)
            m.grid(flap, 3, s>0)
            for j in range(3):
                m.ribbon([(85+s*13,60+8*j,72-8*j), (85,68+8*j,68-8*j),
                          (85-s*13,68+8*j,64-8*j)], 3.7, [0,1,1], 2)


def build(g, code):
    lods = []
    for level in range(5):
        m = Last(level)
        _pump(m, code)
        _heel(m, g, code)
        if code in BOOT_CODES:
            for sign in (-1, 1):
                _trim(m, code, sign)
        if code in BOOT_DETAILS:
            from shoe_trim import boot
            boot(m, code, _bow)
        elif int(code) >= 946:
            from shoe_trim import vamp
            vamp(m, code, _bow, _frill, _instep)
        else:
            _adorn(m, code)
        lods.append(_join([m.side(g, side) for side in ('L', 'R')]))
    return lods
