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
# original forefoot cut. A separate band follows the actual opening edge.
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
    if m.level >= 3:
        stations = np.delete(stations, [3, 5, 11, 13, 15], axis=0)
    steps = [7, 6, 5, 4, 3][m.level]
    sole, bed = [], []
    thickness = 14 if code in ('934','950','958') else (9 if code in ROUND_TOES else 5)
    stations[:, 6] = np.maximum(stations[:, 6], stations[:, 3] + thickness + 2)
    for z, x, w, base, *_ in stations:
        sole.append([(x-w*.94, base, z), (x+w*.94, base, z)])
        bed.append([(x-w*.94, base+thickness, z), (x+w*.94, base+thickness, z)])
    m.grid(sole, 1, True)
    m.grid(bed, 3)
    for sign in (-1, 1):
        upper, welt, edge = [], [], []
        for z, x, w, base, crown, angle, rim in stations:
            welt.append([(x+sign*w*.94, base, z), (x+sign*w, base+thickness, z)])
            row = []
            a = math.radians(angle)
            for t in np.linspace(0, 1, steps+1):
                theta = math.pi/2 + (a-math.pi/2)*t
                h = math.cos(theta) / math.cos(a)
                row.append([x + sign*w*math.sin(theta), base+thickness+(rim-base-thickness)*h, z])
            upper.append(row)
            if z <= 87 and code not in BOOT_CODES:
                lip = np.asarray(row[-1])
                along = _normalize(np.asarray(row[-2])-lip)
                offset = np.array([sign*math.sin(a), math.cos(a), 0.0]) * 0.65
                edge.append([lip+offset+along*2.1, lip+offset])
        m.grid(welt, 1, sign > 0)
        m.grid(upper, 0, sign > 0)
        if code in BOOT_CODES:
            _shaft(m, [row[-1] for row, station in zip(upper, stations) if station[0] <= 87], sign, code)
        else:
            piping = 3 if code in ('920', '916', '922') else 2
            m.grid(edge, piping, sign > 0)
            m.grid(edge, piping, sign < 0)
    # Short caps close the last millimetre at the toe and the back seam.
    for index in (0, -1):
        z, x, w, base, _, _, rim = stations[index]
        m.grid([sole[index], [(x-w, rim, z), (x+w, rim, z)]], 0, index == -1)


def _shaft(m, opening, sign, code):
    # Continue the shoe upper into the shaft with no separate cuff or band.
    angle = np.linspace(0, math.pi, len(opening))
    profiles = [(99, 86, -7, 39, 60), (117, 86, -16, 36, 43)]
    if code in MID_BOOTS:
        # CD_037 has no body surface behind its segmented shin wraps.
        profiles.extend([(150,88,-20,34,40), (216,90,-23,34,41),
                         (284,92,-24,39,47), (365,94,-29,46,56)])
    elif code == '926':
        profiles.extend([(144, 86, -19, 34, 43), (194, 89, -23, 35, 46)])
    else:
        profiles.extend([(149, 88, -20, 33, 41), (190, 90, -21, 33, 40), (235, 92, -23, 36, 42)])
    if code in TALL_BOOTS:
        profiles.extend([(305,93,-24,40,48), (358,94,-27,43,53), (400,95,-36,46,61),
                         (438,95,-33,47,62), (479,93,-24,49,63)])
        if m.level >= 3:
            # Preserve the ankle, calf and knee landmarks at shadow distance.
            profiles = [profiles[i] for i in (0, 1, 3, 5, 7, 9)]
    rows = [opening]
    for j, (y, x, z, rx, rz) in enumerate(profiles):
        row = []
        for a in angle:
            height = y + (11*math.cos(a) if j == 0 else 0)
            if j == len(profiles)-1:
                if code in ('966','972','948'):
                    height += 13*math.cos(3*a)
                elif code in ('968','964','976'):
                    height += 20*math.sin(a) - 7*math.cos(a)
                else:
                    height += (8 if code in MID_BOOTS else 12) * math.cos(2*a)
            row.append([x + sign*rx*math.sin(a), height, z-rz*math.cos(a)])
        rows.append(row)
    m.grid(rows, 0, sign < 0)
    if sign > 0:
        m.front = np.array([row[-1] for row in rows])
    # A single front panel tapers to the point; no encircling decorations.
    panel = []
    for j, row in enumerate(rows):
        x,y,z = row[-1]
        w = 1 if j == 0 else (12 if code != '924' else 18)
        panel.append([(x, y, z+1.2), (x+sign*w, y-2, z-0.5)])
    m.grid(panel, 3, sign > 0)
    if code in ('926','928','918') and m.level < 4:
        for j in range(1, len(rows)-1):
            a, b = rows[j][-1], rows[j+1][-1]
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
        if code in BOOT_DETAILS:
            from atelier import boot
            boot(m, code, _bow)
        elif int(code) >= 946:
            from atelier import vamp
            vamp(m, code, _bow, _frill, _instep)
        else:
            _adorn(m, code)
        parts = []
        for side, sign in [('L', 1), ('R', -1)]:
            parts.append(m.side(g, side))
            p,n,i,ib,wb,reg = g.make_needle_heel_geometry(sign*.087, -.048, .054 + HEEL_RISE, side,
                                n_seg=[14,12,10,8,6][level], shaft_reg=0, tip_reg=1)
            # The flared heel on the rounded lasts reads differently from a needle heel.
            if code in ROUND_TOES:
                scale = np.interp(p[:,1], [0,.012,.044,.088], [2.55,2.2,1.5,1.12])
            else:
                scale = .86
            p[:,0] = sign*.087 + (p[:,0]-sign*.087)*scale
            p[:,2] = -.048 + (p[:,2]+.048)*scale
            parts.append(g.split_vertices_by_region(p,n,i,ib,wb,reg,g.region_uv))
        lods.append(_join(parts))
    return lods
