"""Closed skirt overlays (AC_840..854) on the full-leg carrier.

Each variant gets a fitted band of cloth wrapped on the actual
CD_007 Mat_Body hip contour — never a painted skirt across the legs. Panels
borrow hip and thigh weights from the donor through the carrier palette. The cut
follows couture_materials._LOOKS: hem height, slit side(s) and bias drop,
with bound edges, a real lining and piped facings.
"""
from __future__ import annotations

from dataclasses import replace
import numpy as np
from PIL import Image

import couture_materials as cm
import skirt_art

# A separate skirt replaces the former single-colour full-length suit.
# (dye, fabric, slit, hem); slit 'none' sweeps an unbroken ring.
# The first five keep their original AC_850..854 slots; the second wave of
# independent minis takes AC_855..872, each dye matched to the edition's own
# palette (see docs/PLAN.md), never the character family's shared colour.
_EXTRA = {
    '041': ('230f29', 'velvet', 'right', .81),
    '024': ('121321', 'satin', 'left', .81),
    '024y': ('252035', 'velvet', 'both', .81),
    '037': ('391339', 'silk', 'right', .81),
    '037y': ('301933', 'satin', 'left', .81),
    '010': ('f2eee9', 'silk', 'none', .82),
    '023': ('6b1628', 'silk', 'both', .82),
    '025y': ('4d78b8', 'velvet', 'left', .81),
    '027y': ('221d2b', 'satin', 'left', .82),
    '033y': ('4a1c26', 'satin', 'right', .82),
    '036y': ('681b31', 'satin', 'right', .82),
    '039y': ('3b1d52', 'velvet', 'left', .82),
    '044y': ('1c1a20', 'patent_wet', 'right', .80),
    '048y': ('173c32', 'velvet', 'left', .82),
    '050y': ('182b68', 'patent_wet', 'both', .81),
    '052': ('b3cfe9', 'silk', 'left', .82),
    '052y': ('a8c6e6', 'silk', 'left', .82),
    '090': ('351b45', 'satin', 'right', .81),
    '091': ('f3ebe8', 'satin', 'left', .81),
    '091y': ('eed9d5', 'satin', 'left', .81),
    '092y': ('1b2652', 'velvet', 'both', .82),
    '099y': ('eff1f6', 'silk', 'right', .82),
    '114y': ('1c1820', 'velvet', 'left', .81),
}
CODES = '021 021x 034 034y 093 093y 107 107q 145 163'.split() + list(_EXTRA)
BY_MODEL = {'CD_' + c: str(840 + i) for i, c in enumerate(CODES)}

# Per-edition drape: outward fold depth, A-line flare room, hem curve
# (shape, amplitude, petal count or hi-lo phase), waistband lift over the
# shared curve, and an optional flounce tier (tip height, amplitude,
# angular tilt, phase) folded into the one closed shell.
_DRAPE = {
    '021': (.008, .008, ('level', 0., 0.), 0., None),
    '021x': (.008, .008, ('level', 0., 0.), 0., None),
    '034': (.004, .005, ('level', 0., 0.), .004, None),
    '034y': (.004, .005, ('level', 0., 0.), .004, None),
    '093': (.010, .012, ('level', 0., 0.), 0., None),
    '093y': (.010, .012, ('level', 0., 0.), 0., None),
    '107': (.005, .006, ('level', 0., 0.), 0., None),
    '107q': (.005, .006, ('level', 0., 0.), 0., None),
    '145': (.008, .010, ('scoop', .008, 0.), 0., None),
    '163': (.005, .006, ('level', 0., 0.), 0., None),
    '041': (.010, .012, ('petal', .008, 6.), .002,
            {'tip': .868, 'amp': .024, 'tilt': .010, 'phase': .55}),
    '024': (.008, .008, ('level', 0., 0.), .002, None),
    '024y': (.010, .010, ('level', 0., 0.), 0., None),
    '037': (.010, .012, ('petal', .008, 5.), 0., None),
    '037y': (.008, .010, ('petal', .008, 5.), 0., None),
    '010': (.012, .020, ('petal', .012, 6.), .004, None),
    '023': (.014, .016, ('hilo', .012, .4), 0., None),
    '025y': (.010, .014, ('petal', .010, 6.), .002, None),
    '027y': (.006, .006, ('level', 0., 0.), .004, None),
    '033y': (.008, .012, ('scoop', .010, 0.), 0., None),
    '036y': (.008, .010, ('hilo', .008, .4), 0., None),
    '039y': (.012, .018, ('petal', .012, 6.), 0., None),
    '044y': (.004, .005, ('level', 0., 0.), .006, None),
    '048y': (.010, .012, ('level', 0., 0.), 0., None),
    '050y': (.006, .008, ('level', 0., 0.), .004, None),
    '052': (.012, .022, ('petal', .014, 7.), 0., None),
    '052y': (.010, .018, ('scoop', .010, 0.), 0., None),
    '090': (.010, .016, ('hilo', .010, .4), 0., None),
    '091': (.008, .010, ('petal', .008, 6.), 0., None),
    '091y': (.008, .010, ('level', 0., 0.), 0., None),
    '092y': (.010, .016, ('level', 0., 0.), 0., None),
    '099y': (.012, .018, ('petal', .010, 7.), .002, None),
    '114y': (.006, .008, ('scoop', .008, 0.), 0., None),
}

# Leave a continuous waistband above the tips of the slits.
_SLIT_Y = .936
_SLIT_K = 2.64                     # wedge half-angle per metre below the apex
_WAIST_EASE = .0038                # clears the <=1.3 mm painted relief only
_HEM_EASE = .013
_LINING_IN = .0018                 # lining sits inside the shell
# Sweep directions use _Surface's elliptical angle so the slit and waistband
# land exactly where the painted versions put them (a = atan2(x*11/14, z)).
_AR = 14. / 11.
# Joints that must never carry the cloth (same exclusions as the leg carrier).
_ARM = frozenset(
    f'Jnt_{s}_{p}' for s in 'LR'
    for p in ('Arm1', 'Arm1Twist', 'Arm2', 'Arm2Twist', 'Elbow', 'Wrist',
              'Hand', 'Finger40',
              *(f'Finger{i}{j}' for i in range(1, 6) for j in range(1, 4))))
# Both lumbar joints end up on the hip in the accessory skeleton.
_LUMBAR = {'Jnt_C_Spine1': 'Jnt_C_Hip', 'Jnt_C_Spine2': 'Jnt_C_Hip'}
# Sweep table: heights x angles, finer than any LOD grid below.
_H = np.linspace(.79, .965, 36)
_NA = 96
# (columns incl. the duplicated back seam, rings) per detail level. With
# shell + lining + facings this stays inside AC_024's per-LOD budgets
# (12455v/15027t, 9692v/11270t, 6952v/7513t, 3757v/3756t, 1739v/1502t).
_DENSITY = ((64, 18), (48, 14), (36, 12), (26, 9), (18, 7))


def _smooth(t):
    t = np.clip(t, 0., 1.)
    return t * t * (3. - 2. * t)


def _top(a):
    """Waistband edge over elliptical angle a, mirroring _skirt's `top`."""
    m = np.minimum(np.abs(a), np.pi - np.abs(a))
    return .956 + .013 * _smooth((m - 1.08) / .8)


def _sides(slit):
    return {'left': (-np.pi / 2,), 'right': (np.pi / 2,),
            'both': (-np.pi / 2, np.pi / 2), 'none': ()}[slit]


def _hemline(code, look, tab, a):
    """Per-column hem height: shaped hem curves, bias drop, slit lift."""
    hem_y = np.full(a.shape, look.hem)
    if look.accent == 'bias':
        r0, _, cx0, _ = tab.sample(a, hem_y)
        hem_y = hem_y + .070 * (cx0 + r0 * _AR * np.sin(a))
    shape, amp, par = _DRAPE[code][2]
    if shape == 'petal':
        hem_y += amp * (0.5 - 0.5 * np.cos(par * a))
    elif shape == 'hilo':
        hem_y += amp * np.cos(a - par)
    elif shape == 'scoop':
        hem_y += amp * np.abs(np.sin(a))
    for side in _sides(look.slit):
        hem_y = np.maximum(hem_y, _SLIT_Y - abs(a - side) / _SLIT_K)
    return hem_y


def _topline(code, a):
    return _top(a) + _DRAPE[code][3]


def _relief(code, level, a, y, t):
    """Radius above the eased contour: pleat folds, hem flare, flounce tier.

    Folds only ever push cloth outwards, so the eased minimum gap over the
    painted body relief (<=1.3 mm) survives at every crease. The fold count
    and sweep track the painted pleats in skirt_art._CUTS; far LODs thin the
    wave count rather than alias it.
    """
    fold, flare, _, _, flounce = _DRAPE[code]
    env = _smooth((.945 - y) / .14)      # free at the hem, fitted waistband
    pleats, _, sweep, _ = skirt_art._CUTS[code]
    p_eff = min(pleats, max(4, _DENSITY[level][0] // 3))
    amp = fold * min(1., p_eff / pleats + .3)
    extra = flare * env + amp * (0.5 + 0.5 * np.cos(
        p_eff * (a + sweep * (1 - t) ** 2))) * env
    if flounce:
        tip = flounce['tip'] + flounce['tilt'] * np.cos(a - flounce['phase'])
        over = np.where(y >= tip, 1 - _smooth((y - tip) / .07),
                        _smooth((y - (tip - .016)) / .016))
        extra = extra + flounce['amp'] * over
    return extra



def _segments(p, faces, wy, y):
    """Cross-section of the donor body at plane y (endpoints + weight rows)."""
    segs, wsegs = [], []
    for f in faces:
        pts, wrs, keys = [], [], set()
        for a_, b_ in ((0, 1), (1, 2), (2, 0)):
            va, vb = int(f[a_]), int(f[b_])
            ya, yb = p[va, 1], p[vb, 1]
            if (ya - y) * (yb - y) < 0:
                t = (y - ya) / (yb - ya)
                pt = p[va] + (p[vb] - p[va]) * t
                wr = wy[va] + (wy[vb] - wy[va]) * t
            elif ya == y != yb:
                pt, wr = p[va], wy[va]
            elif yb == y != ya:
                pt, wr = p[vb], wy[vb]
            else:
                continue
            key = tuple(np.round(pt, 6))
            if key not in keys:
                keys.add(key)
                pts.append(pt)
                wrs.append(wr)
        if len(pts) >= 2:
            segs.append((pts[0], pts[1]))
            wsegs.append((wrs[0], wrs[1]))
    return segs, wsegs


def _sweep(segs, wsegs, ang):
    """Drape over a convex section, not into the valley between the legs."""
    points = np.asarray(segs).reshape(-1,3)[:,[0,2]]
    weights = np.vstack(wsegs)
    p, idx = np.unique(np.round(points,6),axis=0,return_index=True)
    def chain(order):
        stack = []
        for i in order:
            while len(stack)>1:
                a,b = p[stack[-2]],p[stack[-1]]
                dx, dz = b-a
                if dx*(p[i,1]-a[1]) > dz*(p[i,0]-a[0]):
                    break
                stack.pop()
            stack.append(i)
        return stack[:-1]
    hull = chain(range(len(p))) + chain(reversed(range(len(p))))
    p, weights = p[hull], weights[idx[hull]]
    center = (p.max(0)+p.min(0))*.5
    q = p-center
    # Intersect all rays against the supporting half-planes. The minimum
    # positive exit is on a hull edge; use its interpolation for skinning.
    e = np.roll(p,-1,axis=0)-p
    normal = np.column_stack((e[:,1],-e[:,0]))
    rays = np.column_stack((_AR*np.sin(ang),np.cos(ang)))
    bound = (normal*q).sum(1)
    den = rays @ normal.T
    distances = np.divide(bound, den, out=np.full_like(den,np.inf), where=den>0)
    hit = distances.argmin(1)
    radius = distances[np.arange(len(ang)),hit]
    along = radius[:,None]*rays-q[hit]
    blend = np.clip((along*e[hit]).sum(1)/(e[hit]**2).sum(1),0,1)[:,None]
    w = weights[hit]*(1-blend) + weights[(hit+1)%len(p)]*blend
    return radius, w, center


class _Tab:
    """Per-LOD contour table: hit distance, weight row, centroid per (y, a)."""

    def __init__(self, y, a, r, w, cx, cz):
        self.y, self.a, self.r, self.w, self.cx, self.cz = y, a, r, w, cx, cz

    def sample(self, a, y, *, weights=True):
        """Bilinear lookup; a is periodic, y clamps to the swept band."""
        a = np.asarray(a, np.float64)
        y = np.asarray(y, np.float64)
        yi = np.clip(np.searchsorted(self.y, y) - 1, 0, len(self.y) - 2)
        ty = (y - self.y[yi]) / (self.y[yi + 1] - self.y[yi])
        fa = np.mod((a - self.a[0]) / (2 * np.pi) * len(self.a), len(self.a))
        i0 = fa.astype(int) % len(self.a)
        i1 = (i0 + 1) % len(self.a)
        ta = fa - np.floor(fa)
        w00 = (1 - ty) * (1 - ta)
        w01 = (1 - ty) * ta
        w10 = ty * (1 - ta)
        w11 = ty * ta
        r = (self.r[yi, i0] * w00 + self.r[yi, i1] * w01
             + self.r[yi + 1, i0] * w10 + self.r[yi + 1, i1] * w11)
        w = None
        if weights:
            w = (self.w[yi, i0] * w00[:, None] + self.w[yi, i1] * w01[:, None]
                 + self.w[yi + 1, i0] * w10[:, None]
                 + self.w[yi + 1, i1] * w11[:, None])
        cx = self.cx[yi] + (self.cx[yi + 1] - self.cx[yi]) * ty
        cz = self.cz[yi] + (self.cz[yi + 1] - self.cz[yi]) * ty
        return r, w, cx, cz


def _slice_table(g, raw, body, dbones, dpal, car_map, level):
    """Sweep one donor LOD: outer contour + carrier-space weights per (y, a)."""
    p, _, _, f, ib, w = g.read_lod_geom(raw, body, level)
    remap = np.full(256, -1, np.int32)
    for i in range(min(256, len(dpal))):
        nm = _LUMBAR.get(dbones[dpal[i]], dbones[dpal[i]])
        remap[i] = -2 if nm in _ARM else car_map.get(nm, -1)
    slots = remap[ib]
    band = (p[:, 1] > .77) & (p[:, 1] < .97)
    unknown = ((slots == -1) & (w > 0)).any(1)
    if unknown[band].any():
        joints = sorted({dbones[dpal[i]]
                         for i in np.unique(ib[band & unknown])})
        raise ValueError(f'Unmapped donor joint in the hip band: {joints}')
    # Any positive arm/unknown influence removes the face from the slices.
    skip = ((slots < 0) & (w > 0)).any(1)
    faces = f[(p[f, 1].min(1) < _H[-1]) & (p[f, 1].max(1) > _H[0])]
    faces = faces[~skip[faces].any(1)]
    # Donor weights accumulated in carrier palette space (order-free).
    on_slice = np.zeros(len(p),bool)
    on_slice[faces] = True
    ok = (slots>=0) & on_slice[:,None]
    wy = np.zeros((len(p),int(slots[ok].max())+1),np.float32)
    sel = ok.ravel()
    np.add.at(wy, (np.repeat(np.arange(len(p)), 4)[sel],
                   np.clip(slots, 0, None).ravel()[sel]),
              w.ravel()[sel])
    ang = -np.pi + (np.arange(_NA) + .5) * (2 * np.pi / _NA)
    r = np.empty((len(_H), _NA))
    wt = np.zeros((len(_H), _NA, wy.shape[1]), np.float32)
    cx = np.empty(len(_H))
    cz = np.empty(len(_H))
    for j, y in enumerate(_H):
        segs, wsegs = _segments(p, faces, wy, y)
        if not segs:
            raise ValueError(f'No donor slice at y={y:.3f} (LOD {level})')
        r[j], wt[j], (cx[j], cz[j]) = _sweep(segs, wsegs, ang)
    return _Tab(_H, ang, r, wt, cx, cz)


def _shell(code, look, level, tab):
    # A complete ring at every height. Lift the hem at the slits instead of
    # clipping triangles independently (which leaves unshared cut vertices).
    na, nr = _DENSITY[level]
    a = np.linspace(-np.pi, np.pi, na + 1)
    for side in _sides(look.slit):
        a = np.concatenate((a,[side + d for d in (-.32,-.15,-.05,0.,.05,.15,.32)]))
    a = np.unique(np.round(a, 10))
    a[0], a[-1] = -np.pi, np.pi
    na = len(a)-1
    hem_y = _hemline(code, look, tab, a)
    top = _topline(code, a)
    trow = np.linspace(0., 1., nr)
    flounce = _DRAPE[code][4]
    if flounce:
        # Extra shared rows through the tier lip keep the fold crisp. The
        # angular tilt stays narrower than the relief ramp, so these land
        # inside the crease band at every column.
        hem_mid = float(np.median(hem_y))
        span = max(float(np.median(top)) - hem_mid, 1e-3)
        for d in (-.016, .003):
            ti = (flounce['tip'] + d - hem_mid) / span
            if .02 < ti < .98 and np.abs(trow - ti).min() > .012:
                trow = np.sort(np.concatenate((trow, [ti])))
    nr = len(trow)
    tt = np.tile(trow, (na + 1, 1))
    y = hem_y[:, None] + (top - hem_y)[:, None] * tt
    aa = np.repeat(a, nr)
    yy = y.ravel()
    ttf = tt.ravel()
    r, w, cx, cz = tab.sample(aa, yy)
    ease = _WAIST_EASE + (_HEM_EASE - _WAIST_EASE) * _smooth((.945 - yy) / .15)
    # A straight span must clear the contour at its midpoint, not just
    # at its endpoints. Include the lining and the sloped hip section.
    half_step = np.pi / _DENSITY[level][0]
    ease += (r + ease) * (1 / np.cos(half_step) - 1)
    # Reserve another 4 mm at the coarsest waist for stride deformation.
    waist = _smooth((yy - .91) / .04)
    step = np.repeat((top - hem_y) / (nr - 1), nr)
    ease += (.5 * step * half_step + .004 * (18 / _DENSITY[level][0])**2) * waist
    ease += _relief(code, level, aa, yy, ttf)
    dx, dz = _AR * np.sin(aa), np.cos(aa)
    pos = np.stack((cx + (r + ease) * dx, yy, cz + (r + ease) * dz), 1)
    grid = np.arange(len(aa)).reshape(na+1,nr)
    low, high = grid[:-1,:-1], grid[1:,:-1]
    faces = np.stack((low,high,high+1, low,high+1,low+1),axis=-1).reshape(-1,3)
    return pos, aa, yy, ttf, w, faces



def _normals(pos, faces):
    n = np.zeros_like(pos)
    fn = np.cross(pos[faces[:, 1]] - pos[faces[:, 0]],
                  pos[faces[:, 2]] - pos[faces[:, 0]])
    np.add.at(n, faces.ravel(), np.repeat(fn, 3, axis=0))
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    return n


def _boundary(faces):
    """Boundary edges, directed as used by their single adjacent face."""
    edges = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]],
                            faces[:, [2, 0]]))
    key = np.sort(edges, axis=1)
    kk = key[:, 0] * (int(key[:, 1].max()) + 1) + key[:, 1]
    _, idx, cnt = np.unique(kk, return_index=True, return_counts=True)
    b = np.sort(idx[cnt == 1])
    return edges[b]

def _geom(code, look, level, tab, car_map):
    pos, aa, yy, tt, w, faces = _shell(code, look, level, tab)

    # Coarse thigh triangles traverse a longer chord as the knee lifts.
    # Leave the extra travel in front, fading to a fitted waistband.
    x, y, z = pos.T
    room = np.clip((.972-y)/.06,0.,1.)
    front = (.008,.009,.017,.018,.031)[level]
    rear = (.003,.003,.015,.016,.018)[level]
    z += np.clip((z+.015)/.045,-1,1)*(.003 + np.where(z>-.015,front,rear)*room)
    x += np.clip(x/.13,-1,1)*(.003 + .008*room)
    if level >= 2:
        # Far LODs have too few cross-section samples for twist weights.
        # Crossfade between the two thigh roots and the fixed hip instead.
        share = np.clip(.5+x/.155,0,1)
        leg = np.clip((.95-y)/.115,0,1)
        w.fill(0)
        w[:,car_map['Jnt_C_Hip']] = 1-leg
        w[:,car_map['Jnt_L_Leg1']] = leg*share
        w[:,car_map['Jnt_R_Leg1']] = leg*(1-share)
    n_shell = _normals(pos, faces)

    # Lining: same cut, slid inward along the contour ray, reversed winding.
    n0 = len(pos)
    lpos = pos.copy()
    lpos[:,0] -= _LINING_IN * _AR * np.sin(aa)
    lpos[:,2] -= _LINING_IN * np.cos(aa)

    # Bound edges bridge shell and lining along hem, slit and waistband.
    bedges = _boundary(faces)
    fp, fa, fw, kind = [], [], [], []
    ff = []
    for o1, o2 in bedges:
        if abs(aa[o1]) == np.pi and aa[o1] == aa[o2]:
            continue  # The duplicate UV columns coincide at the back seam.
        b = len(fp)
        fp += [pos[o1], pos[o2], lpos[o2], lpos[o1]]
        fa += [aa[o1], aa[o2], aa[o2], aa[o1]]
        fw += [w[o1], w[o2], w[o2], w[o1]]
        kind.append(tt[o1] > .97 and tt[o2] > .97)
        ff.extend(((b+1,b,b+3),(b+1,b+3,b+2)))
    fp = np.asarray(fp)
    fa = np.asarray(fa)
    fw = np.asarray(fw).reshape(-1, w.shape[1])
    ff = np.asarray(ff).reshape(-1, 3)
    n_face = _normals(fp, ff)
    # Coincident piping corners smooth together across the bound edge.
    _, grp = np.unique(np.rint(fp * 1e4).astype('i'), axis=0,
                       return_inverse=True)
    acc = np.zeros_like(n_face)
    np.add.at(acc, grp, n_face)
    n_face = acc[grp] / np.maximum(
        np.linalg.norm(acc[grp], axis=1, keepdims=True), 1e-9)

    # Assemble: shell | lining | facings.
    P = np.vstack((pos, lpos, fp))
    N = np.vstack((n_shell, -n_shell, n_face))
    u_s = .03 + .58 * (aa + np.pi) / (2 * np.pi)
    v_s = .06 + .92 * tt
    u_l = .65 + .32 * (aa + np.pi) / (2 * np.pi)
    u_f = .03 + .58 * (fa + np.pi) / (2 * np.pi)
    v_f = np.where(np.repeat(kind, 4), .030, .008) \
        + np.tile([0., 0., .016, .016], len(kind))
    UV = np.vstack((np.stack((u_s, v_s), 1),
                    np.stack((u_l, v_s), 1),
                    np.stack((u_f, v_f), 1)))
    I = np.vstack((faces, faces[:, ::-1] + n0, ff + 2 * n0))
    W = np.vstack((w, w, fw))
    # Top-4 influences in carrier palette space, normalised.
    js = np.argsort(-W, axis=1)[:, :4]
    Wb = np.take_along_axis(W, js, axis=1)
    if np.any(Wb.sum(1) <= 0):
        raise ValueError('Unweighted skirt vertex')
    Wb = (Wb / Wb.sum(1, keepdims=True)).astype(np.float32)
    Ib = js.astype(np.uint8)
    Ib[Wb == 0] = Ib[:, :1].repeat(4, 1)[Wb == 0]
    return P, N, UV, I, Ib, Wb


def _atlas(code, look, tab):
    """1024² BC: fitted cloth on the shell chart, lining chart, piped edges.

    041 also bakes a real alpha channel for the transparent lace pass: a
    solid waist tier over variable sheer mesh and a denser scalloped lace
    hem whose embroidered threads stay opaque; the lining chart is kept
    translucent so it reads as a true underlayer instead of blocking the
    lace. Every other edition stays fully opaque.
    """
    size = 1024
    us = (np.arange(size) + .5) / size
    vs = (np.arange(size) + .5) / size
    rgb = np.empty((size, size, 3), np.float32)
    rgb[:] = cm._rgb(look.skirt) * .8
    rgb[:55] = cm._rgb(look.trim)

    def chart(u_lo, u_hi, dye, fabric, inset, tailor):
        mu = (us >= u_lo-.01) & (us <= u_hi+.01)
        mv = vs >= .054
        U, V = np.meshgrid(us[mu], vs[mv])
        a = -np.pi + np.clip((U - u_lo) / (u_hi - u_lo),0.,1.) * 2 * np.pi
        t = np.clip((V - .06) / .92, 0., 1.)
        hy = _hemline(code, look, tab, a[0])
        y = hy + t * (_topline(code, a[0]) - hy)
        r, _, cx, cz = tab.sample(a.ravel(), y.ravel(), weights=False)
        r = r.reshape(a.shape)
        cx = cx.reshape(a.shape)
        cz = cz.reshape(a.shape)
        ease = _WAIST_EASE + (_HEM_EASE - _WAIST_EASE) * _smooth((.945 - y) / .15)
        rad = r + ease - inset
        xyz = np.stack((cx + rad * _AR * np.sin(a), y,
                        cz + rad * np.cos(a)), -1)
        s = cm._Surface(xyz.reshape(-1, 3), np.full(xyz.shape, 140, 'u1')
                        .reshape(-1, 3))
        cloth = cm._textile(s, dye, fabric).reshape(a.shape + (3,))
        trim = cm._textile(s, look.trim, 'satin').reshape(a.shape + (3,))
        thread = None
        if not inset:
            if code == '041':
                thread = np.zeros(a.shape, np.float32)
                trim = .55 * trim + .45 * cm._rgb('743452')
            cloth = skirt_art.decorate(code, a, t, cloth, trim, thread)
        d = np.minimum(np.abs(y - hy), np.abs(_topline(code, a) - y))
        cloth = cm._mix(cloth.reshape(-1, 3), trim.reshape(-1, 3),
                        cm._step(.0018 - d.ravel(), .0014)).reshape(a.shape + (3,))
        if tailor == 'lace':
            lace = np.abs(y - hy - .006 - .002 * np.cos(24. * a)) < .0012
            cloth[lace] = trim[lace]
        elif tailor == 'mandarin':
            seam = np.abs(_topline(code, a) - .013 - y) < .0014
            cloth[seam] = trim[seam]
        rgb[np.ix_(mv,mu)] = cloth
        return mu, mv, a, t, thread

    mu_s, mv, a_sh, t_sh, thread = chart(.03, .61, look.skirt,
                                        look.skirt_fabric, 0., look.accent)
    mu_l, mv_l, a_ln, _, _ = chart(.65, .97, look.lining,
                                   look.lining_fabric, _LINING_IN, '')

    if code != '041':
        return Image.fromarray(np.rint(np.clip(rgb, 0, 255))
                               .astype('u1')).convert('RGBA')

    alpha = np.full((size, size), 255., np.float32)
    # Lower ~half of the overlay: variable transparent mesh (15-30%) with a
    # denser scalloped lace band (45-65%) at the hem; embroidery opaque.
    mesh = .20 + .09 * np.sin(11 * a_sh + 2.3) * np.sin(13 * t_sh + .7)
    lace = .55 + .10 * np.cos(6 * a_sh + .4)
    # Shape the velvet-to-net transition along the embroidered stems.
    phase = skirt_art._CUTS[code][1] * (a_sh + skirt_art._CUTS[code][2] * (1-t_sh)**2)
    scallop = .51 + .055 * np.cos(phase) + .016 * np.cos(2 * phase)
    zone = mesh + (lace - mesh) * _smooth((.29 + .04*np.cos(phase) - t_sh) / .12)
    sheer = zone + (1. - zone) * _smooth((t_sh - scallop + .12) / .24)
    alpha[np.ix_(mv, mu_s)] = np.maximum(sheer, thread) * 255.
    alpha[np.ix_(mv_l, mu_l)] = (.24 + .05 * np.sin(9 * a_ln)) * 255.
    rgba = np.concatenate((rgb, alpha[:, :, None]), axis=2)
    return Image.fromarray(np.rint(np.clip(rgba, 0, 255)).astype('u1'),
                           'RGBA')


def carrier_tables(g, carrier, inv):
    """Swept hip contour + carrier-space weights for all five LODs.

    Shared with other overlay builders (veil) so every garment drapes over
    the same CD_007 donor sections.
    """
    from compression import zstd
    bones, m2b, _ = g.parse_bfres_all_lods(carrier)
    car_map = {bones[m2b[i]]: i for i in inv}   # joint name -> carrier palette
    raw = zstd.decompress(
        (g.BASE_ROMFS / 'Character/CD/007/CD_007.bfres.zst').read_bytes())
    dbones, dpal, dshapes = g.parse_bfres_all_lods(raw)
    body = next(s for s in dshapes if s['name'].endswith('__Mat_Body'))
    tabs = [_slice_table(g, raw, body, dbones, dpal, car_map, lv)
            for lv in range(5)]
    return tabs, car_map


def build(g, carrier, inv, tabs, car_map):
    """Emit one closed, fully bound overlay per skirt edition."""
    import veil
    for code in CODES:
        look = cm._LOOKS[code]
        if code in _EXTRA:
            dye, fabric, slit, hem = _EXTRA[code]
            look = replace(look, skirt=dye, skirt_fabric=fabric,
                           slit=slit, hem=hem)
        lods = [_geom(code, look, lv, tabs[lv], car_map) for lv in range(5)]
        image = _atlas(code, look, tabs[0])
        matb = None
        if code == '041':
            lods, image = veil.with_yoke(g, carrier, code, lods, image)
            matb = veil.material(g)
        g.write_skinned_ac_shoe('AC_' + BY_MODEL['CD_' + code], carrier, inv,
                                lods, image, matb=matb)
