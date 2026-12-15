"""Closed skirt overlays (AC_840..872) on the full-leg carrier.

Each variant gets a fitted band of cloth wrapped on the actual
CD_007 Mat_Body hip contour — never a painted skirt across the legs. Panels
borrow hip and thigh weights from the donor through the carrier palette. The cut
uses the hem and bias from couture_materials._LOOKS plus panel-specific vents,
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

# Preserve the existing waist attachment heights, including the yoke edition.
_WAIST_LIFT = {
    '034': .004, '034y': .004, '041': .002, '024': .002, '010': .004,
    '025y': .002, '027y': .004, '044y': .006, '050y': .004, '099y': .002,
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


def _openings(code, look):
    # Twin vents at the sides of the ceremonial panel; the qipao's
    # two openings frame its narrower front apron instead.
    if code == '021':
        return _sides('both')
    if code == '107':
        return (-.82, .82)
    return _sides(look.slit)


def _lobe(a, center, width):
    """Seam-periodic raised panel, blending back into the ground at ±width."""
    edge = np.cos(width)
    return _smooth((np.cos(a - center) - edge) / (1 - edge))


def _wave(phase):
    return .5 + .5 * np.cos(phase)


def _facet(phase):
    """Straight bias edges meeting on a point."""
    return abs((phase + np.pi) % (2*np.pi) - np.pi) / np.pi


def _pattern(code, a, d):
    """Return hem lift and outward relief in mm, before fitting the waist.

    a is a column of elliptical angles (zero at the front); d a row of
    distances down the panel, normalized from waist (0) to hem (1).
    Interleaved peaks and valleys roll the cloth back into the same shell:
    even the tiered skirts have no dangling or intersecting second skin.
    """
    if code == '010':  # five lily bells, each petal tucked under the next
        petal = _wave(5*a)
        lip = _wave(5*a + 1.8*d)
        return 18 - 30*petal, 9 + 16*lip + 7*petal*np.sin(np.pi*d)
    if code == '021':  # mirrored vents, twin raised channels on the front
        rib = _lobe(abs(a), .62 + .20*d, .42)
        return -11 + 27*abs(np.sin(a)), 6 + 14*rib + 4*_wave(4*a)
    if code == '021x':  # crescent carried diagonally around the side
        crescent = _lobe(a, -.3 - 1.3*d, 1.7)
        return 7 + 24*np.cos(a - .76), 6 + 20*crescent + 4*_wave(2*a + d)
    if code == '023':  # gathered at one side; twist opens into a ruffle
        turn = a + .86*d*d
        return 6 + 28*np.sin(a + .4), 7 + (5 + 20*_lobe(a, -.87, 1.8))*_wave(5*turn)
    if code == '024':  # off-centre apron with a raised placket
        seam = .73 - .38*d
        return 24 - 39*_lobe(a, .25, 1.19), 4 + 12*_lobe(a, seam, .39)
    if code == '024y':  # the two orchid leaves part at the centre
        leaf = _lobe(abs(a), .22 + .49*d, .65)
        return 21 - 37*_lobe(abs(a), .71, .78), 7 + 18*leaf + 6*_wave(3*a)
    if code == '025y':  # icicle points with a ridge on each face
        blade = _facet(5*a + .4)
        return 40*blade - 19, 8 + 18*(1 - blade) + 5*_wave(5*a - 3*d)
    if code == '027y':  # pressed, inward-facing pleat pair
        tuck = _lobe(abs(a), .42 + .10*d, .35)
        return 12 - 23*_lobe(a, 0, .94), 3 + 20*tuck + 3*_wave(2*a)
    if code == '033y':  # bias riding tails, scooped away from the front
        train = _lobe(a, np.pi - .38, 1.54)
        return 29 - 56*train, 6 + 17*train + 6*_wave(3*a + d)
    if code == '034':  # fitted pencil with a single narrow kick fold
        kick = _lobe(a, 1.05 - .33*d, .41)
        return -7 + 12*np.sin(a), 2 + 8*kick
    if code == '034y':  # fan ribs spread from a common front pleat
        fan = _lobe(a, .13, 1.43)*_wave(9*np.sin(a - .13)/(.55 + .72*d))
        return 18 - 34*_lobe(a, .13, 1.53), 7 + 20*fan + 4*_wave(3*a)
    if code == '036y':  # eight slanting knife pleats
        return 3 + 19*np.sin(a - .66), 5 + 20*_facet(8*(a - .39*d))
    if code == '037':  # fine crepe, light on the lifted side
        drift = _lobe(a, -1.18, 1.78)
        return 16 - 25*drift + 7*np.cos(5*a), 7 + (7 + 14*drift)*_wave(7*a + 1.3*d)
    if code == '037y':  # two staggered rows of orchid petals
        lip = .59 + .09*np.cos(3*a)
        tier = _smooth(1 - abs(d - lip)/.21)
        return 8 - 23*np.cos(3*a + 1.2), 6 + 20*tier + 9*_wave(3*a + 1.2)
    if code == '039y':  # short bell, softly turned scallops
        bell = np.sin(np.pi*.82*d)
        return 27 - 15*np.cos(6*a), 6 + 19*bell + 10*_wave(6*a)
    if code == '041':  # twin rear wings, scalloped lace below the velvet lip
        wing = _lobe(abs(a), 2.43, .93)
        tier = _smooth(1 - abs(d - (.68 - .06*wing))/.18)
        return 19 - 34*wing - 4*np.cos(6*a), 6 + 17*wing + 15*tier + 6*_wave(6*a)
    if code == '044y':  # unequal leather laps and a sharp diagonal turn
        edge = _facet(a - .58 + 1.43*d)
        lap = np.minimum(64*_facet(a + .85), 42*_facet(a - 1.13) + 9)
        return lap - 7, 4 + 16*_smooth(1 - edge/.16)
    if code == '048y':  # alternating long and short leaf points
        teeth = _facet(6*a)
        return 34*teeth - 12 - 12*np.cos(3*a), 5 + 18*_wave(6*a + 2*d) + 5*_wave(3*a)
    if code == '050y':  # inverted box pleats with widening flat faces
        valley = _smooth((_facet(5*a) - (.42 - .27*d))/.18)
        return 19 - 28*np.minimum(1., 1.5*_facet(5*a)), 4 + 18*valley
    if code == '052':  # swept, overlapping white feather arcs
        plume = _wave(4*a - 2.3*d*d)
        return 1 - 22*np.cos(2*a + .6), 9 + 16*plume + 5*_wave(4*a - 3.1*d)
    if code == '052y':  # cascading broken ridges
        fall = _facet(4*a - .86)
        return 44*fall - 18 - 8*np.cos(a + .58), 7 + 19*_facet(4*a + 1.7*fall - 2.2*d)
    if code == '090':  # overlapping tulip tips turning up at the front
        petal = _lobe(abs(a), .95 - .45*d, .74)
        return -8 + 45*_lobe(a, 0, 1.15), 7 + 18*petal + 5*_wave(2*a)
    if code == '091':  # layered bud: full mid-panel, turned-in hem
        bud = _wave(4*a + 2*d)*np.sin(np.pi*d)
        return 3 - 16*np.cos(4*a), 6 + 21*bud + 6*_wave(4*a - 2*d)
    if code == '091y':  # two fine, offset porcelain steps
        step = .06*np.sin(3*a)
        tier = _smooth(1 - abs(d - .43 - step)/.18) + _smooth(1 - abs(d - .83 + step)/.16)
        return 15 + 9*np.cos(3*a), 5 + 19*tier + 3*_wave(3*a)
    if code == '092y':  # unequal sails, filled on opposing biases
        sail = _lobe(a, -.55 + .8*d, 1.27)
        return -14 + 51*_facet(2*a + 1.2), 5 + 22*sail + 13*_lobe(a, 2.6 - .5*d, 1.1)
    if code == '093':  # rose gathering pulled tight on the right
        gather = _lobe(a, .74, 1.55)
        return 26*_lobe(a, .77, 1.3), 6 + 21*gather*_wave(7*a - 3*d) + 5*_wave(2*a)
    if code == '093y':  # flight on the bias, with a rolled free edge
        flight = _lobe(a, -.83, 1.44)
        curl = _smooth(1 - abs(d - .84)/.18)
        return -3 + 52*flight, 7 + 14*curl + (7 + 16*flight)*_wave(3*a + 2*d)
    if code == '099y':  # intersecting mountain and valley folds
        diamond = np.abs(_facet(5*a) - _facet(2*np.pi*d))
        return 36*_facet(5*a) - 15, 7 + 21*diamond
    if code == '107':  # straight front flap between the two slits
        welt = _lobe(abs(a), .68, .29)
        return -6 + 19*_smooth((abs(a) - .58)/.57), 4 + 10*welt + 3*_wave(2*a)
    if code == '107q':  # tail swept to one side, opening into three plumes
        tail = _lobe(a, 2.16, 1.12)
        return 37 - 45*tail, 6 + tail*(12 + 14*_wave(6*a + 3*d))
    if code == '114y':  # inverted V between two long rear tails
        split = _smooth(1 - (np.pi - abs(a))/.55)
        tails = _lobe(abs(a), 2.52, .63)
        return 10 + 33*split - 25*tails, 5 + 17*_lobe(abs(a), 2.37 + .2*d, .61)
    if code == '145':  # long rear helix
        spiral = _wave(3*a - 4.7*d)
        return 22 + 29*np.cos(a), 8 + (17 - 7*np.cos(a))*spiral
    if code == '163':  # slanted, hinged pages with one free edge apiece
        fold = _facet(4*a - 2.5*d)
        return 7 + 32*_facet(4*a - 2.5), 6 + 19*fold**2
    raise KeyError(code)


def _drape(code, look, tab, a, t):
    lift, fold = _pattern(code, a[:, None], 1 - t[None, :])
    hem_y = look.hem + .001*lift[:, 0]
    if look.accent == 'bias':
        r0, _, cx0, _ = tab.sample(a, np.full_like(a, look.hem))
        hem_y += .070 * (cx0 + r0 * _AR * np.sin(a))
    for side in _openings(code, look):
        hem_y = np.maximum(hem_y, _SLIT_Y - abs(a - side) / _SLIT_K)
    return hem_y, fold


def _topline(code, a):
    return _top(a) + _WAIST_LIFT.get(code, 0.)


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
    for side in _openings(code, look):
        a = np.concatenate((a,[side + d for d in (-.32,-.15,-.05,0.,.05,.15,.32)]))
    a = np.unique(np.round(a, 10))
    a[0], a[-1] = -np.pi, np.pi
    na = len(a)-1
    trow = np.linspace(0., 1., nr)
    if code == '041':
        # Keep the original 20/15/14/10/9 rows, independent of the new
        # wing drop: the upper yoke shares the very same triangle budget.
        for lip in (.255, .39):
            if np.abs(trow - lip).min() > .012:
                trow = np.sort(np.append(trow, lip))
    hem_y, fold = _drape(code, look, tab, a, trow)
    top = _topline(code, a)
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
    # Only positive relief outside the eased lining. Compress it at
    # raised openings, without disturbing the shared waist compensation.
    ease += .001 * np.broadcast_to(fold, y.shape).ravel() * _smooth((.945 - yy) / .115)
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
    # Keep both UV endpoints, but weld their geometry and lighting exactly.
    rows = np.count_nonzero(aa == -np.pi)
    pos[-rows:] = pos[:rows]
    w[-rows:] = w[:rows]
    n_shell = _normals(pos, faces)
    seam = n_shell[:rows] + n_shell[-rows:]
    n_shell[:rows] = n_shell[-rows:] = seam / np.linalg.norm(seam, axis=1, keepdims=True)

    # Lining: same cut, slid inward along the contour ray, reversed winding.
    n0 = len(pos)
    lpos = pos.copy()
    lpos[:,0] -= _LINING_IN * _AR * np.sin(aa)
    lpos[:,2] -= _LINING_IN * np.cos(aa)
    lpos[-rows:] = lpos[:rows]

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
        hy, fold = _drape(code, look, tab, a[0], t[:, 0])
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
            cloth = skirt_art.decorate(code, a, t, cloth, trim, fold.T, thread)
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
