"""023, Moulin Rouge: a bias-cut bata with a single descending side volante."""
import numpy as np

from atelier import shell


# Sampling is across the whole cut, not per metre: the folds and the knee
# break stay at the same landmarks on all five meshes.
_CUT = ((49, 15, 10, 96, 8, 28), (41, 13, 9, 80, 7, 24),
        (33, 11, 8, 65, 5, 20), (23, 8, 6, 43, 4, 14),
        (13, 7, 5, 24, 3, 9))
_PI = np.pi


def _slice(tri, axis, value):
    a, b = tri, np.roll(tri, -1, axis=1)
    cut = (a[..., axis] < value) != (b[..., axis] < value)
    a, b = a[cut], b[cut]
    return (a + ((value - a[:, axis]) / (b[:, axis] - a[:, axis]))[:, None]
            * (b - a)).reshape(-1, 2, 3)


class _Form:
    """Convex cloth envelope spanning both legs, measured on the bind form."""
    def __init__(self, body):
        self.tri = np.asarray(body['p'])[body['f']]
        # Downward A-pose: upper arms, wrists and fingers cross waist and
        # chest heights. Only torso/leg faces may set a dress measurement.
        names = np.asarray(body['palette'])
        arm_slot = [name.rsplit('_', 1)[-1].startswith(
            ('Arm', 'Elbow', 'Wrist', 'Hand', 'Finger')) for name in names]
        arm_weights = (np.asarray(arm_slot)[body['j']] * body['w']).sum(axis=1)
        trunk = self.tri[arm_weights[body['f']].mean(axis=1) < .5]
        angles = np.arange(48) * (2 * _PI / 48)
        self.directions = np.column_stack((np.sin(angles), np.cos(angles)))
        self.heights = np.r_[np.arange(.15, 1.25, .025), 1.26]
        planes = []
        for y in self.heights:
            xz = _slice(trunk, 1, y).reshape(-1, 3)[:, [0, 2]]
            if not len(xz):
                raise ValueError(f'023 needs a complete bind form at y={y:.3f}')
            planes.append((xz @ self.directions.T).max(axis=0))
        self.planes = np.asarray(planes)
        self.trunk = trunk

    def section(self, a, y):
        """True section radius: ray-cast the actual (possibly concave) slice,
        so a fitted bodice can follow the bust instead of its convex hull."""
        a, y = np.broadcast_arrays(a, y)
        d = np.stack((np.sin(a), np.cos(a)), axis=-1)
        k = np.clip(np.searchsorted(self.heights, y) - 1, 0,
                    len(self.heights) - 2)
        t = (y - self.heights[k]) / (self.heights[k+1] - self.heights[k])
        out = np.empty(a.shape)
        for hh in range(len(self.heights) - 1):
            m = k == hh
            if not m.any():
                continue
            pair = []
            for kk in (hh, hh + 1):
                seg = _slice(self.trunk, 1, self.heights[kk])[:, :, [0, 2]]
                p1, e = seg[:, 0], seg[:, 1] - seg[:, 0]
                dd = d[m][:, None, :]
                den = dd[..., 0]*e[None, :, 1] - dd[..., 1]*e[None, :, 0]
                den = np.where(abs(den) > 1.e-14, den, np.inf)
                tt = (p1[:, 0]*e[:, 1] - p1[:, 1]*e[:, 0])[None, :] / den
                ss = (p1[:, 0]*dd[..., 1] - p1[:, 1]*dd[..., 0]) / den
                hit = (ss > -1.e-5) & (ss < 1+1.e-5) & (tt > 1.e-12)
                pair.append(np.where(hit, tt, np.inf).min(axis=1))
            lo, hi = pair
            both = np.isfinite(lo) & np.isfinite(hi)
            with np.errstate(invalid='ignore'):
                blend = lo + (hi-lo)*t[m]
            out[m] = np.where(both, blend, np.fmin(lo, hi))
        if not np.isfinite(out).all():
            raise ValueError('023 section cast escaped the bind form')
        return out

    def radius(self, a, y):
        a, y = np.broadcast_arrays(a, y)
        slopes = np.stack((np.sin(a), np.cos(a)), axis=-1) @ self.directions.T
        heights = self.heights
        k = np.clip(np.searchsorted(heights, y) - 1, 0, len(heights) - 2)
        t = ((y - heights[k]) / (heights[k+1] - heights[k]))[..., None]
        support = self.planes[k] + t * (self.planes[k+1] - self.planes[k])
        return np.divide(support, slopes, out=np.full_like(slopes, np.inf),
                         where=slopes > 0).min(axis=-1)

    def shoulder(self, length, across):
        # Trace from the front of the strap, over the *actual* shoulder,
        # to its back. No horizontal sleeve or fixed shoulder-height platform.
        s = np.linspace(0., 1., length)
        a = -.24 + (_PI + .48) * s
        dy, dz = np.sin(a), np.cos(a)
        columns = []
        for v in np.linspace(0., 1., across):
            x = .082 + .023*v
            segments = _slice(self.tri, 0, x)[:, :, 1:] - [1.235, 0.]
            base = segments[:, 0]
            ey, ez = (segments[:, 1] - base).T
            det = dy[:, None]*ez - dz[:, None]*ey
            usable = abs(det) > 1.e-10
            u = np.divide(base[:, 0]*dz[:, None] - base[:, 1]*dy[:, None],
                          det, out=np.full_like(det, -1), where=usable)
            dist = np.divide(base[:, 0]*ez - base[:, 1]*ey, det,
                             out=np.full_like(det, np.inf), where=usable)
            radius = np.where((u >= 0) & (u <= 1) & (dist > 0), dist, np.inf).min(axis=1)
            if not np.isfinite(radius).all():
                raise ValueError('023 shoulder cut needs a continuous shoulder section')
            turn = np.sin(_PI*s)**.8
            lift = .006 + .009*v + turn*v*(.007 + .004*np.cos(6*_PI*s))
            columns.append(np.column_stack((x + v*.042*turn, 1.235 + (radius+lift)*dy,
                                            (radius+lift)*dz)))
        return np.stack(columns, axis=1)


def _xyz(a, y, r):
    return np.stack((r*np.sin(a), y, r*np.cos(a)), axis=-1)


def _wrap_angle(u):
    a = _PI - .42 + (2*_PI + .84)*u
    return np.arctan2(1.55*np.sin(a), np.cos(a))


def _lap(a):
    """Overlap fraction of the crossed wrap edge at a rendered angle."""
    big = np.arctan2(np.sin(a)/1.55, np.cos(a))
    u = (np.where(big > _PI - .42, big, big + 2*_PI) - (_PI - .42)) / (2*_PI + .84)
    return np.clip((np.clip(u, 0., 1.) - .78)/.22, 0., 1.)**1.5


def _flare(a, y):
    # Below the knee, bias gores open towards the back; the front stays short.
    kick = np.clip((.67-y)/.36, 0, 1)
    rear = .5 - .5*np.cos(a)
    return kick**1.55 * (.048 + .066*rear + .010*np.cos(6*a))


def _top(a, lap):
    # Soft sweetheart bandeau: rises over the bust, cut low under the
    # lowered arm, a touch lower at the back where the wrap crosses.
    return (1.238 + .014*np.cos(1.7*a) - .012*np.cos(2*a)
            - .042*np.sin(a)**8 - .024*lap)


def _wrap(form, n, rows, kind, allowance):
    # Cut past centre back. The second edge crosses the first on the outside,
    # with a distinct diagonal fall; no coplanar duplicate side seams.
    u = np.linspace(0., 1., n)[None, :]
    a = _wrap_angle(u)
    lap = np.clip((u-.78)/.22, 0, 1)**1.5
    if kind == 'bodice':
        # Sample the bust apex explicitly, including on the coarsest mesh:
        # a chord skipping it would cut into the chest.
        key = np.array([0., .10, .24, .42, .64, .82, 1.])
        cuts = list(key)
        while len(cuts) < rows:
            j = int(np.argmax(np.diff(cuts)))
            cuts.insert(j+1, (cuts[j]+cuts[j+1])*.5)
        while len(cuts) > rows:
            j = min((j for j in range(1, len(cuts)-1) if cuts[j] != .10),
                    key=lambda j: cuts[j+1]-cuts[j-1])
            cuts.pop(j)
        v = np.asarray(cuts)[:, None]
        top = _top(a, lap)
        y = top*(1-v) + (1.014 + .023*np.sin(a-.42))*v
        # Hug at the neckline; a little more room over the wrap at the waist.
        # The sag term offsets the coarser meshes' chords into the slice.
        # Measure the local chord, not the jump across the ±π back seam.
        arc = np.diff(np.unwrap(a, axis=1), axis=1)
        step = np.maximum(np.pad(arc, ((0,0),(1,0)), mode='edge'),
                          np.pad(arc, ((0,0),(0,1)), mode='edge'))
        sec = form.section(a, y)
        ease = .0045 + .0030*v + .005*lap + sec*(1-np.cos(step/2)) + allowance
        ease = np.broadcast_to(ease, y.shape).copy()
        # Where the slice bulges between two rows, pad the chord out over it.
        bulge = np.maximum(0., form.section(a, (y[:-1]+y[1:])*.5)
                           - .5*(sec[:-1]+sec[1:]))
        ease[:-1] += bulge
        ease[1:] += bulge
        return shell(_xyz(a, y, sec + ease))

    lining = kind == 'lining'
    rear = .5 - .5*np.cos(a)
    # Fishtail hem: front stays above the calf, the back sweeps lower with a
    # double scallop; the wrap tail only dips slightly under it.
    hem = (.415 - .155*rear**2 - .026*lap + .012*np.cos(6*a)
           + .006*np.cos(11*a+1.2))
    if lining:
        hem += .032
    key = np.arange(7)/6
    cuts = list(key)
    while len(cuts) < rows:
        j = int(np.argmax(np.diff(cuts)))
        cuts.insert(j+1, (cuts[j]+cuts[j+1])*.5)
    v = np.asarray(cuts)
    # The hem is the last station: the fishtail drop interpolates smoothly
    # instead of bolting a separate tail onto the skirt.
    stat = np.empty((7, n))
    stat[:6] = np.array([1.066, .970, .898, .786, .688, .560])[:, None]
    stat[6] = hem[0]
    k = np.clip(np.searchsorted(key, v) - 1, 0, 5)
    t = (v - key[k]) / (key[k+1] - key[k])
    y = stat[k]*(1-t)[:, None] + stat[k+1]*t[:, None]
    flare = _flare(a, y)
    ease = (.009 if lining else .020) + allowance + flare + .009*lap
    if lining:
        ease -= .014*np.clip((.68-y)/.28,0,1)
    return shell(_xyz(a, y, form.radius(a, y) + ease))


def build(body, level):
    """Independent garment pieces in metres, Y up, +Z front; no shoes or hosiery."""
    sides, skirt_rows, top_rows, path, strips, strap = _CUT[level]
    form = _Form(body)
    # Extra chord ease protects the coarse polygon between angular samples.
    allowance = .19*(1/np.cos((2*_PI+.84)/(2*(sides-1))) - 1)
    bodice = _wrap(form, sides, top_rows, 'bodice', allowance)
    skirt = _wrap(form, sides, skirt_rows, 'skirt', allowance)
    lining = _wrap(form, sides, skirt_rows, 'lining', allowance)

    def dress_r(a, y):
        # The real outer dress surface at this angle and height, ease and
        # overlap included, so a sewn flounce can trace the flared profile.
        lap = _lap(a)
        top = _top(a, lap)
        waist = 1.014 + .023*np.sin(a-.42)
        bv = np.clip((top-y)/(top-waist), 0, 1)
        # Chord pads the bodice grows over its slice: take the largest
        # nearby section and the wrap's own angular sag as the surface.
        upper = y > .985
        sec = np.zeros_like(y)
        if upper.any():
            sec[upper] = np.maximum.reduce([form.section(a[upper], y[upper]+dy)
                                            for dy in (-.015, 0., .015)])
        big = np.arctan2(np.sin(a)/1.55, np.cos(a))
        step = (1.55/(np.cos(big)**2 + 1.55**2*np.sin(big)**2)
                * (2*_PI+.84)/(sides-1))
        rb = np.where(upper, sec + allowance + .0050 + .0030*bv
                      + .005*lap + sec*(1-np.cos(step/2)), -np.inf)
        rs = np.where(y < 1.10, form.radius(a, y) + allowance + .020
                      + _flare(a, y) + .009*lap, -np.inf)
        return np.maximum(rb, rs)

    # One volante grows out of the strap line at the front, runs down the
    # right side of the bodice and winds to the fishtail at the back. Its
    # sewn edge rides the dress surface; only the free edge bells and dips.
    def volante(s, v, under=False):
        a = .60 + 2.06*s + .13*np.sin(4.6*s)*(1-.30*s)
        y = 1.232 - .884*s
        wave = np.sin(2*_PI*(2.1*s + 1.45*s*s) + .45 + .5*v)
        curl = np.sin(2*_PI*(5.3*s + .8) - .85*v)
        w = .024 + .056*s**.95
        edge = dress_r(a, y) + .0045 + w*v*(.70 + .25*wave + .09*curl*v)
        drop = w*v*(.46 - .30*wave) + .008*v*curl
        if under:
            edge -= .0025 + .004*v
            drop += .015 + .012*v
        return shell(_xyz(a + .020*v*np.sin(2*_PI*1.7*s), y - drop, edge), .0013)

    # The upper ruffle moves with the bodice. The waist join is lapped under
    # the skirt flounce instead of weighting its top to the hip.
    v = np.linspace(0., 1., strips)[None, :]
    split = .30
    bust = volante(np.linspace(0., split, round(path*split)+1)[:, None], v)
    train = volante(np.linspace(split-.018, 1., round(path*(1-split)))[:, None], v)
    black = volante(np.linspace(split+.04, .97, max(12, path//2))[:, None],
                    np.linspace(0., 1., max(2, strips-2))[None, :], True)
    cap = shell(form.shoulder(strap, strips), .0013)
    red = ('satin', 'd33243')
    return [(bodice, 'velvet', '291722', 'fit'), (skirt, 'satin', 'a51932', 'skirt'),
            (lining, 'silk', '231821', 'skirt'), (bust, *red, 'fit'),
            (train, *red, 'skirt'), (black, 'silk', '231821', 'skirt'),
            (cap, 'silk', 'b62139', 'fit')]
