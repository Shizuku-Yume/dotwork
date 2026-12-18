"""010 Morning Swan: crossed feather bodice, three scalloped skirts and flyaway tails."""
from operator import index

import numpy as np

from atelier import shell
from blender_plume import plume


IVORY, GOLD, DAWN = "FFF3DC", "DFC08D", "EAB7BD"
TAU = 2 * np.pi


def _dress_form(body):
    """Measure cross sections, not an A-pose bounding box including the wrists."""
    heights = np.array([.73, .80, .88, .95, 1., 1.05, 1.10, 1.15, 1.20, 1.225, 1.26, 1.29])
    tri = np.asarray(body["p"])[body["f"]]
    end = np.roll(tri, -1, axis=1)
    profile = []
    for h in heights:
        hit = (tri[:, :, 1] < h) != (end[:, :, 1] < h)
        pts, fid = [], []
        for k in range(3):
            m = hit[:, k]
            a, b = tri[m, k], end[m, k]
            pts.append(a + ((h-a[:, 1]) / (b[:, 1]-a[:, 1]))[:, None] * (b-a))
            fid.append(np.flatnonzero(m))
        p, fid = np.vstack(pts), np.concatenate(fid)
        # Perpendicular distance to the two lowered arm axes in the bind pose.
        arm = ((h - 1.45 + .93*abs(p[:, 0]))**2 / (1+.93**2)
               + (p[:, 2]+.019)**2 < .052**2)
        s, fid = p[~arm], fid[~arm]
        # Hands and sleeve cuffs spill past the arm cylinder as detached lobes.
        # The section loops chain through shared edges (coincident crossings)
        # and within each straddling face; keep every component that spans the
        # midline, dropping the one-sided arm lobes.
        key = np.round(s[:, [0, 2]] * 1e4).astype(np.int64)
        _, kfirst, kcell = np.unique(key, axis=0, return_index=True, return_inverse=True)
        _, ffirst, fcell = np.unique(fid, return_index=True, return_inverse=True)
        root = np.arange(len(s))
        def find(i):
            while root[i] != i:
                i = root[i] = root[root[i]]
            return i
        for i in range(len(s)):
            for j in (kfirst[kcell[i]], ffirst[fcell[i]]):
                a_, b_ = find(i), find(j)
                if a_ != b_:
                    root[a_] = b_
        comp = np.fromiter((find(i) for i in range(len(s))), dtype=np.intp)
        size = np.bincount(comp)
        axis_dist = np.hypot((h - 1.45 + .93*abs(s[:, 0]))/np.hypot(1, .93),
                             s[:, 2]+.019)
        keep = [c for c in np.flatnonzero(size)
                if (s[comp == c, 0].min() < 0 < s[comp == c, 0].max()
                    or np.median(axis_dist[comp == c]) > .11)]
        s = s[np.isin(comp, keep)]
        if not len(s):
            raise ValueError(f"Missing complete body section at Y={h:g}")
        lo, hi = s.min(0), s.max(0)
        profile.append(((hi[0]-lo[0])/2, (hi[2]-lo[2])/2, (hi[2]+lo[2])/2))
    rx, rz, cz = np.array(profile).T

    def point(angle, y, ease):
        return np.stack(((np.interp(y, heights, rx)+ease)*np.sin(angle),
                         y, np.interp(y, heights, cz) +
                         (np.interp(y, heights, rz)+ease)*np.cos(angle)), axis=-1)
    return point


def _skirt_cut(angle, tier):
    root = .982 + .009*tier
    drop = (.211 - tier*.034 + (.025+.008*tier)*np.sin(angle-.37*tier)
            - .015*np.cos(angle))
    return root, drop - .012*np.cos((7-tier)*angle + .85*tier)


def _flounce(angle, fraction, tier):
    return (.017 + tier*.012 + (.040 + tier*.024)*fraction**1.35
            + .004*fraction*fraction*np.cos((7-tier)*angle + .85*tier))


def _wrap(point, level, tier):
    """An open, overlapping wrap. Each skirt has its own waist seam and free lining."""
    cols = (39, 33, 27, 21, 15)[level]
    rows = ((12, 10, 9, 7, 6) if tier is None else (7, 6, 5, 4, 3))[level]
    t, u = np.meshgrid(np.linspace(1, 0, rows), np.linspace(0, 1, cols), indexing="ij")
    seam = -.80 if tier is None else 2.45 + tier*.67
    a = seam + u*(TAU+.075)
    overlap = .003*u
    if tier is None:
        # Wing tips, not straps: the cut line dips under the bare shoulder.
        neckline = 1.213 + .056*np.cos(a)**2 + .009*np.sin(2*a)
        y = neckline*(1-t) + 1.005*t
        ease = .019 + overlap
    else:
        # Inner skirt long at left rear, outer scallops sweep upward at right hip.
        root, length = _skirt_cut(a, tier)
        y = root - t*length
        ease = _flounce(a, t, tier) + overlap
    return shell(point(a, y, ease), thickness=.0013)


def _feather(point, lod, angle, sweep, root, tip, halfwidth, stand, petal=False):
    """Sweep an actual solid vane around the fitted surface, including its shaft."""
    m = plume(lod, petal=petal)
    x, along, relief = m["p"].T
    t = along/.12
    y = root + (tip-root)*t
    a = angle + sweep*(.70*t + .30*t*t) + np.sign(tip-root)*x/.022*halfwidth
    p = point(a, y, stand(a, y, t) + relief*.48)
    f = m["f"].copy()
    # Both sides of the vane must use corresponding diagonals on the curved
    # wrap. Opposite diagonals on a thin, nonplanar quad can cross its lining
    # and flip normals into dark patches — petals curl too much to skip this.
    # Islands are contiguous ranges delimited by the (0,0,0) root pivots;
    # island 0 is the vane face, island 2 its lining at the same plan coords.
    root_i = np.flatnonzero((m["p"] == 0).all(1))
    g0 = np.arange(root_i[0]+1, root_i[1]-1)
    g2 = np.arange(root_i[2]+1, root_i[3]-1)
    twin = {tuple(m["p"][j, :2]): j for j in g2}
    f2b = np.array([twin.get(tuple(q), i)
                    for i, q in enumerate(m["p"][:, :2])])
    # Islands 0/2 are the vane face and its lining: identical grids, reversed.
    # Faces emit as root fan, two quad blocks, tip fan — pair quads by index.
    m_rows = (root_i[2]-root_i[1]-2)//2        # edge islands are rows x 2
    k_cols = (root_i[1]-root_i[0]-2)//m_rows
    g0 = np.arange(root_i[0]+1, root_i[1]-1)
    g2 = np.arange(root_i[2]+1, root_i[3]-1)
    twin = {tuple(m["p"][j, :2]): j for j in g2}
    f2b = np.array([twin.get(tuple(q), i)
                    for i, q in enumerate(m["p"][:, :2])])
    n_quad = (m_rows-1)*(k_cols-1)
    # Island face layout: root fan, two quad blocks, tip fan. Lining offset.
    i2s = 2*(k_cols-1) + 2*n_quad + 2*m_rows
    for i in range(n_quad):
        r, c = divmod(i, k_cols-1)
        j2 = r*(k_cols-1) + k_cols-2-c          # same cell, front grid order
        ta = (k_cols-1) + j2
        tb = ta + n_quad
        sa = i2s + (k_cols-1) + i
        sb = sa + n_quad
        f[sa], f[sb] = f2b[f[ta]][::-1], f2b[f[tb]][::-1]
    tri = p[f]
    fn = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    n = np.zeros_like(p)
    for corner in f.T:
        np.add.at(n, corner, fn)
    return dict(p=p.astype("f"), n=(n/np.linalg.norm(n, axis=1)[:, None]).astype("f"),
                f=f, uv=m["uv"])


def build(body, level):
    level = index(level)
    if level not in range(5):
        raise ValueError("level must be 0..4")
    point = _dress_form(body)
    pieces = [(_wrap(point, level, None), "satin", IVORY, "fit")]
    colors = (DAWN, GOLD, IVORY)
    for i in range(3):
        pieces.append((_wrap(point, level, i), ("organza", "silk", "satin")[i], colors[i], "skirt"))

    # Front wings cross at the breast. Behind, the quills converge at the back waist.
    quill_lod = (2, 2, 2, 3, 4)[level]
    for side in (-1, 1):
        for k in range((3, 3, 2, 2, 1)[level]):
            for rear in (False, True):
                root = np.pi + side*(.10+.05*k) if rear else side*(-.48-.04*k)
                tip = 1.286 - .016*k - (.008 if rear else 0)
                start = 1.054 + .024*k
                sweep = side*(.15+.10*k) if rear else side*(1.13-.18*k)
                width, lift = (.12, .016+.007*k) if rear else (.38, .028+.010*k)
                m = _feather(point, quill_lod, root, sweep, start, tip, width,
                             lambda a, y, t: (lift + (side+1)*(.006 if rear else .016)
                                              + (.022 if rear else .012)*t))
                pieces.append((m, "feather", IVORY if k != 1 else GOLD, "fit"))

    # Individual spooned petals lap across each tier's scallops.
    count = (8, 7, 5, 3, 1)[level]
    for i in range(3):
        for j in range(count):
            a = TAU*j/count + .80*i - .80
            root, length = _skirt_cut(a+.22, i)
            def stand(angle, y, t):
                seam, run = _skirt_cut(angle, i)
                return _flounce(angle, np.maximum((seam-y)/run, 0), i)*.55 + .008

            m = _feather(point, (3, 3, 3, 4, 4)[level], a, .22, root, root-length-.008,
                         .30+.04*i, stand, petal=True)
            pieces.append((m, "silk", colors[i], "skirt"))

    # Separate chiffon tails diverge from the rear waistband then curl back inward.
    for side in (-1, 1):
        rows = (16, 13, 10, 7, 4)[level]
        t, w = np.meshgrid(np.r_[0., np.linspace(.062, 1, rows-1)],
                           np.linspace(-1, 1, (5, 5, 4, 3, 2)[level]), indexing="ij")
        a = (np.pi + side*(.19+.39*np.sin(2.4*t)-.10*t*t)
             - w*(.055*(1-.55*t)+.018*np.sin(np.pi*t)))
        y = 1.052 - (.371 + .042*side)*t + .011*w*t
        ease = .020 + .070*np.minimum(t/.062, 1) + .080*t + .048*np.sin(np.pi*t)
        m = shell(point(a, y, ease+.002*w*w), .0011)
        pieces.append((m, "chiffon", DAWN, "train"))
    return pieces
