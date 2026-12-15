"""Couture embroidery painted on the evening tights fabric, in UV atlas pixels.

The leg islands sit at u<594, mirrored about u=297: `across` = distance inward
from the outer texture edge (u or 594-u). Landmark rows measured on CD_033:
ankle v~715, calf v~560-710, knee v~520-560, hem v~380-455. The rear centreline
is kept clear so no motif crosses the back seam; the island's inner edge is
avoided likewise.
"""
import numpy as np

FRONT = 205.   # shin front centre across ~201-212
HEM = {'800':431, '803':401, '804':401, '812':405,
       '813':382, '814':386, '815':393, '816':378}


def _lum(c):
    return c @ np.array([.3, .6, .1])


class Stitcher:
    """Layered satin-stitch painter over the flat two-tone stocking fabric."""

    def __init__(self, rgb, base, detail):
        self.c = rgb.astype(np.float32)
        self.base, self.detail = base, detail
        if _lum(base) < _lum(detail):                     # dark fabric
            self.ink = base * .38
            self.shade = base * .74
            self.mid = base * .35 + detail * .65
            self.body = detail
            self.gloss = detail + (255 - detail) * .42
            self.shadow = base * .8
        else:                                             # light fabric
            self.ink = detail * .42
            self.shade = detail * .70
            self.mid = detail * .92
            self.body = detail * 1.0
            self.gloss = np.minimum(detail * 1.15 + 8, 255)
            self.shadow = detail * .85
        self.accent = self.body                            # per-design override

    def lace(self, code):
        # Vary the weave density below a pointed scallop. The liner stays
        # solid: these meshes replace the lower leg, not a layer above it.
        top = HEM[code]
        y, x = np.ogrid[-16:126, :594]
        x = np.minimum(x,594-x)
        cloth = self.c[top-16:top+126,:594]
        hem = 28 + 6*np.cos(x*np.pi/15) + 11*np.maximum(0,1-abs(x-205)/28)
        grid = np.minimum((x+y*.78)%15, (x-y*.78)%15)<2.9
        petal = abs(np.cos(x*np.pi/7.5)+np.cos(y*np.pi/8))>1.18
        light = _lum(self.base)>155
        liner = np.array([207,166,157] if light else [167,114,107],np.float32)
        net = np.where(grid[...,None],self.base*.84, self.base*.55+liner*.45)
        edge = np.where((petal | (abs(y-hem)<3))[...,None],self.mid,self.base*.8)
        textile = np.where((y<=hem)[...,None],edge,net)
        opacity = np.clip((118-y)/46,0,1).astype('f')
        cloth += (textile-cloth)*opacity[...,None]

    # ---- low level --------------------------------------------------------
    def _box(self, pts, pad):
        x0 = int(np.clip(pts[:, 0].min() - pad, 0, 1023))
        x1 = int(np.clip(pts[:, 0].max() + pad + 1, 1, 1024))
        y0 = int(np.clip(pts[:, 1].min() - pad, 0, 1023))
        y1 = int(np.clip(pts[:, 1].max() + pad + 1, 1, 1024))
        return slice(y0, y1), slice(x0, x1)

    def _fill(self, sl, dist, width, color, alpha):
        """Antialiased fill of dist<=width on sub-slices, with thread grain."""
        al = np.clip((width - dist) / 2.6 + .5, 0, 1) * alpha
        if not al.any():
            return
        y, x = np.ogrid[sl]
        grain = (np.sin(x*12.9898+y*78.233)*43758.5453) % 1
        col = color * (.95 + .10 * grain[...,None])
        self.c[sl] += (col - self.c[sl]) * al[..., None]

    def stroke(self, pts, widths, color, alpha=1.0, sides='B', halo=.0):
        """Tapered capsule polyline. pts are (across, v); mirrored per island.

        sides: 'B' both legs, 'L' only the u<297 island, 'R' only u>297.
        """
        pts = np.asarray(pts, np.float32)
        widths = np.broadcast_to(np.asarray(widths, np.float32), (len(pts),))
        for side in ('L', 'R') if sides == 'B' else (sides,):
            q = pts.copy()
            if side == 'R':
                q[:, 0] = 594 - q[:, 0]
            pad = widths.max() + 6
            sy, sx = self._box(q, pad)
            vv, uu = np.ogrid[sy,sx]
            dist = np.full((len(vv),uu.size), 1e9, np.float32)
            tw = np.zeros_like(dist)
            for i in range(len(q) - 1):
                ax, ay = q[i]; bx, by = q[i + 1]
                dx, dy = bx - ax, by - ay
                t = np.clip(((uu - ax) * dx + (vv - ay) * dy)
                            / max(dx * dx + dy * dy, 1e-9), 0, 1)
                d = np.hypot(uu - (ax + t * dx), vv - (ay + t * dy))
                better = d < dist
                dist[better] = d[better]
                tw[better] = widths[i] + (widths[i + 1] - widths[i]) * t[better]
            if halo:
                self._fill((sy, sx), dist, tw + halo, self.ink, .55)
            self._fill((sy, sx), dist, tw, color, alpha)

    def disc(self, a, v, rx, ry, color, alpha=1.0, sides='B', halo=.0, rot=.0):
        """Rotated ellipse (rx,ry in px, rot radians) centred at (across, v)."""
        for side in ('L', 'R') if sides == 'B' else (sides,):
            x = a if side == 'L' else 594 - a
            r = max(rx, ry)
            pts = np.array([[x - r - 3, v - r - 3], [x + r + 3, v + r + 3]])
            sy, sx = self._box(pts, 2)
            vv, uu = np.ogrid[sy,sx]
            uu, vv = uu-x, vv-v
            ca, sa = np.cos(rot), np.sin(rot)
            du, dv = uu * ca + vv * sa, vv * ca - uu * sa
            d = np.hypot(du / rx, dv / ry) * r
            if halo:
                self._fill((sy, sx), d, r + halo, self.ink, .55)
            self._fill((sy, sx), d, r, color, alpha)

    # ---- higher-level helpers --------------------------------------------
    def leaf(self, a0, v0, a1, v1, w, color, sides='B', alpha=1.0):
        """Satin-stitch leaf: pointed-oval as a tapered stroke."""
        pts, ws = [], []
        for i in range(9):
            t = i / 8
            a = a0 + (a1 - a0) * t
            v = v0 + (v1 - v0) * t
            pts.append((a, v))
            ws.append(max(.8, w * np.sin(np.pi * t) ** .7))
        self.stroke(pts, ws, color, alpha, sides, halo=1.4)

    def arc(self, a, v, r, t0, t1, width, color, alpha=1.0, sides='B',
            n=40, halo=.0):
        """Circular arc around (across,v), angles in radians (0=+u, cw in v)."""
        ts = np.linspace(t0, t1, n)
        pts = np.stack([a + r * np.cos(ts), v + r * np.sin(ts)], 1)
        self.stroke(pts, width, color, alpha, sides, halo=halo)

    def sweep(self, ctrl, width, color, alpha=1.0, sides='B', n=64, halo=.0):
        """Smooth Catmull-Rom sweep through (across, v) control points."""
        p = np.asarray(ctrl, np.float32)
        ext = np.vstack([p[0] * 2 - p[1], p, p[-1] * 2 - p[-2]])
        pts = []
        for i in range(len(p) - 1):
            for t in np.linspace(0, 1, max(2, n // (len(p) - 1)), False):
                a = ext[i:i + 4]
                pts.append(.5 * (2 * a[1] + (-a[0] + a[2]) * t
                                 + (2 * a[0] - 5 * a[1] + 4 * a[2] - a[3]) * t * t
                                 + (-a[0] + 3 * a[1] - 3 * a[2] + a[3]) * t**3))
        pts = np.array(pts)
        self.stroke(pts, width, color, alpha, sides, halo=halo)
        return pts


# ==========================================================================
# Motifs — each code gets a distinct couture treatment on the calf field.
# ==========================================================================

def _plume(s):
    """'800' — a long ostrich plume sweeping the outer calf of one leg."""
    spine = s.sweep([(152, 748), (166, 690), (186, 612), (201, 545), (206, 478)],
                    1.7, s.gloss, sides='L', n=110, halo=1.8)
    # Barbs: fine tapered strokes leaving the spine, tips dropping down-outer.
    for i, (a, v) in enumerate(spine[4:-6:3]):
        frac = (v - 470) / 270
        ln = 9 + 17 * np.sin(np.pi * np.clip(frac, 0, 1)) ** .9
        tone = [s.mid, s.body, s.body][i % 3]
        for sign, spread in ((1, .42), (-1, .30)):
            s.stroke([(a, v), (a + sign * ln, v + ln * spread)],
                     [1.5, .3], tone, .9, 'L', halo=.8)
    # Companion sprig on the other leg, higher and smaller.
    spine2 = s.sweep([(176, 590), (190, 548), (200, 508)], 1.3, s.gloss,
                     sides='R', n=40, halo=1.5)
    for a, v in spine2[4:-3:3]:
        for sign in (-1, 1):
            s.stroke([(a, v), (a + sign * 10, v + 6)], [1.2, .3], s.body, .85,
                     'R', halo=.7)
    for a, v, r in ((154, 742, 2.2), (160, 750, 1.7), (149, 752, 1.4)):
        s.disc(a, v, r, r, s.gloss, .9, 'L')


def _fern(s):
    """'803' — silver frost fern climbing the front of both shins."""
    s.accent = np.array([.58, .62, .75]) * 255
    spine = s.sweep([(200, 640), (188, 596), (182, 545), (190, 500)],
                    1.6, s.body, sides='B', n=90, halo=1.6)
    for i, (a, v) in enumerate(spine[3:-4:4]):
        t = (640 - v) / 145
        ln = 16 - 11 * t
        for sign, dd in ((1, -.62), (-1, -.62)):
            s.leaf(a, v, a + sign * ln, v + ln * dd, 3.4 - 1.6 * t,
                   s.gloss if i % 2 else s.body)
    # Fiddlehead curl at the tip.
    s.arc(190, 497, 7, .4, 4.4, 1.4, s.body, sides='B', halo=1.2)
    s.disc(190, 490, 2.6, 2.6, s.gloss, .9)
    for a, v in ((197, 628), (179, 566), (186, 512), (203, 610), (175, 598)):
        s.disc(a, v, 1.4, 1.4, s.accent, .85)


def _inlay(s):
    """'804' — art-nouveau whiplash inlay, tonal dark-on-light linework."""
    s.accent = s.detail * .62
    for off in (0., 6.):
        s.sweep([(150 + off, 660), (178 + off * .4, 596), (170 + off, 528),
                 (196 + off * .5, 474)], 1.9 if off else 2.8,
                s.shade if off else s.mid, 1., 'B', n=90, halo=1.2 if not off else 0)
    s.sweep([(228, 668), (238, 600), (230, 540), (244, 490)], 1.8, s.shade,
            .9, 'B', n=80)
    # Iris buds and their folded leaves at the curve hearts.
    for a, v, r in ((172, 585, .0), (238, 596, .0)):
        s.leaf(a, v + 6, a, v - 22, 5.5, s.mid)
        s.leaf(a - 4, v + 4, a - 11, v - 9, 3.2, s.shade)
        s.leaf(a + 4, v + 4, a + 10, v - 8, 3.2, s.shade)
        s.disc(a, v - 25, 3.2, 4.6, s.body, .95, halo=1.2)
        s.disc(a, v - 20, 1.5, 2.2, s.gloss, .8)
    for a, v in ((166, 648), (172, 538), (240, 560), (152, 620), (232, 520)):
        s.disc(a, v, 1.8, 1.8, s.accent, .9)


def _constellation(s):
    """'812' — crescent and a rising star chain over the outer calf."""
    s.accent = np.array([.80, .68, .55]) * 255     # muted champagne
    # Crescent on the left leg only: pale disc cut by a shadowed one.
    s.disc(168, 622, 15, 15, s.gloss, .95, 'L', halo=1.6)
    s.disc(161, 616, 13, 13, s.base, .97, 'L')
    # Constellation arc climbing the front; 4-point stars and bead links.
    stars = [(170, 700, 4.5), (190, 662, 6.0), (184, 618, 3.6),
             (205, 580, 5.2), (198, 540, 3.8), (212, 500, 5.6)]
    chain = s.sweep([(ac, v) for ac, v, _ in stars], .9, s.accent, .55, 'B',
                    n=120)
    for a, v in chain[::11]:
        s.disc(a, v, 1.1, 1.1, s.accent, .9)
    for a, v, r in stars:
        s.stroke([(a - r, v), (a, v), (a + r, v)], [.3, 2.0, .3],
                 s.gloss, .95, 'B', halo=.9)
        s.stroke([(a, v - r * 1.15), (a, v), (a, v + r * 1.15)],
                 [.3, 2.0, .3], s.gloss, .95, 'B')
        s.disc(a, v, 1.6, 1.6, s.accent, .95)
    s.disc(152, 690, 2.0, 2.0, s.body, .9, 'L')
    s.disc(212, 640, 1.6, 1.6, s.accent, .9, 'L')


def _lacing(s):
    """'813' — braided corset lacing with tiny bows down the shin front."""
    s.accent = np.array([.78, .60, .42]) * 255
    top, bot = 552., 702.
    for side in (-1, 1):
        a = FRONT + side * 13
        # Braided edge cord: two strands twisting around each other.
        t = np.linspace(0, 1, 60)
        for ph in (0., np.pi):
            pts = np.stack([a + 2.2 * np.sin(t * (bot - top) * .34 + ph),
                            top + t * (bot - top)], 1)
            s.stroke(pts, 1.5, s.body if ph else s.shade, .95, 'B', halo=1.0)
    # Criss-cross laces, alternating which diagonal lies on top.
    rows = np.arange(top + 12, bot - 4, 19)
    for i, v in enumerate(rows):
        s.stroke([(FRONT - 12, v - 7), (FRONT + 12, v + 7)], 2.6,
                 s.accent if i % 2 else s.body, .95, 'B', halo=1.1)
        s.stroke([(FRONT + 12, v - 7), (FRONT - 12, v + 7)], 2.6,
                 s.body if i % 2 else s.accent, .95, 'B', halo=1.1)
        s.disc(FRONT - 12, v - 7, 1.8, 1.8, s.ink, .9)
        s.disc(FRONT + 12, v - 7, 1.8, 1.8, s.ink, .9)
    # Tiny bows crowning and closing the placket.
    for v in (top - 8, bot + 8):
        for sign in (-1, 1):
            s.stroke([(FRONT, v), (FRONT + sign * 11, v - 6),
                      (FRONT + sign * 4, v + 2), (FRONT, v)], 2.0,
                     s.body, .95, 'B', halo=1.0)
            s.stroke([(FRONT, v + 1), (FRONT + sign * 8, v + 12)],
                     [1.6, .5], s.mid, .9, 'B')
        s.disc(FRONT, v, 2.6, 2.4, s.gloss, .95, 'B', halo=1.0)


def _wisteria(s):
    """'814' — a wisteria garland trailing diagonally over the calf."""
    s.accent = np.array([.74, .68, .85]) * 255
    vine = s.sweep([(156, 690), (168, 620), (186, 565), (204, 520), (208, 480)],
                   1.8, s.shade, sides='B', n=110, halo=1.6)
    # Pendant racemes: drooping bell clusters at the vine's lower nodes.
    for k, (a, v) in enumerate(vine[14:-12:13]):
        n = 4 - min(2, k // 2)
        for j in range(n):
            dx = (j - (n - 1) / 2) * 6.5
            s.stroke([(a, v + 2), (a + dx, v + 10)], .8, s.shade, .9, 'B')
            s.disc(a + dx, v + 13, 2.6, 3.4,
                   s.accent if j % 2 else s.body, .95, 'B', halo=1.1)
        s.disc(a + n * 3 - 4, v + 20 + k, 1.7, 2.4, s.gloss, .9, 'B')
    # Paired leaves at the upper nodes.
    for a, v in vine[40::22]:
        s.leaf(a, v, a + 13, v - 5, 3.0, s.mid)
        s.leaf(a, v, a - 12, v - 6, 3.0, s.mid)


def _rose(s):
    """'815' — velvet rose appliqué climbing the outer calf."""
    s.accent = np.array([.85, .55, .62]) * 255
    stem = s.sweep([(168, 706), (178, 650), (190, 596), (198, 545)],
                   1.8, s.shade, sides='B', n=100, halo=1.5)
    for a, v, sign in ((175, 660, 1), (188, 585, -1), (196, 555, 1)):
        s.leaf(a, v, a + sign * 14, v - 8, 3.6, s.mid)
        s.leaf(a, v, a + sign * 14, v - 8, 1.1, s.gloss)
    # Roses as nested offset arcs — large to small up the stem.
    for a, v, r in ((193, 556, 11.5), (186, 614, 9.0), (176, 668, 6.5)):
        for k, rr in enumerate((r, r * .66, r * .34)):
            s.arc(a + rr * .18, v + rr * .12, rr, .5 + k, 5.4 + k * .8,
                  2.6 - k * .5, s.body if k != 1 else s.accent, .95,
                  'B', halo=1.2)
        s.disc(a + 1, v, 1.6, 1.6, s.ink, .9)
        s.disc(a - r * .5, v - r * .55, 1.4, 1.4, s.gloss, .9)
    # Two buds on short side shoots.
    for a, v in ((166, 705), (204, 528)):
        s.leaf(a, v + 10, a, v - 4, 3.6, s.accent)
        s.disc(a, v - 5, 2.4, 3.0, s.body, .9, 'B', halo=1.0)


def _peacock(s):
    """'816' — a peacock-eye plume rising over the outer shin."""
    s.accent = np.array([.30, .40, .45]) * 255     # muted deep teal
    spine = s.sweep([(160, 722), (170, 650), (186, 585), (199, 522)],
                    1.5, s.gloss, sides='B', n=110, halo=1.6)
    for a, v in spine[6:52:4]:
        ln = 6 + 9 * np.sin(np.pi * (722 - v) / 200)
        for sign in (-1, 1):
            s.stroke([(a, v), (a + sign * ln, v + ln * .5)], [1.0, .3],
                     s.mid, .8, 'B')
    # The eye: stacked offset ovals — outer rose ring, dark teal heart.
    ea, ev = 200, 505
    s.disc(ea, ev, 13, 18, s.body, .95, 'B', halo=1.8)
    s.disc(ea, ev + 1, 8.5, 12, s.accent, .95, 'B')
    s.disc(ea, ev + 1.5, 4.6, 6.5, s.ink, .95, 'B')
    s.disc(ea, ev - 4.5, 2.4, 2.8, s.gloss, .9, 'B')
    for da, dv in ((-14, 2), (14, 2), (-9, 20), (9, 20), (0, -22)):
        s.disc(ea + da, ev + dv, 1.5, 1.5, s.gloss, .85, 'B')


_MOTIFS = {'800': _plume, '803': _fern, '804': _inlay, '812': _constellation,
           '813': _lacing, '814': _wisteria, '815': _rose, '816': _peacock}


def paint(code, rgb, base, detail):
    """Return the stocking fabric with the code's embroidery composited."""
    fn = _MOTIFS.get(code)
    if fn is None:
        return rgb
    s = Stitcher(rgb, base.astype('f'), detail.astype('f'))
    s.lace(code)
    fn(s)
    return np.clip(s.c, 0, 255).astype(np.uint8)
