"""Undertow: an opaque trumpet column under a tide-cut mantle and two wave cuffs."""
import numpy as np

from atelier import shell
from blender_pattern import _section, _torso


def build(body, level):
    if not isinstance(level, (int, np.integer)) or not 0 <= level < 5:
        raise ValueError("Expected LOD 0..4")
    # Longitudinal sections run meridian to meridian, never through the arms.
    around, stations, wings, cuff_cols = ((54, 22, 25, 20), (46, 19, 22, 16),
        (34, 15, 17, 12), (24, 10, 12, 9), (16, 8, 8, 7))[level]
    waist = _torso(_section(np.asarray(body['p'])[body['f']], 1.01), 1.01)
    left, right = waist[:,0].min(), waist[:,0].max()
    sx, cx = (right-left)/.2656, (left+right)*.5
    out = []

    def make(grid, material, dye, binding, gauge):
        grid = np.array(grid)
        grid[...,0] = cx+sx*grid[...,0]
        out.append((shell(grid, gauge), material, dye, binding))

    a = np.linspace(-np.pi-.006, np.pi+.006, around+1)
    c, s = np.cos(a), np.sin(a)
    top = 1.238 + .013*c - .04*s*s
    foot = .630 + .062*c - .029*np.maximum(-c,0)**2
    grid = []
    for v in np.linspace(0,1,stations):
        y = top*(1-v)+foot*v
        ys = [.50,.75,.87,.95,1.,1.05,1.10,1.15,1.20,1.225,1.26]
        x = np.interp(y,ys,[.240,.195,.184,.184,.163,.134,.115,.132,.152,.155,.162])
        zf = np.interp(y,ys,[.135,.105,.099,.113,.114,.112,.119,.132,.164,.17,.163])
        zb = np.interp(y,ys,[.165,.122,.144,.147,.127,.094,.088,.101,.119,.125,.126])
        kick = np.maximum((.855-y)/.29,0)**1.55
        flute = kick*(.014+.011*np.cos(5*a+.8*v))*(1-.58*c)
        grid.append(np.stack(((x+flute)*s, y, (zf-zb)*.5 + ((zf+zb)*.5+flute)*c),-1))
    make(grid,'silk','243e59','dress',.0021)

    # One continuous U-shawl: both end rows also serve as the sleeve head
    # patterns. The middle cascades down the BACK, never across the neck.
    pin = np.linspace(0,1,cuff_cols)

    def cape(k, u):
        end = np.abs(k)**2.5
        # Wrap like a stole at the shoulder; release into a broad scalloped back.
        z0 = .115 - .238*u
        y0 = 1.255 + .132*np.sin(np.pi*u)
        z = (-.136-.074*u-.012*np.sin(3*np.pi*k)*u)*(1-end) + z0*end
        y = (1.307-(.39+.035*np.cos(2*np.pi*k))*u)*(1-end) + y0*end
        y += .18*np.sin(np.pi*end)*(1-u)**.75
        # Roll over the shoulder rather than leaving a pointed stand-up corner.
        shoulder = 1.390 + .003*np.sin(np.pi*u) - .003*k*k
        y -= .006*np.logaddexp(0,(y-shoulder)/.006)
        x = k*(.142+.098*u*(1-end))
        # Ease the seat away from the dropping back edge.
        z -= .040*(1-end)*np.sin(np.pi*u)
        return np.stack((x+0*u,y,z),-1)

    make([cape(k,pin) for k in np.linspace(-1,1,2*wings+1)],
         'chiffon','4d8294','dress',.00165)

    for hand in (-1,1):
        seed = cape(hand,pin)
        grid = []
        for t in np.linspace(0,1,wings):
            # A soft, spiral underarm opening stays slightly overlapped at cuff.
            # As the wrist turns, the rear lobe drops lower than the front.
            h = .183 + .238*t + .014*t*np.cos(2*np.pi*pin+.5)
            phi = -.9*t + (np.pi + 3.18*t)*pin
            radius = .069 + .031*t*t + .011*t*t*np.cos(3*phi+.85)
            dy = radius*np.sin(phi)/np.hypot(1,.93)
            ring = np.stack((hand*(h+.93*dy),1.45-.93*h+dy,
                             -.019 + radius*np.cos(phi)),-1)
            blend = min(1.,t*4)
            grid.append((1-blend)*seed + blend*ring)
        make(grid,'organza','5d98af','fit',.00155)
    return out
