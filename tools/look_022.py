"""022 | Oblique velvet, pulled up at the left shoulder and right hip."""
import numpy as np

from atelier import shell
from blender_pattern import _outline, _section, _torso


def _measure(body):
    """Polar torso block. No design lines, fabrics, hems or arms in this block."""
    p, f = body['p'], body['f']
    # A welded underarm may have no separate section. Remove arm-dominated
    # triangles before taking supports, not just vertices beyond a fixed X.
    arm = np.array([any(word in s for word in ('Arm', 'Wrist', 'Hand', 'Finger'))
                    for s in body['palette']])
    influence = (arm[body['j']]*body['w']).sum(1)
    triangles = p[f[influence[f].mean(1) < .5]]
    levels = np.array([.90, .95, 1., 1.05, 1.10, 1.15, 1.20, 1.225,
                       1.25, 1.275, 1.30, 1.325, 1.345])
    angles = np.arange(64)*np.pi/32
    dirs = np.column_stack((np.sin(angles), np.cos(angles)))
    radii = []
    for h in levels:
        # Above the bust the section splits into neck and shoulder lobes, and
        # below the crotch into two legs. The garment wraps the union of the
        # lobes near the spine, not whichever single lobe is widest; a stray
        # hanging-hand strip far from the axis is still excluded.
        pieces = [piece for piece in _section(triangles, h)
                  if np.hypot(*piece.mean(axis=0)) < .18]
        ring = np.concatenate(pieces) if pieces else _torso(
            _section(triangles, h), h)
        radii.append(_outline(ring, np.zeros(2), dirs, dirs @ dirs.T))
    radii = np.array(radii)

    def radius(y, a):
        row = np.interp(y, levels, np.arange(len(levels)))
        col = np.mod(a, 2*np.pi)*32/np.pi
        i = np.minimum(row.astype(int), len(levels)-2)
        j = col.astype(int) % 64
        u, v = col-np.floor(col), row-i
        lo = radii[i, j]*(1-u) + radii[i, (j+1) % 64]*u
        hi = radii[i+1, j]*(1-u) + radii[i+1, (j+1) % 64]*u
        return lo*(1-v) + hi*v
    return radius


def _stations(top, hem, count):
    """Rows through three changing hip sections, independent of skirt length."""
    n = (count-3)*2//3
    top, hem = top[0], hem[0]
    chest = np.minimum(1.225, top-(top-1.05)*.18)
    return np.vstack((top, np.linspace(chest,1.05,n-1),
                      np.broadcast_to([[1.],[.95],[.90]], (3,len(top))),
                      np.linspace(.90,hem,count-n-2)[1:]))


def _shoulder(body, xs, arc, ease):
    """Drape a bias strip over measured sagittal sections at fixed widths."""
    # Swap X and Y for the section cutter: coordinates of each ring are (Y,Z).
    tri = body['p'][body['f']][:,:,[1,0,2]]
    a = np.arange(128)*np.pi/64
    dirs = np.stack((np.sin(a),np.cos(a)),1)
    origin = np.array([1.247,-.015])
    paths = []
    for x in xs:
        ring = np.concatenate(_section(tri,x))
        radius = _outline(ring,origin,dirs,dirs@dirs.T)
        r = np.interp(arc,a,radius,period=2*np.pi) + ease
        paths.append(np.stack((np.full(len(arc),x),origin[0]+r*np.sin(arc),
                               origin[1]+r*np.cos(arc)),1))
    return np.stack(paths,1)


def build(body, level):
    block = _measure(body)
    sides = (67, 57, 43, 33, 23)[level]
    # Fold lines sweep from left clavicle to right hip, then release diagonally
    # into a longer right back hem. Interpolate at the fitting stations too,
    # rather than bridging straight across the bust or the fullest hip.
    divisions = (25, 20, 16, 12, 10)[level]
    u, t = np.meshgrid(np.linspace(0, 1, sides), np.linspace(0, 1, divisions))
    angle = -np.pi + u*(2*np.pi+.085)
    left = np.maximum(np.sin(angle), 0)
    top = 1.244 + .071*left**2 - .088*left**10 - .035*np.maximum(-np.sin(angle),0)**6
    hem = .31 + .102*np.sin(angle) + .064*np.cos(angle)
    # Concentrate rows on the close-cut upper half.
    y = _stations(top, hem, divisions)
    hip = np.clip((.99-y)/.59, 0, 1.4)
    phase = 7*(y-1.05) - .75*np.sin(angle-.28)
    pleat = (.5+.5*np.cos(2*np.pi*phase))**2
    fullness = (.011 + .007*(np.maximum(np.cos(angle), 0))
                + .078*hip**1.7 + .022*hip*(1-np.sin(angle))*.5)
    lap = .004*np.clip((u-.95)/.05, 0, 1)
    r = block(y, angle) + fullness + lap + (.005+.009*hip)*pleat
    grid = np.stack((r*np.sin(angle), y, r*np.cos(angle)), axis=-1)
    dress = shell(grid[:, ::-1], .0022)

    # Bias facing, from front right waist up and over the left shoulder to
    # the rear ridge. Both long edges follow the dress rather than hovering.
    wide = (9, 8, 7, 5, 3)[level]
    shoulder = _shoulder(body, np.linspace(.072,.110,wide),
                         np.linspace(-.03,np.pi+.51,(26,24,22,20,18)[level]), .012)
    v, s = np.meshgrid(np.linspace(-1,1,wide), np.linspace(0,1,divisions))
    end = shoulder[0]
    a = (-.98+.12*v)*(1-s) + np.arctan2(end[:,0],end[:,2])*s
    y = (1.018+.012*v)*(1-s)+end[:,1]*s
    phase = 7*(y-1.05)-.75*np.sin(a-.28)
    base = block(y,a)+.014+.007*np.maximum(np.cos(a),0)
    r = base + .005*(.5+.5*np.cos(2*np.pi*phase))**2+.006*(1-v*v)
    r += s**5*(np.hypot(end[:,0],end[:,2])-r[-1])
    front = np.stack((r*np.sin(a),y,r*np.cos(a)),-1)
    sash = shell(np.concatenate((front,shoulder[1:])), .0016)
    return [(dress, 'velvet', '241C29', 'dress'), (sash, 'satin', '40313F', 'fit')]
