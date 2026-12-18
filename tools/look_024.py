"""Rain glass: a single-shouldered bias dress with a split falling sleeve."""
import numpy as np

from atelier import shell
from blender_pattern import _section, _torso


def build(body, level):
    if not isinstance(level, (int, np.integer)) or not 0 <= level < 5:
        raise ValueError("Expected LOD 0..4")
    # Grain runs along the bias; the diagonal hem goes down on the sleeve side.
    rows, gores, sleeve_stations, leaf_width = (
        (27, 52, 23, 15), (24, 52, 19, 13), (18, 40, 14, 10),
        (12, 28, 10, 7), (8, 18, 7, 5))[level]
    hip = _torso(_section(np.asarray(body['p'])[body['f']], .95), .95)
    scale = np.ptp(hip[:, 0]) / .316
    origin = (hip[:, 0].max() + hip[:, 0].min()) / 2
    pieces = []

    def add(grid, fabric, colour, mode, thickness):
        grid = np.asarray(grid)
        grid[..., 0] = origin + scale * grid[..., 0]
        pieces.append((shell(grid, thickness), fabric, colour, mode))

    def edge(t):
        return 1.237 - .019*np.sin(t) - .028*np.sin(t)**2

    def skirt(t, y):
        # Extra ease over bust/seat also keeps the long bias chords clear.
        marks = [.52, .75, .90, .95, 1., 1.05, 1.10, 1.15, 1.20, 1.225, 1.27]
        w = np.interp(y, marks, [.221,.192,.181,.177,.163,.134,.114,.129,.151,.152,.160])
        back = np.interp(y, marks, [.141,.127,.138,.141,.126,.092,.083,.10,.115,.118,.117])
        fore = np.interp(y, marks, [.125,.106,.10,.109,.111,.106,.115,.129,.165,.170,.155])
        c = np.cos(t)
        return np.stack((w*np.sin(t), y, .5*(fore-back+(fore+back)*c)), -1)

    def top(t):
        return skirt(t, edge(t))

    cross = np.linspace(0, 1, max(3, leaf_width//2))
    anchor = -.43 - .60*cross
    t = np.linspace(-np.pi+.003, np.pi+.012, gores+1)  # lapped centre-back seam
    t = np.sort(np.r_[t, anchor, -np.pi-anchor])
    hem = .647 + .101*np.sin(t-.36) - .020*np.cos(2*t)
    waist = np.full_like(t, 1.009)
    top_rows = max(3, round(rows*.45))
    grain = [skirt(t, edge(t)*(1-v)+waist*v) for v in np.linspace(0,1,top_rows)]
    seam = grain[-1]
    grain += [skirt(t, waist*(1-v)+hem*v) for v in np.linspace(0,1,rows-top_rows+2)[1:]]
    add(grain, 'satin', '627fa6', 'dress', .0022)

    # This is a true saddle. Both ends are angular intervals on the dress;
    # the split sleeve is picked up from its entire outboard selvedge.
    def saddle(v, u):
        a = -.43 - .60*u
        f, b = top(a), top(-np.pi-a)
        s = np.sin(np.pi*v)
        w = .5*(1-np.cos(np.pi*v))
        p = (1-w)*f + w*b
        p[...,0] = (1-s)*p[...,0] + s*(-.075-.080*u)
        p[...,1] += (.155-.012*u)*s
        p[...,2] -= .060*s*min(1.35, 2.1*v)
        return p

    across_shoulder = np.linspace(0, 1, max(5, sleeve_stations))
    add([saddle(v, cross) for v in across_shoulder], 'satin', '627fa6', 'fit', .0022)

    u = across_shoulder
    root = np.array([saddle(v, np.asarray(1.)) for v in u])
    # Coordinates in the plane perpendicular to the lowered arm, not world YZ.
    hyp = np.hypot(1, .93)
    root_h = (-root[:,0]-.93*(root[:,1]-1.45))/hyp**2
    root_q = (root[:,1]-1.45-.93*root[:,0])/hyp
    root_r = np.hypot(root_q, root[:,2]+.019)
    root_phi = np.unwrap(np.arctan2(root_q, root[:,2]+.019))
    arm = []
    for v in np.linspace(0, 1, sleeve_stations):
        blend = min(1., 3*v)
        h = root_h*(1-blend) + blend*(.181+.177*v+.039*v*(1-u))
        theta = -(.10+1.05*v) + (np.pi+.20+2.1*v)*u
        arc = root_phi*(1-blend) + theta*blend
        rad = root_r*(1-blend) + (.066+.014*v+.036*v*v*u)*blend
        normal = rad*np.sin(arc)
        arm.append(np.stack((-h-.93*normal/hyp, 1.45-.93*h+normal/hyp,
                             -.019+rad*np.cos(arc)), -1))
    add(arm, 'chiffon', 'a3c5df', 'fit', .0015)

    # Three individually set teardrops. Pin a full interval into the foundation;
    # twist the long tip away from the hip, with a little width even at its end.
    for pin, sweep, length, colour in ((-.86,-.30,.34,'bddce9'), (.22,-.51,.25,'8cbed6'),
                                       (-2.18,-.33,.41,'bddce9')):
        grid = []
        u = np.linspace(-1, 1, leaf_width)
        root_angle = pin+.14*u
        pin_line = np.stack([np.interp(root_angle,t,x) for x in seam.T],axis=-1)
        slip = None
        for v in np.linspace(0, 1, max(5, rows//2)):
            width = .14*(1-v)+.34*np.sin(np.pi*v)**.85+.042*v
            a = pin + sweep*v + width*u
            y = 1.009 - length*v + .013*u*(1-v) + .011*u*u*np.sin(np.pi*v)
            p = skirt(a, y)
            ease = .0018 + .018*np.sin(np.pi*v) + .030*v + .008*v*(1-v)*(1-u*u)
            p[:,0] += ease*np.sin(a)
            p[:,2] += ease*np.cos(a)
            if slip is None:
                slip = pin_line-p
            grid.append(p+slip*(1-v)**4)
        add(grid, 'organza', colour, 'skirt', .00135)
    return pieces
