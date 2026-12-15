"""Edition-specific fitting for the continuous outfit and its sleeves."""
import numpy as np

import couture_materials as cm
import pattern_cut
from couture_materials import _bell, _step, _mix, _rgb


# Side suppression at the waist, depth through the rib cage, and roll of
# the upper facing, in mm. The same block is used for the shadow silhouette.
_BLOCKS = {
    '010': (4, 2, 1), '021': (7, 4, 3), '021x': (3, 2, 2),
    '022': (5, 5, 2), '022e': (6, 2, 4), '022x': (8, 6, 1), '022y': (2, 3, 3),
    '023': (6, 3, 1), '023q': (2, 1, 3), '023y': (4, 5, 2),
    '024': (3, -2, 1), '024y': (6, 1, 2), '025y': (2, 2, 4),
    '027': (1, 0, 2), '027y': (5, 2, 3), '031': (2, 5, 4), '031y': (4, 2, 2),
    '033y': (7, 3, 3), '034': (8, 4, 1), '034y': (3, 0, 4), '036y': (5, 1, 4),
    '037': (1, -3, 2), '037y': (4, -2, 1), '039y': (7, 1, 3), '041': (8, 3, 4),
    '044y': (3, 4, 2), '048y': (4, -1, 3), '049': (7, 6, 1), '049y': (5, 4, 4),
    '050': (6, 6, 3), '050y': (2, 0, 4), '052': (1, -2, 3), '052y': (3, -1, 2),
    '054': (4, 6, 4), '054y': (6, 4, 2), '090': (7, 5, 1), '090y': (2, 4, 3),
    '091': (4, 1, 4), '091y': (1, 3, 2), '092': (2, 5, 1), '092y': (6, 2, 3),
    '093': (5, 3, 4), '093y': (7, 4, 1), '097': (2, 2, 1), '097y': (5, 0, 3),
    '098': (3, 6, 2), '099': (1, 1, 1), '099y': (5, 3, 2), '100': (8, 5, 1),
    '107': (4, 0, 3), '107q': (6, 3, 2), '113': (7, 2, 1), '114': (3, 5, 2),
    '114y': (5, 6, 3), '145': (2, 3, 4), '163': (4, 4, 1),
}

# Signed side (0 = pair), top of glove, slope across the arm, silk, cut.
GLOVES = {
    '010': (0, .382, .16, 'f2dfce', 'pearl'),
    '021': (0, .237, -.31, '291738', 'spire'),
    '022e': (0, .225, -.35, '342339', 'pearl'),
    '022y': (-1, .304, .48, '231a28', 'spire'),
    '023q': (1, .353, .48, '801a30', 'fold'),
    '024y': (-1, .225, .15, '332336', 'plume'),
    '025y': (0, .329, -.35, 'c1dcf2', 'spire'),
    '027': (0, .219, .04, '211c2a', 'pearl'),
    '031': (1, .382, .21, 'c3abd7', 'pearl'),
    '033y': (0, .385, -.24, '4e1922', 'fold'),
    '034': (0, .281, .36, '251925', 'fold'),
    '036y': (1, .387, -.12, '421433', 'pearl'),
    '037y': (1, .249, .54, 'e8cfe3', 'plume'),
    '039y': (0, .256, -.29, '311b48', 'pearl'),
    '044y': (-1, .345, -.43, '182227', 'spire'),
    '049': (0, .230, .56, '22121c', 'spire'),
    '049y': (-1, .287, -.52, '6e162f', 'fold'),
    '050': (0, .322, .36, '193678', 'plume'),
    '050y': (0, .383, -.16, '1c2662', 'spire'),
    '052': (0, .266, .0, 'd3deef', 'plume'),
    '052y': (-1, .261, .26, 'd1e2ef', 'fold'),
    '054': (1, .218, -.32, '730f26', 'fold'),
    '090y': (1, .234, -.32, '392042', 'spire'),
    '091y': (0, .368, .28, 'f1d8dc', 'pearl'),
    '092y': (1, .314, -.44, '142146', 'fold'),
    '093': (-1, .265, .38, '791833', 'plume'),
    '097y': (-1, .234, .22, '4f1830', 'plume'),
    '099': (0, .258, .15, 'e0deec', 'fold'),
    '100': (-1, .216, -.22, '231622', 'spire'),
    '107q': (-1, .365, .49, '801824', 'plume'),
    '113': (1, .302, -.37, '105a48', 'plume'),
    '114y': (0, .254, .44, '231524', 'plume'),
    '145': (1, .263, .23, '392146', 'pearl'),
    '163': (0, .409, -.25, 'e4cfc1', 'fold'),
}

# Detached sleeves terminate before the wrist, with volume concentrated
# either at the shoulder or at the turned-back end of the sleeve.
SLEEVES = {
    # side, inner cut, outer cut, fullness, peak, sweep, dye
    '022x': (1, .206, .376, .92, .70, -.24, '2b1d37'),
    '031y': (-1, .214, .440, .70, .24, .28, '452059'),
    '034y': (0, .217, .285, .41, .62, .25, 'efe3dd'),
    '041': (0, .209, .318, .83, .31, -.28, '441631'),
    '048y': (1, .210, .346, .55, .45, .42, '164037'),
    '054y': (-1, .218, .353, .87, .68, -.34, '701730'),
    '090': (0, .212, .415, .66, .72, -.54, '371847'),
    '097': (1, .219, .292, .45, .38, .13, '421423'),
    '107': (0, .223, .338, .58, .54, .50, '85111f'),
    '114': (-1, .216, .411, .44, .75, -.43, '261b2b'),
}


def _sleeve(code, p):
    side,start,end,_,_,slope,_ = SLEEVES[code]
    x,_,z = p.T
    across = np.clip(z+.019,-.036,.036)
    u = abs(x) if not side else side*x
    return u-np.maximum(.192,start+slope*across), end-u-.54*slope*across


def _distance(code, p):
    side, start, slope, _, cut = GLOVES[code]
    x, _, z = p.T
    across = z + .019
    edge = start + slope*across
    if cut == 'spire':
        edge -= .018*_bell(across-.016,.012)
    elif cut == 'pearl':
        edge += .005*np.cos(across*245)
    return (abs(x) if not side else side*x) - edge


def cut(code, level):
    mesh,skin,cloth = pattern_cut.cut(code,level)
    if code in SLEEVES:
        # Cut the two ends separately: a coarse edge can cross both.
        def inside(p):
            return _sleeve(code,p)[0]
        def outside(p):
            return _sleeve(code,p)[1]
        mesh,arm,skin = pattern_cut._split(mesh,skin,inside(mesh[0]),inside)
        mesh,sleeve,hand = pattern_cut._split(mesh,arm,outside(mesh[0]),outside)
        p = mesh[0]
        v = np.unique(sleeve)
        x,y,z = p[v].T
        d,e = _sleeve(code,p[v])
        _,_,_,full,peak,_,_ = SLEEVES[code]
        t = d/(d+e)
        h = y+.91*abs(x)-1.45
        a = np.arctan2(h,1.35*(z+.019))
        gather = .79+.21*np.cos(6*a+2.8*t)
        lift = full*gather*_bell(t-peak,.31)*_step(np.minimum(d,e)-.007,.012)
        # The sewn edges stay fixed on the skin even at UV splits.
        p[v,1] += lift*(h/1.8281-.013)
        p[v,2] += lift*(z+.019)
        return mesh,np.vstack((skin,hand)),np.vstack((cloth,sleeve))
    if code not in GLOVES:
        return mesh,skin,cloth
    # Transfer the hand itself, not a floating duplicate of its fingers.
    # Pin both sides at the same edge and raise only the folded facing.
    def field(p):
        return _distance(code,p)
    mesh,gloves,skin = pattern_cut._split(mesh,skin,field(mesh[0]),field)
    p = mesh[0]
    v = np.unique(gloves)
    q = p[v]
    d = field(q)
    axis = np.column_stack((np.sign(q[:,0])*.91,np.ones(len(v)),np.zeros(len(v))))
    axis *= (q[:,1]+.91*abs(q[:,0])-1.45)[:,None]/1.8281
    axis[:,2] = q[:,2]+.019
    lift = _step(d-.006,.01)*_bell(d-.015,.017)
    p[v] += axis*(.13*lift[:,None])
    return mesh,skin,np.vstack((cloth,gloves))


def arm_fabric(code, p):
    if code in SLEEVES:
        d,e = _sleeve(code,p)
        t = d/(d+e)
        h = p[:,1]+.91*abs(p[:,0])-1.45
        a = np.arctan2(h,1.35*(p[:,2]+.019))
        fold = .5+.5*np.cos(6*a+2.8*t)
        edge = np.minimum(d,e)
        braid = np.maximum(_bell(edge-.004,.002),.65*_bell(edge-.011,.0017))
        dye = _rgb(SLEEVES[code][-1])
        cloth = dye*(.72+.31*fold[:,None]) + 16*fold[:,None]**4
        return cm._bytes(_mix(cloth,_rgb(cm._LOOKS[code].trim),braid)),.52*braid+.3*fold
    _,_,_,dye,cut = GLOVES[code]
    d = _distance(code,p)
    x,y,z = p.T
    along = y+.91*abs(x)-1.45
    main = _rgb(dye)
    thread = _rgb(cm._LOOKS[code].trim)
    shine = .15*_bell(z-.006,.012) + .06*_bell(along-.025,.015)
    silk = main + (255-main)*shine[:,None]
    bound = _bell(d-.005,.002)
    if cut == 'pearl':
        beads = np.hypot(np.sin(244*(z+.019)),(d-.013)/.005)
        embroidery = _bell(beads,.58)
    elif cut == 'spire':
        embroidery = _bell(abs(z+.004)+.32*d-.033,.002)*_step(.095-d,.02)
    elif cut == 'plume':
        embroidery = _bell(z+.009+.011*np.sin(72*d),.002)*_step(.13-d,.035)
    else:
        embroidery = _bell(d-.027-.15*along,.003)
    trim = np.maximum(bound,embroidery)
    colour = _mix(silk,thread,.82*trim)
    colour *= (1-.22*_bell(d-.010,.004))[:,None]
    return cm._bytes(colour),.64*trim+.18*shine


def fit(code, p):
    """Warp both sides of every cut identically without moving the skirt joint."""
    waist, depth, roll = _BLOCKS[code]
    v = np.flatnonzero((p[:,1]>1.) & (p[:,1]<1.36) & (abs(p[:,0])<.16))
    x,y,z = p[v].T
    u = abs(x)
    fall = _step(.142-u,.036)*_step(y-1.025,.05)*_step(1.325-y,.07)
    pinch = waist*.001*_bell(y-1.068,.073)*fall
    p[v,0] -= x/.12*pinch
    p[v,2] -= z/.135*pinch
    panel = _bell(u-.068,.051)*_step(z-.036,.070)*fall
    p[v,2] += .001*panel*(depth*_bell(y-1.199,.069)+roll*_bell(y-1.254,.029))
