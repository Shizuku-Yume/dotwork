"""048y: a mint varsity blouson over a dropped-waist, colour-block kilt."""
import numpy as np

from atelier import shell
from blender_pattern import _section, _torso


def build(body, level):
    tri = body["p"][body["f"]]
    # Measure below the axilla and at the low-rise waistband, not across the arms.
    levels = [.795,.91,.985,1.04,1.105,1.18,1.225,1.285,1.33,1.355,1.377]
    b = []
    for y in levels:
        section = _torso(_section(tri, y), y)
        # An upper arm and torso can form one contour at the shoulder.
        x = abs(section[:, 0])
        arm_radius = np.hypot((y-1.45+.93*x)/np.hypot(1,.93), section[:, 1]+.019)
        b.append(section[(x <= .163) | (arm_radius > .052)])
    bounds = np.array([(s.min(0), s.max(0)) for s in b])
    c, r = bounds.mean(1), np.ptp(bounds,axis=1)/2
    pieces = []
    n = (64,48,40,28,15)[level]

    def cut(grid, mat, dye, mode, weight):
        pieces.append((shell(grid, thickness=weight), mat, dye, mode))

    def blouson(t, a, offset=0):
        # The shoulder descends out of the neck seam; the lower body billows
        # into ribbing. Both bands therefore follow their actual sewing lines.
        neck = 1.379-.012*np.cos(a)
        lower = 1.354-.010*np.cos(a)
        if t <= .078:
            y = neck+(lower-neck)*t/.078
        elif t < .24:
            y = lower+(1.33-lower)*(t-.078)/(.24-.078)
        elif t <= .875:
            y = np.full_like(a,np.interp(t,[.24,.45,.61,.875],[1.33,1.225,1.15,1.075]))
        else:
            y = 1.075+((1.024+.009*np.cos(a))-1.075)*(t-.875)/.125
        ease = np.interp(t,[0,.2,.40,.69,.87,1],[.008,.022,.032,.032,.044,.020])
        rx,rz = (np.interp(y,levels,rv) for rv in r.T)
        return np.stack((np.interp(y,levels,c[:,0])+(rx+ease+offset)*np.sin(a), y,
                         np.interp(y,levels,c[:,1])+(rz+ease+offset)*np.cos(a)), -1)

    # Two fronts share the centre placket; the fold stays very slightly
    # lapped at centre front so it remains sewn even at the coarsest LOD.
    angles = np.linspace(-.018, 2*np.pi+.018, n+1)
    rows = (10,8,7,5,4)[level]
    for lo, hi, mat, dye in [(0,.078,'knit','345A54'),
                              (.078,.875,'satin','83CCB5'), (.875,1,'knit','345A54')]:
        t = (np.unique(np.r_[lo,.24,.45,.61,hi,np.linspace(lo,hi,rows-2)])
             if mat == 'satin' else [lo,hi])
        cut([blouson(h,angles) for h in t],mat,dye,'fit',.0021)
    # Narrow button stand is a cloth strip, not a line painted on the jacket.
    cut([blouson(t,np.array([-.050,.037]),.0026) for t in np.unique(np.r_[.078,.24,.45,.61,.875,1,np.linspace(.078,1,rows-2)])],
        'knit','386D61','fit',.0017)

    # Ivory raglan sleeves: crown slants from the upper shoulder to the
    # underarm. Mint cuff is cut from the same last section of each sleeve.
    arc = np.linspace(.015,2*np.pi+.026,(32,24,20,12,8)[level]+1)
    for side in (-1,1):
        shoulder = np.array([blouson(.28-.21*np.cos(v),
                                      side*(np.pi/2-.72*np.sin(v)), .0015) for v in arc])
        def sleeve(t):
            axis = .149+.271*t - .037*np.cos(arc)*(1-t)**2
            radius = np.interp(t,[0,.26,.64,.83,.87,1],[.063,.065,.058,.055,.046,.043])
            wave = .0022*np.sin(5*arc)*np.sin(np.pi*t)**2
            radial = (radius+wave)*np.cos(arc)
            g = np.stack((side*(axis+.681*radial), 1.45-.93*axis+.732*radial,
                             -.019+(radius+wave)*np.sin(arc)), -1)
            crown = max(0.,1-t/.32)**2
            return crown*shoulder+(1-crown)*g
        cut([sleeve(t) for t in np.linspace(0,.87,rows)],'suede','E4E6C9','fit',.0023)
        cut([sleeve(t) for t in [.87,1]],'knit','345A54','fit',.0023)

    # A dropped hip yoke seats the eighteen knife pleats. Alternating fold
    # planes stay fixed across all LODs; colour changes occur at fold roots.
    # Six pleats per third, with one sharply folded side and one broad blade.
    def pleat(t, a):
        phase = np.mod(18*a/(2*np.pi), 1.)
        ridge = np.minimum(phase/.34, (1-phase)/.66)
        y = 1.035-.245*t + .008*np.cos(a+.35) + t*t*.004*ridge
        ease = .018 + .059*t**1.2 + .023*np.maximum(0,t-.19)*ridge
        return np.stack((np.interp(y,levels,c[:,0])+(np.interp(y,levels,r[:,0])+ease)*np.sin(a),
                         y, np.interp(y,levels,c[:,1])+(np.interp(y,levels,r[:,1])+ease)*np.cos(a)), -1)
    # These are actual adjoining fabric gores, not overlapping skirt copies.
    step = 2*np.pi/18
    for lo, hi, mat, dye in [(-3,5,'satin','81BFAF'),(5,8,'satin','E0E4C9'),
                              (8,14,'satin','335D62'),(14,15,'satin','E0E4C9')]:
        phases = ((0,.17,.34,.66) if level < 2 else (0,.34))
        a = step*np.r_[np.array([k+s for k in range(lo,hi) for s in phases]),hi]
        t = np.linspace(0,1,(8,7,5,4,3)[level])
        cut([pleat(h,a) for h in t],mat,dye,'skirt',.0018)
    return pieces
