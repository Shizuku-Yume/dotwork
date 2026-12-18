"""039y: bias-cut plum bolero, a single trumpet sleeve and a night-sky lining."""
import numpy as np

from atelier import shell
from blender_pattern import _section, _torso


def build(body, level):
    # Fit the foundation at bust and high hip. The connected sections omit
    # the lowered arms; shoulder shape above the bust belongs to the pattern.
    triangles = body["p"][body["f"]]
    heights = [.77, .90, .99, 1.05, 1.10, 1.15, 1.20, 1.227, 1.29]
    sections = []
    for y in heights:
        section = _torso(_section(triangles, y), y)
        # An upper arm and torso can form one contour at the shoulder.
        x = abs(section[:, 0])
        arm_radius = np.hypot((y-1.45+.93*x)/np.hypot(1,.93), section[:, 1]+.019)
        sections.append(section[(x <= .163) | (arm_radius > .052)])
    low = np.array([s.min(axis=0) for s in sections])
    high = np.array([s.max(axis=0) for s in sections])
    centre, half = (low+high)/2, (high-low)/2
    count = (64, 56, 40, 32, 16)[level]
    ring = np.linspace(.001, 2*np.pi+.015, count+1)
    pieces = []

    def envelope(y, a, ease, spread=1):
        x = np.interp(y, heights, centre[:, 0])
        z = np.interp(y, heights, centre[:, 1])
        rx = np.interp(y, heights, half[:, 0])
        rz = np.interp(y, heights, half[:, 1])
        return np.stack((x+(rx+ease)*np.sin(a)*spread, y,
                         z+(rz+ease)*np.cos(a)*spread), axis=-1)

    def sew(grid, fabric, color, binding, thickness):
        pieces.append((shell(grid, thickness=thickness), fabric, color, binding))

    # The open front overlaps from right hip to left collarbone. The right
    # armhole is cut away; the longer left shoulder feeds directly into a bell.
    def coat(t, a, facing=0):
        left = np.sin(a)
        lap = np.maximum(0, np.cos(a))
        neck = 1.281 + .062*left**2 + .020*left - .023*lap
        neck += (1.239-neck)*abs(left)**16
        hem = 1.045 + .033*left - .053*lap**5
        if t < .28:
            y = neck + (1.225-neck)*t/.28
        elif t <= .80:
            y = np.full_like(a, np.interp(t,[.28,.46,.63,.80],[1.225,1.20,1.15,1.10]))
        else:
            y = 1.10+(hem-1.10)*(t-.80)/.20
        return envelope(y, a, .014+.009*t**3+facing)

    # Helical wrap edges, not a waist-level horizontal cut.
    ts = np.unique(np.r_[0, .28, .46, .63, .80, 1, np.linspace(0, 1, (9,8,6,4,2)[level])])
    shift = lambda t: -.48+.86*t
    sew([coat(t, ring+shift(t)) for t in ts], 'velvet', '482B65', 'fit', .0024)
    ribbon = np.linspace(-.014, .13, (6,5,4,3,2)[level])
    sew([coat(t, shift(t)+ribbon, .003) for t in ts], 'satin', '976DAE', 'fit', .0014)

    # Bias-cut sleeve cap has its inner point below the arm and its outer
    # point carried up onto the shoulder. Cross sections are normal to the
    # measured A-pose arm axis, becoming a skewed open trumpet at the wrist.
    a = np.linspace(.03, 2*np.pi+.055, (32,24,20,14,12)[level]+1)
    def sleeve(t):
        x = .176+.247*t
        r = np.interp(t, [0,.28,.62,.81,1], [.060,.056,.048,.057,.085])
        flare = t**4 * (.014*np.cos(3*a)+.012*np.sin(a))
        g = np.stack((x+.681*(r+flare)*np.cos(a),
                         1.45-.93*x+.732*(r+flare)*np.cos(a),
                         -.019+(r+flare)*np.sin(a)), -1)
        # The armscye sits nearly vertically on the ribcage; only the
        # remaining sleeve rings are normal to the lowered arm axis.
        shoulder = coat(0, np.pi/2-.77*np.sin(a), .0012)
        shoulder[:,1] += .105*np.maximum(0,np.cos(a))
        blend = max(0., 1-t/.31)**2
        return (1-blend)*g+blend*shoulder
    sew([sleeve(t) for t in np.linspace(0, 1, (10,8,6,5,5)[level])],
        'velvet', '482B65', 'fit', .0022)

    # Two handkerchief squares on the bias: the midnight lining extends
    # past the plum shell at the lifted corners. Both are complete garments,
    # with sewn top edges and enough hip ease to clear the LOD4 chords.
    def handkerchief(t, a, topcloth):
        corner = (.5+.5*np.cos(4*a-.68))**2
        hem = .835-.112*corner+.024*np.sin(a+.55)
        reveal = .018+.059*(.5+.5*np.cos(2*a-.44))**2
        y = (1-t)*(1.071 if topcloth else 1.062) + t*(hem+topcloth*reveal)
        fold = .010*np.cos(4*a-.68)*t + .006*np.sin(8*a)*t*t
        ease = .016 + .060*t**1.45 + fold + topcloth*(.003+.019*t)
        return envelope(y, a, ease)
    for outer, fabric, color in [(False,'satin','252C58'), (True,'silk','714782')]:
        ts = np.linspace(0,1,(7,7,6,5,5)[level])
        sew([handkerchief(t, ring, outer) for t in ts], fabric, color, 'skirt', .0020)

    # Four-point stars sewn into the exposed tips of the facing. Each has
    # two crossing, blunt-ended lozenges cut on the lining's own surface.
    for angle, size in [(0.13,1), (.34,.66), (3.26,.89)]:
        for upright in (True, False):
            da, dt = ((.012,.066) if upright else (.059,.015))
            along = np.array([-1., 0., 1.])*size
            points = []
            for edge in (-1, 1):
                width = edge*np.array([.14, 1., .14])*size
                a = angle + da*(width if upright else along)
                t = .914 + dt*(along if upright else width)
                g = handkerchief(t, a, False)
                g[:,0] += (.0028+.0008*upright)*np.sin(a)
                g[:,2] += (.0028+.0008*upright)*np.cos(a)
                points.append(g)
            sew(points, 'embroidery', 'DBCDDA', 'skirt', .00065)
    return pieces
