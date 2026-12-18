"""Bind-space underwear patterns. Distances in metres, relief in millimetres."""
import numpy as np

import couture_materials as cm
from couture_materials import _bell, _mix, _rgb, _step
import hosiery


# Tape depth, inset at the front, sweep of the facing, embroidery.
# Both geometry and the two material passes use the same paper pattern.
_PIECES = {
    c: spec for codes, spec in (
        ('033', (.013, .006, .009, 'flame')),
        ('036', (.017, .011, .005, 'pearl')),
        ('044', (.014, .002, .008, 'bow')),
        ('010 025y 037 091y 099', (.016, .018, .004, 'pearl')),
        ('021 027y 034 049 092y 114', (.009, -.006, .010, 'lancet')),
        ('021x 024 037y 052 097y 113', (.014, .012, -.004, 'leaf')),
        ('022 033y 050y 090y 107q 145', (.011, -.003, .014, 'flame')),
        ('022e 027 031y 041 091 099y', (.017, .010, .008, 'bow')),
        ('022x 023q 039y 048y 054 100', (.008, .004, .017, 'leaf')),
        ('022y 023 036y 044y 049y 098 163', (.014, -.008, -.005, 'flame')),
        ('023y 034y 050 052y 093 114y', (.011, .014, .002, 'lancet')),
        ('024y 031 054y 090 092 093y 097 107', (.012, .001, .009, 'pearl')),
    ) for c in codes.split()
}


def _joined(y):
    # CD_007 has two separate leg charts up to 830 mm. A projected
    # scallop there repeats its shadow on both thighs, across empty space.
    return _step(y-.836,.012)


def _pattern(code, x, y, z, waist, tights):
    look = cm._LOOKS[code]
    tape, inset, sweep, _ = _PIECES[code]
    # Use the horizontal distance, not azimuth about the pelvis. Near the
    # inseam the two thighs are separate charts and azimuth turns back on itself.
    back = _step(-z-.008,.055)
    u = np.clip(x/.148,0,1)
    band = waist - (.061-.016*u if tights else 0.)
    band -= sweep*(1-back)*_bell(x,.058)
    arch = .016 + .071*_step(y-.881,.128) + .043*_step(y-.922,.052)
    if look.back_cut == 'thong':
        rear = .014 + .053*_step(y-.914,.086)
    elif look.back_cut == 'high_v':
        rear = .021 + .091*_step(y-.881,.123)
    else:
        rear = .022 + .107*_step(y-.866,.142)
    width = arch+(rear-arch)*back
    width += inset*_step(y-.86,.085)*(1-.62*back)
    width -= np.maximum(width-.016,0)*(1-_joined(y))
    # The diagonal facings end in the elastic rather than a second detached
    # strip. Blend the gusset into the inner join before drawing the trim.
    edge = (width-x)*.77
    depth = band-y
    edge = np.maximum(edge, (tape-depth)*.75)
    return np.minimum(edge, y-.766), depth, back


def shape_lower(code, mesh, cloth):
    """Lift the centre of the sewn panel without moving the shared waist rim."""
    p = mesh[0]
    v = np.unique(cloth)
    v = v[(p[v,1]>.782)&(p[v,1]<.945)]
    x,y,z = p[v].T
    tights = hosiery.LOOK[code].top is None
    curve = np.clip(abs(x)/.128,0,1)**1.4
    waist = .988+.012*curve if tights else .928+.022*curve
    edge,depth,_ = _pattern(code,abs(x),y,z,waist,tights)
    raised = .00087+.00038*_bell(edge-.003,.004)
    lift = raised*_step(edge,.010)*_step(depth,.010)*_step(y-.798,.028)*_step(waist-y-.027,.018)
    # Identical position-based displacement on either side of every UV seam.
    p[v,2] += np.tanh(z/.035)*lift


def _stocking(code, s, base, waist):
    """Knitted brief with double welts, a shaped reinforcement and flatlock seams."""
    fibre = hosiery.FIBRES[hosiery.LOOK[code].finish]
    dye = np.asarray(fibre.tint,'f')
    pale = fibre.tint[0] > 200
    x,y = abs(s.x),s.y
    dist = waist-y
    # A broad, denser knit fading into each leg along a curved line. The
    # centre piece tapers at the saddle and flares again over the back.
    arch = y-(.752+.082*_step(x-.074,.143)+.012*s.back)
    gusset = .024 + .030*_step(y-.840,.117) + .019*s.back - x
    gusset = np.minimum(gusset, .899+.022*s.back-y)
    reinforced = _step(arch,.005)
    facing = _step(gusset,.003)*_step(y-.761,.007)
    welt = _step(.028-dist,.002)
    wale = .5+.5*np.cos(1450*s.side)
    density = .22*reinforced + .22*facing + (.35+.10*wale)*welt
    knit = _mix(base,dye,density)
    if pale:
        knit *= (1-.15*welt-.065*reinforced)[:,None]
    pair = _bell(abs(x-.0028),.00135)*_step(y-.875,.035)
    side = _bell(gusset,.0018)*_step(y-.767,.007)
    bound = _bell(dist-.004,.0016)+_bell(dist-.024,.0017)
    seam = np.maximum.reduce((pair,side,bound,_bell(arch,.0018)))
    # Alternating pick-up stitches and a fine rolled edge in the knit itself.
    knit *= (1-.34*seam+.078*_bell(dist-.009,.002)+.036*np.cos(s.side*610)*bound)[:,None]
    raised = .18*reinforced+.19*facing+.38*welt+.24*seam+.08*wale*welt
    return knit,raised


def _lace(u, v, repeat):
    """A mirrored vine with paired pointed leaves and knotted intersections."""
    phase = repeat*u
    branch = .008*np.sin(phase)
    stem = _bell(v-.011-branch,.0015)
    leaf = np.hypot(np.sin(phase-.65)*1.48,(v-.018-branch*.65)/.008)
    thread = np.maximum(stem, _bell(leaf-.78,.20))
    return np.maximum(thread,.85*_bell(leaf,.38))


def lower(code, s, legs, waist):
    look = cm._LOOKS[code]
    x,y,z = abs(s.x),s.y,s.z
    cuff = hosiery.LOOK[code].top
    lining = cm._textile(s,look.lining,'satin')
    trim = _rgb(look.trim)
    silk = _rgb(look.main)
    tape, inset, sweep, style = _PIECES[code]
    edge,depth,back = _pattern(code,x,y,z,waist,cuff is None)
    if cuff is None:
        legs, relief = _stocking(code,s,legs,waist)
    else:
        relief = np.zeros_like(x)
        if look.garters and cuff>.65:
            strap = .004-abs(x-(.068-.006*back))
            strap = np.minimum(strap,np.minimum(y-cuff+.005,depth))
            legs = cm._bind(s,legs,lining,look.trim,strap)
            relief += .38*_step(strap)

    # Scallops follow the leg opening, not the waist. Narrow trim on the
    # sides fades into the binding where the two seams meet.
    wave = 275*(y+.26*x)
    joined = _joined(y)
    scallop = .0027*np.cos(wave)*_step(depth-.022,.013)*joined
    opening = edge+scallop
    outside = np.minimum(opening,depth)
    panel = _step(outside,.002)
    shadow = _bell(outside+.0025,.0032)*_step(outside+.008,.002)*joined
    legs *= (1-.27*shadow)[:,None]
    elastic = _step(tape-depth,.002)
    facing = _step(.017-opening,.003)*(1-elastic)
    thread = _lace(s.side,depth,165.)
    if style == 'leaf':
        leaf = np.hypot((x-.032-.34*(depth-.026))/.008, (depth-.026)/.018)
        thread = np.maximum(.53*thread,_bell(leaf-.82,.18))
    elif style == 'lancet':
        thread = _bell(.028-x-.54*(depth-tape),.0018)*(1-elastic)
    elif style == 'flame':
        thread = _bell(x-.015-.008*np.cos(126*depth),.0025)*_step(.064-depth,.012)
    elif style == 'pearl':
        thread = np.maximum(.58*thread,_bell(np.sin(255*s.side),.51)*_bell(depth-tape-.004,.0025))
    # Alternate bias of the side lace with a satin centre panel. A dark
    # double fold and a thin light-catching roll make the opening readable.
    diagonal = x-.019-inset*.5-(.55+9*sweep)*(y-.827)
    side = _step(diagonal,.006)*_step(depth-.010,.003)
    base = _mix(lining,silk,.42*side)
    fold = _bell(diagonal+.002,.0035) * (1-elastic)
    base *= (1-.29*fold+.12*_bell(diagonal-.004,.003))[:,None]
    base = _mix(base, legs,.32*side*(1-facing))
    base = _mix(base,silk,.57*facing)
    base = _mix(base,trim,thread*(.49+.28*side)*(1-elastic))
    base = _mix(base,trim,.55*_bell(opening-.007,.0013)*facing)
    cord = np.maximum(_bell(opening-.002,.00165),_bell(depth-.003,.0019))
    pick = (.55+.45*np.cos(790*s.side))*_bell(depth-.008,.00115)
    base = _mix(base,trim,np.maximum(.90*cord,.6*pick))
    base *= (1-.32*_bell(depth-.013,.0024)+.13*_bell(depth-.006,.002))[:,None]
    # A folded centre ornament sits over the tape, with a dark cast shadow.
    if style == 'bow':
        d = np.minimum(np.hypot(x/.005,(depth-.008)/.007),
                       np.hypot((x-.012)/.010,(depth-.008)/.006))
    elif style == 'pearl':
        d = np.hypot(x,depth-.006)/.0048
    else:
        d = x/.008 + abs(depth-.006)/.010
    knot = _step(1-d,.20)*(1-back)
    base = _mix(base,trim,knot)
    base = _mix(base,silk,knot*_step(.70-d,.15))
    base = _mix(base,np.array([255,231,185],'f'),knot*_bell(d,.29))
    rgb = _mix(legs,base,panel)
    height = relief + panel*(.68+.30*cord+.24*elastic+.23*thread+.46*knot-.18*fold)
    # Above an exposed waist the unused chart is a gutter, not a strip of
    # skin. Carry the colour right to the outer edge and its side wall.
    if cuff is not None:
        band = _step(.017-depth,.002)
        rgb = _mix(rgb,_mix(lining,trim,.82*_bell(depth-.003,.0019)),band*(1-knot))
        height = np.maximum(height,band*(1+.23*_bell(depth-.003,.0019)))
    return rgb,height
