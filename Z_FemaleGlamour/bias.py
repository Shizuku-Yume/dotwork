"""Bias-cut waist cloth: draughts on an unwrapped garment, sewn into thin shells."""
from math import pi

import numpy as np
from PIL import Image


def _strip(centres, widths, span=(-.064, 1.064), shear=(0., 0.), fold=0.):
    # Four station angles and half widths, lower/upper span and short-edge bias.
    return centres, widths, span, shear, fold


_CUTS = {
    # Asymmetric wrap crosses the front obliquely; a low counter-turn and
    # a separate rear drop are cut rather than extending the wrap into a belt.
    '010': (
        _strip((-.99,-.61,-.13,.23),(.22,.29,.23,.17),shear=(-.007,.008)),
        _strip((.90,.78,.61,.53),(.20,.18,.12,.05),(-.065,.55),(.008,-.033)),
        _strip((-2.85,-2.62,-2.55,-2.34),(.09,.20,.28,.13),(.26,1.064),(.033,-.013))),
    # Single continuous spiral around the right flank, left rear floating facing.
    '021x': (
        _strip((-2.32,-1.92,-1.46,-1.02),(.14,.15,.16,.17),shear=(.008,-.012)),
        _strip((1.94,2.00,2.22,2.37),(.07,.14,.17,.22),(.42,1.063),(-.028,.010))),
    # Sloped royal basque, asymmetrical split at waist, and top fall at back.
    '022y': (
        _strip((.49,.36,.08,-.09),(.31,.32,.20,.30),shear=(.005,-.008)),
        _strip((-.86,-.74,-.61,-.52),(.22,.17,.13,.05),(-.064,.42),(.01,-.033)),
        _strip((2.36,2.49,2.72,2.96),(.10,.21,.25,.15),(.16,1.066),(-.028,.011))),
    # Three separate fan leaves at the left side, opening in steps from skirt to upper.
    '023': (
        _strip((1.72,1.41,1.21,1.12),(.11,.21,.29,.24),shear=(.013,-.009),fold=.0030),
        _strip((2.22,2.11,2.00,1.93),(.19,.18,.15,.055),(-.063,.54),(.012,.028),.0021),
        _strip((-.29,-.46,-.62,-.79),(.06,.15,.23,.24),(.24,1.067),(-.033,.009))),
    # V straps draw toward one off-centre low point, not two straight columns.
    '023y': (
        _strip((-.22,-.53,-.90,-1.28),(.10,.13,.18,.16),shear=(-.011,.008)),
        _strip((.11,.38,.61,.81),(.11,.14,.15,.22),shear=(.011,-.012)),
        _strip((2.78,2.62,2.58,2.50),(.19,.16,.09,.045),(-.065,.51),(-.009,.028))),
    # Soft drop: a wide sloping fall at the left rear, waist stay at front and short opposite tip.
    '024y': (
        _strip((.16,.04,-.21,-.36),(.11,.16,.13,.20),shear=(-.010,.012)),
        _strip((2.48,2.22,1.91,1.82),(.19,.32,.29,.20),(.29,1.066),(.033,.013),.0040),
        _strip((-2.23,-2.36,-2.45,-2.52),(.21,.25,.16,.06),(-.067,.45),(-.009,-.033))),
    # Double side-cut ridges, back curved leaf, no panel on the front centre.
    '027y': (
        _strip((-1.85,-1.90,-1.61,-1.42),(.18,.26,.20,.16),shear=(.010,-.010),fold=.0024),
        _strip((1.72,1.57,1.28,1.02),(.22,.13,.19,.18),shear=(.008,.010)),
        _strip((2.93,2.82,2.65,2.52),(.20,.22,.13,.05),(-.064,.46),(-.009,.033))),
    # Slit-end sash: one backbone and two independent cloth tongues, opening at skirt.
    '031y': (
        _strip((-1.27,-1.40,-1.44,-1.25),(.20,.13,.13,.27),shear=(.011,.008)),
        _strip((-.62,-.82,-.93,-1.02),(.16,.13,.10,.05),(-.065,.72),(-.008,-.028)),
        _strip((-2.14,-2.00,-1.93,-1.90),(.22,.17,.13,.055),(-.064,.65),(.012,.028)),
        _strip((1.91,2.09,2.33,2.42),(.06,.14,.18,.24),(.39,1.064),(-.028,-.012))),
    # Falling front ribbon, counterswept skirt cut and a rear pointed panel.
    '034': (
        _strip((-.57,-.22,.12,.45),(.15,.12,.18,.21),shear=(.011,.009)),
        _strip((-1.54,-1.65,-1.64,-1.60),(.18,.25,.17,.075),(-.065,.36),(.009,.016)),
        _strip((3.00,2.79,2.50,2.22),(.08,.15,.25,.18),(.32,1.066),(-.033,-.012))),
    # Waisted leaf with two diagonal half skirts in opposed quadrants.
    '036y': (
        _strip((.98,.92,.82,.57),(.32,.24,.13,.10),shear=(-.012,.008)),
        _strip((-1.17,-1.36,-1.55,-1.78),(.08,.15,.19,.19),(.18,1.069),(.033,.009)),
        _strip((2.94,2.78,2.73,2.63),(.20,.14,.13,.07),(-.067,.50),(.009,-.028))),
    # Long diagonal vine from right front to back right, with a short left z-fold.
    '048y': (
        _strip((-1.30,-1.56,-1.88,-2.16),(.18,.19,.14,.21),shear=(.012,-.008)),
        _strip((.76,.90,.68,.44),(.20,.28,.17,.06),(-.066,.63),(.009,-.028)),
        _strip((2.98,2.88,2.70,2.45),(.05,.10,.18,.24),(.37,1.063),(-.028,.012))),
    # Crest-front cross-cut tongue and opposed continuous rear folded stay.
    '049': (
        _strip((.52,.25,.01,-.16),(.19,.29,.31,.11),shear=(-.009,.011),fold=.0026),
        _strip((-2.71,-2.56,-2.43,-2.20),(.23,.18,.13,.19),shear=(.010,-.008)),
        _strip((1.97,1.84,1.62,1.49),(.07,.14,.20,.23),(.51,1.065),(-.033,.010))),
    # Spray ribbon slopes up the left side; a second band trails off across rear.
    '050y': (
        _strip((2.09,1.80,1.51,1.37),(.10,.21,.24,.21),shear=(.008,-.010),fold=.0031),
        _strip((.55,.22,-.06,-.22),(.06,.12,.17,.18),(.22,1.065),(.028,.009)),
        _strip((-2.50,-2.64,-2.82,-3.03),(.26,.20,.15,.07),(-.065,.59),(-.009,.028))),
    # Cheeked hem: full front notch to one side, scooped rear and low side petal.
    '054': (
        _strip((-.41,-.60,-.57,-.37),(.25,.31,.15,.17),shear=(.010,-.009)),
        _strip((2.60,2.45,2.58,2.81),(.14,.24,.29,.10),(.29,1.066),(-.033,.009)),
        _strip((1.42,1.24,1.15,1.07),(.22,.26,.16,.055),(-.063,.44),(-.012,.033))),
    # Two deep lean lines make a broken diagonal between left and right quarter.
    '090y': (
        _strip((.37,.68,.96,1.29),(.13,.18,.14,.13),shear=(.012,-.009)),
        _strip((-.44,-.73,-1.12,-1.39),(.13,.21,.16,.14),shear=(-.009,.011)),
        _strip((2.85,2.67,2.49,2.44),(.08,.15,.18,.20),(.51,1.065),(.028,.009))),
    # Curved waist flounce on front right, fitted sharp front-left bias and short rear.
    '091': (
        _strip((.16,.40,.75,.98),(.14,.22,.28,.17),shear=(.012,-.010),fold=.0034),
        _strip((-.74,-.59,-.42,-.26),(.25,.26,.19,.06),(-.065,.48),(-.009,-.033)),
        _strip((-2.69,-2.58,-2.43,-2.19),(.045,.14,.17,.21),(.38,1.065),(.033,-.009))),
    # Naval scarf travels on back quarter, with a separate angular front keel.
    '092y': (
        _strip((2.18,2.42,2.73,3.09),(.16,.20,.17,.15),shear=(-.010,.010)),
        _strip((-.67,-.45,-.51,-.22),(.22,.16,.16,.19),shear=(-.010,-.008)),
        _strip((1.08,.93,.70,.43),(.17,.19,.16,.05),(-.063,.49),(.012,.033))),
    # Light rose side bias. Its plum reverse facing never closes the front
    # or crosses the left panel; a shorter left rear tab echoes the same bias.
    '093': (
        _strip((2.02,1.70,1.54,1.28),(.13,.22,.29,.18),shear=(.011,-.011),fold=.0032),
        _strip((2.91,2.80,2.62,2.57),(.07,.11,.17,.15),(.38,1.067),(-.028,.010)),
        _strip((-1.33,-1.58,-1.77,-1.88),(.15,.16,.12,.05),(-.065,.52),(-.009,-.033))),
    # Unequal zigzag ridges framing front cutout, left piece is a dropped facing.
    '097y': (
        _strip((-.42,-.64,-.51,-.83),(.19,.20,.14,.16),shear=(-.012,.009)),
        _strip((.68,.93,.85,.61),(.06,.18,.29,.24),(.30,1.067),(.033,-.009),.0032),
        _strip((-2.64,-2.40,-2.15,-2.17),(.26,.20,.11,.19),shear=(.010,-.009))),
    # Curving lace brace on back and a narrow sweeping front apron on the bias.
    '099y': (
        _strip((-.42,-.18,.14,.38),(.14,.15,.12,.13),shear=(-.010,.010)),
        _strip((2.58,2.37,2.22,2.12),(.27,.29,.25,.17),shear=(.012,-.009),fold=.0030),
        _strip((-1.70,-1.87,-2.01,-2.14),(.19,.15,.11,.05),(-.064,.41),(.011,-.028))),
    # Open flare at the lower back, strongly angled main tongue, secondary short front prong.
    '100': (
        _strip((-1.70,-1.38,-1.06,-.80),(.20,.25,.18,.11),shear=(.009,-.011)),
        _strip((-3.04,-2.81,-2.68,-2.49),(.30,.25,.14,.08),(-.066,.54),(.012,-.033)),
        _strip((.93,.73,.49,.30),(.07,.12,.18,.27),(.34,1.065),(.033,.009))),
    # Vertical-swing fan on right with staggered rear kite and flattened front drop.
    '107': (
        _strip((-2.11,-1.87,-1.66,-1.40),(.16,.28,.31,.22),shear=(-.008,.009),fold=.0040),
        _strip((.41,.17,-.04,-.22),(.05,.19,.29,.20),(.43,1.066),(.033,-.009)),
        _strip((2.93,2.80,2.58,2.48),(.24,.20,.14,.063),(-.068,.50),(-.010,.028))),
    # Narrow left split prongs with a sloping rib on the opposite side.
    '114': (
        _strip((1.42,1.17,.96,.87),(.15,.18,.19,.15),shear=(.009,-.012)),
        _strip((2.01,1.92,1.86,1.83),(.15,.13,.09,.044),(-.064,.62),(-.008,.028)),
        _strip((-2.67,-2.50,-2.15,-1.90),(.14,.18,.21,.13),shear=(.009,.011))),
    # Four-petal transition, diagonals alternate over the front, sides and rear.
    '145': (
        _strip((-.23,-.50,-.73,-.76),(.09,.24,.29,.18),shear=(-.011,.010)),
        _strip((.91,.72,.49,.43),(.21,.25,.17,.07),(-.064,.47),(.009,.033)),
        _strip((1.97,1.92,1.79,1.56),(.05,.15,.19,.22),(.40,1.065),(.033,-.011)),
        _strip((-2.04,-2.22,-2.41,-2.61),(.20,.23,.16,.06),(-.065,.55),(-.012,-.033))),
    # Draped asymmetrical back fold with a fork of short fronts and one long stay.
    '163': (
        _strip((1.58,1.42,1.18,1.08),(.21,.28,.18,.13),shear=(.011,-.009)),
        _strip((-.23,-.40,-.62,-.77),(.28,.20,.13,.055),(-.064,.53),(-.009,-.033)),
        _strip((-1.98,-2.20,-2.45,-2.68),(.07,.20,.30,.20),(.22,1.065),(-.033,.009),.0040)),
}

CODES = frozenset(_CUTS)

# All tiers preserve the four notches. The last tier is 44 triangles per strip.
_GRIDS = ((15, 4), (12, 4), (9, 3), (6, 3), (3, 2))
_NOTCHES = (0., 1/3, 2/3, 1.)
_THICKNESS = .0012


def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _cloth_normals(p):
    return _unit(np.cross(np.gradient(p, axis=1), np.gradient(p, axis=0)))


def _topology(a):
    ids = np.arange(a.size).reshape(a.shape)
    ll, lr = ids[:-1,:-1].ravel(), ids[:-1,1:].ravel()
    ul, ur = ids[1:,:-1].ravel(), ids[1:,1:].ravel()
    # Use the shorter angular diagonal rather than canting a coarse facet
    # across the carrier. Angles here have not wrapped at the back seam.
    h = a.ravel()
    cross = abs(h[ll]-h[ur]) <= abs(h[lr]-h[ul])
    faces = np.vstack((np.column_stack((ll[cross],lr[cross],ur[cross])),
                       np.column_stack((ll[cross],ur[cross],ul[cross])),
                       np.column_stack((ll[~cross],lr[~cross],ul[~cross])),
                       np.column_stack((lr[~cross],ur[~cross],ul[~cross]))))
    edge = np.r_[ids[0,:-1],ids[:-1,-1],ids[-1,:0:-1],ids[:0:-1,0]]
    after = np.roll(edge,-1)
    m = a.size
    return np.vstack((faces,faces[:,::-1]+m,
                      np.column_stack((after,edge,edge+m)),
                      np.column_stack((after,edge+m,after+m))))


def _sew(pattern, part, level, sample):
    nt, nu = _GRIDS[level]
    t, u = np.meshgrid(np.linspace(0.,1.,nt+1),np.linspace(0.,1.,nu+1),indexing='ij')
    centres, widths, (low,high), (skew_low,skew_high), ridge = pattern
    grain = 2*u-1
    a = np.interp(t,_NOTCHES,centres)+grain*np.interp(t,_NOTCHES,widths)
    edge_low = low + np.copysign(min(abs(skew_low),low+.07),skew_low)*grain
    edge_high = high + np.copysign(min(abs(skew_high),1.07-high),skew_high)*grain
    v = (1-t)*edge_low+t*edge_high
    p, joints, weights = sample(((a.ravel()+pi)%(2*pi))-pi,v.ravel())
    outer = np.asarray(p,dtype=float).reshape(a.shape+(3,))
    # Press a true raised crease into the fan/drape pieces, tapered away
    # from both seam roots. Coarse tiers keep the central crease vertex.
    relief = ridge * (1-abs(grain))**.65 * np.sin(pi*t)**2
    outer = outer + relief[...,None]*_cloth_normals(outer)
    ray = _unit(np.stack((1.27*np.sin(a),np.zeros_like(a),np.cos(a)),axis=2))
    inner = outer - _THICKNESS*ray
    pos = np.concatenate((outer.reshape(-1,3),inner.reshape(-1,3)))
    f = _topology(a)
    tris = pos[f]
    normals = np.zeros_like(pos)
    area_normal = np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0])
    np.add.at(normals,f.ravel(),np.repeat(area_normal,3,axis=0))
    # Each strip occupies one padded atlas bay; both sides share its grain.
    uv = np.column_stack(((128*part+4.5+119*u.ravel())/512,(4.5+247*t.ravel())/256))
    return pos,_unit(normals),np.tile(uv,(2,1)),f,np.tile(joints,(2,1)),np.tile(weights,(2,1))


def geometry(code, level, sample):
    """Assemble positions, normals, uv, triangles, carrier joints and weights."""
    p,n,uv,f,i,w = zip(*(_sew(pattern,part,level,sample)
                        for part,pattern in enumerate(_CUTS[code])))
    bases = np.cumsum((0,*(len(points) for points in p[:-1])))
    faces = np.concatenate([tri+base for tri,base in zip(f,bases)])
    return np.concatenate(p),np.concatenate(n),np.concatenate(uv),faces,np.concatenate(i),np.concatenate(w)


# Face/contrast/thread swatches, directional embroidery and local repeat scale.
_CLOTH = {
    '010': ('751638','b64a69','efd59a','sprig',1.0),
    '021x':('1f1539','54377a','c6c2ed','spiral',1.0),
    '022y':('492436','98526d','eccf9b','cord',1.1),
    '023': ('781e37','c64054','efc37d','fan',.9),
    '023y':('7d2633','cc6449','f0c486','chevron',1.2),
    '024y':('342337','884a68','e5b77e','drape',1.1),
    '027y':('3b1d36','a73a63','f4b9c6','chevron',.8),
    '031y':('3c2463','754797','dacef0','ladder',1.1),
    '034': ('661832','c25164','f3c1c4','ripple',.9),
    '036y':('532348','ae527b','f3c2bd','sprig',1.2),
    '048y':('163a35','397d61','c9e1b9','sprig',.86),
    '049': ('302139','943b59','d5bfc2','cord',.86),
    '050y':('1a3673','4c80c4','d0e3fb','ripple',1.15),
    '054': ('641c3c','a74361','efc392','petal',1.1),
    '090y':('451b5f','8150a2','eeca91','chevron',1.03),
    '091': ('812947','c85875','f2c6b5','petal',.84),
    '092y':('252843','4e6084','becee5','ladder',.86),
    '093': ('984d70','d78ca8','ffedf5','voile',1.0),
    '097y':('521c39','a94459','ecc095','fan',1.18),
    '099y':('251d3e','584877','b3c3df','spiral',.78),
    '100': ('391e37','7f3956','f1c681','drape',.83),
    '107': ('7e2534','c64955','efc487','fan',1.08),
    '114': ('342337','915678','e6abbf','ladder',1.24),
    '145': ('542655','8d549d','dec0ee','petal',1.24),
    '163': ('762743','c5546b','efd197','drape',1.3),
}


def _line(s, width):
    return np.maximum(0,1-abs(s)/width)


def _jacquard(draft, u, t, turn):
    if draft == 'sprig':
        stem = .5+.13*np.sin(2*pi*(t+turn))
        leaves = .29*np.abs(np.sin(2*pi*3*t))
        return np.maximum(_line(u-stem,.023),.8*_line(abs(u-stem)-leaves,.017))
    if draft == 'spiral':
        phase = 3.4*t+np.arctan2((u-.5)*2,.43)/pi+turn
        return .76*_line(np.sin(2*pi*phase),.31)
    if draft == 'cord':
        r = abs(u-.5)-(.16+.06*np.sin(2*pi*(2*t+turn)))
        return np.maximum(.9*_line(r,.021),.56*_line(r-.048,.012))
    if draft == 'fan':
        rad = np.arctan2((u-.29)*.72,.10+np.mod(2*t+turn,1))
        return _line(np.sin(17*rad),.26)*(.44+.43*np.abs(np.sin(2*pi*t)))
    if draft == 'chevron':
        return .71*_line(np.sin(2*pi*(3.7*t-1.6*abs(u-.5)+turn)),.28)*(abs(u-.5)<.36)
    if draft == 'drape':
        wave = .38+.25*np.sin(pi*(1.5*t+u))+.10*u*u
        return .76*_line(np.sin(2*pi*(4*(t-wave)+turn)),.25)*(.36+.64*u)
    if draft == 'ladder':
        sides = _line(abs(u-.50)-.22-.04*np.sin(2*pi*t),.019)
        pick = .74*_line(np.sin(2*pi*(12*t-1.2*u)),.27)*(abs(u-.50)<.18)
        return np.maximum(sides,pick)
    if draft == 'ripple':
        return .74*_line(np.sin(2*pi*(6.3*t+.22*np.cos(2*pi*(u+turn)))),.25)
    if draft == 'petal':
        hip = .5+.12*np.sin(2*pi*t+turn)
        lobe = .21*np.sin(pi*np.mod(3*t+turn,1))**1.3
        return .81*_line(abs(u-hip)-lobe,.022)
    if draft == 'voile':
        vein = .44+.28*np.sin(pi*(.95*t+turn))
        flake = _line(np.sin(2*pi*(6*u+12*t)),.21)*(abs(u-vein)<.20)
        return np.maximum(.70*_line(u-vein,.043),.70*flake)
    raise ValueError(f'Unknown bias weave: {draft}')


def chart(code):
    """RGBA and raised thread coverage; unused bays stay blank."""
    base, contrast, thread, motif, repeat = _CLOTH[code]
    base,contrast,thread = [np.array(list(bytes.fromhex(c))) for c in (base,contrast,thread)]
    rgba = np.zeros((256,512,4),dtype=np.uint8)
    stitches = np.zeros(rgba.shape[:2], 'u1')
    x,y = np.meshgrid(np.arange(128),np.arange(256))
    u,t = np.clip((x-4)/119,0,1),np.clip((y-4)/247,0,1)
    for part, draft in enumerate(_CUTS[code]):
        (_,_,_,_,crease) = draft
        bias = (-1)**part*(.48+.04*part)
        spread = 2.1*t + bias*(u-.5)
        grain = np.sin(2*pi*(47*u+11*spread)) * np.cos(2*pi*(7*u-26*t))
        roll = .5+.5*np.cos(pi*(2*u-.9+.24*np.sin(3*pi*t+part)))
        turn = .12*part
        panel = .18+.26*(u>.50-.23*(t-.5)) + (.28+34*crease)*roll
        fabric = base+(contrast-base)*panel[...,None] + (4.5*grain)[...,None]
        border = np.minimum.reduce([u,1-u,.66*t,.66*(1-t)])
        edge = .72*_line(border-.012,.018)+.42*_line(border-.052,.012)
        basting = _line(u-(.32+.34*t),.018)*(.33+.57*(np.sin(2*pi*29*t)>.0))
        pattern = _jacquard(motif,u,repeat*t,turn)
        embroidery = np.maximum.reduce([edge,basting,.95*pattern])*(.94+.06*grain)
        bay = rgba[:,part*128:(part+1)*128]
        bay[:,:,:3] = np.rint(np.clip(fabric+(thread-fabric)*embroidery[...,None],0,255)).astype(np.uint8)
        bay[:,:,3] = 255
        stitches[:,part*128:(part+1)*128] = np.rint(255*embroidery)
    return Image.fromarray(rgba), Image.fromarray(stitches)
