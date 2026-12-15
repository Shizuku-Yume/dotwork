"""Seam-periodic pleats and embroidery on the outer skirt chart."""
import numpy as np

from bodice_art import _DESIGNS, _rgb


# Pleat count, embroidery repeats, sweep and hem style, per edition.
_CUTS = {
    '021': (12, 12, .00, 'facet'), '021x': (14, 10, -.08, 'facet'),
    '034': (16, 14, .04, 'petal'), '034y': (14, 16, -.14, 'fan'),
    '093': (12, 10, .13, 'petal'), '093y': (10, 12, -.11, 'petal'),
    '107': (8, 10, .07, 'spray'), '107q': (10, 8, -.04, 'spray'),
    '145': (14, 12, -.06, 'fan'), '163': (18, 18, .08, 'petal'),
    '041': (16, 12, -.13, 'plume'), '024': (10, 10, .04, 'moon'),
    '024y': (12, 8, -.08, 'moon'), '037': (12, 12, .08, 'spray'),
    '037y': (14, 10, -.10, 'spray'),
}


def decorate(code, angle, t, cloth, trim):
    pleats, repeat, sweep, style = _CUTS[code]
    silk, metal, gem = map(_rgb, _DESIGNS[code][-3:])
    a = angle.astype('f') + sweep * (1-t.astype('f'))**2
    y = t.astype('f')*145
    wave = np.cos(pleats*a)
    # Fold shadows sharpen towards the hem. The free edge has a separate
    # embroidered facing, not a flat strip of reflected light.
    out = cloth*(1 + ((.11*wave-.21*((1-wave)/2)**6)*(1-.004*y))[:,:,None])
    def sew(distance, dye, strength=1.):
        alpha = np.clip(.5+distance/1.5,0,1)*strength
        out[:] += (dye-out)*alpha[:,:,None]
    seam = 116+10*(1-np.cos(a))*.5-9*np.cos(2*a)
    sew(y-seam,silk,.60)
    sew(1.6-abs(y-seam),metal)
    sew(1.0-abs(y-seam-5),trim,.68)
    sew(1.4-abs(y-136),metal,.86)
    phase = a*repeat
    u = np.arctan2(np.sin(phase),np.cos(phase))*135/repeat
    x = abs(u)
    v = y-23
    if style=='facet':
        arch = 14+18*abs(np.cos(.5*phase))
        sew(1.4-abs(y-arch),metal)
        sew(1.2-abs(y-arch-6),silk)
        sew(10-x-.66*abs(v-23),metal)
        sew(6-x-.66*abs(v-23),gem)
    elif style=='moon':
        sew(np.minimum(13-np.hypot(u,v-9),np.hypot(u-5,v-13)-11),metal)
        sew(4-abs(x-18)-abs(v-16),trim)
        sew(1.4-abs(y-12-3*np.cos(phase)),silk)
    elif style in ('plume','spray'):
        axis = u-7*np.sin(v*.067) if style=='plume' else u
        sew(np.minimum(1.3-abs(axis),21-abs(v-9)),metal)
        for k in range(3):
            h = v-k*10+8
            d = np.hypot((abs(axis)-7-.6*h)/5,h/8)
            sew((1-d)*5,metal if k==2 else silk)
        sew(6-abs(axis)-abs(v-35)*.7,gem)
    else:
        height = 13+6*np.cos(phase)
        sew(1.6-abs(y-height),metal)
        sew(1.3-abs(y-height-6),silk)
        for slope in ((-.66,0,.66) if style=='fan' else (-.54,.54)):
            leaf = np.hypot((u-slope*(v-2))/4.8,(v-14)/12)
            sew(5*(1-leaf),silk)
            sew(1.1-abs(5*(1-leaf)),trim,.74)
    sew(1.3-abs(y-7),metal,.86)
    # A single offset rosette at the waistband, clear of the side opening.
    side = -.72 if sweep>0 else .72
    px = (a-side)*137
    py = y-122
    if style=='plume':
        wing = abs(px)-16
        sew(1.4-abs(np.hypot(wing*.71,py-.28*wing)-9),metal)
        sew(9-np.hypot(wing*.71,py-.28*wing),gem)
    sew(11-abs(px)-abs(py)*.76,metal)
    sew(7-abs(px)-abs(py)*.76,gem)
    sew(2-np.hypot(px+2,py-3),np.array([255,247,229]))
    return np.clip(out,0,255)
