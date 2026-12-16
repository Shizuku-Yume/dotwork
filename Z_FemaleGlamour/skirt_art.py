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
    '041': (16, 12, -.13, 'couture'), '024': (10, 10, .04, 'moon'),
    '024y': (12, 8, -.08, 'moon'), '037': (12, 12, .08, 'spray'),
    '037y': (14, 10, -.10, 'spray'),
    '010': (10, 8, .10, 'fan'), '023': (12, 8, -.18, 'spray'),
    '025y': (12, 10, .06, 'petal'), '027y': (8, 10, .00, 'facet'),
    '033y': (14, 10, -.06, 'petal'), '036y': (10, 12, .08, 'moon'),
    '039y': (12, 14, -.10, 'fan'), '044y': (8, 8, .02, 'facet'),
    '048y': (12, 10, -.04, 'petal'), '050y': (10, 8, .05, 'facet'),
    '052': (14, 10, .12, 'petal'), '052y': (12, 10, .09, 'moon'),
    '090': (10, 12, -.07, 'spray'), '091': (12, 12, -.05, 'fan'),
    '091y': (12, 10, -.05, 'petal'), '092y': (10, 10, .07, 'moon'),
    '099y': (14, 12, -.09, 'fan'), '114y': (10, 8, .03, 'spray'),
}


def decorate(code, angle, t, cloth, trim, fold_mm, thread=None):
    pleats, repeat, sweep, style = _CUTS[code]
    silk, metal, gem = map(_rgb, _DESIGNS[code][-3:])
    a = angle.astype('f') + sweep * (1-t.astype('f'))**2
    y = t.astype('f')*145
    wave = np.cos(pleats*a)
    # Use the actual cut for the broad highlights. The finer weave can
    # cross a fold, but no longer paints fictitious full-depth pleats.
    # The input is the fitted throw, in mm. Let large shapes keep a broad
    # satin highlight; put a narrower shadow under each rolled return.
    ridge = np.tanh((fold_mm - fold_mm.mean(axis=1, keepdims=True))/21.)
    turn = np.tanh(np.diff(fold_mm, axis=0, prepend=fold_mm[:1])*len(t)/155.)
    light = (.15*ridge - .07*turn + .025*wave) * (1 - t)
    out = cloth*(1 + light[:, :, None])
    def sew(distance, dye, strength=1.):
        w = np.clip(.5+distance/1.5,0,1)
        out[:] += (dye-out)*(w*strength)[:,:,None]
        if thread is not None:
            np.maximum(thread, w, out=thread)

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
    elif style=='spray':
        sew(np.minimum(1.3-abs(u),21-abs(v-9)),metal)
        for k in range(3):
            h = v-k*10+8
            d = np.hypot((abs(u)-7-.6*h)/5,h/8)
            sew((1-d)*5,metal if k==2 else silk)
        sew(6-abs(u)-abs(v-35)*.7,gem)
    elif style=='couture':
        # Corded lace: twin waved stems climbing through the repeat with
        # alternating leaves and buds whose spacing and size drift, plus a
        # scalloped picot edge rising off the hem. Nothing tiles on a
        # regular grid, so no motif reads as a stamp.
        stem = u-5.*np.sin(v*.13)-2.*np.sin(v*.41)
        sew(np.minimum(1.1-abs(stem),38-abs(v-56)),metal)
        for k in range(5):
            h = 20+k*15+2*np.sin(k*1.7)
            sgn = 1 if k % 2 else -1
            leaf = np.hypot((u-sgn*(4.5+1.5*np.sin(k)))/5.5,(v-h)/3.2)
            sew(4.5*(1-leaf),silk if k % 2 else trim)
            bud = np.hypot((u+sgn*2.)/3.4,(v-h-7)/4.)
            sew((1-bud)*(3.5+.8*np.sin(k*2.3)),gem)
        sc = 10.5+4.*np.cos(3.*phase)
        sew(1.2-abs(y-sc),metal)
        sew(1.-abs(y-sc-3.5),silk)
        for m in (7.5,12.5):
            sew(1.6-np.hypot(abs(u)-2.2,y-m),trim,.8)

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
    if style=='couture':
        # A complementary bow at the waistband: two filled loops, a knot,
        # and tapering twin tails — replacing the old stamped wing.
        loop = np.hypot((abs(px)-9.)*.62,(py+1.5)*1.05)
        sew(6.-loop*.85,trim,.55)
        sew(1.4-abs(loop-8.5),trim)
        sew(2.6-np.hypot(px,py*1.15),metal)
        tails = abs(abs(px)-(4.5+.3*(-py-6.)))
        sew(np.minimum(1.7-tails,np.minimum(-py-5.,py+26.)),trim,.8)
        sew(np.minimum(1.-tails,np.minimum(-py-5.,py+26.)),silk)
    else:
        # A single offset rosette at the waistband, clear of the opening.
        sew(11-abs(px)-abs(py)*.76,metal)
        sew(7-abs(px)-abs(py)*.76,gem)
        sew(2-np.hypot(px+2,py-3),np.array([255,247,229]))
    return np.clip(out,0,255)
