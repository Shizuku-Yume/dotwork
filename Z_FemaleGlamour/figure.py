"""Local relief on the adult body surface beneath the separate textile draw."""
import numpy as np

from couture_materials import LIGHTSKIN_RGB, _bell, _mix, _step


# Bust apex (half-spacing, elevation), areola and nipple radii, lift,
# labial fullness, inner fold exposure, pigment. Measurements in mm.
# Explicit editions: alternate costumes share a figure, not their fabrics.
_PROFILES = {
    code: profile for editions, profile in (
        ('010',            (64, 1225, 12, 3.9, 2.8, 3.2, .30, .68)),
        ('021 021x',       (67, 1221, 15, 4.6, 3.4, 4.1, .76, .80)),
        ('022 022e 022x 022y', (70, 1218, 17, 5.1, 3.9, 4.8, .90, .94)),
        ('023 023q 023y',  (69, 1220, 14, 4.7, 3.7, 3.8, .58, .82)),
        ('024 024y',       (65, 1224, 13, 4.1, 3.1, 4.6, .24, .71)),
        ('025y',           (63, 1225, 12, 3.8, 2.9, 3.1, .34, .66)),
        ('027 027y',       (68, 1223, 15, 4.2, 3.2, 4.7, .31, .78)),
        ('031 031y',       (67, 1224, 13, 3.9, 3.1, 3.7, .61, .73)),
        ('033 033y',       (66, 1219, 16, 4.3, 3.5, 4.1, .83, .87)),
        ('034 034y',       (72, 1217, 17, 5.0, 4.0, 4.8, .65, .92)),
        ('036 036y',       (65, 1225, 13, 4.1, 3.3, 4.5, .23, .73)),
        ('037 037y',       (64, 1226, 12, 3.7, 2.9, 3.4, .41, .64)),
        ('039y',           (65, 1223, 14, 4.0, 3.2, 3.2, .70, .69)),
        ('041',            (70, 1219, 16, 4.8, 3.8, 4.9, .87, .83)),
        ('044 044y',       (64, 1224, 12, 4.2, 3.0, 3.8, .48, .77)),
        ('048y',           (66, 1222, 13, 3.9, 3.1, 3.6, .27, .79)),
        ('049 049y',       (71, 1217, 17, 5.2, 4.1, 3.4, .96, .92)),
        ('050 050y',       (68, 1221, 15, 4.4, 3.4, 4.2, .46, .76)),
        ('052 052y',       (65, 1225, 13, 4.2, 3.1, 4.0, .52, .66)),
        ('054 054y',       (70, 1218, 16, 4.9, 3.8, 4.8, .71, .90)),
        ('090 090y',       (69, 1219, 17, 4.6, 3.7, 4.2, .86, .99)),
        ('091 091y',       (64, 1224, 12, 4.0, 3.0, 4.9, .19, .64)),
        ('092 092y',       (68, 1220, 14, 4.7, 3.4, 3.6, .66, .81)),
        ('093 093y',       (72, 1217, 16, 5.1, 3.9, 4.5, .81, .98)),
        ('097 097y',       (66, 1223, 13, 4.2, 3.4, 3.4, .74, .78)),
        ('098',            (70, 1218, 16, 4.5, 3.6, 4.6, .38, .89)),
        ('099 099y',       (63, 1225, 12, 4.0, 3.1, 3.9, .44, .68)),
        ('100',            (69, 1222, 14, 4.6, 3.4, 4.0, .91, .81)),
        ('107 107q',       (67, 1222, 13, 4.4, 3.6, 4.4, .63, .77)),
        ('113',            (65, 1223, 15, 4.1, 3.2, 4.5, .21, .74)),
        ('114 114y',       (72, 1218, 17, 5.2, 4.0, 4.1, .93, .96)),
        ('145',            (69, 1220, 15, 4.8, 3.5, 4.8, .64, .82)),
        ('163',            (66, 1224, 13, 3.8, 3.2, 3.8, .43, .72)),
    ) for code in editions.split()
}


def _fields(code, p):
    """Evaluate in donor space, before the garment-specific waist warp."""
    cx, cy, radius, tip, lift, full, spread, pigment = _PROFILES[code]
    x, y, z = (p * 1000).T
    u = abs(x)
    r = np.hypot(u-cx, (y-cy)*.94)
    front = _step(z-112, 17)
    areola = _step(radius-r, 4)*front
    nipple = _bell(r, tip)*front
    ridge = _bell(r-tip, 1.6)*front
    breast = lift*nipple + .74*_bell(r, radius*.88)*front
    blush = (.46*areola + .40*nipple + .15*ridge)*pigment

    # Follow the saddle down and around the join rather than projecting
    # the folds through to the back or onto the inner faces of the thighs.
    along = .72*(y-854) + .69*(z-33)
    window = _step(35-abs(along), 16)*_step(y-836, 10)*_step(z+4, 12)
    swell = _bell(along-2, 25)*window
    width = 6.5 + full + 2.1*np.sin(along*.075)
    inner = 1.4 + 5.0*spread*_bell(along, 16)
    outer = _bell(u-width, 6.8)*swell
    petal = _bell(u-inner, 2.2)*swell*spread
    cleft = _bell(u, 1.8 + spread)*swell
    fold = full*outer + 3.2*petal - 1.25*cleft
    tint = np.clip(.29*outer + .56*petal + .88*cleft, 0, 1)*pigment
    return breast, fold, blush+tint, nipple, cleft


def _local(p):
    x, y, z = p.T
    return (((abs(abs(x)-.068)<.035) & (abs(y-1.221)<.036) & (z>.103)) |
            ((abs(x)<.044) & (abs(y-.859)<.051) & (z>-.014) & (z<.089)))


def sculpt(code, mesh):
    p = mesh[0]
    take = _local(p)
    breast, fold, *_ = _fields(code, p[take])
    p[take,1] -= .00068*fold
    p[take,2] += .001*breast + .00073*fold


def shade(code, p, base, height):
    take = _local(p)
    if not take.any():
        return
    breast, fold, pigment, nipple, cleft = _fields(code, p[take])
    skin = np.asarray(LIGHTSKIN_RGB[code], 'f')
    warm = skin * (.83,.39,.43)
    dye = _mix(skin, warm, pigment)
    dye *= (1 + .105*nipple - .24*cleft)[:,None]
    coverage = _step(pigment-.03,.06)
    base[take] = _mix(base[take], dye, coverage)
    height[take] += .55*breast + .38*fold
