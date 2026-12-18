"""Folded fabric, cut leather and inset stones, in the last's local millimetres."""
import math
import numpy as np


def fold(m, root, tip, spread, ridge, region):
    """A tapered panel with a raised spine and two differently lit facets."""
    a, b = np.asarray(root), np.asarray(tip)
    mid = a*.43 + b*.57
    rows = [[a]*3, [mid-spread, mid+ridge, mid+spread], [b]*3]
    m.grid(rows, region)
    m.grid(rows, region, True)


def vamp(m, code, bow, frill, instep):
    if m.level == 4:
        if code in ('946','958','974'):
            instep(m, 53, 0, 10, 3)
        return
    if code == '946':
        # Two sizes of butterfly wing, followed by a separate faceted body.
        instep(m, 49, -12, 8, 3)
        for s in (-1, 1):
            fold(m, [84,45,97], [84+s*39,68,78], [s*4,4,13], [0,8,0], 3)
            fold(m, [84,46,96], [84+s*28,49,119], [s*8,3,-7], [0,7,1], 2)
            if m.level < 2:
                fold(m, [84,49,96], [84+s*34,68,81], [0,2,5], [0,6,1], 0)
        m.jewel([84,49,97], [5,8,13])
    elif code == '952':
        # A layered, angular red court crest spanning the toe box.
        for j in range(3 if m.level < 3 else 2):
            for s in (-1,1):
                fold(m, [83,44-j*2,104+10*j], [84+37*s,45-j*3,76+10*j],
                     [0,2,7], [0,6,0], (3,2,3)[j])
        m.jewel([84,49,98], [6,9,11], 2)
    elif code == '954':
        for s in (-1,1):
            fold(m, [83,43,111], [84+38*s,64,74], [6*s,4,10], [0,9,-1], 3)
            fold(m, [83,46,110], [84+25*s,67,83], [6*s,2,5], [0,8,0], 0)
        m.ribbon([(83,44,107),(83,55,102),(83,67,106),(83,65,115)], 7, [1,0,0], 0)
        m.jewel([83,65,114], [4,4,6])
    elif code == '956':
        # Six cut crystal sprays fitted onto the slope of the toe.
        for a in np.arange(6)*math.pi/3:
            co, si = math.cos(a), math.sin(a)
            fold(m, [83,44,106], [83+co*29,48-si*6,106+si*19],
                 [-si*5,0,co*5], [0,6,0], 3)
            if m.level < 2:
                m.jewel([83+co*17,50-si*3,106+si*11], [3,4,3], 2)
        m.jewel([83,50,106], [9,9,10], 2)
    elif code == '958':
        instep(m, 51, 0, 15, 3)
        frill(m, 91, 45, 29, 3)
        if m.level < 2:
            frill(m, 104, 42, 23, 3)
        for s in (-1,1):
            m.jewel([84+6*s,55,98], [9,9,8], 2)
            fold(m, [84+11*s,55,97], [84,48,114], [6,0,2*s], [0,5,0], 2)
    elif code == '960':
        for j in range(7 if m.level < 2 else 5):
            a = j*2.4
            r = 12+j*2.3
            co, si = math.cos(a), math.sin(a)
            fold(m, [84,44,103], [84+r*co,62-j*2-4*si,103+si*r*.72],
                 [-si*10,1,co*9], [0,12,0], 3 if j%2 else 0)
        m.jewel([84,54,103], [5,10,6])
    elif code == '962':
        for j in range(3):
            fold(m, [70+7*j,42,111+6*j], [125,60-j*7,59+15*j],
                 [3,3,7], [0,7,0], 2 if j != 1 else 3)
        instep(m, 48, -24, 11, 3)
        m.jewel([104,49,93], [6,7,10], 2)
    elif code == '974':
        instep(m, 53, 0, 11, 3)
        for s in (-1,1):
            m.ribbon([(84,48,94),(84+s*11,49,104),(83+s*21,40,122),
                      (82+s*27,31,132)], 12, [1,0,-s*.5], 3)
        bow(m, 84, 47, 95, 1.18, 3)
        if m.level < 3:
            bow(m, 84, 54, 95, .70, 2)


def boot(m, code, bow):
    if m.level == 4:
        return
    # Sample the generated shaft, including the varying front crest and LOD.
    x, y, z = m.front.T
    def at(h, offset=0, lift=2):
        return [np.interp(h,y,x)+offset, h, np.interp(h,y,z)+lift-offset**2/75]

    if code == '948':
        for j in range(-3,4):
            fold(m, at(127,0,0), at(208-9*abs(j),j*11,7),
                 [7,-j*2,0], [0,0,9], 3 if j%2 else 2)
        m.jewel(at(132), [8,13,6])
    elif code == '950':
        bow(m, *at(156), 1.13, 3)
        for s in (-1,1):
            m.ribbon([at(156,0,4),at(136,13*s,5),at(111,8*s,6),at(90,17*s,4)],
                     12, [1,0,0], 3)
            fold(m, at(158,0,0), at(206,22*s,5), [10,2,0], [0,0,8], 3)
    elif code == '964':
        for s in (-1,1):
            for j in range(3):
                h = 132+65*j
                fold(m, at(h,0,0), at(h+80,31*s,3), [9,-7*s,0], [0,0,8], 2)
                fold(m, at(h+6), at(h+76,25*s,4), [6,-4*s,0], [0,0,9], 0)
        m.jewel(at(285), [9,23,8], 2)
    elif code == '966':
        vine = [at(h,8*math.sin(h/32),4) for h in range(100,451,15)]
        m.ribbon(vine, 4, [1,0,0], 2)
        for j in range(1, len(vine)-3, 2):
            s = 1 if j%4==1 else -1
            fold(m, vine[j], at(vine[j][1]+49, s*31, 4), [7,-5*s,0], [0,0,7], 3)
    elif code == '968':
        for j,h in enumerate([110,192,274,356]):
            s = (-1)**j
            fold(m, at(h,0,0), at(h+108,26*s,6), [13,-11*s,0], [0,0,10], 3)
            fold(m, at(h+5,0,0), at(h+73,-29*s,4), [7,8*s,0], [0,0,6], 2)
            fold(m, at(h+15), at(h+83,13*s,8), [5,0,0], [0,0,9], 1)
    elif code == '970':
        for s in (-1,1):
            fold(m, at(126,0,0), at(208,36*s,10), [10,-12*s,0], [0,0,12], 3)
            fold(m, at(126,0,0), at(161,33*s,4), [4,-9*s,0], [0,0,8], 2)
        fold(m, at(102), at(190,0,14), [7,0,0], [0,0,8], 0)
        m.jewel(at(129,0,7), [6,11,6])
    elif code == '972':
        m.ribbon([at(h,(h-210)*.13,4) for h in range(110,344,12)], 4, [1,0,0], 2)
        for j,h in enumerate(range(124,310,23)):
            for s in (-1,1):
                fold(m, at(h,(h-210)*.13,4), at(h+37, (h-210)*.11+s*(23-j),4),
                     [5,-6*s,0], [0,0,6], 3 if s>0 else 2)
    elif code == '976':
        for s in (-1,1):
            fold(m, at(123,0,0), at(224,s*32,6), [12,-7*s,0], [0,0,8], 3)
            fold(m, at(127), at(198,s*29,7), [6,-5*s,0], [0,0,9], 2)
            for h in (113,148):
                m.ribbon([at(h,10*s,4),at(h+7,23*s,3),at(h+9,32*s,0)], 9, [0,1,0], 3)
        m.jewel(at(128), [6,10,6])
