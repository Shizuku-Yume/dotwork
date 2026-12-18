"""022y | Backless bias evening gown, true left slit and one pointed glove."""
import numpy as np

from atelier import shell
from look_022 import _measure, _shoulder, _stations


def build(body, level):
    block = _measure(body)
    n, m = ((71,25),(59,21),(47,17),(35,12),(23,10))[level]
    # The two edges of this single long blank overlap from waist to high thigh.
    # Below the vent apex their angle diverges, exposing a real opening.
    u, t = np.meshgrid(np.linspace(0,1,n), np.linspace(0,1,m))
    slit = 1.11
    a0 = slit+u*2*np.pi
    top = (1.273 + .039*np.sin(a0)**2 - .064*np.abs(np.sin(a0))**10
           - .211*np.maximum(-np.cos(a0), 0)**2)
    hem = .205+.039*np.cos(a0-.38)
    y = _stations(top,hem,m)
    open_at = np.clip((.805-y)/.60,0,1)
    # One lip sweeps away while the other falls nearly straight.
    a = a0 + (.54*(1-u)**2-.14*u*u)*open_at**.8 + .075*u
    bias = np.maximum((1.035-y),0)
    lap = .005*u**9
    radius = (block(y,a)+.014+lap+.076*bias+.060*bias**2
              + .014*bias*(1+np.cos(3*a+2.3*t)))
    y = y+.049*open_at*np.exp(-6*u)
    grid = np.stack((radius*np.sin(a), y, radius*np.cos(a)), -1)
    skirt = shell(grid[:, ::-1], .0018)

    # Bias straps curve over the shoulder; laid-on ends overlap the bound edge.
    # No right sleeve or right glove: the story arm is left free.
    pieces = [(skirt, 'silk', '302336', 'dress')]
    width, length = ((7,27),(7,23),(5,19),(4,14),(3,16))[level]
    for side in (-1,1):
        strap = _shoulder(body,side*np.linspace(.075,.090,width),
                          np.linspace(.08,np.pi+.90,length),.012)
        pieces.append((shell(strap, .0015), 'satin', '655063', 'fit'))

    # Fingerless evening glove: the cuff dips to the inner arm, the distal
    # opening finishes in a long dorsal point, rather than a floating wrist ring.
    a, s = np.meshgrid(np.linspace(-np.pi,np.pi+.065,(30,24,18,14,10)[level]),
                       np.linspace(0,1,(13,10,8,6,4)[level]))
    start = .275+.014*np.cos(a)
    end = .447+.025*(.5+.5*np.cos(a))**2
    x = start+(end-start)*s
    c, d = np.cos(a), np.sin(a)
    radius = .050-.015*s + .004*np.sin(np.pi*s)
    norm = np.hypot(1,.93)
    glove = np.stack((x+.93/norm*radius*c, 1.45-.93*x+radius*c/norm,
                      -.019+(radius+.003*s)*d), -1)
    pieces.append((shell(glove,.0013), 'satin', '493747', 'fit'))
    return pieces
