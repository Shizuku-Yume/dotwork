"""Tango: bias-cut satin slip, two narrow shoulder straps and a swept side slit."""
import numpy as np

from atelier import shell
from look_023q import _Form


def _neck(a):
    return (1.215 + .053*np.cos(a) + .016*np.sin(a)
            - .024*np.exp(-((np.sin(a)/.27)**2))*np.maximum(np.cos(a),0))


def build(body, level):
    form = _Form(body)
    n = (65,55,43,31,23)[level]
    t = np.linspace(0.,1.,(25,23,20,17,13)[level])[:,None]**1.28
    u = np.linspace(0.,1.,n)
    # Cloth is cut open, not faked with a painted stripe. The overlap at the
    # waist turns into separated gores below the left hip; the back sweeps low.
    release = np.clip((t-.51)/.49,0,1)**.83
    left = -1.34 + .16*t - .21*t*t - .03 + .50*release
    right = 2*np.pi-1.34 + .16*t - .21*t*t + .03 - .31*release
    a = right + u*(left-right)
    hem = .575 - .072*(1-np.cos(a))*.5 + .083*(1-np.cos(2*np.pi*u))*.12
    y = (1-t)*_neck(a) + t*hem
    ease = (.017 + .003*(1-u)**6 + .006*t
            + t**2*(.061+.022*np.cos(a*3 + 2.6*t)) + .025*release)
    gown = shell(form.at(a,y,ease), .0018)
    items = [(gown,'satin','8b193d','dress')]
    # Sew straps into the slip at each end. The higher front anchor sits on
    # the same bias as the split; both straps return independently to the back.
    v = np.linspace(0.,1.,(21,17,13,10,8)[level])[:,None]
    for side in (-1,1):
        angle = side*(.84 + v*(1.57 if side < 0 else 1.73))
        a = angle + np.linspace(.046,-.046,3)
        y = _neck(a)-.006 + (.122 if side < 0 else .108)*np.sin(np.pi*v)
        items.append((shell(form.at(a,y,.015),.0015),'silk','74223d','fit'))
    return items
