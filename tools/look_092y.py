"""Ice-blue fringe dress with a soft silver cowl and staggered swinging tassels."""
import numpy as np

from atelier import shell
from look_023q import _Form


def _hem(a):
    return .771-.034*np.cos(2*a-.5)-.018*np.sin(a)


def build(body, level):
    form = _Form(body)
    n = (51,43,35,25,17)[level]
    a = np.linspace(np.pi+.025,-np.pi-.025,n)
    t = np.linspace(0.,1.,(21,19,17,14,12)[level])[:,None]**1.1
    top = 1.235+.017*np.cos(2*a)-.012*np.cos(a)
    y = (1-t)*top+t*_hem(a)
    backing = shell(form.at(a,y,.015+.002*np.linspace(1,0,n)**10 + .032*t**2), .0019)
    items = [(backing,'silk','6689ab','dress')]
    # A loose cowl is caught at each side and falls into a scooped fold at
    # centre front; its top edge and the side gathers are sewn to the dress.
    a = np.linspace(1.42,-1.42,(31,25,19,15,11)[level])[None,:]
    v = np.linspace(0,1,(9,7,6,4,3)[level])[:,None]
    central = np.cos(a/1.42*np.pi/2)
    crest = 1.234+.017*np.cos(2*a)-.012*np.cos(a)
    y = crest-v*(.009+.089*central**2)
    cowl = shell(form.at(a,y,.017+.024*np.sin(np.pi*v)*central**2),.0015)
    items.append((cowl,'satin','bdcfdb','fit'))

    # Independent lined fringe ribbons, not a notched hem pretending to be
    # fringe. The second row starts lower, half a spacing off the first row.
    count = (32,27,23,17,11)[level]
    t = np.linspace(0.,1.,(9,8,7,5,3)[level])[:,None]
    u = np.linspace(-1.,1.,(4,4,3,3,2)[level])
    for tier in (0,1):
        for i in range(count):
            a0 = (i+.5*tier)*2*np.pi/count
            a = (a0 + .09*t*np.sin(2*a0+.7*tier) + .08*t**2
                 + u*(1-.45*t)*(.77*np.pi/count))
            if tier == 0:
                root = .959+.028*np.sin(2*a0+.4)
                length = .092+.029*(1+np.cos(a0-.4))
            else:
                root = .864+.035*np.sin(2*a0+.4)
                length = .153+.044*(1+np.sin(a0-.2))
            # Lower ribbons skim the underdress; upper ribbons hang outside
            # the lower binding so their free ends can swing separately.
            neck = 1.235+.017*np.cos(2*a)-.012*np.cos(a)
            y = root-t*length
            depth = np.clip((neck-y)/(neck-_hem(a)),0.,1.)
            ease = .017 + .032*depth**2 + (.023 if tier else .035)*t + .005*u*t
            items.append((shell(form.at(a,y,ease),.0013),
                          'satin' if tier else 'silk','98b9d2' if tier else 'd5e1e7','skirt'))
    return items
