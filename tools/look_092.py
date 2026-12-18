"""Electric-blue one-shoulder cutaway with a bias back strap and sequin crescent."""
import numpy as np

from atelier import shell
from look_023q import _Form


def _neck(a):
    front = np.maximum(0., np.cos(a))
    high = np.exp(-((np.cos(a)-.51)/.30)**2)*np.maximum(0.,np.sin(a))
    return 1.177+.072*front+.057*high-.056*np.maximum(0.,-np.cos(a))


def _edge(a):
    return 1.027 + .096*np.maximum(0., np.sin(a))**3


def _skirt_top(a):
    return 1.070 - .046*np.maximum(0., np.sin(a))**2


def build(body, level):
    form = _Form(body)
    n = (57,47,37,29,19)[level]
    a = np.linspace(-np.pi+.03, -3*np.pi-.03, n)
    u = np.linspace(0.,1.,n)
    ease = .014 + .003*u**12
    t = np.linspace(0.,1.,(17,15,13,11,9)[level])[:,None]
    bodice = shell(form.at(a, _neck(a)*(1-t)+_edge(a)*t, ease), .0020)
    t = np.linspace(0.,1.,(15,13,10,7,5)[level])[:,None]
    hem = .788+.058*np.sin(a-.6)-.037*np.maximum(-np.cos(a),0)**2
    skirt = shell(form.at(a,_skirt_top(a)*(1-t)+hem*t,
                          ease + .008 + t*(.017+.011*np.cos(3*a+.5)**2)), .0019)
    items = [(bodice,'satin','104bc7','fit'), (skirt,'silk','1949b6','skirt')]

    # Broad single strap crests the left shoulder, then narrows diagonally
    # across the open back. Both ends overlap sewn edges rather than floating.
    v = np.linspace(0.,1.,(29,23,17,13,8)[level])[:,None]
    a = .99+2.91*v + np.linspace(.115,-.115,4)*(1-.40*v)
    peak = np.where(v < .22, (_neck(a)-.005) + (1.345-_neck(a)+.005)*np.sin(np.pi*.5*v/.22),
                    1.113+.232*np.cos(np.pi*.5*(v-.22)/.78))
    y = peak + .006*np.sin(np.pi*v)
    items.append((shell(form.at(a,y,.017),.002), 'satin','195dde','fit'))
    # Localised curved paillettes on the rim of the cutaway, not a full sequin bodice.
    a = np.linspace(2.72,.15,(30,23,17,12,8)[level])[None,:]
    v = np.linspace(0.,1.,(5,5,4,3,3)[level])[:,None]
    y = _edge(a) + .002 + (.009+.016*np.sin((a-.15)/2.57*np.pi)**2)*v
    items.append((shell(form.at(a,y,.020+.001*np.sin(np.pi*v)),.0014),
                  'sequin','55a8f2','fit'))
    return items
