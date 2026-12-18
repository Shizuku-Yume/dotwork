"""022e | Wine swallowtail, two rolled revers, pale high-waisted column."""
import numpy as np

from atelier import shell
from look_022 import _measure


def build(body, level):
    block = _measure(body)
    n = (61, 49, 39, 29, 19)[level]
    m = (16, 14, 11, 8, 6)[level]
    def weave(a, y, ease):
        r = block(y, a) + ease
        return np.stack((r*np.sin(a), y, r*np.cos(a)), -1)

    # Narrow high-waist column, topped by the inset shirt front. The burgundy
    # fronts hang *outside* it; the split tails start under the back waist.
    u, t = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m))
    a = np.pi + u*(2*np.pi+.065)
    waist = 1.096 + .022*np.cos(a)
    y = waist + (.48+.018*np.cos(2*a)-waist)*t
    ease = .014 + .036*t + .014*t*np.cos(2*a)**2 + .004*u**12
    column = shell(weave(a, y, ease)[:, ::-1], .0018)
    a, t = np.meshgrid(np.linspace(-.84,.84, (21,17,13,9,7)[level]),
                       np.linspace(0,1,(11,9,7,5,4)[level]))
    neck = 1.296-.022*np.sin(a[0])**2
    upper_rows = max(2,len(t)//3)
    shirt_y = np.vstack((np.linspace(neck, np.full_like(neck,1.225),upper_rows),
                         np.linspace(1.225,1.073-.006*np.sin(a[0])**2,len(t)-upper_rows+1)[1:]))
    shirt = shell(weave(a, shirt_y, .012)[:, ::-1], .0013)
    pieces = [(column, 'brocade', '3A2132', 'dress'),
              (shirt, 'silk', 'DFC9B8', 'fit')]

    # Each forepart includes its rear tail, with the slit rising between them.
    # A peak at the front edge, scooped hip and two narrow points at the rear.
    half = (32, 26, 20, 14, 9)[level]
    for sign in (-1, 1):
        u, t = np.meshgrid(np.linspace(0, 1, half), np.linspace(0, 1, m))
        front = .12+.49*(1-t)**1.7
        back = np.pi - .023 - .085*t**3
        a = sign*(front+(back-front)*u)
        root_a = sign*(.61+(np.pi-.023-.61)*u)
        top = 1.293 - .023*np.cos(2*np.pi*u) - .094*np.sin(root_a)**8
        rear = np.clip((u-.53)/.47, 0, 1)
        bottom = .993 + .033*np.exp(-((u-.34)/.24)**2) - .40*rear**1.4
        bottom += .052*np.clip((u-.91)/.09,0,1)
        y = top + (bottom-top)*t
        skirt = np.maximum(1.035-y, 0)
        ease = .024 + .008*np.maximum(np.cos(a),0) + .25*skirt
        grid = weave(a, y, ease)
        grid[...,2] -= .23*skirt*rear
        coat = shell(grid[:, ::-sign], .0024)
        pieces.append((coat, 'velvet', '621B32', 'dress'))

        # Revers laid on the front. Its roll edge follows the jacket opening;
        # the notched return is cut into the outer edge, not a floating collar.
        v, s = np.meshgrid(np.linspace(0, 1, (8,7,5,4,3)[level]),
                           np.linspace(0, 1, (18,14,11,8,5)[level]))
        y = 1.27 - .213*s + v*.007*np.sin(np.pi*s)
        front_t = (1.27-y)/(.277)
        fold_a = .12+.49*(1-front_t)**1.7
        width = (.025 + .35*(1-s)**.6 -
                 .11*np.exp(-((s-.23)/.085)**2))
        a = sign*(fold_a + v*width)
        ease = .026 + .008*np.cos(a) + .008*np.sin(np.pi*v)*(1-.7*s)
        pieces.append((shell(weave(a, y, ease)[:, ::-sign], .0016),
                       'satin', '903347', 'fit'))

    # A single left half-sleeve. Right side stops at the jacket armhole.
    a, s = np.meshgrid(np.linspace(-np.pi, np.pi+.070, (29,24,19,14,10)[level]),
                       np.linspace(0,1,(15,13,11,9,7)[level]))
    axis = np.hypot(1,.93)
    def tube(x,rad):
        return np.stack((x+.93/axis*rad*np.cos(a),
                         1.45-.93*x+rad/axis*np.cos(a),
                         -.019+rad*np.sin(a)), -1)
    # Lower half of the cap is cut from the jacket's exact armhole seam.
    # The upper half rolls over the shoulder and becomes an ordinary sleeve.
    theta = 1.55-.78*np.sin(a)
    u = (theta-.61)/(np.pi-.023-.61)
    base = 1.293-.023*np.cos(2*np.pi*u)-.094*np.sin(theta)**8
    edge = weave(theta, base, .024+.008*np.maximum(np.cos(theta),0))
    crown = np.maximum(np.cos(a),0)
    edge[...,0] -= .049*crown**2
    edge[...,1] += .161*crown**2
    straight = tube(.222+.077*s,.048-.004*s)
    middle = tube(.224+.012*s,.059)
    sleeve = (1-s[...,None])**2*edge + 2*((1-s)*s)[...,None]*middle + s[...,None]**2*straight
    # Ease over the acromion, not a straight chord from the revers to elbow.
    cap = .048*np.sin(np.pi*np.minimum(s/.75,1))**.8+.012*(1-s)
    sleeve[...,1] += cap*crown**2
    pieces.append((shell(sleeve, .0019), 'velvet', '621B32', 'fit'))
    return pieces
