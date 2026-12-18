"""050y / wind shirt with working raglan openings over a cobalt wrap skirt."""
from operator import index

import numpy as np

from atelier import shell
from blender_pattern import _section, _torso


def build(body, level):
    level = index(level)
    if not 0 <= level < 5:
        raise ValueError("050y: expected LOD 0..4")
    rows, cols, n, nr, wr, wc = ((17,18,33,12,16,53),(14,15,29,10,14,43),
                                  (11,12,21,8,10,35),(8,9,17,6,7,27),
                                  (6,5,9,4,5,17))[level]
    ring = _torso(_section(body['p'][body['f']], .953), .953)
    sx, sz = np.ptp(ring,axis=0)/[.31372,.20274]
    pieces = []
    white = 'f1efe4'

    def cut(grid, thickness, mat, colour, bind):
        grid = grid * np.array([sx,1,sz])
        pieces.append((shell(grid,thickness),mat,colour,bind))

    # The first half of each side seam is precisely the *half oval* the
    # sleeve is cut to. The rest closes down the ribs. The top seam closes
    # beyond the neckline, leaving only the open front neck and two armscyes.
    start = .160
    arm_y = 1.45-.93*start
    r = .077
    first = np.linspace(0,.5,(rows+1)//2)
    t = np.r_[first,np.linspace(.5,1,rows-len(first)+1)[1:]][:,None]
    a = np.pi*np.minimum(2*t,1)
    hem = np.maximum(2*t-1,0)
    for front in (True,False):
        sign = 1 if front else -1
        for side in (-1,1):
            u = np.linspace(0,1,cols)
            ang = .5*np.pi*u
            reach = np.sin(ang)
            # More swing at the shirttail than at the underarm; a slightly
            # wider front overlaps the cut placket, not an open belly slit.
            high = (1.337 if front else 1.367)+.029*np.minimum(1,2*u)
            y_mid = (1-t)*high+t*((.988 if front else .969)+.034*u*u)
            y_side = arm_y+np.hypot(1,.93)*r*np.cos(a)
            y_side = (1-hem)*y_side+hem*1.010
            y = y_mid*(1-reach**2)+y_side*reach**2+.045*(1-t)**4*np.sin(np.pi*u)**2
            profile = np.interp(y,[.965,1.01,1.10,1.15,1.20,1.225,1.3,1.39],
                                [.187,.181,.151,.146,.152,.158,.174,.163])
            x = (profile*(1-reach**3)+(start+.026*hem)*reach**3)*reach
            if front:
                x -= .005*(1-u)**2
            back = np.interp(y,[.96,1.04,1.10,1.15,1.225,1.30,1.39],
                             [-.151,-.109,-.094,-.109,-.132,-.132,-.092])
            fore = np.interp(y,[.96,1.04,1.10,1.15,1.20,1.225,1.30,1.39],
                             [.127,.122,.128,.146,.185,.189,.142,.096])
            side_z = -.019+sign*r*np.sin(a)
            envelope = (fore+.019 if front else -.019-back)*np.cos(ang)
            neck = np.clip((.54-u)/.22,0,1)
            # Close the top over the shoulder outside the neck aperture.
            envelope *= 1-(1-neck)*(1-np.minimum(2*t,1))**2
            z = -.019 + sign*envelope+(side_z+.019)*reach**2
            cut(np.stack((side*x,y,z),-1),.0018,'knit',white,'fit')

    # The same oval as the armscye is sampled at the cap. Cuff-to-cap
    # length follows the sloped fixture; the rolled welt is pinned to the
    # actual terminal row, including its fore-and-aft bias.
    ang = np.linspace(0,2*np.pi+.026,n)
    def sleeve(q, side, welt=0):
        span = start+q*(.166+.011*np.cos(ang))
        radius = r-.023*q+.0028*np.sin(np.pi*q)+welt
        return np.stack(np.broadcast_arrays(side*span,
                        1.45-.93*span+np.hypot(1,.93)*radius*np.cos(ang),
                        -.019+radius*np.sin(ang)),-1)
    for side in (-1,1):
        q = np.linspace(0,1,nr)[:,None]
        cut(sleeve(q,side),.0018,'knit',white,'fit')
        q = np.linspace(.85,1,max(2,nr//3))[:,None]
        cut(sleeve(q,side,.0010),.0021,'knit','dbded5','fit')

    # The placket follows the loose fronts. A bias underlap wraps through
    # the right side, far enough that even the distant cut remains closed.
    u = np.linspace(-1,1,max(3,cols//4))
    v = np.linspace(0,1,max(5,rows//2))[:,None]
    y = 1.331-.335*v+.001*u
    z = np.interp(y,[.98,1.04,1.10,1.15,1.20,1.225,1.30,1.337],
                   [.128,.123,.129,.147,.186,.190,.143,.124])
    cut(np.stack(np.broadcast_arrays(.002+.009*u,y,z),-1),.0019,'knit','dbded5','fit')
    u = np.linspace(0,1,wc)
    v = np.linspace(0,1,wr)[:,None]
    a = .73+u*(2*np.pi+.94)-.12*v
    rise = np.clip((u-.77)/.23,0,1)**2
    stop = .657+.143*rise+.039*np.sin(a-.9)
    y = 1.065*(1-v)+v*stop
    widths = np.interp(y,[.60,.85,.95,1.0,1.065],[.229,.199,.183,.164,.122])
    depths = np.interp(y,[.60,.85,.95,1.0,1.065],[.166,.150,.135,.122,.096])
    # The over-edge clears the under-edge and grows into a diagonal flute.
    fly = .005*u+.012*rise*v+.014*v*v*np.sin(2*a+.9)**2
    cut(np.stack(((widths+.010+fly)*np.sin(a), y,
                  -.016+(depths+.018+fly)*np.cos(a)),-1),.0020,'silk','285a8d','skirt')
    return pieces
