"""027: oat-coloured fisherman knit; low bias cowl, drop sleeves and shirt-tail hem."""
import numpy as np

from atelier import shell
from blender_pattern import _section, _torso


def build(body, level):
    cols, rows, cuff = ((61, 20, 27), (47, 17, 23), (39, 14, 19),
                        (27, 11, 13), (19, 9, 9))[level]
    hip = _torso(_section(body['p'][body['f']], .95), .95)
    sx, sz = np.ptp(hip, axis=0) / [.316, .204]
    # One side-seamed sweater, knitted on the bias at the neck. The front
    # is tucked up; the back drops into a curved shirt-tail. The broad
    # waist eases over the hips instead of tracing the underbust.
    a = np.linspace(np.pi+.025, -np.pi-.025, cols)[None, :]
    v = np.linspace(0, 1, rows)[:, None]
    front, side = np.cos(a), np.sin(a)
    neck = 1.313 + .049*side - .043*front**2 - .01*front
    neck += (1.198-.006*side-neck)*abs(side)**4
    hem = .735 + .063*front + .018*side**2
    bust = np.minimum(1.227,neck-.016)
    y = np.concatenate((np.linspace(neck,bust,3,endpoint=False),
                        np.linspace(bust,hem,rows-3)))[:,0,:]
    def cut(y, v, lift):
        widths = np.interp(y, [.66,.78,.91,.96,1.04,1.12,1.20,1.27,1.37],
                           [.191,.200,.202,.198,.190,.177,.181,.181,.151])
        depth = np.interp(y, [.66,.87,.96,1.06,1.13,1.215,1.28,1.37],
                          [.131,.148,.148,.125,.115,.155,.132,.092])
        # Knitted ease over the collarbone-bust hollow; without it the wide
        # gauge bridges straight across and its chords sink under the skin.
        bust = (.012+.006*level)*np.maximum(front,0)*np.exp(
            -((y-1.222)/.065)**2-((np.abs(side)-.55)/.30)**2)
        # Six soft flutes in the hem, knitted ridges following the bias.
        folds = .007*v**1.4*np.cos(6*a+.32) + .0035*np.sin(4*a+3*v)
        x = (widths+folds+lift+bust)*sx*side
        z = (.013*np.exp(-((y-1.215)/.08)**2) - .012
             + (depth+folds+lift+bust)*sz*front)
        return np.stack((x, y, z), axis=-1)
    result = [(shell(cut(y, v, .002), .0032), 'knit', 'e8d9be', 'dress')]
    # Folded seed-stitch band laps the actual neckline. Its lower edge
    # curves away from the shoulder and closes again against the cloth.
    u = np.array([0, .25, .68, 1])[:, None]
    band = cut(neck-.050*u+.002, np.zeros_like(u),
               .0036+.007*np.sin(np.pi*u))
    result.append((shell(band, .0024), 'knit', 'ded0b4', 'fit'))
    for hand in (-1, 1):
        t = np.linspace(0, 1, (12,10,8,6,5)[level])[:, None]
        th = np.linspace(-.021, 2*np.pi+.021, cuff)[None, :]
        c, s = np.cos(th), np.sin(th)
        # A dropped saddle seam. The sleeve narrows, pools over the wrist
        # then closes to a long cuff over the hand rather than a bell.
        axis = (.166-.054*c)*(1-t)+.470*t
        r = np.interp(t, [0,.22,.66,.81,.89,1], [.069,.068,.061,.066,.054,.043])
        rib = .0024*np.cos(6*th+4*t)*np.sin(np.pi*t)
        grid = np.stack(np.broadcast_arrays(hand*(axis+.681*(r+rib)*c),
                        1.45-.93*axis+.732*(r+rib)*c,
                        -.019+(r+rib)*s), axis=-1)
        result.append((shell(grid, .0032), 'knit', 'e8d9be', 'fit'))
    return result
