"""Blender side of the five-level accessory build. One process per outfit."""
from importlib import import_module
from pathlib import Path
import sys

import bpy
import numpy as np

from atelier import panel
from blender_fit import project
from blender_pattern import skirt


def study(body, level):
    """Test three materials, two binding modes and a sheer free panel."""
    from blender_bow import bow
    pleats = skirt(body, level, style='accordion')
    pin = bow(level)
    pin['p'] += [0, 1.014, .109]
    scarf = panel([[(30,1040,-78),(73,1045,-76),(118,1025,-57)],
                   [(34,990,-149),(105,955,-175),(166,983,-112)],
                   [(66,828,-215),(143,820,-208),(218,840,-125)],
                   [(82,575,-262),(173,665,-233),(198,728,-169)]], level, 3, 8)
    return [(pleats,'satin','314969','skirt'), (pin,'velvet','a33744','fit'),
            (scarf,'organza','cbdeee','skirt')]


def _trunk(p, slots):
    # Nearest faces at an armhole can switch from rib to upper arm over
    # a few millimetres. Interpolate the supporting spine instead.
    y = p[:,1]
    # Smooth section averages of the donor's hip, rib and upper chest
    # weights. A hard waist hinge compresses the bodice on landing.
    ribs = np.interp(y, (.99,1.05,1.10,1.15,1.20), (0,.45,.78,.98,1))
    chest = np.interp(y, (1.02,1.05,1.10,1.15,1.20,1.24), (0,.03,.17,.54,.86,1))
    w = np.column_stack((1-ribs, ribs-chest, chest, np.zeros_like(y)))
    names = ('Jnt_C_Hip','Jnt_C_Spine1','Jnt_C_Spine2','Jnt_C_Hip')
    bones = np.array([slots[name] for name in names], 'u1')
    order = np.argsort(-w, axis=1)
    return bones[order], np.take_along_axis(w, order, axis=1)


def _fit_pieces(pieces, body, slots):
    # One BVH for the whole outfit. Use a shared displacement and binding
    # across both sides of a lined panel to preserve thickness.
    sources = {}
    for k, (mesh, _, _, mode) in enumerate(pieces):
        if mode not in ('fit', 'dress', 'skirt', 'train', 'trouser_L', 'trouser_R'):
            continue
        p = np.asarray(mesh['p'], dtype='f')
        f = mesh['f']
        half = len(p)//2
        lined = (len(p) == 2*half and len(f) == 4*(half-1) and
                 np.max(np.linalg.norm(p[:half]-p[half:], axis=1)) < .006)
        sources[k] = .5*(p[:half]+p[half:]) if lined else p
    if not sources:
        return {}
    unique, ix = np.unique(np.vstack(list(sources.values())), axis=0, return_inverse=True)
    q, _, _ = project(unique, body, clearance=.004)
    delta = q - unique
    result = {}
    start = 0
    for k, source in sources.items():
        ids = ix[start:start+len(source)]
        start += len(source)
        p = pieces[k][0]['p']
        if pieces[k][3] not in ('fit', 'dress'):
            shift = delta[ids]
            if len(p) != len(source):
                shift = np.tile(shift, (2,1))
            result[k] = (p+shift, None, None)
            continue
        # Transfer arm weights only to sleeve pieces. A fan or flounce
        # can be wide but must never be pulled along by the nearest hand.
        axis = (abs(source[:,0])-.93*(source[:,1]-1.45))/(1+.93**2)
        r = np.hypot((source[:,1]-1.45+.93*abs(source[:,0]))/np.hypot(1,.93), source[:,2]+.019)
        sleeve = pieces[k][3] == 'fit' and np.mean((axis > .165) & (r < .135)) > .5
        if not sleeve:
            joints, weights = _trunk(source+delta[ids], slots)
        else:
            # Wide bell cuffs are far from the skin. Interpolate along the
            # arm axis, not around its circumference, through the elbow.
            side = 'L' if source[:,0].mean() > 0 else 'R'
            joint = [slots[f'Jnt_{side}_Arm{i}'] for i in (1, 2)]
            forearm = np.clip(.5 + (axis-.311)/.145, 0, 1)
            twist = f'Jnt_{side}_Arm1Twist'
            roll = .56*(1-forearm) if twist in slots else np.zeros_like(axis)
            weights = np.column_stack((1-forearm-roll,forearm,roll,np.zeros_like(axis)))
            joints = np.broadcast_to(np.asarray([*joint,slots.get(twist, joint[0]),0],'u1'), weights.shape)
        if len(p) != len(source):
            ids = np.tile(ids, 2)
            joints, weights = np.tile(joints, (2,1)), np.tile(weights, (2,1))
        result[k] = p+delta[ids], joints, weights
    return result


def _skin(mesh, mode, slots, fitted):
    p = fitted[0] if fitted is not None else np.asarray(mesh['p'], dtype='f')
    if mode == 'fit':
        p, j, w = fitted
    elif mode in ('trouser_L','trouser_R'):
        side = mode[-1]
        # A trouser leg turns with one thigh even at the inseam. Transfer
        # from upper twist to the knee and shin over the donor's bend zone.
        y = p[:,1]
        hip = np.interp(y, (.75,.81,.88,.96,1.), (0,.23,.70,.95,1))
        thigh = np.interp(y, (.54,.60,.68,.75), (1,.75,.32,0))
        shin = np.interp(y, (.40,.44,.48,.52,.56), (1,.88,.68,.29,0))
        names = ('Jnt_C_Hip',f'Jnt_{side}_Leg1Twist',f'Jnt_{side}_Leg1',f'Jnt_{side}_Leg2')
        weights = np.column_stack((hip, 1-hip-thigh, thigh-shin, shin))
        order = np.argsort(-weights, axis=1)
        j = np.array([slots[n] for n in names], 'u1')[order]
        w = np.take_along_axis(weights, order, axis=1)
    elif mode in ('skirt', 'train', 'dress'):
        if mode == 'dress':
            p, trunk_j, trunk_w = fitted
        x, y, z = p.T
        if mode == 'train':
            # Rear tails hang from the waist; thigh twist must not pull
            # either wing around the body during a lateral evade.
            reach = .30
            leg = .52*np.clip((1.-y)/.46, 0, 1)
        else:
            # Hold each side over its own leg. Across the front seam the
            # blend widens toward the ankle to limit shear on long gowns.
            reach = .145 + .70*np.maximum(0, .79-y)
            leg = np.interp(y+.008*np.tanh(-z/.055)*np.clip((.99-y)/.05,0,1),
                            (.72,.77,.81,.855,.90,.95,.99), (1,.86,.65,.43,.24,.09,0))
        share = np.clip(.5 + .5*x/reach, 0, 1)
        joints = ('Jnt_C_Hip','Jnt_L_Leg1Twist','Jnt_R_Leg1Twist','Jnt_C_Hip')
        weights = np.column_stack((1-leg, leg*share, leg*(1-share), np.zeros_like(leg)))
        bones = np.broadcast_to(np.asarray([slots[n] for n in joints], 'u1'), weights.shape)
        if mode != 'train' and 'Jnt_L_Leg1' in slots:
            # At the knee the donor follows Leg1, not its upper twist.
            lower = y < .71
            regular = np.clip((.71-y[lower])/.165, 0, 1)
            left = share[lower]
            weights[lower] = np.column_stack((left*regular, left*(1-regular),
                                               (1-left)*(1-regular), (1-left)*regular))
            bones = bones.copy()
            bones[lower,0], bones[lower,3] = slots['Jnt_L_Leg1'], slots['Jnt_R_Leg1']
        order = np.argsort(-weights, axis=1)
        j = np.take_along_axis(bones, order, axis=1)
        w = np.take_along_axis(weights, order, axis=1)
        if mode == 'dress':
            upper = y >= .99
            j[upper], w[upper] = trunk_j[upper], trunk_w[upper]
    else:
        j = np.full((len(p), 4), slots[mode], 'u1')
        w = np.zeros(j.shape, 'f')
        w[:, 0] = 1
    return dict(p=p.astype('f'), n=mesh['n'], uv=mesh['uv'], f=mesh['f'], j=j, w=w)


def export(work, code):
    with np.load(work/'body.npz') as src:
        body = dict(src)
    slots = dict(zip(body.pop('names').tolist(), body.pop('slots').tolist()))
    build = study if code == 'study' else import_module('look_'+code).build
    for level in range(5):
        pieces = build(body, level)
        fitting = _fit_pieces(pieces, body, slots)
        out = {}
        for k, (mesh, fabric, color, mode) in enumerate(pieces):
            bound = _skin(mesh, mode, slots, fitting.get(k))
            out.update({f'{k}_{attr}': a for attr, a in bound.items()})
        out['materials'] = np.array([(fab, color) for _, fab, color, _ in pieces])
        np.savez(work/f'{level}.npz', **out)


if __name__ == '__main__':
    export(Path(sys.argv[1]), sys.argv[2])
