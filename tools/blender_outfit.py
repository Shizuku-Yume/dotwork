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
    ribs = np.clip((y-.99)/.16, 0, 1)
    chest = np.clip((y-1.10)/.14, 0, 1)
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
        if mode not in ('fit', 'dress'):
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
            forearm = np.clip(.5 + (axis-.311)/.22, 0, 1)
            weights = np.column_stack((1-forearm, forearm, np.zeros((len(axis),2),'f')))
            joints = np.broadcast_to(np.asarray([*joint,0,0],'u1'), weights.shape)
        if len(p) != len(source):
            ids = np.tile(ids, 2)
            joints, weights = np.tile(joints, (2,1)), np.tile(weights, (2,1))
        result[k] = p+delta[ids], joints, weights
    return result


def _skin(mesh, mode, slots, fitted):
    p = np.asarray(mesh['p'], dtype='f')
    if mode == 'fit':
        p, j, w = fitted
    elif mode in ('skirt', 'train', 'dress'):
        if mode == 'dress':
            p, trunk_j, trunk_w = fitted
        # A loose hem spans both legs. Blend over its width instead of
        # inheriting the abrupt weight gradient of a fitted thigh panel.
        x, y = p[:,0], p[:,1]
        # A lateral weight gradient at the ankle is amplified by the
        # hip-to-hem lever arm. Keep the blend wide on long free panels.
        if mode == 'train':
            # Rear tails hang from the waist; thigh twist must not pull
            # either wing around the body during a lateral evade.
            reach = .30
            leg = .52*np.clip((1.-y)/.46, 0, 1)
        else:
            reach = np.maximum(.215, 1.04-y)
            leg = np.clip((1.-y)/.35, 0, 1)
        share = np.clip(.5 + .5*x/reach, 0, 1)
        weights = np.column_stack((1-leg, leg*share, leg*(1-share), np.zeros_like(leg)))
        bones = np.array([slots[name] for name in ('Jnt_C_Hip','Jnt_L_Leg1Twist',
                                                   'Jnt_R_Leg1Twist','Jnt_C_Hip')], 'u1')
        order = np.argsort(-weights, axis=1)
        j = bones[order]
        w = np.take_along_axis(weights, order, axis=1)
        if mode == 'dress':
            # Both fields are rigid at the hip between y=.99 and 1.00.
            upper = y >= .995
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
