"""Blender side of the five-level accessory build. One process per outfit."""
from importlib import import_module
from pathlib import Path
import sys

import bpy
import numpy as np

from atelier import panel
from blender_fit import fit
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


def _skin(mesh, mode, body, slots):
    p = np.asarray(mesh['p'], dtype='f')
    if mode == 'fit':
        # Fit coincident seams just once. Use a shared displacement and
        # binding across both sides of a lined panel to preserve thickness.
        f = mesh['f']
        half = len(p)//2
        lined = (len(p) == 2*half and len(f) == 4*(half-1) and
                 np.max(np.linalg.norm(p[:half]-p[half:], axis=1)) < .006)
        source = .5*(p[:half]+p[half:]) if lined else p
        unique, ix = np.unique(source, axis=0, return_inverse=True)
        q, j, w, _, _ = fit(unique, body, list(slots), clearance=.004)
        if lined:
            ix = np.tile(ix, 2)
        p = p + (q-unique)[ix]
        j = np.asarray(list(slots.values()), 'u1')[j[ix]]
        w = w[ix]
    elif mode == 'skirt':
        # A loose hem spans both legs. Blend over its width instead of
        # inheriting the abrupt weight gradient of a fitted thigh panel.
        x, y = p[:,0], p[:,1]
        share = np.clip(.5 + x/.38, 0, 1)
        leg = np.clip((.997-y)/.32, 0, 1)
        weights = np.column_stack((1-leg, leg*share, leg*(1-share), np.zeros_like(leg)))
        bones = np.array([slots[name] for name in ('Jnt_C_Hip','Jnt_L_Leg1Twist',
                                                   'Jnt_R_Leg1Twist','Jnt_C_Hip')], 'u1')
        order = np.argsort(-weights, axis=1)
        j = bones[order]
        w = np.take_along_axis(weights, order, axis=1)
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
        out = {}
        for k, (mesh, fabric, color, mode) in enumerate(pieces):
            bound = _skin(mesh, mode, body, slots)
            out.update({f'{k}_{attr}': a for attr, a in bound.items()})
        out['materials'] = np.array([(fab, color) for _, fab, color, _ in pieces])
        np.savez(work/f'{level}.npz', **out)


if __name__ == '__main__':
    export(Path(sys.argv[1]), sys.argv[2])
