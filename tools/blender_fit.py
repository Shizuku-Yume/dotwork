"""Garment-to-surface binding in metres (Y up). Only fit() needs Blender."""
import re

import numpy as np


def _unit(v):
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(norm == 0):
        raise ValueError("Collapsed triangle in the garment mapping")
    return v / norm


def _side(name):
    # Jnt_L_Arm / Arm.L; also recognise LeftArm / ArmRight.
    for token in re.split(r"[_. -]", name):
        if token.lower() in ("l", "left") or re.search(r"^Left[A-Z]|[a-z]Left$", token):
            return -1
        if token.lower() in ("r", "right") or re.search(r"^Right[A-Z]|[a-z]Right$", token):
            return 1
    return 0


def _weight_map(body, palette):
    names = list(body["palette"])
    slots = {name: i for i, name in enumerate(palette)}
    if not 1 <= len(slots) == len(palette) <= 256:
        raise ValueError("Expected 1 to 256 unique target joint names")
    j, w = body["j"], body["w"]
    table = np.zeros((len(names), len(slots)))
    for i, name in enumerate(names):
        if name in slots:
            table[i, slots[name]] = 1
    mass = np.bincount(j.ravel(), w.ravel(), minlength=len(names))
    missing = [i for i, name in enumerate(names) if mass[i] and name not in slots]
    if not missing:
        return table

    # Use co-influences first. If the region is rigid, use nearest weighted
    # support centre (not joint list order). Never cross sides or default to Hip.
    centers = np.stack([np.bincount(j.ravel(), (w * axis[:, None]).ravel(),
                                    minlength=len(names)) for axis in body["p"].T], axis=1)
    centers[mass > 0] /= mass[mass > 0, None]
    for i in missing:
        nearby = np.array([k for k, name in enumerate(names) if mass[k]
                           and name in slots and _side(name) == _side(names[i])], dtype=int)
        if not len(nearby):
            raise ValueError(f"No supported neighbour for joint {names[i]}")
        influence = ((j == i) * w).sum(axis=1)
        overlap = np.bincount(j.ravel(), (w * influence[:, None]).ravel(),
                              minlength=len(names))[nearby]
        if overlap.sum() > 0:
            table[i, [slots[names[k]] for k in nearby]] = overlap / overlap.sum()
        else:
            k = nearby[np.argmin(np.linalg.norm(centers[nearby] - centers[i], axis=1))]
            table[i, slots[names[k]]] = 1
    return table


def project(p, body, *, clearance=.003):
    """Return fitted XYZ, original face IDs and barycentrics.

    Only insufficient normal clearance is corrected. The supplied body vertex
    normals identify the outside even if triangle winding is reversed.
    """
    import bpy
    from mathutils.bvhtree import BVHTree
    if clearance < 0:
        raise ValueError("Clearance is a nonnegative distance in metres")
    p = np.asarray(p, dtype=np.float64)
    bp = np.asarray(body["p"], dtype=np.float64)
    faces = body["f"]
    abc = bp[faces]
    cross = np.cross(abc[:, 1] - abc[:, 0], abc[:, 2] - abc[:, 0])
    live = np.flatnonzero(np.any(cross != 0, axis=1))
    if not len(live):
        raise ValueError("No nondegenerate body faces")
    tree = BVHTree.FromPolygons(bp.tolist(), faces[live].tolist(), all_triangles=True)
    tri = np.empty(len(p), dtype=np.int32)
    hit = np.empty_like(p)
    for i, point in enumerate(p):
        location, _, index, _ = tree.find_nearest(point)
        tri[i], hit[i] = live[index], location

    verts = faces[tri]
    a, b, c = abc[tri].transpose(1, 0, 2)
    u, v, d = b - a, c - a, hit - a
    area = cross[tri]
    # Oriented area ratios; remove float32 BVH round-off on a shared edge.
    dual = area / (area * area).sum(axis=1, keepdims=True)
    s = np.einsum("ij,ij->i", np.cross(d, v), dual)
    t = np.einsum("ij,ij->i", np.cross(u, d), dual)
    bary = np.maximum(np.column_stack((1 - s - t, s, t)), 0.)
    bary /= bary.sum(axis=1, keepdims=True)
    anchor = np.einsum("ij,ijk->ik", bary, abc[tri])
    outward = _unit(area)
    guide = np.einsum("ij,ijk->ik", bary, body["n"][verts])
    outward[(outward * guide).sum(axis=1) < 0] *= -1
    # At a seam the nearest triangle can be the 2 mm turned edge rather
    # than the broad panel. Move to the actual closest point first when
    # buried; following only the wall normal leaves the point inside.
    offset = p - anchor
    gap = (offset * outward).sum(axis=1)
    buried = (offset * guide).sum(axis=1) < 0
    length = np.linalg.norm(offset, axis=1)
    edge = buried & (np.min(bary,axis=1) < 1e-5)
    q = p.copy()
    near = ~edge & (buried | (length < clearance))
    q[near] += (clearance-gap[near,None])*outward[near]
    if edge.any():
        q[edge] = anchor[edge] - clearance * _unit(offset[edge])
    return q, tri, bary


def fit(p, body, palette, *, clearance=.003):
    """Transfer up to four normalized influences from the projected triangle."""
    q, tri, bary = project(p, body, clearance=clearance)
    verts = body['f'][tri]

    table = _weight_map(body, palette)
    j = np.zeros((len(p), 4), dtype=np.uint8)
    w = np.zeros((len(p), 4), dtype=np.float32)
    for i, (indices, coeff) in enumerate(zip(verts, bary)):
        weights = (coeff[:, None] * body["w"][indices]).ravel()
        active = weights > 0
        mix = weights[active] @ table[body["j"][indices].ravel()[active]]
        keys = np.argsort(-mix, kind="stable")[:4]
        keys = keys[mix[keys] > 0]
        if not len(keys):
            raise ValueError(f"Unweighted surface at face {tri[i]}")
        j[i, :len(keys)] = keys
        w[i, :len(keys)] = mix[keys] / mix[keys].sum()
    return q, j, w, tri, bary


def _frames(abc):
    a, b, c = abc.transpose(1, 0, 2)
    x = _unit(b - a)
    z = _unit(np.cross(x, c - a))
    return np.stack((x, np.cross(z, x), z), axis=1)


def refit(q, body, target_p, tri, bary):
    """Follow resized or posed body XYZ, same topology. Preserve offset in metres.

    The full offset rotates with the triangle so a hem beyond a boundary
    keeps its tangential overhang as well as its normal clearance.
    """
    verts = body["f"][tri]
    old = np.asarray(body["p"], dtype=np.float64)[verts]
    new = np.asarray(target_p, dtype=np.float64)[verts]
    delta = q - np.einsum("ij,ijk->ik", bary, old)
    local = np.einsum("ijk,ik->ij", _frames(old), delta)
    return (np.einsum("ij,ijk->ik", bary, new)
            + np.einsum("ij,ijk->ik", local, _frames(new)))


def resize(p, *, shoulders=1., waist=1., height=1.):
    """Neutral full-body XYZ scales about X=Z=0; height is measured from the sole.

    Shoulder width and waist girth act in separate smooth height bands.
    Identical bind-space seam positions receive identical displacements.
    """
    p = np.asarray(p, dtype=np.float64)
    if min(shoulders, waist, height) <= 0 or np.ptp(p[:, 1]) == 0:
        raise ValueError("Expected positive scales and a full-height rest mesh")
    foot = p[:, 1].min()
    h = (p[:, 1] - foot) / np.ptp(p[:, 1])
    def band(center, radius):
        return np.maximum(0., 1. - ((h - center) / radius) ** 2) ** 2
    girth = 1. + (waist - 1.) * band(.58, .15)
    result = p.copy()
    result[:, 0] *= girth + (shoulders - 1.) * band(.82, .14)
    result[:, 2] *= girth
    result[:, 1] = foot + (p[:, 1] - foot) * height
    return result
