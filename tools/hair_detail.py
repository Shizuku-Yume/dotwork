"""Offline hair-card detail for normalized, top-left UVs (V runs root to tip).

Does not open or rewrite the shared HR image. A new local RGBA atlas is returned;
use its accompanying UVs, not the original mesh UVs. No game material binding.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def _byte(value):
    return np.rint(np.clip(value, 0, 255)).astype(np.uint8)


def _smooth(lo, hi, value):
    x = np.clip((value - lo) / (hi - lo), 0, 1)
    return x*x*(3 - 2*x)


def _unit(v):
    length = np.linalg.norm(v)
    return v / length if length > 1.e-9 else None


def _blur(value):
    return np.asarray(Image.fromarray(_byte(value)).filter(ImageFilter.GaussianBlur(.60)),
                      dtype=np.float32)


def _texture(rgba, root, tip):
    h, w = rgba.shape[:2]
    u = (np.arange(w, dtype=np.float32)[None, :] + .5) / w
    v = (np.arange(h, dtype=np.float32)[:, None] + .5) / h
    alpha = rgba[..., 3].astype(np.float32)
    softened = _blur(alpha)
    lum = rgba[..., :3] @ np.array([.2126, .7152, .0722], dtype=np.float32)
    # Recover edge luminance from covered pixels before applying straight alpha.
    # Otherwise the shared grayscale map's transparent black leaks into wisps.
    edge_lum = _blur(lum * (alpha / 255)) * 255 / np.maximum(1, softened)
    lum = np.where(alpha > 244, lum, np.where(softened > 0, edge_lum, 155))
    drift = .008*np.sin(2*np.pi*(1.45*v + .1))
    fibers = (.62*np.cos(2*np.pi*min(44, w/5)*(u + drift))
              + .38*np.cos(2*np.pi*min(71, w/3)*(u - .55*drift) + 1.9))
    sheen = .085*(.5 + .5*np.cos(2*np.pi*(8.4*u + .13*v)))**5
    gradient = root + (tip-root)*_smooth(0, 1, v[..., None])
    out = np.empty_like(rgba)
    out[..., :3] = _byte(gradient * (.64 + .48*lum/255 + .085*fibers + sheen)[..., None])
    out[..., 3] = _byte(.60*alpha + .40*softened)
    return out


def _fiber_tile(h, root, tip):
    # Dedicated tapered ribbon texture. Its edge RGB stays dyed at zero alpha.
    u = (np.arange(32, dtype=np.float32)[None, :] + .5) / 32
    v = (np.arange(h, dtype=np.float32)[:, None] + .5) / h
    axis = .50 + .055*np.sin(2*np.pi*(.65*v + .15))
    radial = np.abs(u-axis)
    width = .43*(1-v)**.55
    mask = (1-_smooth(width-.060, width+.055, radial)) * (1-_smooth(.82, 1, v))
    streak = .83 + .095*np.cos(2*np.pi*(5*(u-axis))) + .10*(1-_smooth(.01, .14, radial))
    color = root + (tip-root)*_smooth(0, 1, v[..., None])
    tile = np.empty((h, 32, 4), np.uint8)
    tile[..., :3] = _byte(color * streak[..., None])
    tile[..., 3] = _byte(234*mask)
    return tile


def _boundary_tips(p, uv, f):
    # Count geometry edges, not just vertex IDs, so split UV seams with
    # coincident vertices do not masquerade as tips. Original loose edges stay.
    _, point = np.unique(np.round(p, 7), axis=0, return_inverse=True)
    edges = np.vstack([f[:, [i, (i+1) % 3, (i+2) % 3]] for i in range(3)])
    pairs = np.sort(point[edges[:, :2]], axis=1)
    _, inverse, count = np.unique(pairs, axis=0, return_inverse=True, return_counts=True)
    order = []
    boundary = count[inverse] == 1
    for face, (a, b, c) in zip(np.tile(np.arange(len(f)), 3)[boundary], edges[boundary]):
        du, dv = uv[b] - uv[a]
        length = np.linalg.norm(p[b] - p[a])
        if (length >= .004 and abs(dv) <= .4*abs(du) and abs(du) > 1.e-5
                and uv[c, 1] < min(uv[a, 1], uv[b, 1]) - 1.e-5):
            order.append((length, int(a), int(b), int(c), int(face)))
    return sorted(order, key=lambda e: (-e[0], e[1], e[2]))


def _skin(j, w, a, b, t):
    weights = {}
    for vertex, scale in ((a, 1-t), (b, t)):
        for joint, weight in zip(j[vertex], w[vertex]):
            if weight > 0:
                joint = int(joint)
                weights[joint] = weights.get(joint, 0.) + float(weight)*scale
    top = sorted(weights.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
    ids, amounts = np.zeros(4, dtype=j.dtype), np.zeros(4, dtype=w.dtype)
    for k, (joint, weight) in enumerate(top):
        ids[k], amounts[k] = joint, weight
    amounts /= amounts.sum()
    return ids, amounts


def _strand(p, n, j, w, edge):
    length, a, b, c, _ = edge
    side = (p[b] - p[a])/length
    center = (p[a] + p[b])/2
    outward = center - p[c]
    flow = _unit(outward - side*np.dot(outward, side))
    up = _unit(n[a] + n[b])
    if flow is None or up is None:
        return None
    # Short, curved ribbons attached on the original edge, with endpoint
    # barycentric weights. At a taper, inherit a nearby edge blend rather
    # than sending every new vertex to a fixed head bone.
    reach = min(.018, .43*length)
    half = min(.00125, .09*length)
    left, right = .52 - half/length, .52 + half/length
    weights_at = (left, right, .52 - .56*half/length, .52 + .56*half/length, .52)
    new_p, new_n, ids, weights = [], [], [], []
    for t, s in zip(weights_at, (0, 0, .55, .55, 1.)):
        t = float(t)
        q = (1-t)*p[a] + t*p[b]
        new_p.append(q + reach*(s*flow + s*s*(.10*up + .08*side)))
        normal = _unit((1-t)*n[a] + t*n[b] - .20*s*flow)
        new_n.append(up if normal is None else normal)
        bone_ids, amounts = _skin(j, w, a, b, t)
        ids.append(bone_ids)
        weights.append(amounts)
    return (new_p, new_n, ids, weights), weights_at[:2]


def enhance(data, rgba, *, root=(60, 32, 45), tip=(150, 65, 80)):
    """Return independent mesh arrays and a local uint8 RGBA hair atlas.

    Input UVs must be within [0,1] with card roots at lower V; no rotation
    inference for cards that share the same texels. Closed or welded cards
    without eligible tip boundaries are shaded but not given extra strands.
    """
    p, n, uv, f, j, w, palette = (np.asarray(data[k]) for k in ("p", "n", "uv", "f", "j", "w", "palette"))
    rgba = np.asarray(rgba)
    if rgba.dtype != np.uint8 or rgba.ndim != 3 or rgba.shape[2] != 4 or min(rgba.shape[:2]) < 2:
        raise ValueError("rgba must be a uint8 H×W×4 image, at least 2×2")
    root, tip = (np.asarray(x, dtype=np.float32) for x in (root, tip))
    if any(x.shape != (3,) or not np.all(np.isfinite(x) & (x >= 0) & (x <= 255)) for x in (root, tip)):
        raise ValueError("root and tip must be finite RGB triples in [0,255]")
    count = len(p)
    if (p.shape != (count, 3) or n.shape != p.shape or uv.shape != (count, 2)
            or f.ndim != 2 or f.shape[1] != 3 or j.shape != (count, 4) or w.shape != j.shape
            or palette.ndim != 1 or not all(np.issubdtype(x.dtype, np.floating) for x in (p, n, uv, w))
            or not all(np.issubdtype(x.dtype, np.integer) for x in (f, j))
            or not all(np.isfinite(x).all() for x in (p, n, uv, w))
            or np.any((uv < 0) | (uv > 1)) or np.any((j < 0) | (j >= len(palette)))
            or np.any((f < 0) | (f >= count)) or np.any(w < 0)
            or not np.allclose(w.sum(axis=1), 1, atol=1.e-5, rtol=0)):
        raise ValueError("invalid hair-card geometry, UVs or skin weights")
    mesh = {k: value.copy() for k, value in zip(("p", "n", "uv", "f", "j", "w", "palette"), (p, n, uv, f, j, w, palette))}
    atlas = _texture(rgba, root, tip)
    append = []
    for edge in _boundary_tips(p, uv, f)[:12]:
        ribbon = _strand(p, n, j, w, edge)
        if ribbon is not None:
            append.append((edge, *ribbon))
    if not append:
        return mesh, atlas

    # Duplicate tile edge RGB/alpha into a 2-texel gutter. The FBX/engine
    # integration must use these UVs and extend gutters for deeper mip levels.
    width = atlas.shape[1]
    tile = _fiber_tile(atlas.shape[0], root, tip)
    atlas, tile = (np.pad(x, ((0, 0), (2, 2), (0, 0)), mode="edge") for x in (atlas, tile))
    atlas = np.concatenate((atlas, tile), axis=1)
    total = atlas.shape[1]
    mesh["uv"][:, 0] = (mesh["uv"][:, 0]*width + 2)/total
    tip_uv = np.array([[.12, .04], [.88, .04], [.24, .54], [.76, .54], [.5, .99]])
    tip_uv[:, 0] = (tip_uv[:, 0]*32 + width + 6)/total
    attrs = {"p": [], "n": [], "uv": [], "j": [], "w": []}
    dtype = f.dtype if np.iinfo(f.dtype).max >= count + 7*len(append) - 1 else np.int64
    surface = f.astype(dtype, copy=True)
    faces = []
    for i, ((_, a, b, c, face), ribbon, weights_at) in enumerate(append):
        s = count + 7*i
        for key, values in zip(("p", "n", "j", "w"), ribbon):
            attrs[key].extend(values)
            attrs[key].extend(values[:2])
        attrs["uv"].extend(tip_uv)
        attrs["uv"].extend((1-t)*mesh["uv"][a] + t*mesh["uv"][b] for t in weights_at)
        # Split just the tip face. Two vertices duplicate each root across the
        # UV seam, sharing identical position and weights. Both sides then
        # follow LBS exactly; an unsplit edge could separate under a bend.
        surface[face] = (a, s+5, c)
        faces.extend([(s+5, s+6, c), (s+6, b, c),
                      (s+1, s, s+2), (s+1, s+2, s+3), (s+3, s+2, s+4)])
    for key, tail in attrs.items():
        mesh[key] = np.concatenate((mesh[key], np.asarray(tail, dtype=mesh[key].dtype)))
    mesh["f"] = np.concatenate((surface, np.asarray(faces, dtype=dtype)))
    return mesh, atlas
