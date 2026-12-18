#!/usr/bin/env python3
"""Offline body-authoring study on the real donor and grafted bodies.

Reads the complete CD_007 donor, the stock torso-only CD_041 (both from the
dump) and the installed customized adult bodies (CD_041 plus one more, from
the installed mod) strictly read-only. Surfaces are the whole reconstructed
CD (Body + Dress joined by outfit_pack._surface); skeletons, poses and
skinning come from clip_gate; nearest-surface queries are cross-checked
against a Blender BVH when the
bpy interpreter is available. Writes scratch NPZ meshes and body_study.json
only. Never installs or launches the game; poses are offline probes, not
in-engine deformation results.

    python3 tools/body_study.py [--other 092] [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from compression import zstd
import numpy as np

repo = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(repo / 'Z_FemaleGlamour'), str(repo / 'tools')]
import make_female_glamour as g
import check_surface
import clip_gate
import outfit_pack

MOD_ROMFS = Path(os.environ.get('FEFW_MOD_ROMFS',
                                Path.home() / 'Games/fefw-recomp/mods/Z_FemaleGlamour/romfs'))
BPY = Path(os.environ.get('FEFW_BPY_PYTHON',
                          Path.home() / 'Project/.fefw-bpy/bin/python'))
WELD = 1e4            # 0.1 mm position weld grid, matches check_surface
NECK_Y = 1.40
MIN_WEIGHT = 1e-3
CLIP_NAME = 'run'     # generic bank with the deepest joint excursion


def load_bfres(path: Path) -> bytes:
    return zstd.decompress(path.read_bytes())


def surface_cd(raw: bytes) -> dict:
    """Whole reconstructed CD surface (Body+Dress), like the shipped graft."""
    return outfit_pack._surface(raw)


def save_npz(mesh: dict, path: Path):
    np.savez(path, p=mesh['p'], n=mesh['n'], uv=mesh['uv'], f=mesh['f'],
             j=mesh['j'], w=mesh['w'], palette=mesh['palette'])


# ---------------------------------------------------------------------------
# Surface audit: welds, boundary loops, leg coverage, UV seam length.
# ---------------------------------------------------------------------------

def weld(p):
    _, remap = np.unique(np.rint(p * WELD).astype(np.int64), axis=0,
                         return_inverse=True)
    return remap


def weld_positions(p):
    return np.unique(np.rint(p * WELD).astype(np.int64), axis=0) / WELD


def boundary_loops(p, f):
    """Open-edge loops of the welded mesh, as welded-id rings."""
    remap = weld(p)
    edges = defaultdict(list)
    for i, (a, b, c) in enumerate(remap[f]):
        for u, v in ((a, b), (b, c), (c, a)):
            edges[min(u, v), max(u, v)].append(i)
    nxt = defaultdict(list)
    for e, adj in edges.items():
        if len(adj) == 1:
            nxt[e[0]].append(e[1])
            nxt[e[1]].append(e[0])
    seen, loops = set(), []
    for start in nxt:
        if start in seen:
            continue
        loop, cur, prev = [start], start, -1
        seen.add(cur)
        while True:
            cand = [x for x in nxt[cur] if x != prev]
            if not cand or cand[0] == start:
                break
            prev, cur = cur, cand[0]
            loop.append(cur)
            seen.add(cur)
        loops.append(loop)
    return loops
def _open_edges(p, f):
    """Welded open-edge pairs of a mesh."""
    remap = weld(p)
    e = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    e = np.sort(remap[e], axis=1)
    uniq, cnt = np.unique(e, axis=0, return_counts=True)
    return uniq[cnt == 1]


def new_open_edges(p0, f0, p1, f1, tol=5e-4):
    """Refined boundary edges not lying on the original boundary polyline.

    A conforming split subdivides an existing boundary edge — its halves stay
    on the same polyline. Anything beyond ``tol`` of every original segment is
    a genuinely new opening (a crack introduced by reconstruction).
    """
    b0 = _open_edges(p0, f0)
    b1 = _open_edges(p1, f1)
    pos0, pos1 = weld_positions(p0), weld_positions(p1)
    if not len(b1):
        return 0
    if not len(b0):
        return len(b1)
    A, B = pos0[b0[:, 0]], pos0[b0[:, 1]]
    ab = B - A
    denom = np.maximum(np.einsum('ij,ij->i', ab, ab), 1e-30)
    mids = (pos1[b1[:, 0]] + pos1[b1[:, 1]]) / 2.
    worst = np.zeros(len(mids), bool)
    for s in range(0, len(mids), 256):
        q = mids[s:s + 256]
        aq = q[:, None, :] - A[None, :, :]
        t = np.clip(np.einsum('msj,sj->ms', aq, ab) / denom, 0., 1.)
        proj = A[None] + t[:, :, None] * ab[None]
        worst[s:s + 256] = ((q[:, None] - proj) ** 2).sum(2).min(1) > tol * tol
    return int(worst.sum())

def uv_seams(p, uv, f):
    """Position-coincident edge copies carrying different UVs.

    Returns total duplicated-edge length (m), the number of extra copies,
    and the largest UV distance between welded twins.
    """
    remap = weld(p)
    uvp = np.round(uv * 2048).astype(np.int64)
    variants = defaultdict(set)
    for a, b, c in f:
        for u, v in ((a, b), (b, c), (c, a)):
            if remap[u] < remap[v]:
                variants[remap[u], remap[v]].add((tuple(uvp[u]), tuple(uvp[v])))
            else:
                variants[remap[v], remap[u]].add((tuple(uvp[v]), tuple(uvp[u])))
    pos = weld_positions(p)
    seam_len, copies, worst = 0.0, 0, 0.0
    for (a, b), kinds in variants.items():
        if len(kinds) < 2:
            continue
        seam_len += float(np.linalg.norm(pos[a] - pos[b]))
        copies += len(kinds) - 1
        for u, v in kinds:
            for uu, vv in kinds:
                gap = max(np.hypot(*(np.array(u) - np.array(uu))),
                          np.hypot(*(np.array(v) - np.array(vv)))) / 2048.
                worst = max(worst, float(gap))
    return {'seam_len_m': round(seam_len, 5), 'dup_edges': int(copies),
            'worst_uv_gap': round(worst, 5)}


def leg_band(p, f):
    """Per-side Y-interval coverage of the leg band (skirt readiness)."""
    out = {}
    for side, label in ((-1, 'L'), (1, 'R')):
        gap = check_surface.leg_coverage(np.asarray(p, np.float64),
                                         np.asarray(f), side)
        out[label] = 'covered' if gap is None else f'gap {gap[0]:.3f}..{gap[1]:.3f}'
    return out


# ---------------------------------------------------------------------------
# Joints on the real skeleton (clip_gate.Skel) and conforming refinement.
# ---------------------------------------------------------------------------

def descendants(sk, root):
    kids = defaultdict(list)
    for i, par in enumerate(sk.parents):
        if par >= 0:
            kids[par].append(i)
    out, stack = {root}, [root]
    while stack:
        for c in kids[stack.pop()]:
            if c not in out:
                out.add(c)
                stack.append(c)
    return out


def child_dir(sk, bi):
    """Bone direction from children's bind positions (mirror-safe)."""
    kids = [i for i, par in enumerate(sk.parents) if par == bi]
    if not kids:
        return sk.rest[bi][:3, 0]
    pts = np.array([sk.rest[c][:3, 3] for c in kids])
    d = pts.mean(axis=0) - sk.rest[bi][:3, 3]
    n = np.linalg.norm(d)
    return d / n if n > 1e-12 else sk.rest[bi][:3, 0]


def hinge_axis(sk, bi, mode):
    """Flexion hinge in world space plus the bone direction used for sides."""
    rest = sk.rest[bi][:3, :3]
    d = child_dir(sk, bi)
    if mode == 'leg':          # knee/ankle: the bone's local Z column is the hinge
        a = rest[:, 2].copy()
    elif mode == 'palm':       # wrist/fingers: flex toward local-Z (palm) side
        a = np.cross(d, rest[:, 2])
    elif mode == 'raise':      # shoulder: swing the arm forward
        a = np.cross(d, (0., 0., 1.))
    elif mode == 'elevate':    # clavicle: shrug the arm mass upward
        a = np.cross(d, (0., 1., 0.))
    else:
        raise ValueError(mode)
    n = np.linalg.norm(a)
    if n < 1e-9:
        raise ValueError(f'degenerate hinge for {sk.names[bi]} ({mode})')
    return a / n, d


JOINTS = {
    # name -> anchor bone, flexed bone patterns, axis mode, degrees, radius (m)
    'clavicle': dict(anchor='Jnt_{S}_Clavicle', flex=('Jnt_{S}_Clavicle',),
                     mode='elevate', deg=15.0, radius=0.14),
    'shoulder': dict(anchor='Jnt_{S}_Arm1', flex=('Jnt_{S}_Arm1',),
                     mode='raise', deg=40.0, radius=0.14),
    'wrist':    dict(anchor='Jnt_{S}_Hand', flex=('Jnt_{S}_Hand',),
                     mode='palm', deg=40.0, radius=0.07),
    'fingers':  dict(anchor='Jnt_{S}_Hand', radius=0.12, mode='palm', deg=35.0,
                     flex=('Jnt_{S}_Finger{n}1', 'Jnt_{S}_Finger{n}2',
                           'Jnt_{S}_Finger{n}3')),
    'knee':     dict(anchor='Jnt_{S}_Leg2', flex=('Jnt_{S}_Leg2',),
                     mode='leg', deg=60.0, radius=0.14),
    'ankle':    dict(anchor='Jnt_{S}_Foot', flex=('Jnt_{S}_Foot',),
                     mode='leg', deg=25.0, radius=0.12),
}
FINGERS = '12345'


def joint_setup(sk, key, side):
    """Resolve a joint spec to bone indices; None when the rig lacks it."""
    spec = JOINTS[key]
    anchor = sk.idx.get(spec['anchor'].format(S=side))
    if anchor is None:
        return None
    flex = []
    for pat in spec['flex']:
        if '{n}' in pat:
            flex += [sk.idx[pat.format(S=side, n=n)] for n in FINGERS
                     if pat.format(S=side, n=n) in sk.idx]
        elif pat.format(S=side) in sk.idx:
            flex.append(sk.idx[pat.format(S=side)])
    if not flex:
        return None
    pivot = sk.rest[anchor][:3, 3].copy()
    axis, d = hinge_axis(sk, flex[0] if len(flex) == 1 else anchor, spec['mode'])
    bones = set()
    for b in [anchor, *flex]:
        bones |= descendants(sk, b)
    return {'anchor': anchor, 'flex': flex, 'pivot': pivot, 'axis': axis,
            'dir': d, 'bones': bones, 'deg': spec['deg'],
            'radius': spec['radius'], 'mode': spec['mode']}


def joint_vset(p, j, w, sk, setup):
    """Verts weighted to the joint's bone set, inside the study radius."""
    slots = {s for s, bi in enumerate(sk.palette) if bi in setup['bones']}
    weighted = np.zeros(len(p), bool)
    for k in range(j.shape[1]):
        weighted |= np.isin(j[:, k], list(slots)) & (w[:, k] > MIN_WEIGHT)
    near = np.linalg.norm(p - setup['pivot'], axis=1) < setup['radius']
    return weighted & near


def _top4(mix, cap):
    order = np.argsort(-mix, kind='stable')[:cap]
    order = order[mix[order] > 0]
    if not len(order):
        order = np.argsort(-mix, kind='stable')[:1]
    w = mix[order]
    return order, w / w.sum()


def refine(mesh, fsel, lift=0.0):
    """Split selected faces 1:4; bisect border faces 1:2 (1:3 at corners).

    Edges are resolved on the *welded* graph: every vertex-id pair that shares
    a split welded edge gets its own midpoint, so position-coincident UV-seam
    edges subdivide on both sides — no T-junctions under deformation. All
    copies of one welded edge share a single geometric position and skin
    weights (crack-proof under LBS); UVs and normals interpolate per side.
    ``lift`` bows each midpoint along the averaged endpoint normals by the
    circular sagitta ``chord * tan(dihedral/4) / 2``, tapered to zero on hard
    edges (dihedral >= ~100 deg) so sharp creases never spike.
    """
    p, n, uv, f, j, w = (mesh[k] for k in ('p', 'n', 'uv', 'f', 'j', 'w'))
    pal_n = len(mesh['palette'])
    sel = np.asarray(fsel, bool)
    wr = weld(p)
    # welded edge -> distinct vertex-id pairs (one per coincident side)
    gmap = {}
    for tri in f:
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            gk = (wr[a], wr[b])
            gmap.setdefault(gk if gk[0] < gk[1] else (gk[1], gk[0]),
                            set()).add((a, b) if a < b else (b, a))

    split = set()
    for i, tri in enumerate(f):
        if sel[i]:
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                gk = (wr[a], wr[b])
                split.add(gk if gk[0] < gk[1] else (gk[1], gk[0]))

    edge_mid = {}
    new_p, new_n, new_uv, new_j, new_w = [], [], [], [], []

    def common(gk):
        """One position + one weight mix per welded edge (all copies)."""
        pairs = sorted(gmap[gk])
        pos = np.mean([0.5 * (p[a].astype(np.float64) + p[b].astype(np.float64))
                       for a, b in pairs], axis=0)
        mix = np.zeros(pal_n)
        for a, b in pairs:
            np.add.at(mix, j[a], w[a] * 0.5)
            np.add.at(mix, j[b], w[b] * 0.5)
        mix /= len(pairs)
        if lift:
            ga, gb = gk
            mem_a = [v for pair in pairs for v in pair if wr[v] == ga]
            mem_b = [v for pair in pairs for v in pair if wr[v] == gb]
            na = n[mem_a].astype(np.float64).mean(0)
            nb = n[mem_b].astype(np.float64).mean(0)
            na /= max(np.linalg.norm(na), 1e-12)
            nb /= max(np.linalg.norm(nb), 1e-12)
            ang = np.arccos(np.clip(np.dot(na, nb), -1., 1.))
            gate = np.clip((np.radians(100.) - ang) / np.radians(70.), 0., 1.)
            dirn = na + nb
            dn = np.linalg.norm(dirn)
            pa = p[mem_a].mean(0)
            pb = p[mem_b].mean(0)
            chord = float(np.linalg.norm(pb - pa))
            if dn > 1e-9:
                pos = pos + dirn / dn * (chord * np.tan(ang / 4.) * .5
                                         * gate * lift)
        slots, weights = _top4(mix, j.shape[1])
        jj = np.zeros(j.shape[1], np.uint8)
        ww = np.zeros(j.shape[1], np.float32)
        jj[:len(slots)], ww[:len(slots)] = slots, weights
        return pos, jj, ww

    def midpoint(a, b):
        key = (a, b) if a < b else (b, a)
        if key in edge_mid:
            return edge_mid[key]
        gk = (wr[a], wr[b])
        gk = gk if gk[0] < gk[1] else (gk[1], gk[0])
        pos, jj, ww = common(gk)
        mid_n = n[a].astype(np.float64) + n[b].astype(np.float64)
        mid_n /= max(np.linalg.norm(mid_n), 1e-12)
        edge_mid[key] = len(p) + len(new_p)
        new_p.append(pos)
        new_n.append(mid_n)
        new_uv.append(0.5 * (uv[a].astype(np.float64) + uv[b].astype(np.float64)))
        new_j.append(jj)
        new_w.append(ww)
        return edge_mid[key]

    new_f = []
    for i, tri in enumerate(f):
        a, b, c = (int(x) for x in tri)
        edges = ((a, b), (b, c), (c, a))
        if sel[i]:
            ab, bc, ca = (midpoint(*e) for e in edges)
            new_f += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
            continue
        ids = []
        for e in edges:
            gk = (wr[e[0]], wr[e[1]])
            gk = gk if gk[0] < gk[1] else (gk[1], gk[0])
            ids.append(midpoint(*e) if gk in split else None)
        hit = [k for k, m in enumerate(ids) if m is not None]
        if not hit:
            new_f.append((a, b, c))
        elif len(hit) == 1:
            k = hit[0]
            apex, u, v = tri[(k + 2) % 3], tri[k], tri[(k + 1) % 3]
            new_f += [(u, ids[k], apex), (ids[k], v, apex)]
        elif hit == [0, 1]:
            m_ab, m_bc = ids[0], ids[1]
            new_f += [(a, m_ab, c), (m_ab, m_bc, c), (m_ab, b, m_bc)]
        elif hit == [1, 2]:
            m_bc, m_ca = ids[1], ids[2]
            new_f += [(a, b, m_bc), (a, m_bc, m_ca), (m_bc, c, m_ca)]
        else:
            m_ab, m_ca = ids[0], ids[2]
            new_f += [(a, m_ab, m_ca), (m_ab, b, c), (m_ca, m_ab, c)]
    out = dict(mesh)
    if new_p:
        out['p'] = np.vstack((p, np.asarray(new_p)))
        out['n'] = np.vstack((n, np.asarray(new_n)))
        out['uv'] = np.vstack((uv, np.asarray(new_uv)))
        out['j'] = np.vstack((j, np.asarray(new_j)))
        out['w'] = np.vstack((w, np.asarray(new_w)))
    out['f'] = np.asarray(new_f, np.int64)
    return out


def rot(axis, rad):
    a = np.asarray(axis, np.float64)
    a /= np.linalg.norm(a)
    x, y, z = a
    c, s, t = np.cos(rad), np.sin(rad), 1 - np.cos(rad)
    return np.array([[t*x*x + c, t*x*y - s*z, t*x*z + s*y],
                     [t*x*y + s*z, t*y*y + c, t*y*z - s*x],
                     [t*x*z - s*y, t*y*z + s*x, t*z*z + c]])


def probe_K(sk, setup):
    """Single-axis flexion probe: palette-ordered skin matrices G @ B^-1."""
    locals_ = np.array(sk.locals, copy=True)
    for b in setup['flex']:
        axl = sk.rest[b][:3, :3].T @ setup['axis']
        R = np.eye(4)
        R[:3, :3] = rot(axl, np.radians(setup['deg']))
        locals_[b] = locals_[b] @ R
    pose = sk._globals(locals_)
    return skin_matrices(sk, pose)


def clip_K(sk, clip, frame):
    """Skin matrices for one sampled frame of a real animation clip."""
    pose = clip_gate.sample(sk, clip, frame)['pose']
    return skin_matrices(sk, pose)


def skin_matrices(sk, pose):
    return np.stack([pose[bi] @ sk.invbind[sk.names[bi]]
                     for bi in sk.palette])


def nearest_pair(a, b):
    """Closest distance between two point sets (vertex accuracy)."""
    if not len(a) or not len(b):
        return np.nan
    best = np.inf
    for s in range(0, len(a), 512):
        pa = a[s:s + 512]
        d2 = ((pa[:, None] - b[None]) ** 2).sum(axis=2)
        best = min(best, float(np.sqrt(d2.min())))
    return best


def radial(pts, piv, axis):
    rel = pts - piv
    return np.linalg.norm(rel - np.outer(rel @ axis, axis), axis=1)


def bend_metrics(mesh, posed, setup, vset):
    """Contour + strain numbers for one posed surface inside the joint region."""
    piv, axis, d = setup['pivot'], setup['axis'], setup['dir']
    motion = np.cross(axis, d)
    motion /= np.linalg.norm(motion)
    rel = posed - piv
    side = rel @ motion
    along = rel @ d
    inner = vset & (side > 0)
    rad = radial(posed, piv, axis)
    wall_a = np.flatnonzero(inner & (along < -0.5 * setup['radius']))
    wall_b = np.flatnonzero(inner & (along > 0.5 * setup['radius']))
    approach = nearest_pair(posed[wall_a], posed[wall_b])
    e = np.concatenate((mesh['f'][:, [0, 1]], mesh['f'][:, [1, 2]],
                        mesh['f'][:, [2, 0]]))
    edges = np.unique(np.sort(e, axis=1), axis=0)
    keep = np.any(vset[edges], axis=1)
    edges = edges[keep]
    l0 = np.linalg.norm(mesh['p'][edges[:, 0]] - mesh['p'][edges[:, 1]], axis=1)
    l1 = np.linalg.norm(posed[edges[:, 0]] - posed[edges[:, 1]], axis=1)
    live = l0 > 1e-9
    strain = np.abs(l1[live] / l0[live] - 1.)
    return {'strain_max': float(strain.max()),
            'strain_p95': float(np.quantile(strain, .95)),
            'pinch_m': float(rad[inner].min()) if inner.any() else None,
            'profile': np.quantile(rad[vset],
                                   (0.05, 0.25, 0.5, 0.75, 0.95)).tolist(),
            'fold_approach_m': approach,
            'edges': int(live.sum()), 'verts': int(vset.sum())}


# ---------------------------------------------------------------------------
# Cross-body surface fit: KNN verts -> incident tris -> point-triangle distance.
# (Self-contained; contact_probe's internals churn between revisions.)
# ---------------------------------------------------------------------------

def _pt_tri(P, A, B, C):
    """Vectorized closest point on triangles (Ericson 5.1.5) -> (dist, cp)."""
    ab, ac, ap = B - A, C - A, P - A
    d1 = np.einsum('ij,ij->i', ab, ap)
    d2 = np.einsum('ij,ij->i', ac, ap)
    bp = P - B
    d3 = np.einsum('ij,ij->i', ab, bp)
    d4 = np.einsum('ij,ij->i', ac, bp)
    cq = P - C
    d5 = np.einsum('ij,ij->i', ab, cq)
    d6 = np.einsum('ij,ij->i', ac, cq)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    out = np.empty_like(P)
    done = np.zeros(len(P), bool)
    m = (d1 <= 0) & (d2 <= 0)
    out[m] = A[m]
    done |= m
    m = ~done & (d3 >= 0) & (d4 <= d3)
    out[m] = B[m]
    done |= m
    m = ~done & (d6 >= 0) & (d5 <= d6)
    out[m] = C[m]
    done |= m
    m = ~done & (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    if m.any():
        t = np.divide(d1, d1 - d3, out=np.zeros_like(d1), where=d1 != d3)
        out[m] = A[m] + (ab * t[:, None])[m]
        done |= m
    m = ~done & (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    if m.any():
        t = np.divide(d2, d2 - d6, out=np.zeros_like(d2), where=d2 != d6)
        out[m] = A[m] + (ac * t[:, None])[m]
        done |= m
    m = ~done & (va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0)
    if m.any():
        t = np.divide(d4 - d3, d4 - d3 + d5 - d6, out=np.zeros_like(d1),
                      where=(d4 - d3 + d5 - d6) != 0)
        out[m] = B[m] + ((C - B) * t[:, None])[m]
        done |= m
    m = ~done
    if m.any():
        inv = np.divide(1., va + vb + vc, out=np.zeros_like(va),
                        where=(va + vb + vc) != 0)
        out[m] = A[m] + (ab * (vb * inv)[:, None] + ac * (vc * inv)[:, None])[m]
    return np.linalg.norm(P - out, axis=1), out


def nearest_surface(Q, P, F, k=24):
    """Closest triangle per query point: dist, closest point, tri row."""
    cnt = np.bincount(F.ravel(), minlength=len(P))
    off = np.zeros(len(P) + 1, np.int64)
    np.cumsum(cnt, out=off[1:])
    order = np.argsort(F.ravel(), kind='stable')
    csr = (np.arange(F.size) // 3)[order]
    h2 = np.einsum('ij,ij->i', P, P)
    if len(P) < 2 or not len(F):
        return (np.full(len(Q), np.inf), np.full((len(Q), 3), np.nan),
                np.zeros(len(Q), np.int64))
    k = min(k, len(P) - 1)
    d_out = np.empty(len(Q))
    cp_out = np.empty((len(Q), 3))
    tri_out = np.empty(len(Q), np.int64)
    for s in range(0, len(Q), 1024):
        qb = Q[s:s + 1024]
        d2 = np.einsum('ij,ij->i', qb, qb)[:, None] + h2[None] - 2 * qb @ P.T
        knn = np.argpartition(d2, k, axis=1)[:, :k]
        pv = knn.ravel()
        pc = off[pv + 1] - off[pv]
        seg = np.zeros(len(pv) + 1, np.int64)
        np.cumsum(pc, out=seg[1:])
        sel = np.repeat(off[pv], pc) + (np.arange(seg[-1])
                                        - np.repeat(seg[:-1], pc))
        trows = csr[sel]
        rows = np.repeat(np.arange(len(pv)) // k, pc)
        d, cp = _pt_tri(qb[rows], P[F[trows][:, 0]], P[F[trows][:, 1]],
                        P[F[trows][:, 2]])
        bounds = np.zeros(len(qb) + 1, np.int64)
        np.cumsum(pc.reshape(len(qb), k).sum(1), out=bounds[1:])
        for i, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
            j = lo + np.argmin(d[lo:hi])
            d_out[s + i], cp_out[s + i], tri_out[s + i] = d[j], cp[j], trows[j]
    return d_out, cp_out, tri_out


def chamfer(src_p, dst_p, dst_f):
    """Per-vertex nearest-surface distances, metres."""
    d, _, _ = nearest_surface(np.asarray(src_p, np.float64),
                              np.asarray(dst_p, np.float64),
                              np.asarray(dst_f))
    return d



def refit(src, dst):
    """Project each source vertex onto the destination surface.

    Returns fitted positions, residual distances and the cosine between each
    source normal and the barycentric destination normal at the hit point.
    """
    p = np.asarray(dst['p'], np.float64)
    f = np.asarray(dst['f'])
    d, cp, tri = nearest_surface(np.asarray(src['p'], np.float64), p, f)
    verts = f[tri]
    abc = p[verts]                                   # (N,3,3)
    ab = abc[:, 1] - abc[:, 0]
    ac = abc[:, 2] - abc[:, 0]
    aq = cp - abc[:, 0]
    m00 = np.einsum('ij,ij->i', ab, ab)
    m01 = np.einsum('ij,ij->i', ab, ac)
    m11 = np.einsum('ij,ij->i', ac, ac)
    r0 = np.einsum('ij,ij->i', aq, ab)
    r1 = np.einsum('ij,ij->i', aq, ac)
    det = m00 * m11 - m01 * m01
    det = np.where(det == 0, 1., det)
    s = (r0 * m11 - r1 * m01) / det
    t = (r1 * m00 - r0 * m01) / det
    bary = np.clip(np.stack((1 - s - t, s, t), axis=1), 0., 1.)
    nrm = np.einsum('ij,ijk->ik', bary, dst['n'][verts].astype(np.float64))
    nn = np.linalg.norm(nrm, axis=1)
    ok = nn > 1e-12
    dots = np.full(len(cp), np.nan)
    dots[ok] = np.einsum('ij,ij->i', nrm[ok] / nn[ok, None],
                         src['n'][ok].astype(np.float64))
    return cp, d, dots


def _stats_mm(d):
    return {'mean_mm': round(1e3 * float(d.mean()), 2),
            'p95_mm': round(1e3 * float(np.quantile(d, .95)), 2),
            'max_mm': round(1e3 * float(d.max()), 2)}


def bvh_crosscheck(src_p, dst, count=200):
    """Cross-validate the NumPy query against Blender's BVHTree, if present."""
    if not BPY.is_file():
        return {'skipped': 'no bpy interpreter'}
    work = Path(tempfile.mkdtemp(prefix='body-study-bvh-'))
    q = np.asarray(src_p, np.float64)
    if len(q) > count:
        q = q[np.linspace(0, len(q) - 1, count).astype(np.int64)]
    np.savez(work / 'in.npz', q=q, p=dst['p'], f=dst['f'])
    script = work / 'bvh.py'
    script.write_text(
        "import sys, numpy as np, bpy  # bpy import exposes mathutils\n"
        "from mathutils.bvhtree import BVHTree\n"
        "d = np.load(sys.argv[1])\n"
        "tree = BVHTree.FromPolygons(d['p'].tolist(), d['f'].tolist(),"
        " all_triangles=True)\n"
        "out = [tree.find_nearest(q) for q in d['q']]\n"
        "np.savez(sys.argv[2], d=np.array([np.linalg.norm(np.asarray(h[0]) - q)"
        " for h, q in zip(out, d['q'])]),\n"
        "       cp=np.array([h[0] for h in out]))\n")
    # BPY is a plain Python with bpy as a module (no blender CLI flags).
    subprocess.run([str(BPY), str(script),
                    str(work / 'in.npz'), str(work / 'out.npz')],
                   check=True, capture_output=True)
    ref = np.load(work / 'out.npz')
    p = np.asarray(dst['p'], np.float64)
    f = np.asarray(dst['f'])
    ours, cp, _ = nearest_surface(q, p, f)
    diff = np.abs(ours - ref['d'])
    return {'queries': len(q),
            'max_dist_diff_mm': round(1e3 * float(diff.max()), 4),
            'mean_dist_diff_mm': round(1e3 * float(diff.mean()), 4),
            'max_cp_diff_mm': round(1e3 * float(
                np.linalg.norm(cp - ref['cp'], axis=1).max()), 4)}


# ---------------------------------------------------------------------------
# The study.
# ---------------------------------------------------------------------------

def audit_model(tag, raw, mesh, report, gate):
    loops = boundary_loops(mesh['p'], mesh['f'])
    pos = weld_positions(mesh['p'])
    loop_rows = []
    for L in loops:
        ring = pos[L]
        loop_rows.append({'verts': len(L),
                          'y': [round(float(ring[:, 1].min()), 3),
                                round(float(ring[:, 1].max()), 3)],
                          'neck': bool(ring[:, 1].min() > NECK_Y)})
    errors = {}
    if gate:  # full per-LOD gate only on reconstructed bodies (costly on big files)
        for level, errs in check_surface.check_model(raw, g):
            if errs:
                errors[str(level)] = errs[:6]
    report['models'][tag] = {
        'verts': len(mesh['p']), 'tris': len(mesh['f']),
        'welded_verts': int(len(np.unique(weld(mesh['p'])))),
        'y_min': round(float(mesh['p'][:, 1].min()), 4),
        'y_max': round(float(mesh['p'][:, 1].max()), 4),
        'boundary_loops': loop_rows,
        'open_loops_below_neck': sum(1 for r in loop_rows if not r['neck']),
        'leg_band': leg_band(mesh['p'], mesh['f']),
        'uv': uv_seams(mesh['p'], mesh['uv'], mesh['f']),
        'surface_errors': errors if gate else 'skipped'}


def joint_study(tag, mesh, sk, clip, report):
    out = {}
    for key in JOINTS:
        for side in 'LR':
            setup = joint_setup(sk, key, side)
            if setup is None:
                continue
            vset = joint_vset(mesh['p'], mesh['j'], mesh['w'], sk, setup)
            fsel = vset[mesh['f']].sum(axis=1) >= 2
            if vset.sum() < 12 or fsel.sum() < 4:
                continue
            flat = refine(mesh, fsel, lift=0.0)
            curv = refine(mesh, fsel, lift=1.0)
            vm_f = joint_vset(flat['p'], flat['j'], flat['w'], sk, setup)
            vm_c = joint_vset(curv['p'], curv['j'], curv['w'], sk, setup)
            # UV continuity in the reconstructed region only.
            rmask = vset[mesh['f']].any(axis=1)
            uv0 = uv_seams(mesh['p'], mesh['uv'], mesh['f'][rmask])
            uv_f = uv_seams(flat['p'], flat['uv'], flat['f'][vm_f[flat['f']].any(axis=1)])
            uv_c = uv_seams(curv['p'], curv['uv'], curv['f'][vm_c[curv['f']].any(axis=1)])
            # New openings: refined boundary edges not on the original polyline
            # (a crack), vs. expected splits of existing boundary edges.
            open_new = new_open_edges(mesh['p'], mesh['f'], flat['p'], flat['f'])
            # Rest deviation of the curved midpoints vs the original surface.
            added = curv['p'][len(mesh['p']):]
            dev = float(np.max(chamfer(added, mesh['p'], mesh['f']))) \
                if len(added) else 0.0
            K = probe_K(sk, setup)
            row = {}
            base = None
            for label, m, vm in (('baseline', mesh, vset),
                                 ('refined_flat', flat, vm_f),
                                 ('refined_curved', curv, vm_c)):
                posed = clip_gate.skin(m['p'], m['j'], m['w'], K)
                bm = bend_metrics(m, posed, setup, vm)
                if base is not None:
                    if bm['pinch_m'] is not None and base['pinch_m'] is not None:
                        bm['pinch_delta_mm'] = _mm(bm['pinch_m']
                                                 - base['pinch_m'])
                    bm['strain_max_delta'] = bm['strain_max'] - base['strain_max']
                    bm['profile_rms_mm'] = _mm(float(np.sqrt(np.mean(
                        (np.asarray(bm['profile'])
                         - np.asarray(base['profile'])) ** 2))))
                else:
                    base = bm
                row[label] = bm
            # Real-clip contour: sample frames, worst excursion vs bind.
            if clip is not None:
                frames = sorted({int(round(f)) for f in
                                 np.linspace(0, clip.frames - 1, 4)})
                clip_rows = []
                for fr in frames:
                    Kc = clip_K(sk, clip, fr)
                    for label, m, vm in (('baseline', mesh, vset),
                                         ('refined_curved', curv, vm_c)):
                        posed = clip_gate.skin(m['p'], m['j'], m['w'], Kc)
                        bm = bend_metrics(m, posed, setup, vm)
                        clip_rows.append({'frame': fr, 'mesh': label,
                                          'pinch_m': bm['pinch_m'],
                                          'strain_p95': bm['strain_p95'],
                                          'strain_max': bm['strain_max']})
                row['clip'] = {'name': CLIP_NAME, 'samples': clip_rows}
            row['region'] = {'verts': int(vset.sum()), 'faces': int(fsel.sum()),
                             'refined_verts': int(len(flat['p'])),
                             'pivot': [round(float(x), 4) for x in setup['pivot']],
                             'axis': [round(float(x), 4) for x in setup['axis']],
                             'deg': setup['deg'], 'mode': setup['mode']}
            row['uv'] = {'before': uv0, 'flat': uv_f, 'curved': uv_c,
                         'seam_len_growth_m': round(
                             uv_f['seam_len_m'] - uv0['seam_len_m'], 6)}
            row['open_edges_new'] = open_new
            row['rest_dev_um'] = round(1e6 * dev, 1)
            out[f'{key}_{side}'] = row
    report['joints'][tag] = out


def _mm(x):
    return round(1e3 * float(x), 3) if np.isfinite(x) else None



DIM_BANDS = {'ankle': .06, 'knee': .27, 'hip': .52, 'waist': .60,
             'bust': .74, 'shoulder': .88}


def body_dims(p):
    """Adult dimension parameters: per height band, centre and half-extents.

    Heights are normalized to each body's own y-range, so the same bands land
    on the same anatomy across differently proportioned adults.
    """
    pos = weld_positions(p)
    y = pos[:, 1]
    h = (y - y.min()) / max(y.max() - y.min(), 1e-9)
    rows = {}
    for name, frac in DIM_BANDS.items():
        m = np.abs(h - frac) < .03
        if m.sum() < 8:
            continue
        q = pos[m]
        cx, cz = np.median(q[:, 0]), np.median(q[:, 2])
        rows[name] = {'cy': float(np.median(q[:, 1])),
                      'cx': float(cx), 'cz': float(cz),
                      'rx': float(np.quantile(np.abs(q[:, 0] - cx), .9)),
                      'rz': float(np.quantile(np.abs(q[:, 2] - cz), .9))}
    return rows


def dim_fit(src_p, dst_p):
    """Continuous fit parameters mapping one adult's frame onto another's.

    Returns a least-squares y gain/offset plus per-band x/z scale ratios and
    centres — a parameter vector that ``apply_dim_fit`` interpolates along the
    body, not just a distance statistic.
    """
    s, d = body_dims(src_p), body_dims(dst_p)
    names = [b for b in DIM_BANDS if b in s and b in d]
    ys = np.array([s[b]['cy'] for b in names])
    yd = np.array([d[b]['cy'] for b in names])
    gain, off = (np.polyfit(ys, yd, 1) if len(names) > 1 else (1., 0.))
    bands = [{'name': b, 'y': s[b]['cy'],
              'sx': d[b]['rx'] / s[b]['rx'], 'sz': d[b]['rz'] / s[b]['rz'],
              'cx_s': s[b]['cx'], 'cz_s': s[b]['cz'],
              'cx_d': d[b]['cx'], 'cz_d': d[b]['cz']} for b in names]
    return {'bands': bands,
            'y_gain': round(float(gain), 4), 'y_off': round(float(off), 4)}


def apply_dim_fit(params, pts):
    """Warp src-frame points into the dst frame along interpolated bands."""
    pts = np.asarray(pts, np.float64)
    bands = params['bands']
    out = pts.copy()
    if not bands:
        return out
    by = np.array([b['y'] for b in bands])
    out[:, 1] = pts[:, 1] * params['y_gain'] + params['y_off']
    for ax, sk, cs, cd in ((0, 'sx', 'cx_s', 'cx_d'),
                           (2, 'sz', 'cz_s', 'cz_d')):
        s = np.interp(pts[:, 1], by, [b[sk] for b in bands])
        a = np.interp(pts[:, 1], by, [b[cs] for b in bands])
        b_ = np.interp(pts[:, 1], by, [b[cd] for b in bands])
        out[:, ax] = b_ + (pts[:, ax] - a) * s
    return out

def fit_study(donor, bodies, report):
    rows = {}
    for tag, mesh in bodies.items():
        lo = mesh['p'][:, 1].min()
        ov = donor['p'][:, 1] >= lo - 1e-4
        if ov.sum() < 100:
            continue
        # Donor verts inside the target's spatial extent: the region where a
        # comparison is meaningful. Outside it the donor simply has parts the
        # target lacks (hands below sleeves, feet below shoes).
        box = np.all(np.abs(donor['p'] - (mesh['p'].min(0) + mesh['p'].max(0)) / 2)
                     <= (mesh['p'].max(0) - mesh['p'].min(0)) / 2 + 0.02, axis=1)
        in_ext = ov & box
        d_fwd = chamfer(donor['p'][ov], mesh['p'], mesh['f'])
        d_rev = chamfer(mesh['p'], donor['p'], donor['f'])
        params = dim_fit(donor['p'], mesh['p'])
        warped = apply_dim_fit(params, donor['p'][ov])
        d_fit = chamfer(warped, mesh['p'], mesh['f'])
        cp, dist, dots = refit({'p': donor['p'][ov], 'n': donor['n'][ov]}, mesh)
        row = {'overlap_verts': int(ov.sum()), 'extent_verts': int(in_ext.sum()),
               'from_y': round(float(lo), 4),
               'donor->target': _stats_mm(d_fwd),
               'donor->target@extent': _stats_mm(d_fwd[np.isin(
                   np.flatnonzero(ov), np.flatnonzero(in_ext))]),
               'target->donor': _stats_mm(d_rev),
               'donor->target@dim_fit': _stats_mm(d_fit),
               'dim_fit': params,
               'refit_resid_p95_mm': _mm(np.quantile(dist, .95)),
               'refit_resid_max_mm': _mm(dist.max()),
               'normal_cos_mean': round(float(np.nanmean(dots)), 4)}
        rows[f'donor->{tag}'] = row
    report['fit'] = rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--other', default='092',
                    help='second adult code in the installed mod')
    ap.add_argument('--out', help='scratch dir (default: fresh mkdtemp)')
    args = ap.parse_args()
    scratch = Path(args.out) if args.out else Path(
        tempfile.mkdtemp(prefix='body-study-'))
    scratch.mkdir(parents=True, exist_ok=True)

    report = {'scratch': str(scratch), 'models': {}, 'joints': {},
              'fit': {}, 'npz': []}
    sources = {
        'CD_007_donor': g.BASE_ROMFS / 'Character/CD/007/CD_007.bfres.zst',
        'CD_041_stock': g.BASE_ROMFS / 'Character/CD/041/CD_041.bfres.zst',
        'CD_041_mod': MOD_ROMFS / 'Character/CD/041/CD_041.bfres.zst',
        f'CD_{args.other}_mod':
            MOD_ROMFS / f'Character/CD/{args.other}/CD_{args.other}.bfres.zst',
    }
    clip = None
    clip_path = clip_gate.ANIM_ROOT / clip_gate.CLIPS[CLIP_NAME]
    if clip_path.is_file():
        clip = clip_gate.load_clip(clip_path)
    else:
        print('!! clip missing:', clip_path)

    meshes, skels = {}, {}
    for tag, path in sources.items():
        if not path.exists():
            print(f'!! missing {tag}: {path}')
            continue
        raw = load_bfres(path)
        meshes[tag] = surface_cd(raw)
        skels[tag] = clip_gate.skeleton(raw)
        save_npz(meshes[tag], scratch / f'{tag}_surface.npz')
        report['npz'].append(f'{tag}_surface.npz')
        audit_model(tag, raw, meshes[tag], report, gate=tag.endswith('_mod'))
        m = report['models'][tag]
        print(f'== {tag}: {m["verts"]} verts, {len(m["boundary_loops"])} loops, '
              f'y>={m["y_min"]}, legs {m["leg_band"]}, '
              f'surf_errors={m["surface_errors"] if isinstance(m["surface_errors"], str) else list(m["surface_errors"])}')

    for tag, mesh in meshes.items():
        joint_study(tag, mesh, skels[tag], clip, report)

    fit_bodies = {t: m for t, m in meshes.items()
                  if t not in ('CD_007_donor', 'CD_041_stock')}
    if 'CD_007_donor' in meshes:
        fit_study(meshes['CD_007_donor'], fit_bodies, report)
        for tag, mesh in fit_bodies.items():
            lo = mesh['p'][:, 1].min()
            ov = meshes['CD_007_donor']['p'][:, 1] >= lo - 1e-4
            report['fit'][f'bvh_crosscheck_{tag}'] = bvh_crosscheck(
                meshes['CD_007_donor']['p'][ov], mesh)
    if 'CD_041_mod' in meshes and f'CD_{args.other}_mod' in meshes:
        a, b = meshes['CD_041_mod'], meshes[f'CD_{args.other}_mod']
        d1 = chamfer(a['p'], b['p'], b['f'])
        d2 = chamfer(b['p'], a['p'], a['f'])
        params = dim_fit(a['p'], b['p'])
        w1 = chamfer(apply_dim_fit(params, a['p']), b['p'], b['f'])
        report['fit'][f'CD_041<->CD_{args.other}'] = {
            'mean_mm': _mm((d1.mean() + d2.mean()) / 2),
            'p95_mm': _mm(max(np.quantile(d1, .95), np.quantile(d2, .95))),
            'mean_mm@dim_fit': _mm(w1.mean()),
            'p95_mm@dim_fit': _mm(np.quantile(w1, .95)),
            'dim_fit': params}
    if 'CD_041_mod' in meshes and 'CD_041_stock' in meshes:
        stock = meshes['CD_041_stock']
        ov = meshes['CD_041_mod']['p'][:, 1] >= stock['p'][:, 1].min() - 1e-4
        d = chamfer(meshes['CD_041_mod']['p'][ov], stock['p'], stock['f'])
        report['fit']['CD_041_mod->stock_skin'] = {
            'overlap_verts': int(ov.sum()), **_stats_mm(d)}

    report['capabilities'] = [
        'whole-CD surface NPZ export via outfit_pack._surface (Body+Dress join)',
        'boundary-loop + leg-band coverage audit on the reconstructed surface',
        'UV seam length/dup-edge accounting before and after refinement',
        'conforming joint refinement propagated through welded edges:',
        ' coincident sides share position/weights, keep per-side UV/normals',
        'new_open_edges crack audit + hard-edge-gated sagitta lift',
        'dimension fit: per-band scale/offset params (dim_fit) usable by',
        ' apply_dim_fit for continuous cross-body warps',
        'single-axis flexion probes and real game-clip poses via clip_gate FK/LBS',
        'bend contour metrics: edge strain, hinge-axis pinch radius, fold approach',
        'cross-body chamfer + refit residual via vectorized KNN+tri query',
        'NumPy surface queries cross-checked against Blender BVHTree when present',
    ]
    report['gaps'] = [
        'linear blend skinning only: pinch/candy-wrapper is measured, not solved',
        'LOD0 studied; regenerated LOD1-4 and bounds repacking are out of scope',
        'grafted bodies carry no leg skin below the hem; leg joints measured on the donor',
        'clip poses are generic banks, not per-character authored animation',
        'stock CD_041 legs/feet absent by design; only the donor supplies them',
    ]
    out = scratch / 'body_study.json'
    out.write_text(json.dumps(report, indent=1, sort_keys=True))
    print('report:', out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
