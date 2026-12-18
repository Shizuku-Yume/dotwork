"""Preserve a model's own prosthesis while the wardrobe rebuilds the rest.

The pattern cutter grafts the complete CD_007 donor body, whose right arm
would double the canon prosthesis.  Original ``__Mat_Prop`` draws keep
geometry, rig and material byte-identical; the donor's flesh arm is closed
with the same shoulder cap CD_022 already uses; and a reduced copy of the
prop joins the shared shadow silhouette so it still casts a whole shadow.
"""
from __future__ import annotations

import numpy as np

import pattern_cut

PROP_SUFFIX = '__Mat_Prop'
# Bones the donor never had (e.g. Jnt_R_CapeBack0) follow the arm root.
ARM_ROOT = 'Jnt_R_Arm1'


def props(shapes):
    """Draw calls the wardrobe must leave untouched."""
    return [s for s in shapes if s['name'].endswith(PROP_SUFFIX)]


def replaces_right_arm(prop):
    """The canon prosthesis stands in for the missing right arm."""
    return 'EvilArm' in prop['name']


def amputate(levels):
    """Close the donor's right shoulder exactly like the original CD_022."""
    return [pattern_cut.single_shoulder(level) for level in levels]


def slots_used(g, buf, prop):
    """Skeleton matrix slots the live prop still references."""
    used = set()
    for li in range(len(prop['lods'])):
        *_, f, ib, w = g.read_lod_geom(buf, prop, li)
        live = f[f.any(1)]
        vv = np.unique(live)
        for slot, weight in zip(ib[vv].ravel(), w[vv].ravel()):
            if weight > 0:
                used.add(int(slot))
    return used


def _fits(capacity, faces):
    return (faces.size <= capacity['idx_cnt']
            and len(np.unique(faces)) <= capacity['end_v'] - capacity['first_v'])


def _graft(g, buf, silhouette, faces, prop, capacity, translate, root):
    """Append the finest prop LOD still fitting the shadow's allocation.

    The prop's skin indices address the target skeleton's matrix table,
    while the shadow pack translates donor slots.  Map each prop slot back
    through the shared bone name; bones absent from the donor inherit the
    vertex's dominant mapped lane, which keeps them glued to the arm.
    """
    p, n, uv, _, ib, w, t, sign = silhouette
    base = len(p)
    vb = prop['vb']
    for li, ld in enumerate(prop['lods']):
        pp, pn, puv, pf, pib, pw = g.read_lod_geom(buf, prop, li)
        live = pf[pf.any(1)]
        if not len(live):
            continue
        joined = np.vstack((faces, live.astype(faces.dtype, copy=False) + base))
        if not _fits(capacity, joined):
            continue
        v = np.unique(live)
        src = translate[pib[v]]
        missing = src < 0
        if missing.any():
            lane = np.where(src >= 0, pw[v], -1.).argmax(1)
            dominant = src[np.arange(len(v)), lane]
            dominant[dominant < 0] = root
            src = np.where(missing, dominant[:, None], src)
        if '_t0' in vb['attrs']:
            start = vb['file_off'] + ld['first_v'] * vb['stride']
            raw_t = np.ndarray(len(pp), '<u4', buf,
                               start + vb['attrs']['_t0'][1], strides=(vb['stride'],))
            pt, ps = g.unpack_snorm10(raw_t)
        else:
            pt = np.zeros((len(pp), 3), 'f')
            ps = np.zeros(len(pp), 'u4')
        silhouette = (np.vstack((p, pp[v])), np.vstack((n, pn[v])),
                      np.vstack((uv, puv[v])), silhouette[3],
                      np.vstack((ib, src.astype(ib.dtype))),
                      np.vstack((w, pw[v])), np.vstack((t, pt[v])),
                      np.concatenate((sign, ps[v])))
        return silhouette, joined, True
    return silhouette, faces, False


def shadow_level(g, buf, levels, props, capacity, src_by_name, bones, palette, tailor):
    """Best donor silhouette plus the finest fitting LOD of every prop.

    Donor levels are tried finest first; each prop then takes the finest of
    its own LODs that still fits the remaining allocation.  When no donor
    level can host every prop the plain silhouette is returned, so the
    shadow stays valid even if the prosthesis cannot ride along.
    """
    root = src_by_name.get(ARM_ROOT, -1)
    translate = np.full(256, -1, 'i')
    for slot in range(min(len(palette), 256)):
        bone = palette[slot]
        if bone < len(bones):
            translate[slot] = src_by_name.get(bones[bone], -1)
    first = None
    for level in levels:
        if not _fits(capacity, level[3]):
            continue
        silhouette = (level[0].copy(), *level[1:])
        tailor(silhouette[0])
        if first is None:
            first = silhouette, silhouette[3]
        if root < 0:
            break
        faces = silhouette[3]
        for prop in props:
            silhouette, faces, ok = _graft(g, buf, silhouette, faces, prop,
                                           capacity, translate, root)
            if not ok:
                break
        else:
            return silhouette, faces
    if first is None:
        raise ValueError('no level fits the shadow allocation')
    return first
