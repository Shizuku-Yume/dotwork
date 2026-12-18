"""Offline fitting gate, not engine physics. python3 tools/drape_probe.py 041 [root] [baseline]

Loads one packed accessory and its host body, poses the skinned mesh through a
weighted +/-25 degree stride, and relaxes the LOD0 pinned panel mid-surface.
Returns a JSON-safe report: 'ok' is False when 'failures' is non-empty, and
'review' always carries the items a human should look at. With baseline_root
(a second installed romfs holding the same garment) each LOD's stride strain
is compared in both directions against the baseline build.
"""
from pathlib import Path
import json
import re
import sys

import numpy as np

from ac_mesh import g, mesh

LODS = 5
STRIDE_DEG = 25.            # leg swing applied to each side, both directions
DIRECTIONS = ('forward', 'back')
MOTION_MIN = 1e-5           # metres; below this a vertex counts as unmoved
SEAM_GAP_LIMIT_MM = .1      # coincident vertices may not separate further
PIN_BAND_UV = .006          # chart-v band marking the sewn top edge
PANEL_LAYERS = 2            # generated panels are outer skin + lining
PANEL_TWIN_MM = 20.         # outer/lining vertex pairs sit within this offset
# A strain change is worth a review only when it clears both floors, so tiny
# absolute wobble on a near-rigid LOD stays quiet.
STRAIN_REVIEW_REL = .25     # relative growth vs baseline
STRAIN_REVIEW_ABS_PCT = .5  # percentage points vs baseline
LIMITS = {'stride_deg': STRIDE_DEG, 'directions': DIRECTIONS, 'lods': LODS,
          'seam_gap_mm': SEAM_GAP_LIMIT_MM, 'motion_min_m': MOTION_MIN,
          'panel_uv_band': PIN_BAND_UV,
          'strain_review_rel': STRAIN_REVIEW_REL,
          'strain_review_abs_pct': STRAIN_REVIEW_ABS_PCT}


def _f(x):
    """JSON-safe scalar: None when the value is not finite."""
    x = float(x)
    return x if np.isfinite(x) else None


def _pct(x):
    return _f(100 * x)


def edges(f):
    pairs = np.stack((f.ravel(), f[:,[1,2,0]].ravel()), axis=1)
    return np.unique(np.sort(pairs, axis=1), axis=0).T


def relax(p, f, pins, steps=90):
    """Small-panel projective dynamics with rest-curvature and pinned seams."""
    a,b = edges(f)
    rest = np.linalg.norm(p[a]-p[b], axis=1)
    if np.any(rest == 0):
        raise ValueError('Zero-length edge in cloth panel')
    free = ~pins
    # Solve for displacements, eliminating pinned DOFs. Graph Laplacian
    # penalises changes of curvature, not rigid translation of the fabric.
    lap = np.diag(np.bincount(np.r_[a,b],minlength=len(p))).astype(float)
    lap[a,b] = lap[b,a] = -1
    stiffness = 40.
    system = np.eye(len(p)) + stiffness*lap + 2.*(lap @ lap)
    solve = np.linalg.inv(system[np.ix_(free,free)])
    original = p[b]-p[a]
    x = p.astype(float)
    prev = x.copy()
    rhs = np.empty_like(x)
    for _ in range(steps):
        prediction = x-p + .97*(x-prev)
        prediction[free,1] -= 9.81/240**2
        prev[:] = x
        for _ in range(8):
            delta = x[b]-x[a]
            projected = delta * (rest/np.linalg.norm(delta,axis=1))[:,None]
            pull = stiffness*(projected-original)
            rhs[:] = prediction
            np.add.at(rhs,a,-pull)
            np.add.at(rhs,b,pull)
            x[free] = p[free] + solve @ rhs[free]
    return x


def _pivots(host):
    """Hip joint centres from the host skeleton's inverse bind matrices."""
    return {s: np.linalg.inv(g.get_bone_inv_bind(host, 'Jnt_'+s+'_Leg1'))[:3,3]
            for s in 'LR'}


def swing(data, pivots, degrees):
    """Rotate upper leg and descendants around the host hips; no animation inference."""
    p,j,w,names = (data[k] for k in ('p','j','w','palette'))
    result = p.astype(float)
    for side,angle in [('L',degrees),('R',-degrees)]:
        joint = pivots[side]
        prefix = 'Jnt_'+side+'_'
        mask = np.array([n.startswith(tuple(prefix+k for k in ('Leg','Knee','Foot','Toe'))) for n in names])
        weight = np.sum(w*mask[j],axis=1)
        c,s = np.cos(np.radians(angle)),np.sin(np.radians(angle))
        rotation = np.array([[1,0,0],[0,c,-s],[0,s,c]])
        result += weight[:,None]*((p-joint)@(rotation-np.eye(3)).T)
    return result


def cloth_joints(raw):
    names,palette,shapes = g.parse_bfres_all_lods(raw)
    active = set()
    for sh in shapes:
        if 'Shadow' in sh['name']:
            continue
        _,_,_,f,j,w = g.read_lod_geom(raw,sh)
        used = np.unique(f[f.any(axis=1)])
        active.update(names[palette[i]] for i in np.unique(j[used][w[used]>0]))
    return sorted(n for n in active if re.search('Cloth|Skirt|Apron|Mant|Veil',n))


def stress(p, q, f):
    a,b = edges(f)
    rest = np.linalg.norm(p[a]-p[b],axis=1)
    current = np.linalg.norm(q[a]-q[b],axis=1)
    ok = rest > 1e-6
    if not ok.any():
        return 0.
    return np.max(np.abs(current[ok]/rest[ok]-1))


def _coincident_gap(p, q):
    """Metres; how far vertices sharing one rest position separate when posed."""
    _,first,ids = np.unique(p,axis=0,return_index=True,return_inverse=True)
    return np.linalg.norm(q-q[first[ids]],axis=1).max()


def _probe(data, pivots, level, failures):
    """Both stride directions for one LOD; the JSON-safe per-level row."""
    p,f = data['p'].astype(float), data['f']
    lod = {'lod': level, 'vertices': int(len(p)), 'triangles': int(len(f)),
           'moved': None, 'strain_pct': None, 'seam_gap_mm': None}
    if not np.isfinite(p).all():
        failures.append(f'LOD{level}: nonfinite rest positions')
        return lod
    moved, strain = {}, {}
    gap = 0.
    for name,deg in zip(DIRECTIONS,(STRIDE_DEG,-STRIDE_DEG)):
        q = swing(data, pivots, deg)
        if not np.isfinite(q).all():
            failures.append(f'LOD{level} {name}: nonfinite posed positions')
            continue
        moved[name] = int((np.linalg.norm(q-p,axis=1) > MOTION_MIN).sum())
        strain[name] = _pct(stress(p,q,f))
        gap = max(gap, 1000*_coincident_gap(p,q))
    lod['moved'] = moved
    lod['strain_pct'] = strain
    lod['seam_gap_mm'] = _f(gap)
    if lod['seam_gap_mm'] is not None and lod['seam_gap_mm'] > SEAM_GAP_LIMIT_MM:
        failures.append(f'LOD{level}: seam gap {lod["seam_gap_mm"]:.3f} mm exceeds {SEAM_GAP_LIMIT_MM} mm')
    return lod


def _motion_verdict(lods, failures, review):
    """Whole garment must move under both probes; a still LOD is only reviewed."""
    if not any(any(lod['moved'].values()) for lod in lods if lod['moved']):
        failures.append('no motion in whole garment under either stride probe')
        return
    for lod in lods:
        if lod['moved'] and all(v == 0 for v in lod['moved'].values()):
            review.append(f"LOD{lod['lod']}: no weighted motion under either stride direction")


def _panel(data, code, failures, review):
    """Pinned mid-surface sag of a generated two-layer chart panel, or None.

    The mid-surface pairing relies on the _GRID[0] layout: outer skin first,
    lining second, in identical grid order. A refined or foreign mesh gets a
    review entry instead of a silently wrong solve.
    """
    p,f,uv = data['p'].astype(float), data['f'], data['uv']
    bottom = .8125 if code in g.fitted._WAISTS else 1.
    keep = (uv[:,0]>.5) & (uv[:,1]>.5) & (uv[:,1]<bottom)
    panel = f[keep[f].all(axis=1)]
    if not len(panel):
        review.append('unsupported sag panel layout: no faces in the panel chart region')
        return None
    island = max(g.find_islands(panel,len(p)),key=len)
    v,indices = np.unique(panel[island].ravel(),return_inverse=True)
    cols,rows = g.fitted.couture_panels._GRID[0]
    if len(v) != PANEL_LAYERS*cols*rows:
        review.append(f'unsupported sag panel layout: island of {len(v)} vertices, '
                      f'expected {PANEL_LAYERS}x{cols}x{rows}')
        return None
    tris = indices.reshape(-1,3)
    half = len(v)//2
    outer = tris[(tris < half).all(axis=1)]
    twin = np.linalg.norm(p[v[:half]]-p[v[half:]],axis=1).max()
    if not len(outer) or not np.isfinite(twin) or twin > PANEL_TWIN_MM*.001:
        review.append('unsupported sag panel layout: no ordered outer/lining vertex pairing')
        return None
    pins = uv[v[:half],1] <= uv[v[:half],1].min()+PIN_BAND_UV
    if not 0 < pins.sum() < half:
        review.append('unsupported sag panel layout: pinned seam band missing or covers the panel')
        return None
    initial = .5*(p[v[:half]]+p[v[half:]])
    return _sag(initial, outer, pins, failures)


def _sag(initial, outer, pins, failures):
    try:
        sag = relax(initial,outer,pins)
    except ValueError as e:
        failures.append(f'sag probe: {e}')
        return None
    shift = np.linalg.norm(sag-initial,axis=1)
    result = {'vertices': len(initial), 'pinned': int(pins.sum()),
              'anchor_error_mm': _f(1000*shift[pins].max()),
              'displacement_mm': _f(1000*shift.max()),
              'strain_pct': _pct(stress(initial,sag,outer))}
    if not np.isfinite(sag).all():
        failures.append('sag probe: nonfinite result')
    elif shift[pins].max() > 0:
        failures.append('sag probe: pinned vertices moved')
    elif not 0 < shift.max() < 2*np.linalg.norm(np.ptp(initial,axis=0)):
        failures.append('sag probe: implausible displacement')
    return result


def _compare(lods, baseline, review):
    """Flag strain growth vs the baseline build, per LOD and direction."""
    for lod, ref in zip(lods, baseline):
        cur, old = lod.get('strain_pct'), ref.get('strain_pct')
        if not cur or not old:
            continue
        lod['baseline_strain_pct'] = old
        for d in DIRECTIONS:
            a,b = cur.get(d), old.get(d)
            if a is None or b is None:
                continue
            if a > b*(1+STRAIN_REVIEW_REL) and a-b > STRAIN_REVIEW_ABS_PCT:
                review.append(f"LOD{lod['lod']} {d} strain {a:.2f}% over baseline {b:.2f}%")


def _load(root, code, ac):
    raw = g.zstd.decompress((root/f'Character/AC/{ac}/AC_{ac}.bfres.zst').read_bytes())
    host = g.zstd.decompress((root/f'Character/CD/{code}/CD_{code}.bfres.zst').read_bytes())
    return raw, host


def _seal(report):
    report['ok'] = not report['failures']
    return report


def run(code, root, baseline_root=None, *, panels=None):
    """Gate one packed garment. Returns the JSON-safe report dict."""
    code, root = str(code), Path(root)
    report = {'code': code, 'accessory': None, 'ok': False,
              'failures': [], 'review': [], 'limits': dict(LIMITS),
              'cloth_joints': None, 'lods': [], 'panel': None,
              'baseline_compared': False}
    failures, review = report['failures'], report['review']
    mid = 'CD_'+code
    if mid not in g.PERSONAL or mid not in g.fitted._ACCESSORIES:
        failures.append(f'no fitted accessory is routed for CD_{code}')
        return _seal(report)
    ac = g.fitted._ACCESSORIES[mid]
    report['accessory'] = 'AC_'+ac
    try:
        raw, host = _load(root, code, ac)
    except (OSError, g.zstd.ZstdError) as e:
        failures.append(f'unreadable garment files under {root}: {e}')
        return _seal(report)
    try:
        pivots = _pivots(host)
    except (TypeError, ValueError, np.linalg.LinAlgError):
        failures.append(f'CD_{code} skeleton lacks Jnt_L/R_Leg1 pivots')
        return _seal(report)
    stock = g.zstd.decompress((g.BASE_ROMFS/f'Character/CD/{code}/CD_{code}.bfres.zst').read_bytes())
    report['cloth_joints'] = {'stock': len(cloth_joints(stock)), 'accessory': cloth_joints(raw)}
    for level in range(LODS):
        data = mesh(raw, level)
        report['lods'].append(_probe(data, pivots, level, failures))
        if level == 0:
            if not np.array_equal(data['p'], swing(data, pivots, 0)):
                failures.append('zero-degree stride moved rest positions')
            if panels is None:
                report['panel'] = _panel(data, code, failures, review)
            elif not panels:
                review.append('No supported lined panel for a pinned sag sample')
            else:
                samples = []
                for offset, half in panels:
                    p = data['p'][offset:offset+2*half].astype(float)
                    mid = .5*(p[:half] + p[half:])
                    tris = data['f'].astype(int) - offset
                    outer = tris[((tris >= 0) & (tris < half)).all(axis=1)]
                    v = data['uv'][offset:offset+half, 1]
                    samples.append(_sag(mid, outer, v <= v.min()+PIN_BAND_UV, failures))
                report['panel'] = samples
    _motion_verdict(report['lods'], failures, review)
    if baseline_root is not None and not failures:
        braw, bhost = _load(Path(baseline_root), code, ac)
        base_pivots = _pivots(bhost)
        errors = []
        baseline = [_probe(mesh(braw,level),base_pivots,level,errors) for level in range(LODS)]
        if errors:
            failures.extend('Invalid baseline: '+e for e in errors)
        else:
            _compare(report['lods'], baseline, review)
            report['baseline_compared'] = True
    return _seal(report)


def main(argv):
    if len(argv) < 2:
        print(__doc__.strip())
        return 2
    report = run(argv[1],
                 Path(argv[2]) if len(argv) > 2 else Path.home()/'Games/fefw-recomp/mods/Z_FemaleGlamour/romfs',
                 Path(argv[3]) if len(argv) > 3 else None)
    print(json.dumps(report, indent=2))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
