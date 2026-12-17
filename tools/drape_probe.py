"""Numerical fitting probe, not engine physics. python3 tools/drape_probe.py 041"""
from pathlib import Path
import re
import sys

import numpy as np

from ac_mesh import g, mesh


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


def pose(data, host, degrees):
    """Rotate upper leg and descendants around the host hip; no animation inference."""
    p,j,w,names = (data[k] for k in ('p','j','w','palette'))
    result = p.astype(float)
    for side,angle in [('L',degrees),('R',-degrees)]:
        prefix = 'Jnt_'+side+'_'
        joint = np.linalg.inv(g.get_bone_inv_bind(host,prefix+'Leg1'))[:3,3]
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
    return np.max(np.abs(current[rest>1e-6]/rest[rest>1e-6]-1))


def run(code, root):
    body = Path(f'Character/CD/{code}/CD_{code}.bfres.zst')
    ac = g.fitted._ACCESSORIES['CD_'+code]
    raw = g.zstd.decompress((root/f'Character/AC/{ac}/AC_{ac}.bfres.zst').read_bytes())
    host = g.zstd.decompress((root/body).read_bytes())
    stock = g.zstd.decompress((g.BASE_ROMFS/body).read_bytes())
    print(code,ac,'weighted cloth joints: stock',len(cloth_joints(stock)),'accessory',cloth_joints(raw))
    data = mesh(raw)
    p,f,uv = data['p'],data['f'],data['uv']
    np.testing.assert_array_equal(p,pose(data,host,0))
    q = pose(data,host,25)
    moved = np.linalg.norm(q-p,axis=1)
    _,first,ids = np.unique(p,axis=0,return_index=True,return_inverse=True)
    gap = np.max(np.linalg.norm(q-q[first[ids]],axis=1))
    print('25° stride: moved',int((moved>1e-5).sum()),'max strain %.2f%%, seam %.5f mm' % (100*stress(p,q,f),1000*gap))
    # The detail chart contains lined panels. Simulate their common mid-surface:
    # a 0.2 mm binding edge isn't an independent spring in the cloth.
    bottom = .8125 if code in g.fitted._WAISTS else 1.
    keep = (uv[:,0]>.5) & (uv[:,1]>.5) & (uv[:,1]<bottom)
    panel = f[keep[f].all(axis=1)]
    island = max(g.find_islands(panel,len(p)),key=len)
    v,indices = np.unique(panel[island].ravel(),return_inverse=True)
    tris = indices.reshape(-1,3)
    half = len(v)//2
    tris = tris[(tris < half).all(axis=1)]
    pins = uv[v[:half],1] <= uv[v[:half],1].min()+.006
    initial = .5*(p[v[:half]].astype(float) + p[v[half:]])
    sag = relax(initial,tris,pins)
    shift = np.linalg.norm(sag-initial,axis=1)
    np.testing.assert_array_equal(sag[pins],initial[pins])
    assert np.isfinite(sag).all() and 0 < shift.max() < 2*np.linalg.norm(np.ptp(initial,axis=0))
    print('panel',half,'pinned',pins.sum(),'anchor error %.5f mm, displacement %.2f mm, max strain %.2f%%' %
          (1000*shift[pins].max(),1000*shift.max(),100*stress(initial,sag,tris)))


if __name__ == '__main__':
    run(sys.argv[1],Path(sys.argv[2]) if len(sys.argv)>2 else Path.home()/'Games/fefw-recomp/mods/Z_FemaleGlamour/romfs')
