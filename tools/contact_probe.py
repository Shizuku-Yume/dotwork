"""Check a packed outfit against the continuous body, in rest and FSKA poses."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def _geometry(raw, level, garment):
    import ac_mesh
    if garment:
        return ac_mesh.mesh(raw, level)
    g = ac_mesh.g
    bones, palette, shapes = g.parse_bfres_all_lods(raw)
    parts = [g.read_lod_geom(raw, s, level) for s in shapes
             if s['name'].endswith(('_Body__Mat_Body', '_Dress__Mat_Dress'))]
    p, _, _, f, j, w = g.fitted._join(parts)
    ids, indices = np.unique(f[f.any(axis=1)], return_inverse=True)
    return dict(p=p[ids], f=indices.reshape(-1,3), j=j[ids], w=w[ids],
                palette=np.asarray([bones[i] for i in palette]))


def _poses(raw, sk, poses, garment):
    import clip_gate as cg
    for level in range(5):
        mesh = _geometry(raw, level, garment)
        p, f = mesh['p'], mesh['f']
        if poses is None:
            yield f, p[None]
            continue
        lod = cg._Lod(mesh, sk)
        # The carrier has no Loc_C_Trans. Sample the host root motion once,
        # retaining each mesh's own inverse binds and resolving joints by name.
        host, matrices = poses
        indices = [host.idx[sk.names[i]] for i in lod.sk_idx]
        transforms = matrices[:, indices] @ lod.ib
        yield f, np.stack([p, *(cg.skin(p, lod.j, lod.w, k) for k in transforms)]).astype('f')


def _probe(path):
    import bpy
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    # Each Body/Dress pair is a single surface. Do not cast against the two
    # open draw calls separately. Use tilted rays to avoid the open neck.
    rays = [Vector(d).normalized() for d in [(1,.037,.41),(-.37,-.13,1),(-.52,.15,-1)]]

    def inside(tree, p):
        votes = 0
        for i, direction in enumerate(rays):
            q, parity = p, False
            while True:
                hit = tree.ray_cast(q, direction)[0]
                if hit is None:
                    break
                q = hit + direction * 1.e-5
                parity = not parity
            votes += parity
            if votes == 2 or votes + 2-i < 2:
                break
        return votes >= 2

    report = []
    with np.load(path) as data:
        labels = data['labels'].tolist()
        for level in range(5):
            faces = data[f'f{level}'].tolist()
            for name, host, cloth in zip(labels,data[f'h{level}'],data[f'c{level}'],strict=True):
                tree = BVHTree.FromPolygons(host.tolist(), faces, all_triangles=True)
                hits = []
                for vertex, p in enumerate(cloth.tolist()):
                    point, normal, _, distance = tree.find_nearest(p)
                    if distance < .0015 or (Vector(p)-point).dot(normal) >= 0:
                        continue
                    if inside(tree, Vector(p)):
                        hits.append((distance, vertex))
                if hits:
                    depth, vertex = max(hits)
                    report.append(dict(level=level, pose=name, hits=len(hits), vertex=vertex,
                                       at=cloth[vertex].round(5).tolist(), mm=round(depth*1000,2)))
    print(json.dumps(report))


def run(code, root, clips=True):
    import clip_gate as cg
    import drape_probe
    from ac_mesh import g
    raw, host = drape_probe._load(Path(root), code, g.fitted._ACCESSORIES['CD_'+code])
    frames = []
    if clips:
        for name, path in cg.CLIPS.items():
            clip = cg.load_clip(path)
            frames.extend((f'{name}@{f}',clip,f) for f in cg._clip_frames(clip))
    arrays = {'labels': ['rest']+[name for name,_,_ in frames]}
    sk = cg.skeleton(host)
    poses = (sk, np.stack([cg.sample(sk, clip, f)['pose'] for _, clip, f in frames])) if frames else None
    bodies = _poses(host, sk, poses, False)
    garments = _poses(raw, cg.skeleton(raw), poses, True)
    for i, ((f,h),(_,c)) in enumerate(zip(bodies, garments, strict=True)):
        arrays[f'f{i}'], arrays[f'h{i}'], arrays[f'c{i}'] = f,h,c
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'posed.npz'
        np.savez(path, **arrays)
        output = subprocess.check_output([os.environ['FEFW_BPY_PYTHON'], __file__, '--bvh', path], text=True)
    rows = json.loads(output)
    return {'code': code, 'samples': 5*len(arrays['labels']), 'contacts': rows,
            'worst_mm': max((r['mm'] for r in rows), default=0)}


if __name__ == '__main__':
    if sys.argv[1] == '--bvh':
        _probe(sys.argv[2])
    else:
        print(json.dumps(run(sys.argv[1],sys.argv[2], '--no-clips' not in sys.argv), indent=2))
