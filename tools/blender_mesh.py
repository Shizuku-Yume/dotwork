"""Headless Blender mesh bridge. Dot can work directly on synthetic NumPy arrays."""
from pathlib import Path
import sys

import bpy
import bmesh
import numpy as np


def import_mesh(data):
    mesh = bpy.data.meshes.new('Garment')
    obj = bpy.data.objects.new(mesh.name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    mesh.from_pydata(data['p'].tolist(), [], data['f'].tolist(), shade_flat=False)
    mesh.update()
    # Game-space metres (Y up). Keep UV seams split as they are in BFRES.
    uv = mesh.uv_layers.new(name='UVMap')
    uv.data.foreach_set('uv',data['uv'][data['f']].astype('f',copy=False).ravel())
    mesh.attributes.new('rest_normal','FLOAT_VECTOR','POINT').data.foreach_set('vector',data['n'].ravel())
    for name in data['palette']:
        obj.vertex_groups.new(name=str(name))
    bm = bmesh.new()
    bm.from_mesh(mesh)
    deform = bm.verts.layers.deform.verify()
    for v, slots, weights in zip(bm.verts,data['j'],data['w']):
        for slot,weight in zip(slots,weights):
            if weight > 0:
                v[deform][int(slot)] = float(weight)
    return obj,bm


def refine(bm, count):
    # Only bisect shared edges: never open a UV seam. Offset midpoints towards
    # the interpolated endpoint tangent planes rather than shrinking the trim.
    normals = bm.verts.layers.float_vector['rest_normal']
    targets = []
    for e in bm.edges:
        if not e.is_manifold:
            continue
        a,b = e.verts
        chord = b.co-a.co
        rise = chord.dot(b[normals]-a[normals])*.125
        if abs(rise) > .00001 and a[normals].dot(b[normals]) > .5:
            targets.append((abs(rise)*chord.length,e,rise))
    targets.sort(key=lambda item:item[0],reverse=True)
    edges, offsets = [], {}
    for _,edge,rise in targets[:count]:
        a,b = edge.verts
        key = tuple(round(x, 6) for x in (a.co+b.co)*.5)
        offsets[key] = max(-.00065,min(.00065,rise))
        edges.append(edge)
    if not edges:
        raise ValueError('No curved interior edges')
    result = bmesh.ops.subdivide_edges(bm,edges=edges,cuts=1,use_grid_fill=True)
    moved = 0
    for v in result['geom_split']:
        if isinstance(v,bmesh.types.BMVert):
            rise = offsets.get(tuple(round(x, 6) for x in v.co))
            if rise is not None:
                v.co += v[normals].normalized()*rise
                moved += 1
    if not moved:
        raise ValueError('No curved midpoint produced')
    bmesh.ops.triangulate(bm,faces=[f for f in bm.faces if len(f.verts)>3])
    print('Blender',bpy.app.version_string,'curved midpoints',moved)


def export_mesh(obj,bm,source):
    bm.verts.index_update()
    uv_layer = bm.loops.layers.uv.active
    deform = bm.verts.layers.deform.active
    normals = bm.verts.layers.float_vector['rest_normal']
    count = len(bm.verts)
    p = np.empty((count,3),'f')
    n = np.empty_like(p)
    uv = np.empty((count,2),'f')
    j = np.zeros((count,4),'u1')
    w = np.zeros((count,4),'f')
    for i,v in enumerate(bm.verts):
        p[i] = v.co
        n[i] = v[normals]
        uv[i] = v.link_loops[0][uv_layer].uv
        if any((loop[uv_layer].uv-v.link_loops[0][uv_layer].uv).length > 1e-5 for loop in v.link_loops):
            raise ValueError('Split newly added UV seams before export')
        influences = dict(v[deform].items())
        # Keep original zero-weight slots and palette ordering on unchanged points.
        if i<len(source['p']) and influences == {int(k):float(a) for k,a in zip(source['j'][i],source['w'][i]) if a>0}:
            j[i],w[i] = source['j'][i],source['w'][i]
        else:
            pairs = sorted(influences.items(),key=lambda item:-item[1])[:4]
            for slot,(joint,amount) in enumerate(pairs):
                j[i,slot],w[i,slot] = joint,amount
            if not w[i].sum():
                raise ValueError('Vertex without skin weights')
            w[i] /= w[i].sum()
        if i >= len(source['n']) or not np.array_equal(n[i],source['n'][i]):
            n[i] /= np.linalg.norm(n[i])
    f = np.asarray([[v.index for v in face.verts] for face in bm.faces],dtype='i')
    return dict(p=p,n=n,uv=uv,f=f,j=j,w=w,palette=np.array([group.name for group in obj.vertex_groups]))


if __name__ == '__main__':
    folder, cuts = Path(sys.argv[1]), int(sys.argv[2])
    with np.load(folder/'in.npz') as arrays:
        data = dict(arrays)
    obj,bm = import_mesh(data)
    try:
        if cuts:
            refine(bm,cuts)
        np.savez(folder/'out.npz',**export_mesh(obj,bm,data))
    finally:
        bm.free()
