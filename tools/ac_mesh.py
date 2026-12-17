"""Edit the generated AC_024 carrier; bpy runs in a separate Python.

python3 tools/ac_mesh.py path/to/AC_850.bfres.zst .fefw-bpy/bin/python 2000
"""
from compression import zstd
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'Z_FemaleGlamour'))
import make_female_glamour as g


def visible(raw):
    names, palette, shapes = g.parse_bfres_all_lods(raw)
    shape, = [s for s in shapes if 'Shadow' not in s['name']]
    vb = shape['vb']
    if (vb['stride'] != 48 or vb['skin'] != 4 or len(shape['lods']) != 5 or
            any(l['idx_fmt'] != 1 or l['sub_cnt'] != 1 for l in shape['lods'])):
        raise ValueError('Expected a skinned AC_024 accessory')
    return shape, [names[i] for i in palette]


def mesh(raw, level=0):
    shape, palette = visible(raw)
    p,n,uv,f,j,w = g.read_lod_geom(raw,shape,level)
    faces = f[f.any(axis=1)]  # fixed-capacity padding
    used, tri = np.unique(faces.ravel(), return_inverse=True)
    return dict(p=p[used], n=n[used], uv=uv[used], f=tri.reshape(-1,3),
                j=j[used], w=w[used], palette=np.asarray(palette))


def replace_near(raw, edit):
    """Only move the five visible LOD streams within their original allocations."""
    shape, names = visible(raw)
    vb, levels = shape['vb'], shape['lods']
    p,n,uv,f,j,w = (edit[k] for k in ('p','n','uv','f','j','w'))
    if (not np.array_equal(names, edit['palette']) or not all(np.isfinite(a).all() for a in (p,n,uv,w))
            or f.min() < 0 or f.max() >= len(p) or j.min() < 0 or j.max() >= len(names)
            or (w < 0).any() or not np.allclose(w.sum(1),1,atol=1e-5)):
        raise ValueError('Invalid geometry or binding palette')
    live = set(np.unique(j[w>0]))
    old = mesh(raw)
    if not live.issubset(np.unique(old['j'][old['w']>0])):
        raise ValueError('New joints need a matching shape bone table')
    if all(np.array_equal(edit[k],old[k]) for k in old):
        return raw
    # Keep existing vertex order for all other LODs and discard only unused tails.
    streams = []
    for ld in levels[1:]:
        idx = np.frombuffer(raw,'<u2',ld['idx_cnt'],ld['idx_off']).reshape(-1,3)
        idx = idx[idx.any(axis=1)]
        start = vb['file_off'] + ld['first_v']*vb['stride']
        count = int(idx.max())+1
        streams.append((memoryview(raw)[start:start+count*vb['stride']],idx,count))
    size = (f.size*2+7)&~7
    end = levels[-1]['idx_off'] + levels[-1]['idx_cnt']*2
    need = size + sum((a.nbytes+7)&~7 for _,a,_ in streams)
    total = len(p) + sum(cnt for _,_,cnt in streams)
    if need > end-levels[0]['idx_off'] or total > vb['v_cnt'] or len(p)>65536:
        raise ValueError(f'Accessory pool exceeded: {total}/{vb["v_cnt"]} vertices, {need}/{end-levels[0]["idx_off"]} index bytes')

    vertices = bytearray(len(p)*vb['stride'])
    def put(attr, fmt, arr):
        offset = vb['attrs'][attr][1]
        view = np.ndarray((len(p),arr.shape[1]),fmt,vertices,offset,(vb['stride'],np.dtype(fmt).itemsize))
        view[:] = arr
    t,sign = g.compute_smooth_tangents(p,n,uv,f)
    put('_p0','<f4',p)
    put('_n0','<u4',g.wardrobe._frame(n,0)[:,None])
    put('_t0','<u4',g.wardrobe._frame(t,sign.astype('u4'))[:,None])
    put('_u0','<f2',uv)
    put('_i0','u1',j)
    put('_w0','<f4',w)
    put('_c0','u1',np.array([[128,51,0,255]],'u1'))
    streams.insert(0,(vertices,f.astype('<u2'),len(p)))
    buf = bytearray(raw)
    records, = struct.unpack_from('<Q',raw,shape['fshp_off']+24)
    info, = struct.unpack_from('<Q',raw,0xb0)
    pool, = struct.unpack_from('<Q',raw,info+8)
    off, first = levels[0]['idx_off'], 0
    for i,(payload,idx,count) in enumerate(streams):
        rec = records + i*56
        sub,_,_,size_ptr = struct.unpack_from('<4Q',raw,rec)
        struct.pack_into('<I',buf,sub+4,idx.size)
        struct.pack_into('<I',buf,size_ptr,idx.nbytes)
        struct.pack_into('<I',buf,rec+32,off-pool)
        struct.pack_into('<II',buf,rec+44,idx.size,first)
        dst = vb['file_off']+first*vb['stride']
        buf[dst:dst+len(payload)] = payload
        buf[off:off+idx.nbytes] = idx.tobytes()
        first += count
        off += (idx.nbytes+7)&~7
    binds = {k:g.get_bone_inv_bind(raw,names[k]) for k in live}
    center,extent,radius = g.compute_smooth_bounds(p,f,j,w,binds)
    for i in (0,1):
        struct.pack_into('<6f',buf,shape['box_ptr']+24*i,*center,*extent)
    struct.pack_into('<f',buf,shape['rad_ptr'],radius)
    return buf


def trial(src, python, cuts):
    work = Path(tempfile.mkdtemp(prefix='ac-mesh-'))
    raw = zstd.decompress(src.read_bytes())
    before = mesh(raw)
    np.savez(work/'in.npz',**before)
    subprocess.run([python,Path(__file__).with_name('blender_mesh.py'),work,str(cuts)],check=True)
    with np.load(work/'out.npz') as data:
        edit = dict(data)
    packed = replace_near(raw,edit)
    path = work/src.name
    path.write_bytes(zstd.compress(packed))
    result = zstd.decompress(path.read_bytes())
    after = mesh(result)
    for key in ('p','uv','w','n'):
        target = edit[key].astype('f2') if key=='uv' else edit[key]
        np.testing.assert_allclose(after[key],target,atol=.002 if key=='n' else 0)
    for key in ('j','f','palette'):
        np.testing.assert_array_equal(after[key],edit[key])
    for level in range(1,5):
        original, readback = mesh(raw,level), mesh(result,level)
        for key in original:
            np.testing.assert_array_equal(original[key],readback[key])
    assert raw[raw.index(b'BNTX'):] == result[result.index(b'BNTX'):]
    if not cuts:
        assert raw == result
    else:
        assert len(after['f']) > len(before['f'])
    print(path, 'vertices',len(before['p']),'->',len(after['p']), 'triangles',len(before['f']),'->',len(after['f']))
    return path


if __name__ == '__main__':
    trial(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
