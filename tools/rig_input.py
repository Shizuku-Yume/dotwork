#!/usr/bin/env python3
"""Export real character assets (CD/HD/HR <code> + optional garment AC) into the
tools/blender_rig.py NPZ work format, then validate the assembly in Blender.

python3 tools/rig_input.py 041 [--ac off|850] [--clip PATH] [--frames a,b,c|auto:N]
        [--out DIR] [--check] [--blender PY] [--root ROMFS] [--mod ROMFS]

Work directory layout consumed by blender_rig.build_scene:
  rig.npz            names/parents/rest (bind globals) + poses/frames
  parts/<stem>.npz   p,n,uv,f,palette,j,w per visible LOD0 shape
  maps/<stem>_*.png  real textures decoded from BNTX packs (PNG)

Textures are resolved through each model's .matb: embedded entries decode
from the model's own BNTX; external rows (path field set, e.g.
CMN_Character_Default_* used by Mat_Hair / Mat_Body / Mat_Gradation) decode
from the shared Graphics/Textures/*.bntx.zst pack under the dump romfs.

Poses are sampled from a real FSKA clip through tools/clip_gate.py
(clip_gate.rig_data on the CD host skeleton).  Auxiliary bones that only
exist in HD/HR/AC skeletons (face, hair-cloth, garment-cloth joints) are
merged under the matching named joint and ride their parent's sampled pose.
Read-only on all inputs; nothing is installed and nothing is rendered.
The Blender-side validator lives in tools/rig_check.py (run by --check).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

repo = Path(__file__).resolve().parents[1]
MOD = Path.home() / 'Games/fefw-recomp/mods/Z_FemaleGlamour'
sys.path[:0] = [str(repo / 'Z_FemaleGlamour'), str(repo / 'tools')]
os.environ.setdefault('FEFW_ASTCENC', str(MOD / 'bin/astcenc-avx2'))
import numpy as np
from compression import zstd

import make_female_glamour as g
import clip_gate



def _rot(axis, a):
    c, s = np.cos(a), np.sin(a)
    if axis == 'x':
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 'y':
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _srt(scale, rot, trans):
    """Bone local matrix: column-vector convention, euler ZYX (verified
    against every inverse-bind matrix in the dump, worst |dM| ~ 2e-6)."""
    m = np.eye(4)
    m[:3, :3] = (_rot('z', rot[2]) @ _rot('y', rot[1]) @ _rot('x', rot[0])) * scale
    m[:3, 3] = trans
    return m


# ---------------------------------------------------------------- skeleton --


class AuxSkel:
    """One model file's FSKL: names, parents, SRT locals, bind globals,
    full matrix-to-bone table and the smooth/rigid split."""

    def __init__(self, raw):
        fmdl = struct.unpack_from('<Q', raw, 0x28)[0]
        fskl = struct.unpack_from('<Q', raw, fmdl + 0x18)[0]
        ba, m2b_arr, inv_arr = struct.unpack_from('<3Q', raw, fskl + 0x10)
        self.bc, self.sc, self.rc = struct.unpack_from('<HHH', raw, fskl + 0x38)
        self.names = [g.bstr(raw, struct.unpack_from('<Q', raw, ba + i * 0x60)[0])
                      for i in range(self.bc)]
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.parents = np.ndarray((self.bc,), '<i2', raw, ba + 0x2A,
                                  strides=(0x60,)).astype(np.int64)
        self.smooth = np.ndarray((self.bc,), '<i2', raw, ba + 0x2C,
                                 strides=(0x60,)).astype(np.int64)
        f = np.ndarray((self.bc, 12), '<f4', raw, ba + 0x30,
                       strides=(0x60, 4)).astype(np.float64)
        self.locals = np.stack([_srt(v[2:5], v[5:8], v[9:12]) for v in f])
        self.m2b = list(struct.unpack_from(f'<{self.sc + self.rc}H', raw, m2b_arr))
        self.inv = np.empty((self.sc, 4, 4))
        for pi in range(self.sc):
            self.inv[pi] = np.eye(4)
            self.inv[pi][:3] = np.frombuffer(raw, '<f4', 12,
                                             inv_arr + 48 * pi).reshape(3, 4)
        # Effective bind: smooth bones own an inverse-bind matrix; anything
        # else chains from its parent's effective bind through the stored SRT.
        # (Aux files stub prefix-chain locals to identity, so the raw SRT
        # chain alone puts e.g. Jnt_C_Head at the neck.)
        rest = np.empty_like(self.locals)
        chain = np.empty_like(self.locals)
        for i in range(self.bc):
            p = self.parents[i]
            chain[i] = chain[p] @ self.locals[i] if p >= 0 else self.locals[i]
            sm = self.smooth[i]
            if 0 <= sm < self.sc:
                rest[i] = np.linalg.inv(self.inv[sm])
            else:
                rest[i] = rest[p] @ self.locals[i] if p >= 0 else self.locals[i]
        self.rest = rest
        self.chain_bind_delta = float(np.abs(chain - rest).max())


# ------------------------------------------------------------------ matb ----


def _cstr(raw, off, width):
    field = raw[off:off + width]
    end = field.find(b'\0')
    if end < 0:
        return None
    if end == 0 or not all(32 <= b < 127 for b in field[:end]):
        return None
    return field[:end].decode('ascii')


def _matb_textures(raw):
    """material name -> [(sampler_crc, texture_name, pack_path)].

    Layout: u32 material count, then per material name[32] + shader[16] +
    variant[48], a run of {name[32], u32 nfloat, nfloat*f32} shader params,
    then a run of {u32 sampler_crc, name[40], u64, path[76]} texture rows.
    No explicit counts: params end where the name field stops being text,
    texture rows end where the texture name rule fails. Verified against
    every 041 matb.
    """
    n_mats = struct.unpack_from('<I', raw, 4)[0]
    off = 8
    out = {}
    for _ in range(n_mats):
        name = _cstr(raw, off, 32)
        if not name:
            raise ValueError(f'matb: bad material name at {off:#x}')
        cur = off + 96
        while True:
            pname = _cstr(raw, cur, 32)
            if pname is None:
                break
            cnt = struct.unpack_from('<I', raw, cur + 32)[0]
            if cnt > 64:
                break
            cur += 36 + 4 * cnt
        texs = []
        while cur + 128 <= len(raw):
            h, = struct.unpack_from('<I', raw, cur)
            tname = _cstr(raw, cur + 4, 40)
            if not tname or '_' not in tname:
                break
            texs.append((h, tname, _cstr(raw, cur + 52, 76) or ''))
            cur += 128
        out[name] = texs
        off = cur
    return out


_SAMPLER_ROLE = {g.crc32_ascii(n): r for n, r in
                 (('BaseColor', 'BC'), ('Normal', 'NM'), ('Multi', 'MU'))}


def _material_maps(texs):
    """Map a material's texture rows to blender_rig's {BC,NM,MU} roles."""
    maps = {}
    for h, tname, path in texs:
        role = _SAMPLER_ROLE.get(h)
        if role and role not in maps:
            maps[role] = (tname, path)
    # A material with no BaseColor slot still has one authored surface map
    # (e.g. Mat_Hair's sole Multi-slot map, Mat_Eye's eye map): expose it as
    # the base colour so the assembled part shows its real texture.
    if 'BC' not in maps and texs:
        tname, path = texs[0][1], texs[0][2]
        maps = {r: v for r, v in maps.items() if v != (tname, path)}
        maps['BC'] = (tname, path)
    return maps


# -------------------------------------------------------------------- io ----


def _zst(path):
    return zstd.decompress(Path(path).read_bytes())


class Sources:
    """Lazily decompressed texture packs, keyed by their matb path field."""

    def __init__(self, root):
        self.root = Path(root)
        self.cache = {}

    def bntx(self, path_field, own_raw):
        """(raw, bntx_start): empty path means embedded in the model file."""
        if not path_field:
            start = own_raw.find(b'BNTX')
            if start < 0:
                raise ValueError('material references an embedded texture '
                                 'but the model has no BNTX')
            return own_raw, start
        if path_field not in self.cache:
            p = self.root / (path_field + '.bntx.zst')
            self.cache[path_field] = _zst(p)
        return self.cache[path_field], 0


# ----------------------------------------------------------------- parts ----


def _geometry(raw, sh):
    """Used-vertex compacted LOD0 arrays for one shape (ac_mesh.mesh rules)."""
    p, n, uv, f, j, w = g.read_lod_geom(raw, sh, 0)
    f = f[f.any(axis=1)]
    if not len(f):
        return None
    used, tri = np.unique(f.ravel(), return_inverse=True)
    return dict(p=p[used].astype(np.float64), n=n[used].astype(np.float64),
                uv=uv[used].astype(np.float64), f=tri.reshape(-1, 3),
                j=j[used].astype(np.int64), w=w[used].astype(np.float64))


def _rigid_fix(skel, part):
    """Rigid slots store vertices in bone-local space; move them into model
    bind space. The palette already names the bone through the m2b row, so
    no weight remapping is needed."""
    j, w = part['j'], part['w']
    for pi in np.unique(j[w > 0]):
        if pi < skel.sc:
            continue
        bi = skel.m2b[pi]
        bone = skel.names[bi]
        on = (j == pi) & (w > 0)
        rows = np.any(on, axis=1)
        # Every rigid-weighted vertex must be fully bound to this one bone;
        # a smooth/rigid mix has no single coordinate space.
        if not np.allclose(w[rows].sum(axis=1), 1.0) or \
                (j[rows][w[rows] > 0] != pi).any():
            raise ValueError(f'{bone}: mixed smooth/rigid weighting unsupported')
        rest = skel.rest[bi]
        part['p'][rows] = (rest @ np.c_[part['p'][rows],
                                       np.ones(rows.sum())].T).T[:, :3]
        part['n'][rows] = part['n'][rows] @ rest[:3, :3].T


def _part_stem(sh, code, used_stems):
    mat = sh['name'].split('__Mat_')[-1]
    base = sh['name'].split('__')[0]
    stem = 'Body_' + code if mat == 'Body' else base
    while stem in used_stems:
        stem += '_'
    used_stems.add(stem)
    return stem


def export_part(raw, skel, sh, stem, parts_dir):
    data = _geometry(raw, sh)
    if data is None:
        return None
    _rigid_fix(skel, data)
    # Vertex groups key on names: collapse m2b rows that name the same bone
    # (a bone can own both a smooth and a rigid slot).
    palette, remap = [], {}
    for pi, bi in enumerate(skel.m2b):
        nm = skel.names[bi]
        remap[pi] = palette.index(nm) if nm in palette else len(palette)
        if remap[pi] == len(palette):
            palette.append(nm)
    data['j'] = np.asarray([remap[int(v)] for v in data['j'].ravel()],
                           np.uint8).reshape(data['j'].shape)
    used = data['j'][data['w'] > 0]
    np.savez(parts_dir / f'{stem}.npz',
             p=data['p'], n=data['n'], uv=data['uv'], f=data['f'],
             palette=np.asarray(palette), j=data['j'], w=data['w'])
    return set(palette[u] for u in np.unique(used))


# ----------------------------------------------------------------- poses ----


def _default_clip(root, code):
    """Pick a real FSKA clip for the character: a combat bank (AB_<code>*)
    if one exists, else its event loops, else the face bank."""
    ab = sorted(Path(root).glob(f'Animation/AB/{code}*/**/AB_*.bfres.zst'))
    if ab:
        pref = [p for p in ab if 'IdleLoop' in p.name or 'RunLoop' in p.name]
        return pref[0] if pref else ab[0]
    ae = sorted(Path(root).glob(f'Animation/AE/{code}*/*.bfres.zst'))
    if ae:
        pref = [p for p in ae if 'Loop' in p.name]
        return pref[0] if pref else ae[0]
    af = Path(root) / f'Animation/AF/AF_{code}.bfres.zst'
    if af.is_file():
        return af
    raise FileNotFoundError(f'no AB_/AE_/AF_ clip for {code} under {root}/Animation')


def _sample_poses(cd_raw, cd_skel, clip_path, frame_list):
    """CD-skeleton poses from a real FSKA clip via clip_gate."""
    data = clip_gate.rig_data(cd_raw, clip_path, frame_list)
    if list(data['names']) != cd_skel.names:
        raise ValueError('clip_gate skeleton order does not match the CD file')
    return [data['poses'][k] for k in range(len(frame_list))], data['frames']


# ------------------------------------------------------------------ main ----


def build(code, root, mod_root, ac_mode, clip_path, frame_arg, out):
    code = str(code)
    root = Path(root)
    files = {}
    cd_path = root / f'Character/CD/{code}/CD_{code}.bfres.zst'
    edited = mod_root / cd_path.relative_to(root)
    files['CD'] = edited if edited.is_file() else cd_path
    for kind in ('HD', 'HR'):
        hit = sorted(root.glob(f'Character/{kind}/{code}*/{kind}_{code}*.bfres.zst'))
        if not hit:
            raise FileNotFoundError(f'{kind}_{code} missing under {root}/Character/{kind}')
        files[kind] = hit[0]
    ac_key = None
    if ac_mode != 'off':
        ac = ac_mode if ac_mode != 'auto' else g.fitted._ACCESSORIES.get('CD_' + code)
        if ac is None:
            raise ValueError(f'no accessory routed for CD_{code}')
        ac_key = f'AC_{ac}'
        p = mod_root / f'Character/AC/{ac}/{ac_key}.bfres.zst'
        if not p.is_file():
            raise FileNotFoundError(f'installed garment {p} missing')
        files['AC'] = p

    raws = {k: _zst(p) for k, p in files.items()}
    matbs = {}
    for k, p in files.items():
        mb = p.with_name(p.name.replace('.bfres.zst', '.matb.zst'))
        if k == 'CD' and not mb.is_file():
            mb = cd_path.with_name('CD_' + code + '.matb.zst')
        matbs[k] = _zst(mb) if mb.is_file() else None

    # --- merged skeleton: CD file order first, aux joints appended ---------
    cd_skel = AuxSkel(raws['CD'])
    names = list(cd_skel.names)
    parents = list(cd_skel.parents)
    rest = [cd_skel.rest[i] for i in range(cd_skel.bc)]
    index = {n: i for i, n in enumerate(names)}
    extras = []                      # (merged_idx, parent_merged_idx)
    parity = {}
    aux_skel = {}
    used_joints = {}

    part_list = []
    for kind, raw in raws.items():
        sk = aux_skel.setdefault(kind, AuxSkel(raw))
        _, _, shapes = g.parse_bfres_all_lods(raw)
        for sh in shapes:
            if 'Shadow' in sh['name']:
                continue
            part_list.append((kind, raw, sk, sh))
        used = set()
        for sh in shapes:
            if 'Shadow' in sh['name']:
                continue
            geom = _geometry(raw, sh)
            if geom is None:
                continue
            for pi in np.unique(geom['j'][geom['w'] > 0]):
                used.add(sk.m2b[int(pi)])
        used_joints[kind] = used

    for kind, raw in raws.items():
        if kind == 'CD':
            continue
        sk = aux_skel[kind]
        need = set()
        for bi in used_joints[kind]:
            b = bi
            while b >= 0 and sk.names[b] not in index and b not in need:
                need.add(b)
                b = int(sk.parents[b])
        for bi in range(sk.bc):
            if bi not in need:
                continue
            nm = sk.names[bi]
            if nm in index:
                continue
            p = int(sk.parents[bi])
            pname = sk.names[p] if p >= 0 else 'nw4f_root'
            if pname not in index:
                raise ValueError(f'{kind}:{nm}: parent {pname} not in merged skeleton')
            index[nm] = len(names)
            names.append(nm)
            parents.append(index[pname])
            rest.append(sk.rest[bi])
            extras.append((index[nm], index[pname]))
        for bi in used_joints[kind]:     # bind parity on shared used joints
            nm = sk.names[bi]
            if nm in index and index[nm] < cd_skel.bc:
                err = float(np.abs(rest[index[nm]] - sk.rest[bi]).max())
                parity[nm] = max(parity.get(nm, 0.0), err)

    worst_parity = max(parity.values()) if parity else 0.0
    if worst_parity > 2e-3:
        raise ValueError('aux skeleton bind mismatch vs CD: '
                         + json.dumps({k: v for k, v in parity.items() if v > 2e-3}))

    rest = np.stack(rest)
    parents = np.asarray(parents, np.int32)
    names = np.asarray(names)

    # --- poses: real FSKA clip on the CD skeleton through clip_gate ---------
    clip_path = clip_path or _default_clip(root, code)
    clip = clip_gate.load_clip(clip_path)
    if frame_arg and not frame_arg.startswith('auto'):
        frame_list = [int(f) for f in frame_arg.split(',')]
    else:
        n = int(frame_arg.split(':')[1]) if frame_arg else 4
        frame_list = sorted(set(
            np.linspace(0, clip.frames - 1, n).astype(int).tolist()))
    base_poses, frames = _sample_poses(raws['CD'], cd_skel, clip_path, frame_list)
    pose_src = f'clip:{Path(clip_path).name}'

    poses = np.empty((len(base_poses), len(names), 4, 4))
    for k, base in enumerate(base_poses):
        poses[k, :len(base)] = base
        for i, par in extras:            # ride the parent's world delta
            poses[k, i] = poses[k, par] @ np.linalg.inv(rest[par]) @ rest[i]

    work = Path(out)
    (work / 'parts').mkdir(parents=True, exist_ok=True)
    (work / 'maps').mkdir(exist_ok=True)
    np.savez(work / 'rig.npz', names=names, parents=parents, rest=rest,
             poses=poses, frames=frames)

    # --- parts + maps ---------------------------------------------------------
    sources = Sources(root)
    used_stems = set()
    report = {'code': code, 'work': str(work), 'pose_source': pose_src,
              'frames': frames.tolist(), 'bones': len(names),
              'chain_bind_delta': {k: round(s.chain_bind_delta, 8)
                                   for k, s in aux_skel.items()},
              'parts': {}}
    for kind, raw, sk, sh in part_list:
        stem = _part_stem(sh, code, used_stems)
        bones = export_part(raw, sk, sh, stem, work / 'parts')
        if bones is None:
            continue
        missing = bones - set(names.tolist())
        if missing:
            raise ValueError(f'{stem}: joints absent from merged skeleton: {missing}')
        mat = sh['name'].split('__Mat_')[-1]
        texs = _matb_textures(matbs[kind]).get('Mat_' + mat, []) \
            if matbs[kind] else []
        if not texs:                        # no matb: same-name embedded maps
            texs = [(h, f'{files[kind].name.split(".")[0]}_{r}', '') for h, r in
                    ((g.crc32_ascii('BaseColor'), 'BC'),
                     (g.crc32_ascii('Normal'), 'NM'),
                     (g.crc32_ascii('Multi'), 'MU'))]
        maps = _material_maps(texs)
        saved = []
        for role, (tname, pack) in maps.items():
            src_raw, start = sources.bntx(pack, raw)
            try:
                img = g.bntx_decode_img(src_raw, tname, start)
            except Exception as exc:
                raise ValueError(f'{stem}: cannot decode {tname}: {exc}') from exc
            img.save(work / 'maps' / f'{stem}_{role}.png')
            saved.append(f'{role}={tname}' + (f'@{pack}' if pack else ''))
        report['parts'][stem] = {'model': kind, 'shape': sh['name'],
                                 'material': mat, 'joints': len(bones),
                                 'maps': saved}
    (work / 'rig_input.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


# ------------------------------------------------------------- validation ----


def check(work, blender):
    runner = repo / 'tools' / 'rig_check.py'
    proc = subprocess.run([blender, str(runner), str(work)],
                          capture_output=True, text=True, timeout=600)
    out = proc.stdout + proc.stderr
    line = next((l for l in out.splitlines() if l.startswith('RIG_CHECK ')), None)
    if line is None:
        sys.stderr.write(out[-4000:])
        raise RuntimeError(f'blender check failed to report (rc={proc.returncode})')
    return json.loads(line[len('RIG_CHECK '):])


def main(argv):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('code')
    ap.add_argument('--root', default=g.BASE_ROMFS)
    ap.add_argument('--mod', default=MOD / 'romfs')
    ap.add_argument('--ac', default='auto',
                    help="'auto' (routed), accessory number, or 'off'")
    ap.add_argument('--clip', help='path to an AB_/AE_/AF_*.bfres.zst FSKA clip')
    ap.add_argument('--frames', default=None,
                    help="comma frame list or 'auto:N' (default auto:4)")
    ap.add_argument('--out', default=None)
    ap.add_argument('--check', action='store_true',
                    help='run the Blender assembly/skinning validation')
    ap.add_argument('--blender',
                    default=os.environ.get('FEFW_BPY_PYTHON',
                                           '/home/shizuku/Project/.fefw-bpy/bin/python'))
    args = ap.parse_args(argv)

    work = Path(args.out) if args.out else \
        Path(tempfile.mkdtemp(prefix=f'rig-{args.code}-'))
    report = build(args.code, Path(args.root), Path(args.mod), args.ac,
                   args.clip, args.frames, work)
    print(json.dumps(report, indent=2))
    if args.check:
        res = check(work, args.blender)
        res['blender'] = args.blender
        print(json.dumps(res, indent=2))
        return 0 if res['ok'] else 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
