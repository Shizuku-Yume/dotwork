#!/usr/bin/env python3
"""Real-animation motion gate: python3 tools/clip_gate.py 041 [packed_root] [baseline]

Reads the game's own FSKA skeletal clips (Animation/AB/999F*/W0, BFRES v9) and
drives the routed packed accessory on its own skeleton (checked against the
host CD binds) through actual RunLoop / WalkLoop / Evasion / Jump / Land
frames instead of a synthetic swing.
All five LODs are checked per sampled frame: coincident-seam separation
(0.1 mm limit, same as drape_probe), finite non-zero foot/leg-weighted motion,
and edge strain; with a baseline romfs the strain is compared per LOD against
the same clip on the baseline build.

Importable API (numpy float64, 4x4 matrices act on column vectors, model space):
    load_clip(path)                 -> Clip (frames, bones, channel eval)
    skeleton(raw)                   -> Skel (names, parents, locals, rest,
                                             invbind, palette, idx)
    local_pose(clip, name, frame)   -> 4x4 local SRT at a fractional frame
    sample(skel_or_raw, clip, frame)-> {'names','parents','rest','pose'}
                                       rest/pose are (N,4,4) GLOBAL stacks
    rig_data(skel_raw, clip, frames)-> same + 'poses','frames'; np.savez-able
                                       for blender_rig.build_scene rig.npz
    skin(p, j, w, K)                -> posed verts; K = (B,4,4) palette-ordered
                                       skin matrices G @ InvBind

FSKA layout recovered from the dump (verified on all 88 clips in 999FA/FB/FG):
  * FRES section slot at file 0x58 -> 'FSKA'.
  * FSKA+0x40 u32x4: [frameCount, curveCount, bakedBytes, boneAnimCount].
  * FSKA+0x28 i64  -> bone-anim record array, stride 0x38, hierarchy order:
      +0x00 i64 -> u16-length-prefixed bone name
      +0x08 i64 -> curve header array (0 when count 0)
      +0x10 i64 -> 10-float base SRT [scale xyz][rot euler xyz][1][trans xyz]
      +0x28 u8x8 flags; byte 6 = curve count for this bone
  * Curve header 0x30 bytes:
      +0x00 i64 -> key indices (u8 frames; u16 ticks = frame x32 for odd stores)
      +0x08 i64 -> n x 4 coefficients
      +0x10 u32 info = [keyCount u16 hi][storage u16 lo]
      +0x14 u32 = 4*channel (0..2 scale xyz, 4..6 trans xyz, 8..10 rot euler xyz)
      +0x1C f32 duration, +0x20 f32 p0 quant scale, +0x24 f32 p1 quant base
  * Storage lo16 -> coeff dtype: 1/2 f32, 5/6 i16, 9/10 i8; odd stores carry
    u16 key ticks (verified: last key == 32 x frame count).
  * Segment between keys i,i+1, u in [0,1]: v = p1 + p0*(c0 + c1 u + c2 u^2 + c3 u^3)
    (C0 continuous at keys; tangents are independent per segment).
  * Rotation = Euler radians, R = Rz @ Ry @ Rx, same as the FSKL bone SRT.
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

from ac_mesh import g, mesh
from drape_probe import (MOTION_MIN, SEAM_GAP_LIMIT_MM, STRAIN_REVIEW_ABS_PCT,
                         STRAIN_REVIEW_REL, _f, _pct, edges)

ANIM_ROOT = g.BASE_ROMFS / 'Animation/AB'
# Generic female banks share the adult CD skeleton (Jnt_*/Loc_* names; the
# clip-only 'Export'/'Grp_Jnt'/Loc_* roots carry no skin weights).
CLIPS = {
    'run':     '999FA/W0/AB_999FA_W0_RunLoop.bfres.zst',
    'walk':    '999FA/W0/AB_999FA_W0_WalkLoop.bfres.zst',
    'evade_b': '999FA/W0/AB_999FA_W0_EvasionB.bfres.zst',
    'evade_l': '999FA/W0/AB_999FA_W0_EvasionL.bfres.zst',
    'evade_r': '999FA/W0/AB_999FA_W0_EvasionR.bfres.zst',
    'jump':    '999FG/W0/AB_999FG_W0_Jump.bfres.zst',
    'land':    '999FG/W0/AB_999FG_W0_Land.bfres.zst',
}
FRAMES_PER_CLIP = 4        # sampled poses per clip, incl. first and last-1
LEG_PREFIX = tuple('Jnt_%s_%s' % (s, k) for s in 'LR'
                   for k in ('Leg', 'Knee', 'Foot', 'Toe', 'Hip'))

CH_TO_FIELD = {0: 0, 1: 1, 2: 2,          # scale xyz -> srt[0:3]
               4: 7, 5: 8, 6: 9,          # trans xyz -> srt[7:10]
               8: 3, 9: 4, 10: 5}         # rot euler  -> srt[3:6]
COEFF_FMT = {1: '<f4', 2: '<f4', 5: '<i2', 6: '<i2', 9: '<i1', 10: '<i1'}


def _lstr(buf, off):
    n = struct.unpack_from('<H', buf, off)[0]
    if not 0 < n < 256:
        raise ValueError(f'bad string at {off:#x}')
    return buf[off + 2:off + 2 + n].decode()


def _keys(buf, off, n, store, frames):
    """Key indices: u8 frame numbers, or u16 ticks = frame x32 (odd stores)."""
    k = np.frombuffer(buf, '<u2' if store & 1 else '<u1', n, off).astype(np.float64)
    if store & 1:
        k /= 32.
    if len(k) and ((np.diff(k) <= 0).any() or k[-1] > frames + 1):
        raise ValueError(f'non-monotonic/out-of-range key indices at {off:#x}')
    return k


class Clip:
    """Parsed FSKA: frame count + per-bone quantized cubic channels."""

    def __init__(self, path):
        path = Path(path)
        raw = g.zstd.decompress(path.read_bytes()) if path.suffix == '.zst' \
            else path.read_bytes()
        fs = struct.unpack_from('<q', raw, 0x58)[0]
        if not (0 < fs < len(raw)) or raw[fs:fs + 4] != b'FSKA':
            raise ValueError(f'{path.name}: no FSKA section at {fs:#x}')
        self.frames, self.ncurves, _baked, self.nbones = \
            struct.unpack_from('<4I', raw, fs + 0x40)
        recs = struct.unpack_from('<q', raw, fs + 0x28)[0]
        if not (0 < recs < len(raw)):
            raise ValueError(f'{path.name}: bad bone record array {recs:#x}')
        self.bones = {}
        total = 0
        for i in range(self.nbones):
            r = recs + i * 0x38
            name = _lstr(raw, struct.unpack_from('<q', raw, r)[0])
            pk, srt_off = struct.unpack_from('<2q', raw, r + 8)
            srt = np.frombuffer(raw, '<f4', 10, srt_off).astype(np.float64)
            cnt = raw[r + 0x2E]
            total += cnt
            ch = {}
            for c in range(cnt):
                keys, vals = struct.unpack_from('<2q', raw, pk + c * 0x30)
                info, d, _z, _nf, p0, p1 = \
                    struct.unpack_from('<3If2f', raw, pk + c * 0x30 + 0x10)
                n, store = info >> 16, info & 0xffff
                if n == 0 or d % 4 or d // 4 not in CH_TO_FIELD:
                    raise ValueError(f'{path.name}:{name} invalid animation channel {d} ({n} keys)')
                fmt = COEFF_FMT.get(store)
                if fmt is None:
                    raise ValueError(f'{path.name}:{name} ch{d}: '
                                     f'unknown curve storage {store}')
                co = np.frombuffer(raw, fmt, 4 * n, vals) \
                    .astype(np.float64).reshape(n, 4)
                ch[d // 4] = (_keys(raw, keys, n, store, self.frames), co, p0, p1)
            self.bones[name] = (srt, ch)
        if not self.bones or total != self.ncurves:
            raise ValueError(f'{path.name}: decoded {total} curves over '
                             f'{len(self.bones)} bones, header says {self.ncurves}')

    def channel(self, name, ch, f):
        """Interpolated channel value at (fractional) frame f."""
        srt, channels = self.bones[name]
        cv = channels.get(ch)
        if cv is None:
            return float(srt[CH_TO_FIELD[ch]])
        k, co, p0, p1 = cv
        i = int(np.searchsorted(k, f, side='right')) - 1
        i = max(i, 0)
        if i >= len(k) - 1:
            c = co[-1, 0]
        else:
            u = (f - k[i]) / (k[i + 1] - k[i])
            c = co[i, 0] + u * (co[i, 1] + u * (co[i, 2] + u * co[i, 3]))
        return float(p1 + p0 * c)


def _euler_mat(e):
    cx, cy, cz = np.cos(e)
    sx, sy, sz = np.sin(e)
    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return rz @ ry @ rx


def _srt_mat(v):
    m = np.eye(4)
    m[:3, :3] = _euler_mat(v[3:6]) * v[0:3]
    m[:3, 3] = v[7:10]
    return m


def local_pose(clip, name, frame):
    """4x4 local SRT of `name` at (fractional) `frame`; metres/radians."""
    srt, channels = clip.bones[name]
    v = srt.copy()
    for ch in channels:
        v[CH_TO_FIELD[ch]] = clip.channel(name, ch, frame)
    return _srt_mat(v)


class Skel:
    """Host skeleton: names, parents, bind locals/globals, inverse binds.

    invbind[name] is the file's stored inverse-bind matrix B^-1 (4x4), so the
    skin matrix for a sampled global G is K = G @ invbind[name].
    bind_err[name] = metres the bone's own local deviates from a chain
    consistent with the stored binds (0 = consistent; nonzero on authored
    accessory skeletons where a bone's local was left identity and the clip
    is expected to drive it).
    """
    def __init__(self, buf):
        fmdl = struct.unpack_from('<Q', buf, 0x28)[0]
        fskl = struct.unpack_from('<Q', buf, fmdl + 0x18)[0]
        ba, m2b_arr, inv_arr = struct.unpack_from('<3Q', buf, fskl + 0x10)
        bc, sc, rc = struct.unpack_from('<HHH', buf, fskl + 0x38)
        self.names = [_lstr(buf, struct.unpack_from('<Q', buf, ba + i * 0x60)[0])
                      for i in range(bc)]
        self.idx = {n: i for i, n in enumerate(self.names)}
        self.parents = np.ndarray((bc,), '<i2', buf, ba + 42,
                                  strides=(0x60,)).astype(np.int64)
        self.palette = list(struct.unpack_from(f'<{sc + rc}H', buf, m2b_arr))[:sc]
        # Bone record at stride 0x60; SRT fields at +0x30:
        #   [? ?][scale xyz][rot euler xyz][?][trans xyz]
        f = np.ndarray((bc, 12), '<f4', buf, ba + 0x30,
                       strides=(0x60, 4)).astype(np.float64)
        srt = np.empty((bc, 10))
        srt[:, 0:3], srt[:, 3:6], srt[:, 7:10] = f[:, 2:5], f[:, 5:8], f[:, 9:12]
        srt[:, 6] = 1.
        self.locals = np.stack([_srt_mat(v) for v in srt])
        self.rest = self._globals(self.locals)
        self.invbind = {}
        for j, k in enumerate(self.palette):
            m = np.eye(4)
            m[:3] = np.frombuffer(buf, '<f4', 12, inv_arr + 48 * j).reshape(3, 4)
            self.invbind[self.names[k]] = m        # stored inverse bind, B^-1
        # Diagnostic: deviation of each palette bone's OWN local against the
        # global implied by its parent's stored bind (isolates the bone at
        # fault from inherited error).
        self.bind_err = {}
        for j, k in enumerate(self.palette):
            nm, p = self.names[k], int(self.parents[k])
            if p >= 0 and self.names[p] in self.invbind:
                pg = np.linalg.inv(self.invbind[self.names[p]])
            else:
                pg = self.rest[p] if p >= 0 else np.eye(4)
            expect = pg @ self.locals[k]
            err = expect[:3, 3] - np.linalg.inv(self.invbind[nm])[:3, 3]
            self.bind_err[nm] = float(np.linalg.norm(err))

    def _globals(self, locals_):
        out = np.empty_like(locals_)
        for i in range(len(self.names)):
            p = int(self.parents[i])
            out[i] = out[p] @ locals_[i] if p >= 0 else locals_[i]
        return out


def skeleton(raw):
    return Skel(raw)


def load_clip(path):
    """Clip from a path; relative paths resolve under Animation/AB."""
    path = Path(path)
    if not path.is_file():
        path = ANIM_ROOT / path
    return Clip(path)


def _as_skel(skel_or_raw):
    return skel_or_raw if isinstance(skel_or_raw, Skel) else skeleton(skel_or_raw)


def _as_clip(clip):
    return clip if isinstance(clip, Clip) else load_clip(clip)


def sample(skel_or_raw, clip, frame):
    """Sample `clip` at `frame` on the skeleton (Skel or decompressed CD bytes).

    Returns {'names','parents','rest','pose'}: full-skeleton name list, parent
    indices (-1 root), (N,4,4) bind globals and (N,4,4) sampled globals.
    Bones without a clip channel keep their bind local; clip-only bones that
    the model lacks are skipped.
    """
    sk = _as_skel(skel_or_raw)
    clip = _as_clip(clip)
    locals_ = np.array(sk.locals, copy=True)
    for i, nm in enumerate(sk.names):
        if nm in clip.bones:
            locals_[i] = local_pose(clip, nm, frame)
    return {'names': sk.names, 'parents': sk.parents.copy(), 'rest': sk.rest,
            'pose': sk._globals(locals_)}


def rig_data(skel_raw, clip, frames):
    """Batched sample(); keys match blender_rig.build_scene's rig.npz."""
    clip = _as_clip(clip)
    frames = [float(f) for f in frames]
    if not frames:
        raise ValueError('rig_data needs at least one frame')
    sk = _as_skel(skel_raw)
    poses = np.stack([sample(sk, clip, frame)['pose'] for frame in frames])
    return {'names': np.asarray(sk.names), 'parents': sk.parents, 'rest': sk.rest,
            'poses': poses, 'frames': np.asarray(frames, np.int32)}


def skin(p, j, w, K):
    """Linear-blend skin `p` (bind space): K is (B,4,4) palette-ordered G @ B^-1."""
    hom = np.concatenate([p, np.ones((len(p), 1))], axis=1)
    return np.einsum('vk,vkij,vj->vi', w, K[j], hom)[:, :3]


# ---------------------------------------------------------------- gate ----



def _clip_frames(clip):
    picks = np.linspace(0, clip.frames - 1, min(FRAMES_PER_CLIP, clip.frames))
    return sorted({int(round(f)) for f in picks})


class _Lod:
    """One packed LOD prepared once: geometry, edges, seam twins, active joints."""

    def __init__(self, data, sk):
        self.p = data['p'].astype(np.float64)
        pal = [str(n) for n in data['palette']]
        a, b = edges(data['f'])
        self.ea, self.eb = a, b
        self.rest = np.linalg.norm(self.p[a] - self.p[b], axis=1)
        self.live = self.rest > 1e-6
        # Vertices sharing one rest position; q - q[twin] = separation posed.
        _, self.twin, self.twin_ids = np.unique(
            self.p, axis=0, return_index=True, return_inverse=True)
        # Only palette entries actually weighted get resolved into the skeleton.
        self.active = np.unique(data['j'][data['w'] > 0])
        names = [pal[i] for i in self.active]
        missing = [n for n in names if n not in sk.idx]
        if missing:
            raise ValueError(f'weighted joints absent from skeleton: {missing}')
        self.sk_idx = np.array([sk.idx[n] for n in names])
        self.ib = np.stack([sk.invbind[n] for n in names])
        remap = np.full(len(pal), -1, np.int64)
        remap[self.active] = np.arange(len(self.active))
        self.j = remap[data['j']]
        self.w = data['w'].astype(np.float64)
        legmask = np.array([n.startswith(LEG_PREFIX) for n in names])
        self.legw = np.sum(self.w * legmask[self.j].clip(0), axis=1)

    def strain(self, q):
        cur = np.linalg.norm(q[self.ea] - q[self.eb], axis=1)
        return float(np.abs(cur[self.live] / self.rest[self.live] - 1).max())

    def seam_gap(self, q):
        return float(np.linalg.norm(q - q[self.twin[self.twin_ids]], axis=1).max())


def _probe_clip(lod, poses, level, clipname, frames, failures):
    """All sampled frames for one LOD+clip; poses computed once per clip."""
    rows, moved_max, worst_strain, worst_gap = [], 0., None, 0.
    for fr, pose in zip(frames, poses):
        q = skin(lod.p, lod.j, lod.w, pose[lod.sk_idx] @ lod.ib)
        row = {'frame': int(fr)}
        if not np.isfinite(q).all():
            failures.append(f'LOD{level} {clipname} f{fr}: nonfinite posed positions')
            row['finite'] = False
            rows.append(row)
            continue
        moved = float((np.linalg.norm(q - lod.p, axis=1) * (lod.legw > 0)).max())
        gap = 1000 * lod.seam_gap(q)
        strain = _pct(lod.strain(q))
        moved_max = max(moved_max, moved)
        worst_gap = max(worst_gap, gap)
        worst_strain = strain if worst_strain is None else max(worst_strain, strain)
        row.update(finite=True, leg_displaced_mm=_f(1000 * moved),
                   seam_gap_mm=_f(gap), strain_pct=strain)
        if gap > SEAM_GAP_LIMIT_MM:
            failures.append(f'LOD{level} {clipname} f{fr}: seam gap '
                            f'{gap:.3f} mm exceeds {SEAM_GAP_LIMIT_MM} mm')
        rows.append(row)
    return {'lod': level, 'frames': rows,
            'leg_displaced_mm': _f(1000 * moved_max),
            'seam_gap_mm': _f(worst_gap), 'strain_pct': worst_strain}


def _clip_motion_verdict(lods_per_clip, failures, review):
    for clipname, lods in lods_per_clip.items():
        moved = [l['leg_displaced_mm'] for l in lods
                 if l['leg_displaced_mm'] is not None]
        if moved and not any(moved):
            review.append(f'{clipname}: no leg-weighted garment motion in any LOD')


def _compare_clips(cur, base, clipname, review):
    for lod, ref in zip(cur, base):
        a, b = lod.get('strain_pct'), ref.get('strain_pct')
        if a is None or b is None:
            continue
        lod['baseline_strain_pct'] = b
        if a > b * (1 + STRAIN_REVIEW_REL) and a - b > STRAIN_REVIEW_ABS_PCT:
            review.append(f'{clipname} LOD{lod["lod"]} strain {a:.2f}% '
                          f'over baseline {b:.2f}%')


def _load(root, code, ac):
    raw = g.zstd.decompress((root / f'Character/AC/{ac}/AC_{ac}.bfres.zst').read_bytes())
    host = g.zstd.decompress((root / f'Character/CD/{code}/CD_{code}.bfres.zst').read_bytes())
    return raw, host


def _seal(report):
    report['ok'] = not report['failures']
    return report


def run(code, root, baseline_root=None):
    """Gate one packed garment under real clips. Returns the JSON-safe report."""
    code, root = str(code), Path(root)
    report = {'code': code, 'accessory': None, 'ok': False,
              'failures': [], 'review': [],
              'limits': {'lods': 5, 'frames_per_clip': FRAMES_PER_CLIP,
                         'seam_gap_mm': SEAM_GAP_LIMIT_MM,
                         'motion_min_m': MOTION_MIN,
                         'strain_review_rel': STRAIN_REVIEW_REL,
                         'strain_review_abs_pct': STRAIN_REVIEW_ABS_PCT},
              'clips': {}, 'lods': {}, 'baseline_compared': False}
    failures, review = report['failures'], report['review']
    mid = 'CD_' + code
    if mid not in g.PERSONAL - g.NATIVE:
        failures.append(f'no fitted accessory is routed for CD_{code}')
        return _seal(report)
    ac = g.fitted._ACCESSORIES[mid]
    report['accessory'] = 'AC_' + ac
    try:
        raw, host = _load(root, code, ac)
    except (OSError, g.zstd.ZstdError) as e:
        failures.append(f'unreadable garment files under {root}: {e}')
        return _seal(report)
    try:
        sk = skeleton(raw)
        sk_host = skeleton(host)
    except (struct.error, ValueError, IndexError) as e:
        failures.append(f'skeleton unreadable: {e}')
        return _seal(report)
    # The accessory skins on its own skeleton; bones shared with the host CD
    # must carry matching binds or the garment floats off the body in-game.
    shared = [n for n in sk.names if n in sk_host.invbind and n in sk.invbind]
    host_dev = [float(np.linalg.norm(np.linalg.inv(sk.invbind[n])[:3, 3] -
                    np.linalg.inv(sk_host.invbind[n])[:3, 3])) for n in shared]
    worst = max(host_dev) if host_dev else 0.
    report['host_bind_dev_mm'] = _f(1000 * worst)
    if 1000 * worst > SEAM_GAP_LIMIT_MM:
        review.append(f'host/accessory bind positions differ up to '
                      f'{1000 * worst:.2f} mm')
    report['bind_err_mm'] = {n: round(1000 * e, 3)
                             for n, e in sk.bind_err.items() if e > 1e-3}
    # Each clip is sampled once per frame and reused across all five LODs.
    clip_objs, clip_poses = {}, {}
    for key, rel in CLIPS.items():
        try:
            clip = load_clip(rel)
        except (OSError, ValueError, struct.error) as e:
            failures.append(f'clip {key}: unreadable {rel}: {e}')
            continue
        frames = _clip_frames(clip)
        poses = [sample(sk, clip, fr)['pose'] for fr in frames]
        clip_objs[key], clip_poses[key] = clip, poses
        feet = [sk.idx[n] for n in ('Jnt_L_Foot', 'Jnt_R_Foot') if n in sk.idx]
        travel = max((np.linalg.norm(pose[i][:3, 3] - sk.rest[i][:3, 3])
                      for pose in poses for i in feet), default=0.)
        loose = [n for n, e in sk.bind_err.items()
                 if e > 1e-3 and n not in clip.bones]
        if loose:
            review.append(f'{key}: unanimated bones with inconsistent locals: '
                          f'{loose}')
        report['clips'][key] = {'file': rel, 'frames': clip.frames,
                                'bones': len(clip.bones),
                                'foot_travel_mm': _f(1000 * travel),
                                'sampled': frames}
        if travel <= 0:
            failures.append(f'clip {key}: feet never leave bind pose '
                            f'(rig not driven?)')
    if failures:
        return _seal(report)
    try:
        lods = [_Lod(mesh(raw, level), sk) for level in range(5)]
    except (ValueError, KeyError) as e:
        failures.append(f'LOD preparation failed: {e}')
        return _seal(report)
    lods_per_clip = {k: [] for k in clip_objs}
    for key, clip in clip_objs.items():
        for level, lod in enumerate(lods):
            lods_per_clip[key].append(
                _probe_clip(lod, clip_poses[key], level, key,
                            _clip_frames(clip), failures))
    report['lods'] = lods_per_clip
    _clip_motion_verdict(lods_per_clip, failures, review)
    if baseline_root is not None and not failures:
        try:
            braw, _bh = _load(Path(baseline_root), code, ac)
            bsk = skeleton(braw)          # baseline garment's own skeleton
            blods = [_Lod(mesh(braw, level), bsk) for level in range(5)]
            errors = []
            for key, clip in clip_objs.items():
                bposes = [sample(bsk, clip, fr)['pose']
                          for fr in _clip_frames(clip)]
                base = [_probe_clip(blods[level], bposes, level, key,
                                    _clip_frames(clip), errors)
                        for level in range(5)]
                _compare_clips(lods_per_clip[key], base, key, review)
            if errors:
                failures.extend('Invalid baseline: ' + e for e in errors)
            else:
                report['baseline_compared'] = True
        except (OSError, g.zstd.ZstdError, struct.error, ValueError) as e:
            failures.append(f'baseline load failed: {e}')
    return _seal(report)


def main(argv):
    if len(argv) < 2:
        print(__doc__.strip().splitlines()[0])
        return 2
    report = run(argv[1],
                 Path(argv[2]) if len(argv) > 2 else
                 Path.home() / 'Games/fefw-recomp/mods/Z_FemaleGlamour/romfs',
                 Path(argv[3]) if len(argv) > 3 else None)
    print(json.dumps(report, indent=2))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv))
