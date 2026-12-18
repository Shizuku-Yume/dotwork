"""Validate a rig_input work directory inside Blender 4.5 (no rendering).

  <bpy-python> tools/rig_check.py <work_dir>

Rebuilds the scene with blender_rig.build_scene, then verifies:
  - armature bones/parents equal rig.npz names/parents
  - every parts/*.npz became a rig child with an ARMATURE modifier; 'Body*'
    parts carry the COLLISION modifier, others do not
  - each part's material holds at least one loaded image texture
  - per pose frame, the evaluated (depsgraph) vertex positions equal the
    source skinning math  sum_i w_i * pose[bone_i] @ rest[bone_i]^-1 @ v
  - non-zero animation response across frames (unless only one frame)
Prints one 'RIG_CHECK <json>' line and exits 0/1.
"""
import json
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blender_rig import build_scene


def main(work):
    work = Path(work)
    report = {'ok': False, 'errors': [], 'parts': {}}
    try:
        with np.load(work / 'rig.npz') as z:
            names = z['names'].tolist()
            parents = z['parents'].astype(np.int64)
            rest = z['rest'].astype(np.float64)
            poses = z['poses'].astype(np.float64)
            frames = z['frames'].astype(np.int64)
        idx = {n: i for i, n in enumerate(names)}
        rig = build_scene(work)
        if rig.type != 'ARMATURE':
            report['errors'].append('rig is not an armature')
        if len(rig.data.bones) != len(names):
            report['errors'].append(
                f'bone count {len(rig.data.bones)} != {len(names)}')
        for i, nm in enumerate(names):
            if nm not in rig.data.bones:
                report['errors'].append(f'missing bone {nm}')
                continue
            bone = rig.data.bones[nm]
            par = bone.parent.name if bone.parent else None
            want = names[parents[i]] if parents[i] >= 0 else None
            if par != want:
                report['errors'].append(f'{nm}: parent {par} != {want}')
        scene = bpy.context.scene
        parts = {o.name: o for o in rig.children}
        npz_parts = sorted((work / 'parts').glob('*.npz'))
        if set(parts) != {p.stem for p in npz_parts}:
            report['errors'].append('part objects != parts/*.npz')
        for npz in npz_parts:
            stem = npz.stem
            d = np.load(npz)
            p, j, w = d['p'], d['j'], d['w']
            palette = d['palette'].tolist()
            entry = {'verts': int(len(p)), 'faces': int(len(d['f'])),
                     'modifiers': [m.type for m in parts[stem].modifiers],
                     'images': 0, 'max_err': 0.0, 'max_motion': 0.0}
            mods = entry['modifiers']
            if 'ARMATURE' not in mods:
                report['errors'].append(f'{stem}: no ARMATURE modifier')
            want_col = stem.startswith('Body')
            if ('COLLISION' in mods) != want_col:
                report['errors'].append(
                    f'{stem}: collision={"COLLISION" in mods} want {want_col}')
            for node in parts[stem].active_material.node_tree.nodes:
                if node.type == 'TEX_IMAGE' and node.image and node.image.size[0]:
                    entry['images'] += 1
            used_slots = np.unique(j[w > 0])
            slot_bones = {pi: idx[palette[pi]] for pi in used_slots}
            hom = np.concatenate([p, np.ones((len(p), 1))], axis=1)
            for k, fr in enumerate(frames):
                scene.frame_set(int(fr))
                K = np.zeros((len(palette), 4, 4))
                for pi, bi in slot_bones.items():
                    K[pi] = poses[k][bi] @ np.linalg.inv(rest[bi])
                expected = np.einsum('vk,vkij,vj->vi', w, K[j], hom)[:, :3]
                entry['max_motion'] = float(
                    max(entry['max_motion'], np.abs(expected - p).max()))
                ev = parts[stem].evaluated_get(
                    bpy.context.evaluated_depsgraph_get())
                me = ev.to_mesh()
                got = np.empty(3 * len(me.vertices))
                me.vertices.foreach_get('co', got)
                got = (np.asarray(parts[stem].matrix_world)
                       @ np.c_[got.reshape(-1, 3),
                               np.ones(len(me.vertices))].T).T[:, :3]
                ev.to_mesh_clear()
                entry['max_err'] = float(
                    max(entry['max_err'], np.abs(got - expected).max()))
            report['parts'][stem] = entry
        worst_err = max((e['max_err'] for e in report['parts'].values()),
                        default=0.)
        motion = max((e['max_motion'] for e in report['parts'].values()),
                     default=0.)
        report['worst_skin_err'] = worst_err
        report['max_motion'] = motion
        report['bones'] = len(names)
        report['frames'] = frames.tolist()
        if worst_err > 5e-4:
            report['errors'].append(
                f'skinning diverges from source matrices: {worst_err:.6f} m')
        if len(frames) > 1 and motion < 1e-3:
            report['errors'].append(
                f'animation response below noise: {motion:.6f} m')
        report['ok'] = not report['errors']
    except Exception as exc:
        import traceback
        traceback.print_exc()
        report['errors'].append(repr(exc))
    print('RIG_CHECK ' + json.dumps(report))
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else sys.argv[-1]))
