"""Assemble model-space, Y-up NPZ meshes and sampled poses in Blender 4.5."""
from pathlib import Path

import bpy
from mathutils import Matrix
import numpy as np


def _armature(names, parents, rest):
    data = bpy.data.armatures.new("Rig")
    rig = bpy.data.objects.new("Rig", data)
    bpy.context.scene.collection.objects.link(rig)
    bpy.context.view_layer.objects.active = rig
    rig.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    try:
        bones = [data.edit_bones.new(name) for name in names]
        for bone, parent, bind in zip(bones, parents, rest):
            if parent != -1:
                bone.parent = bones[parent]
            # A display length only: changing it to aim at the next joint would
            # lose the source joint axes (including roll and branching joints).
            bone.tail = (0, .05, 0)
            bone.matrix = Matrix.LocRotScale(bind.translation, bind.to_quaternion(), None)
    finally:
        bpy.ops.object.mode_set(mode='OBJECT')
    return rig


def _action(rig, names, parents, rest, poses, frames):
    if not len(frames):
        return
    action = bpy.data.actions.new("Sampled poses")
    slot = action.slots.new('OBJECT', rig.name)
    animation = rig.animation_data_create()
    animation.action, animation.action_slot = action, slot
    bag = action.layers.new("Poses").strips.new(type='KEYFRAME').channelbag(slot, ensure=True)

    # B is Blender's rigid bind frame. Target pose P R^-1 B gives the same
    # skin matrix P R^-1 even when a source bind R carries non-unit scale.
    bind = [rig.data.bones[name].matrix_local.copy() for name in names]
    offsets = [r.inverted() @ b for r, b in zip(rest, bind)]
    into_local = [b.inverted() @ bind[p] if p != -1 else b.inverted()
                  for b, p in zip(bind, parents)]
    channels = np.empty((len(names), 10, len(frames)), 'f')
    previous = [None] * len(names)
    for k, sample in enumerate(poses):
        target = [Matrix(p) @ offset for p, offset in zip(sample, offsets)]
        for i, parent in enumerate(parents):
            local = into_local[i]
            if parent != -1:
                local = local @ target[parent].inverted()
            basis = local @ target[i]
            loc, rot, scale = basis.decompose()
            if not np.allclose(Matrix.LocRotScale(loc, rot, scale), basis, atol=2e-5):
                raise ValueError(f"Frame {frames[k]}: {names[i]} has non-TRS local motion")
            if previous[i] is not None:
                rot.make_compatible(previous[i])
            previous[i] = rot
            channels[i, :, k] = (*loc, *rot, *scale)

    for name, values in zip(names, channels):
        bone = rig.pose.bones[name]
        for prop, components in (('location', values[:3]), ('rotation_quaternion', values[3:7]),
                                 ('scale', values[7:])):
            for axis, samples in enumerate(components):
                curve = bag.fcurves.new(bone.path_from_id(prop), index=axis)
                keys = curve.keyframe_points
                keys.add(len(frames))
                keys.foreach_set('co', np.column_stack((frames, samples)).astype('f').ravel())
                for key in keys:
                    key.interpolation = 'LINEAR'
                curve.update()
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = int(min(frames)), int(max(frames))
    scene.frame_set(int(frames[0]))


def _material(stem, maps):
    mat = bpy.data.materials.new(stem)
    mat.use_nodes = True
    nodes, link = mat.node_tree.nodes, mat.node_tree.links.new
    bsdf = nodes.get('Principled BSDF')
    for suffix in ('BC', 'NM', 'MU'):
        path = maps / f'{stem}_{suffix}.png'
        if not path.is_file():
            continue
        tex = nodes.new('ShaderNodeTexImage')
        tex.label = suffix
        tex.image = bpy.data.images.load(str(path), check_existing=True)
        if suffix == 'BC':
            link(tex.outputs['Color'], bsdf.inputs['Base Color'])
            link(tex.outputs['Alpha'], bsdf.inputs['Alpha'])
            continue
        tex.image.colorspace_settings.name = 'Non-Color'
        tex.image.alpha_mode = 'CHANNEL_PACKED'
        rgb = nodes.new('ShaderNodeSeparateColor')
        link(tex.outputs['Color'], rgb.inputs['Color'])
        if suffix == 'NM':
            # Source normal is N + du*T - dv*B. Flipping V below flips B,
            # so R and A map directly to tangent X and Y. Blue=1 encodes +Z.
            packed = nodes.new('ShaderNodeCombineXYZ')
            link(rgb.outputs['Red'], packed.inputs['X'])
            link(tex.outputs['Alpha'], packed.inputs['Y'])
            packed.inputs['Z'].default_value = 1
            normal = nodes.new('ShaderNodeNormalMap')
            link(packed.outputs[0], normal.inputs['Color'])
            link(normal.outputs['Normal'], bsdf.inputs['Normal'])
        else:
            rough = nodes.new('ShaderNodeMath')
            rough.operation = 'SUBTRACT'
            rough.inputs[0].default_value = 1
            link(rgb.outputs['Green'], rough.inputs[1])
            link(rough.outputs[0], bsdf.inputs['Roughness'])
    return mat


def _part(path, maps, rig):
    stem = path.stem
    with np.load(path) as part:
        mesh = bpy.data.meshes.new(stem)
        mesh.from_pydata(part['p'].tolist(), [], part['f'].tolist(), shade_flat=False)
        mesh.update()
        mesh.normals_split_custom_set_from_vertices(part['n'].tolist())
        uv = part['uv'][part['f']].astype('f')
        uv[..., 1] = 1 - uv[..., 1]
        mesh.uv_layers.new(name="UVMap").uv.foreach_set('vector', uv.ravel())
        obj = bpy.data.objects.new(stem, mesh)
        bpy.context.scene.collection.objects.link(obj)
        groups = [obj.vertex_groups.new(name=str(name)) for name in part['palette']]
        j, w = part['j'], part['w']
        for slot in np.unique(j[w > 0]):
            if groups[slot].name not in rig.data.bones:
                raise ValueError(f'{stem}: no bone named {groups[slot].name}')
        for vertex, (joints, weights) in enumerate(zip(j, w)):
            for slot, weight in zip(joints, weights):
                if weight > 0:
                    groups[slot].add([vertex], float(weight), 'ADD')
    mesh.materials.append(_material(stem, maps))
    obj.parent = rig
    obj.modifiers.new('Skin', 'ARMATURE').object = rig
    if stem.startswith('Body'):
        obj.modifiers.new('Collision', 'COLLISION')


def build_scene(work: Path) -> bpy.types.Object:
    """Append one rig with its skinned parts; input matrices act on column vectors."""
    work = work.resolve()
    with np.load(work / 'rig.npz') as src:
        names, parents = src['names'].tolist(), src['parents']
        rest = [Matrix(m) for m in src['rest']]
        rig = _armature(names, parents, rest)
        _action(rig, names, parents, rest, src['poses'], src['frames'])
    for path in sorted((work / 'parts').glob('*.npz')):
        _part(path, work / 'maps', rig)
    return rig
