"""Synthetic bind, pose and material checks; run inside background Blender."""
from importlib.util import find_spec
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np


@unittest.skipUnless(find_spec('bpy'), 'requires Blender 4.5')
class RigAssembly(unittest.TestCase):
    def test_sampled_model_matrices_drive_weighted_geometry(self):
        import bpy
        from mathutils import Matrix
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
        from blender_rig import build_scene

        def xform(t, axis, angle):
            return Matrix.Translation(t) @ Matrix.Rotation(angle, 4, axis)

        root = xform((.1, .4, -.2), 'Y', .35)
        joint = xform((.02, .12, .03), 'X', -.41)
        rest = np.array([root @ joint, root])
        # Child first, with rest roll and translation on both joints. The
        # parent rotates past 180 degrees; the child also bends and scales.
        poses = []
        for k in (0, 1, 2):
            base = xform((.1 + .03*k, .4, -.2), 'Y', .35 + 1.45*k)
            child = base @ joint @ Matrix.Rotation(.27*k, 4, 'Z')
            poses.append([child @ Matrix.Diagonal((1, 1 + .05*k, 1, 1)), base])
        poses = np.asarray(poses)
        frames = np.array([2, 6, 11])
        p = np.array([[.1,.43,-.2],[.2,.47,-.2],[.14,.57,-.2]], 'f')
        faces = np.array([[0,1,2]])
        uv = np.array([[.03,.12],[.88,.28],[.3,.98]], 'f')
        weights = np.array([[1,0,0,0],[.25,.75,0,0],[0,1,0,0]], 'f')
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            parts, maps = work/'parts', work/'maps'
            parts.mkdir()
            maps.mkdir()
            np.savez(work/'rig.npz', names=['Tip','Root'], parents=[1,-1], rest=rest,
                     poses=poses, frames=frames)
            for stem in ('BodyShell', 'Outer'):
                np.savez(parts/f'{stem}.npz', p=p, f=faces, n=[[0,0,1]]*3, uv=uv,
                         palette=['Root','Tip'], j=[[0,1,0,0]]*3, w=weights)
            for suffix in ('BC','NM','MU'):
                image = bpy.data.images.new('fixture', width=2, height=2, alpha=True)
                image.pixels[:] = [.3,.6,.4,.8] * 4
                image.filepath_raw = str(maps/f'Outer_{suffix}.png')
                image.file_format = 'PNG'
                image.save()
                bpy.data.images.remove(image)
            rig = build_scene(work)
            self.assertEqual(rig.type, 'ARMATURE')
            self.assertEqual(rig.data.bones['Tip'].parent.name, 'Root')
            self.assertIsNotNone(rig.animation_data.action)
            body, outer = sorted(rig.children, key=lambda obj: obj.name)
            self.assertEqual([m.type for m in body.modifiers], ['ARMATURE','COLLISION'])
            self.assertEqual([m.type for m in outer.modifiers], ['ARMATURE'])
            self.assertEqual(outer.modifiers[0].object, rig)
            self.assertEqual([g.name for g in outer.vertex_groups], ['Root','Tip'])
            np.testing.assert_allclose([v.vector[:] for v in outer.data.uv_layers.active.uv],
                                       np.column_stack([uv[:,0], 1-uv[:,1]]), atol=1e-6)
            for i, name in enumerate(('Tip','Root')):
                np.testing.assert_allclose(rig.data.bones[name].matrix_local, rest[i], atol=2e-6)
            coords = np.column_stack([p, np.ones(len(p))])
            for k, frame in enumerate(frames):
                bpy.context.scene.frame_set(int(frame))
                for i, name in enumerate(('Tip','Root')):
                    np.testing.assert_allclose(rig.pose.bones[name].matrix, poses[k,i], atol=2e-6)
                tip, root = (m @ np.linalg.inv(bind) @ coords.T for m,bind in zip(poses[k], rest))
                expected = root[:3].T*weights[:,:1] + tip[:3].T*weights[:,1:2]
                evaluated = outer.evaluated_get(bpy.context.evaluated_depsgraph_get())
                np.testing.assert_allclose([v.co[:] for v in evaluated.data.vertices], expected,
                                           atol=2e-6)

            tree = outer.active_material.node_tree
            bsdf = tree.nodes.get('Principled BSDF')
            def source(socket):
                return socket.links[0].from_socket
            self.assertEqual(source(bsdf.inputs['Base Color']).node.label, 'BC')
            self.assertEqual(source(bsdf.inputs['Alpha']).name, 'Alpha')
            normal = source(bsdf.inputs['Normal']).node
            xy = source(normal.inputs['Color']).node
            red = source(xy.inputs['X'])
            self.assertEqual((red.name, source(red.node.inputs[0]).node.label), ('Red', 'NM'))
            alpha = source(xy.inputs['Y'])
            self.assertEqual((alpha.name, alpha.node.image.alpha_mode), ('Alpha', 'CHANNEL_PACKED'))
            self.assertEqual(alpha.node.image.colorspace_settings.name, 'Non-Color')
            rough = source(bsdf.inputs['Roughness']).node
            self.assertEqual((rough.operation, rough.inputs[0].default_value), ('SUBTRACT', 1))
            green = source(rough.inputs[1])
            self.assertEqual((green.name, source(green.node.inputs[0]).node.label), ('Green', 'MU'))
            self.assertFalse(body.active_material.node_tree.nodes['Principled BSDF'].inputs['Normal'].is_linked)


if __name__ == '__main__':
    unittest.main(argv=[__file__])
