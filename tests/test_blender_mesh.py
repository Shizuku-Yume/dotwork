"""Run with the bpy interpreter; the normal generator environment needs no Blender."""
from importlib.util import find_spec
from pathlib import Path
import sys
import unittest

import numpy as np


@unittest.skipUnless(find_spec('bpy'), 'requires the bpy interpreter')
class CurvedSeam(unittest.TestCase):
    def test_diagonal_interpolates_both_bones_and_uv(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
        from blender_mesh import import_mesh, refine, export_mesh
        p = np.array([[-.02,0,0],[.02,0,0],[.02,.02,0],[-.02,.02,0]], 'f')
        n = np.array([[-.2,0,.98],[.2,0,.98],[.2,0,.98],[-.2,0,.98]], 'f')
        n /= np.linalg.norm(n,axis=1,keepdims=True)
        data = dict(p=p,n=n,f=np.array([[0,1,2],[2,3,0]]),
                    uv=np.array([[0,0],[1,0],[1,1],[0,1]],'f'),
                    palette=np.array(['Hip','Leg']),j=np.array([[0,1,0,0]]*4,'u1'),
                    w=np.array([[1,0,0,0],[1,0,0,0],[0,1,0,0],[0,1,0,0]],'f'))
        obj,bm = import_mesh(data)
        try:
            refine(bm,1)
            mesh = export_mesh(obj,bm,data)
        finally:
            bm.free()
        np.testing.assert_allclose(mesh['uv'][-1],[.5,.5])
        weights = np.bincount(mesh['j'][-1],mesh['w'][-1])
        np.testing.assert_allclose(weights,[.5,.5])
        np.testing.assert_array_equal(mesh['p'][:4],p)
        self.assertGreater(mesh['p'][-1,2],0)
        self.assertTrue((mesh['f']==4).any(axis=1).all())
        self.assertEqual(len(mesh['f']),4)


if __name__ == '__main__':
    unittest.main()
