"""Lined panels for Blender authors. No BFRES or game data dependencies."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Z_FemaleGlamour'))
import couture_panels as cp


def _mesh(p, f, cols, rows):
    u, v = np.meshgrid(np.linspace(0, 1, cols), np.linspace(0, 1, rows))
    sheet = np.column_stack((u.ravel(), v.ravel()))
    # Distinct charts leave a strip for each return. The inset stops the
    # vertical returns collapsing onto a single texel along the edge.
    uv = np.vstack((sheet * (.96, .45) + (.02, .02),
                    sheet * (.92, .41) + (.04, .55)))
    return dict(p=p.astype('f'), n=cp._normals(p, f).astype('f'),
                uv=uv.astype('f'), f=f.astype('i'))


def panel(net, level, pleats=0, bulge=0):
    """Four rows of three control points, in millimetres from seam to hem."""
    cols, rows = cp._GRID[level]
    p, f = cp._lined(net, np.linspace(0, 1, cols), np.linspace(0, 1, rows), pleats, bulge)
    return _mesh(.001*p, f, cols, rows)


def shell(grid, thickness=.0016):
    """Bind all four edges of an open garment patch. Coordinates in metres."""
    grid = np.asarray(grid, float)
    rows, cols, _ = grid.shape
    p = grid.reshape(-1, 3)
    f = cp._topology(grid)
    face = f[:2*(rows-1)*(cols-1)]
    offset = (.5*thickness) * cp._normals(p, face)
    return _mesh(np.vstack((p+offset, p-offset)), f, cols, rows)
