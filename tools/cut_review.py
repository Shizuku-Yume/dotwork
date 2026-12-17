"""Compare cuts, not pigment: packed outer layers only, same camera and scale."""
from compression import zstd
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import ac_mesh


def silhouette(p, f):
    # A front and a rear orthographic mask are identical up to reflection.
    # Use a diagonal instead, so a front flap and a rear tail differ.
    size = 256
    plate = Image.new('1', (3*size, size))
    y = np.rint((1.60 - p[:,1])*size/1.65).astype(int)
    for column, theta in enumerate((0, np.pi/4, np.pi/2)):
        x = p[:,0]*np.cos(theta) + p[:,2]*np.sin(theta)
        x = np.rint(size*(.5 + x/1.65)).astype(int)
        mask = Image.new('1', (size,size))
        draw = ImageDraw.Draw(mask)
        for points in np.column_stack((x,y))[f].reshape(-1,6).tolist():
            draw.polygon(points,fill=1)
        plate.paste(mask,(column*size,0))
    return np.asarray(plate)


def score(a, b):
    return np.count_nonzero(a & b) / np.count_nonzero(a | b)


def compare(candidates, baseline, work):
    """Keep both the same-code reference and the closest other design."""
    peers = baseline | candidates
    results = {}
    for code, current in candidates.items():
        same = score(current,baseline[code])
        best, nearest = max((score(current,mask),other) for other,mask in peers.items() if other!=code)
        flags = []
        if same >= .97:
            flags.append('Outline nearly unchanged from baseline; not evidence of a new cut')
        if best >= .90:
            flags.append(f'Close outline match: {nearest}; inspect panel structure')
        # Three rows: old, proposed, nearest. Keep masks unlit and texture-free.
        name = f'{code}-cuts.png'
        Image.fromarray(np.vstack((baseline[code],current,peers[nearest]))).save(work/name)
        results[code] = dict(baseline_iou=round(same,5), nearest=nearest,
                             nearest_iou=round(best,5), sheet=name, review=flags)
    return results


def read_baseline(root: Path, routes):
    result = {}
    for code,ac in routes.items():
        path = root/f'Character/AC/{ac}/AC_{ac}.bfres.zst'
        data = ac_mesh.mesh(zstd.decompress(path.read_bytes()))
        result[code] = silhouette(data['p'],data['f'])
    return result
