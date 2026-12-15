"""Encode RGBA from stdin with the portrait environment's BC7 encoder."""
import sys

import ispc_texcomp as bc
import numpy as np
from PIL import Image


def encode(width, height, levels):
    source = Image.frombytes('RGBA',(width,height),sys.stdin.buffer.read())
    settings = bc.BC7EncSettings.from_profile('alpha_basic')
    for level in range(levels):
        w,h = max(1,width>>level),max(1,height>>level)
        mip = source.resize((w,h),Image.Resampling.LANCZOS) if level else source
        if w%4 or h%4:
            pixels = np.pad(np.asarray(mip),((0,-h%4),(0,-w%4),(0,0)),mode='edge')
            mip = Image.fromarray(pixels)
        surface = bc.RGBASurface(mip.tobytes(),*mip.size)
        sys.stdout.buffer.write(bc.compress_blocks_bc7(surface,settings))


if __name__ == '__main__':
    encode(*map(int,sys.argv[1:]))
