"""Dress-island rules. Heights refer to the original, unpitched character mesh."""
from compression import zstd
from functools import cache

import numpy as np

# Median albedo at the bottom of each retained leg surface, before lighting.
CONTINUE = {
    'CD_022': (49,42,45), 'CD_022x': (48,42,45), 'CD_022e': (48,42,45),
    'CD_022y': (57,50,55), 'CD_023': (8,8,11), 'CD_023q': (8,8,11),
    'CD_024y': (245,239,224), 'CD_033y': (38,41,72),
    'CD_037y': (195,176,202),
}


@cache
def uses_make(root, mid):
    kind, code = mid.split('_')
    path = root / 'Character' / kind / code / f'{mid}.matb.zst'
    return b'Skin_Make\0' in zstd.decompress(path.read_bytes())


# Real stocking/legging or tall greave surfaces, not just a shadow or gradient.
SOCK_MODELS = {
    'CD_022', 'CD_022e', 'CD_022x', 'CD_022y', 'CD_023', 'CD_023q',
    'CD_024', 'CD_024y', 'CD_025y', 'CD_027', 'CD_027y',
    'CD_033y', 'CD_034', 'CD_034y', 'CD_037', 'CD_037y', 'CD_039y', 'CD_044',
    'CD_044y', 'CD_048', 'CD_048y', 'CD_049y', 'CD_052', 'CD_090y', 'CD_098',
    'CD_163', 'CD_351v', 'CD_375a', 'CD_375b',
    'CD_036', 'CD_036y', 'CD_041', 'CD_054', 'CD_054y', 'CD_093y', 'CD_107', 'CD_107q',
    'CD_092', 'CD_092y', 'CD_099', 'CD_099y', 'CD_114', 'CD_114y',
}


# Some costumes omit the entire shin inside a stack of ornamental bands.
# Close these with an actual tall boot before removing the segmented pieces.
TALL = {'CD_039', 'CD_049y', 'CD_098', 'CD_351v', 'CD_027y', 'CD_044'}


def classify(mid, shape_name, points, names):
    """Keep the shaft where it replaces skin. Never discard a whole leg."""
    lo, hi = points.min(axis=0), points.max(axis=0)
    if lo[1] > .72:
        return None
    width, height, depth = hi-lo
    if lo[0] <= .009 and hi[0] >= -.009 or width > .185:
        return None
    if not any('Leg' in b or 'Knee' in b or 'Foot' in b or 'Toe' in b for b in names):
        return None
    if any('Cloth' in b or 'Sk_' in b for b in names):
        return None
    if mid in ('CD_093', 'CD_097y') and hi[1] < .46:
        return 'drop'
    if mid in ('CD_092','CD_099','CD_114') and lo[1] < .19 and hi[1] < .46:
        return 'join' if hi[1] > .30 else 'drop'
    if mid in ('CD_092y','CD_099y') and hi[1] < .49 and lo[1] < .2:
        return 'join'
    if mid in ('CD_054y','CD_107','CD_107q') and lo[1] < .05 and hi[1] < .30:
        return 'drop'
    # Larger X-shaped windings are single islands, not a fabric sleeve.
    # All three outfits have continuous skin underneath these pieces.
    if mid in ('CD_023y', 'CD_031', 'CD_031y') and hi[1] < .47:
        return 'drop'
    if mid == 'CD_044' and lo[1] > .49 and hi[1] < .80:
        return 'drop'
    if 'Shadow' in shape_name:
        # Remove detached band shadows but leave the main limb silhouette.
        if height < .105 and hi[1] < .72 and any('Leg2' in b for b in names):
            return 'drop'
        return None
    if mid == 'CD_098' and hi[1] > .49:
        # An integrated boot-and-knee panel occupies the gap between the
        # ankle and upper fabric; retain its upper end under the new shaft.
        if lo[1] < .1:
            return 'join'
        if lo[1] > .53 and height < .05:
            return 'drop'
        if lo[1] > .40:
            return 'keep'
    if mid in ('CD_027y', 'CD_039', 'CD_098') and lo[1] < .47 and hi[1] < .61:
        # The knee is present in Body here; the separate plate would protrude.
        return 'drop'
    if mid in TALL and hi[1] <= .445:
        return 'drop'
    if mid in ('CD_024', 'CD_050') and hi[1] <= .43:
        return 'drop'
    if mid == 'CD_044' and lo[1] < .46 and hi[1] < .49:
        return 'drop'
    foot = any('Foot' in b or 'Toe' in b for b in names)
    if foot:
        # These islands include both original footwear and a long stocking.
        # The upper part must meet the replacement boot inside its shaft.
        if mid in SOCK_MODELS and hi[1] > .30:
            return 'join'
        if hi[1] <= .32 and lo[1] < .12:
            return 'drop'
        return None
    if mid == 'CD_037' and hi[1] < .39:
        return 'drop'
    # Detached thin shells are footwear remnants only while their dominant
    # bones are shin-or-lower. Thigh-driven pieces this size are costume trim
    # (BD_228 tassel ends, CD_375 jester edge liners), not ankle wraps.
    if (hi[1] < .72 and depth < .22
            and not any('Leg1' in b or 'Knee' in b or 'Hip' in b for b in names)
            and (height < .105 or (height < .40 and min(width,depth) < .030))):
        return 'drop'
    if mid in SOCK_MODELS and height >= .105:
        return 'keep'
    return None
