"""Upper-body outerwear rules, called per connected island for every LOD
including ShadowModel. True = hide the island. Heights refer to the
original, unpitched bind-pose mesh (feet at y=0, shoulders ~1.30).

Only bulky shoulder armor, feather pauldrons, one-sided dragon/charm
pauldrons and separable back cloaks are dropped. Anything covering the
shoulder, upper arm, elbow, hand, chest or neck stays: removals rely on
dominant-bone sets, so pieces fused with Arm/Elbow/Hand/Spine coverage
are never touched."""
import numpy as np

_L_TWIST, _R_TWIST = 'Jnt_L_Arm1Twist', 'Jnt_R_Arm1Twist'
_L_CLAV, _R_CLAV = 'Jnt_L_Clavicle', 'Jnt_R_Clavicle'

# Feather fans / crests ride only on twist + clavicle bones; the sleeve
# and shoulder surface they sit on is bound to Arm1/Arm2/Elbow/Spine2.
_SHOULDER_DECO = frozenset({_L_TWIST, _R_TWIST, _L_CLAV, _R_CLAV})

# CD_054y: free-hanging sleeve streamers (Gl/Hl/Il/Jl left, Gr/Hr/Ir/Jr
# right). The actual arm sleeve shares these strips but also carries
# Arm1/Arm2/Elbow dominance, so a pure-streamer subset selects only the
# dangling panels.
_STREAMERS = frozenset({
    'Jnt_L_ClothCD1__Gl_00', 'Jnt_L_ClothCD1__Hl_00',
    'Jnt_L_ClothCD1__Il_00', 'Jnt_L_ClothCD1__Jl_00',
    'Jnt_R_ClothCD1__Gr_00', 'Jnt_R_ClothCD1__Hr_00',
    'Jnt_R_ClothCD1__Ir_00', 'Jnt_R_ClothCD1__Jr_00',
})


def _mantle_cloak(names) -> bool:
    """Mantle cloak chains: ClothCD*__Mt_* strips and the C_Mant root.
    In 027y/114y every island carrying these is part of the back cloak
    (body, neck fringe, collar, hanging tails)."""
    return any('__Mt_' in b or '_Mant' in b for b in names)

def remove(code: str, name: str, points: np.ndarray, names) -> bool:
    if 'Body' in name or not names:
        return False
    hi = points.max(axis=0)

    if code == '090':
        # Asymmetric left pauldron on its own bone. `all` (not `any`) so
        # coarser LODs where a shard fuses with the sleeve stay put.
        return all('ShoulderArmor' in b for b in names)

    if code == '093':
        # Shoulder feather spray: many small twist/clavicle-bound tufts
        # reaching above the shoulder line. Sleeve trim ends below 1.28.
        return names <= _SHOULDER_DECO and hi[1] > 1.28

    if code in ('092y', '099y'):
        # The entire Keep mesh on these two costumes is the feather train.
        # The pauldrons are separate islands of Dress above a complete arm.
        if 'Keep' in name or _mantle_cloak(names):
            return True
        return names <= _SHOULDER_DECO and points[:,1].min() > 1.25 and hi[1] > 1.315

    if code == '036y':
        # The mantle cloak is its own shape; the dress keeps its own
        # sleeves, shoulder frills and collar underneath (no arm gap).
        # In the merged ShadowModel the cloak is singled out by its
        # ClothCD__Mt chains (dress frills use ClothCD1__Rl/Rr instead).
        if 'Mant' in name:
            return True
        return any('ClothCD__Mt' in b for b in names)

    if code == '097y':
        # Small cape panel behind the left shoulder; its verts inherit
        # Spine2/Clavicle/Arm1Twist dominance, so `any`, not a subset.
        return any('CapeBack' in b for b in names)

    if code == '027y':
        # PartsA is a big one-sided left pauldron (+ its shadow shape).
        if 'PartsA' in name:
            return True
        # Long mantle cloak + tail strips, all hanging behind the body.
        return _mantle_cloak(names)

    if code == '114y':
        # Huge one-sided (left-only) dragon-head pauldron riding on
        # L_Arm1Twist: reaches x≈0.38 / y≈1.64, far above the sleeve top.
        if names <= _SHOULDER_DECO and hi[1] > 1.32:
            return True
        if names <= {_L_TWIST} and (hi[1] > 1.28 or hi[0] > 0.31):
            return True
        # Mantle back cloak, its neck fringe and collar strips.
        return _mantle_cloak(names)

    if code == '054y':
        # Dangling sleeve streamer panels; arm coverage keeps Arm bones.
        return names <= _STREAMERS

    return False
