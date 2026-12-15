"""Conservative, island-local outer layer decisions for visible and shadow meshes."""
from __future__ import annotations

import numpy as np

from couture_materials import ADULT_CODES, YOUTH_CODES

# The audit's arm counts include fingers. They identify *candidates* only;
# wardrobe._tailor must still prove coverage on both sides of each mesh.
SLEEVE_CANDIDATES = frozenset("""
010 021 021x 023 023q 023y 024 025y 031 031y 033 034 036 037 037y
039y 044 048y 049 050 052 052y 054 090y 091y 092y 093y 099y 100
107 107q 113 145 163
""".split())
COLLAR_COVER = frozenset("""
010 022 022e 022x 022y 023 023q 023y 024 024y 025y 027y 031 031y
033 033y 034 034y 036 036y 037 037y 039y 041 044 044y 048y 049 049y
050y 054 054y 090 090y 091 091y 092y 093y 097 097y 098 099 099y 100
107 107q 113 114y
""".split())

# Pure floating cloth chains, including the original capes' tassels.
_DETACHED = {
    '021': 'Pl Pz Pr Px Nc', '021x': 'Pl Pz Pr Px Nc',
    '023': 'We Ml Mr Mc', '023q': 'We Wa Ml Mr Mc', '023y': 'St Ml Mr',
    '025y': 'Ws Xs Ys Zs Aq Bq Cq Dq Eq Fq Gq Hq Iq Jq Kq Lq',
    '031': 'Sr Sl Nc', '031y': 'Ta Tb Tc Td Wa Wb Wc Wd',
    '033': 'Nc St', '033y': 'Na Nb', '034': 'Sl Sr', '034y': 'Sl Sr',
    '036': 'Wp', '036y': 'Wp', '041': 'Bl Br Ls Rs Bu Bt',
    '044': 'St', '048y': 'Ql Qr', '049': 'Rl Rr',
    '049y': 'Ch Cj', '050': 'Ml Mr Ql Qr', '050y': 'Ml Mr Ql Qr',
    '052': 'Ml Mr Sl Sr Al Ar', '052y': 'Ml Mr Sl Sr Ar',
    '054': 'Bg', '054y': 'Gl Hl Il Jl Gr Hr Ir Jr',
    '090y': 'Ql Qr', '091': 'Cp Nc', '092y': 'JB', '093y': 'Sl',
    '097y': 'Co', '098': 'Ca Cb', '107': 'Mn Fa Fe Ff Fg Fh Aa Ab Ac Ad',
    '107q': 'Mn Fa Fe Ff Fg Fh Aa Ab Ac Ad', '113': 'Rl Rr Sl Sr',
    '163': 'Aj Aa Ab Ac Ad',
}
DETACHED = {code: frozenset(chains.split()) for code, chains in _DETACHED.items()}


def families(names):
    """The audit omits Jnt_[LRC]_; live skeletons include it."""
    parts = {n[6:] if n.startswith('Jnt_') else n for n in names}
    cloth = {n.partition('__')[2].split('_')[0] for n in parts if '__' in n}
    return {n for n in parts if '__' not in n}, cloth


def arm_joint(name):
    part = name[6:] if name.startswith('Jnt_') else name
    return part.startswith(('Arm', 'Elbow', 'Wrist', 'Hand', 'Finger'))


def inner_sleeve(name, points, joints):
    """A retained slim glove/sleeve, not another outer layer or a cuff."""
    part, cloth = families(joints)
    if cloth or not part or not all(arm_joint(k) for k in part):
        return False
    if any(tag in name for tag in ('PartsA', 'PartsB', 'Mant', 'Trans', 'Mat_Body', 'Gradation')):
        return False
    lo, hi = points.min(0), points.max(0)
    return ((lo[0] > .10 or hi[0] < -.10) and hi[0]-lo[0] >= .06
            and hi[2]-lo[2] <= .12 and lo[1] > .85)


class ArmCoverage:
    """Union of live triangle projections, in 1 mm bins per side and LOD."""
    def __init__(self):
        self.cover = np.zeros((2, 300), bool)

    def add(self, points, faces):
        # Project individual faces, not the bounding box of the whole limb:
        # a bare shoulder and a bare wrist do not prove a covered elbow.
        q = points[faces]
        valid = ((q[:, :, 1].min(1) >= .85) & (np.abs(q[:, :, 2]).max(1) < .13)
                 & (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2])
                 & (faces[:, 0] != faces[:, 2]))
        for bins, sign in zip(self.cover, (-1, 1)):
            x = q[valid, :, 0]*sign
            # Palms and fingers beyond .46 can never supply coverage.
            x = x[((x >= .16) & (x <= .46)).any(1) & (x.min(1) >= 0)]
            edges = np.clip(np.rint(x*1000).astype(int)-160, 0, 300)
            starts = np.bincount(edges.min(1), minlength=301)
            ends = np.bincount(edges.max(1), minlength=301)
            bins |= np.cumsum(starts-ends)[:-1] > 0

    def covers(self, left, right):
        for bins, (a, b) in zip(self.cover, ((-right, -left), (left, right))):
            lo, hi = np.clip(np.rint(np.array([a, b])*1000).astype(int)-160, 0, 300)
            if not bins[lo:hi].all():
                return False
        return True


def remove(code, name, points, names):
    if code in YOUTH_CODES:
        return False
    if code not in ADULT_CODES:
        raise KeyError(code)
    if 'Body' in name or 'Gradation' in name:
        return False
    # The separate outer shapes have their own counterpart in ShadowModel.
    # "Keep" is NOT globally disposable: e.g. CD_107_Dress_Keep is the skirt.
    if any(tag in name for tag in ('PartsA', 'PartsB', '_Mant')):
        return True
    if code == '034' and '_Sleeve' in name:
        return True
    if code == '034y' and '_Trans__Mat_Trans' in name:
        return True
    if not names:
        return False

    lo, hi = points.min(0), points.max(0)
    part, cloth = families(names)
    span = hi-lo
    arm = any(k.startswith(('Arm', 'Elbow')) for k in part)
    hand = any(k.startswith(('Hand', 'Finger')) for k in part)
    spine = any(k.startswith(('Spine', 'Bust')) for k in part)
    lower = 'Hip' in part or any(k.startswith(('Leg', 'Skirt', 'Apron')) for k in part)
    # These are distinct shapes/chains, not whole costumes. Keep the local
    # cuffs on 100, the slim sleeves on 024y and both sets of long gloves.
    if code == '100' and cloth & {'Lc', 'Rc'} and lo[2] < -.25 and hi[1] < 1.14:
        return True
    if (code == '024y' and cloth & {'Fl', 'Fr'} and hi[1] < 1.30
            and max(abs(lo[0]), abs(hi[0])) > .39):
        return True
    if (code == '037y' and ('_Ribbon__Mat_CDAcc' in name or 'Shadow' in name)
            and cloth & {'Rl', 'Rr'} and hi[2] < 0):
        return True
    if (code == '097y' and ('_Acc__Mat_CDAcc' in name or 'Shadow' in name)
            and .70 < lo[1] and hi[1] < .98
            and any(n.partition('ClothCD2__')[2].split('_')[0] in
                    {'Ab', 'Ac', 'Ad', 'Ae', 'Af', 'Ag'} for n in names)):
        return True
    if (code == '050y' and part and part <= {'Arm1', 'Arm1Twist'} and not cloth
            and lo[1] > 1.16 and hi[1] < 1.39 and span[0] > .10):
        return True
    if (code == '034y' and not cloth and 'Arm1Twist' in part
            and part <= {'Arm1Twist', 'Clavicle', 'Spine2'} and lo[1] > 1.27
            and (lo[0] > .035 or hi[0] < -.035)):
        return True
    if code == '044y' and any(k.startswith('CapeBack') for k in part):
        # Separate asymmetric outer coat; both halves of the Dress remain.
        return True
    if 'ShoulderArmor' in part and lo[1] >= 1.25 and not lower:
        return True
    lateral = lo[0] > .073 or hi[0] < -.073
    if (code in SLEEVE_CANDIDATES and arm and lateral and not lower and hi[1] > 1.23
            and not any(k.startswith('Finger') for k in part)):
        return True
    # Mixed islands can share a bodice, hand, or under-sleeve on coarse LODs.
    if hand or (spine and lower and hi[1] > 1.15 and not cloth):
        return False
    if 'Mt' in cloth or 'Ma' in cloth or any(k.startswith(('CapeBack', 'Mant')) for k in part):
        return not (lower and spine and hi[1] > 1.15 and lo[2] < 0 < hi[2])
    # Some centre panels have a dangler chain welded into the bodice. Its
    # presence alone must not delete a front-to-back torso island.
    if (spine and lo[0] < -.07 and hi[0] > .07 and lo[1] < 1.115 < hi[1]
            and hi[1] > 1.20 and lo[2] < -.025 and hi[2] > .025):
        return False
    if code in DETACHED and cloth & DETACHED[code]:
        if code == '054y' and arm:
            return False   # the streamer shares an unlined sleeve in some LODs
        if 'Sk' not in cloth and not (spine and lower):
            return True
    if code in ('039y', '092y', '099y', '054') and '_Keep' in name:
        return True
    if code == '052y' and part == {'Spine2'} and hi[2] < -.15:
        return True

    if lower or hi[1] < .87:
        return False
    if part == {'ShoulderArmor'}:
        return True
    if part and part <= {'ShoulderArmor', 'Arm1Twist', 'Clavicle'}:
        # Isolated caps above the sleeve seam, not the only upper arm.
        if hi[1] > 1.315 and (lo[1] > 1.22 or lateral or 'ShoulderArmor' in part):
            return True
        if code == '114y' and (hi[1] > 1.28 or hi[0] > .31):
            return True
    if code in SLEEVE_CANDIDATES and arm:
        # Do not strip a fused chest shell merely because an arm is among
        # its influences.
        if not spine or lateral or (lo[1] > 1.175 and span[0] < .21):
            return True
    if code in COLLAR_COVER and code not in ('024', '024y', '027', '027y'):
        if not arm and lo[1] >= 1.285 and hi[1] >= 1.335 and span[0] < .32:
            return True
        if (spine and not arm and lo[1] > 1.18 and span[0] > .37
                and hi[1] > 1.31 and span[1] < .23):
            return True
    return False
