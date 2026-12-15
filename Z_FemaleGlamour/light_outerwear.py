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
    """Normalize live Jnt_[LRC]_ and the two audits' abbreviated names."""
    parts = {n[6:] if n.startswith('Jnt_') else n[2:] if n.startswith(('L_', 'R_', 'C_'))
             else n for n in names}
    cloth = {n.partition('__')[2].split('_')[0] for n in parts if '__' in n}
    cloth.update(n[2:].split('_')[0] for n in parts if n.startswith('C:'))
    return {n for n in parts if '__' not in n and not n.startswith('C:')}, cloth


def arm_joint(name):
    part = name[6:] if name.startswith('Jnt_') else name[2:] if name.startswith(('L_', 'R_')) else name
    return part.startswith(('Arm', 'Elbow', 'Wrist', 'Hand', 'Finger'))


_BELL = frozenset('Gl Hl Il Jl Gr Hr Ir Jr'.split())
_COWLS = {'024y': 1.255, '027y': 1.25, '039y': 1.26, '098': 1.25,
          '114': 1.24, '114y': 1.24, '145': 1.275, '163': 1.29}


def ornament(code, name, lo, hi, part, cloth):
    """Detached caps, scarves and trim, even when rigged to a clavicle/arm.

    Never use an arm vertex count to distinguish the prosthesis or the
    unsupported forearm from its decoration. These bounds separate them.
    """
    if any(p.startswith(('Finger', 'Hand', 'Wrist')) for p in part):
        return False
    if code in ('022e', '022x', '022y') and lo[1] >= 1.23:
        if 'CapeBack0' in part or 'ShoulderArmor' in part:
            return True
        if '_EvilArm' in name and hi[0] < -.14 and lo[1] >= 1.235 and hi[1] <= 1.32:
            return 'Clavicle' in part and 'Elbow' not in part
    if code == '054y':
        if cloth & {'El', 'Er', 'Fl', 'Fr'}:
            return True
        # The short cuff ruffle shares G/H/I/J with the actual glove.
        if cloth & _BELL and (lo[0] > .31 or hi[0] < -.31) and hi[1] < 1.17:
            return True
    if code == '093y' and lo[0] > .075 and lo[1] >= 1.23:
        return 'Sl' in cloth or 'Clavicle' in part or 'ShoulderArmor' in part
    if code == '041' and hi[1] > 1.32 and lo[1] > 1.25 and lo[2] < 0:
        return 'Clavicle' in part or 'Spine2' in part
    if code in _COWLS and lo[1] >= _COWLS[code]:
        return bool(part & {'Neck', 'Clavicle', 'Head', 'Spine2', 'ShoulderArmor', 'CapeBack0'})
    return False


def puff(code, lo, hi, part, cloth):
    """Outer-sleeve proposals; actual removal needs live coverage per LOD."""
    if not any(p.startswith(('Arm', 'Elbow')) for p in part):
        return False
    if any(p.startswith('Finger') for p in part) or (lo[0] < -.01 and hi[0] > .01):
        return False
    extent = max(abs(lo[0]), abs(hi[0]))
    if code == '054y':
        return bool(cloth & _BELL) or (extent > .27 and hi[2]-lo[2] > .115)
    if code == '027y':
        return .18 < max(lo[0], -hi[0]) and 1.09 < lo[1] < 1.16 and hi[1] < 1.27
    if code == '091y':
        return 1.13 < lo[1] < 1.19 and hi[1] > 1.32 and extent > .245
    if code == '039y':
        return .95 < lo[1] < 1.10 and extent > .37 and hi[1] > 1.32
    if code in ('037y', '050', '093y'):
        return lo[1] > .89 and hi[1] > 1.22 and extent > .23 and hi[2]-lo[2] > .115
    return False


def slim_arm(points, code):
    """Keep X and fit concentric layers around the sloping bind-pose arm.

    Use perpendicular distances (not raw vertical distance) and a positive
    radial derivative. A smooth fade at both ends fixes chest and palm seams.
    """
    x, y, z = points.T
    u = abs(x)
    dy, dz = y-(1.44-.85*u), z+.016
    r = np.hypot(dy/np.hypot(1., .85), dz)
    limit = np.interp(u, (.16, .32, .46), (.048, .037, .026))
    excess = np.maximum(r-limit, 0.)
    fitted = r-excess+excess/(1+220*excess)
    t = np.clip(np.minimum((u-.095)/.085, (.535-u)/.082), 0., 1.)
    scale = t*t*(3.-2.*t)*(np.divide(fitted, r, out=np.ones_like(r), where=r>0.)-1.)
    y += dy*scale
    z += dz*scale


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
        self.shoulder = np.zeros(2, bool)

    def add(self, points, faces):
        # Project individual faces, not the bounding box of the whole limb:
        # a bare shoulder and a bare wrist do not prove a covered elbow.
        q = points[faces]
        valid = ((q[:, :, 1].min(1) >= .85) & (np.abs(q[:, :, 2]).max(1) < .13)
                 & (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2])
                 & (faces[:, 0] != faces[:, 2]))
        for side, (bins, sign) in enumerate(zip(self.cover, (-1, 1))):
            x = q[valid, :, 0]*sign
            self.shoulder[side] |= np.any((x > .12) & (x < .17) & (q[valid, :, 1] > 1.27))
            # Palms and fingers beyond .46 can never supply coverage.
            x = x[((x >= .16) & (x <= .46)).any(1) & (x.min(1) >= 0)]
            edges = np.clip(np.rint(x*1000).astype(int)-160, 0, 300)
            starts = np.bincount(edges.min(1), minlength=301)
            ends = np.bincount(edges.max(1), minlength=301)
            bins |= np.cumsum(starts-ends)[:-1] > 0

    def covers(self, left, right, *, shoulder=False):
        for side, (bins, (a, b)) in enumerate(zip(self.cover, ((-right, -left), (left, right)))):
            lo, hi = np.clip(np.rint(np.array([a, b])*1000).astype(int)-160, 0, 300)
            if shoulder and lo < hi and not self.shoulder[side]:
                return False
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
    if ornament(code, name, lo, hi, part, cloth):
        return True
    if code in ('022e', '022x', '022y') and ('_EvilArm' in name or
            ('CapeBack0' in part and (hand or 'Elbow' in part or 'Arm2' in part))):
        # R_CapeBack0 is also present on the full 204-vertex prosthesis.
        return False
    if puff(code, lo, hi, part, cloth):
        return True
    leg = any(k.startswith(('Leg', 'Knee')) for k in part)
    if code == '163' and leg and hi[1] < .65:
        return True
    if code == '024y' and leg and 'Hip' not in part and .13 < lo[1] and hi[1] < .85:
        # The two 316-vertex Hip/Knee panels are the actual leg surface.
        return True
    if not arm and not hand and not leg and hi[1] <= 1.12:
        width = max(abs(lo[0]), abs(hi[0]))
        depth = max(abs(lo[2]), abs(hi[2]))
        if code == '049y' and 'Hip' in part and lo[1] >= .80 and max(lo[0], -hi[0]) >= .145:
            return True  # both pouch boxes, including the lids up to 1.055
        if code == '097y' and 'Hip' in part and .90 < lo[1] and hi[1] < 1.10:
            return True
        if code == '097' and 'Hip' in part and lo[1] > .90 and (width > .17 or depth > .13):
            return True
        if code == '098' and 'Hip' in part and lo[1] > .77:
            return True
        if code == '044' and 'It' in cloth:
            return True
        if code in ('010', '036', '044') and 'Hip' in part and lo[1] > .88:
            if width > .17 or depth > .12:
                return True
        if code == '010' and part == {'Hip'} and not cloth:
            return True
    if lower and spine and hi[1] > 1.12 and lo[1] < 1.04 and not arm:
        # A welded bodice is not a detachable accessory. Leave it to the
        # high-cut transform even when a loose cloth chain shares the mesh.
        if not cloth.intersection({'Mt', 'Ma', 'Ml', 'Mr', 'Cp'}):
            return False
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
