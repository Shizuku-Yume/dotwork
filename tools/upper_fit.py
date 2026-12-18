"""Continuous binding fields for the reconstructed donor and AC_024 palette.

Sample the paired lining and face at their shared mid-surface. Independent
nearest-arm/nearest-leg decisions tear millimetre-wide folded edges in motion.
"""
import numpy as np


def ramp(x, lo, hi):
    t = np.clip((x-lo)/(hi-lo), 0., 1.)
    return t*t*(3.-2.*t)


def adjust(mesh, slots):
    p, n, uv, f, j, w = mesh
    half = len(p)//2
    lined = (len(p) == 2*half and len(f) == 4*(half-1) and
             np.max(np.linalg.norm(p[:half]-p[half:], axis=1)) < .006)
    sample = (p[:half]+p[half:])*.5 if lined else p
    x,y,z = sample.T
    a = abs(x)
    weight = np.zeros((len(sample), max(slots.values())+1), 'f')
    rows = np.arange(len(sample))
    for lane in range(4):
        weight[rows,j[:len(sample),lane]] += w[:len(sample),lane]
    def side(joint):
        return np.where(x>0,slots['Jnt_L_'+joint],slots['Jnt_R_'+joint])
    spine = slots['Jnt_C_Spine2']
    arm = side('Arm1')
    roll = side('Arm1Twist')
    fore = side('Arm2')
    sleeve = (weight[rows,arm]+weight[rows,roll]+weight[rows,fore]) > .5
    # A sleeve cap crosses the clavicle before taking the upper-arm roll.
    # Exclude the hanging lower arm from the shoulder transition.
    axis = (a-.93*(y-1.45))/(1+.93**2)
    shoulder = ramp(a,.085,.241)*ramp(y,1.155,1.31)*(1-ramp(abs(z+.019),.042,.167))
    carried = np.where(sleeve, .40+.60*ramp(a,.096,.25),weight[:,spine]*shoulder*.75)
    # Keep the chest at four channels without dropping a different major
    # influence on either side of a trim. Only sleeves reach the elbow.
    carried *= np.where(sleeve, 1., ramp(y,1.19,1.25))
    clav = (1-carried)*ramp(y,1.22,1.36)*ramp(a,.035,.13)*.43
    bust = weight[:,spine]*ramp(z,.025,.12)*ramp(y,1.10,1.19)*(1-ramp(y,1.26,1.34))*.34
    bust *= ramp(a,0,.042)*(1-ramp(a,.105,.16))
    mass = np.where(sleeve,1.,weight[:,spine])
    clav = np.minimum(clav, np.maximum(0,mass-carried-bust))
    weight[:,spine] = np.maximum(0,mass-carried-bust-clav)
    weight[rows,side('Clavicle')] = clav
    weight[rows,side('Bust')] = bust
    elbow = np.where(sleeve,ramp(axis,.206,.39),0.)
    twist = np.where(sleeve,(1-ramp(axis,.154,.35))*.78,1.)
    weight[rows,roll] = carried*(1-elbow)*twist
    weight[rows,arm] = carried*(1-elbow)*(1-twist)
    weight[rows,fore] = carried*elbow
    # Keep a continuous centre fold; narrow the old blend that pulled the
    # outside of a long skirt along with the opposite knee on a stride.
    legs = np.array([[slots[f'Jnt_{s}_{k}'] for k in ('Leg1Twist','Leg1','Leg2')] for s in 'LR'])
    masses = weight[:,legs].sum(2)
    leg = masses.sum(1)
    # Keep the authored leg envelope for tails and one-sided trousers.
    # Below the knee transfer to shin only after the twist has faded out:
    # two joints per side, so no fifth weight can pop across the centre.
    hem = (leg>.99999) & (y<.70)
    if (masses>0).any(0).all() and hem.any():
        t = y[hem]
        reach = .145+.70*(.79-t)-.075*ramp(.70-t,0,.22)
        share = np.clip(.5+.5*x[hem]/reach,0,1)
        shin = .12*(1-ramp(t,.37,.515))
        thigh = np.clip((.71-t)/.165,0,1)
        chain = np.stack((1-thigh,thigh-shin,shin),1)
        for bones, frac in zip(legs, (share,1-share)):
            weight[np.ix_(hem,bones)] = (frac*leg[hem])[:,None]*chain
    ids = np.argsort(-weight,axis=1)[:,:4]
    values = np.take_along_axis(weight,ids,axis=1)
    values /= values.sum(1,keepdims=True)
    w[:len(rows)] = values
    j[:len(rows)] = ids
    if lined:
        w[half:] = values
        j[half:] = ids
