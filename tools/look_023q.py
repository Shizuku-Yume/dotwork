"""Cabaret: a wine-velvet corselet, scalloped dancing skirt and two quill tails."""
import numpy as np

from atelier import shell
from blender_pattern import _outline, _section
from blender_plume import plume


class _Form:
    """Dressmaker's radial measurements only; contains no garment pattern."""
    def __init__(self, body):
        p, f = body['p'], body['f']
        names = body['palette'][body['j'][np.arange(len(p)), np.argmax(body['w'], axis=1)]]
        unique, groups = np.unique(names, return_inverse=True)
        arm = np.array([name.startswith(('Jnt_L_Arm', 'Jnt_R_Arm', 'Jnt_L_Hand',
                                         'Jnt_R_Hand')) for name in unique])
        arm = arm[groups]
        # Drop only triangles skinned entirely to an arm: keeping mixed ones
        # holds the torso ring closed so no section fragment is mistaken
        # for the body. Detached arm and hand tubes fall out below instead.
        tr = p[f[~arm[f].all(axis=1)]]
        self.h = np.array([.75,.82,.89,.95,1.,1.05,1.10,1.15,1.20,1.225,1.255,1.29,1.32])
        a = np.linspace(0., 2*np.pi, 64, endpoint=False)
        dirs = np.column_stack((np.sin(a), np.cos(a)))
        self.r, self.z = [], []
        for h in self.h:
            parts = _section(tr, h)
            if h < .89:
                # Include both thighs but not disconnected hands beside them.
                parts = [x for x in parts if abs(x[:,0].mean()) < .16]
            else:
                # Above the hips the torso always straddles the body axis,
                # even where the dropped armpit junction splits the ring
                # into front and back arcs; arm tubes and slivers do not.
                parts = [x for x in parts
                         if x[:,0].min() < -.015 and x[:,0].max() > .015]
            if not parts:
                raise ValueError(f'Body has no fitting section at Y={h:.3f}')
            core = np.vstack(parts)
            z = .5*(core[:,1].min() + core[:,1].max())
            self.r.append(_outline(core, np.array([0.,z]), dirs, dirs @ dirs.T))
            self.z.append(z)
        self.r = np.array(self.r)

    def at(self, a, y, ease):
        """Offset the measured girdle, with the original asymmetry and back depth."""
        a,y = np.broadcast_arrays(a,y)
        ai = (a % (2*np.pi)) * (self.r.shape[1]/(2*np.pi))
        i = ai.astype(int) % self.r.shape[1]
        j = (i+1) % self.r.shape[1]
        s = ai - np.floor(ai)
        h = np.clip(y, self.h[0], self.h[-1])
        k = np.clip(np.searchsorted(self.h,h)-1, 0, len(self.h)-2)
        v = (h-self.h[k])/(self.h[k+1]-self.h[k])
        r = ((1-v)*((1-s)*self.r[k,i]+s*self.r[k,j])
             + v*((1-s)*self.r[k+1,i]+s*self.r[k+1,j]) + ease)
        return np.stack((r*np.sin(a), y, np.interp(h,self.h,self.z)+r*np.cos(a)), axis=-1)


def build(body, level):
    form = _Form(body)
    n = (61,53,41,29,19)[level]
    t = np.linspace(0,1,(17,15,13,11,8)[level])[:,None]
    a = np.linspace(np.pi+.04,-np.pi-.04,n)
    # Twin velvet cups flow into a dropped V centre-front basque.
    top = 1.229 + .048*np.cos(a) + .029*np.exp(-((abs(a)-.57)/.35)**2)
    hem = 1.025 - .063*np.maximum(np.cos(a),0)**4
    bodice = shell(form.at(a, top*(1-t)+hem*t, .016+.002*np.cos(6*a)**2), .0024)
    # Independent, gathered circular skirt; hems stay short under the feather train.
    top = 1.067 + .006*np.cos(a)
    hem = .744 + .037*np.cos(a) + .013*np.cos(5*a+.25)
    t = np.linspace(0,1,(16,13,10,8,5)[level])[:,None]
    skirt = shell(form.at(a, top*(1-t)+hem*t, .010 + t**1.6*(.051+.022*np.cos(6*a+.3)**2)))
    items = [(bodice,'velvet','71243e','fit'), (skirt,'velvet','611e38','skirt')]

    # Each plume hangs by its quill. Long inboard feathers and kicked-out
    # side feathers form two distinct, tapered swallows rather than a cape.
    for side in (-1,1):
        for k in range(3 if level < 3 else 2):
            fraction = k/(2 if level < 3 else 1)
            origin = form.at(np.pi-side*(.25+.38*fraction), 1.035+.012*fraction, .023)
            m = plume((2,2,3,4,4)[level])
            dx = side*(.065+.17*fraction)
            down = np.array([dx, -.54+.21*fraction, -.21+.045*fraction])
            along = down/np.linalg.norm(down)
            width = np.array([1.,0.,side*.22])
            width -= along*np.dot(width,along)
            width /= np.linalg.norm(width)
            # Columns map local x/y/z. Normal transform follows the same basis.
            basis = np.column_stack((width*(1.65-.15*fraction), down/.12,
                                     np.cross(width,along)*1.2))
            m['p'] = (m['p']@basis.T+origin).astype('f')
            normal = m['n']@np.linalg.inv(basis)
            m['n'] = (normal/np.linalg.norm(normal,axis=1)[:,None]).astype('f')
            items.append((m,'feather','231c26','train'))
    return items
