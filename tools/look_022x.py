"""022x | Coronation sheath with a scalloped, radially pleated mantle train."""
import numpy as np

from atelier import shell
from look_022 import _measure, _stations


def build(body, level):
    block = _measure(body)
    # A single black fourreau: quiet front, extended princess skirt leading
    # back into the gold reverse of a fan, rather than a second skirt layer.
    cols, rows = ((72,20),(60,17),(44,15),(34,11),(23,9))[level]
    def column(trim):
        u, t = np.meshgrid(np.linspace(0,1,cols), (0.,1.) if trim else np.linspace(0,1,rows))
        a = np.pi+u*(2*np.pi+.08)
        top = 1.276-.074*np.sin(a)**8 - .026*np.maximum(-np.cos(a),0)
        hem = .215 + .046*np.cos(a)
        y = top-.005*t if trim else _stations(top-.005,hem,rows)
        fall = np.maximum(1.04-y,0)
        r = block(y,a)+.015+.005*u**10 + .064*fall + .07*fall**2
        return np.stack((r*np.sin(a), y, r*np.cos(a)), -1)[:, ::-1]
    pieces = [(shell(column(False), .0021), 'velvet', '18151E', 'dress'),
              (shell(column(True), .0021), 'embroidery', 'C1A16A', 'fit')]

    # The fan has a curved sewn root (no vertex collapses into a single pivot).
    # Seven gores keep their radial ribs at the same angles in every LOD.
    ribs = (50,43,36,29,15)[level]
    def fan(ts):
        u, t = np.meshgrid(np.linspace(-1,1,ribs), ts)
        mount_y = 1.049 - .026*u**2
        mount_a = np.pi-.80*u
        mount_r = block(mount_y,mount_a)+.019
        root_x = mount_r*np.sin(mount_a)
        root_z = mount_r*np.cos(mount_a)
        spread = np.sin(1.23*u)
        rib = .5+.5*np.cos(7*np.pi*u)
        x = root_x + (.346*t**.82)*spread
        y = mount_y - t*(.93-.224*spread**2) + .018*t**2*spread**2
        z = root_z - .175*np.sin(np.pi*t*.78) - t*(.261-.12*spread**2)
        z -= .052*t**.72*rib
        y += .028*t**1.6*(1-rib)       # scallops cut into valleys, not painted
        return np.stack((x,y,z),-1)
    ns = (10,9,8,7,6)[level]
    edge = .965
    pieces.extend([(shell(fan(np.linspace(0,edge,ns)), .0023),
                    'brocade', '322734', 'train'),
                   (shell(fan([edge,1]), .0023), 'satin', 'B18B4F', 'train')])
    return pieces
