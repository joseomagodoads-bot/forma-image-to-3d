"""Velvet piping and a trailing spray of beaded violets, fitted to the satin."""
import numpy as np
from loom import oval, sweep, union
from skirt import shell

MATS = {'jet_silk': ('#282035', .43, .12), 'jet_bead': ('#201932', .26, .24),
        'violet_seed': ('#74528D', .27, .19)}


def build(ctx):
    # Work on a flat embroidery pattern in mm. The third axis is pile height.
    groups = {}
    def stitch(x, y, h, width, material='jet_silk', thickness=.78):
        path = np.stack(np.broadcast_arrays(x, y, h), -1)
        p = sweep('stitch', path, np.minimum(width, thickness), material,
                  'pelvis', sides=8, axis=[0, 0, 1], depth=width)
        groups.setdefault(material, []).append(p)

    def bead(x, y, r, material='jet_bead'):
        p = oval('seed', [x, y, r*.79], [r]*3, material, 'pelvis', nu=10, nv=7)
        groups.setdefault(material, []).append(p)

    def stem(x):
        t = (x+162)/350
        arch = np.maximum(0, np.sin(np.pi*t))
        return 1082 - (39+27*t)*arch**1.45 + 5*arch*np.sin(5*np.pi*t)

    stitch(np.linspace(-112*np.pi, 112*np.pi, 241), 1082, .58, 1.7, 'velvet', 1.05)
    x = np.linspace(-162, 188, 177)
    stitch(x, stem(x), .62, .98)
    flowers = [(-85, .8), (-37, 1.2), (65, .95), (119, .7)]
    t = np.linspace(0, 1, 12)
    bow = np.sin(np.pi*t)
    for i, x in enumerate(np.arange(-144, 171, 11)):
        if min(abs(x-c) for c, _ in flowers) < 13:
            continue
        side = -1 if i%2 or abs(x-13)>119 else 1
        u = x+np.sign(x+37)*(14*t+3*bow)
        v = stem(u)+side*(12+3*np.cos(i))*t
        stitch(u, v, .69+.15*bow, .2+2.82*bow)
        stitch(u, v, 1.38, .19+.28*bow, 'velvet')
        bead(x, stem(x), 1.46)
    for x, size in flowers:
        for a in np.arange(5)*2*np.pi/5 + x*.03:
            r = size*(1+11*t)
            u, v = r*np.cos(a), r*np.sin(a)
            width = size*(.35+3.55*bow**.55*(.67+.7*t))
            stitch(x+u, stem(x)+v, 1.15+.35*bow, width, thickness=1.26)
            bead(x+u[7], stem(x)+v[7], 1.64*size)
        bead(x, stem(x), 3.12*size, 'violet_seed')

    out = []
    for mat, stitches in groups.items():
        p = union('Brocade_'+mat, stitches)
        u, v, h = p['vertices'].astype(float).T
        a = (u/112+.45)%(2*np.pi)-.45
        xyz = shell(a, v*.001)
        xyz[:, [0, 2]] += .001*h[:, None]*np.stack([np.sin(a), np.cos(a)], -1)
        p['vertices'] = xyz.astype('f')
        out.append(p)
    return out
