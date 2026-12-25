"""Openwork guipure sleeves. Lay stitches in mm before fitting to each arm."""
import numpy as np
from arms import upper
from loom import oval, sweep, union

CELLS, PITCH = 7, 42.
TAU = 2*np.pi


def _band(side):
    label = 'L' if side < 0 else 'R'
    bone = 'upper_arm_' + label
    threads = []

    def point(u, v, h):
        angle = TAU*u/(CELLS*PITCH) + .12
        y = 1.341 + .001*(v + 6.8*np.sin(angle))
        return upper(side, side*angle, y, h*.001)

    def stitch(u, v, width, height=2., sides=6):
        path = np.column_stack((u, v, np.broadcast_to(height, u.shape)))
        silk = sweep('thread', path, np.minimum(.65, width*.72), 'lace', bone,
                     sides=sides, axis=[0, 0, 1], depth=width)
        silk['vertices'] = point(*silk['vertices'].T).astype('f')
        if side < 0:  # Mirroring the developed pattern reverses winding.
            silk['faces'] = silk['faces'][:, ::-1]
        threads.append(silk)

    # Counter-running bobbin threads form an open diamond ground.
    t = np.linspace(-1., 1., 10)
    for x in np.arange(4*CELLS)*PITCH/4:
        for direction in [-1, 1]:
            stitch(x + direction*15.75*t, 17*t, .51, 1.05, 5)

    # Paired cordons, narrow arches and tiny edge loops, continuous at the seam.
    u = np.linspace(0, CELLS*PITCH, CELLS*32+1)
    phase = TAU*u/PITCH
    for edge in (-1, 1):
        scallop = np.abs(np.cos(phase))
        stitch(u, edge*(16+1.4*scallop), 1.38, 1.67)
        stitch(u, edge*(16+6.4*scallop), 1.13)
        stitch(u, edge*(16+6.4*scallop+3*np.abs(np.sin(4*phase))), .78, 1.94, 5)

    a = np.linspace(0., TAU, 17)
    bloom = (1 - np.cos(a))*.5
    for i in range(CELLS):
        x = i*PITCH
        # Lobed, open petals, with a raised inner vein and a knotted centre.
        for k in range(6):
            theta = TAU*k/6 + .18*np.sin(i*TAU/CELLS)
            c, s = np.cos(theta), np.sin(theta)
            r = 2.9 + (15.7-k%2)*bloom
            w = 5.65*np.sin(a)*(.68+.48*bloom)
            stitch(x+c*r-s*w, s*r+c*w, 1.18+1.07*bloom, 2.25+.49*bloom)
            rib = np.linspace(3, 12, 6)
            stitch(x+c*rib, s*rib, np.linspace(1.64, .34, 6), 2.36)
        stitch(x+4*np.cos(a), 4*np.sin(a), 1.48, 2.91)
        threads.append(oval('knot', point(x, 0, 3.1), [.0034]*3,
                            'lace', bone, nu=10, nv=6))
        # Pointed leaves link adjacent flowers to the two borders.
        for edge in [-1, 1]:
            q = np.linspace(0., 1., 10)
            for turn in [-1, 1]:
                leaf = 8*q + turn*3.24*np.sin(np.pi*q)
                stitch(x+PITCH/2 + edge*(leaf-4), edge*(1+16*q),
                       .89+.67*np.sin(np.pi*q), 2.13)
    return union('Guipure_'+label, threads)


def build(ctx):
    return [_band(side) for side in (-1, 1)]
