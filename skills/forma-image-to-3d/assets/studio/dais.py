"""Turned mauve alabaster on a recessed foot, with a champagne silver inlay."""
import numpy as np
from loom import grid, part

MATS = {
    'alabaster': ('#b9acb9', .5, 0),
    'champagne': ('#dbc7ad', .24, .84, 4),
}

# Radius and elevation in millimetres. The face remains flat to r = 413.
_STONE = [
    (398, -44), (405, -44), (407, -43.4), (408, -42), (408.5, -39),
    (410, -38), (417, -37), (421, -35), (423, -33), (424, -31),
    (424, -29.5), (423.5, -29), (420, -29), (419, -28.5),
    (419, -23.5), (420, -23), (423.5, -23), (424, -22.5),
    (424, -11), (423.6, -8), (422.5, -5.5), (420.8, -3.3),
    (418.5, -1.5), (416, -.4), (413, 0), (406, 0), *[(r,0) for r in range(400,0,-6)]
]


def _turn(name, profile, mat, solid, n=240):
    r, y = np.asarray(profile, dtype=float).T[:, :, None] * .001
    t = np.arange(n) * (2*np.pi/n)
    xyz = np.stack([r*np.sin(t), np.broadcast_to(y, (len(r), n)), r*np.cos(t)], -1)
    band = grid(name, xyz, mat, 'root', wrap=True)
    vertices, faces = band['vertices'], band['faces']
    uv = band['uv']
    # Close either end on the axis, or join the two edges of the strip.
    k = len(vertices)
    i = np.arange(n)
    j = (i+1) % n
    a, b = k-n+i, k-n+j
    if solid:
        vertices = np.vstack([vertices, [0, y[0,0], 0], [0, y[-1,0], 0]])
        uv = np.vstack([uv, [.5, 0], [.5, 1]])
        faces = np.vstack([faces, np.c_[i, np.full(n,k), j],
                           np.c_[a, b, np.full(n,k+1)]])
    else:
        faces = np.vstack([faces, np.c_[a, b, i], np.c_[b, j, i]])
    return part(name, vertices, faces, mat, 'root', uv=uv)


def build(ctx):
    # A rolled edge catches one narrow highlight below the top bevel.
    t = np.arange(12)*np.pi/6
    inlay = np.column_stack((421 + 2.7*np.cos(t), -26 + 2.8*np.sin(t)))
    return [_turn('Alabaster_dais', _STONE, 'alabaster', True),
            _turn('Silver_inlay', inlay, 'champagne', False)]
