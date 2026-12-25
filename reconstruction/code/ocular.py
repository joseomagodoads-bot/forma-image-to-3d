"""Eyelid opening, curved sclera and the transition from lids to skin."""
import numpy as np


def surface(s, t, v):
    """Sample the eye opening from the nasal corner (t=-1) to the temporal corner (t=1).
    v interpolates Y between the lower lid (0) and upper lid (1).
    """
    from visage import front
    s, t, v = np.broadcast_arrays(*[np.asarray(a, float) for a in (s, t, v)])
    q = np.maximum(1. - t*t, 0.)
    x = s * (.052 + .034*t)
    # The upper curve peaks slightly before the lower one.
    mid = 1.644 + .004*t - .00165*t*q
    span = .0256*q*(1. + .28*t*t)
    y = mid + span*(v - .5)
    # A chord between the orbital margins preserves the convex sclera
    # within the eye socket. Its height approaches zero at both corners.
    chord = (1.-v)*front(x, mid-.5*span) + v*front(x, mid+.5*span)
    z = chord + .00110*q**.76 + .00255*q**1.7 * (4*v*(1.-v))
    return np.stack((x, y, z), axis=-1)


def _patch(name, xyz, colors, mat, reverse):
    """Use a single vertex and triangle fan at each converging corner."""
    from loom import part
    m, n = xyz.shape[:2]
    idx = np.empty((m, n), int)
    idx[:, 0], idx[:, -1] = 0, 1 + m*(n-2)
    idx[:, 1:-1] = np.arange(1, 1 + m*(n-2)).reshape(m, n-2)
    a, b = idx[:-1, :-1], idx[:-1, 1:]
    c, d = idx[1:, :-1], idx[1:, 1:]
    f = np.stack((a, b, c, b, d, c), axis=-1).reshape(-1, 3)
    f = f[(f[:, 0] != f[:, 2]) & (f[:, 0] != f[:, 1])]
    if reverse:
        f = f[:, ::-1]
    def merge(arr):
        return np.concatenate((arr[m//2, :1], arr[:, 1:-1].reshape(-1, arr.shape[-1]),
                               arr[m//2, -1:]), axis=0)
    uv = np.stack(np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, m)), axis=-1)
    return part(name, merge(xyz), f, mat, uv=merge(uv), colors=merge(colors))


def _sclera(s, name, axis):
    t, v = np.meshgrid(axis, np.linspace(0., 1., 21))
    xyz = surface(s, t, v)
    # Eyelash shadow, warm lower reflection and pink lacrimal caruncle.
    rgb = np.ones_like(xyz) * (1., .965, .952)
    rgb -= v[..., None]**3 * (.36, .385, .315)
    rgb -= t[..., None]**4 * (.12, .19, .145)
    rgb -= (1.-v[..., None])**6 * (.035, .095, .072)
    tear = np.exp(-((t+1.)/.143)**2 - ((v-.4)/.65)**2)
    rgb -= tear[..., None] * (.115, .39, .32)
    return _patch('Sclera_' + name, xyz, rgb, 'sclera', s < 0)


# Distance to the edge and height above the face in millimeters.
# The profile spans the waterline, soft tissue and eyelid crease.
_UPPER = [
    (0., 1.10, .75, .48, .55), (.48, 1.53, .91, .65, .70),
    (1., 1.65, .86, .6, .68), (2., 1.62, .86, .61, .69),
    (3.6, 1.30, .97, .80, .85), (5.1, .91, .90, .72, .78),
    (6.0, .63, .78, .57, .64), (6.35, .58, .59, .39, .47),
    (6.76, .62, .80, .61, .67), (7.6, .66, .94, .84, .88),
    (9.0, .49, .98, .94, .97), (10.6, .12, 1., 1., 1.),
    (11.8, -.45, 1., 1., 1.),
]
_LOWER = [
    (0., 1.10, .72, .43, .49), (.36, 1.37, .98, .76, .79),
    (.65, 1.47, 1., .96, .96), (.99, 1.48, .93, .69, .74),
    (1.38, 1.44, .81, .56, .61), (1.9, 1.33, .90, .71, .75),
    (2.7, 1.14, .99, .87, .91), (3.7, .87, 1., .95, .96),
    (4.8, .57, .99, .91, .93), (5.9, .26, .98, .88, .92),
    (6.6, .08, .99, .93, .96), (7.9, -.45, 1., 1., 1.),
]


def _lid(s, name, axis, upper):
    from visage import front
    profile = np.asarray(_UPPER if upper else _LOWER)
    arc = surface(s, axis, float(upper))
    q = 1.-axis**2
    sign = 1 if upper else -1
    x = np.broadcast_to(arc[:, 0], (len(profile), len(axis)))
    y = arc[:, 1] + sign * profile[:, :1]*.001*q**.76
    z = front(x, y) + profile[:, 1:2]*.001*q**.76
    rgb = 1. - (1.-profile[:, None, 2:]) * (.55 + .45*q[None, :, None])
    label = 'Upper_lid_' if upper else 'Lower_lid_'
    return _patch(label + name, np.stack((x, y, z), axis=-1), rgb, 'skin', s*sign < 0)


def build(ctx):
    axis = np.linspace(-1., 1., 81)
    meshes = []
    for side, name in ((-1, 'L'), (1, 'R')):
        meshes.extend((_sclera(side, name, axis), _lid(side, name, axis, True),
                       _lid(side, name, axis, False)))
    return meshes
