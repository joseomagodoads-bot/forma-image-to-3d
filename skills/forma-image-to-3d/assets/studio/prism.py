"""Amethyst irises with highlights and pigment on the same curved mesh."""
import numpy as np
from loom import part
from ocular import surface


_RADIUS = .01705
_PUPIL = .0065 / _RADIUS
_CENTER_Y = 1.6465


def _ease(lo, hi, x):
    t = np.clip((x-lo)/(hi-lo), 0., 1.)
    return t*t*(3.-2.*t)


def _mix(a, b, t):
    return np.asarray(a) + (np.asarray(b)-a)*t[..., None]


def _paint(x, y, side):
    r, a = np.hypot(x, y), np.arctan2(y, x)
    def wash(cx, cy, w, h, slope=0.):
        return np.exp(-((x-cx)/w)**2 - ((y-cy-slope*(x-cx))/h)**2)

    # Arched lash shadow and light reflected from the lower lid.
    shadow = y + .34*x*x - .055*x
    rgb = _mix((31, 19, 49), (121, 81, 169), _ease(-.48, .45, .09-shadow))
    reflection = np.exp(-((shadow-.117)/.073)**2)
    rgb = _mix(rgb, (27, 17, 43), .72*reflection)
    arc = y + .66 - .54*x*x
    glow = np.exp(-(arc/.24)**2 - (x/.73)**4)
    rgb = _mix(rgb, (209, 152, 226), glow)
    rgb = _mix(rgb, (255, 195, 205), .66*wash(.075, -.73, .36, .16))

    # Fan-shaped facets and irregular streaks from collarette to limbus.
    theta = a + .024*np.sin(9*a+side) + .035*np.sin(5*a-4*r)
    facet = 1.-4.*np.abs(np.mod(17*theta/(2*np.pi)+1.35*r, 1.)-.5)
    rays = np.sin(42*theta+5*r) * np.sin(14*a-6*r+side)
    vein = np.exp(-((r-.562-.038*np.sin(14*a+side))/.023)**2)
    rgb += ((18*facet + 15*rays - 12*vein) * (1.-.66*_ease(-.2, .26, shadow))
            * _ease(.38, .53, r) * (1.-_ease(.76, .97, r)))[:, None]
    rgb = _mix(rgb, (241, 196, 243), .47*wash(-.27, -.53, .18, .045, -.45))
    rgb = _mix(rgb, (246, 201, 246), .45*wash(.38, -.52, .16, .047, .57))
    rgb = _mix(rgb, (29, 19, 45), _ease(.814, .98, r))

    # Dark pupil with a faint internal reflection. Keep the edge contrast.
    pupil = _mix((19, 12, 34), (86, 53, 117), .8*wash(.014, -.18, .24, .18))
    rgb = _mix(rgb, pupil, 1.-_ease(_PUPIL-.018, _PUPIL+.018, r))

    # Use matching light coordinates in both eyes.
    rgb = _mix(rgb, (174, 146, 209), .55*wash(-.56, .243, .24, .083, .22))
    rgb = _mix(rgb, (158, 120, 205), .38*wash(.583, .272, .19, .074, -.26))
    rgb = _mix(rgb, (219, 190, 244), .52*wash(-.16, .39, .212, .197))
    dx, dy = x+.155, y-.385
    diamond = ((.87*dx+.5*dy)**4 + (.87*dy-.5*dx)**4)**.25
    rgb = _mix(rgb, (255, 251, 254), 1.-_ease(.104, .14, diamond))
    for cx, cy, w, h, alpha in ((.03, .286, .044, .045, 1.),
                                (.51, .351, .032, .036, .91),
                                (.735, -.285, .069, .045, .95),
                                (-.824, -.267, .047, .031, .88),
                                (.215, -.68, .029, .032, .9)):
        rgb = _mix(rgb, (255, 245, 247), alpha*wash(cx, cy, w, h, .19))

    srgb = np.clip(rgb/255., 0., 1.)
    return np.where(srgb <= .04045, srgb/12.92, ((srgb+.055)/1.055)**2.4)


def _iris(side, name):
    # Each ray ends where it first meets the limbus or a lid.
    n = 160
    a = 2*np.pi*np.arange(n)/n
    ca, sa = np.cos(a), np.sin(a)
    def horizontal(x):
        return side*(.0044+_RADIUS*x)/.034

    low, high = np.zeros(n), np.ones(n)
    for _ in range(20):
        mid = (low+high)*.5
        lid = surface(side, horizontal(mid*ca), sa > 0)[..., 1]
        fits = (_CENTER_Y+_RADIUS*mid*sa-lid)*np.sign(sa) <= 0
        low, high = np.where(fits, mid, low), np.where(fits, high, mid)

    # Rings around the pupil stay circular even under an oblique crop.
    fixed = np.r_[.08, .146, .203, .248, .285, .318, .344, _PUPIL-.019, _PUPIL+.019]
    rho = np.vstack((np.broadcast_to(fixed[:, None], (len(fixed), n)),
                     np.linspace(fixed[-1], low, 29)[1:]))
    x, y = np.r_[0., (rho*ca).ravel()], np.r_[0., (rho*sa).ravel()]
    t = horizontal(x)
    bottom, top = (surface(side, t, i)[..., 1] for i in (0, 1))
    # A submicron margin prevents overshoot during float32 export.
    v = np.clip((_CENTER_Y + _RADIUS*y-bottom)/(top-bottom), .000004, .999996)
    vertices = surface(side, t, v)
    vertices[:, 2] += .00026
    # One central vertex, shared angular seam and +Z normals.
    rings = np.arange(1, len(vertices)).reshape(rho.shape)
    u, w = rings[:-1].ravel(), np.roll(rings[:-1], -1, axis=1).ravel()
    faces = np.vstack((np.c_[np.zeros(n, int), rings[0], np.roll(rings[0], -1)],
                       np.c_[u, u+n, w+n], np.c_[u, w+n, w]))
    return part('Iris_'+name, vertices, faces, 'iris', colors=_paint(x, y, side),
                uv=.5+.5*np.c_[x, y])


def build(ctx):
    return [_iris(-1, 'L'), _iris(1, 'R')]
