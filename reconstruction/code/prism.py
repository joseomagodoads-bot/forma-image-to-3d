"""Honey-colored irises with pigment and reflections on the same curved mesh."""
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

    # Arched eyelash shadow and light reflected from the lower lid.
    shadow = y + .34*x*x - .055*x
    # The reference sample #945d34 sets the brown tone. We infer the amber
    # gradient and radial structure under the eyelashes.
    rgb = _mix((22, 12, 10), (148, 93, 52), _ease(-.27, .52, -shadow))
    reflection = np.exp(-((shadow-.117)/.073)**2)
    rgb = _mix(rgb, (24, 12, 9), .69*reflection)
    arc = y + .66 - .54*x*x
    glow = np.exp(-(arc/.24)**2 - (x/.73)**4)
    rgb = _mix(rgb, (228, 155, 67), glow)
    rgb = _mix(rgb, (255, 216, 128), .76*wash(.075, -.71, .36, .16))

    # Fan-shaped facets and irregular striations between the collarette and limbus.
    theta = a + .024*np.sin(9*a+side) + .035*np.sin(5*a-4*r)
    facet = 1.-4.*np.abs(np.mod(17*theta/(2*np.pi)+1.35*r, 1.)-.5)
    rays = np.sin(42*theta+5*r) * np.sin(14*a-6*r+side)
    vein = np.exp(-((r-.562-.038*np.sin(14*a+side))/.023)**2)
    rgb += ((18*facet + 15*rays - 12*vein) * (1.-.66*_ease(-.2, .26, shadow))
            * _ease(.38, .53, r) * (1.-_ease(.76, .97, r)))[:, None]
    rgb = _mix(rgb, (255, 213, 137), .57*wash(-.27, -.53, .18, .045, -.45))
    rgb = _mix(rgb, (255, 220, 141), .53*wash(.38, -.52, .16, .047, .57))
    rgb = _mix(rgb, (23, 11, 9), _ease(.809, .944, r))

    # Dark pupil with a faint inner reflection. The edge preserves contrast.
    pupil = _mix((14, 8, 8), (75, 36, 15), .72*wash(.014, -.18, .24, .18))
    rgb = _mix(rgb, pupil, 1.-_ease(_PUPIL-.018, _PUPIL+.018, r))

    # Use the same light coordinates for each reflection in both eyes.
    rgb = _mix(rgb, (214, 171, 122), .32*wash(-.56, .243, .24, .083, .22))
    rgb = _mix(rgb, (188, 159, 140), .27*wash(.583, .272, .19, .074, -.26))
    rgb = _mix(rgb, (255, 221, 191), .42*wash(-.18, .327, .212, .197))
    dx, dy = x+.18, y-.327
    diamond = ((.87*dx+.5*dy)**4 + (.87*dy-.5*dx)**4)**.25
    rgb = _mix(rgb, (255, 254, 247), 1.-_ease(.115, .145, diamond))
    # Crossed highlights compensate for the tilt of the head.
    for cx, cy, width, height in ((-.18, .327, .235, .22), (.48, -.405, .117, .171)):
        dx, dy = x-cx, y-cy
        u, v = .93*dx-.368*dy, .368*dx+.93*dy
        star = np.maximum(np.exp(-(u/width)**2-(v/.023)**2),
                          np.exp(-(v/height)**2-(u/.021)**2))
        rgb = _mix(rgb, (255, 251, 222), star)
    for cx, cy, w, h, alpha in ((.009, .227, .057, .053, 1.),
                                (.51, .351, .032, .036, .91),
                                (.735, -.285, .069, .045, .95),
                                (-.824, -.267, .047, .031, .88),
                                (.215, -.68, .029, .032, .9)):
        rgb = _mix(rgb, (255, 251, 230), alpha*wash(cx, cy, w, h, .19))

    srgb = np.clip(rgb/255., 0., 1.)
    return np.where(srgb <= .04045, srgb/12.92, ((srgb+.055)/1.055)**2.4)


def _iris(side, name):
    # Each ray ends where it first meets the limbus or an eyelid.
    n = 160
    a = 2*np.pi*np.arange(n)/n
    ca, sa = np.cos(a), np.sin(a)
    def horizontal(x):
        return side*(.0015+_RADIUS*x)/.034

    low, high = np.zeros(n), np.ones(n)
    for _ in range(20):
        mid = (low+high)*.5
        lid = surface(side, horizontal(mid*ca), sa > 0)[..., 1]
        fits = (_CENTER_Y+_RADIUS*mid*sa-lid)*np.sign(sa) <= 0
        low, high = np.where(fits, mid, low), np.where(fits, high, mid)

    # Rings around the pupil stay circular under oblique clipping.
    fixed = np.r_[.08, .146, .203, .248, .285, .318, .344, _PUPIL-.019, _PUPIL+.019]
    rho = np.vstack((np.broadcast_to(fixed[:, None], (len(fixed), n)),
                     np.linspace(fixed[-1], low, 29)[1:]))
    x, y = np.r_[0., (rho*ca).ravel()], np.r_[0., (rho*sa).ravel()]
    t = horizontal(x)
    bottom, top = (surface(side, t, i)[..., 1] for i in (0, 1))
    # A submicron margin keeps the float32 export inside the eye opening.
    v = np.clip((_CENTER_Y + _RADIUS*y-bottom)/(top-bottom), .000004, .999996)
    vertices = surface(side, t, v)
    vertices[:, 2] += .00026
    # One center vertex, a shared angular seam and normals facing +Z.
    rings = np.arange(1, len(vertices)).reshape(rho.shape)
    u, w = rings[:-1].ravel(), np.roll(rings[:-1], -1, axis=1).ravel()
    faces = np.vstack((np.c_[np.zeros(n, int), rings[0], np.roll(rings[0], -1)],
                       np.c_[u, u+n, w+n], np.c_[u, w+n, w]))
    return part('Iris_'+name, vertices, faces, 'iris', colors=_paint(x, y, side),
                uv=.5+.5*np.c_[x, y])


def build(ctx):
    return [_iris(-1, 'L'), _iris(1, 'R')]
