"""Continuous torso and throat, including the contact surface for the gown."""
import numpy as np

# Millimetres. Height, lateral and sagittal centres, half-width and depth.
# The shoulder line rises slightly at screen right. The final ring goes
# inside the tilted skull to hide the join behind the ear.
_SECTIONS = np.array([
    [1085, 14,    0,   116, 82],
    [1105, 12,   -1,   117, 83],
    [1142,  9,   -2,   125, 87],
    [1185,  6,   -2,   140, 93],
    [1224,  3,    0,   150, 98],
    [1260,  1,    2,   157,104],
    [1290,  0,    3,   160,105],
    [1320,  0,    3,   163,101],
    [1348,  0,    2,   174, 94],
    [1375,  0,    1,   193, 85],
    [1394,  0,    0,   199, 79],
    [1412,  1,   -1,   195, 71],
    [1425,  2.5, -2,   184, 64],
    [1434,  4,   -2.5, 170, 59],
    [1442,  4,   -3,   140, 54],
    [1450,  2,   -3,    94, 50],
    [1456,  0,   -3,    72, 48],
    [1466, -1,   -3,    53, 46],
    [1485, -2.5, -2,    44, 44],
    [1505, -4,   -1,    43, 43],
    [1535, -6,    0,    44, 44],
    [1570, -9,    1,    45, 46],
    [1590,-10,    2,    44, 44],
    [1604,-13,    6,    37, 38],
], dtype=float)*.001

_H = _SECTIONS[:, 0]
_P = _SECTIONS[:, 1:]


def _curvatures():
    """Natural cubic interpolation for a continuous highlight over the shoulders."""
    h = np.diff(_H)
    a = np.diag(2*(h[:-1]+h[1:])) + np.diag(h[1:-1], 1) + np.diag(h[1:-1], -1)
    d = np.diff(_P, axis=0)/h[:, None]
    return np.pad(np.linalg.solve(a, 6*np.diff(d, axis=0)), ((1,1), (0,0)))


_DD = _curvatures()


def profile(y):
    """Section centre x,z and half-axes x,z in metres for any array of heights."""
    y = np.clip(np.asarray(y, dtype=float), _H[0], _H[-1])
    i = np.clip(np.searchsorted(_H, y)-1, 0, len(_H)-2)
    h = (_H[i+1]-_H[i])[..., None]
    b = (y-_H[i])[..., None]/h
    a = 1-b
    p = a*_P[i]+b*_P[i+1]+(h*h/6)*((a**3-a)*_DD[i]+(b**3-b)*_DD[i+1])
    return tuple(p[..., j] for j in range(4))


def skinpos(theta, y):
    """Broadcast angular and height coordinates to world positions. Zero faces +Z."""
    theta, y = np.asarray(theta, dtype=float), np.asarray(y, dtype=float)
    cx, cz, rx, rz = profile(y)
    c, s = np.cos(theta), np.sin(theta)
    x = cx+rx*s
    # Work in millimetres for the smaller reliefs.
    u, v = 1000*(x-cx), y*1000
    r = np.sqrt(u*u+4)
    def g(d, width):
        return np.exp(-(d/width)**2)

    # Flatten the upper thorax softly toward the deltoids.
    z = cz+rz*c*(1+.24*s*s*g(v-1406, 38))
    front = np.maximum(c, 0)**2
    back = np.minimum(c, 0)**2
    front *= 2-front
    bust = 26*g(r-74, 47)*g(v-1272-.08*u, 58) - 7*g(u, 15)*g(v-1276, 45)
    # Clavicle, supraclavicular hollow, jugular notch and the two neck tendons.
    clav = v-(1377+.18*r+.018*u+2*g(r-60, 25))
    collar = (3.1*g(clav, 9)-2.6*g(clav-15, 13))*g(r-75, 65)
    notch = -3.3*g(u, 14)*g(v-1390, 15)
    throat = 1.6*g(r-18-.18*(v-1410), 10)*g(v-1450, 58)
    shoulder = 3.2*g(r-89, 39)*g(v-1356, 61)
    spine = -2.8*g(u, 16)*g(v-1310, 118)
    relief = front*(bust+collar+notch+throat) - back*(shoulder+spine)
    z += .001*relief*np.clip((v-1085)/50, 0, 1)**2
    return np.stack((x, np.broadcast_to(y, x.shape), z), axis=-1)


def build(ctx):
    from loom import grid, part
    # Pack rings into the turning shoulder and clavicle, with finer azimuth
    # samples in the front. The two hidden closure fans have their own axes.
    n = 160
    t = np.arange(n)*(2*np.pi/n)-np.pi
    h = np.r_[np.linspace(1085,1330,46)[:-1], np.linspace(1330,1410,42)[:-1],
              np.linspace(1410,1466,51)[:-1], np.linspace(1466,1604,39)]*.001
    shell = skinpos(t-.29*np.sin(t), h[:, None])
    p = grid('Torso', shell, 'skin', 'chest', wrap=True)
    i = np.arange(n)
    j = (i+1)%n
    end = len(p['vertices'])
    caps = np.array([[cx, y, cz] for y, cx, cz in _SECTIONS[[0,-1], :3]])
    vertices = np.vstack((p['vertices'], caps))
    faces = np.vstack((p['faces'], np.c_[i, np.full(n,end), j],
                       np.c_[i+end-n, j+end-n, np.full(n,end+1)]))
    tangent = np.roll(shell, -1, axis=1) - np.roll(shell, 1, axis=1)
    normals = np.cross(tangent, np.gradient(shell, h, axis=0))
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    return [part('Torso', vertices, faces, 'skin', 'chest',
                 uv=np.vstack((p['uv'], [.5,0], [.5,1])),
                 normals=np.vstack((normals.reshape(-1,3), [0,-1,0], [0,1,0])))]
