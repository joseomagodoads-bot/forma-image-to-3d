"""Raised eyeliner, lashes and eyebrows on the face."""
import numpy as np
from loom import grid, smooth, sweep, union
from ocular import surface
from visage import front


def _ribbon(name, s, x, low, high, height, mat):
    # Rounded profile with embedded flanges. All local dimensions in millimeters.
    u = np.array([0, 0, .055, .22, .52, .8, .945, 1., 1.])[:, None]
    y = (low + u*(high-low))*.001
    x = np.broadcast_to(.001*s*x, y.shape)
    h = height - .15*(2*u-1)**2
    h[[0,-1]] = -.12
    z = front(x, y) + .001*h
    return grid(name, np.stack((x, y, z), -1), mat, flip=s < 0)


def _line(s, side, upper):
    t = np.linspace(-1 if upper else -.76, 1., 113)
    x, y, _ = (1000*surface(1, t, float(upper))).T
    q = (1.-t*t)**.76
    if upper:
        width = .05 + 3.84*(1.-np.exp(-2.25*(1+t)))
        low = y - .24*width
        high = low + width + 2.35*np.maximum((t-.69)/.31, 0.)**2
        h = .48 + 1.68*q
        # Extend the outer edge into an upward flick.
        tip = smooth([[x[-1], low[-1], high[-1]], [87.3, 1647.60, 1652.53],
                      [91.7, 1650.44, 1653.51], [95., 1653.61, 1654.88],
                      [97.6, 1656.53, 1656.57]], 6)[1:]
        x, low, high = (np.r_[p, a] for p, a in zip((x, low, high), tip.T))
        h = np.r_[h, np.linspace(.48, .23, len(tip))]
    else:
        width = .035 + 1.18*((t+.76)/1.76)**1.4
        low, high, h = y-.56*width, y+.44*width, .36+1.52*q
    return _ribbon(('Liner_' if upper else 'Waterline_')+side, s, x, low, high, h, 'lash')


def _fringe(s, side, upper):
    # Pair lashes of different lengths, leaving a gap between groups.
    knots = ([-.72,-.54,-.47,-.31,-.16,-.105,.066,.22,.264,.429,.55,.607,
              .722,.784,.86,.905,.957,.985] if upper else
             [-.54,-.36,-.23,-.075,.073,.119,.31,.456,.53,.654,.756,.832,.917])
    fibers = []
    a = np.linspace(0., 1., 12)
    for i, t in enumerate(knots):
        k = .87 + .13*np.cos(2.58*i+.24*s)
        origin = 1000*surface(s, t, float(upper))
        origin[1] += (.83 if upper else -.13)
        origin[2] = 1000*front(*(origin[:2]*.001)) + .24 + (1.63 if upper else 1.48)*(1-t*t)**.76
        # Start forward, then curve toward the temple.
        if upper:
            dx, dy, dz = 1.1+8.9*t, 9.55-3.1*t*t+1.4*t, 8.4-2*t
            radius = .81+.27*t
        else:
            dx, dy, dz = .15+4.35*t, -4.68+1.72*t*t, 3.69
            radius = .31+.08*t
        dx += .73*np.sin(2*i+s)
        curl = (.73 + .43*np.sin(1.8*i+s))*4*a*(1-a)
        offset = np.column_stack((s*(dx*a**1.42-curl), dy*(.43*a+.57*a*a), dz*a*(1.85-.85*a)))
        pts = .001*(origin + k*offset)
        r = .001*(radius*k*(1-a)**1.17+.018)
        fibers.append(sweep('fiber', pts, r, 'lash', sides=7, depth=.69*r, axis=[1,0,0]))
    return union(('Upper_lashes_' if upper else 'Lower_lashes_')+side, fibers)


def _brow(s, side):
    # Gentle arch with small tufts at both ends.
    def stroke(keys, height):
        x, y, w = smooth(keys, 8).T
        y += s*(.42 + .52*np.sin((x-20)*.042))
        return _ribbon('arch', s, x, y-.5*w, y+.5*w, height, 'brow')
    arch = stroke([[17,1672,.09],[21,1674,3.3],[32,1677.6,4.92],[48,1681,4.53],
                   [63,1681.66,3.56],[75,1679.2,2.45],[90,1672.2,.09]], .53)
    strands = [stroke([[15.5,1671,.05],[21,1673.15,.62],[30,1675.73,.23]], .35),
               stroke([[19,1675,.045],[25,1677.73,.53],[37,1680.54,.06]], .36),
               stroke([[57,1680.4,.1],[70,1679,.56],[85,1673.12,.04]], .31)]
    return union('Brow_'+side, [arch]+strands)


def build(ctx):
    meshes = []
    for s, side in ((-1, 'L'), (1, 'R')):
        meshes.append(_brow(s, side))
        for upper in (True, False):
            meshes.extend((_line(s, side, upper), _fringe(s, side, upper)))
    return meshes
