"""Smile in local head coordinates. Profiles in millimeters."""
import numpy as np
from loom import grid
from visage import front

MATS = {'smile_enamel': ('#fffaf7', .54, 0., 5)}

# Profiles estimated from the image. Each row gives distance from the opening,
# height above the face and color relative to skin in linear RGB.
_UPPER = [
    (0., .52, .090,.018,.031), (.33, .84, .24,.073,.11),
    (.8, 1.17, .57,.22,.32), (1.5, 1.53, .76,.34,.45),
    (2.3, 1.67, .86,.38,.49), (3.2, 1.50, .88,.43,.54),
    (4.1, 1.06, .91,.59,.66), (5.2, .55, .98,.84,.89),
    (6.4, .15, 1.,.98,.99), (7.4, .033, 1.,1.,1.), (8.,-.02,1.,1.,1.)
]
_LOWER = [
    (0., .52, .23,.040,.071), (.4, .93, .48,.16,.23),
    (1., 1.45, .86,.33,.48), (2., 1.92, .98,.42,.61),
    (3.3, 2.16, 1.,.49,.66), (4.1, 2.19, 1.,.505,.68),
    (4.7, 2.18, 1.,.52,.69), (5.3, 2.14, 1.,.52,.69),
    (6., 2.06, 1.,.54,.71), (7.3, 1.80, .98,.55,.72),
    (8.7, 1.37, .97,.57,.71), (10., .86, .96,.63,.74),
    (11.5, .36, .99,.86,.91), (13., .075, 1.,1.,1.), (14.,-.02,1.,1.,1.)
]


def build(ctx):
    t = np.linspace(-1., 1., 153)
    x = .028*t
    fullness = (1.-.994*t*t)**.73
    bow = np.exp(-((abs(t)-.24)/.17)**2)
    top = 1574.03 + 1.18*t**4 + .19*bow - .28*t
    gap = .2 + 9.24*(1.-t*t)*(1.-.065*t)
    base = top-gap
    inset = .16+.36*fullness
    corner = .134*t**24

    def patch(name, y, depth, rgb, mat='skin', flip=False):
        xx, yy = np.broadcast_arrays(x, y*.001)
        zz = front(xx, yy) + (depth-corner)*.001
        return grid(name, np.stack((xx, yy, zz), -1), mat, colors=rgb, flip=flip)

    def lip(profile, upper):
        p = np.array(profile)
        w = fullness*(.87+.28*bow if upper else 1.)
        y = (top if upper else base) + (1. if upper else -1.)*p[:, :1]*w
        z = p[:, 1:2]*fullness + .16*(1.-fullness)*np.exp(-p[:, :1])
        rgb = 1.-(1.-p[:, None, 2:])*(.96-.045*fullness[:, None])
        if not upper:
            gloss = sum(a*np.exp(-((t-c)/r)**2) for c,r,a in (
                (-.33,.022,.52), (-.22,.060,.76), (-.09,.025,.95),
                (.035,.055,.95), (.15,.019,.76), (.23,.035,.54)))
            streak = gloss*np.exp(-((p[:, :1]-4.75-.53*t)/.60)**2)
            rgb += (1.-rgb)*streak[..., None]
        return patch('Upper_lip' if upper else 'Lower_lip', y, z, rgb, flip=not upper)

    # The reference shows a continuous band of enamel. Its upper edge
    # follows the lip while the corners of the mouth remain in shadow.
    v = np.linspace(0.,1.,33)[:,None]
    y = base+gap*v
    z = inset+.31*fullness*4*v*(1.-v)
    lateral = np.abs((t+.034)/.735)
    edge = lateral**7 + np.abs((v-.52)/.434)**6
    visible = np.clip((1.35-edge)*1.19, 0., 1.)
    dark = np.array([.022,.0035,.005]) + fullness[:,None]*(.115,.019,.021)
    enamel = (1.-.19*v**3-.24*lateral**2)[..., None]*(.87,.64,.60)
    rgb = dark + visible[...,None]*(enamel-dark)
    inner = patch('Smile', y, z, rgb, 'smile_enamel')
    return [inner, lip(_UPPER, True), lip(_LOWER, False)]
