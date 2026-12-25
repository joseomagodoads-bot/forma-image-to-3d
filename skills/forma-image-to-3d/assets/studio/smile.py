"""Subtle sculpted smile with profile and mouth arc in millimeters."""
import numpy as np
from loom import grid
from visage import front

MATS = {'smile_enamel': ('#fffaf7', .44, 0.)}

# Distance from opening, height and skin-relative color in linear light.
_LOWER = [
    (0., .47, .30,.070,.104), (.36, .78, .55,.19,.26),
    (1.2, 1.28, .82,.42,.50), (2.2, 1.55, .96,.53,.60),
    (3.0, 1.63, 1.,.56,.62), (3.5, 1.62, 1.,.57,.62),
    (4.2, 1.54, .98,.59,.63), (5.7, 1.19, .95,.64,.67),
    (7.2, .63, .96,.78,.80), (8.7, .18, .99,.96,.96),
    (9.6, .035, 1.,1.,1.), (10.5, .007, 1.,1.,1.), (11.6,-.02, 1.,1.,1.),
]
_UPPER = [
    (0., .47, .24,.052,.079), (.37, .85, .41,.14,.20),
    (.92, 1.15, .69,.31,.38), (1.8, 1.38, .85,.44,.51),
    (2.7, 1.40, .90,.54,.58), (3.9, 1.15, .94,.69,.71),
    (5.4, .63, .97,.86,.88), (7.2, .12, 1.,.99,.99),
    (8.1, .023, 1.,1.,1.), (9.2,-.02, 1.,1.,1.),
]


def build(ctx):
    t = np.linspace(-1., 1., 105)
    x = .026*t
    fullness = (1.-.985*t*t)**.72
    bow = np.exp(-((abs(t)-.24)/.16)**2)
    top = 1567.75 + .58*t + .60*t*t + .30*bow - .25*np.sin(np.pi*t)
    gap = .13 + 4.30*(1.-t*t)*(1.-.195*t)
    base = top-gap
    inset = .16+.31*fullness
    corner = .13*t**24

    def patch(name, y, depth, rgb, mat='skin', flip=False):
        xx, yy = np.broadcast_arrays(x, y*.001)
        zz = front(xx, yy) + (depth-corner)*.001
        return grid(name, np.stack((xx, yy, zz), -1), mat, colors=rgb, flip=flip)

    # Match both inner edges to the enamel curve with no gap.
    def lip(profile, upper):
        p = np.array(profile)
        w = fullness*(1.+.10*bow if upper else 1.)
        y = (top if upper else base) + (1. if upper else -1.)*p[:, :1]*w
        z = p[:, 1:2]*fullness + .16*(1.-fullness)*np.exp(-p[:, :1])
        rgb = 1.-(1.-p[:, None, 2:])*(.67+.15*fullness[:, None])
        if not upper:
            # Broken highlights follow the lower lip volume.
            gloss = sum(a*np.exp(-((t-c)/r)**2) for c,r,a in (
                (-.32,.03,.43), (-.22,.065,.65), (-.09,.025,.82),
                (.04,.055,.69), (.15,.018,.56), (.23,.030,.40)))
            streak = gloss*np.exp(-((p[:, :1]-3.41-.45*t)/.39)**2)
            rgb += (1.-rgb)*streak[..., None]
        return patch('Upper_lip' if upper else 'Lower_lip', y, z, rgb, flip=not upper)

    # A continuous enamel strip tapers before the dark corners.
    v = np.array([0., .055,.09,.14,.20,.28,.36,.44,.52,.60,.68,.75,.81,.86,.91,.95,1.])[:, None]
    y = base+gap*v
    z = inset+.19*fullness*4*v*(1.-v)
    lateral = np.abs((t+.057)/.64)
    edge = lateral**2.6+np.abs((v-.48)/.430)**2.2
    visible = np.clip((1.1-edge)*3.6, 0., 1.)
    shadow = np.array([.107,.019,.036]) + fullness[:, None]*(.082,.024,.027)
    enamel = (1.-.21*v**3-.14*lateral**2)[..., None]*(.99,.83,.81)
    rgb = shadow + visible[..., None]*(enamel-shadow)
    inner = patch('Smile', y, z, rgb, 'smile_enamel')
    return [inner, lip(_UPPER, True), lip(_LOWER, False)]
