"""Continuous anatomical lofts from the foot inserts to the concealed hip joints."""
import numpy as np
from loom import grid, part, smooth

# Horizontal contours, in mm. Each limb has its own height and axis stations.
#     L y    R y   L x   L z    R x   R z   transverse, sagittal radii
_SECTIONS = [
    (  83,    83,  -97,  143,    63,  -39,   15,  19),
    (  88,    88,  -97,  142,    63,  -40,   24,  28),
    (  95,    95,  -97,  140,    62,  -42,   28,  32),
    ( 105,   105,  -96,  138,    62,  -44,   29,  33),
    ( 121,   120,  -95,  136,    62,  -44,   28,  32),
    ( 143,   141,  -93,  133,    62,  -43,   26,  30),
    ( 169,   166,  -91,  129,    63,  -41,   26,  30),
    ( 207,   202,  -88,  123,    64,  -39,   29,  33),
    ( 251,   244,  -84,  115,    65,  -37,   34,  39),
    ( 295,   286,  -80,  106,    67,  -35,   41,  46),
    ( 338,   327,  -76,   99,    69,  -32,   46,  51),
    ( 371,   358,  -72,   97,    72,  -29,   48,  52),
    ( 400,   386,  -69,   96,    74,  -26,   47,  51),
    ( 435,   419,  -65,   95,    75,  -22,   44,  47),
    ( 466,   448,  -62,   94,    75,  -18,   41,  44),
    ( 490,   471,  -61,   93,    75,  -16,   42,  44),
    ( 515,   495,  -60,   90,    75,  -15,   44,  46),
    ( 538,   519,  -59,   86,    76,  -14,   45,  48),
    ( 566,   549,  -58,   81,    78,  -13,   48,  51),
    ( 604,   589,  -58,   73,    81,  -12,   53,  54),
    ( 651,   638,  -58,   61,    85,  -11,   58,  60),
    ( 708,   698,  -58,   45,    90,   -9,   64,  66),
    ( 767,   760,  -57,   30,    95,   -7,   69,  71),
    ( 827,   823,  -56,   14,   100,   -5,   73,  76),
    ( 876,   874,  -55,    4,   103,   -2,   73,  75),
    ( 910,   910,  -54,    0,   104,    0,   66,  67),
    ( 934,   934,  -54,    0,   104,    0,   49,  50),
    ( 947,   947,  -54,    0,   104,    0,   25,  26),
    ( 951,   951,  -54,    0,   104,    0,   10,  10),
]


def rings(side):
    """Return increasing-height skin rings in world coordinates for garment fitting."""
    left = side == 'L'
    s = -1 if left else 1
    yl, yr, xl, zl, xr, zr, w, d = smooth(_SECTIONS, 4).T[:, :, None]
    y, x, z = (yl, xl, zl) if left else (yr, xr, zr)
    t = np.arange(40)[None, :] * (2*np.pi/40)
    # The angle is positive laterally on either leg for these sculpting masks.
    def bulge(at, height, angle, spread):
        return np.exp(-((yl-at)/height)**2 - (2-2*np.cos(s*t-angle))/spread**2)

    r = 2.9*bulge(119, 15, 1.78, .46) + 2.4*bulge(130, 16, -1.53, .46)
    r += 1.6*bulge(194, 82, np.pi, .32)                 # Achilles tendon
    r += 1.7*bulge(349, 119, -.13, .35)                # shin
    r += 4.2*bulge(344, 67, -2.28, .84) + 3.2*bulge(390, 57, 2.24, .83)
    r += 5.5*bulge(514, 29, 0, .57) - 1.9*bulge(513, 21, np.pi, .85)
    r += 2.9*bulge(560, 36, -.92, .70) + 2.2*bulge(633, 77, 1.09, .80)
    # Flatten the anterior face of the calf relative to its rounded rear.
    r -= 3.9*bulge(352, 87, 0, 1.20)
    u, v = (w+r)*np.sin(t), (d+r)*np.cos(t)
    yaw = np.deg2rad(-12 if left else 8)*np.clip((910-y)/590, 0, 1)
    a, b = np.cos(yaw), np.sin(yaw)
    return np.stack([x+a*u+b*v, np.broadcast_to(y,u.shape), z+a*v-b*u],axis=-1)*.001


def _leg(side):
    xyz = rings(side)
    front = np.cos(np.arange(xyz.shape[1])*(2*np.pi/xyz.shape[1]))
    k = .515 if side == 'L' else .495
    blush = np.exp(-((xyz[:,:,1]-k)/.050)**2)*(1+front)*.5
    tint = 1-blush[:,:,None]*[.004,.115,.095]
    skin = grid('Leg_'+side, xyz, 'skin', 'thigh_'+side, colors=tint, wrap=True)
    # Close both embedded ends on the same loops, preserving manifold winding.
    n, m = len(skin['vertices']), xyz.shape[1]
    i = np.arange(m)
    j = (i+1)%m
    caps = np.vstack([np.column_stack([i,np.full(m,n),j]),
                      np.column_stack([n-m+i,n-m+j,np.full(m,n+1)])])
    return part(skin['name'], np.vstack([skin['vertices'],xyz[[0,-1]].mean(axis=1)]),
                np.vstack([skin['faces'],caps]),'skin',skin['bone'],
                np.vstack([skin['uv'],[.5,0],[.5,1]]),
                np.vstack([skin['colors'],tint[[0,-1]].mean(axis=1)]))


def build(ctx):
    return [_leg('L'), _leg('R')]
