"""B06. Screen contours from the reference. Hidden profiles, calf depths,
and rear recesses of the knees are inferred from the pose guide.
"""
import numpy as np
from loom import grid, part

MATS = {}

# Each row gives screen y, silhouette edges, center z and sagittal radius.
# The right knee crosses IN FRONT of the standing leg.
_PROFILE = {
    'L': [
        (760,308,438,-13,75),(780,296,444,-16,83),(804,287,449,-18,90),
        (840,284,450,-20,92),(875,286,450,-21,91),(900,289,451,-22,89),
        (935,296,453,-22,85),(970,306,455,-22,81),(1010,319,457,-21,75),
        (1055,333,459,-19,68),(1105,348,461,-18,60),(1145,359,462,-16,53),
        (1173,364,460,-15,51),(1202,367,456,-16,48),(1235,367,456,-18,48),
        (1270,366,463,-18,53),(1300,367,469,-16,57),(1330,371,474,-12,57),
        (1360,378,476,-6,54),(1400,392,477,3,47),(1450,410,479,16,40),
        (1490,423,481,27,35),(1520,432,486,35,32),(1540,437,491,41,31),
        (1556,439,497,47,32),(1571,439,499,54,33),(1587,440,499,60,34)
    ],
    'R': [
        (760,468,607,12,76),(780,464,617,17,85),(803,460,626,23,91),
        (840,457,629,32,94),(878,455,628,42,94),(900,453,626,48,91),
        (935,448,619,58,87),(975,442,606,70,81),(1020,438,587,83,75),
        (1060,433,568,95,69),(1100,427,550,105,63),(1135,423,536,113,59),
        (1156,422,530,117,56),(1174,422,530,118,55),(1188,424,535,116,53),
        (1203,429,547,110,51),(1226,444,565,98,49),(1252,462,580,82,51),
        (1280,478,591,64,54),(1310,494,598,44,55),(1340,512,603,24,52),
        (1375,533,609,1,46),(1410,551,615,-22,40),(1435,562,621,-39,37),
        (1457,570,630,-54,36),(1473,573,637,-64,37),
        (1488,574,642,-69,37),(1504,577,645,-70,38)
    ]
}


def _curve(rows):
    a = np.asarray(rows, float)
    y, q = a[:, 0], a[:, 1:]
    h = np.diff(y)[:, None]
    d = np.diff(q, axis=0)/h
    slopes = np.vstack([d[0], (h[1:]*d[:-1]+h[:-1]*d[1:])/(h[1:]+h[:-1]), d[-1]])
    slopes[1:-1][d[1:]*d[:-1] <= 0] = 0
    return y, q, slopes


_CURVES = {s: _curve(rows) for s, rows in _PROFILE.items()}


def section(s, y):
    """Ellipse (x center, z center, x radius, z radius) for shorts and feet."""
    knots, q, d = _CURVES[s]
    y = np.clip(y, knots[0], knots[-1])
    i = np.clip(np.searchsorted(knots, y)-1, 0, len(knots)-2)
    h = (knots[i+1]-knots[i])[..., None]
    t = (y-knots[i])[..., None]/h
    p = q[i]+(q[i+1]-q[i])*t*t*(3-2*t)
    p += h*t*(1-t)*((1-t)*d[i]-t*d[i+1])
    left, right, z, r = np.moveaxis(p, -1, 0)
    return (left+right)/2, z, (right-left)/2, r


def _leg(side):
    end = _PROFILE[side][-1][0]
    y = np.linspace(760, end, 212)[:, None]
    n = 64
    a = np.arange(n)*(2*np.pi/n)
    xc, zc, rx, rz = section(side, y)
    u, v = np.sin(a), np.cos(a)
    # Ease into the inset foot ring and keep the lower end cap under the skin.
    taper=1-.14*np.clip(1-(end-y)/14,0,1)**2
    x, z = xc+u*rx*taper, zc+v*rz*taper
    outward = -1 if side == 'L' else 1
    k = 1173 if side == 'L' else 1174
    length = end-16-k
    def oval(cy, sy, angle, width):
        return np.exp(-((y-cy)/sy)**2 + 2*(np.cos(a-angle)-1)/(width*width))
    # Quadriceps, kneecap, popliteal fossa and the two gastrocnemius heads.
    direction = -.12 if side == 'L' else -.44
    detail = (2.6*oval(k-95,73,.54*outward,.64)
              + 2.0*oval(k-46,31,-.57*outward,.43)
              + 5.2*oval(k+4,25,direction,.51)
              - 1.2*oval(k+32,9,direction,.56)
              - 4.0*oval(k+3,17,np.pi,.63)
              + 2.8*oval(k+.31*length,.18*length,np.pi+.36*outward,.44)
              + 2.4*oval(k+.36*length,.16*length,np.pi-.48*outward,.39)
              + 1.7*oval(k+.39*length,.28*length,direction,.24)
              + 1.5*oval(k+length-40,35,np.pi,.25))
    # Preserve the exact joining rings for clothing and foot meshes.
    fade = np.clip((y-940)/50,0,1)*np.clip((end-y-32)/30,0,1)
    z += v*detail*fade**2*(3-2*fade)
    tint = (oval(k+6,37,direction,1.05)+.5*oval(end-27,25,1.52*outward,.52))
    colors = 1 + tint[...,None]*np.array([.018,-.044,-.044])
    xyz = np.stack([x,np.broadcast_to(y,x.shape),z],axis=-1)
    name, bone = 'Leg_'+side, 'thigh_'+side
    mesh = grid(name,xyz,'skin',bone,wrap=True,colors=colors)
    i = np.arange(n)
    j = (i+1)%n
    m = len(mesh['vertices'])
    faces = np.vstack([mesh['faces'],np.column_stack([i,np.full(n,m),j]),
                       np.column_stack([m-n+i,m-n+j,np.full(n,m+1)])])
    return part(name,np.vstack([mesh['vertices'],xyz[[0,-1]].mean(axis=1)]),
                faces,'skin',bone,np.vstack([mesh['uv'],[.5,0],[.5,1]]),
                np.vstack([mesh['colors'],colors[[0,-1]].mean(axis=1)]))


def build(ctx):
    return [_leg(s) for s in ('L','R')]
