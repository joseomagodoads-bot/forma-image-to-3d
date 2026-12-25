"""One continuous loft per arm, with a short antecubital crease on the lifted side."""
from functools import lru_cache
import numpy as np
from code_mesh import unit, normals
from loom import part, grid, smooth

_STEPS = 4
# Shoulder-relative stations in mm: drop, lateral center, z, width and depth radii.
_SHOULDER = [
    (-39,149, 0, 9,15), (-36,155,0,21,27), (-30,163,0,30,36),
    (-21,171, 0,39,43), (-10,177,0,45,47), (0,181,0,47,49),
    (16,184, 2,48,50), (39,188, 3,47,49), (67,193,4,44,47),
    (97,198, 5,42,46), (125,202,7,41,45), (150,206,9,40,43)
]

# The two opposed contour lines have different travel distances around the bend.
# Each station gives x, (y,z) of the inner and outer contours, width radius,
# inclination of the width axis in degrees, and optional depth-axis x component.
_RIGHT = [
    (226,1228,106,1216,19,39,0), (233,1209,110,1187,27,37,0),
    (240,1194,113,1158,34,35,0), (245,1186,115,1131,49,34,0),
    (247,1182,117,1113,70,34,0), (248,1181,119,1106,99,34,0),
    (247,1183,121,1111,130,34,0), (244,1188,123,1128,158,35,0),
    (239,1196,126,1151,182,37,1), (232,1209,131,1177,200,38,4),
    (224,1229,139,1202,211,36,9), (216,1251,149,1227,215,33,14),
    (207,1273,159,1255,218,29,19), (198,1294,168,1283,218,26,23),
    (189,1313,174,1309,217,24.5,25)
]
_LEFT = [
    (-211,1217,53,1213,-31,39,-2), (-216,1190,54,1182,-26,37,-3),
    (-221,1163,54,1153,-21,35,-3), (-224,1140,53,1125,-18,33,-2),
    (-225,1123,53,1099,-12,33,0), (-222,1109,58,1075,-3,34,3),
    (-218,1090,69,1051, 9,36,7,-1), (-211,1066,83,1028,22,37,11,-2),
    (-202,1040,96,1004,39,35,14,-3), (-192,1012,108,981,56,32,16,-3),
    (-182,982,119,956,72,29,17,-3), (-173,954,130,932,87,26,18,-3),
    (-164,929,140,911,100,24.5,18,-2.5)
]

@lru_cache(maxsize=2)
def _stations(s):
    rows = []
    high = s > 0
    for h, x, z, a, b in _SHOULDER:
        # The raised shoulder is slightly higher and the humerus angles forward.
        k = max(0, h)/150 if high else 0
        rows.append([s*(x+13*k), (1398 if high else 1392)-h, z+42*k,
                     a, 0, 0, 0, 0, b+2*k])
    for x, y1, z1, y2, z2, a, deg, *dx in (_RIGHT if high else _LEFT):
        t = np.radians(deg)
        rows.append([x, (y1+y2)/2, (z1+z2)/2, a*np.cos(t), a*np.sin(t), 0,
                     dx[0] if dx else 0, (y1-y2)/2, (z1-z2)/2])
    wrist = np.array([181,1329,195] if high else [-157,901,130])
    axis = np.array([2,1,0] if high else [3,1,0])/np.sqrt(5 if high else 10)
    tangent = np.array([-1,2,0])/np.sqrt(5) if high else np.array([.30,-.90,np.sqrt(.1)])
    depth = np.cross(tangent,axis)
    for mm, a, b in [(0,24,20), (6,22,17), (13,15,10), (15,6,4)]:
        rows.append(np.r_[wrist+mm*tangent, a*axis, b*depth])
    rings = smooth(rows,_STEPS).reshape(-1,3,3)*.001
    straight = rings[:(len(_SHOULDER)-1)*_STEPS+1]
    straight[:,1,1:] = 0.
    straight[:,2,:2] = 0.
    return rings

def upper(s, theta, y, offset=0.):
    """Upper-arm surface in metres. Angle starts at +Z and increases towards +X."""
    theta, y, offset = np.broadcast_arrays(theta, y, offset)
    p = _stations(s)[(len(_SHOULDER)-1)*_STEPS::-1]
    def field(i, j):
        return np.interp(y, p[:,0,1], p[:,i,j])
    x = field(0,0)+(field(1,0)+offset)*np.sin(theta)
    z = field(0,2)+(field(2,2)+offset)*np.cos(theta)
    return np.stack([x,y,z],axis=-1)

def _blend_shoulder(mesh, count):
    """Match the exposed shoulder highlight to the torso across their intersection."""
    from torso import profile, skinpos
    v = mesh['vertices']
    n = normals(v,mesh['faces'])
    pts = v[:count].astype(float)
    x, y, z = pts.T
    cx, cz, rx, rz = profile(y)
    # Invert the flattened thorax by intersecting each radial ray in the XZ plane.
    theta = np.arctan2((x-cx)/rx,(z-cz)/rz)
    def det(p):
        return (x-cx)*(p[:,2]-cz)-(z-cz)*(p[:,0]-cx)
    for _ in range(2):
        base = skinpos(theta,y)
        step = skinpos(theta+.001,y)
        theta -= .001*det(base)/(det(step)-det(base))
    base = skinpos(theta,y)
    normal = unit(np.cross(skinpos(theta+.001,y)-base,skinpos(theta,y+.0001)-base))
    dist = np.sum((pts-base)*normal,axis=1)
    weight = np.exp(-(dist/.014)**2)*np.clip((y-1.344)/.034,0,1)
    n[:count] = unit(n[:count]+weight[:,None]*(normal-n[:count]))
    mesh['normals'] = n
    return mesh

def _arm(s):
    side = 'R' if s > 0 else 'L'
    center, width, depth = _stations(s).transpose(1,0,2)
    count = 40
    i = np.arange(count)
    j = (i+1)%count
    t = (2*np.pi*i/count)[:,None]
    points = center[:,None]+width[:,None]*np.sin(t)+depth[:,None]*np.cos(t)
    skin = grid('Arm_'+side,points,'skin','upper_arm_'+side,wrap=True,flip=True)
    n = len(skin['vertices'])
    # Both end caps are embedded, one under the shoulder and one inside the palm.
    caps = np.vstack([np.column_stack([i,j,np.full(count,n)]),
                      np.column_stack([n-count+j,n-count+i,np.full(count,n+1)])])
    mesh = part(skin['name'], np.vstack([skin['vertices'],center[[0,-1]]]),
                np.vstack([skin['faces'],caps]),'skin',skin['bone'],
                np.vstack([skin['uv'],[.5,0],[.5,1]]))
    return _blend_shoulder(mesh,9*_STEPS*count)

def build(ctx):
    return [_arm(-1),_arm(1)]
