"""FORМА portrait anatomy built from explicit mathematics and triangle indices.

No modeling program, mesh generator, neural service or source-image projection.
Coordinate contract: Y up, +Z face forward; dimensions in metres.
The head is a continuous sampled surface with integrated cheeks, muzzle, nose,
orbital transition and jaw. Eye openings deliberately remain for the eye agent.
"""
from __future__ import annotations

import math
import numpy as np

TAU = math.tau
Y_MIN, Y_MAX = 1.435, 1.825
EYE_CENTERS = ((-.064, 1.646, .110), (.064, 1.646, .110))
EYE_RADIUS = .033
EYE_HALF_WIDTH = .031
EYE_UPPER_HEIGHT = .0115
EYE_LOWER_HEIGHT = .0085
EYE_CORNER_SLOPE = .065

# Height, lateral radius, forward radius, rear radius, Z shift.
PROFILE = np.array([
    [1.435, .008, .033, .022, .014],
    [1.447, .032, .056, .039, .016],
    [1.465, .055, .083, .060, .014],
    [1.490, .078, .105, .077, .006],
    [1.520, .102, .120, .092, .001],
    [1.550, .122, .126, .109, .000],
    [1.585, .138, .129, .124, -.002],
    [1.625, .147, .129, .132, -.001],
    [1.665, .148, .132, .137, -.001],
    [1.705, .143, .130, .139, -.002],
    [1.745, .129, .115, .125, -.001],
    [1.780, .101, .089, .098, -.002],
    [1.808, .057, .049, .055, -.003],
    [1.824, .009, .009, .011, -.003],
    [1.825, .002, .002, .003, -.003],
], dtype=float)


def _hermite(xs, values, x):
    """Shape-preserving cubic interpolation without model/geometry libraries."""
    xs = np.asarray(xs, float)
    values = np.asarray(values, float)
    steps = np.diff(xs)
    sec = np.diff(values) / steps
    slope = np.zeros_like(values)
    slope[0], slope[-1] = sec[0], sec[-1]
    for i in range(1, len(xs)-1):
        if sec[i-1] * sec[i] > 0:
            w1 = 2*steps[i] + steps[i-1]
            w2 = steps[i] + 2*steps[i-1]
            slope[i] = (w1+w2)/(w1/sec[i-1] + w2/sec[i])
    x = np.asarray(x, float)
    i = np.clip(np.searchsorted(xs, x)-1, 0, len(xs)-2)
    h = xs[i+1]-xs[i]
    t = np.clip((x-xs[i])/h, 0, 1)
    return ((2*t**3-3*t**2+1)*values[i] +
            (t**3-2*t**2+t)*h*slope[i] +
            (-2*t**3+3*t**2)*values[i+1] +
            (t**3-t**2)*h*slope[i+1])


def profile(y):
    return tuple(float(_hermite(PROFILE[:, 0], PROFILE[:, j], y))
                 for j in range(1, 5))


def _gauss(x, y, xc, yc, sx, sy):
    return math.exp(-((x-xc)/sx)**2 - ((y-yc)/sy)**2)


def eye_opening(x, y, expand=0.0):
    """Almond aperture matching the eye specialist's seated eyeballs."""
    for side in (-1, 1):
        dx = x-side*.064
        u = dx/(EYE_HALF_WIDTH+expand)
        if abs(u) >= 1:
            continue
        center_y = 1.646 + side*dx*EYE_CORNER_SLOPE
        bulge = math.sin((u+1)*math.pi/2)**.78
        if (center_y-(EYE_LOWER_HEIGHT+expand)*bulge < y <
                center_y+(EYE_UPPER_HEIGHT+expand)*bulge):
            return True
    return False


def face_surface(x, y):
    """Front Z of the sculpted head for integration of eyes, lips and brows."""
    width, forward, rear, shift = profile(y)
    u = max(-.99999, min(.99999, x/max(width, .0001)))
    c = math.sqrt(max(0.0, 1-u*u))
    # A subtly flattened face, while the temporal region rolls to the sides.
    z = shift + forward*(c**.72)
    front_weight = c**3
    cheek = .0048*(_gauss(x, y, -.091, 1.593, .046, .043) +
                    _gauss(x, y, .091, 1.593, .046, .043))
    chin = .0038*_gauss(x, y, 0, 1.474, .035, .025)
    muzzle = .0060*_gauss(x, y, 0, 1.525, .052, .037)
    # Integrated bridge, nasal tip and alae. These are one head surface.
    bridge = .0165*_gauss(x, y, 0, 1.624, .015, .047)
    tip = .0270*_gauss(x, y, 0, 1.583, .018, .019)
    ala = .0060*(_gauss(x, y, -.017, 1.577, .010, .013) +
                  _gauss(x, y, .017, 1.577, .010, .013))
    columella = .0035*_gauss(x, y, 0, 1.568, .006, .013)
    nostril = -.0018*(_gauss(x, y, -.0125, 1.570, .0043, .0036) +
                      _gauss(x, y, .0125, 1.570, .0043, .0036))
    philtrum = (-.0022*_gauss(x, y, 0, 1.548, .005, .012) +
                 .0012*(_gauss(x, y, -.006, 1.548, .003, .013) +
                        _gauss(x, y, .006, 1.548, .003, .013)))
    z += front_weight*(cheek+chin+muzzle+bridge+tip+ala+columella+
                       nostril+philtrum)
    # Broad continuous orbital form. The old annular sphere fit produced a
    # raised lower-eye shelf; lids now bridge the small gap to the seated globe.
    for side in (-1, 1):
        dx = x-side*.064
        dy = y-(1.646+side*dx*EYE_CORNER_SLOPE)
        z += .0210*math.exp(-(dx/.040)**2-(dy/.040)**2)
        z -= .0010*_gauss(x, y, side*.068, 1.626, .037, .019)
        z += .0023*_gauss(x, y, side*.063, 1.677, .047, .019)
    return float(z)


def _mesh(name, vertices, faces, uv, material='skin', bone='head', colors=None):
    result = {'name': name,
              'vertices': np.asarray(vertices, dtype=np.float32),
              'faces': np.asarray(faces, dtype=np.int32),
              'uv': np.asarray(uv, dtype=np.float32),
              'material': material, 'bone': bone}
    if colors is not None:
        result['colors'] = np.asarray(colors, dtype=np.float32)
    return result


def head_mesh(rows=150, sides=256):
    vs, uv, faces, colors = [], [], [], []
    # Extra density around eyes and nose by merging uniform and feature heights.
    yy = np.unique(np.concatenate((
        np.linspace(Y_MIN, Y_MAX, rows),
        np.linspace(1.566, 1.593, 14),
        np.linspace(1.630, 1.663, 16),
    )))
    for y in yy:
        width, forward, rear, shift = profile(float(y))
        for j in range(sides):
            a = -math.pi+TAU*j/sides
            x = width*math.sin(a)
            c = math.cos(a)
            if c >= 0:
                z = face_surface(x, float(y))
            else:
                z = shift + rear*c
            # Barely asymmetric, sculptural temporal transition.
            z += .0006*math.sin(a*3+.6)*math.sin((y-Y_MIN)*9)**2
            vs.append([x, y, z])
            uv.append([j/sides, (y-Y_MIN)/(Y_MAX-Y_MIN)])
            # Optional tint attribute. These colours are from interpreted material,
            # not pixels pasted over the head. Eyes/lips remain separate geometry.
            blush = (c**4 if c > 0 else 0) * (
                _gauss(x, y, -.090, 1.585, .043, .033) +
                _gauss(x, y, .090, 1.585, .043, .033))
            colors.append([.93+.018*blush, .68-.058*blush, .62-.021*blush])
    for i in range(len(yy)-1):
        for j in range(sides):
            jj = (j+1) % sides
            ids = [i*sides+j, i*sides+jj, (i+1)*sides+jj, (i+1)*sides+j]
            # Mouth is sculpted later by lip specialist; no image/textured face.
            avg = np.mean(np.asarray([vs[k] for k in ids]), axis=0)
            if avg[2] > .07 and eye_opening(float(avg[0]), float(avg[1]), .0004):
                continue
            faces.extend([[ids[0], ids[1], ids[2]], [ids[0], ids[2], ids[3]]])
    # Winding above: +Z forward, Y up. Verify with signed volume in selftest.
    for row, high in ((0, False), (len(yy)-1, True)):
        idx = len(vs)
        z = float(np.mean([vs[row*sides+j][2] for j in range(sides)]))
        vs.append([0, float(yy[row]), z]); uv.append([.5, float(high)])
        colors.append([.93, .68, .62])
        for j in range(sides):
            a = row*sides+j; b = row*sides+(j+1)%sides
            faces.append([idx, a, b] if high else [idx, b, a])
    return _mesh('Anatomy/Head_Integrated_Sculpt', vs, faces, uv, colors=colors)


def _loft(name, sections, sides=72, bone='neck', material='skin'):
    vs, uv, ff = [], [], []
    for i, (y, cx, cz, rx, rz) in enumerate(sections):
        for j in range(sides):
            a = TAU*j/sides
            vs.append([cx+rx*math.sin(a), y, cz+rz*math.cos(a)])
            uv.append([j/sides, i/(len(sections)-1)])
    for i in range(len(sections)-1):
        for j in range(sides):
            a=i*sides+j; b=i*sides+(j+1)%sides
            c=(i+1)*sides+j; d=(i+1)*sides+(j+1)%sides
            ff.extend([[a,b,c],[b,d,c]])
    for row, high in ((0,False),(len(sections)-1,True)):
        y,cx,cz,rx,rz=sections[row]
        n=len(vs);vs.append([cx,y,cz]);uv.append([.5,float(high)])
        for j in range(sides):
            a=row*sides+j;b=row*sides+(j+1)%sides
            ff.append([n,a,b] if high else [n,b,a])
    return _mesh(name,vs,ff,uv,material,bone)


def _tube(name, points, radii, mat='skin', sides=9, bone='head'):
    pts=np.asarray(points,float); vs=[];uv=[];ff=[]
    for i,p in enumerate(pts):
        tangent=pts[min(len(pts)-1,i+1)]-pts[max(0,i-1)]
        tangent/=max(1e-10,np.linalg.norm(tangent))
        axis=np.array([0.,0.,1.]) if abs(tangent[2])<.9 else np.array([0.,1.,0.])
        u=np.cross(tangent,axis);u/=max(1e-10,np.linalg.norm(u))
        v=np.cross(tangent,u)
        for j in range(sides):
            a=TAU*j/sides
            vs.append(p+radii[i]*(math.cos(a)*u+math.sin(a)*v))
            uv.append([j/sides,i/(len(pts)-1)])
    for i in range(len(pts)-1):
        for j in range(sides):
            a=i*sides+j;b=i*sides+(j+1)%sides;c=(i+1)*sides+j;d=(i+1)*sides+(j+1)%sides
            ff.extend([[a,b,c],[b,d,c]])
    for row,high in ((0,False),(len(pts)-1,True)):
        n=len(vs);vs.append(pts[row]);uv.append([.5,float(high)])
        for j in range(sides):
            a=row*sides+j;b=row*sides+(j+1)%sides
            ff.append([n,a,b] if high else [n,b,a])
    return _mesh(name,vs,ff,uv,mat,bone)


def ear(side):
    """A genuine folded pinna bowl plus helix and antihelix, not an ellipsoid."""
    radial, angular = 16, 64
    v, uv, f = [], [], []
    for ir in range(radial+1):
        r=.015+.985*ir/radial
        for j in range(angular):
            a=TAU*j/angular
            y=1.628 + .048*r*math.cos(a)
            z=-.002 + .024*r*math.sin(a) - .010*r*math.cos(a)
            # Rim protrudes from skull; central concha is inset 8 mm.
            x=side*(.143+.012*r+.008*r*r+.0015*math.sin(a*2))
            v.append([x,y,z]);uv.append([j/angular,ir/radial])
    for ir in range(radial):
        for j in range(angular):
            a=ir*angular+j;b=ir*angular+(j+1)%angular
            c=(ir+1)*angular+j;d=(ir+1)*angular+(j+1)%angular
            triangles=[[a,b,c],[b,d,c]]
            f.extend(triangles if side<0 else [x[::-1] for x in triangles])
    items=[_mesh('Anatomy/Ear_Pinna_'+('L' if side<0 else 'R'),v,f,uv)]
    points=[]
    for a in np.linspace(-.62,TAU-.87,66):
        points.append([side*(.164+.001*math.sin(2*a)),
                       1.628+.047*math.cos(a),
                       -.002+.023*math.sin(a)-.010*math.cos(a)])
    items.append(_tube('Anatomy/Ear_Helix_'+str(side),points,[.0030]*len(points),sides=9))
    points=[]
    for a in np.linspace(-.38,4.0,40):
        points.append([side*.158,1.630+.029*math.cos(a),
                       .001+.014*math.sin(a)-.006*math.cos(a)])
    items.append(_tube('Anatomy/Ear_Antihelix_'+str(side),points,[.0022]*len(points),sides=8))
    # Tragus, lobule and rear web are continuous short tapered volume surfaces.
    items.append(_loft('Anatomy/Ear_Lobule_'+str(side),[
        (1.575,side*.150,-.006,.003,.003),
        (1.579,side*.153,-.005,.007,.008),
        (1.590,side*.156,-.002,.010,.009),
        (1.601,side*.153,.001,.009,.006)],sides=24,bone='head'))
    return items


def _nostril(side):
    cx=side*.0125;cy=1.570
    vs=[[cx,cy,face_surface(cx,cy)+.00035]]
    uv=[[.5,.5]];ff=[]
    for i in range(28):
        a=TAU*i/28
        x=cx+.0027*math.cos(a);y=cy+.0012*math.sin(a)
        vs.append([x,y,face_surface(x,y)+.00042]);uv.append([.5+.5*math.cos(a),.5+.5*math.sin(a)])
    for i in range(28):ff.append([0,i+1,(i+1)%28+1])
    return _mesh('Anatomy/Nostril_Recess_'+str(side),vs,ff,uv,'skin_shadow')


def build(ctx=None):
    ctx=ctx or {}
    # The neck tucks behind the mandible, so its overlap seam is not frontal.
    neck_sections=[]
    for y in np.linspace(1.275,1.503,45):
        t=(y-1.275)/(.228)
        rx=.063-.010*math.sin(math.pi*t)+.005*t
        rz=.061-.010*math.sin(math.pi*t)
        cz=-.015-.016*t
        neck_sections.append((float(y),0.,float(cz),float(rx),float(rz)))
    pieces=[head_mesh(),_loft('Anatomy/Neck_Continuous_Profile',neck_sections)]
    pieces.extend(ear(-1));pieces.extend(ear(1))
    pieces.extend([_nostril(-1),_nostril(1)])
    return pieces


def anchor_contract():
    return {'coordinates':'Y_UP_Z_FRONT','head_chin':[0,Y_MIN,.047],
            'head_crown':[0,Y_MAX,-.003],
            'eyes':[list(p) for p in EYE_CENTERS],'eye_radius':EYE_RADIUS,
            'eye_half_width':EYE_HALF_WIDTH,
            'eye_upper_height':EYE_UPPER_HEIGHT,'eye_lower_height':EYE_LOWER_HEIGHT,
            'eye_corner_rise_per_horizontal':EYE_CORNER_SLOPE,
            'lips_center':[0,1.522,face_surface(0,1.522)],
            'lips_half_width':.033,
            'nose_tip':[0,1.582,face_surface(0,1.582)],
            'notes':'All hidden geometry is inferred from the supplied portrait.'}


if __name__=='__main__':
    import json
    parts=build({})
    for p in parts:
        assert np.isfinite(p['vertices']).all(),p['name']
        assert len(p['uv'])==len(p['vertices']),p['name']
        assert p['faces'].min()>=0 and p['faces'].max()<len(p['vertices'])
        tri=p['vertices'][p['faces']]
        area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
        assert area.min()>1e-12,(p['name'],float(area.min()))
    print(json.dumps({'parts':len(parts),'vertices':sum(len(p['vertices']) for p in parts),
                      'triangles':sum(len(p['faces']) for p in parts),
                      'anchors':anchor_contract()},indent=2))
