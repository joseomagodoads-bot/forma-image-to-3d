"""Satin bodice reconstructed as authored surfaces, using only Python and NumPy.

The source is a three-quarter illustrated portrait. The V-neck, thin shoulder
straps and diagonal drape are observed; side/back construction is inferred.
The bust study deliberately ends at Y=.88, instead of inventing a long skirt.
Coordinates: metres, Y up, +Z front. No modeler, mesh library or image mapping.
"""
from __future__ import annotations

import math
import numpy as np

TAU = math.tau
THICKNESS = .0021


def _unit(x):
    a = np.asarray(x, dtype=np.float64)
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-14)


def torso_radii(y):
    """Clothing radii; the root integrator may use these to keep skin inside."""
    y = np.asarray(y, dtype=float)
    ry = np.array([.88, .94, 1.02, 1.10, 1.17, 1.23, 1.30])
    rx = np.interp(y, ry, [.158, .154, .166, .190, .211, .219, .226])
    rz = np.interp(y, ry, [.109, .108, .115, .125, .128, .124, .115])
    return rx, rz


def neckline_y(x):
    """Front V-neck edge, for coordinating exposed skin and embroidery."""
    q = np.minimum(np.abs(np.asarray(x, dtype=float)) / .19, 1.0)
    return 1.015 + .19 * q - .007 * np.sin(np.minimum(q, 1.) * np.pi)


def _drape_field(x, y):
    """Small geometric ridges pulled from side seam toward opposite waist."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    d1 = y - (1.060 + .62 * x)
    d2 = y - (1.057 - .69 * x)
    envelope = np.exp(-((y - 1.072) / .16)**4)
    folds = np.zeros(np.broadcast(x, y).shape)
    for offset, amplitude, width in ((-.057, .0016, .006),
                                     (-.032, .0021, .005),
                                     (-.010, .0033, .0055),
                                     (.020, .0026, .006),
                                     (.046, .0016, .007)):
        d = d1 - offset
        folds += amplitude * np.exp(-(d / width)**2)
        folds -= amplitude * .35 * np.exp(-((d + width * 1.4)/(width * 1.2))**2)
    for offset in (-.042, -.016, .018, .044):
        folds += .00125 * np.exp(-((d2-offset)/.0065)**2)
    tension = .0006 * np.sin(96 * x + 13 * y) * np.exp(-((y-.94)/.08)**2)
    return folds * envelope + tension


def garment_front_surface(x, y, folds=True):
    """Z of the outer cloth, defined for points on its visible front face."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    rx, rz = torso_radii(y)
    q = np.clip(x / rx, -.999, .999)
    base = rz * np.sqrt(np.maximum(0., 1-q*q))
    bust = .063 * (np.exp(-((x-.10)/.083)**2) + np.exp(-((x+.10)/.083)**2))
    bust *= np.exp(-((y-1.147)/.075)**2)
    # The volume follows the paired chest surfaces but remains continuous.
    base += bust + .0027
    if folds:
        base += _drape_field(x, y)
    return float(base) if np.ndim(base) == 0 else base


def _part(name, v, f, uv, material='dress', bone='chest', colors=None):
    r = {'name': name, 'vertices': np.asarray(v, np.float32),
         'faces': np.asarray(f, np.int32), 'uv': np.asarray(uv, np.float32),
         'material': material, 'bone': bone, 'component': 'garment',
         'inferred': False}
    if colors is not None:r['colors'] = np.asarray(colors, np.float32)
    return r


def _ring_point(a, y):
    rx, rz = torso_radii(y)
    x = float(rx * math.cos(a)); front = math.sin(a)
    if front >= 0:
        z = garment_front_surface(x, y)
        # Maintain the ellipse's exactly matched sides and smooth front normals.
        z = float(rz*front + (z-float(rz*math.sqrt(max(.0, 1-(x/rx)**2)))) * front**1.7)
    else:
        z = float(rz * front - .0025)
        z -= .0011 * math.sin(11*a + 19*y) * math.exp(-((y-1.035)/.15)**2)
    return np.array([x, y, z])


def _top_y(a):
    if math.sin(a) < 0:
        return 1.180 + .025*math.cos(a)**2
    y=1.18
    for _ in range(5):
        rx,_=torso_radii(y)
        y=float(neckline_y(float(rx)*math.cos(a)))
    return y


def _bodice():
    n=112; rows=48
    outer=[]; uv=[]; colors=[]
    for iy in range(rows+1):
        t=iy/rows
        for j in range(n):
            a=TAU*j/n; s=math.sin(a)
            ymax=_top_y(a)
            y=.88 + (ymax-.88)*t
            p=_ring_point(a,y)
            outer.append(p);uv.append([j/n, t])
            # This modulation is subtle; the folds remain real 3D ridges.
            tint=1.0 + .025*math.sin(7*a+5*t)+.015*math.sin(19*a-7*t)
            colors.append([tint,tint,tint])
    outer=np.asarray(outer); inner=outer.copy()
    radial=inner[:,[0,2]]
    radial/=np.maximum(np.linalg.norm(radial,axis=1,keepdims=True),1e-9)
    inner[:,0]-=radial[:,0]*THICKNESS
    inner[:,2]-=radial[:,1]*THICKNESS
    v=np.vstack((outer,inner));uv=np.vstack((uv,uv));colors=np.vstack((colors,colors))
    size=len(outer);f=[]
    for iy in range(rows):
        for j in range(n):
            a=iy*n+j;b=iy*n+(j+1)%n;c=a+n;d=b+n
            f.extend(((a,c,b),(b,c,d)))
            f.extend(((a+size,b+size,c+size),(b+size,d+size,c+size)))
    for j in range(n):
        # Open garment edges are rolled into thickness instead of left as sheets.
        a=rows*n+j;b=rows*n+(j+1)%n;c=a+size;d=b+size
        f.extend(((a,c,b),(b,c,d)))
        a=j;b=(j+1)%n;c=a+size;d=b+size
        f.extend(((a,b,c),(b,d,c)))
    obj=_part('Garment/Satin_bodice_closed_shell',v,f,uv,colors=colors)
    obj['metadata']={'thickness_m':THICKNESS,'observed':'V-neck/black satin/directional folds',
                     'inferred':'side and back seam closure','cropped_at_y':.88}
    return obj


def _catmull(a, steps=9):
    p=np.asarray(a,float); p=np.vstack((p[0],p,p[-1]));out=[]
    for i in range(1,len(p)-2):
        p0,p1,p2,p3=p[i-1:i+3]
        for t in np.linspace(0,1,steps,endpoint=False):
            out.append(.5*((2*p1)+(-p0+p2)*t+(2*p0-5*p1+4*p2-p3)*t*t+(-p0+3*p1-3*p2+p3)*t*t*t))
    out.append(p[-1]);return np.asarray(out)


def _sweep(name, points, widths, depths, material='dress', bone='chest', sides=8, cap=True):
    p=np.asarray(points,float);w=np.broadcast_to(widths,(len(p),));dep=np.broadcast_to(depths,(len(p),))
    tangent=_unit(np.gradient(p,axis=0));u=[];last=np.array([1.,0,0])
    for t in tangent:
        q=last-t*np.dot(last,t)
        if np.linalg.norm(q)<.1:q=np.cross(t,[0,0,1])
        q=_unit(q);u.append(q);last=q
    u=np.asarray(u);b=np.cross(tangent,u)
    a=np.linspace(0,TAU,sides,endpoint=False)
    v=p[:,None,:]+u[:,None,:]*w[:,None,None]*np.cos(a)[None,:,None]+b[:,None,:]*dep[:,None,None]*np.sin(a)[None,:,None]
    v=v.reshape(-1,3);uv=np.array([[j/sides,i/(len(p)-1)] for i in range(len(p)) for j in range(sides)])
    f=[]
    for i in range(len(p)-1):
        for j in range(sides):
            a=i*sides+j;bb=i*sides+(j+1)%sides;c=a+sides;d=bb+sides
            f.extend(((a,bb,c),(bb,d,c)))
    if cap:
        n=len(v);v=np.vstack((v,p[0],p[-1]));uv=np.vstack((uv,[.5,0],[.5,1]))
        for j in range(sides):
            f.extend(((n,(j+1)%sides,j),(n+1,(len(p)-1)*sides+j,(len(p)-1)*sides+(j+1)%sides)))
    return _part(name,v,f,uv,material,bone)


def _straps():
    parts=[]
    for side,sign in [('L',-1),('R',1)]:
        guide=np.asarray([[.187,1.204,.147],[.199,1.255,.117],
                          [.215,1.310,.057],[.218,1.321,.005],
                          [.210,1.300,-.043],[.192,1.207,-.105]])
        guide[:,0]*=sign;curve=_catmull(guide,11)
        t=np.linspace(0,1,len(curve));width=.0044+.0005*np.sin(t*np.pi)
        parts.append(_sweep('Garment/Shoulder_strap_'+side,curve,width,.00095))
        for edge in (-1,1):
            seam=curve.copy();seam[:,0]+=edge*.00325
            seam[:,2]+=.0005*np.cos(np.linspace(0,np.pi,len(curve)))
            parts.append(_sweep('Garment/Strap_stitch_'+side+'_'+str(edge),seam,.00028,.00028,
                                'satin_seam',sides=5))
    return parts


def _overlap_panel():
    """A thin folded ribbon follows the oblique overlap visible in the portrait."""
    cols=70;rows=10;v=[];uv=[]
    for iy in range(rows+1):
        q=iy/rows*2-1
        for j in range(cols+1):
            t=j/cols;x=-.128+.322*t
            center=1.037+.62*x
            width=.013+.011*math.sin(math.pi*t)
            y=center+width*q
            z=garment_front_surface(x,y)+.0011+.0017*(1-q*q)*math.sin(math.pi*t)
            v.append([x,y,z]);uv.append([t,iy/rows])
    v=np.asarray(v);N=len(v);back=v.copy();back[:,2]-=.0015
    vv=np.vstack((v,back));uv=np.vstack((uv,uv));f=[]
    for i in range(rows):
        for j in range(cols):
            a=i*(cols+1)+j;b=a+1;c=a+cols+1;d=c+1
            f.extend(((a,b,c),(b,d,c),(a+N,c+N,b+N),(b+N,c+N,d+N)))
    # Ordered perimeter in the outer patch: its wall encloses actual cloth thickness.
    perimeter=list(range(cols+1))
    perimeter+=[i*(cols+1)+cols for i in range(1,rows+1)]
    perimeter+=[rows*(cols+1)+j for j in range(cols-1,-1,-1)]
    perimeter+=[i*(cols+1) for i in range(rows-1,0,-1)]
    for i,a in enumerate(perimeter):
        b=perimeter[(i+1)%len(perimeter)];f.extend(((a,a+N,b),(b,a+N,b+N)))
    return _part('Garment/Diagonal_wrap_overlap',vv,f,uv)


def _bindings():
    out=[]
    for name,hem in [('Neckline',False),('Lower_edge',True)]:
        points=[]
        for a in np.linspace(0,TAU,169):
            y=.881 if hem else _top_y(a)
            p=_ring_point(a,y);rad=_unit(np.array([p[0],0,p[2]]));p+=rad*.0007
            points.append(p)
        out.append(_sweep('Garment/'+name+'_rolled_binding',points,.00068,.00068,'satin_seam',sides=6))
    return out


def lace_anchors():
    """A lace agent should place open floral loops along these curved bands."""
    out={}
    for side,s in [('L',-1),('R',1)]:
        out[side]={'band_path':[[s*.190,1.232,.137],[s*.225,1.245,.123],
                               [s*.267,1.257,.095],[s*.299,1.247,.070],
                               [s*.305,1.218,.040]],
                   'band_width_m':.029,'thread_radius_m':.00042,
                   'bone':'shoulder_'+side,'note':'loop positions infer off-shoulder drape'}
    return out


def build(ctx=None):
    # ctx is accepted for the shared component protocol; parameters are specific to this study.
    parts=[_bodice(),_overlap_panel()]+_straps()+_bindings()
    for p in parts:
        if not np.isfinite(p['vertices']).all():raise ValueError(p['name']+': non-finite geometry')
        if p['faces'].min()<0 or p['faces'].max()>=len(p['vertices']):raise ValueError(p['name']+': invalid index')
    return parts


def selftest():
    parts=build({});report=[]
    for p in parts:
        v=p['vertices'].astype(np.float64);f=p['faces']
        tri=v[f];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
        edges=np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]));edges=np.sort(edges,axis=1)
        _,counts=np.unique(edges,axis=0,return_counts=True)
        volume=float(np.sum(np.einsum('ij,ij->i',tri[:,0],np.cross(tri[:,1],tri[:,2])))/6)
        assert np.isfinite(v).all() and area.min()>1e-14,p['name']
        report.append({'name':p['name'],'vertices':len(v),'triangles':len(f),'open_edges':int((counts==1).sum()),
                       'nonmanifold_edges':int((counts>2).sum()),'signed_volume':volume,'minimum_double_area':float(area.min())})
    return report


if __name__=='__main__':
    import json
    print(json.dumps(selftest(),indent=2))
