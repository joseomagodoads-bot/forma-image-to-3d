"""FORـMA eye specialist: almond apertures, orbital lids, radial iris fibres.

Pure Python + NumPy. No modeler, external geometry engine, reconstruction API,
source-image texture or painted highlight. Y up, +Z forward, dimensions metres.
"""
from __future__ import annotations
import math
from pathlib import Path
import importlib.util
import numpy as np

_spec=importlib.util.spec_from_file_location('forma_anatomy_eye_contract',Path(__file__).with_name('anatomy.py'))
anatomy=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(anatomy)

TAU=math.tau
CY=1.646
CZ=.110
R=.033
W=.031
HU=.0115
HL=.0085
CORNER_SLOPE=.065


def _mesh(name,v,f,uv,material,colors=None):
    result={'name':name,'vertices':np.asarray(v,np.float32),'faces':np.asarray(f,np.int32),
      'uv':np.asarray(uv,np.float32),'material':material,'bone':'head',
      'component':'eyes','inferred':True}
    if colors is not None:result['colors']=np.asarray(colors,np.float32)
    return result


def _bulge(u):
    return max(0.,math.sin((max(-1.,min(1.,u))+1)*math.pi*.5))**.78


def _boundary(side,u,upper=True,expanded=0):
    dx=(W+expanded)*u
    x=side*.064+dx
    y=CY+side*dx*CORNER_SLOPE+(HU+expanded)*_bulge(u) if upper else CY+side*dx*CORNER_SLOPE-(HL+expanded)*_bulge(u)
    return x,y


def _sphere_z(side,x,y):
    dx=x-side*.064;dy=y-CY
    return CZ+math.sqrt(max(.0000001,R*R-dx*dx-dy*dy))


def _inside(side,x,y,margin=.0001):
    dx=x-side*.064;u=dx/W
    if abs(u)>=1:return False
    top=CY+side*dx*CORNER_SLOPE+HU*_bulge(u)-margin
    bottom=CY+side*dx*CORNER_SLOPE-HL*_bulge(u)+margin
    return bottom<=y<=top


def _tube(name,points,radii,material,sides=6):
    pts=np.asarray(points,float);rad=np.asarray(radii,float)
    tang=np.gradient(pts,axis=0);tang/=np.maximum(1e-12,np.linalg.norm(tang,axis=1)[:,None])
    frame=[];prev=None
    for t in tang:
        if prev is None:
            ref=np.array([0,0,1.]) if abs(t[2])<.9 else np.array([0,1.,0])
            u=np.cross(t,ref);u/=max(1e-12,np.linalg.norm(u))
        else:
            u=prev-np.dot(prev,t)*t;u/=max(1e-12,np.linalg.norm(u))
        frame.append(u);prev=u
    frame=np.asarray(frame);other=np.cross(tang,frame)
    vertices=[];uv=[];faces=[]
    for i,p in enumerate(pts):
        for j in range(sides):
            a=TAU*j/sides
            vertices.append(p+rad[i]*(math.cos(a)*frame[i]+math.sin(a)*other[i]))
            uv.append([j/sides,i/max(1,len(pts)-1)])
    for i in range(len(pts)-1):
        for j in range(sides):
            a=i*sides+j;b=i*sides+(j+1)%sides;c=a+sides;d=b+sides
            faces.extend([[a,b,c],[b,d,c]])
    n=len(vertices);vertices.extend([pts[0],pts[-1]]);uv.extend([[.5,0],[.5,1]])
    for j in range(sides):
        faces.extend([[n,(j+1)%sides,j],
          [n+1,(len(pts)-1)*sides+j,(len(pts)-1)*sides+(j+1)%sides]])
    return _mesh(name,vertices,faces,uv,material)


def _merge(items,name):
    if len(items)==1:return items[0]
    v=[];f=[];uv=[];n=0
    for m in items:
        v.append(m['vertices']);f.append(m['faces']+n);uv.append(m['uv']);n+=len(m['vertices'])
    result=dict(items[0]);result.update(name=name,vertices=np.concatenate(v),faces=np.concatenate(f),uv=np.concatenate(uv))
    return result


def sclera(side,segments=120,rings=22):
    """Visible white is an almond-cut spherical dome, backed by a closed shell."""
    cx=side*.064;v=[[cx,CY,CZ+R]];uv=[[.5,.5]];col=[[.92,.91,.90]];f=[]
    for i in range(1,rings+1):
        t=i/rings
        for j in range(segments):
            angle=TAU*j/segments;u=math.cos(angle)
            bx,by=_boundary(side,u,math.sin(angle)>=0,expanded=.00022)
            x=cx+(bx-cx)*t;y=CY+(by-CY)*t
            z=_sphere_z(side,x,y)+.00025
            v.append([x,y,z]);uv.append([.5+(x-cx)/(2*W),.5+(y-CY)/(.031)])
            corner=(abs(u)**5)*t*t
            shadow=.06*t**5+.055*corner
            col.append([.92-shadow,.91-shadow-.040*corner,.90-shadow-.025*corner])
    for j in range(segments):f.append([0,1+j,1+(j+1)%segments])
    for i in range(rings-1):
        for j in range(segments):
            a=1+i*segments+j;b=1+i*segments+(j+1)%segments;c=a+segments;d=b+segments
            f.extend([[a,c,b],[b,c,d]])
    # Close the shell inside the orbit so side/back views never reveal a floating plane.
    bottom=len(v);v.append([cx,CY,.102]);uv.append([.5,.5]);col.append([.96,.94,.95])
    for j in range(segments):
        a=1+(rings-1)*segments+j;b=1+(rings-1)*segments+(j+1)%segments
        f.append([bottom,b,a])
    return _mesh('Eyes/Sclera_'+str(side),v,f,uv,'eye_white',col)


def _iris_colour(angle,r):
    """A deterministic iris field: radial crypts and streaks, not image projection."""
    # r maps pupil rim to limbus. Fine lines travel radially instead of concentric rings.
    fil=(math.sin(angle*47+.95*math.sin(angle*11)+r*3.5)*.52+
         math.sin(angle*97+math.sin(r*10+angle*7))*.27+
         math.cos(angle*23-r*7)*.21)
    collarette=math.exp(-((r-.22-.035*math.sin(17*angle))/.10)**2)
    outer=math.exp(-((r-.985)/.075)**2)
    inner=math.exp(-((r-.01)/.055)**2)
    # Broken crypts and flecks vary both azimuthally and radially. The limbus
    # uses physical iris radius, so a lid clipping the disc never paints a rim.
    crypt=max(0.,math.sin(angle*31+.8*math.sin(angle*9)))**7
    fleck=max(0.,math.cos(angle*53+r*16))**10
    lum=.73+.25*fil+.15*collarette-.38*outer-.23*inner-.18*crypt*(1-r)
    rose=.065*fleck*math.exp(-((r-.58)/.35)**2)
    return [max(.08,lum*.98+rose),max(.07,lum*.85+rose*.7),max(.09,lum*1.10)]


def iris(side,segments=192,rings=26):
    cx=side*.064;cy=CY+.00045;inner=.00475;outer=.0159
    v=[];uv=[];colors=[];f=[]
    radial_limits=[]
    for j in range(segments):
        a=TAU*j/segments
        lo,hi=inner,outer
        if not _inside(side,cx+hi*math.cos(a),cy+hi*math.sin(a),margin=.00012):
            for _ in range(18):
                mid=(lo+hi)*.5
                if _inside(side,cx+mid*math.cos(a),cy+mid*math.sin(a),margin=.00012):lo=mid
                else:hi=mid
            radial_limits.append(lo)
        else:radial_limits.append(outer)
    for i in range(rings+1):
        t=i/rings
        for j in range(segments):
            a=TAU*j/segments;r=inner+(radial_limits[j]-inner)*t
            x=cx+r*math.cos(a);y=cy+r*math.sin(a)
            # Ray-to-aperture clipping remains strictly radial and never folds triangles.
            # Slight convex corneal contour integrated into this opaque surface.
            z=_sphere_z(side,x,y)+.00048+.0004*(1-t*t)
            v.append([x,y,z]);uv.append([.5+.5*(x-cx)/outer,.5+.5*(y-cy)/outer]);colors.append(_iris_colour(a,(r-inner)/(outer-inner)))
    for i in range(rings):
        for j in range(segments):
            a=i*segments+j;b=i*segments+(j+1)%segments;c=a+segments;d=b+segments
            f.extend([[a,c,b],[b,c,d]])
    # Include a very dark geometric pupil; no white reflection dot is modeled or painted.
    pupil_v=[[cx,cy,_sphere_z(side,cx,cy)+.0008]];pupil_uv=[[.5,.5]];pupil_f=[]
    for j in range(segments):
        a=TAU*j/segments;x=cx+inner*math.cos(a);y=cy+inner*math.sin(a)
        pupil_v.append([x,y,_sphere_z(side,x,y)+.00078]);pupil_uv.append([.5+.5*math.cos(a),.5+.5*math.sin(a)])
    for j in range(segments):pupil_f.append([0,1+j,1+(j+1)%segments])
    return [_mesh('Eyes/Iris_Fibres_'+str(side),v,f,uv,'iris_violet',colors),
            _mesh('Eyes/Pupil_Recess_'+str(side),pupil_v,pupil_f,pupil_uv,'pupil')]


def lids(side,upper=True,steps=88,rows=7):
    v=[];uv=[];f=[];cols=[]
    # The corners narrow to avoid an abrupt open flap at either end.
    for k in range(rows+1):
        t=k/rows
        for i in range(steps+1):
            u=-.997+1.994*i/steps
            x,y=_boundary(side,u,upper)
            bulge=_bulge(u)
            width=(.0045 if upper else .0032)*bulge+.00030
            outer_y=y+(width if upper else -width)
            actual_y=y+(outer_y-y)*t
            zin=_sphere_z(side,x,y)+.00065
            zout=anatomy.face_surface(x,outer_y)+.00010
            # Smooth the lid roll; the earlier straight interpolation made a
            # broad shelf. Match the face derivative at the outer seam.
            span=outer_y-y;eps=.0002
            slope=(anatomy.face_surface(x,outer_y+eps)-anatomy.face_surface(x,outer_y-eps))/(2*eps)
            slope=max(-1.2,min(1.2,slope))
            h=t*t*(3-2*t)
            z=zin*(1-h)+zout*h+(t*t*t-t*t)*slope*span
            z+=(.00030 if upper else .00013)*math.sin(math.pi*t)*bulge
            v.append([x,actual_y,z]);uv.append([(u+1)*.5,t])
            # Barely visible rose at the wet edge, fading into the skin.
            edge=.018*(1-t)**3
            cols.append([.93+edge,.68-.012*(1-t),.62+.008*(1-t)])
    stride=steps+1
    for k in range(rows):
        for i in range(steps):
            a=k*stride+i;b=a+1;c=a+stride;d=c+1
            tris=[[a,b,c],[b,d,c]]
            f.extend(tris if upper else [tri[::-1] for tri in tris])
    main=_mesh('Eyes/Lid_'+('Upper_' if upper else 'Lower_')+str(side),v,f,uv,'skin',cols)
    # The warm wetline is geometry thin enough to catch light, not a heavy black outline.
    points=[]
    for u in np.linspace(-.985,.985,88):
        x,y=_boundary(side,float(u),upper)
        points.append([x,y,_sphere_z(side,x,y)+.00085])
    wet=_tube('Eyes/Wetline_'+('Upper_' if upper else 'Lower_')+str(side),points,
           [.00017 if upper else .00019]*len(points),'waterline',sides=5)
    # Upper eyelid crease: shallow dark warm line, separate from lash roots.
    items=[main,wet]
    if upper:
        pts=[]
        for u in np.linspace(-.85,.87,64):
            x,y=_boundary(side,float(u),True);y+=.0054*_bulge(float(u))
            pts.append([x,y,anatomy.face_surface(x,y)+.00024])
        items.append(_tube('Eyes/Supratarsal_Crease_'+str(side),pts,[.00013]*len(pts),'skin_shadow',sides=5))
    return items


def lashes(side,upper=True):
    """Irregular little fans track the lid normal, with curved tapered fibres."""
    items=[]
    rng=np.random.default_rng(727+(1 if side>0 else 0)+(0 if upper else 100))
    roots=[]
    if upper:
        for q in np.linspace(-.82,.94,14):
            q+=float(rng.uniform(-.027,.027))
            count=2 if q<0 else 3
            for fan in range(count):
                roots.append((max(-.9,min(.972,q+(fan-(count-1)/2)*.014)),fan-(count-1)/2))
    else:
        roots=[(float(q),0) for q in sorted(rng.uniform(-.60,.91,12))]
    for i,(q,fan) in enumerate(roots):
        u=side*q
        x,y=_boundary(side,float(u),upper)
        z=_sphere_z(side,x,y)+.0010
        # The lash fans follow the aperture outward normal rather than all
        # pointing vertically. Curved shafts and clustered roots avoid ticks.
        du=.001
        xa,ya=_boundary(side,max(-.998,u-du),upper)
        xb,yb=_boundary(side,min(.998,u+du),upper)
        tangent=np.array([xb-xa,yb-ya]);tangent/=max(1e-12,np.linalg.norm(tangent))
        normal=np.array([-tangent[1],tangent[0]])*(1 if upper else -1)
        normal[0]+=side*(.30+.14*max(0,q))+.15*fan
        normal/=np.linalg.norm(normal)
        length=(.0036+.0030*max(0,q)) if upper else (.00125+.0013*max(0,q))
        length*=float(rng.uniform(.72,1.22))
        curl=float(rng.uniform(.0014,.0027) if upper else rng.uniform(.0007,.0014))
        pts=[];rad=[]
        for t in np.linspace(0,1,9):
            reach=length*(.72*t+.28*t*t)
            lateral=side*fan*.00055*t*t
            pts.append([x+normal[0]*reach+lateral,y+normal[1]*reach,
                        z+curl*math.sin(t*math.pi*.72)+.0003*t])
            rad.append((.00024 if upper else .00013)*(1-.96*t)**.90)
        items.append(_tube('Eyes/Lash_Fibre',pts,rad,'lashes',sides=5))
    if upper:
        points=[];radius=[]
        for u in np.linspace(-.965,.987,96):
            x,y=_boundary(side,float(u),True)
            points.append([x,y+.00010,_sphere_z(side,x,y)+.00105])
            radius.append((.00031+.00017*max(0,side*u))*(.94+.06*math.sin(u*37)))
        items.append(_tube('Eyes/Lash_Root',points,radius,'lashes',sides=6))
    return _merge(items,'Eyes/'+('Upper_Lashes_' if upper else 'Lower_Lashes_')+str(side))


def brows(side):
    fibres=[];rng=np.random.default_rng(413+(1 if side>0 else 0))
    # Overlapping fine strokes with staggered roots replace the regular comb.
    for i in range(77):
        t=float((i+.5)/77+rng.uniform(-.005,.005))
        x=side*(.026+.086*t)
        y=1.684+.008*math.sin(math.pi*t)-.007*t+float(rng.uniform(-.0011,.0011))
        length=.0047*(1-.45*t)*float(rng.uniform(.7,1.30))
        pts=[];rad=[]
        for j,s in enumerate(np.linspace(0,1,7)):
            xx=x+side*(.0048+.003*t)*s
            yy=y+length*math.sin(s*math.pi*.58)*(1-.5*t)
            zz=anatomy.face_surface(xx,yy)+.00044+.00018*math.sin(s*math.pi)
            pts.append([xx,yy,zz]);rad.append(.00029*(1-.92*s)*(1-.40*t))
        fibres.append(_tube('Eyes/Brow_Fibre',pts,rad,'brows',sides=5))
    return _merge(fibres,'Eyes/Brow_Hairs_'+str(side))


def build(ctx=None):
    parts=[]
    for side in (-1,1):
        parts.append(sclera(side));parts.extend(iris(side))
        parts.extend(lids(side,True));parts.extend(lids(side,False))
        parts.extend([lashes(side,True),lashes(side,False),brows(side)])
    return parts


def validate_output():
    models=build({});triangles=0;vertices=0;errors=[]
    for m in models:
        v=m['vertices'];f=m['faces'];tri=v[f]
        area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
        if not np.isfinite(v).all() or f.min()<0 or f.max()>=len(v):errors.append(m['name']+': invalid arrays')
        if np.any(area<1e-15):errors.append(m['name']+': degenerate triangles '+str(int((area<1e-15).sum())))
        triangles+=len(f);vertices+=len(v)
    return {'parts':len(models),'vertices':vertices,'triangles':triangles,'errors':errors,
       'materials':sorted(set(m['material'] for m in models)),'photo_projection':False,
       'transparent_cornea':False,'visual_review':'pending integration'}


if __name__=='__main__':
    import json
    print(json.dumps(validate_output(),indent=2))
