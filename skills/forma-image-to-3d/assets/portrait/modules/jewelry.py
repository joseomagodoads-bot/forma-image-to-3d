"""Silver filigree and amethyst, generated as explicit vertices and triangles.

This specialist uses only Python mathematics and NumPy. It does not use a
modeler, geometry library, external generator or source-image projection.
Y is up, +Z is forward. The source establishes the visible right earring and
necklace; the matching left earring and their rear settings are inferred.
"""
from __future__ import annotations
import math
import numpy as np

TAU=2.0*math.pi

def _unit(v):
    v=np.asarray(v,float)
    return v/max(float(np.linalg.norm(v)),1e-14)

class _Bucket:
    def __init__(self,name,material,bone):
        self.name,self.material,self.bone=name,material,bone
        self.v=[];self.f=[];self.uv=[]
    def add(self,v,f,uv=None):
        off=len(self.v);v=np.asarray(v,float);f=np.asarray(f,np.int32)
        self.v.extend(v.tolist());self.f.extend((f+off).tolist())
        if uv is None:
            lo=v.min(axis=0);extent=np.maximum(v.max(axis=0)-lo,1e-9)
            uv=(v-lo)[:,[0,1]]/extent[[0,1]]
        self.uv.extend(np.asarray(uv).tolist())
    def result(self):
        return {'name':self.name,'vertices':np.asarray(self.v,np.float32),
                'faces':np.asarray(self.f,np.int32),'uv':np.asarray(self.uv,np.float32),
                'material':self.material,'bone':self.bone,'component':'jewelry',
                'source':'partially_observed','inferred':True}

def _closed_loop(center,u,v,major,minor,wire=.00045,segments=16,sides=6):
    """An actual closed oval metal link, not a drawn line."""
    center=np.asarray(center,float);u=_unit(u);v=_unit(v-np.dot(v,u)*u)
    n=_unit(np.cross(u,v));verts=[];uv=[];ff=[]
    for i in range(segments):
        t=TAU*i/segments
        p=center+major*math.cos(t)*u+minor*math.sin(t)*v
        tangent=_unit(-major*math.sin(t)*u+minor*math.cos(t)*v)
        radial=_unit(np.cross(tangent,n))
        for j in range(sides):
            a=TAU*j/sides
            verts.append(p+wire*(math.cos(a)*radial+math.sin(a)*n))
            uv.append([i/segments,j/sides])
    for i in range(segments):
        for j in range(sides):
            a=i*sides+j;b=i*sides+(j+1)%sides
            c=((i+1)%segments)*sides+j;d=((i+1)%segments)*sides+(j+1)%sides
            ff.extend([[a,b,c],[b,d,c]])
    return np.asarray(verts),np.asarray(ff)[:, ::-1],np.asarray(uv)

def _tube(points,radii,sides=7):
    points=np.asarray(points,float);radii=np.broadcast_to(radii,(len(points),))
    vv=[];uv=[];ff=[];previous=None
    tangents=np.gradient(points,axis=0)
    for i,(p,t) in enumerate(zip(points,tangents)):
        t=_unit(t)
        if previous is None:
            candidate=np.array([0,0,1.]) if abs(t[2])<.9 else np.array([1.,0,0])
            u=_unit(np.cross(t,candidate))
        else:u=_unit(previous-t*np.dot(t,previous))
        w=np.cross(t,u);previous=u
        for j in range(sides):
            a=TAU*j/sides;vv.append(p+radii[i]*(math.cos(a)*u+math.sin(a)*w))
            uv.append([j/sides,i/max(1,len(points)-1)])
    for i in range(len(points)-1):
        for j in range(sides):
            a=i*sides+j;b=i*sides+(j+1)%sides;c=a+sides;d=b+sides
            ff.extend([[a,b,c],[b,d,c]])
    low=len(vv);vv.extend([points[0],points[-1]]);uv.extend([[.5,0],[.5,1]])
    for j in range(sides):
        ff.extend([[low,(j+1)%sides,j],[low+1,(len(points)-1)*sides+j,(len(points)-1)*sides+(j+1)%sides]])
    return np.asarray(vv),np.asarray(ff),np.asarray(uv)

def _bead(center,radius=.0013):
    """Low sided polished metal bead with a real 3D silhouette."""
    c=np.asarray(center,float);v=[c+[0,radius,0],c-[0,radius,0]]
    for y,r in ((radius*.45,radius*.86),(-radius*.45,radius*.86)):
        for j in range(8):
            a=TAU*j/8;v.append(c+[r*math.cos(a),y,r*math.sin(a)])
    f=[]
    for j in range(8):
        k=(j+1)%8
        f.extend([[0,2+j,2+k],[2+j,10+j,2+k],[2+k,10+j,10+k],[1,10+k,10+j]])
    return np.asarray(v),np.asarray(f)[:, ::-1]

def _resample(points,spacing):
    p=np.asarray(points,float)
    dist=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
    n=max(2,int(math.ceil(dist[-1]/spacing)))
    t=np.linspace(0,dist[-1],n)
    return np.stack([np.interp(t,dist,p[:,i]) for i in range(3)],axis=1)

def _smooth(points,samples=18):
    p=np.asarray(points,float);p=np.vstack([p[0],p,p[-1]]);out=[]
    for i in range(1,len(p)-2):
        a,b,c,d=p[i-1:i+3]
        for t in np.linspace(0,1,samples,endpoint=False):
            out.append(.5*((2*b)+(-a+c)*t+(2*a-5*b+4*c-d)*t*t+(-a+3*b-3*c+d)*t*t*t))
    out.append(p[-1]);return np.asarray(out)

def _chain(bucket,path,spacing=.0035,link_major=.0021,link_minor=.0011,wire=.00042):
    p=_resample(path,spacing);tangent=np.gradient(p,axis=0)
    for i,(center,t) in enumerate(zip(p,tangent)):
        u=_unit(t);n=_unit(np.cross(u,[0,0,1]))
        if np.linalg.norm(n)<.1:n=_unit(np.cross(u,[1,0,0]))
        b=np.cross(u,n);twist=(.10 if i%2 else 1.15)+.07*math.sin(i*.91)
        v=math.cos(twist)*n+math.sin(twist)*b
        bucket.add(*_closed_loop(center,u,v,link_major,link_minor,wire,segments=12,sides=4))
    return len(p)

def _faceted_gem(buckets,center,height=.026,width=.014,depth=.008,bone='head',seed=0):
    """Octagonal, marquise-like gem with front table and bevel/pavilion facets.

    Duplicate corners per triangle so rendered normals stay sharp on facets.
    Gemstone is opaque in the preview; it does not claim true optical refraction.
    """
    cx,cy,cz=center
    # Axial ring radius scales make pointed ends and an offset girdle.
    profiles=[(.5,.025),(.20,.64),(-.01,1.0),(-.29,.48),(-.5,.025)]
    verts=[]
    for yi,r in profiles:
        for j in range(8):
            a=TAU*j/8+math.pi/8
            verts.append([cx+.5*width*r*math.cos(a),cy+height*yi,cz+.5*depth*r*math.sin(a)])
    faces=[]
    for i in range(len(profiles)-1):
        for j in range(8):
            a=i*8+j;b=i*8+(j+1)%8;c=(i+1)*8+j;d=(i+1)*8+(j+1)%8
            faces.extend([[a,b,c],[b,d,c]])
    n=len(verts);verts.extend([[cx,cy+.5*height,cz],[cx,cy-.5*height,cz]])
    for j in range(8):faces.extend([[n,(j+1)%8,j],[n+1,32+j,32+(j+1)%8]])
    verts=np.asarray(verts,float)
    for i,face in enumerate(faces):
        tri=verts[face].copy();normal=np.cross(tri[1]-tri[0],tri[2]-tri[0]);mid=tri.mean(axis=0)
        if np.dot(normal,mid-np.asarray(center))<0:tri=tri[[0,2,1]]
        variant='amethyst_light' if (i+seed)%11 in (2,7) else ('amethyst_dark' if (i+seed)%7==0 else 'amethyst')
        buckets[(bone,variant)].add(tri,[[0,1,2]],[[0,0],[1,0],[.5,1]])

def _petal(bucket,center,angle,scale=1.0):
    """Silver navette petal: loop outline, central raised rib and bead tip."""
    c=np.asarray(center,float);u=np.array([math.sin(angle),math.cos(angle),0]);v=np.array([u[1],-u[0],0])
    length=.0043*scale;breadth=.0017*scale
    path=[]
    for t in np.linspace(0,TAU,17):
        path.append(c+u*length*(.5+.5*math.cos(t))+v*breadth*math.sin(t)*abs(math.sin(t/2)) + [0,0,.0007*math.sin(t/2)])
    bucket.add(*_tube(path,.00040*scale,5))
    path=[c,c+u*length*.52+[0,0,.0011*scale],c+u*length]
    bucket.add(*_tube(_smooth(path,3),.00026*scale,4))

def _setting(bucket,c,height,width,depth):
    c=np.asarray(c,float)
    # Four prongs cradle the gem without becoming a thick cartoon frame.
    for sx,sy in ((-1,-1),(-1,1),(1,-1),(1,1)):
        x=sx*width*.33;y=sy*height*.25
        pts=[c+[x,y,-depth*.5],c+[x*1.2,y,0],c+[x*.92,y,depth*.55]]
        bucket.add(*_tube(_smooth(pts,5),[.00050]*11,6))
    path=[]
    for t in np.linspace(0,TAU,25):
        path.append(c+[width*.53*math.sin(t),height*.49*math.cos(t),-depth*.36])
    bucket.add(*_tube(path,.00040,6))

def _torso_front(x,y):
    """Approximate the shared torso contract, keeping chain close to its skin."""
    yk=np.array([.87,.94,1.02,1.09,1.16,1.22,1.27,1.30,1.33,1.36,1.39])
    rx=np.array([.158,.145,.153,.174,.199,.216,.246,.240,.190,.100,.062])
    rz=np.array([.105,.10,.113,.119,.118,.112,.098,.087,.069,.058,.054])
    r=float(np.interp(y,yk,rx));z=float(np.interp(y,yk,rz));c=math.sqrt(max(.001,1-(x/r)**2))
    bump=.054*(math.exp(-((x-.095)/.082)**2)+math.exp(-((x+.095)/.082)**2))*math.exp(-((y-1.146)/.076)**2)
    collar=-.004*math.exp(-((y-1.29+.11*abs(x))/.013)**2)*math.exp(-((abs(x)-.10)/.10)**2)
    return z*c+(bump+collar)*c*c

def build(ctx):
    materials=('silver','amethyst','amethyst_light','amethyst_dark','crystal')
    buckets={(bone,mat):_Bucket('Jewelry/'+('Necklace' if bone=='chest' else 'Earrings')+'/'+mat,mat,bone)
             for bone in ('head','chest') for mat in materials}
    chain_links=0
    for side,sgn in [('R',1),('L',-1)]:
        metal=buckets[('head','silver')];stud=np.array([sgn*.162,1.598,.084])
        # Central cut crystal stud plus narrow silver botanical petals.
        metal.add(*_bead(stud,.0017))
        # A small actual faceted white stone sits inside each silver flower.
        for dx,dy,rad in ((0,0,.00135),(-.0015,.0027,.00085),(.0016,.0026,.0008)):
            vv,ff=_bead(stud+[dx,dy,.0026],rad)
            for face in ff:
                buckets[('head','crystal')].add(vv[face],[[0,1,2]],[[0,0],[1,0],[.5,1]])
        for j,angle in enumerate([-.75,.0,.74,1.63,2.48,3.14]):
            _petal(metal,stud+np.array([0,.0006,.0014]),angle,scale=.82 if j%2 else 1.0)
        for j in range(3):
            metal.add(*_bead(stud+[sgn*.002*math.sin(j*1.4),-.006-.003*j,.0035],.00105))
        # Delicate dangling links with a modest outward arc past the hair volume.
        path=_smooth([stud+[0,-.008,.002],[sgn*.164,1.567,.103],
                      [sgn*.165,1.538,.119],[sgn*.166,1.510,.133]],12)
        chain_links+=_chain(metal,path,spacing=.0043,link_major=.0026,link_minor=.0014,wire=.00043)
        for j in range(4):
            y=1.574-.018*j;x=sgn*(.164+.0017*math.sin(j*1.3));z=.101+(1.574-y)*.37
            c=np.array([x,y,z])
            for angle in (-.8,.7,2.4):_petal(metal,c,angle,scale=.56)
            metal.add(*_bead(c+[0,0,.001],.00105))
        gem=np.array([sgn*.166,1.487,.138])
        # Hinged bail is part of the model, not an engraved texture.
        metal.add(*_closed_loop(gem+[0,.017,-.0006],[0,1,0],[1,0,0],.0032,.0016,.00055,18,6))
        _faceted_gem(buckets,gem,.026,.014,.008,'head',0 if sgn>0 else 3)
        _setting(metal,gem,.026,.014,.008)
    # V-necklace interpreted from the portrait; geometry follows torso contour.
    metal=buckets[('chest','silver')]
    controls=[[-.055,1.335],[-.076,1.302],[-.092,1.267],[-.079,1.225],
              [-.048,1.187],[0,1.151],[.048,1.187],[.079,1.225],[.092,1.267],
              [.076,1.302],[.055,1.335]]
    path=np.asarray([[x,y,_torso_front(x,y)+.0021] for x,y in controls])
    path=_smooth(path,12)
    # Reproject the spline onto the shared body surface to avoid floating links.
    for q in path:q[2]=_torso_front(float(q[0]),float(q[1]))+.0023
    chain_links+=_chain(metal,path,spacing=.0040,link_major=.00235,link_minor=.00120,wire=.00042)
    # Back-of-neck continuation, mostly hidden by hair.
    rear=[]
    for a in np.linspace(-math.pi/2,math.pi/2,32):
        rear.append([.057*math.sin(a),1.335+.016*math.cos(a),-.057*math.cos(a)])
    chain_links+=_chain(metal,rear,spacing=.0042,link_major=.0024,link_minor=.00115,wire=.00042)
    junction=np.array([0,1.151,_torso_front(0,1.151)+.003])
    metal.add(*_closed_loop(junction+[0,-.003,.002],[0,1,0],[1,0,0],.0032,.0016,.00055,18,6))
    for j,angle in enumerate([-.8,.65,2.6]):_petal(metal,junction+[0,-.003,.003],angle,scale=.65)
    gem=np.array([0,1.126,_torso_front(0,1.126)+.009])
    metal.add(*_tube(_smooth([junction+[0,-.005,.002],gem+[0,.015,-.001]],9),.00052,6))
    _faceted_gem(buckets,gem,.026,.014,.008,'chest',4)
    _setting(metal,gem,.026,.014,.008)
    result=[bucket.result() for bucket in buckets.values() if bucket.f]
    for p in result:p['metadata']={'chain_links_total':chain_links,'geometry_method':'sampled oval links, swept filigree, planar facet triangulation','gem_optics':'opaque faceted approximation; no refraction simulation'}
    return result

def selftest():
    data=build({});report={'meshes':len(data),'vertices':0,'triangles':0,'invalid_indices':0,'nonfinite':0,'degenerate':0,'bounds_min':[float('inf')]*3,'bounds_max':[-float('inf')]*3}
    for p in data:
        v=p['vertices'];f=p['faces'];uv=p['uv'];report['vertices']+=len(v);report['triangles']+=len(f)
        report['invalid_indices']+=int(np.any(f<0) or np.any(f>=len(v)))
        report['nonfinite']+=int(not np.isfinite(v).all() or not np.isfinite(uv).all())
        area=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)
        report['degenerate']+=int((area<1e-14).sum())
        report['bounds_min']=np.minimum(report['bounds_min'],v.min(axis=0)).tolist()
        report['bounds_max']=np.maximum(report['bounds_max'],v.max(axis=0)).tolist()
    return report

if __name__=='__main__':
    import json
    print(json.dumps(selftest(),indent=2))
