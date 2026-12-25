"""Relaxed hands sculpted in millimetres. A continuous quad cage carries
the thumb saddle, interdigital webs and phalanges into the same surface."""
import numpy as np
from loom import part, union

MATS={'rose_nacre':('#ffcfce',.32,.025)}

def _unit(x):
    return x/np.linalg.norm(x)

def _refine(p,f):
    # Closed manifold Catmull–Clark. Each edge has two incident face centres.
    a,b=f.ravel(),np.roll(f,-1,axis=1).ravel()
    edge,ix=np.unique(np.sort(np.c_[a,b],axis=1),axis=0,return_inverse=True)
    ix=ix.ravel()
    center=p[f].mean(1)
    c=np.repeat(center,4,axis=0)
    mid=p[edge].sum(1)
    np.add.at(mid,ix,c)
    val=np.bincount(a)[:,None]
    q=np.zeros_like(p)
    np.add.at(q,a,c+p[a]+p[b])
    q=((val-3)*p+q/val)/val
    i=ix.reshape(-1,4)+len(p)
    faces=np.c_[a,i.ravel(),np.repeat(np.arange(len(f))+len(p)+len(edge),4),
                np.roll(i,1,axis=1).ravel()]
    return np.vstack([q,mid*.25,center]),faces

def _nail(label,tip,rad,skin,faces):
    # Project a soft oval onto the final subdivided fingertip along its
    # dorsal axis. Barycentric depth keeps the cuticle embedded in the skin.
    origin,x,y,z=tip
    angle=np.arange(24)*np.pi/12
    d=np.linspace(.14,1,7)[:,None]
    dx=d*np.cos(angle)
    dy=d*np.sin(angle)
    uv=np.vstack([[0.,0.], np.stack([dx*(1+.18*dy**2),dy],-1).reshape(-1,2)])
    xy=uv*rad*[.588,.88]
    s=(skin-origin)@np.stack([x,y,z],1)
    tris=s[faces[np.all(np.abs(s)<rad*1.6,axis=1)[faces].any(1)]]
    a,b,c=tris.transpose(1,0,2)
    u,v=b-a,c-a
    det=u[:,0]*v[:,1]-u[:,1]*v[:,0]
    det=np.where(abs(det)<1e-10, np.nan, det)
    j,k=(xy[:,None,:]-a[None,:,:2]).transpose(2,0,1)
    t=(j*v[:,1]-k*v[:,0])/det
    h=(k*u[:,0]-j*u[:,1])/det
    depth=np.max(np.where((t>=-1e-7)&(h>=-1e-7)&(t+h<=1.000001),
                           a[:,2]+t*u[:,2]+h*v[:,2],-np.inf),axis=1)
    depth+=.38-.43*np.linalg.norm(uv,axis=1)**7
    verts=origin+xy[:,0,None]*x+xy[:,1,None]*y+depth[:,None]*z
    i=np.arange(1,25)
    j=i%24+1
    a=(i+24*np.arange(6)[:,None]).ravel()
    b=(j+24*np.arange(6)[:,None]).ravel()
    f=np.vstack([np.c_[i*0,i,j],np.c_[a,a+24,b],np.c_[b,a+24,b+24]])
    return part(label,verts,f,'rose_nacre',uv=uv*.5+.5)

def _hand(right):
    verts=[]; faces=[]; tips=[]
    def add(q):
        verts.append(np.array(q))
        return len(verts)-1
    def bridge(a,b,skip=()):
        for k in range(len(a)):
            if k not in skip:
                faces.append([a[k-1],b[k-1],b[k],a[k]])
    def cap(a,end=True):
        mid=add(np.mean([verts[k] for k in a],axis=0))
        for k in range(0,len(a),2):
            quad=[a[k],a[k+1],a[(k+2)%len(a)],mid]
            faces.append(quad[::-1] if end else quad)
    rows=[]
    for j,(y,w,d) in enumerate([(-14,15,12),(-8,22,18),(0,24.6,20.6),
                               (10,26,19),(22,28,18),(38,33,17),
                               (53,34,15),(63,34,14),(73,34,12),(84,34,10)]):
        # Rounded wrist opens out into a flatter arched metacarpal plane.
        t=np.clip((y-8)/64,0,1)
        s=np.arange(9)/8
        x=w*((1-t)*np.cos(np.pi*(s*.8+.1))+t*(1-2*s))
        z=d*((1-t)*np.sin(np.pi*(s*.8+.1))+t*(.65+.35*np.sin(np.pi*s)))
        yy=y+t**3*np.interp(s,[0,.125,.375,.625,.875,1],[-3,-1,2,0,-7,-10])
        zz=t*(-5*(2*s-.84)**2+np.cos(8*np.pi*s)*-.56)
        pad=4*np.sin(np.pi*t)*np.exp(-((s-.17)/.24)**2)
        top=list(map(add,np.c_[x,yy,z+zz]))
        bottom=list(map(add,np.c_[x,yy,-z+zz-pad]))
        row=[add((w+3.5*t,yy[0],zz[0]))]+top+[add((-w-3*t,yy[-1],zz[-1]))]+bottom[::-1]
        if j:bridge(rows[-1],row,(0,1) if j in (5,6) else ())
        else:cap(row,False)
        rows.append(row)
    # Small interdigital saddles are shared by the adjacent fingers.
    m=rows[-1]
    gaps=[m[0]]+[add((verts[m[i]]+verts[m[-i]])*.5+[0,1,0]) for i in (3,5,7)]+[m[10]]
    def digit(base,path,r,thumb=False):
        path=np.asarray(path,float)
        for k,pt in enumerate(path):
            y=_unit(path[min(k+1,len(path)-1)]-path[max(0,k-1)])
            if thumb and k==0:y=_unit(np.array([1.,.22,-.22]))
            z=np.array([.68 if thumb else 0,0,1])
            x=_unit(np.cross(y,z))
            z=np.cross(x,y)
            if thumb:
                twist=.53*(1-k/(len(path)-1))
                x=x*np.cos(twist)-z*np.sin(twist)
                z=np.cross(x,y)
            rr=r*[1.11,1.11,1.06,1.09,.98,.99,.91,.83,.56][k]
            ring=[add(pt+rr*(x*np.cos(a)+.91*z*np.sin(a))) for a in np.arange(8)*np.pi/4]
            bridge(base,ring)
            base=ring
        cap(base)
        tips.append(((path[-2]-y*(5.5 if thumb else 3.5),x,y,z),r))
    # Length, radial spread, progressive flexion and breadth in anatomical order.
    specs=[(69,6,10,7.65),(75,-1,17,7.85),(69,-4,22,7.35),(60,-8,25,6.48)]
    for i,(long,drift,curl,r) in enumerate(specs):
        a=2*i+1
        base=[gaps[i],*m[a:a+3],gaps[i+1],m[-a-2],m[-a-1],m[-a]]
        t=np.array([.085,.21,.36,.46,.59,.71,.84,.94,1])
        origin=(verts[m[a+1]]+verts[m[-a-1]])*.5
        if right:
            drift+=(-10,-11,-9,-6.7)[i]
            curl+=(11,14,18,18)[i]
        path=origin+np.c_[drift*t-1.5*np.sin(np.pi*t),long*t-.26*curl*t**3,
                          -curl*(.14*t+.86*t**2.45)+1.4*np.sin(np.pi*t)]
        digit(base,path,r)
    base=[rows[4][0],rows[4][1],rows[5][1],rows[6][1],rows[6][0],
          rows[6][-1],rows[5][-1],rows[4][-1]]
    thumb=np.array([[43,39,-5],[49,44,-9],[52,53,-13],[54,62,-16],
                    [55,71,-19],[55,79,-22],[54,86,-25],[53,91,-27],[52,94,-28]],float)
    if right:thumb[:,0]-=np.linspace(0,10,9)
    digit(base,thumb,8.8,True)
    used,ix=np.unique(faces,return_inverse=True)
    p,f=np.array(verts)[used],ix.reshape(-1,4)
    for _ in range(2):p,f=_refine(p,f)
    f=np.vstack([f[:,[0,1,2]],f[:,[0,2,3]]])
    nails=union('Nacre',[_nail(str(i),tip,rad,p,f) for i,(tip,rad) in enumerate(tips)])
    side='R' if right else 'L'
    bone='hand_'+side
    axis=_unit(np.array([2 if right else 3,1.,0.]))
    tangent=_unit(np.array([-1.,2.,0.] if right else [1.,-3.,1.055]))
    basis=np.stack([axis,tangent,np.cross(axis,tangent)*(1 if right else -1)])
    wrist=np.array([181,1329,195] if right else [-157,901,130])
    def pose(p):
        x,y,z=p.T
        u=np.clip(y/48,0,1)
        angle=(-.115 if right else .21)*u*u*(3-2*u)
        x,z=x*np.cos(angle)-z*np.sin(angle),z*np.cos(angle)+x*np.sin(angle)
        # Circular flexion out of the forearm, followed by a straight palm.
        bend=(.548 if right else .118)
        a=bend*u
        dz=(48/bend)*(np.cos(a)-1)-np.maximum(y-48,0)*np.sin(a)
        dy=(48/bend)*np.sin(a)+np.minimum(y,0)+np.maximum(y-48,0)*np.cos(a)
        x=x-(.105 if right else .004)*np.maximum(y-18,0)
        return (wrist+np.c_[x,dy+z*np.sin(a),dz+z*np.cos(a)]@basis)*.001
    out=[]
    for title,v,faces,material in [('Hand_',p,f,'skin'),('Nacre_',nails['vertices'],nails['faces'],'rose_nacre')]:
        out.append(part(title+side,pose(v),faces if right else faces[:,::-1],material,bone))
    return out

def build(ctx=None):
    return _hand(False)+_hand(True)
