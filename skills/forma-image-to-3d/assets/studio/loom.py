"""Small surface algebra used by the authored collectible. SI units, +Y up, +Z front."""
import numpy as np
from code_mesh import tube,unit,normals as vertex_normals

def smooth(points,steps=6):
    p=np.asarray(points,dtype=float);a=np.concatenate([p[:1],p,p[-1:]])
    t=np.arange(steps).reshape((1,steps)+(1,)*(p.ndim-1))/steps
    i,j,k,l=[a[h:h+len(p)-1,None] for h in range(4)]
    q=.5*((2*j)+(-i+k)*t+(2*i-5*j+4*k-l)*t*t+(-i+3*j-3*k+l)*t**3)
    return np.concatenate([q.reshape((-1,)+p.shape[1:]),p[-1:]])

def part(name,vertices,faces,mat,bone='head',uv=None,colors=None,normals=None):
    v=np.asarray(vertices,'f').reshape(-1,3);f=np.asarray(faces,'i').reshape(-1,3)
    if uv is None:uv=(v[:,:2]-v[:,:2].min(axis=0))/np.ptp(v[:,:2],axis=0).clip(.0001)
    p=dict(name=name,vertices=v,faces=f,material=mat,bone=bone,uv=np.asarray(uv,'f').reshape(-1,2))
    for key,val in [('colors',colors),('normals',normals)]:
        if val is not None:p[key]=np.broadcast_to(np.asarray(val,'f').reshape(-1,3),v.shape).copy()
    return p

def grid(name,xyz,mat,bone='head',colors=None,wrap=False,flip=False,uv=None):
    xyz=np.asarray(xyz);m,n=xyz.shape[:2]
    ii,jj=np.indices((m-1,n-int(not wrap)));a=ii*n+jj;b=ii*n+(jj+1)%n
    f=np.stack([a,b,a+n,b,b+n,a+n],axis=-1).reshape((-1,3))
    if flip:f=f[:,::-1]
    if uv is None:
        y,x=np.indices((m,n));uv=np.stack([x/(n if wrap else n-1),y/(m-1)],axis=-1)
    return part(name,xyz,f,mat,bone,uv,colors)

def oval(name,center,radii,mat,bone='head',nu=32,nv=22):
    a=np.arange(nu)*2*np.pi/nu;b=np.arange(1,nv)[:,None]*np.pi/nv
    u=np.stack([np.sin(b)*np.sin(a),-np.cos(b)+np.zeros_like(a),np.sin(b)*np.cos(a)],-1)
    p=grid(name,u*np.array(radii)+np.array(center),mat,bone,wrap=True)
    i=np.arange(nu);j=(i+1)%nu;n=len(p['vertices']);vec=np.vstack([u.reshape(-1,3),[0,-1,0],[0,1,0]])
    f=np.vstack([p['faces'],np.column_stack([i,np.full(nu,n),j]),np.column_stack([n-nu+i,n-nu+j,np.full(nu,n+1)])])
    return part(name,vec*radii+center,f,mat,bone,np.vstack([p['uv'],[.5,0],[.5,1]]),normals=unit(vec/radii))

def sweep(name,pts,r,mat,bone='head',sides=9,depth=None,axis=None,cap=True):
    pts=np.asarray(pts,float);n=len(pts);r=np.broadcast_to(r,(n,)).clip(1e-6);d=np.broadcast_to(r if depth is None else depth,(n,)).clip(1e-6)
    tang=unit(np.gradient(pts,axis=0));st=np.asarray(axis if axis is not None else ([1,0,0] if abs(tang[0,0])<.88 else [0,0,1]),float)
    q=[]
    for t in tang:
        st=st-st.dot(t)*t
        if st.dot(st)<1e-9:st=np.cross(t,np.eye(3)[np.argmin(abs(t))])
        st/=max(np.linalg.norm(st),1e-12);q.append(st)
    q=np.array(q);w=np.cross(tang,q);theta=np.arange(sides)*2*np.pi/sides
    off=(r[:,None,None]*np.cos(theta)[None,:,None]*q[:,None,:]+d[:,None,None]*np.sin(theta)[None,:,None]*w[:,None,:])
    p=grid(name,pts[:,None,:]+off,mat,bone,wrap=True)
    if cap:
        i=np.arange(sides);j=(i+1)%sides;z=sides*n
        f=np.vstack([p['faces'],np.column_stack([i,np.full(sides,z),j]),np.column_stack([z-sides+i,z-sides+j,np.full(sides,z+1)])])
        p=part(name,np.vstack([p['vertices'],pts[0],pts[-1]]),f,mat,bone,np.vstack([p['uv'],[.5,0],[.5,1]]))
    return p

def union(name,parts):
    a=list(parts);v=[];f=[];uv=[];color=[];norm=[];k=0
    for p in a:
        q=p['vertices'];v.append(q);uv.append(p['uv']);f.append(k+p['faces']);k+=len(q)
        color.append(p.get('colors',np.ones_like(q)))
        norm.append(p.get('normals'))
    return part(name,np.vstack(v),np.vstack(f),a[0]['material'],a[0]['bone'],np.vstack(uv),np.vstack(color) if any('colors' in p for p in a) else None,np.vstack(norm) if all(x is not None for x in norm) else None)
