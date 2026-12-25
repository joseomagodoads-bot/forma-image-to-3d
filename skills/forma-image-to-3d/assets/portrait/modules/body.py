"""One continuous torso, neck and shoulders from authored implicit fields.
Handwritten marching tetrahedra; only math/NumPy, no modeler or mesh library.
Reference is a portrait, so surfaces below Y=.87 are not invented.
"""
from __future__ import annotations
import math
import numpy as np


def _smooth_min(a,b,k=.035):
    h=np.maximum(k-np.abs(a-b),0)/k
    return np.minimum(a,b)-h*h*k*.25


def _cubic_profile(x,ys,values):
    ys=np.asarray(ys,float);values=np.asarray(values,float)
    slopes=np.gradient(values,ys)
    i=np.clip(np.searchsorted(ys,x)-1,0,len(ys)-2)
    h=ys[i+1]-ys[i];t=np.clip((x-ys[i])/h,0,1)
    return ((2*t**3-3*t*t+1)*values[i]+(t**3-2*t*t+t)*h*slopes[i]
            +(-2*t**3+3*t*t)*values[i+1]+(t**3-t*t)*h*slopes[i+1])


def _capsule(points,a,b,ra,rb,zscale=.91):
    a=np.asarray(a,float);b=np.asarray(b,float)
    scale=np.array([1.,1.,1/zscale]);q=(points-a)*scale;axis=(b-a)*scale
    t=np.clip(np.sum(q*axis,axis=-1)/np.sum(axis*axis),0,1)
    # A smooth taper also meets each spherical end tangentially.  A linear
    # radius with a clamped t leaves a ring in the field gradient at each end.
    radius=ra+(rb-ra)*t*t*(3-2*t)
    return np.linalg.norm(q-t[...,None]*axis,axis=-1)-radius


def body_field(points):
    """Negative inside. Smooth torso/arm union has no visible joint caps."""
    p=np.asarray(points,float);x,y,z=p[...,0],p[...,1],p[...,2]
    heights=[.86,.94,1.02,1.10,1.17,1.23,1.27,1.30,1.325,1.35,1.375,1.41,1.46,1.515]
    rx=_cubic_profile(y,heights,[.154,.145,.157,.183,.207,.224,.240,.233,.191,.123,.077,.058,.057,.065])
    rz=_cubic_profile(y,heights,[.103,.101,.112,.123,.124,.116,.102,.086,.074,.064,.056,.052,.051,.055])
    neck_t=np.clip((y-1.30)/.18,0,1)
    cz=-.027*neck_t*neck_t*(3-2*neck_t)
    bust=.058*(np.exp(-((x-.097)/.084)**2)+np.exp(-((x+.097)/.084)**2))
    bust*=np.exp(-((y-1.145)/.073)**2)
    radius_z=np.where(z>=cz,rz+bust,rz)
    f=(np.sqrt((x/rx)**2+((z-cz)/radius_z)**2)-1)*np.minimum(rx,rz)
    clavicle=.0021*np.exp(-((y-1.282+.12*np.abs(x))/.016)**2)*np.exp(-((np.abs(x)-.10)/.10)**2)
    f+=clavicle*np.clip((z+.015)/.10,0,1)
    for side in (-1,1):
        a=[side*.218,1.275,0.];b=[side*.274,1.18,.003];c=[side*.299,1.03,.013];d=[side*.301,.865,.023]
        arm=_smooth_min(_capsule(p,a,b,.063,.062),_capsule(p,b,c,.062,.050),.024)
        arm=_smooth_min(arm,_capsule(p,c,d,.050,.040),.022)
        f=_smooth_min(f,arm,.034)
    f=np.maximum(f,.87-y)
    f=np.maximum(f,y-1.505)
    return f


def _isosurface(field,shape=(70,88,44)):
    """March only crossing tetrahedra. Weld by original grid-edge identity."""
    nx,ny,nz=shape
    xs=np.linspace(-.373,.373,nx);ys=np.linspace(.855,1.522,ny);zs=np.linspace(-.172,.225,nz)
    xx,yy,zz=np.meshgrid(xs,ys,zs,indexing='ij')
    grid=np.stack([xx,yy,zz],axis=-1);values=field(grid)
    slices=[values[:-1,:-1,:-1],values[1:,:-1,:-1],values[1:,1:,:-1],values[:-1,1:,:-1],
            values[:-1,:-1,1:],values[1:,:-1,1:],values[1:,1:,1:],values[:-1,1:,1:]]
    mn=np.minimum.reduce(slices);mx=np.maximum.reduce(slices)
    cells=np.column_stack(np.nonzero((mn<0)&(mx>=0)))
    offsets=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]],int)
    corner=cells[:,None,:]+offsets[None,:,:]
    ids=((corner[:,:,0]*ny+corner[:,:,1])*nz+corner[:,:,2])
    tet=np.array([[0,5,1,6],[0,1,2,6],[0,2,3,6],[0,3,7,6],[0,7,4,6],[0,4,5,6]])
    ids=ids[:,tet].reshape(-1,4)
    vv=values.ravel();gp=grid.reshape(-1,3);tv=vv[ids]
    mask=((tv<0)*np.array([1,2,4,8])).sum(axis=1)
    triangles=[];desired=[]
    for key in range(1,15):
        sel=ids[mask==key]
        if len(sel)==0:continue
        ins=[i for i in range(4) if key&(1<<i)];outs=[i for i in range(4) if not key&(1<<i)]
        target=gp[sel[:,outs]].mean(axis=1)-gp[sel[:,ins]].mean(axis=1)
        if len(ins)==1:tris=[[(ins[0],j) for j in outs]]
        elif len(ins)==3:tris=[[(i,outs[0]) for i in ins]]
        else:
            i,j=ins;a,b=outs
            tris=[[(i,a),(i,b),(j,b)],[(i,a),(j,b),(j,a)]]
        for tr in tris:
            triangles.append(np.stack([np.sort(sel[:,[a,b]],axis=1) for a,b in tr],axis=1))
            desired.append(target)
    edges=np.concatenate(triangles,axis=0);target=np.concatenate(desired,axis=0)
    unique,inverse=np.unique(edges.reshape(-1,2),axis=0,return_inverse=True)
    va,vb=vv[unique[:,0]],vv[unique[:,1]];t=va/(va-vb)
    vertices=gp[unique[:,0]]+(gp[unique[:,1]]-gp[unique[:,0]])*t[:,None]
    faces=inverse.reshape(-1,3);tri=vertices[faces]
    fn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);flip=(fn*target).sum(axis=1)<0
    faces[flip]=faces[flip,::-1]
    # Weld edge crossings that converge to the same grid vertex within 0.1 micron.
    # This removes numerical sliver triangles without opening the surface.
    vertices, inverse=np.unique(np.round(vertices,7),axis=0,return_inverse=True)
    faces=inverse[faces]
    valid=(faces[:,0]!=faces[:,1])&(faces[:,1]!=faces[:,2])&(faces[:,2]!=faces[:,0])
    faces=faces[valid]
    return vertices,faces


def _gradient(vertices):
    eps=.0003;out=[]
    for k in range(3):
        delta=np.zeros(3);delta[k]=eps
        out.append((body_field(vertices+delta)-body_field(vertices-delta))/(2*eps))
    n=np.stack(out,axis=1);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
    return n


def body_front_surface(x,y):
    """Frontmost skin Z for fitting clothing; NaN outside the silhouette.

    This queries the same implicit surface as the mesh.  Clothing can use
    ``max(authored_z, body_front_surface(x,y)+clearance)`` where finite.
    The body itself must never be flattened or cut to fit a garment.
    Inputs broadcast as NumPy arrays; a scalar input pair returns a float.
    """
    x,y=np.broadcast_arrays(np.asarray(x,float),np.asarray(y,float))
    zs=np.linspace(-.172,.225,25)
    p=np.stack(np.broadcast_arrays(x[...,None],y[...,None],zs),axis=-1)
    values=body_field(p)
    inside=values<0
    # The last negative sample selects the frontmost intersection even if a
    # ray intersects more than one connected lobe near an upper arm.
    indices=np.max(np.where(inside,np.arange(len(zs)), -1),axis=-1)
    valid=(indices>=0)&(indices<len(zs)-1)
    index=np.clip(indices,0,len(zs)-2)
    lo=zs[index].copy();hi=zs[index+1].copy()
    for _ in range(23):
        mid=(lo+hi)*.5
        value=body_field(np.stack([x,y,mid],axis=-1))
        lo=np.where(value<0,mid,lo)
        hi=np.where(value<0,hi,mid)
    front=np.where(valid,(lo+hi)*.5,np.nan)
    return float(front) if front.ndim==0 else front


def build(ctx=None):
    ctx=ctx or {};shape=tuple(ctx.get('body_grid',(70,88,44)))
    v,f=_isosurface(body_field,shape);normals=_gradient(v)
    # Skin geometry is independent of garment tessellation and neckline.
    # A discontinuous covered-region clamp creates shelves at the armholes.
    # Fit the garment outside this surface, using body_front_surface instead.
    uv=np.column_stack([.5+np.arctan2(v[:,0],v[:,2])/(2*math.pi),(v[:,1]-.87)/.635])
    colors=np.tile([.93,.68,.62],(len(v),1))
    return [{'name':'Body/Continuous_Neck_Shoulders_UpperArms_Torso',
             'vertices':v.astype(np.float32),'faces':f.astype(np.int32),
             'normals':normals.astype(np.float32),'uv':uv.astype(np.float32),
             'colors':colors.astype(np.float32),'material':'skin','bone':'chest',
             'component':'body','inferred':True,
             'metadata':{'method':'authored implicit fields + handwritten marching tetrahedra',
                         'replaces':'Anatomy/Neck_Continuous_Profile','crop_lower_y':.87,'grid':list(shape),
                         'clothing_contact':'body_front_surface; preserve smooth skin, fit cloth outside'}}]


if __name__=='__main__':
    import time,json
    t=time.time();p=build({})[0];v=p['vertices'];f=p['faces'];tri=v[f]
    area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
    print(json.dumps({'vertices':len(v),'triangles':len(f),'finite':bool(np.isfinite(v).all()),
          'degenerate':int((area<1e-14).sum()),'seconds':time.time()-t,'bounds':[v.min(0).tolist(),v.max(0).tolist()]}))
