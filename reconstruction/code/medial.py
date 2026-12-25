"""Adaptive signed volume from the maximal discs of an orthographic mask.

At each foreground location i, inscribe the largest ball whose projection fits.
The maximum of r_i² - |p-i|² over i is positive inside the union. A separable
quadratic transform gives the implicit solid without allocating one ball per
pixel. A side observation or per-section depth data may override the symmetry.
Coordinates for the sampling lattice are (image x, image y, front z).
"""
import numpy as np

def quadratic(a):
    """Lower envelope of translated parabolas. Tiled for a bounded heap."""
    for i in range(2):
        n=len(a)
        m=np.arange(n,dtype='f')
        q=(m[:,None]-m[None,:])**2
        a=np.concatenate([np.min(q[lo:lo+20,:,None]+a[None],axis=1)
                          for lo in range(0,n,20)],axis=0).T
    return a

def blur(q,n):
    for _ in range(n):
        for ax in (0,1):
            q=.25*(np.roll(q,1,axis=ax)+2*q+np.roll(q,-1,axis=ax))
    return q

def envelope(mask):
    if mask.ndim!=2 or not mask.any():raise ValueError("Invalid mask")
    d=np.maximum(0,np.sqrt(quadratic(np.float32(mask)*1.e7))-.46)
    sq=-quadratic(np.where(mask,-d*d,np.float32(1.e7)))
    # Filter radii in the interior, preserve thin appendages and openings.
    filtered=blur(sq,3)
    sq=np.where(mask,np.maximum(.17,.15*sq+.85*filtered),np.minimum(-.24,sq))
    # Continue rounded sections across the rim to suppress quantization ridges.
    big=blur(sq,3)
    w=np.clip((np.abs(big)-2.)/24.,0,1)
    return np.where(mask, np.maximum(.2,(1-w)*sq+w*big),np.minimum(-.24,(1-w)*sq+w*big)).astype('f')

def nets(q,depth=1.,side=None,offset=0.):
    """Dual surface nets. One quad shared by the four cells of a crossing."""
    r=np.sqrt(np.maximum(q.max(1),.01))
    scale=np.full(len(q),depth,dtype='f')
    z0=np.zeros(len(q),'f')+offset
    if side is not None:
        # side is an H x 2 array with (centre Z, half thickness) per row
        scale=np.clip(side[:,1]/r,.025,100)
        z0=side[:,0]+offset
    # Scaled squared distance, extended to enclose all the zero crossings.
    ext=int(np.ceil(np.max(np.abs(z0)+r*scale)))+3
    if ext>2*max(q.shape)+32:raise ValueError('Depth exceeds the mask size limit')
    dz=max(1.,ext/152.)
    zv=np.arange(-np.ceil(ext/dz),np.ceil(ext/dz)+1,dtype='f')*dz
    sq=q*scale[:,None]**2
    # Axis 0,1,2 correspond to X,Y,Z in a right handed lattice.
    inside=(sq.T[:,:,None]>(zv[None,:]-z0[:,None])**2)
    dims=inside.shape
    if any(np.take(inside,[0,-1],axis=a).any() for a in range(3)):raise ValueError('The mesh needs a wider margin')
    def field(ijk):
        x,y,k=ijk.T
        return sq[y,x]-(zv[k]-z0[y])**2
    cells=[];points=[]
    for a in range(3):
        i=np.argwhere(np.diff(inside,axis=a)).astype('i')
        e,u,v=np.roll(np.eye(3,dtype='i'),-a,axis=0)
        fa,fb=field(i),field(i+e)
        p=i+e[None,:]*np.clip(fa/(fa-fb),.001,.999)[:,None]
        p[:,2]=zv[0]+p[:,2]*dz
        pts=i[:,None,:]+np.array([0*u,-u,-u-v,-v])
        pts[fa<0]=pts[fa<0,::-1,:]
        cells.append(np.ravel_multi_index(tuple(pts.transpose(2,0,1)),dims))
        points.append(p)
    _,ix=np.unique(np.concatenate(cells).ravel(),return_inverse=True)
    p=np.vstack(points)
    xyz=np.column_stack([np.bincount(ix,weights=col.repeat(4)) for col in p.T])/np.bincount(ix)[:,None]
    tile=ix.reshape((-1,4))
    faces=tile[:,[0,1,2,0,2,3]].reshape((-1,3))
    # Fairing on quads instead of triangles avoids bias along a diagonal.
    l=ix; b=np.roll(tile,1,axis=1).ravel()
    w=np.bincount(l)
    for t in (.55,)*10+(-.51,)*2:
        mean=np.column_stack([np.bincount(l,weights=col[b]) for col in xyz.T])/w[:,None]
        xyz+=t*(mean-xyz)
    return xyz,faces.astype('i')

def topology(f):
    e=np.sort(np.stack((f,np.roll(f,-1,axis=1)),-1).reshape(-1,2),axis=1)
    _,freq=np.unique(e[:,0].astype(np.int64)*(int(f.max())+1)+e[:,1],return_counts=True)
    return {'open_edges':int((freq==1).sum()),'nonmanifold_edges':int((freq>2).sum()),
            'euler':int(len(np.unique(f))-len(freq)+len(f))}
