"""Short cable chain and green fan pendant. The back run, alternating
link pitch, bail and setting depth are inferred from the visible drape."""
import numpy as np
import bust, jersey
from loom import smooth, part, unit

MATS={}

def _drape():
    # Left to right across the front, then along the hidden nape.
    x,y=smooth([(480,332),(482,342),(488,354),(497,369),(507,384),
                (514,390),(517.8,391.4),(522,389.6),(534,380),
                (546,365),(558,349),(565.8,337),(567,332)],12).T
    edge=330+41*np.sqrt(1-((x-521)/55)**2)
    t=jersey.ramp((y-edge+8)/8)
    z=(1-t)*bust.front(x,y)+t*jersey.front(x,y)+2.05
    # A short span under tension bridges the rolled edge of the ribbing.
    for _ in range(8):
        z[1:-1]=np.maximum(z[1:-1],.5*(z[:-2]+z[2:]))
    front=np.c_[x,y,z]
    angle=np.linspace(np.pi/2,3*np.pi/2,110)
    yy=320+19*np.cos(angle)
    xc,zc,rx,rz=bust.section(yy)
    back=np.c_[xc+(rx+2.2)*np.sin(angle),yy,zc+(rz+2.2)*np.cos(angle)]
    l=smooth([back[-1],[478.3,321,14],[478.6,324,23],
              [479.1,327.8,31.8],front[0]],8)
    r=smooth([front[-1],[567.2,328,27],[567,324,19],
              [566.7,321,11],back[0]],8)
    return np.vstack([l[:-1],front,r[1:-1],back])

def _loops(name,centers,u,v,radius,steps=14,sides=7):
    # Parametric torus swept along each ellipse, periodic in both directions.
    a=np.arange(steps)[None,:,None]*2*np.pi/steps
    b=np.arange(sides)[None,None,:,None]*2*np.pi/sides
    u,v=u[:,None,:],v[:,None,:]
    mid=centers[:,None,:]+u*np.cos(a)+v*np.sin(a)
    direction=unit(v*np.cos(a)-u*np.sin(a))
    normal=unit(np.cross(u,v))
    offset=np.cos(b)*normal[:,:,None,:]+np.sin(b)*np.cross(direction,normal)[:,:,None,:]
    xyz=mid[:,:,None,:]+radius*offset
    i=np.arange(np.prod(xyz.shape[:-1])).reshape(xyz.shape[:-1])
    j=np.roll(i,-1,axis=2)
    k=np.roll(i,-1,axis=1)
    f=np.stack([i,j,k,j,np.roll(j,-1,axis=1),k],axis=-1)
    return part(name,xyz,f,'gold','neck')

def _cable():
    path=_drape()
    s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    n=2*round(s[-1]/4.72)
    samples=np.arange(n)*s[-1]/n
    c=np.stack([np.interp(samples,s,q) for q in path.T],axis=1)
    axis=unit(np.roll(c,-1,axis=0)-np.roll(c,1,axis=0))
    # The lateral direction follows the surface around the neck.
    near=np.clip((345-c[:,1])/16,0,1)
    norm=unit(np.c_[near*(c[:,0]-522),-25*(1-near),near*(c[:,2]-4)+42*(1-near)])
    side=unit(np.cross(axis,norm))
    twist=np.where(np.arange(n)%2,.28,-1.29)[:,None]
    cross=side*np.cos(twist)+np.cross(axis,side)*np.sin(twist)
    return _loops('Fine_interlocking_cable',c,axis*1.61,cross*.83,.315)

def _setting(name,outline,profile,mat):
    # Convex bevelled relief, projected onto a plane tangent to the chest.
    outline=np.array(outline)
    n=len(outline)
    rings=np.array([outline*r for r,h in profile])
    x,y=rings.transpose(2,0,1)
    heights=np.array([h for r,h in profile])[:,None]
    xyz=np.stack([517.6+x,405+y,99.2+.862*y+heights],axis=-1)
    i=np.arange(len(xyz)*n).reshape(-1,n)[:-1]
    j=np.roll(i,-1,axis=1)
    f=np.stack([i,j,i+n,j,j+n,i+n],axis=-1).reshape(-1,3)
    k=np.arange(1,n-1)
    cap=np.c_[0*k,k,k+1]
    f=np.vstack([f,cap[:,::-1],cap+n*(len(xyz)-1)])
    return part(name,xyz,f,mat,'chest')

def build(ctx):
    fan=[(-11.6,-3.6),(-10.8,-5.2),(-6,-7.1),(0,-7.8),(6,-7.1),
         (10.8,-5.2),(11.6,-3.6),(8.5,2.8),(1.2,11.8),(0,12.6),
         (-1.2,11.8),(-8.5,2.8)]
    diamond=[(0,-4.2),(4.8,-.9),(0,5.5),(-4.8,-.9)]
    return [_cable(),
        _loops('Pendant_bail',np.array([[517.7,394.0,92.8]]),
               np.array([[0,3.9,2.9]]),np.array([[.8,-1.15,1.65]]),.77,32,10),
        _setting('Fan_gold_bezel',fan,[(.91,.15),(.98,.5),(1,1.3),(1,2.6),
                    (.965,3.5),(.89,3.85),(.82,3.35)],'gold'),
        _setting('Emerald_fan_inlay',fan,[(.80,3.2),(.82,3.7),(.73,4.5),(.52,4.8)],'gem'),
        _setting('Lozenge_gold_inlay',diamond,[(1,4.35),(1,5),(.78,5.64)],'gold')]
