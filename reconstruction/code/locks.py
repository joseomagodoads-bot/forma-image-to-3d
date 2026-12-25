"""Layered, fluted resin hair with rotation-minimizing cross sections."""
import numpy as np
from code_mesh import unit
from loom import smooth,grid,part

def lock(name,guides,mat='hair',seed=0,steps=6,sides=20,axis=None,twist=0.):
    a=smooth(guides,steps)
    xyz=a[:,:3];t=unit(np.gradient(xyz,axis=0));n=len(t)
    u=np.linspace(0,1,n);r=a[:,3].clip(.00006);d=a[:,4].clip(.00005)
    r[0]*=.24;d[0]*=.26;r[-1]*=.22;d[-1]*=.28
    if axis is None:
        axis=np.cross(t[1],xyz[1]-[0,1.66,-.012]);axis=unit(axis)
    ref=np.asarray(axis,float);Q=[]
    for i in range(n):
        ref=ref-t[i]*np.dot(ref,t[i])
        if np.linalg.norm(ref)<.00005:ref=np.cross(t[i],np.eye(3)[np.argmin(abs(t[i]))])
        ref=unit(ref);Q.append(ref)
    Q=np.array(Q);N=np.cross(t,Q);tw=(twist*u)[:,None];q=Q*np.cos(tw)+N*np.sin(tw);b=np.cross(t,q)
    a=np.arange(sides)*2*np.pi/sides;X=np.cos(a)[None,:];Y=np.sin(a)[None,:]
    rr=X*r[:,None];ridge=np.sin(9.4*X+.6*seed+1.6*u[:,None])
    dd=Y*d[:,None]*(.97+.034*ridge+.012*np.sin(20*X-3*u[:,None]+seed))
    coords=xyz[:,None,:]+rr[...,None]*q[:,None,:]+dd[...,None]*b[:,None,:]
    c=(.79+.056*ridge+.045*np.sin(3*X+seed)+.043*np.cos(17*X+seed+u[:,None]))*(.92+.08*np.sin(u[:,None]*np.pi))
    col=np.clip(np.stack([c,c,c+.035],axis=-1),0,1)
    p=grid(name,coords,mat,colors=col,wrap=True)
    z=n*sides;i=np.arange(sides);j=(i+1)%sides
    f=np.vstack([p['faces'],np.column_stack([i,np.full(sides,z),j]),np.column_stack([z-sides+i,z-sides+j,np.full(sides,z+1)])])
    return part(name,np.vstack([p['vertices'],xyz[0],xyz[-1]]),f,mat,uv=np.vstack([p['uv'],[.5,0],[.5,1]]),colors=np.vstack([p['colors'],[.65,.65,.7],[.6,.6,.64]]))
