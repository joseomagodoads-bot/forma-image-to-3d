"""One continuous shell, with flow lines originating at a displaced parting."""
import numpy as np
from loom import grid, part
from locks import lock

def _step(x):
    t=np.clip(x,0,1)
    return t*t*(3-2*t)

def _surface(a,t):
    # The hairline dips in front of the ears, then arches over the helix.
    s=np.abs(a)
    low=1.717-.059*_step((s-.36)/.84)-.098*_step((s-1.55)/.72)
    low-=.020*np.exp(-((s-1.139)/.118)**2)
    low+=.0028*np.sin(10*a+.8)+.0016*np.cos(19*a)
    phi=t*np.arccos((low-1.673)/.175)
    # Rotate polar rings progressively. The root sits above the left brow.
    fade=1-_step(phi/1.18)
    b=a+.098*np.sin(2.7*phi)*np.cos(a-.3)+.055*np.sin(2*a)*np.sin(1.8*phi)
    x,y,z=np.sin(phi)*np.sin(b),np.cos(phi),np.sin(phi)*np.cos(b)
    u=.692*fade
    y,z=y*np.cos(u)-z*np.sin(u),z*np.cos(u)+y*np.sin(u)
    u=.296*fade
    x,y=x*np.cos(u)-y*np.sin(u),x*np.sin(u)+y*np.cos(u)
    normal=np.stack([x,y,z],-1)
    v=normal*[.146,.175,.148]+[0,1.673,-.011]
    # Scalloped channels break into finer grooves, fading into the common root.
    phase=19*a+.77*np.sin(5*a+.23)+.73*np.sin(3*a-1.4*phi)
    ridge=(np.cos(phase)-.24*np.cos(2*phase)+.17*np.cos(3*phase+.8*phi))*_step(phi/.36)
    line=v[...,0]+.008+.30*v[...,2]+.003*np.sin(27*v[...,2])
    trench=np.exp(-(line/.006)**2)*_step((v[...,2]+.073)/.068)*_step((.102-v[...,2])/.030)
    trench*=_step((v[...,1]-1.753)/.045)
    # Roll the lip into the cranium, keeping the lower edge hidden under skin.
    fold=_step((t-.91)/.09)
    relief=.00185*ridge-.004*trench
    v+=normal*relief[...,None]
    v[...,[0,2]]*=1-.34*fold[...,None]
    glow=np.exp(-((y-.61-.09*x)/.144)**2)
    tone=.748+.097*ridge+.085*glow-.214*trench-.13*fold
    col=np.stack([tone+.053*glow,tone,tone+.034],-1)
    return v,col.clip(0,1),normal

def build(ctx):
    n=192
    a=np.arange(n)*2*np.pi/n-np.pi
    t=np.r_[np.linspace(1,.913,9),np.linspace(.906,.013,61)][:,None]
    v,col,_=_surface(a,t)
    mesh=grid('crown',v,'hair',wrap=True,colors=col)
    tip,tint,_=_surface(np.array(0.),np.array(0.))
    k=len(mesh['vertices'])
    i=np.arange(n)
    j=(i+1)%n
    f=np.vstack([mesh['faces'],np.c_[i,np.full(n,k),j],
                 np.c_[k-n+i,k-n+j,np.full(n,k+1)]])
    shell=part('crown',np.vstack([mesh['vertices'],[0,1.667,-.021],tip]),f,
               'hair',uv=np.vstack([mesh['uv'],[.5,0],[.5,1]]),
               colors=np.vstack([mesh['colors'],[.45,.44,.53],tint]))
    result=[shell]
    # Broad locks leave the part in opposite directions, merging into the cap
    # before reaching the ear. The asymmetric outer arc is deliberately fuller.
    for i,(angle,end,width,depth) in enumerate([
        (1.22,.88,15,5),(1.62,.84,18,6),(2.04,.78,17,6),(2.46,.76,14,5),
        (-1.47,.83,16,5),(-1.93,.83,15,5),(-2.38,.75,14,4.5)]):
        u=np.linspace(0,1,12)
        a=angle+np.sign(angle)*(.19*np.sin(3*u)-.07*u)
        pts,_,direction=_surface(a,.009+end*u)
        bulb=np.sin(np.pi*u)**.68
        pts+=direction*(-.005+.006*bulb)[:,None]
        guides=np.c_[pts,.001*width*(.052+bulb),.001*depth*(.12+bulb)]
        axis=np.cross(pts[2]-pts[1],direction[1])
        result.append(lock('crown_sweep_%02d'%i,guides,'hair',i+5,4,16,axis))
    return result
