"""Finely piped velvet bands fitted to the angled arm-hand joins."""
from loom import grid,sweep,oval,union,part
from code_mesh import unit
import numpy as np

def build(ctx):
    parts=[]
    for right,side in [(False,'L'),(True,'R')]:
        B='hand_'+side
        x=unit(np.array([2. if right else 3.,1.,0.]))
        y=unit(np.array([-1.,2.,0.] if right else [1.,-3.,1.055]))
        z=np.cross(x,y)*(1 if right else -1)
        origin=np.array([181,1329,195] if right else [-157,901,130])*.001
        def world(a,b,c):
            return origin+.001*np.stack(np.broadcast_arrays(a,b,c),axis=-1)@np.stack([x,y,z])
        a=np.linspace(0,2*np.pi,73)
        def at(t,b,s=0):
            return world((26.4+.050*b+s)*np.sin(t),b,(21.6-.086*b+s)*np.cos(t))
        band=np.stack([at(a[:-1],b,s) for b,s in [(-6,-2.3),(-6,0),(-5,.27),(4,.27),(5,0),(5,-2.3),(-6,-2.3)]])
        parts.append(grid('Velour_'+side,band,'velvet',B,wrap=True,flip=not right))
        metal=[sweep('rim',at(a,b,.3),.00061,'silver',B,sides=8) for b in [-5.2,4.4]]
        for angle in np.linspace(-np.pi,np.pi,27,endpoint=False):
            metal.append(oval('pin',at(angle,-.5,.49),[.00081]*3,'silver',B,nu=8,nv=5))
        for rr,material,tag,depth in [(1,'silver','rosette',22.3),(.79,'gem','stone',22.9)]:
            p=oval(tag+side,[0,0,0],[5.55*rr,5.55*rr,2.2*rr],material,B,nu=8,nv=5)
            X,Y,Z=p['vertices'].T
            p['vertices']=world(X,Y-.5,Z+depth).astype('f');p.pop('normals')
            if material=='silver':metal.append(p)
            else:parts.append(p)
        parts.append(union('Wristwork_'+side,metal))
    return parts
