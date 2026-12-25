"""Set-in sleeves. Shoulder backs under the curls and cuff returns inferred.
The lifted sleeve bends towards the viewer with the upper arm, with less cloth
at the inner elbow to keep the bent forearm clear of the hem.
"""
import numpy as np
import arms, jersey
from loom import grid, smooth, part
MATS={}

def _sections(side):
    guide=arms.path(side,'upper')
    if side=='L':
        # sleeve length measured on the centre line, not the sloping edge.
        q=np.array([[405,344,-3,6,8],[403,346,-3,20,21],[401,352,-4,32,31],
                    [398,365,-5,40,41],[394,382,-5,44,45],
                    [*guide[0,:3],44,46],[*guide[6,:3],44,46],
                    [*guide[12,:3],43,44],[*guide[18,:3],45,44]],float)
        u=np.array([1.,0.,0.])
        v=np.array([0.,0.,-1.])
    else:
        q=np.array([[620,360,-61,7,7],[622,361,-59,20,21],
                    [626,365,-52,34,34],[633,370,-37,43,44],
                    [*guide[0,:3],48,49],[*guide[6,:3],50,49],
                    [*guide[12,:3],51,47],[687,437,99,52,46]],float)
        u=np.array([.937,-.275,-.217])
        v=np.array([.143,.863,-.495])
    a=smooth(q,8)
    dist=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(a[:,:3],axis=0),axis=1))]
    rem=dist[-1]-dist
    # Sample both seam beads explicitly and turn the cuff inwards.
    h=np.r_[rem[rem>29],27,25,23,22,21,20,19,18.6,18,17.5,17,16,14,11,8,5,3,2,1,.35,0,.22,.8,2,4,7,10]
    r=np.stack([np.interp(-h,-rem,b) for b in a.T],-1)
    return r,h[:,None],u,v

def _sleeve(side):
    q,h,u,v=_sections(side)
    g=jersey.g
    ramp=jersey.ramp
    n=88
    a=np.arange(n)*2*np.pi/n
    c,s=np.cos(a),np.sin(a)
    r=q[:,None,:3]
    low=ramp((125-h)/94)
    gather=ramp((h-14)/39)*ramp((147-h)/40)
    if side=='L':
        r=r+low[...,None]*(17*c-1.2*s+1.3*np.sin(2*a))[...,None]*[0,1,0]
        t=a+1.63+.004*h
        fold=2.4*np.cos(9*t)*g((c+.01)/.8)+1.1*np.sin(5*t+.048*h)
        fold+=2.1*g((h-91+24*c)/6)*np.maximum(0,-s)
    else:
        # Trim back the upper sector where the wrist passes in front.
        r=r+low[...,None]*np.minimum(s,0)[...,None]*[1,1,13]
        r=r+low[...,None]*np.minimum(c,0)[...,None]*[-7,-3,0]
        t=a+.005*h
        fold=2.6*np.sin(8*t-.2)*(.65-.35*c)+1.15*np.cos(5*a+.065*h)
        fold+=3.4*g((h-69-19*s)/6)*np.maximum(0,-c)
    lift=gather*fold+.53*g((h-22)/.98)-.27*g((h-20)/.88)
    lift+=.8*g((h-10)/7)
    lift[-8:]+=np.array([-.05,-.36,-.99,-1.68,-2.1,-2.35,-2.43,-2.45])[:,None]
    xyz=r+(q[:,3,None]*c+lift*c)[...,None]*u+(q[:,4,None]*s+lift*s)[...,None]*v
    if side=="R":
        # Deep turn underneath the foreshortened cuff, mostly in shadow.
        xyz[-3:]-=np.array([2.,9.,21.])[:,None,None]*(np.maximum(0,s)[None,:,None]**.75)*(c[:,None]*u+s[:,None]*v)
    tint=.12*g((h-18)/1.42)+.055*g((h-20.3)/.7)+.043*g((h-1)/1.4)+.012*np.maximum(-fold,0)*gather
    tint[-6:]+=np.linspace(.03,.56 if side=="R" else .35,6)[:,None]
    color=1.-tint[...,None]*[.76,.91,1.]
    j=np.flatnonzero(h[:,0]==18)[0]
    bone='arm_'+side
    body=grid('Set_in_sleeve_'+side,xyz[:j+1],'yellow',bone,colors=color[:j+1],wrap=True)
    # Close the shoulder crown under the jersey.
    k=np.arange(n)
    z=len(body['vertices'])
    f=np.vstack([body['faces'],np.c_[k,np.full(n,z),(k+1)%n]])
    body=part(body['name'],np.vstack([body['vertices'],xyz[0].mean(0)]),f,'yellow',bone,
              np.vstack([body['uv'],[.5,0]]),np.vstack([body['colors'],color[0].mean(0)]))
    trim=grid('Forest_folded_cuff_'+side,xyz[j:],'green',bone,colors=color[j:],wrap=True)
    return [body,trim]

def build(ctx):
    return _sleeve('L')+_sleeve('R')
