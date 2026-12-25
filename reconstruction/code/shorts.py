"""Brazil running shorts, fitted to the tilted pelvis and two thigh sections.

The front piping, raised side vents and fold trajectories follow the photo.
The continuation around the back and the hidden inside hems are inferred.
"""
import numpy as np
import bust, legs
from loom import grid, sweep

MATS = {}
# Left and right silhouettes and the envelope of the centre seam.
_profile=np.array([
 [630,389,591,82],[650,371,597,83],[670,353,601,89],
 [690,340,605,93],[710,328,610,97],[730,317,617,101],
 [750,307,624,104],[770,297,630,105],[790,289,635,104],
 [810,283,638,99],[830,280,640,84],[850,279,640,60],
 [863,279,639,42],[872,280,639,31],[883,281,638,10],
 [890,282,637,0],[900,284,636,0],[915,287,632,0],[930,290,630,0]
],float)
_curve=legs._curve(_profile)

def ramp(x):
    x=np.clip(x,0,1)
    return x*x*(3-2*x)
def gauss(x):
    return np.exp(-x*x)

def pattern(y):
    k,q,d=_curve
    i=(np.searchsorted(k,y)-1).clip(0,len(k)-2)
    h=(k[i+1]-k[i])[...,None]
    t=(y-k[i])[...,None]/h
    v=q[i]+(q[i+1]-q[i])*ramp(t)+h*t*(1-t)*((1-t)*d[i]-t*d[i+1])
    mid=bust.section(y)[0]-2+1.5*ramp((y-760)/58)
    mid-=1.6*ramp((y-820)/76)
    return mid,*np.moveaxis(v,-1,0)

def top(u,c):
    # Waistline falls from the far hip to the nearer one.
    return 690+24*u+32*c+4*u*c

def cloth(s,x,y,u,c,depth):
    # u = distance from centre divided by distance to the outer contour.
    # Interpolate in the square root of that contour's distance so the
    # anterior and posterior surfaces meet tangentially along both flanks.
    sign=1. if s=='R' else -1.
    side=np.where(c>=0,1.,-1.)
    legx,legz,rx,rz=legs.section(s,y)
    blend=ramp((y-704)/76)
    inner=ramp((y-870)/20)
    w=np.sqrt(np.maximum(0,1-u))
    shift=legz*blend
    z0=shift*(1-(1-inner)*np.exp(-u*52))
    waist=depth*np.sqrt(1+u)-side*z0*(1-u)**1.5
    thigh=2*(rz+5.0)*np.sqrt(u)*blend
    # Round the line where the cloth becomes taut over the quadriceps.
    rad=27-22*ramp((y-796)/73)
    bridge=np.maximum(waist,thigh)+.25*rad*np.maximum(0,1-abs(waist-thigh)/rad)**2
    z=z0+side*w*bridge
    t=y-top(sign*u,c)
    band=ramp((24-t)/4)
    ridge=(1.3*gauss((t-2)/1.9)+.95*gauss((t-20)/1.5)
           +band*(1.2+.20*np.sin(.73*x+.06*y)+.14*np.sin(x*.41)))
    # Darts fan out from the central seam. The first pleat on the far
    # thigh ends above the embroidered crest, leaving its surface flatter.
    d=sign*(x-453)
    fold=np.zeros_like(y,dtype=float)
    def pleat(line,size,span,centre):
        h=(y-line)/size
        return gauss((d-centre)/span)*(.78*gauss(h+1)-gauss(h)+.28*gauss(h-1.5))
    if s=='L':
        fold+=3.5*pleat(867-1.18*d+.0032*d*d,5.0,59,68)
        fold+=2.0*pleat(869-.71*d+.0016*d*d,3.8,38,38)
        fold+=1.8*pleat(860-1.75*d-.004*d*d,6.5,34,66)
        fold+=1.5*pleat(859-2.18*d-.006*d*d,5.5,29,51)
    else:
        fold+=3.9*pleat(868-1.01*d+.00375*d*d,5.6,72,94)
        fold+=2.3*pleat(874-.75*d+.0032*d*d,4.1,67,83)
        fold+=2.5*pleat(847-.61*d-.0025*d*d,6.0,48,90)
        fold+=1.6*pleat(842-.97*d-.0031*d*d,5.1,28,67)
    fold*=ramp(u*6)*ramp((t-19)/18)
    stitch=.72*gauss((u-.019)/.010)-.75*gauss(u/.011)
    ridge+=np.where(side>0,fold,-2.4*gauss((u-.28)/.17)*gauss((y-827)/18))+stitch
    ridge+=3.1*gauss((y-791)/23)*gauss((u-.39)/.24)*ramp(u*8)
    ridge*=ramp((890-y)/18)
    return z+side*ridge*np.abs(c)**.85

def front(x,y):
    """Front z in the reference coordinate system, including waistband."""
    x,y=np.broadcast_arrays(np.asarray(x,float),np.asarray(y,float))
    m,l,r,b=pattern(y)
    right=x>=m
    u=np.clip(abs(x-m)/np.where(right,r-m,m-l),0,1)
    c=np.sqrt(1-u*u)
    return np.where(right,cloth('R',x,y,u,c,b),cloth('L',x,y,u,c,b))

def hem(s,a):
    # Distance from the centre inseam around each hem, and screen height.
    k=[0,.12,.31,.55,.78,.91,1,1.065,1.1,1.17,1.29,1.46,1.57,1.84,2.25,2.69,np.pi]
    h=([890,889,887,881,874,866,855,839,817,823,839,850,858,859,850,842,890] if s=='L'
       else [890,881,875,875,880,885,877,866,842,850,874,896,906,913,904,884,890])
    return np.interp(a,k,h)

def build(ctx):
    parts=[]
    for s,sg in (('L',-1),('R',1)):
        bone='thigh_'+s
        # One continuous cutting pattern shared by the contrasting inserts.
        a=np.r_[0,.001,.003,.006,.01,.014,.019,.026,.036,.05,
                np.linspace(.07,1.,47),1.02,1.04,1.065,1.085,1.10,
                np.linspace(1.12,2.,26),np.linspace(2.04,3.09,25),np.pi-.027,
                np.pi-.012,np.pi-.004,np.pi-.001,np.pi]
        u=np.maximum(0,np.sin(a)); c=np.cos(a)
        u[-1]=0
        t=top(sg*u,c)
        end=hem(s,a)
        y=np.vstack([t+np.array([0,1,2,3,5,8,12,16,18,19,20,21,22])[:,None],
                     np.linspace(t+23,end-11,56),end-9,end-8,end-7,end-5,end-3,end-1,end])
        m,l,r,b=pattern(y)
        x=m+u*((r if sg>0 else l)-m)
        z=cloth(s,x,y,u,c,b)
        xyz=np.stack([x,y,z],-1)
        # Two rolled edges tuck the raw cloth inside the waist and leg.
        inward=np.stack([-sg*u,np.zeros_like(u),-c],-1)
        edge=inward.copy()
        edge[:,0]=sg*(1-2*u)
        edge[:,2]=-2*np.sqrt(u*(1-u))*np.sign(c)
        xyz=np.concatenate([xyz[:1]+np.array([5.,1.2])[:,None,None]*inward,
                            xyz,xyz[-1:]+np.array([1.5,6.])[:,None,None]*edge])
        xyz[0,:,1]+=1.8
        xyz[-1,:,1]-=1.8
        shade=np.ones_like(xyz)
        shade[:2]*=.78
        shade[-2:]*=.68
        shade[2:-2]*=(1-.23*gauss((y-t-22.5)/1.8)-.2*gauss((y-end+9)/1.8))[...,None]
        j,k,h=np.searchsorted(a,[1.,1.10,2.])
        def piece(label,mat,i0,i1,j0,j1):
            idx=np.s_[i0:i1+1,j0:j1+1]
            parts.append(grid('Shorts_'+label+'_'+s,xyz[idx],mat,bone,shade[idx],flip=sg<0))
        n=len(xyz)-1
        piece('front','navy',0,n-8,0,j)
        piece('hem','white',n-8,n,0,j)
        piece('binding','white',0,n,j,k)
        piece('vent','green',0,n-7,k,h)
        piece('edging','yellow',n-7,n,k,h)
        piece('back','navy',0,n,h,len(a)-1)
        # Side pocket welt runs diagonally into the binding.
        w=np.linspace(0,1,27)
        px,py=((369-39*w,709+50*w) if s=='L' else (581+25*w,749+50*w))
        pts=np.stack([px,py,front(px,py)+.25],-1)
        parts.append(sweep('Shorts_welt_'+s,pts,.77,'navy',bone,sides=6))
        parts.append(sweep('Shorts_welt_thread_'+s,pts+[0,0,.7],.24,'white',bone,sides=5))
    return parts
