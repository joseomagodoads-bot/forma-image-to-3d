"""Brazil jersey. Neckline, shoulder pitch and diagonal stretch creases are
read from the photograph. Back folds, dart depth and folded returns inferred.
"""
import numpy as np
import bust
from loom import grid
MATS={}

# Contours in the projected pose. Back depth under the hair is inferred.
tab=np.array([
 [306,479,565,44,45],[312,478,566,46,47],[324,474,570,48,49],
 [330,466,576,51,53],[333,453,589,53,55],[339,435,607,57,58],
 [350,395,646,62,63],[364,384,656,69,69],[390,383,656,84,81],
 [420,387,652,102,90],[450,389,649,116,97],[480,391,646,115,96],
 [500,396,640,109,94],[520,403,631,100,91],[544,408,621,89,86],
 [561,409,614,84,83],[574,410,608,82,81],[586,407,604,81,80],
 [598,408,597,80,80],[603,403,595,80,80],[611,401,596,80,81],
 [622,394,598,81,82],[633,388,595,83,84],[645,376,597,86,87],
 [655,371,596,88,90],[670,364,601,91,93],[690,356,606,95,97],
 [707,349,611,100,101]
],float)
Y=tab[:,0]
P=tab[:,1:]
D=np.diff(P,axis=0)/np.diff(Y)[:,None]
A,B=D[:-1],D[1:]
M=np.vstack((D[0],np.divide(2*A*B,A+B,out=np.zeros_like(A),where=A*B>0),D[-1]))

def profile(y):
    y=np.clip(y,Y[0],Y[-1])
    i=np.clip(np.searchsorted(Y,y)-1,0,len(Y)-2)
    h=Y[i+1]-Y[i]
    t=((y-Y[i])/h)[...,None]
    u=1-t
    q=P[i]*u*u*(1+2*t)+P[i+1]*t*t*(1+2*u)+h[...,None]*u*t*(u*M[i]-t*M[i+1])
    l,r,d,b=np.moveaxis(q,-1,0)
    return (l+r)*.5,(r-l)*.5,d,b

def g(x):
    return np.exp(-x*x)

def ramp(t):
    a=np.clip(t,0,1)
    return a*a*(3.-2.*a)

def _relief(x,y):
    # Fabric is stretched across the chest with a shallow bridge between curves.
    dx=x-518+.11*(y-452)
    relief=(18.+9*g((np.sqrt(dx*dx+70)-59.)/34))*g((y-468)/54)
    def pleat(d,w):
        t=d/w
        return g(t)-.58*g((t-1.47)/1.12)
    # Tension under the armholes.
    relief+=3.6*g((x-625)/24)*pleat(x-626-.16*(y-400),4)*g((y-401)/47)
    relief+=3.3*g((x-411)/20)*pleat(x-406+.31*(y-410),4)*g((y-401)/36)
    relief+=2.4*g((x-489)/45)*pleat(y-423+.004*(x-494)**2,4.7)
    relief+=1.5*g((x-506)/41)*pleat(y-445+.0015*(x-506)**2,4)
    # Pull from the lifted shoulder to the opposite waist.
    relief+=6.5*g((x-441)/34)*pleat(y-544+.65*(x-440)-.007*(x-440)**2,6.)
    relief+=8.1*g((x-477)/74)*pleat(y-567+.51*(x-473)+.0017*(x-473)**2,8.)
    relief+=5.4*g((x-513)/49)*pleat(y-596+.72*(x-510)+.0024*(x-510)**2,9.)
    relief+=4.7*g((x-421)/27)*pleat(y-583+.19*(x-421),4.2)
    relief+=4.2*g((y-572)/45)*pleat(x-586-.15*(y-571),4.6)
    relief+=3.1*g((y-553)/42)*pleat(x-603-.08*(y-561),4.7)
    relief+=3.0*g((y-528)/33)*pleat(x-425+.20*(y-532),4.)
    # Compression and a second, thinner curl above the hem.
    relief+=5.9*g((x-478)/92)*pleat(y-633-.38*(x-474)+.0011*(x-474)**2,5.)
    relief+=4.7*g((x-552)/47)*pleat(y-642+.36*(x-557)+.002*(x-556)**2,4.1)
    relief+=4.6*g((x-462)/71)*pleat(y-653-.24*(x-460)+.0017*(x-461)**2,4.5)
    relief+=2.8*g((x-530)/47)*pleat(y-675-.16*(x-530),5)
    return relief

def _z(x,y,c,d,b):
    neg=np.maximum(-c,0)
    pos=np.maximum(c,0)
    zc=3.*ramp((382.-y)/45)
    dx=x-516.
    back=(3.*g(dx/16)-4*g((abs(dx)-59)/35))*g((y-437)/106)
    back+=3.*np.sin((y+.23*x+8.*np.cos(x*.035))*.17)*g((y-595)/54)
    return zc+d*pos+_relief(x,y)*pos**1.45-b*neg+back*neg**2

def front(x,y):
    """Outside face of the jersey shell in the pose image, including collar."""
    x,y=np.broadcast_arrays(x,y)
    xc,r,d,b=profile(y)
    c=np.sqrt(np.maximum(0.,1.-((x-xc)/r)**2))
    delta=((x-521)/68.)**2+((y-333)/51.)**2
    return _z(x,y,c,d,b)+np.where((y>=327)&(delta<1.07),2.,0.)

def _neck(s,c,w):
    # Find the intersection of each meridian with the neckline ellipse.
    a=330.+3*w
    h=41+10*w
    low,hi=a+0*s,a+h+0*s
    for _ in range(19):
        y=.5*(low+hi)
        xc,rx,_,_=profile(y)
        outside=((xc+rx*s-521)/(55+13*w))**2+((y-a)/h)**2>1.
        low,hi=np.where(outside,low,y),np.where(outside,y,hi)
    return np.where(c<0,a+c*(23.-2*w),.5*(low+hi))

def _xyz(s,c,y,lift=0.):
    xc,r,d,b=profile(y)
    x=xc+r*s
    z=_z(x,y,c,d,b)
    return np.stack((x+s*lift,y,z+c*lift),-1)

def build(ctx):
    n=160
    theta=np.arange(n)*2*np.pi/n-np.pi
    # Spend more columns over the front to resolve the asymmetric gathers.
    theta=theta-.30*np.sin(theta)
    s,c=np.sin(theta),np.cos(theta)
    def between(start,end,count):
        return start+(end-start)*np.arange(count)[:,None]/count
    opening=_neck(s,c,1.)
    hem=665.8+23.2*s+27.6*c+1.45*np.sin(3*theta)
    y=np.vstack([between(opening,401,22),between(401+0*c,506,31),
                 between(506+0*c,598,37),between(598,hem-14,34),
                 hem-14,hem-12,hem-11,hem-10,hem-8.8,hem-8,hem-6,hem-4,hem-2,hem-1,hem-.4,hem,hem-.25,hem-1,hem-3])
    h=hem-y
    lift=.55*g((h-10.9)/.97)-.28*g((h-9.2)/.76)+.65*g((h-2.2)/3)
    lift[-6:]+=np.array([0,-.2,-.6,-1.05,-1.35,-1.45])[:,None]
    xyz=_xyz(s,c,y,lift)
    tint=.055*g((h-9.4)/.97)+.065*g((h-.3)/1.1)+.095*g((y-opening)/2.2)
    tint+=.089*g((y-513.)/19.)*np.maximum(c,0)
    rgb=1.-tint[...,None]*[.53,.92,1.]
    shirt=grid('Canary_stretch_jersey',xyz,'yellow','chest',colors=rgb,wrap=True)
    # Rib-knit collar folds back toward the neckline and meets the body shell.
    w=np.array([0,.003,.012,.042,.105,.20,.32,.44,.56,.68,.80,.895,.958,.988,.997,1.])[:,None]
    y=_neck(s,c,w)
    lift=np.array([-1.05,-.37,.45,1.16,1.54,1.68,1.79,1.88,1.88,1.79,1.68,1.54,1.2,.73,.31,0.])[:,None]
    pts=_xyz(s,c,y,lift)
    tint=.16*g(w/.068)+.22*g((w-1)/.068)+0*c
    collar=grid('Forest_ribbed_neckband',pts,'green','chest',colors=1.-tint[...,None]*[1.,1.,1.],wrap=True)
    return [shirt,collar]
