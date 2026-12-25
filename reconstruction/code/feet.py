"""B09. The instep and toe placement follow the photographed projection.
The calcaneus, medial arch, footbed and toe lengths in depth are inferred.
"""
import numpy as np
import legs
from loom import smooth, grid, part

MATS={}
# center x and half width of the sandal footbed
_EDGE={
 'L':[(0,470,0),(.014,470,16),(.06,470,31),(.15,471,40),(.27,471,42),
      (.44,469,44),(.58,465,50),(.69,461,54),(.77,459,55),(.83,459,54),
      (.88,460,52),(.93,464,46),(.97,470,35),(.99,475,22),(1,476,0)],
 'R':[(0,622,0),(.014,622,15),(.06,622,31),(.15,621,40),(.27,620,43),
      (.44,622,45),(.58,615,49),(.69,609,52),(.77,604,53),(.83,601,52),
      (.88,597,48),(.93,590,41),(.97,581,29),(.99,576,18),(1,575,0)]}
_EDGE={s:smooth(q,12) for s,q in _EDGE.items()}

def _bed(s,z):
    t=(z+164)/269
    lift=0. if s=='L' else 109*np.maximum(1-t/.85,0)**1.13
    return 1636+.34*z-lift

def sole(s,t,u):
    """Top of sandal, longitudinal t from 0..1, transverse u from -1..1."""
    t,u=np.broadcast_arrays(t,u)
    a,b,c=_EDGE[s].T
    x=np.interp(t,a,b)+u*np.interp(t,a,c)
    z=4+299*t if s=='L' else -164+269*t+32*np.maximum(1.-t/.52,0)**2
    return np.stack([x,_bed(s,z),z],-1)

# Each section carries center x, half width, plantar z/y and dorsal z/y.
def _contour(s):
    r=[]
    end=1587 if s=='L' else 1504
    for y in range(end-30,end+1,5):
        x,z,rx,rz=legs.section(s,y)
        k=1.-.058*max(0.,(end-y-18)/12)**2
        r.append([x,k*rx,z-k*rz,y,z+k*rz,y])
    if s=='L':
        r.extend([
        [470,30,24,1600,102,1597],[471,32,19,1618,115,1610],
        [472,34,23,1633,129,1622],[472,34,38,1648,142,1632],
        [471,35,61,1657,153,1640],[470,36,94,1666,164,1648],
        [468,39,128,1676,175,1655],[465,43,160,1690,188,1663],
        [462,46,184,1699,201,1672],[460,47,201,1704,211,1682],
        [459,44,212,1707,218,1689],[459,37,219,1706,222,1696],
        [459,24,222,1705,223,1699],[459,11,224,1704,224,1701]])
    else:
        r.extend([
        [612,34,-110,1512,-27,1515],[614,35,-108,1520,-20,1529],
        [616,36,-97,1530,-12,1541],[617,36,-82,1542,-5,1552],
        [617,37,-67,1554,3,1563],[616,38,-48,1570,11,1573],
        [613,40,-30,1585,21,1582],[609,43,-12,1601,31,1592],
        [605,45,7,1616,40,1601],[602,46,24,1629,48,1610],
        [600,44,37,1638,54,1618],[599,37,47,1643,58,1625],
        [598,24,54,1642,60,1632],[598,11,59,1641,61,1636]])
    return smooth(r,5)

_PROFILES={s:_contour(s) for s in _EDGE}

def _skin(s,profile,u,v):
    x,r,zb,yb,zt,yt=np.moveaxis(profile,-1,0)
    # Broad flattened ball, narrow calcaneus and slight medial hollow.
    q=np.clip((zt-(99 if s=='L' else -28))/75,0.,1.)
    p=.5+.5*np.sign(v)*abs(v)**(1-.35*q)
    outer=u if s=='R' else -u
    skew=np.clip((zt-(163 if s=='L' else 12))/43,0.,1.)**2
    dz=-(21 if s=='L' else 24)*skew*np.maximum(outer,0)**2
    z=zb+(zt-zb)*p+dz
    y=yb+(yt-yb)*p+dz*(.34 if s=='L' else .76)
    y-=4.6*q*(1-q)*4*(1-p)*np.maximum(-outer,0)
    return np.stack([x+r*u,y,z],-1)

def dorsum(s,t,u):
    """Instep for straps. Same x as footbed, clamped at the sides of foot.
    t=.25 at heel-side of instep, t=.75 near interdigital web."""
    t,u=np.broadcast_arrays(t,u)
    aa=_PROFILES[s]
    a=np.interp(t,[0,.25,.35,.45,.55,.65,.75,.82,1],
                   [0,7,8.5,10,12,13.8,15.4,16.3,17])*5
    p=np.stack([np.interp(a,np.arange(len(aa)),c) for c in aa.T],-1)
    b=np.clip((sole(s,t,u)[...,0]-p[...,0])/p[...,1],-1,1)
    return _skin(s,p,b,np.sqrt(1-b*b))

def _close(name,xyz,material,bone,colors=None):
    out=grid(name,xyz,material,bone,wrap=True,colors=colors)
    n=xyz.shape[1]
    i=np.arange(n)
    j=(i+1)%n
    k=len(out['vertices'])
    f=np.vstack([out['faces'],np.stack([i,np.full(n,k),j],-1),
                 np.stack([k-n+i,k-n+j,np.full(n,k+1)],-1)])
    if colors is not None:
        colors=np.vstack([out['colors'],colors[[0,-1]].mean(1)])
    return part(name,np.vstack([out['vertices'],xyz[[0,-1]].mean(1)]),
                f,material,bone,np.vstack([out['uv'],[.5,0],[.5,1]]),colors)

# Proximal and distal coordinates taken in order from hallux to fifth toe.
_DIGITS={
 'L':[(487,185,484,292,15.8),(461,191,457,285,9.1),
      (445,190,441,274,7.5),(432,185,429,259,6.5),(423,180,419,237,5.7)],
 'R':[(579,13,569,96,12.7),(597,19,590,89,7.7),
      (612,13,605,78,6.9),(625,8,619,68,6.4),(638,1,631,51,5.5)]}

def _toe(s,i):
    x0,z0,x1,z1,r=_DIGITS[s][i]
    h=(11.0 if s=="L" else 10.5) if i==0 else r*1.04
    tag=s+'_'+str(i+1)
    bone='foot_'+s
    # The pad and interphalangeal joint meet at shallow creases.
    def point(z,u,v):
        w=(z-z0)/(z1-z0)
        c=np.sqrt(np.maximum(.00001,1-np.maximum(0,1-(z1-z)/(r*1.28))**2))
        c*=np.sqrt(np.maximum(.00001,1-np.maximum(0,1-5*w)**2))
        girth=1+.07*np.exp(-((w-.47)/.15)**2)-.052*np.exp(-((w-.63)/.07)**2)
        x=x0+(x1-x0)*w+u*c*girth*r
        y=_bed(s,z)-h*(1+girth*c*v)+.22-1.2*np.exp(-((w-.49)/.21)**2)
        return np.stack(np.broadcast_arrays(x,y,z),-1)
    a=np.arange(24)*(2*np.pi/24)
    z=z0+(z1-z0)*(.5-.49995*np.cos(np.linspace(0,np.pi,29)[:,None]))
    xyz=point(z,np.sin(a),np.cos(a))
    pink=np.clip((z-z0)/(z1-z0),0,1)**2
    col=np.ones_like(xyz)+pink[...,None]*np.array([.018,-.063,-.039])
    pad=_close('Toe_'+tag,xyz,'skin',bone,col)
    # Rounded glazed nail plates sit directly on the curved distal skin.
    theta=np.arange(24)*np.pi/12
    b=np.linspace(-1.51,1.51,15)[:,None]
    def soft(v):return np.sign(v)*abs(v)**.66
    ux=.56*soft(np.cos(b)*np.sin(theta))
    nz=z1-r*(.70-.58*soft(np.sin(b)))
    plate=point(nz,ux,np.sqrt(1-ux*ux))
    plate[...,1]-=.21+.84*np.cos(b)*np.cos(theta)
    nail=_close('Pedicure_'+tag,plate,'polish',bone)
    return [pad,nail]

def build(ctx):
    out=[]
    for s in ('L','R'):
        a=np.arange(64)*np.pi/32
        skin=_skin(s,_PROFILES[s][:,None,:],np.sin(a),np.cos(a))
        out.append(_close('Foot_'+s,skin,'skin','foot_'+s))
        for i in range(5):
            out.extend(_toe(s,i))
    return out
