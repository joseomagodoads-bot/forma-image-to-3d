"""Gold hoop drops and interlocking bracelets in portrait coordinates.
The post depths, slight swing of the hoops and hidden chain links are inferred.
"""
import numpy as np
from arms import path
from loom import sweep, oval, union, unit, part

MATS = {}


def _hoop(side):
    left = side == 'L'
    lobe = np.array([420,273,40] if left else [587,205,56],float)
    stud = np.array([426,274,89] if left else [584,208,62],float)
    span = np.array([9.0,0,5.6] if left else [7.9,0,-5.8])
    drop = np.array([4.5,17,4.6] if left else [-3.6,17.6,2.3])
    # Narrow gap on the far side of the ear wire, wider polished lower arc.
    theta = np.linspace(-.09,2*np.pi-.48,83)[:,None]
    pts = stud + span*np.sin(theta) + drop*(1.-np.cos(theta))
    width = .89+.29*(1-np.cos(theta[:,0]))
    tip = pts[-1]
    return union('Hoop_'+side,[
        sweep('post',[lobe,stud],.82,'gold',sides=10),
        oval('stud',stud,[2.12,2.35,1.95],'gold',nu=18,nv=12),
        sweep('wire',pts,width,'gold',sides=14),
        oval('end',tip,[1.04]*3,'gold',nu=12,nv=8)])


def _bracelet(side):
    left = side == 'L'
    guide = path(side,'lower')
    k = -8
    center, (rx,rz) = guide[k,:3],guide[k,3:]
    axis = unit(guide[k+1,:3]-guide[k-1,:3])
    u = unit(np.cross(axis,[0.,0.,1.]))
    if not left: u = -u
    v = unit(np.cross(u,axis))
    if v[2]<0: v = -v
    u *= rx+2.5
    v = v*(rz+2.5) + axis*(4.1 if left else 5.0)
    count = 22 if left else 28
    n,m = 24,10
    # Weld both periodic seams. Each link has an independent oval bore.
    i,j = np.indices((n,m))
    a,b = i*m+j,i*m+(j+1)%m
    f = np.stack([a,b,(a+m)%(n*m),b,(b+m)%(n*m),(a+m)%(n*m)],-1).reshape(-1,3)
    alpha = np.arange(n)[:,None,None]*2*np.pi/n
    beta = np.arange(m)[None,:,None]*2*np.pi/m
    links = []
    for h in range(count):
        t = h*2*np.pi/count
        normal = u*np.cos(t)+v*np.sin(t)
        tangent = v*np.cos(t)-u*np.sin(t)
        length = np.linalg.norm(tangent)*np.pi/count+1.14
        x = unit(tangent)
        z = unit(np.cross(x,axis))
        y = (np.cross(z,x)+(-1)**h*z)*np.sqrt(.5)
        outer = unit(np.cos(alpha)*x/length+np.sin(alpha)*y/2.07)
        ring = center+normal+length*np.cos(alpha)*x+2.07*np.sin(alpha)*y
        verts = ring+.86*(np.cos(beta)*outer+np.sin(beta)*np.cross(y,x))
        links.append(part('link',verts,f,'gold','forearm_'+side))
    return union('Bracelet_'+side,links)


def build(ctx):
    return [func(side) for side in ('L','R') for func in (_hoop,_bracelet)]
