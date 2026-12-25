"""Cranial vault and face in head space. Internal profile coordinates are mm."""
import numpy as np

# Height, frontal half-width, anterior and posterior limits of the base section.
# The lower sections run forward under the jaw, terminating at the mental eminence.
_PROFILE = np.array([
    [1519,   0,    72,    72],
    [1522,  12,    82,    52],
    [1530,  26,    90,    22],
    [1540,  42,    94,    -7],
    [1552,  62,    96,   -36],
    [1566,  82,   100,   -65],
    [1584,  99,   102,   -89],
    [1605, 112,   104,  -105],
    [1625, 119,   103,  -115],
    [1646, 123,   103,  -121],
    [1668, 126,   108,  -125],
    [1695, 128,   114,  -127],
    [1720, 126,   115,  -125],
    [1754, 115,   106,  -114],
    [1785,  91,    84,   -92],
    [1810,  57,    51,   -59],
    [1824,   0,    -4,    -4]
], dtype=float)


def _spline():
    # Natural C2 splines of squared radii round off both poles without a cusp.
    h, w, f, b = _PROFILE.T
    p = np.column_stack((w*w, ((f-b)/2)**2, (f+b)/2))
    k = np.diff(h)
    m = np.diag(2*(k[1:]+k[:-1])) + np.diag(k[1:-1],1) + np.diag(k[1:-1],-1)
    d = 6*np.diff(np.diff(p,axis=0)/k[:,None],axis=0)
    dd = np.zeros_like(p)
    dd[1:-1] = np.linalg.solve(m,d)
    return h,p,dd


_H, _P, _DD = _spline()


def _ring(y):
    y = np.clip(y, _H[0], _H[-1])
    i = np.clip(np.searchsorted(_H,y)-1, 0, len(_H)-2)
    k = (_H[i+1]-_H[i])[...,None]
    b = (y-_H[i])[...,None]/k
    a = 1-b
    r = a*_P[i] + b*_P[i+1] + k*k/6*((a**3-a)*_DD[i]+(b**3-b)*_DD[i+1])
    return np.sqrt(r[...,0]), np.sqrt(r[...,1]), r[...,2]


def _z(x,y,c,d,mid):
    # A broad facial plane gently bends away at the temples.
    plane = .295*np.exp(-((y-1637)/85)**2)
    z = mid + d*(c + plane*(1-c*c)*((1+c)/2)**2)
    def g(u,v,w,h):
        return np.exp(-((x-u)/w)**2 - ((y-v)/h)**2)
    def pair(u,v,w,h):
        return g(u,v,w,h)+g(-u,v,w,h)
    cheek = 4.5*pair(61,1607,36,28) + 1.2*pair(43,1591,32,34)
    socket = -5.1*pair(52,1646,35,19) + 1.6*pair(49,1669,37,14)
    bridge = 7.55*g(0,1613,13.5,24) + 2.4*g(0,1636,17,24)
    tip = 7.25*g(0,1600.8,8.35,10.7) + 1.05*pair(8.9,1598,5.6,6.1)
    philtrum = -.6*g(0,1584,4,7) + .6*pair(5,1581,4,8)
    muzzle = 3.4*g(0,1567,29,15) - 1.1*g(0,1551,20,6) + 1.5*g(0,1537,22,10)
    # Window the relief to the anterior surface and stop it smoothly at each pole.
    mask = np.maximum(c,0)**2 * (2-np.maximum(c,0)**2)
    return z + mask*(1-np.exp(-(d/21)**4))*(cheek+socket+bridge+tip+philtrum+muzzle)


def front(x,y):
    """Anterior z in metres at x,y, accepting scalars or broadcastable arrays."""
    x,y = np.asarray(x,dtype=float)*1000, np.asarray(y,dtype=float)*1000
    w,d,mid = _ring(y)
    c = np.sqrt(np.maximum(0,1-(x/np.maximum(w,1.e-12))**2))
    return _z(x,y,c,d,mid)*.001


def build(ctx):
    from loom import part
    # Pack samples into the nose, lids and mouth, leaving a coarser occipital arc.
    count = 224
    t = np.arange(count)*(2*np.pi/count)-np.pi
    theta = t - .58*np.sin(t)
    levels = np.r_[1519+21*np.linspace(0,1,21)[1:-1]**1.7,
                   np.linspace(1540,1685,117)[:-1],
                   1685+139*np.sin(np.linspace(0,np.pi/2,49)[:-1])]
    y = levels[:,None]
    w,d,mid = _ring(y)
    x = w*np.sin(theta)
    z = _z(x,y,np.cos(theta),d,mid)
    shell = np.stack((x,np.broadcast_to(y,x.shape),z),axis=-1).reshape(-1,3)
    n = len(shell)
    vertices = np.vstack((shell,[0,1519,72],[0,1824,-4])) * .001
    # Shared seam, shared poles, all triangles wound outwards.
    ids = np.arange(n).reshape(-1,count)
    left,right = ids[:-1].ravel(), np.roll(ids[:-1],-1,axis=1).ravel()
    base,top = ids[0],ids[-1]
    faces = np.vstack((np.c_[left,right,left+count],np.c_[right,right+count,left+count],
                       np.c_[np.full(count,n),np.roll(base,-1),base],
                       np.c_[np.full(count,n+1),top,np.roll(top,-1)]))
    uv = (vertices[:,:2]-[-.13,1.519])/[.26,.305]
    return [part('visage',vertices,faces,'skin',uv=uv,colors=np.ones_like(vertices))]
