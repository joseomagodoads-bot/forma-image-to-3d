"""A continuous skin from the tilted neck to the pelvis, in reference pixels.

The exposed neck, collarbone notch and slanted band of abdomen are observed.
The back, depths and volume under the uniform are inferred from layout.joints.
Screen y already includes the foreshortening of the calibrated view.
"""
import numpy as np
from loom import grid, part

MATS = {}

# Screen y, centre x and z, transverse and sagittal radii. The two small end
# rings close inside the cranium and the shorts, away from the exposed skin.
_TABLE = np.array([
    [230,503,12,27,28],
    [246,509,10,36,38],
    [266,515, 7,37,41],
    [285,520, 6,36,40],
    [303,522, 5,36,40],
    [316,523, 4,39,42],
    [324,522, 3,45,45],
    [330,521, 3,53,48],
    [340,521, 2,68,53],
    [350,521, 0,85,57],
    [370,521, 0,116,66],
    [390,520, 0,127,74],
    [420,520, 0,125,83],
    [451,519, 0,123,89],
    [477,518, 0,121,89],
    [502,516, 0,115,84],
    [537,511, 0,101,78],
    [572,503, 0,91,71],
    [600,495, 0,86,69],
    [605,493, 0,87,69],
    [625,490, 0,94,72],
    [645,486, 0,105,76],
    [667,478, 0,117,82],
    [690,473, 0,127,87],
    [710,470, 0,135,91],
    [741,464, 0,144,95],
    [771,460, 0,147,97],
    [789,458, 0,143,96],
    [806,456, 0,131,88],
    [821,455, 0,102,70],
    [832,454, 0,65,47],
    [837,454, 0,30,24],
], dtype=float)
_Y = _TABLE[:,0]
_P = _TABLE[:,1:]
_D = np.diff(_P,axis=0)/np.diff(_Y)[:,None]
# Monotone Hermite interpolation keeps each lateral extremum on its landmark.
_A,_B = _D[:-1],_D[1:]
_M = np.vstack((_D[0], np.divide(2*_A*_B, _A+_B, out=np.zeros_like(_A),
                                   where=_A*_B>0), _D[-1]))


def section(y):
    """Return centre x, centre z, half width and half depth at screen y."""
    y = np.clip(np.asarray(y,dtype=float), _Y[0], _Y[-1])
    i = np.clip(np.searchsorted(_Y,y)-1, 0, len(_Y)-2)
    h = _Y[i+1]-_Y[i]
    t = ((y-_Y[i])/h)[...,None]
    s = 1.-t
    q = (_P[i]*s*s*(1.+2*t)+_P[i+1]*t*t*(1.+2*s)
         + h[...,None]*s*t*(s*_M[i]-t*_M[i+1]))
    return tuple(np.moveaxis(q,-1,0))


def _gauss(a):
    return np.exp(-a*a)


def _relief(dx,y,c):
    g = _gauss
    side = np.sqrt(dx*dx+5.)
    # The clavicles arch out of the central notch. Their slope accounts for
    # the raised right shoulder. The paired neck tendons turn under the jaw.
    clav = 361.-10.*(1.-g(side/22.))-.036*dx-.022*side
    ridge = 2.2*g((y-clav)/4.7)*g((side-28.)/41.)
    hollow = 2.8*g(dx/10.)*g((y-355.)/7.)
    tendon = 1.75*g((side-10.-.38*(350.-y))/6.)*g((y-327.)/31.)
    sternum = -1.65*g(dx/13.)*g((y-408.)/44.)
    rib = 13.*g((side-52.)/52.)*g((y-462.)/58.)
    abdomen = -1.45*g(dx/9.)*g((y-657.)/58.)-2.0*g((side-66.)/16.)*g((y-628.)/51.)
    back = (3.1*g(dx/12.)*g((y-484.)/132.)
            -3.5*g((side-55.)/32.)*g((y-411.)/51.))
    return (np.maximum(c,0.)**2*(ridge-hollow+tendon+sternum+rib+abdomen)
            + np.minimum(c,0.)**2*back)


def front(x,y):
    """Anterior depth at screen x,y, clamped to the contour at the sides."""
    x,y = np.broadcast_arrays(x,y)
    xc,zc,rx,rz = section(y)
    dx = np.clip(x-xc,-rx,rx)
    c = np.sqrt(np.maximum(0.,1.-(dx/rx)**2))
    return zc+rz*c+_relief(dx,y,c)


def build(ctx):
    # Higher ring density over the visible collar and midriff. UV seam at back.
    n = 120
    a = np.arange(n)*2*np.pi/n-np.pi
    y = np.unique(np.r_[_Y,230:300:3,300:380:1,380:635:5,635:734:2,734:837:5])[:,None]
    xc,zc,rx,rz = section(y)
    c = np.cos(a)
    dx = rx*np.sin(a)
    z = zc+rz*c+_relief(dx,y,c)
    xyz = np.stack((xc+dx,np.broadcast_to(y,dx.shape),z),axis=-1)
    # Warmer shade beneath the jaw and inside the jugular hollow.
    shade = (_gauss((y-281.)/48.)*(.55+.45*c)
             + .5*_gauss((y-355.)/8.)*_gauss(dx/13.)*np.maximum(c,0.))
    rgb = 1.-shade[...,None]*np.array([.076,.137,.151])
    shell = grid('Neck_clavicles_and_trunk',xyz,'skin','chest',colors=rgb,wrap=True)
    v = shell['vertices']
    end = len(v)
    j = np.arange(n)
    k = (j+1)%n
    f = np.vstack((shell['faces'],np.c_[j,j*0+end,k],
                   np.c_[end-n+j,end-n+k,j*0+end+1]))
    centers = [[503,226,12],[454,839,0]]
    uv = shell['uv']
    uv[:,1] = (v[:,1]-226.)/613.
    return [part(shell['name'],np.vstack((v,centers)),f,'skin','chest',
                 uv=np.vstack((uv,[.5,0.],[.5,1.])),
                 colors=np.vstack((shell['colors'],np.ones((2,3)))))]
