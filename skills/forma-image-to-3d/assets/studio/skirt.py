"""Bias-cut satin skirt. The slit edges run from the left thigh to the hem."""
import numpy as np
from loom import grid, sweep, union

# Horizontal sections in mm. The last two coordinates are the x positions
# of the slit edges. Above the opening the seam disappears into the hip.
#         y    cx    cz   rx   rz    left    right
_CUT = np.array([
    [  25,  29, -74, 311, 279, -217,   -29],
    [  86,  21, -47, 266, 246, -190,   -32],
    [ 192,  11, -16, 218, 208, -161,   -24],
    [ 330,   7,   7, 182, 168, -138,   -18],
    [ 472,   8,  24, 162, 138, -114,   -34],
    [ 555,  11,  25, 159, 130, -101,   -47],
    [ 620,  15,  20, 159, 127,  -82,   -59],
    [ 660,  17,  17, 160, 126,  -66,   -66],
    [ 740,  20,  11, 165, 125,  -61,   -61],
    [ 835,  24,   2, 172, 127,  -55,   -55],
    [ 913,  25,  -5, 173, 123,  -51,   -51],
    [ 960,  23,  -5, 165, 114,  -49,   -49],
    [1024,  18,  -1, 137,  96,  -43,   -43],
    [1064,  16,   0, 122,  87,  -38,   -38],
    [1085,  14,   0, 120,  86,  0,  0]
], dtype=float)
_CUT[-1,-2:] = 14-120*np.sin(.45)
_H, _P = _CUT[:,0], _CUT[:,1:]
_D = np.gradient(_P, _H, axis=0)
_D[7,-2:] = _D[7,-2:].mean()

def _section(h):
    i = np.clip(np.searchsorted(_H,h)-1,0,len(_H)-2)
    d = _H[i+1]-_H[i]
    t = (h-_H[i])/d
    a,b,d = (q[...,None] for q in (1-t,t,d))
    return np.moveaxis(_P[i]*a*a*(1+2*b)+_P[i+1]*b*b*(1+2*a)
                       +a*b*d*(a*_D[i]-b*_D[i+1]),-1,0)

def _ease(s):
    s = np.clip(s,0,1)
    return s*s*(3-2*s)

def _cut(theta,y):
    t,y = np.broadcast_arrays(np.asarray(theta,dtype=float),np.asarray(y,dtype=float))
    h = np.clip(y*1000,25,1085)
    cx,cz,rx,rz,left,right = _section(h)
    # Open the skirt by varying the two boundary angles independently.
    u = (t+.45)/(2*np.pi)
    a = (1-u)*np.arcsin((right-cx)/rx)+u*(2*np.pi+np.arcsin((left-cx)/rx))
    s,c = np.sin(a),np.cos(a)
    front = np.maximum(c,0)
    fall = (1085-h)/1060
    # Folds fan out from the right hip. A secondary, narrower wave folds
    # over each primary ridge. Ease the cut smooth where the shoe emerges.
    winding = a+.19*np.sin(a+.7)*fall+.074*np.sin(3*a+2.4*fall)
    phase = 10*winding-.48*np.sin(5*fall+a)+.52*np.sin(5*a-2*fall)
    ripple = np.cos(phase)-.23*np.cos(2*phase+.8)+.35*np.sin(6*a+3*fall)
    depth = _ease((940-h)/360)*(4+28*fall**3.2)*(1-.22*front)
    depth *= 1+.21*np.sin(3*a-1.9*fall)
    edge = (1-_ease(np.minimum(u,1-u)*38))*_ease((660-h)/130)
    folds = depth*ripple*(1-edge)
    # Bias wrinkles pull diagonally away from the waist, under the hand.
    bias = h-980+67*s+17*s*s
    gathers = 0.
    for shift,width,amp in [(41,13,2.3), (0,21,3.5), (-64,28,3.1)]:
        d = (bias-shift)/(width*(1.3+.55*s))
        gathers += amp*(np.exp(-d*d)-.62*np.exp(-2*(d+.94)**2))
    r = folds+front**2*gathers*_ease((1085-h)/50)
    x = cx+(rx+r)*s
    # Room for the bent forward knee without inflating the back panel.
    lead = 21*np.exp(-((h-609)/183)**2-((s+.54)/.44)**2)
    z = cz+(rz+r)*c+lead*front*_ease((1085-h)/120)-edge*6
    xyz = np.stack([.001*x,y,.001*z],axis=-1)
    shade = np.clip(.55*ripple, -1.,0.)*_ease((950-h)/440)
    return xyz,shade

def shell(theta,y):
    """Surface in metres. Angles from -.45 to 2π-.45 start and end at the slit."""
    return _cut(theta,y)[0]

def build(ctx):
    t = np.linspace(-.45,2*np.pi-.45,225)
    y = np.r_[np.linspace(.025,.66,68),np.linspace(.66,1.085,69)[1:]]
    # A little extra length at the train. The scallop follows the folds.
    hem = .006*np.cos(t+.3)+.003*np.cos(9*t+.6)+.0015*np.sin(14*t)
    v,shade = _cut(t,y[:,None])
    v[...,1] += hem*_ease((.143-y[:,None])/.118)
    colors = 1+shade[...,None]*np.array([.28,.30,.22])
    satin = grid('Draped_satin',v,'dress','pelvis',colors=colors)
    # Weld the coincident upper seam for a continuous specular highlight.
    end = np.arange(68,len(y)+1)*len(t)-1
    ix = np.arange(v.shape[0]*v.shape[1])
    ix[end] -= len(t)-1
    satin['faces'] = ix[satin['faces']].astype('i')
    # The hem and both slit edges carry a small hand-rolled binding.
    edge = [sweep('Hem',v[0],.00165,'dress_light','pelvis',sides=8)]
    for j in (0,-1):
        width = .0015*np.maximum(.08,_ease((.66-y[:68])/.03))
        edge.append(sweep('Selvedge',v[:68,j],width,'dress_light','pelvis',sides=8))
    return [satin,union('Rolled_hem',edge)]
