"""Bias-cut satin, fitted to the torso. Angles run from centre front toward +X."""
import numpy as np
from torso import skinpos, profile
from loom import grid, sweep, union

_H = 1.085
_A = .70
_B = np.pi-.68

def _ease(x):
    u = np.clip(x, 0., 1.)
    return u*u*(3-2*u)

def _angle(t):
    return (np.asarray(t)+np.pi)%(2*np.pi)-np.pi

def top(theta):
    """Continuous neckline, with the lifted shoulder on the right."""
    t = _angle(theta)
    a = abs(t)
    u = np.minimum(a/_A, 1.)
    peak = 1.335+.004*np.sign(t)
    front = 1.218+(peak-1.218)*u*(1.32-.32*u)
    side = peak+(1.264-peak)*_ease((a-_A)/.84)
    back = .031*_ease((a-1.54)/(_B-1.54))-.048*_ease((a-_B)/.68)
    return np.where(a<_A, front, side+back)

def _cross(t):
    # Continuation of the right upper edge across the left panel.
    q = np.minimum(t,0.)
    return np.where(t<0,1.218+.100*q+.064*(np.exp(2*q)-1),top(t))

def _gather(t, y):
    """Two fans of unequal pleats. Distances across each fold are in mm."""
    d = 1000*(_cross(t)-y)
    over = _ease(.5+d/11)
    side = np.where(t<0,-t,t)
    def pleats(a, depth, folds):
        spread = 1+.36*np.maximum(a,-1.)
        h = 0.
        for slope, fall, width, amp in folds:
            q = (depth-(.70-a)*(slope-fall*a))/(width*spread)
            h += amp*(np.exp(-q*q)-.51*np.exp(-((q+.97)*1.8)**2))
        return h
    right = pleats(t,d,[(35,9,11,2.2),(85,32,19,3.6),
                        (150,52,19,2.9),(216,42,23,2.1)])
    left = pleats(side,1000*(top(t)-y),[(53,30,13,2.2),
                       (129,65,17,3.3),(211,98,21,3.)])
    seam = 1.8*np.exp(-((d-4)/8)**2)-1.2*np.exp(-((d+5)/5)**2)
    fan = (over*right+(1-over)*left)*(1-_ease((side-.53)/.19))
    return fan+seam*(1-_ease((side-.55)/.34))

def fabric(theta,u):
    """World coordinates, u=0 at the elliptical waist and u=1 at the rim."""
    t,u = np.broadcast_arrays(_angle(theta),np.asarray(u,dtype=float))
    y = _H+u*(top(t)-_H)
    p = skinpos(t,y)
    a = abs(t)
    # Ease between the shoulder blades and around the two side seams.
    ease = 1.3*np.sin(11*t+6*u)*np.sin(np.pi*u)*_ease((a-.65)/.8)
    relief = _gather(t,y)
    r = .004+.001*_ease(u*5)*np.maximum(-1.2,1.1+ease+1.45*relief)
    p[...,0] += r*np.sin(t)
    p[...,2] += r*np.cos(t)
    return p

def _strap(sign, secondary):
    # Locate the shoulder turn exactly on the interpolated skin profile.
    apex = .127+.012*secondary
    lo,hi = 1.420,1.458
    for _ in range(28):
        mid = (lo+hi)*.5
        cx,_,rx,_ = profile(mid)
        if rx+sign*cx>apex: lo = mid
        else: hi = mid
    front = fabric(sign*_A,.976)
    back = fabric(sign*_B,.972)
    arc = np.linspace(-np.pi/2,np.pi/2,97)
    w = np.cos(arc)
    starts = np.where(arc[:,None]<0,front,back)
    y = starts[:,1]+(lo-starts[:,1])*w
    cx,_,rx,_ = profile(y)
    x = starts[:,0]+(sign*apex-starts[:,0])*w
    angle = np.arcsin(np.clip((x-cx)/rx,-1.,1.))
    p = skinpos(np.where(arc<0,angle,np.pi-angle),y)
    # Lift with the shoulder normal to keep the ribbon seated at the turn.
    p[:,1] += .0022*w**4
    p[:,2] += -.0027*np.tanh(5*arc)
    offset = np.where(arc<0,front[2]-p[0,2],back[2]-p[-1,2])
    p[:,2] += offset*(1-_ease(w/.44))
    return sweep('Ribbon',p,.00145 if secondary else .0035,'dress','chest',
                 sides=10,depth=.0011 if secondary else .00165,axis=[1,0,0])

def build(ctx):
    # Increase azimuth density in the folded front panels.
    a = np.linspace(-np.pi,np.pi,209)[:-1]
    t = a-.46*np.sin(a)
    u = np.linspace(0.,1.,93)[:,None]
    shell = fabric(t,u)
    satin = grid('Bias_satin',shell,'dress','chest',wrap=True)
    # Turn the top edge into the body. The curved binding continues under the
    # opposite panel at the crossover, running all the way to the waist.
    lining = grid('Folded_neckline',np.stack([shell[-1],skinpos(t,top(t))]),
                  'velvet','chest',wrap=True)
    b = np.linspace(-1.,0.,110)
    b = b[_cross(b)>_H]
    b = b[:-1]
    extension = fabric(b,(_cross(b)-_H)/(top(b)-_H))
    rim = np.vstack([extension,shell[-1,t>=0],shell[-1,t<0],fabric(0.,1.)])
    binding = sweep('Satin_binding',rim,.0019,'velvet','chest',sides=8)
    straps = union('Split_straps',[_strap(s,i) for s in (-1,1) for i in (0,1)])
    return [satin,lining,binding,straps]
