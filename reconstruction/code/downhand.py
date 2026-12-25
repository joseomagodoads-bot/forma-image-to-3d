"""Hanging right hand, at screen left. The wrist and five fingertip positions
follow the visible silhouette. Knuckle depth, finger spacing behind the thumb,
the cupped palm and the distal nail curvature are inferred from that view.
"""
import numpy as np
from arms import path
from loom import grid, part, smooth, unit

MATS = {}
_BONE = 'hand_L'


def _closed(name, xyz, mat='skin', tint=None):
    rings,n = xyz.shape[:2]
    p = grid('Relaxed_'+name,xyz,mat,_BONE,colors=tint,wrap=True)
    i = np.arange(n)
    j = (i+1)%n
    k = n*rings
    f = np.vstack([p['faces'], np.column_stack([i,np.full(n,k),j]),
                   np.column_stack([k-n+i,k-n+j,np.full(n,k+1)])])
    c = None if tint is None else np.vstack([p['colors'],tint[[0,-1]].mean(1)])
    return part(p['name'], np.vstack([p['vertices'],xyz[[0,-1]].mean(1)]),
                f,mat,_BONE,np.vstack([p['uv'],[.5,0],[.5,1]]),c)


def _palm():
    guide = path('L','lower')
    wrist = guide[-7,:3]
    end = guide[-1,:3]
    tangent = unit(end-wrist)
    u = unit(np.cross(tangent,[0.,0.,1.]))
    v = np.cross(tangent,u)*guide[-1,4]
    u *= guide[-1,3]
    # Two oblique radii. Rotate the knuckle arc toward the spectator.
    rows = [
        [*(2*wrist-end),*(.955*u),*(.95*v)],
        [*wrist,*u,*v],
        [*end,*(1.01*u),*(1.01*v)],
        [264,859,54, 16.8,3.6,0, 1,1,-18.3],
        [264,875,56, 19,2,-1, 5.4,-1,-23.8],
        [263,889,55, 19,1,-1, 10,-2,-27.6],
        [261,901,54, 17.8,0,-1, 14,-3,-30],
        [259,909,54, 16,0,0, 16,-4,-30],
        [259,916,54, 14,0,0, 15,-5,-28],
        [259,921,54, 10,0,0, 12,-5,-21],
        [259,923,54, 5,0,0, 6,-3,-11]]
    q = smooth(rows,7)
    theta = 2*np.pi*np.arange(56)/56
    c,s = np.cos(theta),np.sin(theta)
    a = np.arange(len(q))[:,None]/7
    # Metacarpal arch and a shallow transverse crease across the inside.
    cup = np.exp(-((a-6.6)/1.25)**2)*np.maximum(c,0)**3
    pad = np.exp(-((a-5.25)/1.56)**2-((s+.52)/.45)**2)*np.maximum(c,0)
    fold = np.exp(-((a-7.1-.35*s)/.135)**2)*np.maximum(c,0)**2
    u = c-.16*cup+.25*pad-.045*fold
    xyz = q[:,None,:3]+u[...,None]*q[:,None,3:6]+s[:,None]*q[:,None,6:9]
    tint = 1.-fold[...,None]*[.1,.16,.13]-cup[...,None]*[.06,.095,.08]
    return _closed('palm',xyz,tint=tint)


# Centerline and radius. The flexion is progressively greater towards
# the little finger. The opposed thumb sits across the index finger.
_DIGITS = {
 'index': [(249,898,71,6.4),(245,913,75,8.5),(247,930,76,7.7),
           (250,951,75,7.25),(260,965,74,6.3),(274.3,980.5,74,5.15)],
 'middle':[(256,898,61,8.1),(254,913,61,8.75),(259,932,60,7.8),
           (264,951,59,7.4),(277,963,59,6.45),(291.2,974,59,5.4)],
 'ring':  [(265,896,46,7.4),(264,911,46,8),(267,929,45,7.15),
           (275,947,44,6.85),(285,956,44,6.),(297,962,45,4.9)],
 'little':[(271,894,33,5.9),(272,907,32,7.15),(274,922,32,6.55),
           (279,937,32,6.1),(284,945,33,5.4),(295,949,34,4.35)],
 'thumb': [(266,862,56,8),(267,877,62,14.65),(270,891,72,14.55),
           (268,909,81,9.7),(268,929,85,8.5),(268,950,87,6.6)]
}


def _digit(name, controls):
    thumb = name=='thumb'
    q = smooth(controls,9)
    tip = q[-1,:3]
    r = q[-1,3]
    direction = unit(tip-q[-10,:3])
    cap = np.arange(1,9)[:,None]*np.pi/18
    q = np.vstack([q,np.column_stack([tip+1.18*r*np.sin(cap)*direction,r*np.cos(cap)])])
    t = unit(np.gradient(q[:,:3],axis=0))
    normal = unit(np.cross([0.,0.,1.],t))
    if thumb:
        normal = unit(np.cross(t,normal)+.10*normal)
    else:
        normal = unit(normal-.08*np.cross(t,normal))
    across = np.cross(normal,t)
    a = np.arange(len(q))[:,None]/9
    theta = np.arange(32)*2*np.pi/32
    c,s = np.cos(theta),np.sin(theta)
    fold = (np.exp(-((a-3)/.11)**2)+np.exp(-((a-4)/.105)**2))*np.maximum(-s,0)**2
    u = c[:,None]*across[:,None,:]
    v = (s+.042*fold)[...,None]*normal[:,None,:]
    xyz = q[:,None,:3]+q[:,None,3:4]*(u+.968*v)
    # Slight pressure along the hyponychium joins the taper to the nail.
    cant = (.32*r*np.sin(cap)**2)[:,None,:]
    xyz[-len(cap):] += cant*normal[45]
    flush = np.exp(-((a-3)/.48)**2)+np.exp(-((a-5)/.96)**2)
    occlusion = {'index':0.,'middle':.14,'ring':.18,'little':.22,'thumb':.022}[name]
    tint = (1.-flush[...,None]*[.013,.077,.069]-fold[...,None]*[.08,.14,.13])*(1-occlusion)
    skin = _closed(name,xyz,tint=tint)
    # A domed enamel plate whose free edge tapers to an almond tip.
    p = smooth([[-1.38,.25,.9,.095],[-1.22,.57,.926,.15],[-.85,.72,.936,.169],
                [-.15,.71,.9,.163],[.46,.62,.923,.172],[.99,.45,.81,.16],
                [1.32,.27,.60,.115],[1.42,.08,.515,.085]],4)
    l,w,h,d = p.T[:,:,None]
    x = w*c
    y = l+0.*c
    z = h+d*s-.32*x*x
    basis = np.array([across[45],direction,normal[45]])
    plate = tip+r*np.stack([x,y,z],-1)@basis
    return skin,_closed(name+'_nail',plate,'polish')


def build(ctx):
    parts = [_palm()]
    for name,controls in _DIGITS.items():
        parts.extend(_digit(name,controls))
    return parts
