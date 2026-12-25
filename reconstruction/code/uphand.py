"""Raised hand. Phalanx depth and the hidden side of the palm are inferred.
The thumb and index are furthest from the lens. The two longer fingers
nest beside the lock above the ear, the little finger rests against it.
"""
import numpy as np
from loom import unit, smooth, grid, part, oval
from arms import path

MATS = {}
BONE = 'hand_R'

def shell(name, xyz, color):
    rows, sides = xyz.shape[:2]
    p = grid(name, xyz, 'skin', BONE, colors=color, wrap=True)
    i = np.arange(sides)
    j = (i+1) % sides
    end = rows*sides
    f = np.vstack([p['faces'], np.column_stack([i,np.full(sides,end),j]),
                   np.column_stack([end-sides+i,end-sides+j,np.full(sides,end+1)])])
    return part(name,np.vstack([p['vertices'],xyz[[0,-1]].mean(1)]),f,'skin',BONE,
                np.vstack([p['uv'],[.5,0],[.5,1]]),
                np.vstack([p['colors'],color[[0,-1]].mean(1)]))

def palm():
    guide = path('R','lower')
    w = guide[-7,:3]
    d = w-guide[-1,:3]
    # The last forearm rings are oblique. Continue both diameters across
    # the wrist before turning the palm inward to the temple.
    a = unit(np.array([.921,-.371,-.191]))*guide[-1,3]
    b = np.array([3.52,-2.54,18.56])
    rings = [
        [*(w+d),*(.945*a),*(.95*b)],
        [*w,*a,*b],
        [*(w-d),*(1.009*a),*(1.008*b)],
        [647,312,109, 20,-8,-2, 2,-2,19],
        [641,298,106, 21,-8,3, -1,-2,19],
        [633,286,102, 24,-6,10, -5,-2,18],
        [629,275,100, 24,-4,18, -9,-2,16],
        [628,262,98, 21,-2,24, -12,-1,13],
        [630,248,96, 17,0,27, -13,0,10],
        [632,237,94, 15,1,27, -12,0,9],
        [633,230,93, 14,1,26, -11,0,8],
        [633,225,93, 12,1,23, -9,0,6],
        [633,222,93, 7,1,14, -4,0,3]]
    q = smooth(rings,6)
    th = 2*np.pi*np.arange(52)/52
    u,v = np.cos(th)[None,:], np.sin(th)[None,:]
    t = np.arange(len(q))[:,None]/6
    # The thenar and hypothenar pads frame the shallow cup of the palm.
    pad = np.exp(-((t-6.5)/1.9)**2)
    cup = np.exp(-((t-8.)/1.6)**2)
    crease = np.exp(-((t-8.3+.45*u)/.14)**2)*np.maximum(0,v)**3
    depth = v + np.maximum(v,0)**2*(pad*(.36*np.exp(-((u+.54)/.4)**2)+
             .28*np.exp(-((u-.55)/.42)**2))-.18*cup*np.exp(-(u/.42)**2))-.04*crease
    xyz = (q[:,None,:3]+u[...,None]*q[:,None,3:6]+depth[...,None]*q[:,None,6:9])
    shade = np.clip(t/5,0,1)*np.maximum(-u,0)**2
    color = 1.-shade[...,None]*[.07,.12,.11]-crease[...,None]*[.1,.16,.14]
    return shell('Raised_palm',xyz,color)

# Each profile specifies heel, proximal joint, middle bend, distal bend, pad.
PROFILES = {
'Index': [(620,243,74,8.6),(620,228,72,8.2),(615,216,69,7.3),
          (611,209,67,7.6),(604,204,65,6.4),(597,201,63,5.5)],
'Middle':[(628,242,88,8.9),(627,224,86,8.1),(622,208,82,7.4),
          (617,199,81,7.6),(607,194,79,6.35),(596,191,77,5.45)],
'Ring':  [(635,241,101,8.8),(637,224,100,8.1),(632,203,97,7.25),
          (626,193,95,7.3),(615,187,94,6.05),(604,185,92,5.1)],
'Little':[(642,244,113,7.9),(644,228,113,7.3),(643,210,111,6.4),
          (638,198,109,6.5),(631,191,108,5.4),(621,188,106,4.7)],
'Thumb': [(625,278,94,12.9),(613,272,86,13.4),(605,261,82,10.1),
          (601,248,80,8.8),(599,237,78,7.3),(596,227,76,5.7)]}

def digit(name, curve):
    p = np.array(curve,float)
    tip = p[-1,:3]
    tangent = unit(tip-p[-2,:3])
    r = p[-1,3]
    q = smooth(p, 7)
    arc = np.arange(1,8)*np.pi/16
    q = np.vstack([q,np.column_stack([tip+r*np.sin(arc)[:,None]*tangent,r*np.cos(arc)])])
    th = np.arange(28)*2*np.pi/28
    t = unit(np.gradient(q[:,:3],axis=0))
    # Local dorsal direction pivots at each joint. The thumb is opposed.
    normal = unit(np.cross([.35,0,1.],t))
    if name=='Thumb':
        normal = unit(-normal-.65*np.cross(t,normal))
    width = np.cross(normal,t)
    c,s = np.cos(th),np.sin(th)
    age = np.arange(len(q))[:,None]/7.
    fold = (np.exp(-((age-3.)/.09)**2)+np.exp(-((age-4.)/.085)**2))*np.maximum(-s,0.)**2
    xyz = q[:,None,:3]+q[:,None,3:4]*(c[:,None]*width[:,None,:]+
          .93*(s+.04*fold)[...,None]*normal[:,None,:])
    warmth = np.exp(-((age-3)/.41)**2)+.88*np.exp(-((age-5)/.9)**2)
    color = 1.-warmth[...,None]*[.008,.078,.072]-fold[...,None]*[.14,.2,.18]
    shade = {'Index':.72,'Middle':.81,'Ring':.945,'Little':1.,'Thumb':.89}[name]
    skin = shell('Raised_'+name,xyz,color*shade)
    nail = oval('Raised_'+name+'_nail',(0.,0.,0.),(.715*r,1.25*r,.29*r),
                'polish',BONE,nu=24,nv=14)
    n = normal[35]
    u = width[35]
    # A tapered convex shell seats itself on the back of the fingertip.
    x,y,z = nail['vertices'].T.copy()
    x *= 1.-.16*y/r
    z += .82*r-.20*x*x/r-.075*y
    nail['vertices'][:] = tip-.35*r*tangent + np.column_stack([x,y,z])@np.array([-u,tangent,n])
    nail.pop('normals',None)
    return skin,nail

def build(ctx):
    parts = [palm()]
    for name,curve in PROFILES.items():
        parts.extend(digit(name,curve))
    return parts
