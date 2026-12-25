"""Pinnae with sculpted folds. Local dimensions in mm."""
import numpy as np
from loom import oval, sweep, union, part

MATS = {}


def _pinna(s, side):
    # A single closed shell carries the helix, bifurcating antihelix and tragus.
    mesh = oval('Auricle_'+side, [0,0,0], [1,1,1], 'skin', nu=52, nv=44)
    u, v, w = mesh['vertices'].astype(float).T
    y = v*41
    x = (21 + 3.2*np.tanh((v+.18)*3))*u
    r = np.hypot(u,v)
    def spot(a,b,c,d):
        return np.exp(-((x-a)/c)**2-((y-b)/d)**2)
    rim = np.exp(-((r-.864)/.115)**2)*(.5+.5*np.tanh((y+21)/7))
    groove = np.exp(-((r-.668)/.105)**2)*(.5+.5*np.tanh((y+14)/6))
    bowl = spot(.4,-5,8.6,11.6) + .48*spot(-3,16,9,10)
    hollow = spot(-3,-8,4.3,7.2)
    fold = spot(10-.031*(y+3)**2,-3,3.65,13) + .72*spot(6+.24*(y-9),13,3.5,12)
    fork = spot(-1,9-.44*x,8,3.3)
    tragus = spot(-8,-6,3.6,6.7) + .78*spot(2,-17,4,4.9)
    front = np.clip(w*4,0,1)
    z = (9.6+6.3*np.exp(-((y+33)/11)**2))*w
    z += front*(5.0*rim-1.5*groove-5.1*bowl-1.8*hollow+3*fold+2.5*fork+4*tragus)
    # Tilt the upper cartilage back and turn the concha outwards.
    lobe = np.exp(-((y+33)/12)**2)
    X = 124 + .066*y + .857*x + .515*z + 2.2*lobe
    Z = 7 - .333*y - .515*x + .857*z + 1.4*lobe
    mesh['vertices'] = (np.c_[s*X,1624+y,Z]*.001).astype('f')
    if s < 0:
        mesh['faces'] = mesh['faces'][:,::-1].copy()
    mesh.pop('normals')
    shadow = (bowl+.54*hollow+.52*groove)*front
    rose = .25+.42*np.exp(-((y+31)/11)**2)+.16*rim
    mesh['colors'] = np.exp(-shadow[:,None]*[.32,.68,.58]-rose[:,None]*[.04,.25,.19]).astype('f')
    return mesh


def build(ctx):
    pieces = []
    for s,side in [(-1,'L'),(1,'R')]:
        pieces.append(_pinna(s,side))
    return pieces
