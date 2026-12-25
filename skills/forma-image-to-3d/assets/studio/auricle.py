"""Pinnae with sculpted folds and twin silver drops. Local dimensions in mm."""
import numpy as np
from loom import oval, sweep, union, part

MATS = {'amethyst_drop': ('#ffffff', .15, .14)}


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


def _crystal(origin, name):
    # Offset courses of kite facets. Split the corners to keep each reflection crisp.
    p = oval(name,[0,0,0],[1,1,1],'amethyst_drop',nu=10,nv=5)
    rings = []
    for y,width,spin in [(-10.5,4.55,.5),(-3.4,7.85,1),(4.4,5.95,1.5),(10.8,3.05,2)]:
        a = (np.arange(10)+spin)*np.pi/5
        rings.append(np.c_[width*np.sin(a),np.full(10,y),.76*width*np.cos(a)])
    v = np.vstack([*rings,[0,-17,0],[0,17,0]])
    f = p['faces']
    palette = np.array([[.095,.035,.215],[.44,.22,.78],[.23,.09,.48],[.83,.56,1],
                        [.25,.11,.65],[.055,.018,.16],[.53,.26,.94],[.16,.052,.34],
                        [.72,.42,.95],[.3,.15,.52],[.115,.054,.35],[.88,.72,1]])
    colors = palette[(np.arange(len(f))*7+f[:,0]//3)%len(palette)]
    corners = v[f]
    colors *= np.clip(.93-.014*corners[:,:,1].mean(axis=1),.65,1)[:,None]
    return part(name, (corners+origin)*.001, np.arange(f.size).reshape(-1,3),
                'amethyst_drop', colors=np.repeat(colors,3,axis=0))


def _jewels(s, side):
    name = 'Drop_'+side+'_'
    x = 132*s
    metal, pearls = [], []
    def bead(y,z,r,target=metal,dx=0):
        mat = 'silver' if target is metal else 'pearl'
        target.append(oval('bead',np.array([x+dx,y,z])*.001,np.asarray(r)*.001,mat,nu=10,nv=7))
    def wire(path,r):
        metal.append(sweep('wire',(np.array(path)+[x,0,0])*.001,r*.001,'silver',sides=7))
    def leaf(y,z,dx,dy,width):
        # Taper a navette-shaped petal at both ends, then lean it into the stem.
        p = oval('petal',[0,0,0],[1,1,1],'silver',nu=8,nv=6)
        u,v,w = p['vertices'].T
        t = (v+1)/2
        r = width*(1-.56*v*v)
        q = u*r/np.hypot(dx,dy)
        p['vertices'] = np.c_[x+dx*t+dy*q,y+dy*t-dx*q,z+.85*r*w+.6*t]*.001
        p.pop('normals')
        metal.append(p)

    wire([[0,1591,19],[0,1591,28.5]],.85)
    wire([[0,1591,28],[0,1584,31],[0,1574,35.5],[0,1554,40.5],[0,1549,41]],.64)
    for a in np.arange(8)*np.pi/4:
        leaf(1591,28,6*np.sin(a),7.65*np.cos(a),1.42)
    bead(1591,29.7,[2.35,2.65,1.75],pearls)
    for index,(y,z) in enumerate([(1579,33.2),(1569,36.8),(1559,39.3)]):
        for sign in [-1,1]:
            leaf(y,z,sign*(4.55 if index!=1 else 3.9),3.5,1.15)
        bead(y,z+.63,[1.5,1.78,1.35],pearls)
        bead(y-4,z+1.1,[1.08,1.25,1.05])
    bead(1550.5,41,[1.38,1.95,1.32])
    for sign in [-1,1]:
        wire([[sign*d,1533+y,41] for d,y in [(0,17),(3.05,10.8),(5.95,4.4),
                                              (7.67,-3.4),(4.55,-10.5),(0,-17)]],.35)
    return [union(name+'Botanical',metal),union(name+'Pearls',pearls),
            _crystal([x,1533,41],name+'Amethyst')]


def build(ctx):
    pieces = []
    for s,side in [(-1,'L'),(1,'R')]:
        pieces.append(_pinna(s,side))
        pieces.extend(_jewels(s,side))
    return pieces
