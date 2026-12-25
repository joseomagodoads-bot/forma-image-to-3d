"""A fine cable chain and a bead-set lozenge. Local dimensions in mm."""
import numpy as np
from code_mesh import unit
from loom import part, smooth, oval, sweep, union
from torso import skinpos, profile

MATS = {'amethyst_pendant': ('#ffffff', .16, .15)}

def _cable():
    # Specify the front by width. Turn over the shoulder in angular coordinates.
    x,h = smooth([[0,1327],[13,1341],[28,1362],[40,1384],[49,1409],
                  [54,1430],[55,1444],[54,1454],[52,1461]],32).T
    a = np.arcsin(x/(1000*profile(h*.001)[2]))
    back = smooth([[a[-1],1461],[1.155,1463],[1.32,1465],[1.58,1467],[2.1,1469],
                   [2.62,1467],[np.pi,1466]],32)[1:]
    t,y = np.vstack([np.c_[a,h],back]).T
    t,y = np.r_[t,-t[-2::-1]], .001*np.r_[y,y[-2::-1]]
    n = unit(np.cross(skinpos(t+.001,y)-skinpos(t-.001,y),
                      skinpos(t,y+.0001)-skinpos(t,y-.0001)))
    path = 1000*skinpos(t,y)+1.46*n
    arc = np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
    count = int(round(arc[-1]/5.44))*2
    dist = (np.arange(1,count-1)+.5)*arc[-1]/count  # bail closes the front
    def sample(values,d=0):
        return np.stack([np.interp(dist+d,arc,v) for v in values.T],axis=-1)
    along = unit(sample(path,1)-sample(path,-1))
    transverse = unit(np.cross(sample(n),along))
    across = unit(transverse+np.cross(along,transverse)*(-1.)**np.arange(len(dist))[:,None])
    # Each link is a closed elliptic torus, rotated 90 degrees from its neighbours.
    u,v = 2*np.pi*np.arange(14)[:,None]/14, 2*np.pi*np.arange(7)[:,None]/7
    A,B = along[:,None,:],across[:,None,:]
    loop = sample(path)[:,None,:]+2.03*A*np.cos(u)+1.26*B*np.sin(u)
    radial = unit(1.26*A*np.cos(u)+2.03*B*np.sin(u))
    wire = radial[:,:,None,:]*np.cos(v)+np.cross(A,B)[:,:,None,:]*np.sin(v)
    vertices = loop[:,:,None,:]+.43*wire
    i = np.arange(vertices.size//3).reshape(vertices.shape[:-1])
    j,k = np.roll(i,-1,1),np.roll(i,-1,2)
    f = np.stack([i,j,k,k,j,np.roll(k,-1,1)],-1)
    return part('Cable',.001*vertices,f,'silver','chest',normals=wire)

def build(ctx):
    metal = [_cable()]
    def world(p):
        x,y,z = np.asarray(p).T
        return .001*np.stack([x,1310+y,106+z-.11*y],axis=-1)
    def bead(p,r):
        metal.append(oval('Bead',world(p),.001*np.array(r),'silver','chest',nu=10,nv=6))
    corners = np.array([[7,0,0],[0,11.8,0],[-7,0,0],[0,-11.8,0]])
    for a,b in zip(corners,np.roll(corners,-1,axis=0)):
        metal.append(sweep('Rail',world([a,b]),.00069,'silver','chest',sides=8))
        for q in np.linspace(a,b,6,endpoint=False):
            bead(q+[0,0,.49],[.94,.94,.94] if np.array_equal(q,a) else [.73,.73,.73])
    bead([0,17,-.8],[3.1,3.15,1.9])
    bead([0,13.6,-.4],[1.2,2.3,1.2])
    bead([0,17,.84],[1.77,1.8,.93])
    # Staggered facets catch highlights separately across the crown and table.
    rim = np.stack([corners,.54*(corners+np.roll(corners,-1,axis=0))],1).reshape(-1,3)
    table = .29*(rim+np.roll(rim,-1,axis=0))+[0,0,2.43]
    points = world(np.vstack([rim,table,[0,0,3.2],[0,0,-1.65]]))
    i = np.arange(8)
    j = (i+1)%8
    faces = np.vstack([np.c_[i,j,i+8],np.c_[i+8,j,j+8],np.c_[i+8,j+8,i*0+16],np.c_[j,i,i*0+17]])
    shades = np.array([[.095,.035,.215],[.44,.22,.78],[.23,.09,.48],[.83,.56,1],
                       [.25,.11,.65],[.055,.018,.16],[.53,.26,.94],[.16,.052,.34],[.88,.72,1]])
    colors = shades[(np.arange(len(faces))*5+faces[:,0]//3)%len(shades)]
    stone = part('Lozenge',points[faces],np.arange(faces.size),'amethyst_pendant','chest',
                 colors=np.repeat(colors,3,axis=0))
    return [union('Necklace',metal),stone]
