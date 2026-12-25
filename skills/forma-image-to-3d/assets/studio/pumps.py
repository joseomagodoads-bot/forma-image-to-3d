"""Closed satin court shoes. Loft the instep, counter, toe spring and outsole in mm."""
import numpy as np
from loom import grid, smooth, part, oval, union

MATS = {'shoe_satin': ('#181220', .29, .06),
        'shoe_welt': ('#48364e', .38, .22)}

# Half contours from the bridge to the Achilles tendon, sharing the same
# longitudinal parameter through the throat, forefoot and sole.
_INSTEP = [(0,74,57),(14,73,55),(23,72,51),(29,71,44),
           (31,74,33),(30,81,19),(29,87,6),(28,91,-8),
           (23,95,-22),(13,99,-31),(0,101,-35)]
_RIM = [(0,43,122),(14,43,115),(27,42,98),(32,46,77),
        (32,56,53),(31,68,30),(30,77,12),(30,84,-5),
        (24,91,-22),(14,96,-33),(0,98,-37)]
_VAMP = [(0,35,161),(21,34,154),(36,31,132),(41,29,103),
         (37,37,74),(33,52,49),(32,66,23),(34,76,0),
         (30,82,-23),(18,85,-38),(0,86,-43)]
_TOE = [(0,24,196),(22,24,181),(39,21,154),(45,18,124),
        (42,20,96),(35,34,68),(33,54,39),(35,68,9),
        (33,74,-19),(21,76,-38),(0,77,-44)]
_EDGE = [(0,13,210),(18,10,190),(35,7,161),(43,6,131),
         (39,9,101),(33,24,74),(30,46,46),(32,61,16),
         (31,67,-14),(19,69,-33),(0,70,-40)]


def _ring(points, s):
    p = np.asarray(points, float)
    full = np.vstack((p,p[-2:0:-1]*[-1,1,1]))
    xyz = smooth(np.vstack((full[-1:],full,full[:2])), 4)[4:-5]
    # Shift the pointed toe medially, allowing a fuller lateral ball.
    z = xyz[:,2]
    xyz[:,0] -= s * 6 * np.clip((z-120)/90,0,1)**2
    return xyz


def _shoe(side, s, x, z, yaw):
    b = 'foot_'+side
    a = np.radians(yaw)
    rot = np.array([[np.cos(a),0,-np.sin(a)],[0,1,0],[np.sin(a),0,np.cos(a)]])
    def world(xyz):
        return (np.asarray(xyz)@rot+[x,0,z])*.001
    def loft(name, rings, mat, steps=5):
        return grid(name+'_'+side, world(smooth(rings,steps)), mat, b, wrap=True,flip=True)
    instep,rim,vamp,toe,edge = [_ring(k,s) for k in (_INSTEP,_RIM,_VAMP,_TOE,_EDGE)]
    t = np.arange(len(rim))*2*np.pi/len(rim)
    ankle = np.stack([29.1*np.sin(t),np.full_like(t,105),33.1*np.cos(t)], axis=1)
    insert = ankle*[.96,1,.965]+[0,5,0]
    skin = smooth([insert,ankle,instep,rim],6)
    # Roll the satin over the cut edge, then out to the line of the welt.
    lip = np.stack((np.sin(t),.72*np.maximum(0,np.cos(t)),.75*np.cos(t)),axis=1)
    top = rim+1.2*lip
    skin = loft('Instep', [*skin,rim+.14*(vamp-rim)-1.4*lip], 'skin',1)
    shell = smooth([top,vamp,toe,edge],6)
    upper = loft('Pump',[rim-.7*lip, rim+.65*lip-.012*(vamp-rim),*shell],'shoe_satin',1)
    sole = edge.copy()
    sole[:,1] = np.maximum(0.,sole[:,1]-6.6)
    flare = np.c_[np.sin(t),np.zeros_like(t),np.cos(t)]
    welt = loft('Welt',[edge-.5*flare+[0,.6,0],edge+flare,edge+flare-[0,1.4,0]],
                'shoe_welt',2)
    skirt = loft('Outsole',[edge+flare-[0,1.4,0],sole+.9*flare+[0,1.5,0],sole],'sole',3)
    skirt['vertices'][:,1] = np.maximum(0,skirt['vertices'][:,1])
    # Close the underside across the shank, sharing vertices at the two ends.
    n = len(sole)
    i = np.arange(1,n//2)
    faces = np.vstack(([0,1,n-1],np.c_[i,i+1,n-i],
                       np.c_[n-i[:-1],i[:-1]+1,n-i[:-1]-1]))
    base = part('Tread_'+side,world(sole),faces[:,::-1],'sole',b)
    # Forward-tapered heel, narrow at the ground but flared into the counter.
    y,c,w,d = smooth([(0,-8,5,5),(5,-8,5,5),(23,-9,6,6.5),(44,-11,8.5,10),
                      (55,-11,13,16),(62,-9,22,26),(68,-8,27,29)],4).T[:,:,None]
    ang = np.arange(24)*np.pi/12
    stem = np.stack([w*np.sin(ang),y+np.zeros_like(ang),c+d*np.cos(ang)],-1)
    heel = grid('Stiletto_'+side,world(stem),'shoe_satin',b,wrap=True)
    heel_tip = part('Heel_cap_'+side,world(stem[0]),[[0,j+1,j] for j in range(1,23)],'sole',b)
    # Silver bezel and amethyst, tilted to lie along the slope of the vamp.
    def jewel(label,mat,center,radii,nu=16):
        p = oval(label+'_'+side,[0,0,0],radii,mat,b,nu=nu,nv=8)
        p['vertices'] = world(p['vertices']@np.array([[1,0,0],[0,.965,.262],
                                                  [0,-.262,.965]])+center).astype('f')
        p.pop('normals')
        return p
    bezel = jewel('Bezel','silver',[0,40,140],[7,2.8,10])
    gem = jewel('Amethyst','gem',[0,42,140.5],[5.3,3.3,8.2],10)
    return [skin,upper,welt,union('Sole_'+side,[skirt,base,heel_tip]),heel,bezel,gem]


def build(ctx):
    return _shoe('L',-1,-96,138,-12)+_shoe('R',1,62,-44,8)
