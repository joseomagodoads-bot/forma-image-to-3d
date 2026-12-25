"""The fall at the nape, a second layer of waves and the loose edge curls."""
import numpy as np
from locks import lock


def _fall(u, lift, length, phase, curl):
    # Millimetres. Fan over the dome before relaxing into a flatter section
    # behind the shoulders. Counter the head tilt gradually below the nape.
    a = 1.226*u
    s,c = np.sin(a),np.cos(a)
    y = np.array([1822,1780,1722,1653,1583,1511,1438,1368,1297,1230,1174,1135,1117,1124.])
    radius = np.array([55,102,128,135,141])
    x = np.r_[s*radius, -20+168*u,-44+175*u,-49+166*u,-33+157*u,
              -13+154*u,3+145*u,10+133*u,12+127*u,12+124*u]
    z = np.r_[-12-c*radius,-147+53*u*u,-158+29*u*u,-167+13*u*u,
              -155+21*u*u,-149+21*u*u,-153+17*u*u,-151+13*u*u,-146,-140]
    # Carry the outer layer radially at the skull then around the lower waves.
    x += lift*s*np.array([0,.38,.82,1,1,.82,.37,.13,0,0,0,0,0,0])
    z -= lift*np.r_[c*np.array([0,.38,.82,1,1]),.75+.25*c,np.ones(8)]
    wave = 2.20*u + phase + np.array([0,.17,.54,1.,1.63,2.52,3.61,4.78,6.06,7.45,8.59,9.2,9.4,9.6])
    x += np.sin(wave)*[0,1,2,3,7,12,18,22,24,29,26,18,13,10]
    z += np.cos(wave)*[0,0,1,3,4,6,7,9,12,16,19,20,17,14]
    y += (length+6*np.sin(phase+u))*np.array([0,0,0,0,0,.02,.09,.21,.4,.60,.8,.94,1,1])
    x[-5:] += curl*np.array([0,10,3,-17,-39])
    z[-4:] += np.sin(phase)*np.array([-6,3,13,23])
    return np.c_[x,y,z]


def build(ctx):
    parts = []
    def add(p, w, d, mat, twist, sides=20, steps=6):
        i = len(parts)
        guides = np.c_[p,w,d]*.001
        parts.append(lock('cascade_%02d'%i,guides,mat,73+i,steps,sides,twist=twist))

    # Close-packed lobes form a continuous interior even between the waves.
    width = np.array([9,24,31,34,37,40,42,43,42,37,26,13,5,.75])
    depth = np.array([6,12,17,21,26,29,30,32,32,26,21,11,4,.56])
    for i,h in enumerate([90,67,20,31,-24,-8,15,49,73]):
        u = (i-4)/4
        p = _fall(u,0,h,.29*np.sin(2.7*i),(.86 if i in (1,2,5,8) else -.95))
        add(p,width,depth,'hair_dark' if i in (1,4,7) else 'hair',-1.01*u+.31*np.sin(4*i),22)

    # Narrower overlaps have independent crests, lengths and hooked tips.
    for i,h in enumerate([101,42,58,-5,19,-12,62,27,41,116]):
        u = (i-4.5)/4.47
        curl = .69+.29*np.sin(i*3.9)
        phase = .86*np.cos(2.55*i+.5)
        p = _fall(u,25+4*np.sin(i*3.8),h,phase,(-1 if i in (0,3,5,7,8) else 1)*curl)
        k = .49+.13*np.cos(2.46*i)
        add(p,width*k,depth*.50,'hair_mid' if i in (1,6) else 'hair',.8*np.sin(4*i)-u,20)

    # Open curves turn away from the silhouette and return under a larger wave.
    for s in (-1,1):
        p = np.array([[114,1750,-45],[134,1690,-50],[149,1622,-44],[160,1567,-54],
                      [169,1500,-85],[161,1448,-121],[144,1394,-143],[137,1345,-152],
                      [152,1293,-150],[163,1239,-127],[148,1205,-104],[121,1201,-100]])
        p = p.astype(float)
        if s<0:
            p[:,0] = -p[:,0]-[0,0,9,22,47,69,94,94,67,32,15,12]
            p[:,1] += [0,0,0,0,0,0,5,12,21,28,32,24]
        w = np.array([4,14,17,19,23,22,18,21,18,12,5,.75])
        add(p,w,w*.70,'hair',-1.4*s,20)
        q = p.copy()
        q[:,0] += s*np.array([0,8,20,29,22,2,-14,8,29,24,5,-6])
        q[:,2] += [0,-2,8,13,7,-7,-11,-12,-10,2,8,20]
        add(q,w*.24,w*.17,'hair_mid',.7*s,14)
        q[:,0] += s*np.array([0,3,6,-7,-15,6,17,12,-10,-24,-37,-46])
        q[:,1] -= np.linspace(0,64,len(q))
        add(q,w*.095,w*.075,'hair',-.4*s,10)
    return parts
