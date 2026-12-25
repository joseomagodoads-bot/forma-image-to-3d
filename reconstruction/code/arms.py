"""Two continuous skin lofts. Depth, elbow fold and hidden shoulders estimated
from the pose guide. The raised elbow needs separate inside/outside profiles.
"""
import numpy as np
from loom import unit, smooth, grid, part

MATS={}
_PROFILES={
 ('L','upper'):[
 (393,392,-6,38,39),(386,430,-6,37,38),(382,470,-5,34,35),
 (380,505,-3,30,32),(377,541,-2,29,31),(373,578,-1,28,30),
 (367,602,0,28,28),(357,622,1,29,28)],
 ('L','lower'):[
 (357,622,1,29,28),(346,644,5,29,29),(333,672,13,28,27),
 (320,703,22,24,24),(302,744,34,21,21),(285,787,44,18,18),
 (273,821,50,16.5,15.7),(266,843,52,16,15),(264.3,848.74,52.5,16,15)],
 ('R','upper'):[
 (640,380,-14,36,37),(655,402,26,37,39),(672,424,70,36,37),
 (686,446,110,35,35),(697,461,140,35,35),(709,474,165,37,37)],
 ('R','lower'):[
 (709,474,165,37,37),(701,450,154,41,39),(692,425,142,37,35),
 (680,397,127,31,29),(669,369,116,25,23),(660,345,111,22,20),
 (654,330,110,21,19),(651.72,324.46,109.76,21,19)]
}

def path(side, section):
    """Garment/accessory guide in pixels, shoulder to elbow or elbow to wrist."""
    return smooth(_PROFILES[side,section],6)

def _closed(side, xyz, colour):
    m,n=xyz.shape[:2]
    p=grid('Arm_'+side,xyz,'skin','arm_'+side,wrap=True)
    j=np.arange(n)
    k=(j+1)%n
    z=m*n
    faces=np.vstack([p['faces'],np.column_stack([j,np.full(n,z),k]),
                      np.column_stack([z-n+j,z-n+k,np.full(n,z+1)])])
    ends=xyz[[0,-1]].mean(1)
    col=np.vstack([colour.reshape(-1,3),colour[[0,-1]].mean(1)])
    return part(p['name'],np.vstack([p['vertices'],ends]),faces,p['material'],p['bone'],
                np.vstack([p['uv'],[.5,0],[.5,1]]),col)

def _low(a):
    controls=[(399,360,-6,6,6),(398,366,-6,21,22),(396,377,-6,32,33)]
    q=smooth(controls+_PROFILES['L','upper']+_PROFILES['L','lower'][1:],7)
    p=q[:,:3]
    tangent=unit(np.gradient(p,axis=0))
    x=unit(np.cross(tangent,[0.,0.,1.]))
    z=np.cross(tangent,x)
    c,s=np.cos(a),np.sin(a)
    y=p[:,1,None]
    # Subtle brachioradialis ridge and a narrow crease on the elbow's inner face.
    bulge=np.exp(-((y-666)/48)**2)*np.maximum(-c,0)**4
    fold=np.exp(-((y-621+3*s)/5)**2)*np.maximum(c,0)**3
    u=q[:,3,None]*c*(1+.025*bulge-.028*fold)
    v=q[:,4,None]*s
    pos=p[:,None,:]+x[:,None,:]*u[...,None]+z[:,None,:]*v[...,None]
    tint=np.exp(-((y-625)/26)**2)*(.68-.32*c)
    rgb=1.-tint[...,None]*[.01,.066,.055]-fold[...,None]*[.04,.09,.07]
    return _closed('L',pos,rgb)

def _raised(a):
    # Inner contour, outer contour, transverse radius. Rings flare outward
    # over the olecranon while their inner edges meet in a short, soft crease.
    rows=[
    (627,362,-36,629,371,-42,6),
    (628,353,-23,634,386,-43,20),
    (631,349,-9,639,401,-40,31),
    (635,348,5,645,412,-33,36),
    (649.7,368.6,45.5,660.3,435.4,6.5,37),
    (663,386,78,677,456,52,36),
    (668,392,89,691,476,93,35),
    (670,394.8,94,704,495,128,35.5),
    (671.4,396.4,97.2,711,507,149,36),
    (672.4,396.8,99,715,514,167,36),
    (673,396.2,100.1,718,514,180,36.8),
    (673.2,394.7,100.5,719,507,192,38),
    (673,392.5,100.5,716,494,199,40),
    (672.1,390,100,712,473,201,41.5),
    (671.1,387,99,707,447,195,42),
    (669.5,382,97,699,421,182,39),
    (666.3,376.7,94.5,687,391,160,32),
    (662.6,366.8,92.5,676,367,141,25.5),
    (656.8,349.2,91.7,663.2,340.8,130.3,22),
    (650.5,332.5,91.5,657.5,327.5,128.5,21),
    (648.2,327,91.2,655.24,321.92,128.32,21)]
    q=smooth(rows,6)
    center=.5*(q[:,:3]+q[:,3:6])
    radial=q[:,3:6]-center
    transverse=np.tile(unit(np.array([.937,-.275,-.217])),(len(q),1))
    t=np.arange(len(q))[:,None]/6.
    blend=np.clip((t-16)/3,0,1)
    transverse=unit(transverse*(1-blend)+blend*unit(np.array([.921,-.371,-.191])))
    c,s=np.cos(a),np.sin(a)
    tip=np.exp(-((t-9.8)/1.65)**2)*np.maximum(s,0)**5
    groove=np.exp(-((t-9.4)/1.6)**2)*np.maximum(-s,0)**6
    lateral=q[:,6,None]*c*(1-.019*groove)
    xyz=center[:,None,:]+(s+.026*tip)[...,None]*radial[:,None,:]+lateral[...,None]*transverse[:,None,:]
    # Preserve taper in the camera plane, especially the thumb-side contour.
    x,y,z=xyz.transpose(2,0,1)
    front=np.clip((z-55)/50,0,1)
    front=front*front*(3.-2.*front)
    pinch=np.exp(-((y-391)/37)**2)*np.sin(np.clip((y-340)/30,0,1)*np.pi/2)**2
    belly=np.exp(-((y-460)/42)**2)
    x+=front*(-.255*(x-679-.34*(y-391))*pinch+8.7*belly)
    warm=np.exp(-((t-10)/3)**2)*(.73+.27*s)
    rgb=1.-warm[...,None]*[.006,.075,.064]-groove[...,None]*[.12,.17,.16]
    return _closed('R',xyz,rgb)

def build(ctx):
    a=2*np.pi*np.arange(56)/56
    return [_low(a),_raised(a)]
