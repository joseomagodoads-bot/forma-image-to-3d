"""Embroidery redrawn in the projection of the pose. The shield on the left
leg is narrower and leans away. Relief of the individual thread colours and
the shapes between the few pixels of the small lettering are inferred.
"""
import numpy as np
import jersey, shorts
from loom import part, smooth

MATS={
    'kit_print':('#067338',.66,0,3),
    'cbf_edge':('#10254d',.64,0,3),
    'cbf_blue':('#10429c',.59,0,3),
    'cbf_gold':('#ffe056',.58,0,3),
    'cbf_white':('#fffefa',.58,0,3),
}

def _cut(*paths):
    """Even-odd fill with exact holes, using bands between contour vertices."""
    edges=np.concatenate([np.stack((p,np.roll(p,-1,axis=0)),axis=1) for p in paths])
    edges=edges[edges[:,0,1]!=edges[:,1,1]]
    (x,y),(u,v)=edges.transpose(1,2,0)
    slope=(u-x)/(v-y)
    ys=np.unique(edges[:,:,1])
    triangles=[]
    for a,b in zip(ys,ys[1:]):
        mid=(a+b)*.5
        i=np.flatnonzero((y<mid)!=(v<mid))
        i=i[np.argsort((x+(mid-y)*slope)[i])]
        for l,r in i.reshape(-1,2):
            xa,xb=x[l]+(np.array([a,b])-y[l])*slope[l]
            ua,ub=x[r]+(np.array([a,b])-y[r])*slope[r]
            if ua-xa>1e-5: triangles.append([[xa,a],[ua,a],[xb,b]])
            if ub-xb>1e-5: triangles.append([[ua,a],[ub,b],[xb,b]])
    return np.asarray(triangles)

def _piping(outer,inner):
    # Tuck each edge just under the next layer, leaving the centre empty.
    a=outer
    b=inner+.29*(inner-outer)
    c,d=np.roll(a,-1,axis=0),np.roll(b,-1,axis=0)
    return np.concatenate((np.stack([a,c,b],1),np.stack([c,d,b],1)))

def _refine(tri):
    # Bisect long edges so the print follows even the creases at the waist.
    out=[]
    while len(tri):
        edges=np.roll(tri,-1,axis=1)-tri
        lengths=(edges*edges).sum(axis=-1)
        j=lengths.argmax(axis=1)
        split=lengths.max(axis=1)>2.65**2
        out.append(tri[~split])
        j=j[split,None]
        a,b,c=tri[split][np.arange(len(j))[:,None],(j+np.arange(3))%3].transpose(1,0,2)
        m=(a+b)*.5
        tri=np.concatenate([np.stack([a,m,c],1),np.stack([m,b,c],1)])
    return np.concatenate(out)

# Lettering in a ten-unit cap height. Inner counters are genuine openings.
_B=[(0,0),(4.7,0),(6.4,.32),(7.35,1.22),(7.6,2.6),(7.24,3.85),(6.2,4.7),
    (7.43,5.45),(7.95,6.7),(7.8,8.1),(7.05,9.3),(5.42,10),(0,10)]
_O=[(2.2,1.83),(4.4,1.83),(5.1,2.09),(5.4,2.86),(5.1,3.6),(4.4,3.9),(2.2,3.9)]
GLYPHS={
    'B':[_B,_O,[(2.2,5.67),(4.5,5.67),(5.44,5.95),(5.77,6.9),(5.46,7.78),(4.6,8.09),(2.2,8.09)]],
    'R':[[(0,0),(4.7,0),(6.6,.42),(7.58,1.61),(7.8,3.02),(7.35,4.63),(5.94,5.8),
          (8.43,10),(5.88,10),(3.66,6.2),(2.2,6.2),(2.2,10),(0,10)],
         [(2.2,1.9),(4.35,1.9),(5.23,2.19),(5.53,3.05),(5.18,3.98),(4.29,4.27),(2.2,4.27)]],
    'A':[[(0,10),(3.46,0),(5.99,0),(9.54,10),(7.07,10),(6.44,7.92),(3,7.92),(2.31,10)],
         [(3.52,6.11),(4.7,2.45),(5.88,6.11)]],
    'S':[[(7.96,2.88),(5.72,2.88),(5.42,2.24),(4.67,1.83),(3.26,1.85),(2.55,2.28),
          (2.5,3.02),(3.28,3.61),(6.33,4.48),(7.63,5.35),(8.12,6.53),(7.94,8.1),
          (7.15,9.22),(5.68,9.93),(3.28,10.06),(1.67,9.66),(.4,8.52),(0,6.94),
          (2.22,6.94),(2.64,7.74),(3.62,8.17),(4.85,8.17),(5.68,7.75),(5.89,7.02),
          (5.37,6.44),(2.2,5.53),(.85,4.78),(.2,3.58),(.23,2.14),(.98,.88),
          (2.34,.13),(4,-.1),(5.6,.09),(7,.71),(7.68,1.58)]],
    'I':[[(0,0),(2.26,0),(2.26,10),(0,10)]],
    'L':[[(0,0),(2.25,0),(2.25,8.04),(7,8.04),(7,10),(0,10)]],
    'C':[[(8.49,3.42),(6.14,3.42),(5.75,2.48),(4.78,1.96),(3.64,2.14),(2.75,2.91),
          (2.36,4.25),(2.43,5.99),(2.92,7.24),(3.84,7.98),(5.06,8.03),(5.9,7.42),
          (6.31,6.43),(8.56,6.43),(8.11,8.1),(7.09,9.3),(5.67,9.93),(3.8,10.08),
          (2.15,9.57),(.95,8.54),(.2,6.95),(0,4.94),(.25,2.92),(1.03,1.44),(2.71,.25),
          (4.32,-.09),(6.11,.12),(7.45,.9),(8.17,2.)]],
    'F':[[(0,10),(0,0),(7.36,0),(7.36,2.02),(2.32,2.02),(2.32,4.16),
          (6.64,4.16),(6.64,6.12),(2.32,6.12),(2.32,10)]]
}
def _word(word,w,h,cy):
    line=[]
    x=0
    for letter in word:
        g=_cut(*GLYPHS[letter])
        line.append(g+[x,0])
        x+=g[:,:,0].max()+1.32
    return (np.vstack(line)/[x-1.32,10]-.5)*[w,h]+[0,cy]

def _shirt_number():
    # Vertical stem and short flag, then a straight-sided oval with a hand
    # drawn counter. Both digits lean with the same pull in the fabric.
    one=_cut([(473,470.67),(479.78,463.84),(491.16,464.05),(489.9,538.17),
              (479.14,538.02),(479.85,475.68),(472.92,475.48)])
    def oval(w,h):
        # Cubic corner with a generous flat at each side.
        p=np.array([[0,-h],[w*.69,-h],[w,-h+.29*w],[w,-h+w]])
        t=np.linspace(0,1,11)[:,None]
        r=1-t
        q=r**3*p[0]+3*r*r*t*p[1]+3*r*t*t*p[2]+t**3*p[3]
        side=np.vstack((q,q[:0:-1]*[1,-1]))
        return np.vstack((side,-side))
    zero=_cut(oval(18.45,37.14),oval(7.64,27.71))
    zero[:,:,0]-=.028*zero[:,:,1]
    zero[:,:,1]+=.028*zero[:,:,0]
    return np.vstack([one,zero+[518.9,502.3]])

def build(ctx):
    parts=[]
    for shirt in (True,False):
        surface=jersey.front if shirt else shorts.front
        label,bone=('Chest','chest') if shirt else ('Shorts','thigh_L')
        def apply(name,mat,depth,tri,place=True):
            xy=_refine(tri).reshape(-1,2)
            if place:
                u,v=xy.T
                if shirt: x,y=593.13+u+.018*v,437.14+v+.053*u
                else: x,y=336.73+.81*u-.154*v,818.67+.91*v+.153*u
                xy=np.column_stack((x,y))
            p,f=np.unique(np.round(xy,5),axis=0,return_inverse=True)
            x,y=p.T
            z=surface(x,y)+depth
            parts.append(part(label+'_'+name,np.column_stack([x,y,z]),f.reshape(-1,3),mat,bone))

        if shirt:
            apply('Number_10','kit_print',1.56,_shirt_number(),False)
            apply('Brasil','kit_print',1.57,_word('BRASIL',47.4,10,42.8))
        stars=[]
        for i,(cx,cy) in enumerate([(-25.1,-26.2),(-13.1,-33.55),(0,-37.1),(13.1,-33.55),(25.1,-26.2)]):
            a=np.arange(10)*np.pi/5-np.pi/2+(i-2)*.054
            size=np.tile([5.67,2.19],5)
            stars.append(_cut(np.column_stack((size*np.cos(a),.91*size*np.sin(a)))+[cx,cy]))
        apply('Five_stars','kit_print' if shirt else 'cbf_gold',1.57,np.vstack(stars))

        r=smooth([[0,-29.4],[5,-28.72],[10.1,-26.54],[15.7,-22.92],
                  [22,-19.27],[26.4,-17.97],[29.52,-17.35]],3)
        s=smooth([[29.52,-17.35],[27.11,-13.4],[25.95,-8.8],[25.86,10.2],
                  [24.48,16],[20.72,20.6],[14.21,24.4],[6.2,28.54],[0,34.19]],3)
        half=np.vstack((r,s[1:]))
        rim=np.vstack((half,half[-2:0:-1]*[-1,1]))
        gold=rim*[.90,.916]+[0,.09]
        field=rim*[.798,.81]+[0,.42]
        apply('Shield_outline','cbf_edge',1.11,_piping(rim,gold))
        apply('Shield_border','cbf_gold',1.39,_piping(gold,field))
        apply('Shield_field','cbf_blue',1.67,_cut(field))
        def band(w,h,t,b,side):
            return _cut([(-w,t),(w,t),(w,-h),(side,-h),(side,h),(w,h),(w,b-3),(0,b),
                         (-w,b-3),(-w,h),(-side,h),(-side,-h),(-w,-h)])
        apply('Cross_welt','cbf_gold',1.91,band(6.75,6.23,-23.52,29.1,21.68))
        apply('Cross_inlay','kit_print',2.12,band(3.86,3.28,-23.,27.46,21.27))
        corner=np.array([[10.47,-14.18],[5.32,-5.41],[14.78,-9.04],[14.78,9.04],
                         [5.32,5.41],[10.47,14.18]])
        apply('Cross','cbf_white',2.32,_cut(np.vstack([corner,-corner])))
        apply('CBF','cbf_edge',2.52,_word('CBF',19.38,7.15,-.14))
    return parts
