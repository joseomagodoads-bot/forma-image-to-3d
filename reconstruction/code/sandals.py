"""B13. The sidewall, toe post and flex of the lifted outsole are inferred.
Both footbeds follow the same longitudinal sections as the foot model.
"""
import numpy as np
from loom import grid, part, smooth, sweep, unit, union
from feet import sole, dorsum

MATS={'strap_green':('#04753b',.43,0,0),'strap_edge':('#024727',.54,0,0),
      'flag_gold':('#ffdc34',.35,.18,0),'flag_blue':('#19499f',.22,.12,0)}

def _sole(s):
    # Narrow chamfers leading into the vulcanized green bottom layer.
    n=96
    a=np.arange(2*n)*np.pi/n
    t=.5-.5*np.cos(a)
    u=np.where(a>np.pi,1.,-1.)
    profile=[(0,.947,.986),(.25,.969,.990),(.86,.988,.995),
             (2,1,1),(3,1,1),(10,.993,.999),(10.7,.987,.998),
             (11,.981,.997),(11.22,.985,.998),(11.6,.993,.999),
             (13.9,.988,.997),(15.1,.980,.995),(15.8,.959,.991),(16,.937,.986)]
    rows=[];colors=[]
    for h,w,k in profile:
        p=sole(s,t,u*w)
        # Re-evaluate the bent ground profile for the inset at either end.
        p[:,1:]=sole(s,(t-.5)*k+.5,0)[:,1:]
        p[:,1]+=h
        rows.append(p)
        c=[1,1,1] if h<10.7 else ([.78,.74,.74] if h<11.22 else [.004,.175,.052])
        colors.append(np.tile(c,(len(t),1)))
    body=grid('Sandal_sole_'+s,rows,'sole','foot_'+s,colors=colors,wrap=True)
    faces=list(body['faces'])
    # Across the foot rather than a central fan, preserving the raised heel.
    for i in range(n):
        j=(-i)%(n*2); l=(-i-1)%(n*2)
        for tri in [[i,j,i+1],[j,l,i+1]]:
            if len(set(tri))<3: continue
            faces.extend([tri,np.array(tri[::-1])+2*n*(len(rows)-1)])
    body['faces']=np.array(faces,'i')
    return body

# Anchors of the bend where the instep gives way to the sides of the foot.
# The second vector is the outward normal guide.
_BENDS={
 ('L',-1):[(425,1654,164,-.8,-.65,.4),(426,1651,150,-1,-.26,.14),(429,1659,139,-1,0,0)],
 ('L', 1):[(508,1656,168,.75,-.72,.4),(511,1656,152,1,-.34,.16),(511,1663,139,1,0,0)],
 ('R',-1):[(569,1581,13,-.86,-.55,.45),(570,1573,-3,-1,-.33,.2),(573,1571,-20,-1,0,0)],
 ('R', 1):[(653,1568,-2,.75,-.66,.47),(658,1559,-18,1,-.27,.2),(659,1558,-35,1,0,0)]}

def _band(s,d,apex,u0):
    bone='foot_'+s
    nm=s+('_outer' if (s=='L')==(d<0) else '_inner')
    arr=[[*apex,0,-.8,.64]]
    for i in range(1,5):
        f=i/6
        t=.8-f*(.33 if s=='R' and d==1 else .26)
        v=dorsum(s,t,u0+(d-u0)*f)
        arr.append([*(v+[d*3.7*f,-4.2,4.7]),d*.78*f,-.8,.62])
    arr.extend(_BENDS[s,d])
    t=.485 if d<0 else .425
    v=sole(s,t,.89*d)+[0,2,0]
    arr.append([*v,d,0,0])
    curve=smooth(arr,7)
    pos=curve[:,:3]
    tangent=unit(np.gradient(pos,axis=0))
    width=unit(np.cross(curve[:,3:],tangent))
    normal=np.cross(tangent,width)
    a=np.arange(24)*np.pi/12
    def soft(q):return np.sign(q)*abs(q)**.43
    mesh=pos[:,None,:]+width[:,None,:]*(10.4*soft(np.cos(a)))[:,None]+normal[:,None,:]*(3.65*soft(np.sin(a)))[:,None]
    from feet import _close
    band=_close('Sandal_band_'+nm,mesh,'strap_green',bone)
    piping=union('Sandal_rims_'+nm,[sweep('rim',pos+normal*2.16+width*(k*9.65),.78,'strap_edge',bone,8) for k in [-1,1]])
    i=20 if (d<0)==(s=='L') else 22
    c=pos[i]+normal[i]*3.7
    x=tangent[i];y=width[i]
    # Cast lozenge and round blue enamel insert.
    def insert(tag,m,poly,front,back):
        base=np.array([c+dx*x+dy*y for dx,dy in poly])
        pts=np.array([base+normal[i]*h for h in (back,front)])
        return _close(tag+nm,pts,m,bone)
    flag=insert('Sandal_flag_','flag_gold',[(11,0),(0,7.2),(-11,0),(0,-7.2)],1,-1.8)
    disc=insert('Sandal_globe_','flag_blue',zip(4.1*np.cos(a),4.1*np.sin(a)),1.55,.8)
    return [band,piping,flag,disc]

def build(ctx):
    parts=[]
    for s,u in [('L',.2),('R',-.39)]:
        bone='foot_'+s
        parts.append(_sole(s))
        c=dorsum(s,.8,u)+[0,-4,5]
        for d in (-1,1):
            parts.extend(_band(s,d,c,u))
        foot=sole(s,.819,u)+[0,2,0] if s=="L" else sole(s,.879,-.25)+[0,2,0]
        pts=smooth([c,c+[0,8,7],foot+[0,-21,-2],foot],7)
        rad=np.interp(np.linspace(0,1,len(pts)),[0,.27,.6,1],[8.2,5.8,3.45,3.6])
        parts.append(sweep('Sandal_post_'+s,pts,rad,'strap_green',bone,20,axis=[1.,0,0]))
        n=unit(np.array([0,-.48,.88]))
        for name,r,mat,offset in [('Bezel',9.6,'flag_gold',3.7),('Jewel',7.3,'flag_blue',5.2)]:
            axis=np.array([-4,-2,0,1.2,2.4])[:,None]+offset
            parts.append(sweep('Sandal_'+name+'_'+s,c+[0,0,2]+axis*n,r*np.array([.82,1,1,.94,.68]),mat,bone,32))
    return parts
