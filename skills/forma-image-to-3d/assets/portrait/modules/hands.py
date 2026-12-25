"""Inferred relaxed forearms/hands, authored directly with Python and NumPy.
The portrait does not show wrists/hands. No external modeler or geometry engine.
Hand skin is a single welded implicit surface per side, with separate nail shells.
"""
from __future__ import annotations
import math
import numpy as np

SKIN = np.array([.93,.68,.62],float)
WRIST = np.array([.311,.755,.038],float)
ANCHORS = {
    'lower_arm_L': [-.299,1.03,.013], 'hand_L': [-.311,.755,.038],
    'lower_arm_R': [.299,1.03,.013], 'hand_R': [.311,.755,.038],
}
NEW_MATERIALS = {'nail': {'baseColorFactor':[.91,.66,.66,1.], 'metallicFactor':0., 'roughnessFactor':.3}}

def _smin(a,b,k):
    h=np.maximum(k-np.abs(a-b),0)/k
    return np.minimum(a,b)-h*h*k*.25

def _ellipsoid(p,c,r):
    q=p-np.asarray(c);r=np.asarray(r)
    k0=np.linalg.norm(q/r,axis=-1);k1=np.linalg.norm(q/(r*r),axis=-1)
    return k0*(k0-1)/np.maximum(k1,1e-10)

def _capsule(p,a,b,ra,rb,flatten=.89):
    scale=np.array([1.,1.,1/flatten]);q=(p-a)*scale;d=(b-a)*scale
    t=np.clip(np.sum(q*d,axis=-1)/np.sum(d*d),0,1)
    return np.linalg.norm(q-t[...,None]*d,axis=-1)-(ra+(rb-ra)*t)

def _fingers():
    # Local x increases toward the little finger; local y points distally.
    definitions=[('index',-.025,.065,.078,.0078,-.001),
                 ('middle',-.0082,.069,.086,.0081,0.),
                 ('ring',.010,.067,.080,.0077,.001),
                 ('little',.026,.060,.066,.0066,.002)]
    result=[]
    for name,x,y,length,r,spread in definitions:
        tt=np.array([0.,.28,.57,.80,1.])
        pts=np.column_stack([x+spread*tt,y+length*tt,-.002-.017*tt**2])
        radii=r*np.array([1.08,1.03,.91,.83,.62])
        result.append((name,pts,radii))
    result.append(('thumb',np.array([[-.023,.025,-.005],[-.040,.047,-.007],[-.051,.071,-.011],[-.053,.093,-.016]]),
                   np.array([.012,.0105,.0088,.0066])))
    return result

FINGERS = _fingers()

def hand_field(p):
    p=np.asarray(p,float)
    # Broad metacarpal body, a flatter dorsal plane and thenar/hypothenar pads.
    q=p.copy();q[...,2]=np.where(q[...,2]>0,q[...,2]*1.14,q[...,2])
    f=_ellipsoid(q,[0,.036,0],[.034,.059,.0158])
    f=_smin(f,_ellipsoid(p,[-.020,.032,-.005],[.020,.035,.014]),.007)
    f=_smin(f,_ellipsoid(p,[.021,.042,-.002],[.014,.032,.014]),.005)
    # Wrist neck overlaps the forearm inside its distal section.
    f=_smin(f,_capsule(p,np.array([0,-.019,0]),np.array([0,.018,0]),.023,.023,.69),.007)
    for name,pts,rs in FINGERS:
        ff=np.full(p.shape[:-1],10.)
        for i in range(len(pts)-1):
            ff=_smin(ff,_capsule(p,pts[i],pts[i+1],rs[i],rs[i+1]),.0028)
        f=_smin(f,ff,.0044 if name!='thumb' else .007)
    return f

def _surface(field,shape=(29,58,20)):
    axes=[np.linspace(-.071,.047,shape[0]),np.linspace(-.048,.174,shape[1]),np.linspace(-.040,.033,shape[2])]
    grid=np.stack(np.meshgrid(*axes,indexing='ij'),axis=-1);vals=field(grid)
    nx,ny,nz=shape
    offsets=np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[0,0,1],[1,0,1],[1,1,1],[0,1,1]])
    samples=[vals[a:nx-1+a,b:ny-1+b,c:nz-1+c] for a,b,c in offsets]
    cells=np.column_stack(np.nonzero((np.minimum.reduce(samples)<0)&(np.maximum.reduce(samples)>=0)))
    corners=cells[:,None,:]+offsets[None,:,:]
    ids=((corners[:,:,0]*ny+corners[:,:,1])*nz+corners[:,:,2])
    tets=np.array([[0,5,1,6],[0,1,2,6],[0,2,3,6],[0,3,7,6],[0,7,4,6],[0,4,5,6]])
    ids=ids[:,tets].reshape(-1,4);values=vals.ravel();gp=grid.reshape(-1,3)
    mask=((values[ids]<0)*[1,2,4,8]).sum(axis=1);triangles=[];desired=[]
    for key in range(1,15):
        sel=ids[mask==key]
        if not len(sel):continue
        ins=[i for i in range(4) if key&(1<<i)];outs=[i for i in range(4) if not key&(1<<i)]
        target=gp[sel[:,outs]].mean(1)-gp[sel[:,ins]].mean(1)
        if len(ins)==1:ts=[[(ins[0],j) for j in outs]]
        elif len(ins)==3:ts=[[(i,outs[0]) for i in ins]]
        else:
            i,j=ins;a,b=outs;ts=[[(i,a),(i,b),(j,b)],[(i,a),(j,b),(j,a)]]
        for tr in ts:
            triangles.append(np.stack([np.sort(sel[:,[a,b]],axis=1) for a,b in tr],axis=1));desired.append(target)
    ed=np.concatenate(triangles);target=np.concatenate(desired)
    unique,inverse=np.unique(ed.reshape(-1,2),axis=0,return_inverse=True)
    va,vb=values[unique[:,0]],values[unique[:,1]];t=va/(va-vb)
    v=gp[unique[:,0]]+(gp[unique[:,1]]-gp[unique[:,0]])*t[:,None];f=inverse.reshape(-1,3)
    tri=v[f];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]);flip=(n*target).sum(1)<0;f[flip]=f[flip,::-1]
    v,inv=np.unique(np.round(v,10),axis=0,return_inverse=True);f=inv[f]
    a=v[f];area=np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1);f=f[area>1e-18]
    e=.00012;g=[]
    for k in range(3):
        d=np.zeros(3);d[k]=e;g.append((field(v+d)-field(v-d))/(2*e))
    n=np.stack(g,axis=1);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
    return v,f,n

def _record(name,v,f,n,uv,material,bone,colors=None):
    return {'name':name,'vertices':np.asarray(v,np.float32),'faces':np.asarray(f,np.int32),
            'normals':np.asarray(n,np.float32),'uv':np.asarray(uv,np.float32),
            'colors':np.asarray(colors if colors is not None else np.tile(SKIN,(len(v),1)),np.float32),
            'material':material,'bone':bone,'component':'hands','inferred':True,
            'source':'inferred','metadata':{'unseen_in_reference':True,'method':'authored direct arrays and handwritten implicit surface extraction'}}

def _transform(v,n,side):
    # Dorsal surfaces face forwards and slightly outwards, relaxed at the side.
    basis=np.array([[side*.94,0,-side*math.sqrt(1-.94**2)],
                    [0,-1,0],[math.sqrt(1-.94**2),0,.94]])
    center=WRIST.copy();center[0]*=side
    return v@basis.T+center,n@basis.T,np.linalg.det(basis)

def _forearm(side):
    # A horizontal ring at Y=.87 matches body.py's cropped arm section.
    count,segments=25,56;v=[];uv=[]
    for i in range(count):
        t=i/(count-1);y=.910-.173*t
        u=np.clip((.910-y)/.155,0,1)
        cx=.30045+.01055*(u*u*(3-2*u));cz=.02025+.01775*u
        radius=np.interp(y,[.737,.755,.790,.830,.870,.910],[.0230,.0240,.0290,.0348,.0403,.0427])
        depth=np.interp(y,[.737,.755,.790,.830,.870,.910],[.0168,.0184,.0238,.0300,.0367,.0389])
        for j in range(segments):
            a=2*math.pi*j/segments
            v.append([side*(cx+radius*math.cos(a)),y,cz+depth*math.sin(a)])
            uv.append([j/segments,t])
    f=[]
    for i in range(count-1):
        for j in range(segments):
            a=i*segments+j;b=i*segments+(j+1)%segments;c=a+segments;d=b+segments
            f.extend([[a,b,c],[b,d,c]])
    # Hidden upper/lower end caps seal the continuation without visible wrist seams.
    for ring,reverse in [(0,True),(count-1,False)]:
        idx=len(v);v.append(np.mean(np.asarray(v)[ring*segments:(ring+1)*segments],axis=0));uv.append([.5,ring/(count-1)])
        for j in range(segments):
            face=[idx,ring*segments+j,ring*segments+(j+1)%segments]
            f.append(face[::-1] if reverse else face)
    v=np.asarray(v);f=np.asarray(f)
    # Analytic radial normals prevent shading discontinuity around the wrist.
    n=np.zeros_like(v)
    for i in range(count):
        ring=v[i*segments:(i+1)*segments];c=ring.mean(0)
        rr=ring-c;rr[:,1]=-.0045;rr[:,2]*=1.12
        n[i*segments:(i+1)*segments]=rr/np.linalg.norm(rr,axis=1,keepdims=True)
    n[-2]=[0,1,0];n[-1]=[0,-1,0]
    # Select outward winding consistently after reflection.
    tr=v[f[:2]];normal=np.cross(tr[:,1]-tr[:,0],tr[:,2]-tr[:,0]);center=tr.mean(1)
    if (normal[:,0]*side).sum()<0:f=f[:,::-1]
    return _record('Hands/Forearm_'+('R' if side>0 else 'L'),v,f,n,uv,'skin','lower_arm_'+('R' if side>0 else 'L'))

def _nail(name,pts,rs,side):
    a,b=pts[-2],pts[-1];axis=(b-a)/np.linalg.norm(b-a)
    center=b-axis*.0045;normal=np.array([0.,-axis[2],axis[1]]);normal/=np.linalg.norm(normal)
    transverse=np.cross(axis,normal);width=rs[-1]*.81;length=.0062 if name=='thumb' else .0065
    center=center+normal*(rs[-1]*.88+.0004)
    # An oval shallow convex shell with a rim; triangulated fan is nondegenerate.
    radial,angular=5,24;v=[center+normal*.00065];uv=[[.5,.5]];n=[normal]
    for j in range(1,radial+1):
        r=j/radial
        for k in range(angular):
            ang=2*math.pi*k/angular
            pos=center+transverse*math.cos(ang)*width*r+axis*math.sin(ang)*length*r+normal*.00065*(1-r*r)
            v.append(pos);uv.append([.5+.5*r*math.cos(ang),.5+.5*r*math.sin(ang)]);n.append(normal)
    f=[]
    for k in range(angular):f.append([0,1+k,1+(k+1)%angular])
    for j in range(radial-1):
        start=1+j*angular;nextrow=start+angular
        for k in range(angular):
            a=start+k;b=start+(k+1)%angular;c=nextrow+k;d=nextrow+(k+1)%angular
            f.extend([[a,c,b],[b,c,d]])
    v=np.asarray(v);n=np.asarray(n);f=np.asarray(f)
    # Seat every nail vertex directly on the authored skin, then add shell height.
    # This avoids generic flat disks floating above or disappearing inside curved tips.
    base=v-normal*(rs[-1]*.88+.0004)
    lo=np.full(len(v),-.003);hi=np.full(len(v),.025)
    for _ in range(18):
        mid=(lo+hi)*.5;outside=hand_field(base+mid[:,None]*normal)>0
        hi=np.where(outside,mid,hi);lo=np.where(outside,lo,mid)
    v=base+((lo+hi)*.5+.00028)[:,None]*normal
    tr=v[f[0]]
    if np.dot(np.cross(tr[1]-tr[0],tr[2]-tr[0]),normal)<0:f=f[:,::-1]
    v,n,det=_transform(v,n,side)
    if det<0:f=f[:,::-1]
    return _record('Hands/Nail_'+name+'_'+('R' if side>0 else 'L'),v,f,n,uv,'nail','hand_'+('R' if side>0 else 'L'),np.tile([.94,.74,.72],(len(v),1)))

def build(ctx=None):
    ctx=ctx or {};v,f,n=_surface(hand_field,tuple(ctx.get('hand_grid',(29,58,20))))
    uv=np.column_stack([(v[:,0]+.071)/.118,(v[:,1]+.048)/.222]);records=[]
    colors=np.tile(SKIN,(len(v),1))
    # Sparse warmth follows MCP/PIP anatomy; no pores or photographic decals.
    warm=np.exp(-((v[:,1]-.076)/.012)**2)*np.clip(v[:,2]/.013,0,1)
    colors[:,1]-=.025*warm;colors[:,2]-=.017*warm
    for side in (1,-1):
        suffix='R' if side>0 else 'L';vv,nn,det=_transform(v,n,side);ff=f[:,::-1] if det<0 else f.copy()
        records.append(_forearm(side))
        records.append(_record('Hands/Continuous_Palm_Five_Digits_'+suffix,vv,ff,nn,uv,'skin','hand_'+suffix,colors))
        for name,pts,rs in FINGERS:records.append(_nail(name,pts,rs,side))
    return records

if __name__=='__main__':
    import json,time
    started=time.time();meshes=build();bad=0;valid=True;totalv=0;totalf=0
    boundaries={}
    for m in meshes:
        v=m['vertices'];f=m['faces'];totalv+=len(v);totalf+=len(f)
        valid &= bool(np.isfinite(v).all() and f.min()>=0 and f.max()<len(v))
        tri=v[f];area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1);bad+=int((area<=1e-14).sum())
        if 'Continuous' in m['name']:
            edges=np.sort(np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]),axis=1)
            counts=np.unique(edges,axis=0,return_counts=True)[1];boundaries[m['name']]={'boundary':int((counts==1).sum()),'nonmanifold':int((counts>2).sum())}
    print(json.dumps({'meshes':len(meshes),'vertices':totalv,'triangles':totalf,'valid':valid,'degenerate':bad,'skin_topology':boundaries,'seconds':time.time()-started}))
