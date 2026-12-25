"""Construct the example V4 figure. Modules create real local-space surfaces."""
from pathlib import Path
import importlib,json,hashlib
import numpy as np
from code_mesh import unit,normals,compact
from finish import material_table
from patina import tone
from scene_io import scene_binary

MODULES=['visage','ocular','prism','liner','smile','auricle','crown','fringe','mantle','curls',
         'torso','arms','hands_v4','bracelet','bodice','skirt','legs','pumps','lace_v4','pendant','brocade','comb','dais']
def rot(deg):
    a=np.radians(deg);return np.cos(a),np.sin(a)
def matrix(tilt=29.5,yaw=-9,pitch=5):
    c,s=rot(tilt);z=np.array([[c,-s,0],[s,c,0],[0,0,1]])
    c,s=rot(yaw);y=np.array([[c,0,s],[0,1,0],[-s,0,c]])
    c,s=rot(pitch);x=np.array([[1,0,0],[0,c,-s],[0,s,c]])
    return z@y@x
PIVOT=np.array([0,1.55,-.012]);OFFSET=np.array([-.01,0,.025])
def head(q):return (np.asarray(q)-PIVOT)@matrix().T+PIVOT+OFFSET
def pose(p):
    v=p['vertices'].astype(float)
    if p['bone']!='head':return
    if p['name'].startswith('Drop_'):
        attach=np.array([np.sign(np.mean(v[:,0]))*.132,1.591,.025]);q=v+head(attach)-attach
    else:
        q=head(v)
        if p['material'].startswith('hair'):
            u=np.clip((v[:,1]-1.155)/.385,0,1);q=v+(q-v)*(.028+.972*u*u*(3-2*u))[:,None]
        p.pop('normals',None)
    p['vertices']=q.astype('f')

def build(active=None):
    active=MODULES if active is None else active
    ctx={};mods=[importlib.import_module(n) for n in active]
    mats=material_table(mods);parts=[];log=[]
    for m in mods:
        ctx[m.__name__+'_module']=m
    for m in mods:
        fresh=m.build(ctx);parts.extend(fresh)
        for p in fresh:p['source_module']=m.__name__
        log.append(dict(module=m.__name__,meshes=len(fresh),triangles=sum(len(p['faces']) for p in fresh),sha256=hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()))
    tone(parts)
    for p in parts:
        pose(p)
        v=p['vertices'];f=p['faces']
        if p['material'] not in mats:raise ValueError((p['name'],p['material']))
        valid=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)>1e-13
        if not valid.all():p['faces']=f[valid]
    compact(parts)
    for p in parts:
        if p.get('normals') is None:p['normals']=normals(p['vertices'],p['faces'])
        n=p['normals'];bad=np.linalg.norm(n,axis=1)<.5
        if bad.any():n[bad]=normals(p['vertices'],p['faces'])[bad]
        if not np.isfinite(p['vertices']).all():raise ValueError(p['name'])
    # Blend normals only in the narrow instep overlap, keeping independent foot controls.
    for p in parts:
        name=p['name']
        if name.startswith(('Leg_','Instep_')):
            L=name.endswith('_L')
            v=p['vertices'];k=np.exp(-((v[:,1]-.104)/.012)**2)[:,None]
            radial=v-np.array([-.096,0,.138] if L else [.062,0,-.044])
            radial[:,1]=0;radial[:,2]*=.79
            p['normals']=unit(p['normals']*(1-k)+unit(radial)*k).astype('f')
    return parts,mats,log
