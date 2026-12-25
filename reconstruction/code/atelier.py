"""Procedural FORMA study of IMG_1121. Image coordinates in pose.py."""
from pathlib import Path
import importlib, hashlib,json,sys,os,time
from pose import READING,K,S,C,PITCH,camera,world,head
import numpy as np
from code_mesh import write_glb,compact,normals,unit,validate
from scene_io import scene_binary
from local_stage import Stage,compile_local
from finish import material_table
from inspect_glb import inspect
from uv_cleanup import repair
from patina import tone
HEAD='visage ocular prism liner smile auricle crown'.split()
BODY='bust arms legs jersey shorts feet sleeves uphand downhand sandals'.split()
EXTRAS='badges drawstring waves bangs tendrils jewels chain'.split()
MODULES=HEAD+BODY+EXTRAS
def build(names=MODULES):
    if names==MODULES:
        from preflight import check_modules
        check_modules(READING,names)
    mods=[importlib.import_module(k) for k in names]
    materials=material_table(mods)
    parts=[];log=[];ctx=dict(landmarks=K,reading=READING)
    for m in mods:
        name=m.__name__
        fresh=m.build(ctx)
        log.append(dict(module=name,meshes=len(fresh),triangles=sum(len(p['faces']) for p in fresh),sha256=hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest()))
        if name in HEAD:tone(fresh)
        for p in fresh:
            p['source_module']=name
            v=p['vertices']
            if name in HEAD:v=head(v)
            else:p['faces']=p['faces'][:,::-1].copy()
            p['vertices']=world(v).astype('f')
            p.pop('normals',None)
            f=p['faces']
            a,b,c=p['vertices'][f].transpose(1,0,2)
            good=np.linalg.norm(np.cross(b-a,c-a),axis=1)>1e-13
            if not good.all():p['faces']=f[good]
            p['normals']=normals(p['vertices'],p['faces'])
            if p['material'] not in materials:raise ValueError((p['material'],p['name']))
            if 'colors' in p:p['colors']=np.clip(p['colors'],0.,1.).astype('f')
            parts.append(p)
    compact(parts)
    return parts,materials,log
def calib(st,w=1008,h=1792,side=0,pitch=PITCH,mode=0,ss=1):
    return st.view(w,h,side,pitch,*camera(504,896),1792*S,mode,ss=ss)
def closeup(st,w=720,h=720,x=490,y=196,px=405,side=0,ss=1):
    return st.view(w,h,side,PITCH,*camera(x,y),px*S,ss=ss)
def proof(dest,program,names=MODULES,samples=9):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    parts,mats,log=build(names)
    from weave import apply
    apply(mats,dest/'maps')
    repair(parts)
    scene_binary(parts,mats,dest/'model.f3')
    st=Stage(dest,program)
    st.bake(samples)
    print('N',sum(len(p['faces']) for p in parts),flush=True)
    calib(st).save(dest/'match.png')
    closeup(st).save(dest/'face.png')
    st.save('q',660,1020,48,5,0,.89,0,2.06,ss=1)
    st.save('rear',660,1020,165,4,0,.89,0,2.06,ss=1)
    return st
