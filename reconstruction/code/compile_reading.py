"""Local JSON -> parametric volumes or isolated forms. No dynamically executed model output."""
from pathlib import Path
import argparse, json, re
import numpy as np
from preflight import prepare, require
from reference import Calibrated
from code_mesh import tube, catmull_rom, normals, write_glb
from scene_io import scene_binary
from local_stage import Stage,compile_local
from inspect_glb import inspect
from audit_studio import verify

def compile_plan(image,plan,out,render=False,mask=None):
    out=Path(out)
    require(not (out/'model.glb').exists(),'Choose a new output directory')
    d=prepare(image,plan,out)
    if d['method']!='parts':
        from reconstruct import recover
        result=recover(image,out,form=d['method'],mask=mask,render=render)
    else:
        c=d['camera']
        lift=Calibrated(c['cx'],c['floor'],c['pitch'],c['scale'])
        parts=[];mats={}
        for name,item in d['layers'].items():
            require(item['role']!='void','An internal void requires a custom mesh or an open contour')
            profiles=item.get('profiles')
            require(profiles and len(profiles)<=256,'Supply up to 256 profiles or use custom geometry modules')
            clr=item.get('color') or item.get('measured_rgb') or '#c7beba'
            require(re.fullmatch('#[0-9a-fA-F]{6}',clr),'Invalid color')
            rough=float(item.get('roughness',.53));metal=float(item.get('metallic',0))
            require(0<=rough<=1 and 0<=metal<=1,'Invalid material')
            mats[name]=dict(color=clr,roughness=rough,metallic=metal,kind=4 if metal>.5 else 0)
            for j,rows in enumerate(profiles):
                a=np.asarray(rows,float)
                require(a.ndim==2 and 2<=len(a)<=256 and a.shape[1]==5 and np.isfinite(a).all() and (a[:,3:]>0).all(),'Each profile needs at least two [x, y, z, radius, half-depth] sections with positive radius and half-depth')
                b=catmull_rom(a,5)
                require(np.min(np.linalg.norm(np.diff(b[:,:3],axis=0),axis=1))>.0001,'Zero-length axis segment')
                p=tube(name+'_'+str(j),b[:,:3],b[:,3].clip(.02),name,bone='root',sides=32,depth=b[:,4].clip(.02))
                mode=item.get('axis','path')
                require(mode in ('path','y'),'Invalid axis')
                if mode=='y':
                    # Keep rings horizontal even when the profile turns in at the stem or the base.
                    # The ordered sections run from the upper pole to the lower one.
                    theta=np.arange(32)*np.pi/16
                    offsets=np.stack([np.sin(theta),np.zeros_like(theta),np.cos(theta)],-1)
                    v=b[:,None,:3]+offsets[None,:,:]*b[:,None,[3,3,4]].clip(.02)
                    p['vertices']=np.vstack([v.reshape(-1,3),b[0,:3],b[-1,:3]])
                p['vertices']=lift.world(p['vertices']).astype('f')
                p['faces']=p['faces'][:,::-1].copy()
                p['normals']=normals(p['vertices'],p['faces'])
                require((np.linalg.norm(p['normals'],axis=1)>.9).all(),'Check curve tangents')
                parts.append(p)
        lo=min(p['vertices'][:,1].min() for p in parts)
        for p in parts:p['vertices'][:,1]-=lo
        write_glb(parts,[],mats,out/'model.glb',generator='FORMA | visual plan')
        scene_binary(parts,mats,out/'model.f3')
        result=inspect(out/'model.glb')
        result['floor_shift_m']=-float(lo)
        if render:
            st=Stage(out,compile_local(out));st.bake(32)
            v=np.concatenate([p['vertices'] for p in parts]);center=(v.min(axis=0)+v.max(axis=0))/2
            extent=1.16*max(np.ptp(v,axis=0))
            for k,yaw,pitch in [('front',0,c['pitch']),('left',-90,0),('right',90,0),('back',180,0),('top',0,90),('bottom',0,-90),('quarter',32,9),('clay',30,9)]:
                st.save(k,720,720,yaw,pitch,*center,extent,int(k=='clay'),ss=2)
    verify(out,out/'exact.json')
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('image','plan','out'):ap.add_argument('--'+k,required=True,type=Path)
    ap.add_argument('--render',action='store_true')
    ap.add_argument('--mask')
    a=ap.parse_args()
    print(compile_plan(a.image,json.loads(a.plan.read_text(encoding='utf8')),a.out,a.render,a.mask))
