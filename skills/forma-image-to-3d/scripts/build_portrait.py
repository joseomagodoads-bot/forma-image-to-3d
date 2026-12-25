"""Executable portrait test: handwritten surfaces -> GLB + own C++ rasterizer.

No modeling application, external mesh library, cloud generator or rendering engine.
General dependencies: Python, NumPy, Pillow; optional C++ compiler for the included rasterizer.
"""
from __future__ import annotations
import argparse,hashlib,importlib.util,json,math,os,struct,subprocess,sys,time
from pathlib import Path
import numpy as np
from PIL import Image
from code_mesh import normals,validate,write_glb,hexrgb,_linear,compact
from pose_rig import bones as full_rig,apply as apply_pose
from procedural_materials import generate as generate_materials
from inspect_glb import inspect
from scene_io import scene_binary
from renderer_runner import compile_renderer
from uv_cleanup import repair

ROOT=Path(__file__).resolve().parents[1]
MODULES=ROOT/'assets'/'portrait'/'modules'
sys.path.insert(0,str(MODULES))

def materials():
    def m(c,r=.5,metal=0,sss=0,kind=0,**kw):return dict(color=c,roughness=r,metallic=metal,subsurface=sss,kind=kind,**kw)
    return {
      'skin':m('#f3d6c8',.58,sss=.16,kind=1),'skin_shadow':m('#b87878',.66,sss=.09,kind=1),
      'skin_lip':m('#ce9297',.46,sss=.13,kind=1),'lip':m('#b97980',.42,sss=.06,kind=1),
      'lip_edge':m('#9c5762',.53,sss=.04,kind=1),'mouth_inner':m('#371b28',.7),'teeth':m('#eee4d4',.28),
      'hair':m('#191523',.38,kind=2),'hair_mid':m('#211b2d',.39,kind=2),
      'hair_fiber':m('#241d31',.40,kind=2),'hair_soft':m('#17131f',.42,kind=2),
      'eye_white':m('#ddd5cd',.22,sss=.025,kind=5),'iris_violet':m('#74508f',.23,kind=5),
      'iris_dark':m('#4b2b6f',.23,kind=5),'pupil':m('#090912',.12,kind=5),
      'lashes':m('#17111b',.4),'brows':m('#30212d',.63),'waterline':m('#b97e83',.22,sss=.04),
      'dress':m('#17131e',.34,kind=3),'satin_seam':m('#221b2c',.36,kind=3),'lace':m('#12101a',.65,kind=3),
      'nail':m('#e7c4be',.35,sss=.03,kind=1),
      'silver':m('#c9c6d7',.18,.93,kind=4),'amethyst':m('#8e56c2',.115,.24,kind=4),
      'amethyst_light':m('#bb8ae7',.13,.17,kind=4),'amethyst_dark':m('#49246d',.17,.3,kind=4),
      'crystal':m('#e2d4f1',.13,.12,kind=4),
    }

def rig():
    return [{'name':n,'parent':pa,'position':p} for n,pa,p in [
      ('root',None,[0,0,0]),('pelvis','root',[0,.88,0]),('spine','pelvis',[0,1.03,0]),
      ('chest','spine',[0,1.24,0]),('neck','chest',[0,1.365,0]),('head','neck',[0,1.58,0]),
      ('upper_arm_L','chest',[-.24,1.29,0]),('upper_arm_R','chest',[.24,1.29,0]),
      ('shoulder_L','chest',[-.23,1.30,0]),('shoulder_R','chest',[.23,1.30,0]),
      ('hair_L','head',[-.17,1.47,-.03]),('hair_R','head',[.17,1.47,-.03])]]

def load_modules(names):
    mods=[]
    for name in names:
        path=MODULES/(name+'.py')
        if not path.exists():raise FileNotFoundError('Requested component does not exist: '+str(path))
        spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
        mods.append((name,mod,path))
    return mods


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--modules',nargs='*',default=['anatomy','body','eyes','lips','garment','lace','hair','jewelry','lower_body','hands']);ap.add_argument('--render',action='store_true');ap.add_argument('--width',type=int,default=800);ap.add_argument('--height',type=int,default=1000);ap.add_argument('--yaw',type=float,default=8);ap.add_argument('--pitch',type=float,default=0);ap.add_argument('--center',type=float,default=1.38);ap.add_argument('--extent',type=float,default=1.05);ap.add_argument('--hair-density',type=float,default=1);ap.add_argument('--head-tilt',type=float,default=14);ap.add_argument('--supersample',type=int,default=2);ap.add_argument('--skip-glb',action='store_true');args=ap.parse_args()
    out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True);mods=load_modules(args.modules);ctx={'materials':materials(),'hair_density':args.hair_density};parts=[];events=[]
    for name,mod,path in mods:
        ctx[name+'_module']=mod
        if name=='garment':ctx['garment_module']=mod
    for name,mod,path in mods:
        start=time.time();new=mod.build(ctx);parts.extend(new);events.append({'module':name,'source':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'meshes':len(new),'seconds':round(time.time()-start,3),'triangle_count':sum(len(p['faces']) for p in new)})
        print(name,len(new),'meshes',events[-1]['triangle_count'],'triangles',flush=True)
    if 'body' in args.modules:
        parts=[p for p in parts if p['name']!='Anatomy/Neck_Continuous_Profile']
    for p in parts:
        if p['material']=='skin' and p.get('colors') is None:p['colors']=np.tile([.93,.68,.62],(len(p['vertices']),1)).astype(np.float32)
    mats=ctx['materials'];bones=full_rig();ctx['head_tilt_degrees']=args.head_tilt;apply_pose(parts,bones,ctx)
    for name,patch in generate_materials(out/'textures').items():
        if name in mats:
            original=mats[name]['roughness'];mats[name].update(patch);mats[name]['preview_roughness']=original
    uv_report=repair(parts);removed=compact(parts);report=validate(parts,bones);report['unused_vertices_removed']=removed;report['uv_cleanup']=uv_report
    for p in parts:
        if p['material'] not in mats:raise ValueError('Unknown material '+p['material'])
    report.update(source='IMG_1116.jpeg',scope='full character with inferred lower body, hands, feet and back' if 'lower_body' in args.modules else 'portrait region',modules=events,execution='independent host specialists; code integration by coordinator',visual_likeness_verified=False,photorealism_verified=False,rig=ctx['rig_validation'])
    if not args.skip_glb:
        report['glb']=write_glb(parts,bones,mats,out/'FORMA_v3_Character.glb');report['readback']=inspect(out/'FORMA_v3_Character.glb')
    scene_binary(parts,mats,out/'scene.f3')
    (out/'build_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    if args.render:
        exe=compile_renderer(out.parent/'renderer')
        subprocess.run([str(exe),str(out/'scene.f3'),str(out/'preview.ppm'),str(args.width*args.supersample),str(args.height*args.supersample),str(args.yaw),str(args.pitch),str(args.center),str(args.extent),'0'],check=True,env={**os.environ,'OMP_NUM_THREADS':'8'})
        Image.open(out/'preview.ppm').resize((args.width,args.height),Image.Resampling.LANCZOS).save(out/'FORMA_v3_Preview.png')
    print(json.dumps({'triangles':report['triangles'],'parts':report['parts'],'output':str(out)},ensure_ascii=False))

if __name__=='__main__':main()
