"""Execute an explicitly authored FORMA component manifest; no image-to-3D model/API.

The host's actual specialists must write components before this local executor runs.
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, subprocess, sys
from pathlib import Path
import numpy as np
from code_mesh import validate,write_glb,compact
from scene_io import scene_binary
from inspect_glb import inspect
from forma import audit_code
from reference import verified
from local_stage import Stage,compile_local
from uv_cleanup import repair

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project',required=True);ap.add_argument('--manifest',default='contracts/runtime.json');ap.add_argument('--render',action='store_true');ap.add_argument('--standalone', action='store_true',help='Legacy manifest without an associated image');ap.add_argument('--strict-alignment',action='store_true');ap.add_argument('--camera-evidence-only',action='store_true');a=ap.parse_args()
    project=Path(a.project).resolve();manifest=(project/a.manifest).resolve()
    if not manifest.is_relative_to(project):raise ValueError('Manifest must stay in project')
    cfg=json.loads(manifest.read_text(encoding='utf8'));parts=[];loaded=[]
    for material in cfg['materials'].values():
        for key in ('color_map','orm_map','normal_map'):
            if material.get(key):
                path=Path(material[key]);material[key]=str((project/path).resolve()) if not path.is_absolute() else str(path)
    context=cfg.get('context',{});context['materials']=cfg['materials'];context['project_root']=str(project)
    if (project/'forma_project.json').exists():context.update(verified(project,cfg))
    elif not a.standalone or cfg.get('reference_sha256'):
        raise ValueError('Missing project for reference. Run forma.py init and check the contract.')
    else:context['reference_sha256']=None
    if 'visual_plan' in cfg:
        from preflight import prepare,check_modules
        plan=(project/cfg['visual_plan']).resolve()
        if not plan.is_relative_to(project) or not context.get('source'):raise ValueError('No reference linked to the plan')
        reading=prepare(context['source'],json.loads(plan.read_text(encoding='utf8')),project/'evidence'/'reading')
        check_modules(reading,[q['id'] for q in cfg['components'] if q.get('build',True)])
        context['reading']=reading
    camera_evidence=perspective=None
    if cfg.get('camera_evidence_plan'):
        from camera_gate import infer,examine_perspective_candidate
        ep=(project/cfg['camera_evidence_plan']).resolve()
        if not ep.is_relative_to(project) or not context.get('source'):raise ValueError('Camera evidence must use the original project image.')
        source_plan=json.loads(ep.read_text())
        evidence=camera_evidence=infer(context['source'],source_plan,project/'evidence'/'camera')
        if a.camera_evidence_only:
            print(json.dumps({k:evidence[k] for k in ('status','reasons','next_stage')}))
            raise SystemExit(0 if evidence['status']=='camera_evidence_passed' else 2)
        if evidence['status']!='camera_evidence_passed':
            raise SystemExit('Camera evidence failed. No geometry was regenerated; inspect evidence/camera/camera-evidence.json.')
        if a.strict_alignment:
            raise SystemExit('Strict orthographic-landmark alignment is not a perspective certificate; review perspective views separately.')
        if a.render:
            perspective=cfg.get('perspective_view')
            if not perspective:raise SystemExit('Camera evidence passed, but no explicit perspective_view was supplied. Do not substitute an orthographic render.')
            q=examine_perspective_candidate(context['source'],source_plan,perspective)
            (project/'evidence'/'camera'/'candidate.json').write_text(json.dumps(q,indent=2))
            if not q['passed']:raise SystemExit('Candidate perspective disagrees with source edges. No geometry was regenerated.')
    elif a.camera_evidence_only:
        raise ValueError('Manifest requires camera_evidence_plan.')
    alignment=None
    if cfg.get('alignment_plan'):
        p=(project/cfg['alignment_plan']).resolve()
        if not p.is_relative_to(project) or not context.get('source'):
            raise ValueError('Alignment annotations must belong to this image project.')
        alignment=json.loads(p.read_text(encoding='utf8'))
        if alignment.get('reference_sha256')!=context['reference_sha256']:
            raise ValueError('Alignment annotations do not belong to this source.')
    if a.strict_alignment and alignment is None:
        raise ValueError('Strict alignment requires an alignment_plan in the manifest.')
    sys.path.insert(0,str(project/'components'))
    for item in cfg['components']:
        path=(project/item['path']).resolve()
        if not path.is_relative_to(project) or not path.is_file():raise ValueError('Unknown component '+str(path))
        problems=audit_code(path)
        if problems:raise ValueError('; '.join(problems))
        name=item['id'];spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
        loaded.append((item,mod,path));context[name+'_module']=mod
    for item,mod,path in loaded:
        if item.get('build',True):parts.extend(mod.build(context))
    exclude=set(cfg.get('exclude_meshes',[]));parts=[p for p in parts if p['name'] not in exclude]
    for p in parts:
        if 'colors' not in p and p['material'] in cfg.get('color_defaults',{}):p['colors']=np.tile(cfg['color_defaults'][p['material']],(len(p['vertices']),1))
    if cfg.get('postprocess'):
        chosen=[mod for item,mod,path in loaded if item['id']==cfg['postprocess']]
        if len(chosen)!=1:raise ValueError('postprocess module must be explicit')
        chosen[0].apply(parts,cfg['bones'],context)
    uv_report=repair(parts);removed=compact(parts);report=validate(parts,cfg['bones']);report['unused_vertices_removed']=removed;report['uv_cleanup']=uv_report
    if report['errors']:raise ValueError(report['errors'])
    out=project/'output';out.mkdir(exist_ok=True);glb=out/Path(cfg.get('filename','model.glb')).name
    report['export']=write_glb(parts,cfg['bones'],cfg['materials'],glb);report['readback']=inspect(glb)
    report['reference_sha256']=context['reference_sha256']
    report['components']=[{'id':i['id'],'path':i['path'],'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for i,m,p in loaded]
    scene_binary(parts,cfg['materials'],out/'scene.f3')
    (out/'pair.json').write_text(json.dumps(dict(glb=glb.name,scene='scene.f3',reference_sha256=context['reference_sha256'])))
    registered=None
    if alignment is not None:
        from align_reference import align
        registered=align(context['source'],glb,alignment,project/'evidence'/'alignment')
        report['image_alignment']={k:registered[k] for k in ('status','fit_rms_px','camera_warnings','tickets')}
    (out/'build_report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
    if a.render:
        st=Stage(out,compile_local(out),'scene')
        c=cfg.get('camera',{});w=c.get('width',900);h=c.get('height',1200);ss=c.get('supersample',2)
        st.bake(c.get('samples',40))
        lo,hi=np.asarray(report['bounds']);center=(lo+hi)/2
        extent=c.get('extent',1.13*max((hi-lo)*[h/w,1,h/w]))
        frame=(w,h,c.get('yaw',0),c.get('pitch',0),c.get('center_x',center[0]),c.get('center_y',center[1]),c.get('center_z',center[2]),extent)
        if registered is not None:
            q=registered['camera']; sw,sh=registered['size']; ratio=min(1,1200/max(sw,sh))
            aligned=(round(sw*ratio),round(sh*ratio),q['yaw'],q['pitch'],*q['center'],q['extent'])
            st.save("aligned_preview",*aligned,roll=q['roll'],ss=ss)
            st.save("aligned_clay",*aligned,mode=1,roll=q['roll'],ss=ss)
        if perspective is not None:
            sw,sh=camera_evidence['size'];ratio=min(1,1200/max(sw,sh))
            cw,ch=round(sw*ratio),round(sh*ratio);pc=perspective
            pf=(cw,ch,pc.get('yaw',0),pc.get('pitch',0),*pc['center'],float(extent))
            pp=(pc['focal_px']*ratio,pc['distance'])
            st.save('perspective_draft',*pf,roll=pc.get('roll',0),ss=ss,perspective=pp)
            st.save('perspective_clay',*pf,roll=pc.get('roll',0),mode=1,ss=ss,perspective=pp)
        st.save("preview",*frame,ss=ss)
        st.save("clay",*frame,mode=1,ss=ss)
        for name,yaw,pitch in [('front',0,0),('back',180,0),('left',-90,0),('right',90,0),('top',0,90),('bottom',0,-90)]:
            frame=(800,800,yaw,pitch,*center,max(hi-lo)*1.11)
            rgba=st.view(*frame,mode=3,ss=ss)
            rgba.putalpha(st.view(*frame,mode=2,ss=ss).getchannel(0))
            rgba.save(out/(name+'.png'))
    if a.strict_alignment and registered['status']!='points_within_tolerance':
        raise SystemExit('Registration failed: inspect evidence/alignment/alignment.json. This is a draft, not an accepted match.')
    print(json.dumps({'file':str(glb),'triangles':report['triangles'],'parts':report['parts'],'visual_quality':'requires independent review'},ensure_ascii=False))
if __name__=='__main__':main()
