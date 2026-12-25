#!/usr/bin/env python3
"""Plan FORMA work and record evidence for actual host agents.

This standard-library tracker never launches models, generates meshes or calls APIs.
"""
from __future__ import annotations
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys

VERSION = 3
STATES = ('planned', 'running', 'implemented', 'integrated', 'reviewed', 'not_applicable')
FORBIDDEN_IMPORTS = {'bpy','bmesh','trimesh','open3d','pyrender','moderngl','vtk','pyvista','maya','hou','unreal','requests','httpx','aiohttp'}
ROLES = [
 ('reference', [], 'Read regions, materials, orientation and occlusion. Distinguish observations from estimates.', 'evidence/reference_analysis.json'),
 ('spatial_contract', ['reference'], 'Align projections, measurements, spatial landmarks and joints. Record assumptions.', 'contracts/scene.json'),
 ('anatomy', ['spatial_contract'], 'Model skull, jaw, cheeks, nose and ears as dedicated surfaces.', 'components/anatomy.py'),
 ('body', ['spatial_contract'], 'Fit the torso, neck and limbs to the measured pose.', 'components/body.py'),
 ('hair_mass', ['anatomy'], 'Build roots, part, fringe and hair masses. Validate silhouette before strands.', 'components/hair_mass.py'),
 ('eyes', ['anatomy'], 'Model sclerae, irises, pupils, corneas, lids, tear ducts, lashes and brows.', 'components/eyes.py'),
 ('lips', ['anatomy'], 'Match lip volume, mouth corners and opening to the expression.', 'components/lips.py'),
 ('garment', ['body'], 'Model panels, neckline, straps, thickness, drape and folds.', 'components/garment.py'),
 ('hair_strands', ['hair_mass'], 'Control distribution, root placement and taper of secondary locks and strands.', 'components/hair_strands.py'),
 ('skin_material', ['anatomy','body'], 'Generate skin albedo, roughness and fine detail without projecting a whole face.', 'components/skin_material.py'),
 ('lace', ['garment'], 'Build lace mesh, petals and joins while preserving openings.', 'components/lace.py'),
 ('jewelry', ['anatomy','body'], 'Model links, settings, faceted stones and metal. Attach jewelry to the body.', 'components/jewelry.py'),
 ('uv_materials', ['eyes','lips','garment','hair_strands','skin_material','lace','jewelry'], 'Validate UVs, maps and material settings per component and implement corrections.', 'components/uv_materials.py'),
 ('rig', ['anatomy','body','hair_mass','garment'], 'Set hierarchy, bind matrices and weights. Test a small movement and restore rest pose.', 'components/rig.py'),
 ('lighting', ['uv_materials'], 'Program local camera and lighting for portrait, six views and neutral shading.', 'components/lighting.py'),
 ('visual_qa', ['lighting','rig'], 'Compare source and render for likeness, silhouette, anatomy, hair, garments, materials and occlusion. Request corrections.', 'reviews/visual_review.json'),
]
ROLE_MAP = {key: {'id':key,'depends_on':deps,'task':task,'owned_path':path} for key,deps,task,path in ROLES}


def now(): return datetime.now(timezone.utc).isoformat()
def read_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');temp.replace(path)
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def project_path(root, rel):
    root=Path(root).resolve(); rel=Path(rel)
    target=(root/rel).resolve() if not rel.is_absolute() else rel.resolve()
    if not target.is_relative_to(root):raise ValueError(f'Path must stay inside the project: {rel}')
    return target
def file_record(root, rel):
    path=project_path(root,rel)
    if not path.is_file() or path.stat().st_size==0:raise ValueError(f'Missing or empty artifact: {path}')
    return {'path':path.relative_to(Path(root).resolve()).as_posix(),'sha256':sha(path),'bytes':path.stat().st_size}
def load_project(root):
    p=read_json(Path(root)/'forma_project.json')
    if p.get('schema_version')!=VERSION:raise ValueError('Incompatible contract version')
    return p


def custom_roles(path):
    """Accept the host's image-specific decomposition; require an acyclic dependency graph."""
    rows=read_json(path)
    if not isinstance(rows,list) or not 1<=len(rows)<=64:raise ValueError('Expected 1 to 64 jobs')
    result={}
    for row in rows:
        name=row['id'];deps=row.get('depends_on',[]);owned=Path(row['owned_path'])
        if not name.replace('_','').isalnum() or name in result:raise ValueError('Invalid or duplicate job ID')
        if owned.is_absolute() or '..' in owned.parts or not str(row.get('task','')).strip():raise ValueError('Invalid task or path')
        if any(old['owned_path']==owned.as_posix() for old in result.values()):raise ValueError('Each job needs a distinct output file')
        result[name]={'id':name,'depends_on':deps,'task':row['task'],'owned_path':owned.as_posix()}
    done=set()
    while len(done)<len(result):
        wave={name for name,row in result.items() if name not in done and set(row['depends_on'])<=done}
        if not wave:raise ValueError('Missing dependency or cycle in the plan')
        done|=wave
    return result

def category_jobs(category):
    if category=='portrait':return custom_roles(Path(__file__).resolve().parents[1]/'references'/'studio-jobs.json')
    labels=[('source','Identify subject, background and hidden regions. State source limitations.','evidence/subject.json'),
            ('contract','Measure outlines, axes, supports and depths. Calibrate the camera.','contracts/scene.json')]
    if category=='creature':
        labels.extend([('axis','Articulate the axial skeleton and centers of mass.','components/axis.py'),
                      ('anatomy','Model primary volumes and visible movable joints.','components/volumes.py'),
                      ('appendages','Model visible limbs, appendages and supports.','components/extensions.py')])
    else:
        labels.extend([('volume','Construct the main volume from sections and any available profile.','components/volume.py'),
                      ('voids','Locate and build openings, concavities and wall thickness where present.','components/openings.py')])
    labels.extend([('features','Separate parts with distinct materials or topology. Subdivide as needed.','components/features.py'),
                   ('surface','Estimate colors and verify coverage, UVs and material assignments per face.','components/material.py'),
                   ('view','Project the same mesh into the source camera and six inspection views.','renders/front.png'),
                   ('checks','Reopen the GLB and check geometry, connectivity and scene correspondence.','evidence/model.json'),
                   ('review','Compare contours, colors and fine details. Inspect profiles, interior and assumptions.','reviews/visual.json')])
    result={}
    for i,(name,goal,target) in enumerate(labels):
        needs=[] if i==0 else ['contract'] if 2<=i<=len(labels)-5 else [labels[i-1][0]]
        if name=='surface':needs=[a[0] for a in labels[2:i]]
        result[name]=dict(id=name,task=goal,depends_on=needs,owned_path=target)
    return result

def init_project(root, image, category='subject', title=None, skip=None, roles=None):
    root=Path(root).resolve();image=Path(image).resolve()
    if not image.is_file():raise FileNotFoundError(image)
    if (root/'forma_project.json').exists():raise FileExistsError('Project already initialized. Choose another directory.')
    root.mkdir(parents=True,exist_ok=True)
    for d in ('inputs','contracts','evidence','components','handoffs','receipts','reviews','renders','output'):(root/d).mkdir(exist_ok=True)
    ref=root/'inputs'/('reference'+image.suffix.lower())
    if image!=ref:shutil.copy2(image,ref)
    skip=skip or {}
    jobs=[]
    if roles is None:roles=category_jobs(category)
    for role in roles.values():
        job=dict(role);job['status']='not_applicable' if role['id'] in skip else 'planned'
        if role['id'] in skip:job['reason']=skip[role['id']]
        job['receipts']=[];jobs.append(job)
    project={'schema_version':VERSION,'name':title or root.name,'created_at':now(),
      'category':category,'source':file_record(root,ref),'runtime':'pure_code',
      'agent_mode':'host_subagents_required','max_parallel_workers':3,
      'coordinates':{'up':'+Y','front':'+Z','units':'meters','ground':'Y=0'},
      'constraints':{'external_modelers':False,'external_3d_generators':False,'network_apis':False,
                     'image_relief_as_final':False,'whole_face_photo_as_geometry':False},
      'quality_claim':'unreviewed','jobs':jobs,'events':[]}
    write_json(root/'forma_project.json',project)
    contract={'schema_version':VERSION,'coordinates':project['coordinates'],
      'reference_sha256':project['source']['sha256'],'landmarks':{},'bones':[],
      'views':{d:{'source':'inferred','confidence':0.0,'notes':'pending','silhouette':[]}
               for d in ('front','back','left','right','top','bottom')},
      'component_interface':'build(context) -> list[mesh_record]','inferences':[],
      'ready':False}
    write_json(root/'contracts/scene.json',contract)
    create_handoffs(root,project)
    return project


def create_handoffs(root,p):
    for job in p['jobs']:
        body=f'''# FORMA / {job['id']}

The project is at `{Path(root).resolve()}`.
Read the source `{p['source']['path']}` and the shared contract `contracts/scene.json` (Y up, +Z front, meters).
Prerequisite tasks are {', '.join(job['depends_on']) or 'none'}.
Write only to `{job['owned_path']}`.

## Task

{job['task']}

## Requirements

1. Examine the source and dependencies. Record inferred features.
2. Produce local code for the part, including vertices, faces, UVs and weights where applicable.
3. Use the standard library, NumPy for arrays and Pillow for image I/O. Avoid third-party modelers, engines, remote generators and network clients.
4. Leave other producers' files unchanged. Send shared landmark revisions to the coordinator.
5. Report actual paths and the real task and worker identifiers. Never invent identifiers.
6. The coordinator records evidence with `forma.py receipt`. Verify execution and visual fidelity separately.
7. Implement rendering and export locally. Render the actual delivered mesh.
'''
        (Path(root)/'handoffs'/f"{job['id']}.md").write_text(body,encoding='utf8')


def audit_code(path):
    issues=[]
    if Path(path).suffix!='.py':return issues
    tree=ast.parse(Path(path).read_text(encoding='utf8'),filename=str(path))
    for node in ast.walk(tree):
        imported=[]
        if isinstance(node,ast.Import):imported=[n.name.split('.')[0] for n in node.names]
        if isinstance(node,ast.ImportFrom):imported=[(node.module or '').split('.')[0]]
        for name in imported:
            if name in FORBIDDEN_IMPORTS:issues.append(f'Incompatible import for local execution: {name}')
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id=='__import__':
            if node.args and isinstance(node.args[0],ast.Constant) and str(node.args[0].value).split('.')[0] in FORBIDDEN_IMPORTS:
                issues.append('Forbidden external dynamic import')
    return issues


def snapshot_dependencies(p,job):
    by_id={j['id']:j for j in p['jobs']}; result={}
    for dep in job['depends_on']:
        dj=by_id[dep]
        if dj['status']=='not_applicable':result[dep]={'not_applicable':dj.get('reason')};continue
        if dj['status'] not in ('implemented','integrated','reviewed'):raise ValueError(f'Unfinished dependency: {dep}')
        receipt=dj.get('latest_receipt')
        if not receipt:raise ValueError(f'Missing dependency receipt: {dep}')
        result[dep]={'receipt_sha256':receipt['sha256'],'receipt_path':receipt['path']}
    return result


def record_receipt(root,data):
    p=load_project(root);job=next((x for x in p['jobs'] if x['id']==data.get('job_id')),None)
    if not job:raise ValueError('Unknown job_id')
    status=data.get('status')
    if status not in ('running','implemented','integrated','reviewed','not_applicable'):raise ValueError('Invalid status')
    if status=='not_applicable':
        if not str(data.get('reason','')).strip():raise ValueError('Supply a specific reason for not_applicable')
        job.update(status=status,reason=data['reason']);p['events'].append({'job':job['id'],'status':status,'at':now()})
        write_json(Path(root)/'forma_project.json',p);return {'job_id':job['id'],'status':status}
    host=str(data.get('host_agent_id','')).strip()
    task=str(data.get('task','')).strip()
    if len(host)<3 or not task:raise ValueError('Supply the actual host_agent_id and completed task')
    if host.lower() in {'placeholder','agent','unknown','pending','none','fake'}:raise ValueError('Generic agent identifier rejected')
    deps=snapshot_dependencies(p,job)
    artifacts=[]
    for item in data.get('artifacts',[]):
        rec=file_record(root,item['path'] if isinstance(item,dict) else item)
        if isinstance(item,dict) and item.get('sha256') and item['sha256']!=rec['sha256']:
            raise ValueError(f"Content differs from declaration: {rec['path']}")
        errors=audit_code(project_path(root,rec['path']))
        if errors:raise ValueError('; '.join(errors))
        artifacts.append(rec)
    if status in ('implemented','integrated','reviewed') and not artifacts:raise ValueError('Completed stages require an existing artifact')
    if status in ('integrated','reviewed') and not data.get('integration_evidence'):
        raise ValueError('Integration requires the assembly command and results')
    integration=None
    if data.get('integration_evidence'):integration=file_record(root,data['integration_evidence'])
    review=None
    if status=='reviewed':
        review=data.get('review') or {}
        reviewer=str(review.get('reviewer_host_agent_id','')).strip()
        if len(reviewer)<3 or reviewer==host:raise ValueError('An independent reviewer is required')
        if review.get('verdict') not in ('pass','revise'):raise ValueError('Review verdict must be pass or revise')
        if not review.get('findings'):raise ValueError('List review findings and remaining limitations')
        evidence=[file_record(root,x) for x in review.get('evidence',[])]
        if not evidence:raise ValueError('Review requires existing images or reports')
        review={**review,'evidence':evidence}
    receipt={'schema_version':VERSION,'job_id':job['id'],'status':status,'host_agent_id':host,
       'task':task,'recorded_at':now(),'reference_sha256':p['source']['sha256'],
       'dependencies':deps,'artifacts':artifacts,'integration_evidence':integration,'review':review}
    seq=len(job['receipts'])+1;rel=f"receipts/{job['id']}_{seq:03d}.json"
    write_json(Path(root)/rel,receipt);rrec=file_record(root,rel)
    job['receipts'].append(rrec);job['latest_receipt']=rrec;job['status']=status
    if review and review['verdict']=='revise':job['status']='implemented';job['revision_required']=True
    else:job.pop('revision_required',None)
    p['events'].append({'job':job['id'],'status':job['status'],'at':now(),'host_agent_id':host})
    write_json(Path(root)/'forma_project.json',p)
    return {'job_id':job['id'],'status':job['status'],'receipt':rrec}


def plan(p):
    by_id={j['id']:j for j in p['jobs']};ready=[];blocked=[]
    for j in p['jobs']:
        if j['status'] not in ('planned','implemented') or (j['status']=='implemented' and not j.get('revision_required')):continue
        deps=[d for d in j['depends_on'] if by_id[d]['status'] not in ('implemented','integrated','reviewed','not_applicable')]
        if deps:blocked.append({'job':j['id'],'waiting_for':deps})
        else:ready.append(j['id'])
    return {'ready':ready,'dispatch_next':ready[:int(p['max_parallel_workers'])],
            'blocked':blocked,'max_parallel_workers':p['max_parallel_workers'],
            'note':'Dispatch with the host subagent tool. This command only plans assignments.'}


def validate(root):
    p=load_project(root);errors=[];warnings=[];producers=set();by_id={j['id']:j for j in p['jobs']}
    def verify(rec,label):
        if not rec:return
        try:
            r=file_record(root,rec['path'])
            if r['sha256']!=rec['sha256']:errors.append(f'File changed after receipt: {label}')
        except (ValueError,FileNotFoundError) as exc:errors.append(str(exc))
    verify(p['source'],'reference')
    for job in p['jobs']:
        if job['status']=='not_applicable':
            if not job.get('reason'):errors.append(f"Missing reason: {job['id']}")
            continue
        if job['status'] in ('planned','running'):warnings.append(f"Pending job: {job['id']}");continue
        latest=job.get('latest_receipt');verify(latest,job['id']+' receipt')
        if not latest:errors.append(f"Missing job receipt: {job['id']}");continue
        receipt=read_json(project_path(root,latest['path']));producers.add(receipt['host_agent_id'])
        for a in receipt['artifacts']:verify(a,job['id']+' '+a['path'])
        verify(receipt.get('integration_evidence'),job['id']+' integration')
        if receipt.get('review'):
            for e in receipt['review'].get('evidence',[]):verify(e,job['id']+' review')
        for dep,snap in receipt['dependencies'].items():
            if 'not_applicable' in snap:continue
            current=by_id[dep].get('latest_receipt',{})
            if current.get('sha256')!=snap['receipt_sha256']:errors.append(f"Dependency changed. Rebuild {job['id']} after {dep}")
        if job.get('revision_required'):warnings.append(f"Review requested corrections: {job['id']}")
    complete=all(j['status'] in ('reviewed','not_applicable') and not j.get('revision_required') for j in p['jobs'])
    if len(producers)<2:warnings.append('No evidence of separate host workers yet')
    if p.get('quality_claim')=='ultrarealistic':errors.append('Counts and receipts cannot establish photorealism')
    return {'valid':not errors,'complete':complete and not errors,'errors':errors,'warnings':warnings,
       'recorded_producer_count':len(producers),'recorded_host_agents':sorted(producers),
       'identity_note':'Receipts track host declarations. External identities are unverified.',
       'visual_quality_verified':False,'visual_quality_note':'Check independent visual review and renders for likeness.'}


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    sub=ap.add_subparsers(dest='command',required=True)
    ini=sub.add_parser('init');ini.add_argument('--project',required=True);ini.add_argument('--image',required=True)
    ini.add_argument('--legacy',action='store_true',help='Legacy 16-role portrait plan')
    ini.add_argument('--category',choices=('subject','portrait','creature','object'),default='subject');ini.add_argument('--name')
    ini.add_argument('--skip',action='append',default=[],metavar='ROLE=REASON');ini.add_argument('--jobs',help='Image-specific JSON job plan')
    for cmd in ('status','plan','validate','handoffs'):
        q=sub.add_parser(cmd);q.add_argument('--project',required=True)
    q=sub.add_parser('receipt');q.add_argument('--project',required=True);q.add_argument('--data',required=True)
    args=ap.parse_args(argv)
    if args.command=='init':
        skip={}
        if args.jobs:roles=custom_roles(args.jobs)
        elif args.legacy:roles=ROLE_MAP
        else:roles=category_jobs(args.category)
        for item in args.skip:
            if '=' not in item:ap.error('--skip requires ROLE=REASON')
            role,reason=item.split('=',1)
            if role not in roles or not reason.strip():ap.error('Invalid role or reason in --skip')
            skip[role]=reason
        p=init_project(args.project,args.image,args.category,args.name,skip,roles)
        out={'project':str(Path(args.project).resolve()),'jobs':len(p['jobs']),'next':plan(p)}
    elif args.command=='receipt':out=record_receipt(args.project,read_json(args.data))
    elif args.command=='validate':out=validate(args.project)
    else:
        p=load_project(args.project)
        if args.command=='plan':out=plan(p)
        elif args.command=='handoffs':create_handoffs(args.project,p);out={'created':len(p['jobs'])}
        else:out={'name':p['name'],'agent_mode':p['agent_mode'],'jobs':[{'id':j['id'],'status':j['status']} for j in p['jobs']], 'next':plan(p)}
    print(json.dumps(out,ensure_ascii=False,indent=2))
    return 2 if args.command=='validate' and not out['valid'] else 0

if __name__=='__main__':
    try:raise SystemExit(main())
    except (ValueError,FileNotFoundError,FileExistsError,KeyError,json.JSONDecodeError) as exc:
        print('FORMA ERROR: '+str(exc),file=sys.stderr);raise SystemExit(2)
