#!/usr/bin/env python3
"""Local tests for two inputs and their image, contract and manifest bindings.

Run python workflow.py [skill_directory] [report_file]
Temporary synthetic samples. No agents or receipts are created.
"""
import hashlib, json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
SKILL=Path(sys.argv[1] if len(sys.argv)>1 else HERE.parent).resolve()
REPORT=Path(sys.argv[2]) if len(sys.argv)>2 else Path.cwd()/'workflow.json'
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    return json.loads(path.read_text(encoding='utf8'))
def save(path,x):
    path.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n',encoding='utf8')

MODULE="""from code_mesh import mesh
def build(ctx):
    m=ctx['scene']['landmarks']
    return [mesh('Pyramid', [m[k] for k in ('A','B','C','D','T')],
        [(0,1,2),(2,3,0),(1,0,4),(2,1,4),(3,2,4),(0,3,4)], 'clay','root',
        [(0,0),(1,0),(1,1),(0,1),(.5,.5)])]
"""

def verify(tmp):
    report={'scope':'Synthetic integration fixtures. Agents and visual likeness are outside this test.',
            'plans':{},'checks':{},'scripts':{}}
    def run(script,*args,expect=True):
        path=SKILL/'scripts'/(script+'.py')
        report['scripts'][script]=digest(path)
        r=subprocess.run([sys.executable,'-B',str(path),*map(str,args)],cwd=tmp,
           env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2'),
           capture_output=True,text=True,timeout=60)
        if expect and r.returncode:
            raise RuntimeError(r.stderr)
        return r
    def check(key,ok,info=None):
        report['checks'][key]=dict(ok=bool(ok),detail=info)
    def cli(key,script,*args,success):
        r=run(script,*args,expect=False)
        msg=r.stderr.strip().splitlines()
        if not msg and r.returncode:
            msg=json.loads(r.stdout).get('errors',[])
        check(key,(r.returncode==0)==success and (success or not msg or not msg[-1].startswith(('KeyError:','AttributeError:','IndexError:','TypeError:'))),
            dict(expected='success' if success else 'rejection',exit=r.returncode,
                 diagnostic=msg[-1].replace(str(tmp),'PROJECT') if msg else None))
        return not r.returncode
    def build(key,success=False):
        return cli(key,'generate_project','--project',obj,success=success)

    obj,portrait=tmp/'object',tmp/'portrait'
    y,x=np.indices((128,128))
    mask=(y>=16)&(y<=112)&(abs(x-64)<=(y-16)/2)
    face=((x-64)/38)**2+((y-61)/47)**2<1
    for p,shape,color in [(obj,mask,[189,92,52,255]),(portrait,face,[245,188,130,255])]:
        pic=np.zeros((128,128,4),dtype=np.uint8)
        pic[shape]=color
        if p==portrait:
            pic[((x-49)**2+(y-51)**2<15)|((x-79)**2+(y-51)**2<15)|
                ((abs(y-83)<2)&(abs(x-64)<12))]=[65,42,38,255]
        image=tmp/(p.name+'-source')/'sample.png'
        image.parent.mkdir()
        Image.fromarray(pic).save(image)
        outcome=json.loads(run('forma','init','--category',p.name,'--image',image,'--project',p).stdout)
        plan=json.loads(run('forma','plan','--project',p).stdout)
        data=read(p/'forma_project.json')
        jobs=[i['id'] for i in data['jobs']]
        report['plans'][p.name]=dict(count=len(jobs),jobs=jobs,first=plan['dispatch_next'],sha256=digest(image))
        check('plan_'+p.name,len(jobs)==(9 if p==obj else 30) and plan==outcome['next'] and
            len(set(jobs))==len(jobs) and 0<len(plan['dispatch_next'])<=3 and
            all((p/'handoffs'/(j+'.md')).is_file() for j in jobs) and
            digest(p/data['source']['path'])==data['source']['sha256']==digest(image))
        check('pending_'+p.name,not json.loads(run('forma','validate','--project',p).stdout)['complete'])

    a=obj/'inputs/reference.png'
    b=portrait/'inputs/reference.png'
    r=tmp/'direct'
    run('reconstruct','--subject-category','object','--image',a,'--out',r,'--samples',72)
    basic=read(r/'audit.json')
    check('direct_source',basic['input_sha256']==digest(a),basic['geometry']['triangles'])
    cli('direct_audit','audit_studio',r,r/'check.json',success=True)
    scene=obj/'contracts/scene.json'
    runtime=obj/'contracts/runtime.json'
    bone=[dict(name='root',parent=None,position=[0,0,0])]
    cfg=dict(reference_sha256=digest(a),bones=bone,materials={'clay':dict(color='#bd5c34')},
        components=[dict(id='volume',path='components/volume.py')])
    save(runtime,cfg)
    (obj/'components/volume.py').write_text(MODULE,encoding='utf8')
    build('reject_unready')
    sc=read(scene)
    sc.update(ready=True,bones=bone,landmarks=dict(A=[-.5,0,.5],B=[.5,0,.5],C=[.5,0,-.5],D=[-.5,0,-.5],T=[0,1,0]),
              inferences=['Square base with equal depth and width.'])
    sc['views']['front'].update(source='observed',confidence=1.,notes='Symmetric triangle, 96 pixels high.')
    save(scene,sc)
    cli('valid_contract','validate_contract',scene,success=True)
    # Contract + image + visual plan + producer must refer to the same project.
    src=obj/'contracts/plan.json'
    pl=dict(reference_sha256=digest(a),size=[128,128],category='object',method='parts',
        camera=dict(cx=64,floor=112,pitch=0,scale=1/96),
        anchors=dict(apex=[64,16,0],base=[64,112,0]),
        parts=[dict(id='body',parent=None,anchors=['apex','base'],role='volume',modules=['volume'],
          box=[16,16,112,112],test='triangular outline',hidden='estimated square')])
    cfg['visual_plan']='contracts/plan.json'
    save(runtime,cfg)
    save(src,pl)
    build('visual_plan',True)
    pl['parts'][0]['modules']=['unknown']
    save(src,pl)
    build('reject_missing_producer')
    del cfg['visual_plan']
    save(runtime,cfg)
    out=obj/'output'
    if build('build_control',True):
        glb=digest(out/'model.glb')
        check('report_has_source',digest(a)==read(out/'build_report.json').get('reference_sha256'))
        cli('generated_audit','audit_studio',out,tmp/'check.json',success=True)
        cli('generated_inspect','inspect_glb',out/'model.glb',success=True)
    else:
        glb=None

    original=a.read_bytes()
    a.write_bytes(b.read_bytes())
    cli('validation_rejects_swapped_source','forma','validate','--project',obj,success=False)
    build('reject_swapped_source')
    a.write_bytes(original)
    save(scene,dict(sc,reference_sha256=digest(b)))
    build('reject_wrong_scene')
    save(scene,sc)
    save(runtime,dict(cfg,reference_sha256=digest(b)))
    build('reject_wrong_manifest')
    save(runtime,cfg)
    save(scene,dict(sc,coordinates=dict(sc['coordinates'],up='+X')))
    cli('validator_rejects_wrong_axis','validate_contract',scene,success=False)
    build('executor_rejects_wrong_axis')
    save(scene,sc)
    meta=obj/'forma_project.json'
    meta.rename(obj/'backup.json')
    save(runtime,dict(cfg,reference_sha256=digest(b),context={'scene':sc}))
    build('reject_orphan_bound_manifest')
    (obj/'backup.json').rename(meta)
    save(runtime,cfg)
    if build('rebuild_after_restore',True):
        check('deterministic_after_restore',digest(out/'model.glb')==glb,glb)

    save(runtime,dict(cfg,filename='test_pyramid.glb',materials={'clay':dict(color='#bd5c34',roughness=.31,metallic=.2,opacity=.68)}))
    if build('build_with_custom_filename',True):
        cli('audit_named_glb_translucent','audit_studio',out,tmp/'check-named.json',success=True)
        check('audited_named_glb',read(tmp/'check-named.json').get('glb_sha256')==digest(out/'test_pyramid.glb') if (tmp/'check-named.json').exists() else False)
    custom=tmp/'jobs.json'
    rows=[dict(id='shape',task='Measure pyramid outline',depends_on=[],owned_path='evidence/shape.json'),
          dict(id='shell',task='Build four faces and the base',depends_on=['shape'],owned_path='components/shell.py')]
    save(custom,rows)
    def testjobs(name,good):
        cli(name,'forma','init','--jobs',custom,'--project',tmp/name,'--image',a,success=good)
    testjobs('custom_valid',True)
    rows[0]['depends_on']=['shell']
    save(custom,rows)
    testjobs('custom_cycle',False)
    rows[0]['depends_on']=[]
    rows[0]['owned_path']=rows[1]['owned_path']
    save(custom,rows)
    testjobs('custom_duplicate_ownership',False)
    for script in ('reference','code_mesh','scene_io'):
        report['scripts'][script]=digest(SKILL/'scripts'/(script+'.py'))
    report['scripts']['studio-jobs']=digest(SKILL/'references/studio-jobs.json')
    report['failed']=[k for k,v in report['checks'].items() if not v['ok']]
    report['passed']=len(report['checks'])-len(report['failed'])
    return report

if __name__=='__main__':
    with tempfile.TemporaryDirectory(prefix='flow-',dir=REPORT.resolve().parent) as directory:
        result=verify(Path(directory))
    save(REPORT,result)
    print('Passed tests:',result['passed'],'Failures:',result['failed'])
    sys.exit(1 if result['failed'] else 0)
