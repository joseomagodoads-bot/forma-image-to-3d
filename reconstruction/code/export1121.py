"""Rebuild the individual study, verify GLB and produce reference-space views."""
from pathlib import Path
import sys,os,json,hashlib,math,subprocess,tempfile,argparse
import numpy as np
from PIL import Image
from atelier import *
from layout import bind
from joint_weights import weights
from weave import apply
from reference import outline, compare
FOLDER=Path(__file__).resolve().parent.parent
SOURCE='6e7dd53e8493f3311024f4611e3b30fcb89404efe9ed4a88e24be60d5a1e7e50'

def assemble(dest):
    dest.mkdir(exist_ok=True,parents=True)
    if READING['reference_sha256']!=SOURCE: raise ValueError('Create a new visual plan for this reference.')
    parts,mats,groups=build()
    names=set()
    for p in parts:
        base=p['name'];counter=1
        while p['name'] in names:
            counter+=1
            p['name']=p['source_module']+'_'+base+'_'+str(counter)
        names.add(p['name'])
    if len(names)!=len(parts):raise ValueError('Duplicate mesh names')
    bones=bind()
    floor=min(float(np.min(p['vertices'][:,1])) for p in parts)
    if abs(floor)>.004:raise ValueError('Ground '+str(floor))
    # Clamp only floating-point residue at the common sole plane.
    for p in parts:
        p['vertices'][:,1]=np.maximum(p['vertices'][:,1],0.)
        size=np.linalg.norm(p['normals'],axis=1)
        if size.min()<.5:
            v=p['vertices'];f=p['faces'];a,b,c=v[f].transpose(1,0,2)
            tmp=np.zeros_like(v)
            for k in range(3):tmp[f[:,k]]=np.cross(b-a,c-a)
            p['normals'][size<.5]=unit(tmp[size<.5])
    apply(mats,dest/'maps')
    weights(parts,bones)
    uv=repair(parts);compact(parts)
    report=validate(parts,bones)
    if report['errors']:raise ValueError(report['errors'])
    glb=dest/'model.glb'
    write_glb(parts,bones,mats,glb,generator='FORMA 5.1 / Kawan / IMG_1121 / layered surface study')
    check=inspect(glb)
    if check['triangles']!=report['triangles']:raise ValueError('Readback mismatch')
    scene_binary(parts,mats,dest/'model.f3')
    print(check,flush=True)
    log={'source_sha256':SOURCE,'model':check,'groups':groups,'bones':bones,
         'uv':uv,'transparent':[k for k,m in mats.items() if m.get('opacity',1)<1],
         'interpretation':'Illustrated reference. Unobserved depths, back design and occluded details inferred.'}
    (dest/'geometry.json').write_text(json.dumps(log,indent=2,ensure_ascii=False))
    import audit_studio as audit
    audit.verify(dest,dest/'exact.json')
    return parts,mats

def save_previews(dest,program,samples,high,frames):
    st=Stage(dest,program)
    if samples:st.bake(samples)
    s=2 if high else 1
    # All previews come from model.f3, verified point-for-point against model.glb.
    calib(st,ss=2).save(dest/'frontal.png')
    alpha=calib(st,mode=2,ss=2).getchannel(0)
    truth=json.loads((FOLDER/'ref'/'measures.json').read_text())
    match=compare(outline(truth),alpha,dest/'silhouette.png')
    (dest/'quality.json').write_text(json.dumps(match,indent=2,ensure_ascii=False))
    print(match,flush=True)
    closeup(st,620*s,728*s,491,342,680,ss=2).save(dest/'portrait.png')
    closeup(st,520*s,600*s,486,203,414,ss=2).save(dest/'face.png')
    st.save('threequarter',540*s,828*s,-27,8,0,.90,0,2.025,ss=2)
    st.save('sculpt',540*s,828*s,31,6,0,.90,0,2.025,1,ss=2)
    for name,yaw,pitch in [('front',0,0),('back',180,0),('left',-90,0),('right',90,0),('top',0,90),('bottom',0,-90)]:
        vv=(720,720,yaw,pitch,0,.90,0,1.09) if abs(pitch)==90 else (650,1130,yaw,pitch,0,.90,0,2.04)
        rgba=st.view(*vv,mode=3,ss=s);rgba.putalpha(st.view(*vv,mode=2,ss=s).getchannel(0))
        rgba.save(dest/(name+'.png'))
    if frames:orbit(st,frames)

def orbit(st,frames):
    out=st.dest/'orbit';out.mkdir(exist_ok=True)
    for i in range(frames):
        a=i*2*np.pi/frames
        pitch=7+(PITCH-7)*max(0,np.cos(a))**3
        view=st.view(540,932,360*i/frames,pitch,0,.898-.053*max(0,np.cos(a))**3,0,1.991,ss=2)
        view.save(out/('%03d.png'%i),compress_level=1)
        if i%10==0:print('frame',i,flush=True)
    frameset=[Image.open(p).convert('RGB').quantize(colors=256,method=Image.Quantize.MEDIANCUT,dither=Image.Dither.NONE) for p in sorted(out.glob('*.png'))[:frames]]
    frameset[0].save(st.dest/'orbit.gif',save_all=True,append_images=frameset[1:],loop=0,duration=70,optimize=False,disposal=1)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,default=Path('output'));ap.add_argument('--samples',type=int,default=48)
    ap.add_argument('--frames',type=int,default=0);ap.add_argument('--previews',action='store_true');ap.add_argument('--high',action='store_true')
    a=ap.parse_args()
    assemble(a.out)
    if a.previews or a.frames:
        with tempfile.TemporaryDirectory() as d:
            save_previews(a.out,compile_local(Path(d)),a.samples,a.high,a.frames)
