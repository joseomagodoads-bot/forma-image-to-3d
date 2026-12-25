#!/usr/bin/env python3
"""FORMA Studio. Rebuild the authored example or your own edited component set.
This does not estimate a character just by substituting an input photograph.
"""
import argparse,os,sys,subprocess,tempfile,shutil,hashlib,json,math
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
from PIL import Image
D=Path(__file__).resolve().parent
LIB=D.parent/'assets'/'studio'
sys.path[:0]=[str(LIB),str(D)]
from figure import build,head
from skeleton import bind,weights
from uv_cleanup import repair
from code_mesh import compact,validate,write_glb
from scene_io import scene_binary
from inspect_glb import inspect

def record(path,doc):
    path.write_text(json.dumps(doc,ensure_ascii=False,indent=2),encoding='utf8')

def assemble(dest,partial=None,tex=True):
    dest.mkdir(exist_ok=True,parents=True)
    bones=bind()
    record(dest/'pose.json',bones)
    parts,mats,groups=build(partial)
    if tex:
        from weave import apply
        apply(mats,dest/'maps')
    weights(parts,bones)
    uv=repair(parts)
    removed=compact(parts)
    # Handle coincident points at the tips of swept curves after welding or UV splitting.
    for p in parts:
        n=p['normals'];size=np.linalg.norm(n,axis=1)
        if not np.isfinite(n).all():raise ValueError('non-finite normals at '+p['name'])
        bad=size<1e-8
        if bad.any():
            v=p['vertices'];f=p['faces'];a,b,c=v[f].transpose(1,0,2)
            face=np.cross(b-a,c-a);fallback=np.zeros_like(n)
            for i in range(3):fallback[f[:,i]]=face
            n[bad]=fallback[bad]
        n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-30)
    check=validate(parts,bones)
    if check['errors']:raise ValueError(check['errors'])
    glb=dest/'FORMA_V4.glb'
    out=write_glb(parts,bones,mats,glb,generator='FORMA Studio 4 / procedural geometry')
    report=inspect(glb)
    if report['triangles']!=check['triangles']:raise ValueError('Export count differs')
    scene_binary(parts,mats,dest/'model.f3')
    record(dest/'geometry.json',dict(glb=report,bones=out['bones'],components=groups,unused_removed=removed,uv=uv))
    print('GLB',report['triangles'],'triangles,',report['meshes'],'meshes,',report['embedded_images'],'maps',flush=True)
    return parts,mats

from local_stage import Stage, compile_local

def portraits(st,quick):
    s=1 if quick else 2
    st.save('FORMA_V4_Portrait',540*s,720*s,10,2,-.045,1.525,.02,.669,ss=2)
    st.save('FORMA_V4_Full_Body',512*s,848*s,6,5,0,.902,0,2.035,ss=2)
    st.save('FORMA_V4_Face',560*s,570*s,0,3,-.064,1.642,.02,.388,ss=2)
    st.save('FORMA_V4_Sculpt',500*s,650*s,21,3,-.04,1.50,0,.735,1,ss=2)

def orthos(st):
    d=st.dest/'views';d.mkdir(parents=True,exist_ok=True)
    for k,yaw,pitch in [('front',0,0),('back',180,0),('right',90,0),('left',-90,0),('top',0,90),('bottom',0,-90)]:
        frame=(640,640,yaw,pitch,0,.90,0,1.05) if pitch else (570,1080,yaw,pitch,0,.90,0,2.01)
        rgba=st.view(*frame,mode=3,ss=2)
        rgba.putalpha(st.view(*frame,mode=2,ss=2).getchannel(0))
        rgba.save(d/(k+'.png'))


def layers(st,parts,mats):
    from measure import build as guides
    folder=st.dest/'layers';folder.mkdir(exist_ok=True)
    guide=guides({'bones':bind()})
    def render(group,code,clay=False,turns=False):
        scene_binary(group,mats,folder/(code+'.f3'))
        stage=Stage(folder,st.bin,code)
        stage.bake(20)
        stage.save(code,520,920,6,5,0,.9,0,2.035,int(clay),ss=2)
        if turns:
            for k,y,p in [('back',180,0),('left',-90,0),('right',90,0),('top',0,90),('bottom',0,-90),('front',0,0)]:
                shape=(512,512,y,p,0,.90,0,1) if p else (460,900,y,p,0,.90,0,2.0)
                snap=stage.view(*shape)
                snap.putalpha(stage.view(*shape,mode=2).getchannel(0))
                snap.save(folder/(code+'_'+k+'.png'))
        stage.ao.unlink();stage.mesh.unlink()
    render(guide,'01_structure',False,True)
    render([p for p in parts if p['source_module'] in
        ('visage','ocular','smile','torso','arms','hands_v4','legs','pumps','bodice','skirt')],'02_volumes',True)
    render(parts,'03_sculpt',True)
    st.save('layers/04_finish',520,920,6,5,0,.90,0,2.035,ss=2)

def orbit(st,n):
    # A full turn at constant elevation. Single global palette avoids per-frame shifts.
    shots=[]
    for k in range(n):
        shots.append(st.view(432,704,6+360*k/n,5,0,.899,0,2.015,ss=2))
        if k%12==0:print('orbit',k+1,'/',n,flush=True)
    swatch=Image.new('RGB',(216*4,352*3))
    for i in range(12):swatch.paste(shots[i*n//12].resize((216,352)),(i%4*216,i//4*352))
    pal=swatch.quantize(256,method=Image.Quantize.MEDIANCUT)
    frames=[im.quantize(palette=pal,dither=Image.Dither.NONE) for im in shots]
    frames[0].save(st.dest/'FORMA_V4_Turntable.gif',save_all=True,append_images=frames[1:],loop=0,
                   optimize=False,disposal=1,duration=[650]+[max(50,10*round(650/n))]*(n-1))

def main():
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--out',type=Path,default=Path('forma_output'))
    pa.add_argument('--preview',action='store_true',help='Faster proofing renders')
    pa.add_argument('--model-only',action='store_true',help='No C++ compiler needed')
    pa.add_argument('--frames',type=int,default=0,help='GIF frames (e.g. 72)')
    pa.add_argument('--layers',action='store_true')
    pa.add_argument('--orthos',action='store_true')
    pa.add_argument('--samples',type=int)
    args=pa.parse_args()
    if args.frames and not 12<=args.frames<=240:pa.error('Use 12 to 240 frames or zero')
    dest=args.out.resolve()
    parts,mats=assemble(dest)
    if args.model_only:return
    with tempfile.TemporaryDirectory() as temp:
        st=Stage(dest,compile_local(Path(temp)))
        st.bake(args.samples or (24 if args.preview else 96))
        portraits(st,args.preview)
        if args.orthos:orthos(st)
        if args.layers:layers(st,parts,mats)
        if args.frames:orbit(st,args.frames)

if __name__=='__main__':main()
