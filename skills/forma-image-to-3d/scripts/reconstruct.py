#!/usr/bin/env python3
"""FORMA. Infer a 3D volume from an isolated subject. No template selection."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from PIL import Image, ImageOps
from code_mesh import mesh,normals,write_glb,_linear
from inspect_glb import inspect
from scene_io import scene_binary
from mask_image import segment,MaskError
from medial import envelope,nets,topology
from local_stage import Stage,compile_local

def read(path):
    with Image.open(path) as im:return ImageOps.exif_transpose(im).convert('RGBA')

def profile(path,height):
    """Assume full vertical extent matches and side image +X points to +Z."""
    if not path:return None
    fg,_=segment(read(path))
    yy,xx=np.where(fg)
    x0,x1=xx.min(),xx.max()
    rows=np.unique(yy)
    l=fg[rows].argmax(1); r=fg.shape[1]-fg[rows,::-1].argmax(1)
    ratio=(height-8)/(rows[-1]-rows[0]+1)
    series=[np.interp(np.arange(height)-4,(rows-rows[0])*ratio,a*ratio*.5) for a in (l+r-x0-x1-1,r-l)]
    return np.column_stack(series)

def palette(im,fg,w,h,box,xy,z,smooth_rows=False):
    """Sample in linear light. The unobserved rear uses a smooth row palette."""
    a=np.asarray(im.crop(box).convert('RGB'),dtype='f')/255
    m=fg[box[1]:box[3],box[0]:box[2]].astype('f')
    # Reject the antialiased fringe before resampling (often mixed with a
    # bright JPEG backdrop). Preserve high confidence islands inside fine details.
    for _ in range(max(1,round(min(m.shape)/210))):
        t=np.pad(m,1)
        m=np.minimum.reduce([t[1:-1,1:-1],t[2:,1:-1],t[:-2,1:-1],t[1:-1,2:],t[1:-1,:-2]])
    m=np.maximum(m,.002*fg[box[1]:box[3],box[0]:box[2]].astype('f'))
    def resize(c):
        return np.array(Image.fromarray(c).resize((w,h),Image.Resampling.BOX))
    cov=resize(m)
    colors=np.stack([resize(c*m) for c in _linear(a).astype('f').transpose(2,0,1)],-1)
    # Normalized convolution fills subpixel edge samples without background halo.
    rgb=colors/np.maximum(.0001,cov[...,None])
    rows=colors.sum(1)/np.maximum(.0001,cov.sum(1)[:,None])
    for _ in range(5):
        bad=cov<.50
        s=np.pad(rgb*cov[...,None],((1,1),(1,1),(0,0)))
        t=np.pad(cov,1)
        su=sum(s[i:i+h,j:j+w] for i in range(3) for j in range(3))
        co=sum(t[i:i+h,j:j+w] for i in range(3) for j in range(3))
        rgb[bad]=su[bad]/np.maximum(.0001,co[bad,None])
        cov[bad]=np.minimum(1.,co[bad])
    x,y=(xy-4).clip(0,[w-1.001,h-1.001]).T
    i=x.astype('i');j=y.astype('i');dx=(x-i)[:,None];dy=(y-j)[:,None]
    c=((1-dx)*rgb[j,i]+dx*rgb[j,i+1])*(1-dy)+((1-dx)*rgb[j+1,i]+dx*rgb[j+1,i+1])*dy
    rear=np.clip(-z/(.13*max(w,h)),0,1)[:,None]
    # Keep narrow parts chromatically distinct; do not duplicate front logos.
    unseen=(1-dy)*rows[j]+dy*rows[j+1] if smooth_rows else rows[j]
    return np.clip((c*(1-rear)+unseen*rear)**.88,0,1)

def recover(image,dest,*,mask=None,side=None,samples=156,depth=1.,roughness=.43,
            metallic=0.,form='medial',tolerance=None,render=False,program=None,
            subject_category='object',draft_only=False):
    if subject_category not in {'object','portrait','creature','subject'}:
        raise ValueError('Unknown subject category.')
    if subject_category != 'object' and not draft_only:
        raise ValueError('Compound subject: use the layered visual plan and geometry modules. '
                         'Use --draft-only only for a silhouette diagnostic.')
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    if not 48<=samples<=320 or not .08<=depth<=3:raise ValueError('Use 48 to 320 samples and a depth from 0.08 to 3.')
    if not (0<=roughness<=1 and 0<=metallic<=1):raise ValueError('Material outside [0,1]')
    im=read(image)
    fg,info=segment(im,read(mask).convert('L') if mask else None,tolerance)
    matte=Image.fromarray(np.uint8(fg)*255)
    box=matte.getbbox();matte.save(dest/'mask.png')
    a,b=box[2]-box[0],box[3]-box[1]
    w,h=[max(5,round(t*samples/max(a,b))) for t in (a,b)]
    m=np.pad(np.array(matte.crop(box).resize((w,h),Image.Resampling.BOX))>106,4)
    if not m.any():raise MaskError('Object too thin for this resolution.')
    sec=profile(side,len(m))
    if form in ('hollow','turned'):
        if side or depth!=1:raise ValueError("Use medial to specify a side profile or depth scale.")
        from vessel import vessel,_profile
        elev=float(np.degrees(np.arctan(_profile(m)[4])))
        xyz,f,xy,shade=vessel(m,hollow=form=='hollow')
        c=palette(im,fg,w,h,box,xy,np.where(shade[:,0]<.99,0.,xyz[:,2]),True)
        c=np.clip(c*shade,0,1)
    elif form=='medial':
        elev=0.
        xyz,f=nets(envelope(m),depth,sec)
        c=palette(im,fg,w,h,box,xyz[:,:2],xyz[:,2] if sec is None else xyz[:,2]-sec[xyz[:,1].astype('i'),0])
    else:raise ValueError("Unknown volume type")
    raw=xyz.copy()
    xyz[:,1]*=-1; f=f[:,::-1].copy()
    dims=np.ptp(xyz,axis=0)
    scale=2/dims.max()
    origin=(xyz.min(0)+xyz.max(0))/2
    origin[1]=xyz[:,1].min()
    xyz=(xyz-origin)*scale
    uv=np.clip((raw[:,:2]-3.5)/[w,h],0,1)
    p=mesh('Volume',xyz,f,'Superficie','root',uv,c)
    p['normals']=normals(xyz,f)
    mat={'Superficie':dict(color='#ffffff',roughness=roughness,metallic=metallic,kind=0)}
    model=dest/'model.glb'
    write_glb([p],[],mat,model,generator='FORMA 5 | medial volume')
    checks=inspect(model)
    checks.update(topology(f))
    report={'input_sha256':hashlib.sha256(Path(image).read_bytes()).hexdigest(),
        'subject_category':subject_category,'draft_only':bool(draft_only),
        'segmentation':info,'geometry':checks,'method':form,'source_size':im.size,'lattice':[w,h],
        'side_source':hashlib.sha256(Path(side).read_bytes()).hexdigest() if side else None,
        'camera_elevation':elev,'depth':('revolution' if form!='medial' else depth if not side else 'side envelope'),'scale':float(scale),
        'assumptions':['Orthographic projection','Estimated rear colors by row',
            'Aligned side profile' if side else 'Rounded sections and depth symmetry' if form=='medial' else 'Vertical axis and profile of revolution',
            'Inferred wall thickness and inner floor.' if form=='hollow' else 'Hidden cavities require additional modeling.']}
    scene_binary([p],mat,dest/'model.f3')
    if render:
        st=Stage(dest,program or compile_local(dest));st.bake(32)
        mid=float(dims[1]*scale/2)
        for name,yaw,pitch in [('front',0,0),('side',90,0),('back',180,0),('left',-90,0),('top',0,90),('bottom',0,-90),('quarter',35,19 if form=='hollow' else 10)]:
            st.save(name,580,580,yaw,pitch,0,mid,0,2.38,ss=2)
        st.save('clay',580,580,35,19 if form=='hollow' else 10,0,mid,0,2.38,1,ss=2)
        # Reproject in the exact lattice frame. No stretching to match the source.
        ctr=np.array([(w-1)/2+4,-((h-1)/2+4),0])
        focus=(ctr-origin)*scale
        view=st.view(w+8,h+8,0,elev,*focus,(h+8)*scale,2,ss=3)
        pr=np.array(view.getchannel(0))>127
        report['front_mask_iou']=float((pr&m).sum()/(pr|m).sum())
        view.save(dest/'projected.png')
    (dest/'audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    return report

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--form',choices=['medial','hollow','turned'],default='medial')
    ap.add_argument('--subject-category',choices=['object','portrait','creature','subject'],required=True,
                    help='Declare the subject type after inspecting the input.')
    ap.add_argument('--draft-only',action='store_true',
                    help='Allow a non-final silhouette diagnostic for compound subjects.')
    ap.add_argument('--image',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--mask');ap.add_argument('--side');ap.add_argument('--samples',type=int,default=156)
    ap.add_argument('--depth',type=float,default=1.)
    ap.add_argument('--roughness',type=float,default=.43);ap.add_argument('--metallic',type=float,default=0.)
    ap.add_argument('--tolerance',type=float);ap.add_argument('--render',action='store_true')
    args=vars(ap.parse_args())
    try:print(json.dumps(recover(args.pop('image'),args.pop('out'),**args),indent=2,ensure_ascii=False))
    except (ValueError,OSError) as exc:ap.error(str(exc))
