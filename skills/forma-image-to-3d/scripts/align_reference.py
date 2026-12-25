"""Portable FORMA correction loop: image annotations -> fitted view -> local correction tickets.

A vision-capable host draws landmarks on the actual image; the projector reads the
named components of the exported FORMA GLB. Nothing interprets the photo via API.
"""
import argparse
import hashlib
import itertools
import json
import math
import struct
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def glb_bounds(path):
    raw=Path(path).read_bytes()
    if len(raw)<20 or struct.unpack_from('<4sII',raw)!=(b'glTF',2,len(raw)):
        raise ValueError('Expected a valid GLB 2.0')
    n,kind=struct.unpack_from('<I4s',raw,12)
    if kind!=b'JSON' or 20+n>len(raw):raise ValueError('Missing GLB JSON chunk')
    g=json.loads(raw[20:20+n]); out={}
    # FORMA emits mesh vertices in shared world space. Reject transforms, which
    # would otherwise make accessor bounds register against the wrong frame.
    for node in g.get('nodes',[]):
        if 'mesh' in node and any(k in node for k in ('matrix','rotation','translation','scale')):
            raise ValueError('Bake mesh-node transforms before calibration.')
        if 'children' in node and any('mesh' in g['nodes'][i] for i in node['children']):
            raise ValueError('Expected flat FORMA mesh nodes.')
    for mesh in g['meshes']:
        name=mesh['name']; lo=[];hi=[]
        if name in out:raise ValueError('Duplicate mesh name: '+name)
        for p in mesh['primitives']:
            a=g['accessors'][p['attributes']['POSITION']]
            lo.append(a['min']);hi.append(a['max'])
        out[name]=(np.min(lo,axis=0),np.max(hi,axis=0))
    return out

def project_basis(yaw,pitch,roll=0):
    y,p,r=np.deg2rad([yaw,pitch,roll])
    f=np.array([np.sin(y)*np.cos(p),np.sin(p),np.cos(y)*np.cos(p)])
    a=np.array([np.cos(y),0.,-np.sin(y)])
    right=a*np.cos(r)+np.cross(f,a)*np.sin(r)
    up=np.cross(f,right)
    return right,up,f

def calibration(xs,ys,w,shape,yaw,pitch,roll):
    right,up,f=project_basis(yaw,pitch,roll)
    xy=xs@np.array([right,-up]).T
    avg=lambda v:np.average(v,axis=0,weights=w)
    x0,y0=avg(xy),avg(ys); x,y=xy-x0,ys-y0
    den=(w[:,None]*x*x).sum()
    if den<1e-10:return None
    scale=float((w[:,None]*x*y).sum()/den)
    if scale<=0:return None
    shift=y0-scale*x0
    res=np.linalg.norm(xy*scale+shift-ys,axis=1)
    cx=(shape[0]*.5-shift[0])/scale; cy=(shift[1]-shape[1]*.5)/scale
    center=cx*right+cy*up+float(np.mean(xs@f))*f
    return float(np.sqrt(np.average(res**2,weights=w))),dict(yaw=float(yaw),pitch=float(pitch),roll=float(roll),scale_px_per_m=scale,shift_px=shift.tolist(),center=center.tolist(),extent=shape[1]/scale)

def angles(r,step):
    if len(r)!=2 or not all(math.isfinite(t) for t in r) or not -80<=r[0]<=r[1]<=80:raise ValueError('Bad angle range.')
    return np.linspace(r[0],r[1],max(1,math.ceil((r[1]-r[0])/step)+1))

def align(image,glb,plan,out):
    if plan.get('reference_sha256')!=digest(image):raise ValueError('Source changed; create new image annotations.')
    with Image.open(image) as src: im=ImageOps.exif_transpose(src).convert('RGB')
    shape=im.size
    if list(shape)!=plan['size']:raise ValueError('Reference dimensions or orientation mismatch.')
    anchors=plan['landmarks']; bounds=glb_bounds(glb)
    if not 6<=len(anchors)<=96:raise ValueError('Supply 6–96 image landmarks.')
    seen=set(); rows=[]
    for a in anchors:
        name=a['id']
        if name in seen:raise ValueError('Duplicate landmark: '+name)
        seen.add(name)
        if a['visibility'] not in ('visible','occluded','inferred'):raise ValueError('Unknown visibility for '+name)
        if a['visibility']!='visible':
            if 'pixel' in a:raise ValueError('An inferred or occluded point cannot be a measured pixel.')
            continue
        xy=np.array(a['pixel'],float); weight=float(a.get('confidence',1.0))
        if xy.shape!=(2,) or not np.isfinite(xy).all() or not np.all((xy>=0)&(xy<shape)) or not .05<=weight<=1:raise ValueError('Bad pixel or confidence: '+name)
        if a['role'] not in ('fit','check'):raise ValueError('Bad role: '+name)
        meshes=a['meshes']
        if not meshes or len(set(meshes))!=len(meshes) or set(meshes)-bounds.keys():raise ValueError('Unrecognized mesh group: '+name)
        lo=np.min([bounds[k][0] for k in meshes],axis=0);hi=np.max([bounds[k][1] for k in meshes],axis=0)
        f=np.array(a.get('fraction',[.5,.5,.5]),float)
        if f.shape!=(3,) or not np.isfinite(f).all() or not np.all((f>=0)&(f<=1)):raise ValueError('Bad mesh fraction: '+name)
        tol=float(a['tolerance_px'])
        if not math.isfinite(tol) or not 0<tol<=.10*max(shape):raise ValueError('Bad tolerance: '+name)
        rows.append((a,lo+f*(hi-lo),xy,weight,tol))
    fit=[q for q in rows if q[0]['role']=='fit']; checks=[q for q in rows if q[0]['role']=='check']
    if len(fit)<4 or len(checks)<2:raise ValueError('At least four fit points and two held-out observations are required.')
    fit_groups={m for q in fit for m in q[0]['meshes']}
    if any(fit_groups.intersection(q[0]['meshes']) for q in checks):raise ValueError('Held-out observations need independent mesh groups.')
    x=np.asarray([q[1] for q in fit]);y=np.asarray([q[2] for q in fit]);w=np.asarray([q[3] for q in fit])
    if np.linalg.matrix_rank(y-y.mean(0))<2 or np.linalg.matrix_rank(x-x.mean(0))<2:raise ValueError('Fit points are degenerate.')
    ranges=plan['camera_search']; keys=('yaw','pitch','roll')
    candidate=None
    def search(ranges,hops):
        nonlocal candidate
        for a in itertools.product(*(angles(ranges[k],step) for k,step in zip(keys,hops))):
            c=calibration(x,y,w,shape,*a)
            if c and (candidate is None or c[0]<candidate[0]):candidate=c
    search(ranges,(5,5,4))
    if not candidate:raise ValueError('Camera fit failed.')
    search({k:[max(ranges[k][0],candidate[1][k]-d),min(ranges[k][1],candidate[1][k]+d)] for k,d in zip(keys,(5,5,4))},(1,1,1))
    error,c=candidate
    warnings=['Fitted '+k+' is at the declared search edge: recheck image perspective and landmarks.'
              for k in keys if ranges[k][1]-ranges[k][0]>=5 and
              min(abs(c[k]-t) for t in ranges[k])<.51]
    u,v,_=project_basis(c['yaw'],c['pitch'],c['roll'])
    details=[]; tickets=[]; out=Path(out);out.mkdir(parents=True,exist_ok=True); pen=ImageDraw.Draw(im)
    for a,p,xy,_,tol in rows:
        pred=p@np.array([u,-v]).T*c['scale_px_per_m']+c['shift_px']
        delta=xy-pred; e=float(np.linalg.norm(delta)); ok=e<=tol
        details.append(dict(id=a['id'],role=a['role'],observed=xy.tolist(),projected=pred.tolist(),error_px=e,tolerance_px=tol,passed=bool(ok)))
        if not ok:
            tickets.append(dict(id=a['id'],meshes=a['meshes'],move_in_projection_px=delta.tolist(),error_px=e,
                action='Recheck the shared fit and landmarks.' if a['role']=='fit' else 'Inspect this component, refine its geometry, then rebuild and remeasure under the shared camera.'))
        a0,b0=tuple(xy),tuple(pred); color='#2ceb90' if ok else '#ff7568'
        pen.line((a0,b0),fill=color,width=3)
        for (sx,sy),fill in [(a0,'#ffffff'),(b0,color)]:
            pen.ellipse((sx-5,sy-5,sx+5,sy+5),outline='#14131c',width=2,fill=fill)
        pen.text((xy[0]+8,xy[1]+5),a['id'],fill='white',stroke_width=2,stroke_fill='black')
    im.save(out/'alignment.png')
    report=dict(source_sha256=digest(image),model_sha256=digest(glb),size=list(shape),camera=c,fit_rms_px=error,
        points=details,tickets=tickets,camera_warnings=warnings,
        status='points_within_tolerance' if not tickets and not warnings else 'geometry_review_required',
        notice='An orthographic fit checks marked position only. It cannot validate hidden depth, surface quality or likeness.')
    (out/'alignment.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('image','glb','plan','out'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--strict',action='store_true',help='Exit 2 if a measured point misses its tolerance.')
    a=p.parse_args()
    q=align(a.image,a.glb,json.loads(a.plan.read_text()),a.out)
    print(json.dumps(dict(status=q['status'],fit_rms_px=q['fit_rms_px'],tickets=q['tickets']),indent=2))
    if a.strict and q['status']!='points_within_tolerance':raise SystemExit(2)
