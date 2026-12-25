"""Compile the host's visual reading into metric anchors, regions, swatches and routing.
No service, generated code evaluation, background removal or content classifier.
"""
import argparse,json,hashlib,re
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from reference import Calibrated

def require(ok,msg):
    if not ok: raise ValueError(msg)

def prepare(image,plan,out):
    raw=Path(image).read_bytes()
    sha=hashlib.sha256(raw).hexdigest()
    with Image.open(image) as src:
        im=ImageOps.exif_transpose(src).convert('RGBA')
    w,h=im.size
    require(plan.get('reference_sha256')==sha and plan.get('size')==[w,h],'Reference hash or oriented image dimensions differ')
    kind=plan['category']
    require(kind in ('object','portrait','creature','subject'),'Invalid category')
    cam=plan['camera']
    require(np.isfinite(list(map(float,[cam[k] for k in ('cx','floor','pitch','scale')]))).all(),'Invalid camera')
    cal=Calibrated(*(float(cam[k]) for k in ('cx','floor','pitch','scale')))
    def point(row,n=3):
        a=np.asarray(row,float)
        require(a.shape==(n,) and np.isfinite(a).all() and 0<=a[0]<w and 0<=a[1]<h,'Invalid point '+str(row))
        return a
    def ident(s):
        require(isinstance(s,str) and re.fullmatch('[A-Za-z][0-9A-Za-z_]{0,62}',s),'Invalid ID')
        return s
    points={ident(k):point(a) for k,a in plan['anchors'].items()}
    require(len(points)>=2,'At least two landmarks are required')
    layers={}
    board=im.convert('RGB')
    pen=ImageDraw.Draw(board)
    for i,entry in enumerate(plan['parts']):
        name=ident(entry['id'])
        parent=entry.get('parent')
        require(name not in layers and (parent in layers if i else parent is None),'Duplicate part, disconnected part or missing parent')
        role=entry['role']
        require(role in ('volume','shell','strand','mark','void','joint') and (i or role=='volume'),'Incompatible part role')
        keys=entry['anchors']
        require(keys and all(k in points for k in keys),'Missing or unknown part landmarks')
        require(bool(entry.get('hidden','').strip()) and bool(entry.get('test','').strip()),'Describe the inferred geometry and its visual check')
        x0,y0,x1,y1=entry['box']
        point([x0,y0],2);point([x1,y1],2)
        require(x0<x1 and y0<y1,'Invalid box bounds')
        rgb=None
        if 'sample' in entry:
            x,y=map(int,point(entry['sample'],2))
            require(x0<=x<=x1 and y0<=y<=y1,'Color sample outside the region')
            a=np.asarray(im.crop((max(x-3,0),max(y-3,0),min(w,x+4),min(h,y+4))))
            rgb=a[a[:,:,3]>127,:3]
            require(len(rgb)>0,'Empty color sample')
            rgb='#%02x%02x%02x'%tuple(np.median(rgb,axis=0).astype(int))
        col=['#ffe66a','#68f7ea','#ff8a6b','#c6e382','#86c5ff','#ffd4e4'][i%6]
        pen.rectangle(entry['box'],outline=col,width=max(1,w//520))
        pen.text((x0+4,y0+3),name,fill=col,stroke_width=1,stroke_fill='#141414')
        layers[name]=dict(entry,measured_rgb=rgb,cut=(role=='void'))
    method=plan.get('method','parts')
    require(method in ('medial','turned','hollow','parts'),'Invalid method')
    require(method=='parts' or (kind=='object' and len(layers)==1),'A composite subject requires the parts method')
    if kind!='object': require(len(layers)>1,'Provide separate layers for this subject')
    for p in points.values():
        x,y=p[:2];pen.ellipse((x-3,y-3,x+3,y+3),fill='#fffffb',outline='#111111')
    compiled=dict(schema='forma.reading.1',reference_sha256=sha,size=[w,h],category=kind,method=method,
        camera=cam,anchors={k:a.tolist() for k,a in points.items()},
        world={k:cal.world(a).tolist() for k,a in points.items()},layers=layers)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    board.save(out/'regions.png')
    (out/'reading.json').write_text(json.dumps(compiled,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    return compiled

def check_modules(reading,modules):
    ids=set(modules)
    for k,p in reading['layers'].items():
        if not p.get('modules') or set(p['modules'])-ids:
            raise ValueError('No active geometry module for '+k)

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for k in ('image','plan','out'):ap.add_argument('--'+k,type=Path,required=True)
    opt=ap.parse_args()
    data=prepare(opt.image,json.loads(opt.plan.read_text(encoding='utf8')),opt.out)
    print(data['method'],len(data['layers']),len(data['anchors']))
