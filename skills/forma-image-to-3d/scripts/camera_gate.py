"""Camera-first evidence from rigid edges, independent of the draft mesh."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

AXES=('width','height','depth')
ROLES={'shape','material','surface_mark'}
CONSTRUCTION={'shape':{'mesh','cavity'},'material':{'pbr_layers'},'surface_mark':{'uv','decal'}}

def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def check_plan(im,plan):
    w,h=im.size
    if list(im.size)!=plan.get('size'):raise ValueError('Source dimensions differ.')
    def check_point(p):
        v=np.array(p,float)
        if v.shape!=(2,) or not np.isfinite(v).all() or not np.all((v>=0)&(v<[w,h])):
            raise ValueError('A source point is outside the image.')
        return v
    lines={};ids=set()
    for label in AXES:
        seq=[]
        for r in plan['rigid_axes'][label]:
            if r['id'] in ids:raise ValueError('Duplicate image edge.')
            ids.add(r['id'])
            if r['phase'] not in ('fit','check') or not r.get('on').strip():
                raise ValueError('Give each edge an independent source feature and role.')
            a,b=map(check_point,r['segment_px'])
            if np.linalg.norm(b-a)<.013*max(im.size):raise ValueError('Edge is too short to be stable.')
            seq.append((r,a,b))
        if sum(r['phase']=='fit' for r,a,b in seq)<2 or not any(r['phase']=='check' for r,a,b in seq):
            raise ValueError('Each axis needs two measured edges and an independent check edge.')
        if len({tuple(sorted((tuple(a),tuple(b)))) for r,a,b in seq})!=len(seq):
            raise ValueError('Repeated segment cannot be held-out evidence.')
        lines[label]=seq
    roles=set()
    for r in plan['regions']:
        if r['id'] in ids:raise ValueError('Duplicate source observation.')
        ids.add(r['id'])
        role=r['role']; roles.add(role)
        if role not in ROLES or r['construction'] not in CONSTRUCTION[role] or not r.get('keep').strip():
            raise ValueError('Invalid region, evidence, or construction. A surface mark cannot create a hole.')
        a,b=map(check_point,r['box_px'])
        if not np.all(a+2<b):raise ValueError('Region crop must have area.')
        if role=='material' and not all(r.get(k,'').strip() for k in ('albedo','roughness','relief')):
            raise ValueError('Keep material color, roughness and relief separate.')
    absent=plan.get('absent_roles',{})
    if set(absent)-ROLES or any(not v.strip() for v in absent.values()) or set(absent)&roles or roles|set(absent)!=ROLES or 'shape' not in roles:
        raise ValueError('Cover shape, materials and markings, or document categories absent in this image.')
    return lines

def infer(image,plan,out,orthographic_candidate=None):
    sha=file_hash(image)
    if sha!=plan.get('source_sha256'):raise ValueError('Use the original image behind the annotations.')
    with Image.open(image) as f:im=ImageOps.exif_transpose(f).convert('RGB')
    lines=check_plan(im,plan); size=np.array(im.size,float); center=size*.5; diag=np.linalg.norm(size)
    def inorm(x):return (x-center)/diag
    vp={}; edge_results=[]; why=[]
    for k,seq in lines.items():
        rows=[]
        for r,a,b in seq:
            if r['phase']!='fit': continue
            line=np.cross([*inorm(a),1],[*inorm(b),1]); rows.append(line/np.linalg.norm(line[:2]))
        _,sv,v=np.linalg.svd(rows,full_matrices=True)
        if sv[-1]<1e-5:raise ValueError('Fit segments are coincident: '+k)
        q=v[-1];vp[k]=q
        for r,a,b in seq:
            ar,br=inorm(a),inorm(b); direction=br-ar; toward=q[:2]-q[2]*(ar+br)/2
            den=np.linalg.norm(direction)*np.linalg.norm(toward)
            err=float(np.degrees(np.arcsin(np.clip(abs(np.linalg.det([direction,toward]))/max(1e-12,den),0,1))))
            if den<1e-10:err=90.
            threshold=2.0 if r['phase']=='check' else 2.6
            edge_results.append(dict(id=r['id'],axis=k,phase=r['phase'],angle_error_deg=err,passed=err<=threshold))
            if err>threshold:why.append('Edge direction mismatch: '+r['id'])
    estimates=[]
    for a,b in itertools.combinations(vp.values(),2):
        if abs(a[2]*b[2])<1e-5:continue
        estimates.append(float(-np.dot(a[:2],b[:2])/(a[2]*b[2])))
    focal=None; dots=[]
    if len(estimates)<2 or any(x<=0 or not np.isfinite(x) for x in estimates):
        why.append('Cannot jointly prove perspective and focal length using these axes.')
    else:
        focal=float(np.sqrt(np.median(estimates)))
        if not .22<=focal<=4.0:
            why.append('Focal length is outside the supported range.')
        vectors=[np.array([q[0],q[1],q[2]*focal]) for q in vp.values()]
        vectors=[q/np.linalg.norm(q) for q in vectors]
        dots=[abs(float(a@b)) for a,b in itertools.combinations(vectors,2)]
        if max(dots)>.12:why.append('The three photographed edge families are not sufficiently orthogonal under one pinhole camera.')
    old=None
    if orthographic_candidate is not None:
        from align_reference import project_basis
        r,u,_=project_basis(*[orthographic_candidate.get(k,0) for k in ('yaw','pitch','roll')])
        old=[]
        for i,(key,seq) in enumerate(lines.items()):
            p=np.array([r[i],-u[i]])
            for rec,a,b in seq:
                d=b-a; denom=np.linalg.norm(p)*np.linalg.norm(d)
                e=90. if denom<1e-9 else float(np.degrees(np.arcsin(np.clip(abs(np.linalg.det([d,p]))/denom,0,1))))
                old.append(dict(id=rec['id'],axis=key,phase=rec['phase'],angle_error_deg=e,reject=e>4))
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    pen=ImageDraw.Draw(im)
    for seq,color in zip(lines.values(),('#ffad53','#66dcff','#bd9eff')):
        for a,p,q in seq:
            pts=[tuple(p),tuple(q)]
            pen.line(pts,fill=color,width=max(2,im.width//390))
            if a['phase']=='check':pen.text(tuple(p),a['id'],fill=color,stroke_width=2,stroke_fill='black')
    im.save(out/'source-axes.png')
    report=dict(source_sha256=sha,status='camera_evidence_passed' if not why else 'camera_blocked',
        reasons=why,model='pinhole hypothesis, centered principal point; does not establish absolute camera position',
        focal_px=(focal*diag if focal is not None else None),orthogonality_residuals=dots,edges=edge_results,
        homogeneous_vanishing_points_normalized={k:q.tolist() for k,q in vp.items()},
        next_stage='geometry review' if not why else 'verify source edges and perspective before geometry or texture review',
        regions=plan['regions'],orthographic_comparison=old)
    (out/'camera-evidence.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    tiles=out/'studies';tiles.mkdir(exist_ok=True)
    with Image.open(image) as f:
        ref=ImageOps.exif_transpose(f).convert('RGB')
        for i,r in enumerate(plan['regions']):
            a,b=r['box_px'];ref.crop([*a,*b]).save(tiles/f'{i+1:02}_{r["role"]}.png')
    return report

def examine_perspective_candidate(image,plan,candidate):
    """Check a proposed pinhole orientation against sightlines, not mesh points."""
    from align_reference import project_basis
    with Image.open(image) as src: im=ImageOps.exif_transpose(src).convert('RGB')
    groups=check_plan(im,plan)
    center=np.array(im.size)*.5
    focal=float(candidate['focal_px']);distance=float(candidate['distance'])
    if not (np.isfinite(focal) and np.isfinite(distance) and focal>0 and distance>0):
        raise ValueError('The perspective focal length and distance must be positive.')
    r,u,f=project_basis(*[candidate.get(k,0) for k in ('yaw','pitch','roll')])
    errors=[]
    for i,key in enumerate(AXES):
        for meta,a,b in groups[key]:
            direction=b-a
            ray=np.array([r[i],-u[i]])*focal+f[i]*((a+b)*.5-center)
            den=np.linalg.norm(direction)*np.linalg.norm(ray)
            e=90. if den<1e-9 else float(np.degrees(np.arcsin(np.clip(abs(np.linalg.det([direction,ray]))/den,0,1))))
            errors.append(dict(id=meta['id'],angle_error_deg=e,passed=e<=3))
    return dict(edge_checks=errors,passed=all(q['passed'] for q in errors),
                notice='Orientation only; validate absolute position and fit in the shaded and clay renders.')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('image','plan','out'):p.add_argument('--'+k,required=True,type=Path)
    p.add_argument('--candidate',type=Path,help='Previous alignment.json for a directional cross-check.');
    p.add_argument('--strict',action='store_true');a=p.parse_args()
    c=json.loads(a.candidate.read_text())['camera'] if a.candidate else None
    q=infer(a.image,json.loads(a.plan.read_text()),a.out,c)
    print(json.dumps({k:q[k] for k in ('status','reasons','focal_px')},indent=2))
    if a.strict and q['status']!='camera_evidence_passed':raise SystemExit(2)
