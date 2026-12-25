"""Camera-first contract: independent axes, held-out direction, and material separation."""
import copy,json,sys,tempfile
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from align_reference import project_basis
from camera_gate import infer,file_hash,examine_perspective_candidate

with tempfile.TemporaryDirectory() as t:
    p=Path(t);photo=p/'photo.png';Image.new('RGB',(1400,1000),'#e7e7e7').save(photo)
    r,u,f=project_basis(-33,22,4)
    def q(a):
        a=np.asarray(a)
        return (np.array([700,500])+900*np.array([a@r,-a@u])/(4-a@f)).tolist()
    axes={}
    for i,key in enumerate(('width','height','depth')):
        edges=[]
        for j,(x,y) in enumerate([(-.65,-.36),(.42,-.4),(.57,.45)]):
            a=np.zeros(3);a[(i+1)%3]=x;a[(i+2)%3]=y;a[i]=-.75
            b=a.copy();b[i]=.75
            edges.append(dict(id=f'{key}{j}',on=f'cube {key} {j}',phase='fit' if j<2 else 'check',segment_px=[q(a),q(b)]))
        axes[key]=edges
    plan=dict(size=[1400,1000],source_sha256=file_hash(photo),rigid_axes=axes,
              absent_roles={'surface_mark':'The synthetic source has no graphic.'},
              regions=[dict(id='walls',role='shape',construction='mesh',box_px=[[400,250],[900,650]],keep='right-angled edges'),
                       dict(id='paint',role='material',construction='pbr_layers',box_px=[[410,260],[450,310]],
                            keep='matte finish',albedo='gray',roughness='matte',relief='none')])
    good=infer(photo,plan,p/'good',{'yaw':0,'pitch':5,'roll':0})
    assert good['status']=='camera_evidence_passed',good
    assert abs(good['focal_px']-900)<.01,good
    assert any(x['axis']=='depth' and x['reject'] for x in good['orthographic_comparison'])
    assert examine_perspective_candidate(photo,plan,dict(yaw=-33,pitch=22,roll=4,focal_px=900,distance=4))['passed']
    assert not examine_perspective_candidate(photo,plan,dict(yaw=-3,pitch=6,focal_px=900,distance=4))['passed']
    bad=copy.deepcopy(plan);bad['rigid_axes']['depth'][2]['segment_px'][1][1]+=105
    badr=infer(photo,bad,p/'bad')
    assert badr['status']=='camera_blocked' and any('depth2' in x for x in badr['reasons'])
    bad=copy.deepcopy(plan);bad['absent_roles']={};bad['regions'].append(
        dict(id='bad-mark',role='surface_mark',construction='cavity',box_px=[[750,400],[770,445]],keep='Printed number.'))
    try:infer(photo,bad,p/'bad-role')
    except ValueError as e:assert 'mark cannot create a hole' in str(e)
    else:raise AssertionError('A decorative mark must not become a cavity.')
print('Camera gate: known focal recovered, wrong candidate rejected, independent edge protected, mark cannot become a hole.')
