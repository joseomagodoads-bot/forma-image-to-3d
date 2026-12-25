"""Prove registration and rejection of a local, held-out mesh error."""
import copy
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from align_reference import align, digest, project_basis
from code_mesh import mesh,write_glb

points=np.array([(-.7,.4,.2),(.7,.3,.1),(-.6,1.2,-.3),(.7,1.1,.1),
                 (.3,.8,.1),(-.4,.7,.35)])
truth=(20.,15.,3.); right,up,_=project_basis(*truth)
image_xy=points@np.array([right,-up]).T*250+[500,520]

with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp); img=d/'frame.png';g=d/'draft.glb';Image.new('RGB',(1000,1000),'#353545').save(img)
    p=dict(size=[1000,1000],reference_sha256=digest(img),
           camera_search=dict(yaw=[10,30],pitch=[5,25],roll=[-4,8]),
           landmarks=[dict(id=f'p{i}',pixel=q.tolist(),role='fit' if i<4 else 'check',
                           visibility='visible',meshes=[f'cube_{i}'],tolerance_px=3) for i,q in enumerate(image_xy)])
    p['landmarks'].append(dict(id='back',visibility='inferred'))
    def model(error):
        vv=np.asarray([[-1,-1,-1],[1,-1,-1],[0,1,-1],[0,0,1]])*.02
        ff=[(0,2,1),(0,1,3),(1,2,3),(2,0,3)]
        meshes=[mesh(f'cube_{i}',vv+q+([error,0.,0.] if i==5 else [0,0,0]),ff,'m') for i,q in enumerate(points)]
        write_glb(meshes,[],{'m':{'color':'#AAAAAA'}},g)
    model(0);a=align(img,g,p,d/'good')
    assert a['fit_rms_px']<.01 and a['status']=='points_within_tolerance',a
    model(.18);b=align(img,g,p,d/'bad')
    assert b['fit_rms_px']<.01 and b['status']=='geometry_review_required'
    assert [q['id'] for q in b['tickets']]==['p5'] and b['tickets'][0]['error_px']>40
    assert b['camera']==a['camera'], 'Held-out error must not change the fit'
    for key,value in [('reference_sha256','wrong'),('size',[1000,999])]:
        bad=copy.deepcopy(p);bad[key]=value
        try:align(img,g,bad,d/'reject')
        except ValueError:pass
        else:raise AssertionError(key)
    bad=copy.deepcopy(p);bad['landmarks'][-1]['pixel']=[0,0]
    try:align(img,g,bad,d/'reject')
    except ValueError:pass
    else:raise AssertionError('Inferred pixel accepted')
    bad=copy.deepcopy(p);bad['landmarks'][4]['meshes']=['cube_1']
    try:align(img,g,bad,d/'reject')
    except ValueError:pass
    else:raise AssertionError('Fit reused as holdout')
print('6 registration checks passed; a local mesh displacement is isolated without refitting camera.')
