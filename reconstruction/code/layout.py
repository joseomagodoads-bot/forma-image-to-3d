"""Articulated pose guide for Brazil 10. Depth and hidden contours inferred.
L and R follow screen coordinates. The head pivots midway between the ears.
"""
from pose import world, PITCH, S
from pathlib import Path
import numpy as np
from loom import oval, smooth, sweep
from code_mesh import normals
from scene_io import scene_binary
from local_stage import Stage


def joints():
    return [
        ('root',None,(491,1652,0)),
        ('hips','root',(460,771,0)),
        ('spine','hips',(493,605,0)),
        ('chest','spine',(519,451,0)),
        ('neck','chest',(521,303,5)),
        ('head','neck',(502,222.5,16)),
        ('arm_L','chest',(393,392,-6)),
        ('forearm_L','arm_L',(357,622,1)),
        ('hand_L','forearm_L',(266,843,52)),
        ('thigh_L','hips',(368,804,-18)),
        ('shin_L','thigh_L',(412,1173,-15)),
        ('foot_L','shin_L',(469,1571,54)),
        ('toe_L','foot_L',(482,1722,240)),
        ('arm_R','chest',(640,380,-14)),
        ('forearm_R','arm_R',(709,474,165)),
        ('hand_R','forearm_R',(654,330,110)),
        ('thigh_R','hips',(543,803,23)),
        ('shin_R','thigh_R',(476,1174,118)),
        ('foot_R','shin_R',(600,1488,-69)),
        ('toe_R','foot_R',(567,1650,72)),
    ]


def bind():
    return [dict(name=k,parent=par,position=world(pos).tolist()) for k,par,pos in joints()]


def mannequin():
    j={k:np.array(pos,dtype=float) for k,_,pos in joints()}
    shapes=[]
    def section(name,rows,bone):
        q=smooth(rows,5)
        shapes.append(sweep(name,q[:,:3],q[:,3],'ivory',bone,sides=28,depth=q[:,4]))
    def ball(name,center,radii,bone,mat='ivory'):
        shapes.append(oval(name,center,radii,mat,bone))
    ball('Skull',[482,170,1],[96,120,98],'head')
    a=np.radians(22)
    v=shapes[-1]['vertices']
    v[:,:2]=(v[:,:2]-[482,170])@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])+[482,170]
    ball('Jaw',[501,234,53],[68,60,61],'head')
    ball('Nose',[485,233,114],[9,10,11],'head','mark')
    for side,ear in [('L',[432,243,16]),('R',[572,202,16])]:
        ball('Ear_'+side,ear,[13,21,12],'head')
    section('Neck',[(*j['head'],35,36),(*j['neck'],42,40),(522,380,0,50,45)],'neck')
    section('Torso',[(522,333,-3,54,46),(520,380,-5,124,83),
                     (*j['chest'],130,92),(505,526,0,109,81),
                     (*j['spine'],91,72),(475,690,0,121,88),(*j['hips'],151,100)],'spine')
    ball('Pelvis',j['hips'],[154,111,102],'hips')
    for side in ('L','R'):
        A,E,W,H,Knee,F,T=[j[k+'_'+side] for k in ('arm','forearm','hand','thigh','shin','foot','toe')]
        e,w,k,f=(29,16,50,30) if side=='L' else (37,21,54,34)
        def limb(name,bone,start,end,profile):
            section(name+'_'+side,[(*(start+(end-start)*u),rx,rz) for u,rx,rz in profile],bone+'_'+side)
        limb('Clavicle','arm',np.array([520,380,0]),A,[(0,42,47),(1,39,42)])
        limb('UpperArm','arm',A,E,[(0,41,43),(.4,37,40),(1,e,e)])
        limb('Forearm','forearm',E,W,[(0,e,e),(.25,e+1,e+1),(.78,w+3,w+4),(1,w,w)])
        limb('Thigh','thigh',H,Knee,[(0,81,90),(.24,82,88),(.69,61,67),(1,k,k)])
        limb('Calf','shin',Knee,F,[(0,k,k),(.38,51,57),(.77,34,36),(1,f,f+3)])
        for bone,r in zip(('arm','forearm','hand','shin','foot'),(42,e,w,k,f)):
            key=bone+'_'+side
            ball('Pivot_'+key,j[key],[r+1]*3,key,'mark')
    section('LowHand',[(*j['hand_L'],16,16),(260,906,60,24,18),(266,952,65,16,12),(279,983,73,5,5)],'hand_L')
    section('HighHand',[(*j['hand_R'],21,21),(625,267,92,26,18),(636,206,69,14,13),(597,187,48,6,6)],'hand_R')
    section('FlatFoot',[(*j['foot_L'],29,32),(472,1628,91,34,33),(462,1677,176,46,23),(458,1710,233,43,14)],'foot_L')
    section('RaisedFoot',[(*j['foot_R'],34,35),(614,1538,-30,35,32),(608,1591,21,43,23),(598,1635,67,43,14)],'foot_R')
    for side in ('L','R'):
        key='toe_'+side
        ball('Pivot_'+key,j[key],[12,10,12],key,'mark')
    for p in shapes:
        p['vertices']=world(p['vertices']).astype('f')
        p['faces']=p['faces'][:,::-1].copy()
        p['normals']=normals(p['vertices'],p['faces'])
    return shapes


def study(folder,exe):
    dest=Path(folder)
    dest.mkdir(exist_ok=True,parents=True)
    shapes=mannequin()
    scene_binary(shapes,{'ivory':dict(color='#e3d2c9'),'mark':dict(color='#9c798f')},dest/'model.f3')
    st=Stage(dest,exe)
    st.bake(6)
    views={}
    v=np.vstack([p['vertices'] for p in shapes])
    center=(v.min(0)+v.max(0))/2
    for name,yaw,pitch in [('front',0,PITCH),('left',-90,0),('back',180,0),('right',90,0),('top',0,90),('bottom',0,-90)]:
        if name=='front':
            vv=(378,672,yaw,pitch,*world([504,896,0]),1792*S)
        elif abs(pitch)==90:
            vv=(400,400,yaw,pitch,*center,1.16*max(np.ptp(v,axis=0)[[0,2]]))
        else:
            vv=(378,672,yaw,pitch,*center,1.07*np.ptp(v[:,1]))
        out=st.view(*vv,mode=3,ss=2)
        out.putalpha(st.view(*vv,mode=2,ss=2).getchannel(0))
        out.save(dest/(name+'.png'))
        views[name]=dict(source='partially_observed' if name=='front' else 'inferred',confidence=.83 if name=='front' else .25,
                         notes='Front landmarks from the image. Depths, hidden shapes and the raised right heel are estimates.',silhouette=[])
    return views
