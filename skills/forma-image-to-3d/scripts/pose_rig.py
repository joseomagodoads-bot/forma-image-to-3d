"""Authored bind hierarchy, smooth weights, contact fitting and a restrained head pose.

These are editable skin weights, not a production-certified animation rig.
"""
import math
import numpy as np

def smooth(x):
    x=np.clip(x,0,1);return x*x*(3-2*x)

def bones():
    specs=[('root',None,[0,0,0]),('pelvis','root',[0,.88,0]),('spine','pelvis',[0,1.03,0]),
      ('chest','spine',[0,1.24,0]),('neck','chest',[0,1.365,0]),('head','neck',[0,1.58,0]),
      ('upper_arm_L','chest',[-.24,1.29,0]),('upper_arm_R','chest',[.24,1.29,0]),
      ('shoulder_L','chest',[-.23,1.30,0]),('shoulder_R','chest',[.23,1.30,0]),
      ('hair_L','head',[-.17,1.47,-.03]),('hair_R','head',[.17,1.47,-.03])]
    for side,sign in [('L',-1),('R',1)]:
        specs += [('lower_arm_'+side,'upper_arm_'+side,[sign*.299,1.03,.013]),
                  ('hand_'+side,'lower_arm_'+side,[sign*.311,.755,.038]),
                  ('thigh_'+side,'pelvis',[sign*.082,.86,0]),('calf_'+side,'thigh_'+side,[sign*.075,.49,0]),
                  ('foot_'+side,'calf_'+side,[sign*.075,.115,.025])]
    return [{'name':n,'parent':p,'position':v} for n,p,v in specs]

def _front_surface(body,x,y):
    lo=np.zeros_like(x);hi=np.full_like(x,.32)
    for _ in range(25):
        mid=(lo+hi)*.5;p=np.column_stack([x,y,mid]);inside=body.body_field(p)<0
        lo=np.where(inside,mid,lo);hi=np.where(inside,hi,mid)
    return (lo+hi)*.5

def apply(parts,rig,ctx):
    bmap={b['name']:i for i,b in enumerate(rig)};body=ctx.get('body_module');jewelry=ctx.get('jewelry_module');garment=ctx.get('garment_module')
    angle=math.radians(float(ctx.get('head_tilt_degrees',14)));pivot=np.array([0,1.425,-.025])
    rotation=np.array([[math.cos(angle),-math.sin(angle),0],[math.sin(angle),math.cos(angle),0],[0,0,1.]])
    for p in parts:
        v=np.asarray(p['vertices'],float).copy();n=len(v)
        if p['name']=='LowerBody/Inferred_Pelvis_Under_Gown':
            v[:,[0,2]]*=.90;p.pop('normals',None)
        if p['name'].startswith('Garment/') and body is not None and garment is not None:
            select=(v[:,2]>0)&(v[:,1]>.87)
            q=v[select];skin=body.body_front_surface(q[:,0],q[:,1]);base=garment.garment_front_surface(q[:,0],q[:,1])
            displacement=np.where(np.isfinite(skin),np.maximum(0,skin+.0027-base),0)
            v[select,2]+=displacement;p.pop('normals',None)
        # Keep necklace relief/section thickness while fitting its entire path to the revised skin.
        if p['name'].startswith('Jewelry/Necklace') and body is not None and jewelry is not None:
            select=(v[:,2]>0)&(v[:,1]<1.36)
            q=v[select];actual=_front_surface(body,q[:,0],q[:,1]);old=np.array([jewelry._torso_front(x,y) for x,y in q[:,:2]])
            v[select,2]+=actual-old+.001
        joints=np.zeros((n,4),np.uint16);weights=np.zeros((n,4),np.float32)
        bone=p.get('bone','chest');joints[:,0]=bmap[bone];weights[:,0]=1
        if p['name'].startswith('Body/'):
            head=smooth((v[:,1]-1.365)/.14);neck=smooth((v[:,1]-1.315)/.10)*(1-head)
            arms=smooth((np.abs(v[:,0])-.185)/.075)*(1-smooth((v[:,1]-1.28)/.08))
            neck*=1-arms;head*=1-arms
            joints[:,0]=bmap['chest'];joints[:,1]=bmap['neck'];joints[:,2]=bmap['head']
            joints[:,3]=np.where(v[:,0]<0,bmap['upper_arm_L'],bmap['upper_arm_R'])
            weights[:,1]=neck;weights[:,2]=head;weights[:,3]=arms;weights[:,0]=np.maximum(0,1-neck-head-arms)
            weights/=weights.sum(axis=1,keepdims=True)
            for side,sign in [('L',-1),('R',1)]:
                sel=(v[:,0]*sign>.25)&(v[:,1]<1.20)
                elbow=smooth((1.12-v[sel,1])/.15);aw=arms[sel]
                joints[sel]=[bmap['chest'],bmap['upper_arm_'+side],bmap['lower_arm_'+side],bmap['root']]
                weights[sel]=np.column_stack([1-aw,aw*(1-elbow),aw*elbow,np.zeros(len(aw))])
        elif bone.startswith('thigh_'):
            side=bone[-1];knee=smooth((.56-v[:,1])/.14);foot=smooth((.18-v[:,1])/.07)
            joints[:,0]=bmap[bone];joints[:,1]=bmap['calf_'+side];joints[:,2]=bmap['foot_'+side]
            weights[:,0]=1-knee;weights[:,1]=knee*(1-foot);weights[:,2]=knee*foot
        elif bone=='head' and p['name'].startswith('Hair/'):
            w=.40+.60*smooth((v[:,1]-1.12)/.50)
            joints[:,0]=bmap['head'];joints[:,1]=bmap['chest'];weights[:,0]=w;weights[:,1]=1-w
        # Bind-pose deformation is identical for geometry and inspection renders.
        if bone=='head':t=np.ones(n)
        elif p['name'].startswith('Body/'):t=smooth((v[:,1]-1.32)/.18)
        else:t=np.zeros(n)
        if p['name'].startswith('Hair/'):t=.45+.55*smooth((v[:,1]-1.10)/.52)
        if t.max()>0:
            moved=(v-pivot)@rotation.T+pivot;v=v+(moved-v)*t[:,None];p.pop('normals',None)
        p['vertices']=v.astype(np.float32);p['joints']=joints;p['weights']=weights
    for b in rig:
        if b['name'] in ('head','hair_L','hair_R'):
            q=np.asarray(b['position']);b['position']=((q-pivot)@rotation.T+pivot).tolist()
    ctx['rig_validation']={'bones':len(rig),'bind_pose':'head tilt baked coherently into vertices and joint positions','weight_sum_max_error':float(max(np.max(abs(p['weights'].sum(axis=1)-1)) for p in parts)),
                           'animation_claim':'editable bind hierarchy only; no production deformation/animation certification'}
