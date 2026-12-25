"""Control landmarks for the posed collectible. Screen-left is negative X.
These form an authored 3D prior, not triangulated measurements of unseen anatomy.
"""
import numpy as np
def bind():
    from figure import head
    rig=[('root',None,(0,0,0)),('pelvis','root',(.025,.915,0)),
         ('spine','pelvis',(.014,1.085,0)),('chest','spine',(0,1.29,0)),
         ('neck','chest',(0,1.423,0)),('head','neck',head([0,1.55,-.012]))]
    for side,arm,leg in [('L',[[-.181,1.392,0],[-.225,1.117,.018],[-.157,.901,.13]],[[-.054,.91,0],[-.06,.515,.09],[-.096,.105,.138]]),
                         ('R',[[.181,1.398,0],[.248,1.136,.095],[.181,1.329,.195]],[[.104,.91,0],[.075,.495,-.015],[.062,.105,-.044]])]:
        for parent,names,pts in [('chest',['upper_arm','lower_arm','hand'],arm),('pelvis',['thigh','calf','foot'],leg)]:
            for name,p in zip(names,pts):
                key=name+'_'+side;rig.append((key,parent,p));parent=key
    return [dict(name=n,parent=a,position=np.array(p,float).tolist()) for n,a,p in rig]

def soft(t):
    t=np.clip(t,0,1)
    return t*t*(3-2*t)

def weights(parts,bones):
    ids={b['name']:i for i,b in enumerate(bones)}
    for p in parts:
        v=p['vertices'];x,y,z=v.T;bone=p['bone'];m=p['source_module']
        n=len(v);j=np.zeros((n,4),np.uint16);w=np.zeros((n,4),'f');w[:,0]=1;j[:,0]=ids[bone]
        def blend(a,b,t,mask=None):
            mask=slice(None) if mask is None else mask
            j[mask,0]=ids[a];j[mask,1]=ids[b];w[mask,0]=1-t[mask];w[mask,1]=t[mask]
        if m in ('torso','bodice','pendant'):
            blend('spine','chest',soft((y-1.08)/.19))
            if m=='torso':
                blend('chest','neck',soft((y-1.37)/.075),y>=1.37)
                blend('neck','head',soft((y-1.47)/.09),y>=1.47)
        if m=='arms':
            side='L' if x.mean()<0 else 'R';elbow=np.array(bones[ids['lower_arm_'+side]]['position'])
            toward=np.array(bones[ids['hand_'+side]]['position'])-np.array(bones[ids['upper_arm_'+side]]['position'])
            t=soft(.5+(v-elbow)@(toward/np.linalg.norm(toward))/.085)
            blend('upper_arm_'+side,'lower_arm_'+side,t)
        if m=='legs':
            side='L' if x.mean()<0 else 'R'
            blend('thigh_'+side,'calf_'+side,soft(((.515 if side=='L' else .495)+.067-y)/.134))
            blend('calf_'+side,'foot_'+side,soft((.16-y)/.068),y<.16)
        if m in ('curls','mantle','comb'):
            blend('chest','head',soft((y-1.19)/.34))
        p.update(weights=w,joints=j)
    return parts
