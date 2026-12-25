"""Articulated pose study. All pivots use the rig's world coordinates in metres."""
import numpy as np
from figure import head
from loom import oval, smooth, sweep
from skeleton import bind


def build(ctx):
    bones = ctx.get('bones') or bind()
    j = {b['name']:np.asarray(b['position'], float) for b in bones}
    lengths = {b['name']:float(np.linalg.norm(j[b['name']]-j[b['parent']]))
               for b in bones if b['parent']}
    delta = max(abs(lengths[k]-lengths[k[:-1]+'R']) for k in lengths if k.endswith('_L'))
    if len(j)!=18 or not all(.06 < v < 1 for v in lengths.values()) or delta > .032:
        raise ValueError('Unexpected joint count or segment length in pose study')
    parts, contact = [], {}
    def tube(name, path, radius, mat='pearl', depth=None):
        parts.append(sweep(name,path,radius,mat,'root',32,depth,axis=[1,0,0]))
    def pivot(name, radius):
        parts.append(oval('Pivot_'+name,j[name],np.broadcast_to(radius,3),'gem','root'))
    def shell(name, a, b, profile, mat='pearl'):
        t,r,d = smooth(profile,5).T
        tube(name, a+(b-a)*t[:,None], r*.001, mat, d*.001)

    pivot('root', [.036,.002,.036])
    parts[-1]['vertices'][:,1] += .002
    for key,r in [('pelvis',[.046,.046,.119]),('spine',[.117,.053,.086]),
                  ('chest',[.036,.036,.121]),('neck',.048),('head',.042)]:
        pivot(key,r)
    shell('Yoke',j['spine'],j['neck'],[(.03,101,74),(.18,118,86),(.55,157,113),
          (.78,171,99),(.91,175,68),(1,97,41)],'dress_light')
    shell('Hip shell',j['pelvis'],j['spine'],[(-.37,93,68),(-.12,149,101),
          (.28,154,109),(.68,128,93),(.94,107,76)],'hair_mid')
    tube('Collar',[j['neck'],j['head']],.037,'silver')
    skull = oval('Cranium',[0,1.672,0],[.126,.151,.124],'pearl','root',56,36)
    skull['vertices'] = head(skull['vertices']).astype('f')
    skull.pop('normals')
    parts.append(skull)
    t = np.linspace(-1.55,1.55,65)
    tube('Gaze',head(np.c_[.124*np.sin(t),np.full_like(t,1.644),.122*np.cos(t)]),.005,'velvet')
    tube('Meridian',head(np.c_[t*0,1.672+.151*np.sin(t),.124*np.cos(t)]),.003,'hair_mid')
    tube('Forward',head([[0,1.644,.12],[0,1.644,.149]]),[.012,.002],'gem')

    for side, yaw, fingers in [('L',-12,[.048,-.155,.028]),('R',8,[-.084,.127,-.056])]:
        suffix = '_'+side
        keys = ['upper_arm','lower_arm','hand','thigh','calf','foot']
        a,e,w,h,k,f = [j[q+suffix] for q in keys]
        for q,r in zip(keys,[.053,.037,.027,[.068,.069,.098],.049,.032]):
            pivot(q+suffix,r)
        shell('Arm'+suffix,a,e,[(.09,42,42),(.24,48,45),(.65,38,40),(.93,30,30)])
        shell('Forearm'+suffix,e,w,[(.08,31,30),(.28,37,36),(.66,28,27),(.94,21,19)])
        shell('Hand'+suffix,w,w+fingers,[(.09,21,14),(.37,36,18),(.7,31,13),(1,10,6)],'silver')
        shell('Thigh'+suffix,h,k,[(.07,65,70),(.24,79,83),(.61,61,67),(.94,41,41)])
        shell('Shin'+suffix,k,f,[(.07,41,39),(.32,54,55),(.68,34,37),(.95,24,25)])
        u = np.radians(yaw)
        p = f+[0,-.061,0]+np.array([-.043,0,.06,.123,.162,.194])[:,None]*[np.sin(u),0,np.cos(u)]
        tube('Shoe'+suffix,p,[.009,.035,.036,.045,.037,.01],'silver',[.012,.044,.036,.044,.032,.009])
        contact[side] = float(parts[-1]['vertices'][:,1].min())
    if max(map(abs,contact.values())) > 1e-5:
        raise ValueError('Both feet must touch the pose floor at y=0')
    ctx['measure'] = dict(joints=len(j),segment_m=lengths,max_bilateral_delta_m=delta,sole_y_m=contact)
    return parts
