"""Waist details. The bow's occluded turns and eyelet seats are inferred."""
import numpy as np
from loom import smooth, sweep, oval
import shorts

MATS={'waist_thread':('#294885',.71,0,3),'cord_edge':('#d6c7ba',.65,0,3)}

def build(ctx):
    parts=[]
    def cord(name,path,mat='white',ratio=.70):
        # Interpolate *above* the peaks of the waistband, bridging seam dips.
        x,y,h,r=smooth(path,5).T
        z=shorts.front(x,y)+h
        for _ in range(5):
            z[1:-1]=.25*(z[:-2]+2*z[1:-1]+z[2:])
        pts=np.column_stack((x,y,z))
        parts.append(sweep('Drawstring_'+name,pts,r*ratio,mat,'hips',14,
                            depth=r,axis=[0,0,1]))
        return pts

    for s,x,y in [('L',449,728),('R',486,735.6)]:
        z=shorts.front(x,y)
        parts.append(oval('Drawstring_eyelet_'+s,[x,y,z+.25],[3.45,3.9,1.1],
                          'silver','hips',20,12))
        parts.append(oval('Drawstring_socket_'+s,[x,y,z+.9],[2.8,3.2,.9],
                          'navy','hips',20,12))
    cord('bridge',[(449,728,.6,2),(451,728.5,3,2.6),(459,730,4.2,2.7),
                   (467,732.5,5.4,3),(476,734,4,2.65),(484,735.3,3,2.7),
                   (486,735.6,.55,2.1)])
    cord('loop_L',[(466,733,8,2.2),(454,738.4,8.1,2.5),(443,746,8,2.55),
                   (438.5,753,7,2.6),(439.5,758.2,6,2.45),(444,760.1,6,2.35),
                   (449,757,6.7,2.6),(458,743.7,7.1,2.6),(466,735,8,2.2)])
    cord('loop_R',[(467,733,8,2.2),(476,740,8.6,2.4),(485,752,7.3,2.6),
                   (488,761.8,7,2.65),(486.9,766.5,6,2.55),(482.6,768,6.2,2.6),
                   (478.2,765.4,7,2.45),(472.8,752,8,2.7),(468,735,8,2.5)])
    for s,tail,tip in [
        ('L',[(465.5,735,4.8,2.7),(459,748,3.6,2.95),(452.4,766,3.7,3.1),
              (447.2,789,4,3.3),(446.2,797,4.2,3.3),(446.1,798,4.3,2.4)],
         (444.7,810,5.6)),
        ('R',[(467,735,5,2.5),(471,750,3.6,3),(472,772,3.6,3.1),
              (471.5,796,4,3.45),(471.5,803.8,4.4,3.4),(471.5,805,4.5,2.45)],
         (471.8,816,7))]:
        end=cord('tail_'+s,tail)[-1]
        x,y,h=tip
        pt=np.array([x,y,shorts.front(x,y)+h])
        f=np.array([-.09,0,.05,.14,.17,.90,.97,1])
        parts.append(sweep('Drawstring_aglet_'+s,end+(pt-end)*f[:,None],
                           [1.6,1.8,1.8,1.7,1.46,1.45,1.38,1.02],'silver','hips',14))
    cord('knot',[(468,729,5,3.65),(467.7,730,8.7,4.25),(466.7,734,10,4.45),
                 (465.9,739,8,4.1),(465.4,740,5.6,3.3)],ratio=.84)
    cord('turn',[(465.2,729.7,7,.44),(464.7,730.6,10.7,.52),
                 (463.7,734,12.6,.6),(462.9,738,11,.47),(462.7,739.6,8,.4)],'cord_edge')
    a=np.linspace(-1,1,165)
    u,c=np.sin(a),np.cos(a)
    for edge,dy in [('upper',3),('lower',19.5)]:
        y=shorts.top(u,c)+dy
        mid,left,right,_=shorts.pattern(y)
        x=mid+u*np.where(u<0,mid-left,right-mid)
        pts=np.stack([x,y,shorts.front(x,y)+.09],-1)
        parts.append(sweep('Elastic_'+edge,pts,.34,'waist_thread','hips',7))
    return parts
