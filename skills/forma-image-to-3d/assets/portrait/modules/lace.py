"""Off-shoulder floral lace built as real open-work thread surfaces.

Only mathematical curves and indexed triangles are used.  The flowers are not
an opacity texture and the openings between their threads remain physically
empty. Y is up, +Z is front; dimensions are metres.
"""
from __future__ import annotations

import math
import numpy as np
import garment

TAU=math.tau


def _unit(a):
    a=np.asarray(a,dtype=np.float64)
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-14)


def _catmull(p,steps=24):
    q=np.asarray(p,float);q=np.vstack([q[0],q,q[-1]]);out=[]
    for i in range(1,len(q)-2):
        p0,p1,p2,p3=q[i-1:i+3]
        for t in np.linspace(0,1,steps,endpoint=False):
            out.append(.5*(2*p1+(-p0+p2)*t+(2*p0-5*p1+4*p2-p3)*t*t+(-p0+3*p1-3*p2+p3)*t*t*t))
    out.append(q[-1]);return np.asarray(out)


class _ThreadBucket:
    def __init__(self,name,bone):
        self.name,self.bone=name,bone
        self.vertices=[];self.faces=[];self.uv=[];self.thread_count=0

    def add(self,path,radius=.00042,sides=5,closed=False):
        pts=np.asarray(path,float)
        if len(pts)<3:return
        if closed:
            if np.linalg.norm(pts[0]-pts[-1])<1e-10:pts=pts[:-1]
            tangent=_unit(np.roll(pts,-1,axis=0)-np.roll(pts,1,axis=0))
        else:tangent=_unit(np.gradient(pts,axis=0))
        # A thread runs nearly tangent to the cloth plane. Picking a stable
        # transverse axis avoids sudden orientation changes on its small loops.
        normal=np.array([.15,.10,1.])
        u=_unit(np.cross(tangent,normal));v=np.cross(tangent,u)
        for i in range(len(pts)):
            if np.linalg.norm(u[i])<.5:
                u[i]=_unit(np.cross(tangent[i],[0,1,0]));v[i]=np.cross(tangent[i],u[i])
        vv=[];uv=[];ff=[];N=len(pts)
        for i,p in enumerate(pts):
            rr=radius*(1+.055*math.sin(i*2.399))
            for j in range(sides):
                a=TAU*j/sides
                vv.append(p+rr*(math.cos(a)*u[i]+math.sin(a)*v[i]))
                uv.append([j/sides,i/max(1,N-1)])
        count=N if closed else N-1
        for i in range(count):
            next_i=(i+1)%N
            for j in range(sides):
                a=i*sides+j;b=i*sides+(j+1)%sides
                c=next_i*sides+j;d=next_i*sides+(j+1)%sides
                ff.extend([[a,b,c],[b,d,c]])
        if not closed:
            k=len(vv);vv.extend([pts[0],pts[-1]]);uv.extend([[.5,0],[.5,1]])
            for j in range(sides):
                ff.extend([[k,(j+1)%sides,j],[k+1,(N-1)*sides+j,(N-1)*sides+(j+1)%sides]])
        vv=np.asarray(vv);ff=np.asarray(ff,np.int32)
        # Guarantee outward winding for every separate tube.
        tri=vv[ff[0]];axis_point=(pts[0]*2+pts[1])/3
        radial=tri.mean(axis=0)-axis_point
        if np.dot(np.cross(tri[1]-tri[0],tri[2]-tri[0]),radial)<0:ff=ff[:,::-1]
        off=len(self.vertices);self.vertices.extend(vv.tolist());self.faces.extend((ff+off).tolist());self.uv.extend(uv)
        self.thread_count+=1

    def finish(self):
        return {'name':self.name,'vertices':np.asarray(self.vertices,np.float32),
                'faces':np.asarray(self.faces,np.int32),'uv':np.asarray(self.uv,np.float32),
                'material':'lace','bone':self.bone,'component':'lace','inferred':True,
                'metadata':{'construction':'closed thread tubes with empty floral apertures',
                            'thread_count':self.thread_count,'thread_radius_range_m':[.00033,.00050]}}


class _Band:
    def __init__(self,guide,width):
        path=_catmull(guide)
        distances=np.r_[0,np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
        self.length=float(distances[-1]);self.samples=distances/self.length;self.path=path;self.width=width
        tangent=_unit(np.gradient(path,axis=0))
        vertical=np.tile([0,1.,0],(len(path),1))
        self.across=_unit(vertical-tangent*np.sum(vertical*tangent,axis=1)[:,None])
        n=_unit(np.cross(tangent,self.across))
        n[n[:,2]<0]*=-1
        self.normal=n

    def point(self,s,v,lift=0):
        # s is dimensionless longitudinal distance; v is metres across band.
        s=float(np.clip(s,0,1))
        c=np.array([np.interp(s,self.samples,self.path[:,k]) for k in range(3)])
        w=_unit([np.interp(s,self.samples,self.across[:,k]) for k in range(3)])
        n=_unit([np.interp(s,self.samples,self.normal[:,k]) for k in range(3)])
        # Threadwork arches a little away from the shoulder rather than sharing
        # a coplanar surface with skin and producing depth-fighting.
        bulge=.0018+.0009*(1-(v/(self.width*.55))**2)
        return c+w*v+n*(bulge+lift)

    def curve(self,coords,lift=0):return np.asarray([self.point(s,v,lift) for s,v in coords])


def _shoulder(side,anchor):
    band=_Band(anchor['band_path'],anchor['band_width_m'])
    bucket=_ThreadBucket('Lace/Floral_Shoulder_'+side,anchor['bone'])
    motifs=10;half=band.width*.48
    # Scalloped hems bound the lace without filling its negative spaces.
    for sign in (-1,1):
        points=[]
        for s in np.linspace(0,1,135):
            v=sign*(half+.0014*math.sin(s*TAU*motifs))
            points.append((s,v))
        bucket.add(band.curve(points),.00050,6)
        # A second fine edging thread gives knitted rather than plastic borders.
        bucket.add(band.curve([(s,v-sign*.00115) for s,v in points]),.00033,5)
    # Continuous S-vine links every rosette and its neighbouring mesh stitches.
    vine=[(s,.0022*math.sin(TAU*motifs*s)) for s in np.linspace(0,1,170)]
    bucket.add(band.curve(vine,.00035),.00041,6)
    for i in range(motifs):
        s=(i+.5)/motifs
        offset=.0024*math.sin(i*2.399)
        phase=.31*math.sin(i*1.42)
        # Five closed petal loops around a tiny central seed ring. Their
        # interior holes contain no vertices/faces that could fill them in.
        for petal in range(5):
            phi=phase+TAU*petal/5
            coords=[]
            for t in np.linspace(0,TAU,18,endpoint=False):
                radial=.0042+.0040*math.cos(t)
                tangential=.0021*math.sin(t)
                xx=radial*math.cos(phi)-tangential*math.sin(phi)
                yy=radial*math.sin(phi)+tangential*math.cos(phi)
                coords.append((s+xx/band.length,offset+yy))
            bucket.add(band.curve(coords,.00055),.00043,6,closed=True)
        center=[(s+.00165*math.cos(t)/band.length,offset+.00165*math.sin(t))
                for t in np.linspace(0,TAU,15,endpoint=False)]
        bucket.add(band.curve(center,.0007),.00040,5,closed=True)
        # Short radiating threads connect flower centres to individual petals.
        for j in range(5):
            a=phase+TAU*j/5
            pts=[(s+r*math.cos(a)/band.length,offset+r*math.sin(a)) for r in np.linspace(.0013,.0039,5)]
            bucket.add(band.curve(pts,.0008),.00033,5)
        # Two pointed leaves lead the flowers into the scalloped hems.
        for sign in (-1,1):
            ang=phase+.6*sign
            coords=[]
            for t in np.linspace(0,TAU,16,endpoint=False):
                local_x=.0035*math.sin(t)
                local_v=sign*(.0073+.0046*math.cos(t))
                coords.append((s+local_x/band.length,offset*.3+local_v))
            bucket.add(band.curve(coords,.0002),.00036,5,closed=True)
    # Crossed fine network stitches between rosettes. The cells stay open.
    for i in range(motifs+1):
        s=i/motifs
        for sign in (-1,1):
            coords=[]
            for t in np.linspace(0,1,8):
                coords.append((np.clip(s+.018*math.sin(math.pi*t),0,1),sign*half*(2*t-1)))
            bucket.add(band.curve(coords,-.00025),.00033,5)
    result=bucket.finish()
    result['metadata'].update(motif_count=motifs,band_path=anchor['band_path'],band_width_m=band.width,
                              observed='black off-shoulder floral open-work lace',
                              inferred='exact weave and hidden shoulder continuation')
    return result


def build(ctx=None):
    anchors=garment.lace_anchors()
    return [_shoulder(side,a) for side,a in anchors.items()]


def selftest():
    stats=[]
    for p in build({}):
        v=p['vertices'].astype(float);f=p['faces'];t=v[f]
        area=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)
        edges=np.sort(np.concatenate((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1)
        _,counts=np.unique(edges,axis=0,return_counts=True)
        assert np.isfinite(v).all() and np.isfinite(p['uv']).all()
        assert f.min()>=0 and f.max()<len(v) and np.min(area)>1e-15
        assert not (counts!=2).any()
        volume=np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])).sum()/6
        stats.append({'name':p['name'],'vertices':len(v),'triangles':len(f),'minimum_double_area':float(area.min()),
                      'closed_thread_components':p['metadata']['thread_count'],'signed_volume':float(volume),
                      'open_edges':int((counts==1).sum()),'nonmanifold_edges':int((counts>2).sum())})
    return stats


if __name__=='__main__':
    import json
    print(json.dumps(selftest(),indent=2))
