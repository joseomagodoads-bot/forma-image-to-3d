"""Authored full-body continuation, all surfaces below the portrait are inferred.
Only stdlib and NumPy. Y-up metres, +Z front. One character, sculpted satin
shell, anatomically tapered lower body, pointed shoes and physical heels.
"""
from __future__ import annotations
import hashlib, importlib.util, json, math
from pathlib import Path
import numpy as np

TAU=math.tau


def _part(name,v,f,uv,material='dress',bone='pelvis',colors=None):
    v=np.asarray(v,np.float32);f=np.asarray(f,np.int32)
    tri=v.astype(float)[f]
    vol=np.einsum('ij,ij->i',tri[:,0],np.cross(tri[:,1],tri[:,2])).sum()/6
    if vol<0:f=f[:,::-1].copy()
    p=dict(name=name,vertices=v,faces=f,uv=np.asarray(uv,np.float32),material=material,bone=bone,
           component='lower_body',inferred=True,
           metadata={'observed':False,'design_decision':'Continuation outside cropped portrait; one character'})
    if colors is not None:p['colors']=np.asarray(colors,np.float32)
    return p


def _smooth(y,ys,vals):
    ys=np.asarray(ys,float);vals=np.asarray(vals,float)
    slopes=np.gradient(vals,ys);i=np.clip(np.searchsorted(ys,y)-1,0,len(ys)-2)
    h=ys[i+1]-ys[i];t=np.clip((np.asarray(y)-ys[i])/h,0,1)
    return (2*t**3-3*t*t+1)*vals[i]+(t**3-2*t*t+t)*h*slopes[i]+(-2*t**3+3*t*t)*vals[i+1]+(t**3-t*t)*h*slopes[i+1]


def _garment(ctx):
    if ctx and ctx.get('garment_module'):return ctx['garment_module']
    path=Path(__file__).with_name('garment.py')
    spec=importlib.util.spec_from_file_location('_lowerbody_garment_contract',path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod


def _shell(name,outer,faces,uv,thickness=.0022,material='dress'):
    """Close a cloth surface by its actual boundaries, including the slit."""
    outer=np.asarray(outer,float);faces=np.asarray(faces,np.int32);uv=np.asarray(uv,float)
    used,inverse=np.unique(faces,return_inverse=True)
    outer=outer[used];uv=uv[used];faces=inverse.reshape(-1,3)
    radial=outer[:,[0,2]];radial=radial/np.maximum(np.linalg.norm(radial,axis=1,keepdims=True),1e-12)
    inner=outer.copy();inner[:,0]-=radial[:,0]*thickness;inner[:,2]-=radial[:,1]*thickness
    n=len(outer);f=np.vstack((faces,faces[:,::-1]+n)).tolist()
    edges={}
    for tri in faces:
        for a,b in zip(tri,np.roll(tri,-1)):
            key=tuple(sorted((int(a),int(b))))
            if key in edges:del edges[key]
            else:edges[key]=(int(a),int(b))
    for a,b in edges.values():f.extend(((a,b+n,b),(a,a+n,b+n)))
    p=_part(name,np.vstack((outer,inner)),f,np.vstack((uv,uv)),material)
    p['metadata']['thickness_m']=thickness
    return p


def skirt_surface(a,y,garment):
    # At the .895m join, inherit the existing bodice surface exactly.
    rx=float(_smooth(y,[.08,.20,.39,.57,.74,.83,.895],[.236,.209,.175,.163,.181,.169,.157]))
    rz=float(_smooth(y,[.08,.20,.39,.57,.74,.83,.895],[.150,.137,.119,.114,.127,.117,.10875]))
    descent=np.clip((.895-y)/.815,0,1)
    envelope=(1-math.exp(-descent*12))
    fold=(.0050*math.cos(11*a+.42*math.sin(3.7*y))+
          .0030*math.sin(17*a-2.1*y)+.0018*math.cos(23*a+8*y))
    fold*=envelope*(.35+.65*descent)
    # Diagonal tension near the hip dissolves into long gravity folds.
    fold+=.0024*math.exp(-((y-.77)/.10)**2)*math.cos(8*a+19*y)
    x=(rx+fold)*math.cos(a);z=(rz+fold*.76)*math.sin(a)
    z-=.009*math.sin(math.pi*descent)**2
    # Delicate irregular hem and a restrained back train.
    yy=y
    if y<.16:
        q=(.16-y)/.08
        yy+=q*q*(.0035*(1+math.sin(7*a+.8))-.013*max(0,-math.sin(a))**3)
    p=np.array([x,yy,z])
    join=np.clip((y-.855)/.04,0,1);join=join*join*(3-2*join)
    if join>0:
        bp=garment._ring_point(a,y);bp[[0,2]]*=.995
        p=p*(1-join)+bp*join
    return p


def _skirt(garment):
    n=112;rows=86;v=[];uv=[]
    # Put the small opening over the right calf, below the knee only.
    center=1.02
    ys=np.unique(np.r_[np.linspace(.08,.895,rows+1),.405])
    for i,y in enumerate(ys):
        for j in range(n):
            a=center+TAU*j/n
            v.append(skirt_surface(a,float(y),garment));uv.append([j/n,(y-.08)/.815])
    f=[]
    for i in range(len(ys)-1):
        for j in range(n):
            # Four missing angular strips make a conservative opening.
            if ys[i+1]<=.4050001 and j in (0,1,n-2,n-1):continue
            a=i*n+j;b=i*n+(j+1)%n;c=a+n;d=b+n
            f.extend(((a,c,b),(b,c,d)))
    p=_shell('LowerBody/Inferred_Satin_Gown_Closed_Thickness',v,f,uv)
    p['metadata'].update({'upper_join_y':.895,'bodice_overlap_m':.015,'hem_y':.08,
      'opening_top_y':.405,'opening_side':'right-front','folds':'nonuniform authored gravity and hip tension ridges'})
    return p


def _section_mesh(name,ys,section,n=48,material='skin',bone='pelvis',skin=True):
    v=[];uv=[]
    for i,y in enumerate(ys):
        for j in range(n):
            a=TAU*j/n;v.append(section(float(y),a));uv.append([j/n,i/(len(ys)-1)])
    f=[]
    for i in range(len(ys)-1):
        for j in range(n):
            a=i*n+j;b=i*n+(j+1)%n;c=a+n;d=b+n;f.extend(((a,c,b),(b,c,d)))
    c0=np.asarray(v[:n]).mean(0);c1=np.asarray(v[-n:]).mean(0);k=len(v)
    v.extend((c0,c1));uv.extend(((.5,0),(.5,1)))
    for j in range(n):f.extend(((k,j,(j+1)%n),(k+1,(len(ys)-1)*n+(j+1)%n,(len(ys)-1)*n+j)))
    colors=np.tile([.93,.68,.62],(len(v),1)) if skin else None
    return _part(name,v,f,uv,material,bone,colors)


def _pelvis():
    ys=np.linspace(.715,.94,28)
    def sec(y,a):
        rx=float(_smooth(y,[.715,.765,.825,.88,.94],[.115,.165,.163,.151,.144]))
        rz=float(_smooth(y,[.715,.765,.825,.88,.94],[.078,.116,.110,.102,.100]))
        # Gluteal volume in the hidden back, gentle oblique front taper.
        back=.006*max(0,-math.sin(a))*math.exp(-((y-.79)/.07)**2)
        return [rx*math.cos(a),y,rz*math.sin(a)-back]
    return _section_mesh('LowerBody/Inferred_Pelvis_Under_Gown',ys,sec,n=48)


def _leg(side,s):
    ys=np.linspace(.102,.825,66)
    keys=[.102,.15,.23,.32,.405,.48,.54,.64,.73,.825]
    wx=[.023,.025,.032,.046,.045,.038,.043,.058,.068,.073]
    wz=[.031,.031,.036,.045,.044,.041,.046,.059,.066,.070]
    def sec(y,a):
        rx=float(_smooth(y,keys,wx));rz=float(_smooth(y,keys,wz))
        x=s*float(_smooth(y,[.102,.48,.825],[.079,.072,.083]))
        z=float(_smooth(y,[.102,.30,.48,.64,.825],[.001,-.008,.016,.006,0]))
        # Patella and calf muscle are changes in the section, not attached primitives.
        patella=.0045*math.exp(-((y-.481)/.028)**2)*max(0,math.sin(a))**4
        calf=.003*math.exp(-((y-.32)/.09)**2)*max(0,-math.sin(a))**2
        return [x+rx*math.cos(a),y,z+rz*math.sin(a)+patella-calf]
    p=_section_mesh('LowerBody/Inferred_Leg_'+side,ys,sec,n=48,bone='thigh_'+side)
    p['metadata'].update({'knee_y':.48,'ankle_y':.115,'optional_weight_blend':'thigh_'+side+' / calf_'+side})
    return p


def _shoe(side,s):
    # Swept cross-sections along foot length build a sculpted closed pointed pump.
    zs=np.linspace(-.069,.194,58);v=[];uv=[];n=44
    for i,z in enumerate(zs):
        width=float(_smooth(z,[-.069,-.045,.005,.072,.13,.194],[.009,.034,.037,.041,.028,.0015]))
        low=float(_smooth(z,[-.069,0,.075,.194],[.070,.058,.005,.009]))
        low=max(.001,low)
        high=float(_smooth(z,[-.069,-.035,.012,.075,.13,.194],[.088,.125,.115,.076,.047,.0195]))
        for j in range(n):
            a=TAU*j/n
            # Elliptic shoe section with flattened sole and a shaped vamp.
            u=math.sin(a);y=low+(high-low)*(u+1)/2
            if u<-.65:y=low+(y-low)*.25
            x=s*.079+width*math.cos(a)
            v.append([x,y,z]);uv.append([j/n,i/(len(zs)-1)])
    f=[]
    for i in range(len(zs)-1):
        for j in range(n):
            a=i*n+j;b=i*n+(j+1)%n;c=a+n;d=b+n;f.extend(((a,b,c),(b,d,c)))
    k=len(v);v.extend((np.asarray(v[:n]).mean(0),np.asarray(v[-n:]).mean(0)));uv.extend(((.5,0),(.5,1)))
    for j in range(n):f.extend(((k,(j+1)%n,j),(k+1,(len(zs)-1)*n+j,(len(zs)-1)*n+(j+1)%n)))
    shoe=_part('LowerBody/Inferred_Pointed_Satin_Shoe_'+side,v,f,uv,'dress','foot_'+side)
    # The thin physical heel flares into its heel seat. Ground contact is Y=0.
    hy=np.linspace(0,.077,16)
    def heel(y,a):
        rx=float(_smooth(y,[0,.015,.055,.077],[.008,.006,.009,.019]))
        rz=float(_smooth(y,[0,.015,.055,.077],[.008,.006,.009,.019]))
        return [s*.079+rx*math.cos(a),y,-.042+rz*math.sin(a)]
    h=_section_mesh('LowerBody/Inferred_Sculpted_Heel_'+side,hy,heel,n=24,material='satin_seam',bone='foot_'+side,skin=False)
    return [shoe,h]


def build(ctx=None):
    garment=_garment(ctx);parts=[_skirt(garment),_pelvis()]
    for side,s in [('L',-1),('R',1)]:parts.append(_leg(side,s));parts.extend(_shoe(side,s))
    for p in parts:
        assert np.isfinite(p['vertices']).all() and np.isfinite(p['uv']).all()
        assert p['faces'].min()>=0 and p['faces'].max()<len(p['vertices'])
    return parts


def selftest():
    out=[]
    for p in build({}):
        v=p['vertices'].astype(float);f=p['faces'];tri=v[f]
        area=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)
        ed=np.sort(np.vstack((f[:,[0,1]],f[:,[1,2]],f[:,[2,0]])),axis=1)
        _,co=np.unique(ed,axis=0,return_counts=True)
        volume=float(np.einsum('ij,ij->i',tri[:,0],np.cross(tri[:,1],tri[:,2])).sum()/6)
        assert area.min()>1e-14,p['name']
        assert np.all(co==2),p['name']
        assert volume>0,p['name']
        out.append(dict(name=p['name'],vertices=len(v),triangles=len(f),open_edges=int((co==1).sum()),
            nonmanifold_edges=int((co>2).sum()),degenerate_triangles=int((area<1e-14).sum()),
            signed_volume=volume,bounds=[v.min(0).tolist(),v.max(0).tolist()],bone=p['bone']))
    return out


if __name__=='__main__':
    print(json.dumps(selftest(),indent=2))
