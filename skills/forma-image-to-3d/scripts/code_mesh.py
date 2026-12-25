"""FORـMA: geometry arithmetic and binary serialization; no modeler or rendering engine.

Y is up, +Z is front. Arrays use full dimensions in metres. No reconstruction API.
"""
from __future__ import annotations
import io,json,struct,math
from pathlib import Path
import numpy as np
from PIL import Image


def unit(v):
    v=np.asarray(v,float)
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-15)

def normals(vertices,faces):
    v=np.asarray(vertices,np.float64);f=np.asarray(faces,np.int32)
    tri=v[f];n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    out=np.zeros_like(v)
    for k in range(3):np.add.at(out,f[:,k],n)
    return unit(out).astype(np.float32)

def mesh(name,vertices,faces,material,bone='chest',uv=None,colors=None):
    v=np.asarray(vertices,np.float32);f=np.asarray(faces,np.int32)
    if uv is None:
        d=np.maximum(np.ptp(v,axis=0),1e-5)
        uv=(v-v.min(axis=0))[:,[0,1]]/d[[0,1]]
    a={'name':name,'vertices':v,'faces':f,'uv':np.asarray(uv,np.float32),'material':material,'bone':bone}
    if colors is not None:a['colors']=np.asarray(colors,np.float32)
    return a

def catmull_rom(points,steps=8):
    a=np.asarray(points,float);a=np.vstack((a[0],a,a[-1]));out=[]
    for i in range(1,len(a)-2):
        p0,p1,p2,p3=a[i-1:i+3]
        for t in np.linspace(0,1,steps,endpoint=False):
            out.append(.5*((2*p1)+(-p0+p2)*t+(2*p0-5*p1+4*p2-p3)*t*t+(-p0+3*p1-3*p2+p3)*t*t*t))
    out.append(a[-1]);return np.asarray(out)

def tube(name,points,radii,material,bone='chest',sides=8,depth=None,cap=True):
    pts=np.asarray(points,float);r=np.broadcast_to(radii,(len(pts),)).copy()
    dep=r.copy() if depth is None else np.broadcast_to(depth,(len(pts),)).copy()
    tangent=unit(np.gradient(pts,axis=0));u=[]
    last=None
    for t in tangent:
        if last is None:
            axis=np.array([0,0,1.]) if abs(t[2])<.85 else np.array([1.,0,0])
            q=unit(np.cross(t,axis))
        else:
            q=unit(last-np.dot(last,t)*t)
            if np.linalg.norm(q)<.5:q=unit(np.cross(t,[1,0,0]))
        u.append(q);last=q
    u=np.asarray(u);b=np.cross(tangent,u);theta=np.linspace(0,2*np.pi,sides,endpoint=False)
    vv=pts[:,None,:]+u[:,None,:]*r[:,None,None]*np.cos(theta)[None,:,None]+b[:,None,:]*dep[:,None,None]*np.sin(theta)[None,:,None]
    uv=np.array([[j/sides,i/max(1,len(pts)-1)] for i in range(len(pts)) for j in range(sides)])
    v=vv.reshape(-1,3);faces=[]
    for i in range(len(pts)-1):
        for j in range(sides):
            a=i*sides+j;bb=i*sides+(j+1)%sides;c=a+sides;d=bb+sides
            faces.extend(((a,bb,c),(bb,d,c)))
    if cap:
        n=len(v);v=np.vstack((v,pts[0],pts[-1]));uv=np.vstack((uv,[.5,0],[.5,1]))
        for j in range(sides):
            faces.extend(((n,(j+1)%sides,j),(n+1,(len(pts)-1)*sides+j,(len(pts)-1)*sides+(j+1)%sides)))
    return mesh(name,v,faces,material,bone,uv)

def ellipsoid(name,center,radii,material,bone='chest',segments=48,rings=30):
    v=[];uv=[];f=[];c=np.asarray(center);r=np.asarray(radii)
    for i in range(rings+1):
        p=.003+(np.pi-.006)*i/rings
        for j in range(segments+1):
            a=2*np.pi*j/segments
            v.append(c+r*np.array([np.sin(p)*np.cos(a),np.cos(p),np.sin(p)*np.sin(a)]))
            uv.append([j/segments,i/rings])
    for i in range(rings):
        for j in range(segments):
            a=i*(segments+1)+j;b=a+1;c1=a+segments+1;d=c1+1
            f.extend(((a,b,c1),(b,d,c1)))
    return mesh(name,v,f,material,bone,uv)

def join(parts,name=None):
    vs=[];fs=[];us=[];cs=[];n=0
    for p in parts:
        v=np.asarray(p['vertices']);vs.append(v);fs.append(np.asarray(p['faces'])+n)
        us.append(np.asarray(p.get('uv',np.zeros((len(v),2)))))
        cs.append(np.asarray(p.get('colors',np.ones((len(v),3)))))
        n+=len(v)
    out=dict(parts[0]);out.update(name=name or parts[0]['name'],vertices=np.vstack(vs),faces=np.vstack(fs),uv=np.vstack(us),colors=np.vstack(cs))
    return out

def compact(parts):
    """Remove vertices unused by triangles, preserving every per-vertex channel."""
    removed=0
    for p in parts:
        f=np.asarray(p['faces'],np.int32);used,remapped=np.unique(f,return_inverse=True)
        count=len(p['vertices']);removed+=count-len(used)
        if len(used)==count:continue
        for key in ('vertices','normals','uv','colors','joints','weights'):
            if p.get(key) is not None:p[key]=np.asarray(p[key])[used]
        p['faces']=remapped.reshape(-1,3).astype(np.int32)
    return removed

def validate(parts,bones):
    bset={b['name'] for b in bones};report={'parts':len(parts),'vertices':0,'triangles':0,'errors':[],'topology_check':'per component reports; not asserted for assembled character'}
    lo=np.full(3,np.inf);hi=-lo
    for p in parts:
        v=np.asarray(p['vertices'],np.float64);f=np.asarray(p['faces'],np.int64)
        if v.ndim!=2 or v.shape[1]!=3 or not np.isfinite(v).all():raise ValueError(p['name']+': invalid positions')
        if f.ndim!=2 or f.shape[1]!=3 or f.min()<0 or f.max()>=len(v):raise ValueError(p['name']+': invalid triangles')
        if p.get('bone','chest') not in bset:raise ValueError(p['name']+': unknown bone '+p.get('bone',''))
        uv=np.asarray(p.get('uv',np.zeros((len(v),2))))
        if uv.shape!=(len(v),2) or not np.isfinite(uv).all():raise ValueError(p['name']+': invalid UV')
        areas=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)
        p['degenerate_triangles']=int((areas<1e-14).sum())
        if p['degenerate_triangles']:report['errors'].append(p['name']+': '+str(p['degenerate_triangles'])+' zero-area triangles')
        lo=np.minimum(lo,v.min(axis=0));hi=np.maximum(hi,v.max(axis=0))
        report['vertices']+=len(v);report['triangles']+=len(f)
    report.update(bounds=[lo.tolist(),hi.tolist()],visual_review='pending',photorealism_verified=False)
    return report

def _linear(rgb):
    x=np.asarray(rgb,float);return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)

def hexrgb(s):
    return np.array([int(s.lstrip('#')[i:i+2],16)/255 for i in (0,2,4)],float)

def write_glb(parts,bones,materials,target,*,generator='FORMA v3 | authored mesh mathematics, no modeler'):
    binary=bytearray();views=[];accessors=[]
    def raw(blob,target=None):
        while len(binary)%4:binary.append(0)
        i=len(views);view={'buffer':0,'byteOffset':len(binary),'byteLength':len(blob)}
        if target:view['target']=target
        views.append(view);binary.extend(blob);return i
    def arr(a,t='VEC3',ctype=5126,target=None,bounds=False):
        dtype={5126:'<f4',5125:'<u4',5123:'<u2'}[ctype];a=np.asarray(a,dtype=dtype)
        ac={'bufferView':raw(a.tobytes(),target),'componentType':ctype,'count':len(a),'type':t}
        if bounds:ac.update(min=a.min(axis=0).tolist(),max=a.max(axis=0).tolist())
        accessors.append(ac);return len(accessors)-1
    bmap={b['name']:i for i,b in enumerate(bones)};nodes=[];roots=[]
    for b in bones:
        pos=np.array(b['position'],float,copy=True)
        if b.get('parent'):pos-=np.asarray(bones[bmap[b['parent']]]['position'],float)
        nodes.append({'name':b['name'],'translation':pos.tolist()})
    for i,b in enumerate(bones):
        if b.get('parent'):nodes[bmap[b['parent']]].setdefault('children',[]).append(i)
        else:roots.append(i)
    ibm=[]
    for b in bones:
        m=np.eye(4);m[:3,3]=-np.asarray(b['position']);ibm.append(m.flatten(order='F'))
    ib=arr(ibm,'MAT4') if bones else None
    mats=[];mmap={};images=[];textures=[]
    for name in dict.fromkeys(p['material'] for p in parts):
        if name not in materials:raise ValueError('missing material: '+name)
        m=materials[name];mmap[name]=len(mats)
        rgb=_linear(hexrgb(m['color'])).tolist()
        pbr={'baseColorFactor':rgb+[float(m.get('opacity',1))],'roughnessFactor':float(m.get('roughness',.45)),'metallicFactor':float(m.get('metallic',0))}
        mat={'name':name,'pbrMetallicRoughness':pbr,'doubleSided':bool(m.get('double_sided',False))}
        if not 0 < float(m.get('opacity',1)) <= 1:raise ValueError('Invalid opacity for '+name)
        if m.get('opacity',1)<1:mat['alphaMode']='BLEND'
        if 'emission' in m:mat['emissiveFactor']=(np.array(rgb)*m['emission']).tolist()
        def png_texture(path):
            img=Path(path).read_bytes();images.append({'mimeType':'image/png','bufferView':raw(img)});textures.append({'source':len(images)-1});return len(textures)-1
        if m.get('normal_map'):mat['normalTexture']={'index':png_texture(m['normal_map']),'scale':m.get('normal_strength',.14)}
        if m.get('color_map'):pbr['baseColorTexture']={'index':png_texture(m['color_map'])}
        if m.get('orm_map'):
            tx=png_texture(m['orm_map']);pbr['metallicRoughnessTexture']={'index':tx};mat['occlusionTexture']={'index':tx,'strength':m.get('occlusion_strength',1)}
        mats.append(mat)
    meshes=[];scene_nodes=roots.copy()
    for p in parts:
        v=np.asarray(p['vertices'],np.float32);f=np.asarray(p['faces'],np.uint32);nv=p.get('normals')
        if nv is None:nv=normals(v,f)
        attrs={'POSITION':arr(v,bounds=True,target=34962),'NORMAL':arr(nv,target=34962),'TEXCOORD_0':arr(p.get('uv',np.zeros((len(v),2))),'VEC2',target=34962)}
        if p.get('colors') is not None:attrs['COLOR_0']=arr(np.clip(p['colors'],0,1),target=34962)
        if bones:
            joints=np.zeros((len(v),4),np.uint16);weights=np.zeros((len(v),4),np.float32)
            joints[:,0]=bmap[p.get('bone','chest')];weights[:,0]=1
            if p.get('weights') is not None:
                joints=np.asarray(p['joints'],np.uint16);weights=np.asarray(p['weights'],np.float32)
            attrs['JOINTS_0']=arr(joints,'VEC4',5123,34962);attrs['WEIGHTS_0']=arr(weights,'VEC4',5126,34962)
        idx=arr(f.reshape(-1),'SCALAR',5125,34963)
        meshes.append({'name':p['name'],'primitives':[{'attributes':attrs,'indices':idx,'material':mmap[p['material']],'mode':4}]})
        scene_nodes.append(len(nodes));nodes.append({'name':p['name'],'mesh':len(meshes)-1})
        if bones:nodes[-1]['skin']=0
    doc={'asset':{'version':'2.0','generator':generator},'scene':0,'scenes':[{'nodes':scene_nodes}],
         'nodes':nodes,'meshes':meshes,'skins':[{'name':'PortraitRig','joints':list(range(len(bones))),'inverseBindMatrices':ib,'skeleton':roots[0] if bones else None}],
         'materials':mats,'bufferViews':views,'accessors':accessors,'buffers':[{'byteLength':len(binary)}]}
    if not bones:doc.pop('skins')
    if images:doc.update(images=images,textures=textures)
    jd=json.dumps(doc,separators=(',',':')).encode();jd+=b' '*((-len(jd))%4);binary+=b'\0'*((-len(binary))%4)
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(struct.pack('<4sII',b'glTF',2,28+len(jd)+len(binary))+struct.pack('<I4s',len(jd),b'JSON')+jd+struct.pack('<I4s',len(binary),b'BIN\0')+binary)
    return {'file':str(target),'bytes':target.stat().st_size,'meshes':len(meshes),'bones':len(bones),'materials':len(mats)}
