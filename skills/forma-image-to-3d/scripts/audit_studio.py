"""Independently compare a FORMA GLB with a renderer scene. Run with MODEL_DIR OUTPUT.json."""
from pathlib import Path
import io, hashlib, json, struct, sys
import numpy as np
from PIL import Image  # PNG decoding only

def verify(root,output):
    root=Path(root)
    output=Path(output)
    glb=root/'model.glb'
    if not glb.exists():glb=root/'FORMA_V4.glb'
    src=root/'model.f3'
    if (root/'pair.json').exists():
        pair=json.loads((root/'pair.json').read_text())
        glb=root/Path(pair['glb']).name
        src=root/Path(pair['scene']).name
    raw=glb.read_bytes()
    scene=src.read_bytes()
    report = dict(ok=False, glb_sha256=hashlib.sha256(raw).hexdigest(), f3_sha256=hashlib.sha256(scene).hexdigest())
    def check(condition, tag):
        if not condition: raise ValueError(str(tag))
    def audit():
        magic, version, size, n, kind = struct.unpack_from('<4sIII4s',raw)
        check((magic,version,size,kind)==(b'glTF',2,len(raw),b'JSON'),'GLB header')
        d = json.loads(raw[20:20+n])
        binary = memoryview(raw)[28+n:]
        check(struct.unpack_from('<I4s',raw,20+n)==(len(binary),b'BIN\0'),'BIN header')
        def view(i):
            v=d['bufferViews'][i]
            start=v.get('byteOffset',0)
            return binary[start:start+v['byteLength']]
        def read(i):
            a=d['accessors'][i]
            return np.frombuffer(view(a['bufferView']),{5126:'<f4',5123:'<u2',5125:'<u4'}[a['componentType']]).reshape(a['count'],-1)
        s=io.BytesIO(scene)
        mark,nv,nf,nm=struct.unpack('<4sIII',s.read(16))
        check(mark==b'FM3D' and nm==len(d['materials']),'F3 header')
        v=np.frombuffer(s.read(44*nv),'<f4').reshape(nv,11)
        faces=np.frombuffer(s.read(16*nf),'<u4').reshape(nf,4)
        mats=np.frombuffer(s.read(32*nm),'<f4').reshape(nm,8)
        check(np.isfinite(v).all(),'nonfinite vertices')
        report.update(vertices=nv,triangles=nf,materials=nm,bounds=[v[:,:3].min(0).tolist(),v[:,:3].max(0).tolist()])
        world={}
        def visit(i,parent):
            node=d['nodes'][i]
            check(i not in world and not {'rotation','scale','matrix'}.intersection(node),('node transform',i))
            local=np.eye(4)
            local[:3,3]=node.get('translation',[0]*3)
            world[i]=parent@local
            for child in node.get('children',[]): visit(child,world[i])
        for i in d['scenes'][d['scene']]['nodes']: visit(i,np.eye(4))
        rigged=bool(d.get('skins'))
        if rigged:
            skin,=d['skins']
            bind=read(skin['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1)
            err=float(np.abs(np.array([world[i] for i in skin['joints']])@bind-np.eye(4)).max())
            report.update(bind_max_error=err,joints=len(bind),meshes=len(d['meshes']))
            check(err<1e-6 and len(world)==len(d['nodes']),'bind pose')
        else:
            report.update(joints=0,meshes=len(d['meshes']))
        nodes=[i for i in world if 'mesh' in d['nodes'][i]]
        check([d['nodes'][i]['mesh'] for i in nodes]==list(range(len(d['meshes']))),'mesh ordering')
        a=b=defaults=0
        we=0.
        for i,m in zip(nodes,d['meshes']):
            check(d['nodes'][i].get('skin')==(0 if rigged else None) and np.array_equal(world[i],np.eye(4)),m['name'])
            p,=m['primitives']
            at=p['attributes']
            x=read(at['POSITION'])
            info=d['accessors'][at['POSITION']]
            check(info['min']==x.min(0).tolist() and info['max']==x.max(0).tolist(),('bounds',m['name']))
            defaults+=int('COLOR_0' not in at)
            for k,l,h in [('POSITION',0,3),('NORMAL',3,6),('COLOR_0',6,9),('TEXCOORD_0',9,11)]:
                check(np.array_equal(read(at[k]) if k in at else np.ones_like(x),v[a:a+len(x),l:h]),(k,m['name']))
            if rigged:
                w,j=read(at['WEIGHTS_0']),read(at['JOINTS_0'])
                we=max(float(np.abs(w.sum(1)-1).max()),we)
                check(w.shape==j.shape==(len(x),4) and w.min()>=0 and we<1e-6 and j.max()<len(bind),('skin',m['name']))
            t=read(p['indices']).reshape(-1,3)
            f=faces[b:b+len(t)]
            check(p['mode']==4 and t.max()<len(x) and np.array_equal(t+a,f[:,:3]) and p['material']<nm and np.all(f[:,3]==p['material']),('faces',m['name']))
            a+=len(x)
            b+=len(t)
        check((a,b)==(nv,nf),'counts')
        report.update(implicit_white_meshes=defaults,weight_sum_max_error=we,exact=['positions','normals','UV','colors','indices','face materials'])
        maps=bool(d.get('images'))
        if maps:check(struct.unpack('<4sII',s.read(12))==(b'TEX0',1,nm),'texture header')
        count=0
        for i,m in enumerate(d['materials']):
            p=m['pbrMetallicRoughness']
            check(np.array_equal(mats[i,:5],np.float32([*p['baseColorFactor'][:3],p['roughnessFactor'],p['metallicFactor']])),('material',i))
            alpha=float(p['baseColorFactor'][3])
            check(0<alpha<=1 and np.isclose(alpha,-mats[i,5] if mats[i,5]<0 else 1),('opacity',i))
            check((m.get('alphaMode')=='BLEND')==(alpha<1),('alphaMode',i))
            if not maps:continue
            scale,ao=struct.unpack('<ff',s.read(8))
            for key,t in [('color',p.get('baseColorTexture')),('orm',p.get('metallicRoughnessTexture')),('normal',m.get('normalTexture'))]:
                w,h,c=struct.unpack('<III',s.read(12))
                check(bool(w*h*c)==bool(t),('map presence',i,key))
                if not t: continue
                png=view(d['images'][d['textures'][t['index']]['source']]['bufferView'])
                im=Image.open(io.BytesIO(png))
                check(im.size==(w,h) and im.tobytes()==s.read(w*h*c),('pixels',i,key))
                if key=='normal':check(np.isclose(scale,m['normalTexture']['scale']),('normal strength',i))
                if key=='orm':check(np.isclose(ao,m['occlusionTexture']['strength']) and m['occlusionTexture']['index']==p['metallicRoughnessTexture']['index'],('orm parameters',i))
                count+=1
        report.update(maps=count)
        check(not s.read() and count==len(d.get('images',[]))==len(d.get('textures',[])) and (glb.name!='FORMA_V4.glb' or count==9),'maps')
        report['exact'].extend(['PBR RGBA/roughness/metallic','decoded map pixels'])
        report['ok']=True
    try: audit()
    except Exception as e: report['failure']=str(e)
    output.write_text(json.dumps(report,indent=2)+'\n')
    if not report["ok"]:raise ValueError(report)
    return report

if __name__=="__main__":
    verify(*sys.argv[1:])
