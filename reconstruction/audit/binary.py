#!/usr/bin/env python3
"""Independent binary inspection of the Brazil 10 GLB.
Run python audit/binary.py release/model.glb audit/binary.json
Screen right has a raised hand and an elevated heel. The floor, depth and
joint positions are inferred. Poses below test binding, not collision clearance."""
import collections, hashlib, io, json, struct, sys
from pathlib import Path
import numpy as np
from PIL import Image

def check(ok, msg):
    if not ok:
        raise ValueError(msg)

def audit(path, r):
    buf = path.read_bytes()
    r['sha256'] = hashlib.sha256(buf).hexdigest()
    magic, version, size, n, tag = struct.unpack_from('<4sIII4s',buf)
    check((magic,version,size,tag)==(b'glTF',2,len(buf),b'JSON') and n%4==0,'GLB header')
    d = json.loads(buf[20:20+n])
    length,tag = struct.unpack_from('<I4s',buf,20+n)
    b = memoryview(buf)[28+n:]
    check(tag==b'BIN\0' and length==len(b) and 0<=length-d['buffers'][0]['byteLength']<4,'BIN length')
    def view(i):
        v=d['bufferViews'][i]
        start=v.get('byteOffset',0)
        check(v['buffer']==0 and 0<=start<=d['buffers'][0]['byteLength']-v['byteLength'],'buffer view')
        return b[start:start+v['byteLength']]
    def acc(i):
        a=d['accessors'][i]
        dt=np.dtype({5121:'u1',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']])
        k={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
        j=a['bufferView']
        s=d['bufferViews'][j].get('byteStride',dt.itemsize*k)
        x=np.ndarray((a['count'],k),dt,view(j),a.get('byteOffset',0),(s,dt.itemsize))
        check(np.isfinite(x).all(),f'nonfinite accessor {i}')
        for key,fn in [('min',np.min),('max',np.max)]:
            if key in a:
                check(np.array_equal(fn(x,axis=0),np.array(a[key],dtype=dt)),f'bad bounds {i}')
        return x/np.iinfo(dt).max if a.get('normalized') else x
    data=list(map(acc,range(len(d['accessors']))))
    nodes=d['nodes']
    skin,=d['skins']
    ids=skin['joints']
    names=[nodes[i]['name'] for i in ids]
    check(len(set(ids))==len(set(names))==len(ids),'joint uniqueness')
    inv=data[skin['inverseBindMatrices']].astype(float).reshape(-1,4,4).transpose(0,2,1)
    check(len(inv)==len(ids),'inverse bind count')
    def world(rot=None,angle=0):
        matrices={}
        def visit(i,parent):
            check(i not in matrices,'cycle or duplicate parent')
            node=nodes[i]
            check(not {'matrix','scale','rotation'}.intersection(node),'expected translation-only rest nodes')
            t=np.eye(4)
            t[:3,3]=node.get('translation',[0,0,0])
            if i==rot:
                c,s=np.cos(angle),np.sin(angle)
                t[1:3,1:3]=[[c,-s],[s,c]]
            matrices[i]=parent@t
            for j in node.get('children',[]): visit(j,matrices[i])
        for i in d['scenes'][d['scene']]['nodes']: visit(i,np.eye(4))
        check(len(matrices)==len(nodes),'unreachable nodes')
        return np.array([matrices[i] for i in ids])
    rest=world()
    error=np.max(abs(rest@inv-np.eye(4)))
    links=[(i,ids.index(k)) for i,j in enumerate(ids) for k in nodes[j].get('children',[]) if k in ids]
    check(len(links)==len(ids)-1 and ids[0]==skin['skeleton'],'joint tree')
    def lengths(w):
        return np.array([np.linalg.norm(w[i,:3,3]-w[j,:3,3]) for i,j in links])
    r['rig']={'joints':len(ids),'links':len(links),'shortest_link_m':lengths(rest).min(),'bind_max_error':error}
    check(error<1e-6 and lengths(rest).min()>0,'rest transform')
    alpha={}
    for i,im in enumerate(d['images']):
        with Image.open(io.BytesIO(view(im['bufferView']))) as img:
            img.load()
            alpha[i]=[x/255 for x in img.convert('RGBA').getchannel('A').getextrema()]
    used=set()
    transparent={}
    mapped=set()
    for i,m in enumerate(d['materials']):
        p=m['pbrMetallicRoughness']
        a=p.get('baseColorFactor',[1]*4)[3]
        limits=[a,a]
        for k,slot in {**p,**m}.items():
            if k.endswith('Texture'):
                check(slot.get('texCoord',0)==0,'missing UV set')
                src=d['textures'][slot['index']]['source']
                check(src in alpha,'texture source')
                mapped.add(i)
                used.add(src)
                if k=='baseColorTexture': limits=[a*x for x in alpha[src]]
        mode=m.get('alphaMode','OPAQUE')
        check(0<=limits[0]<=limits[1]<=1 and limits[1]>0,'alpha range')
        check(mode!='OPAQUE' or limits[0]==1,'ignored alpha')
        if mode!='OPAQUE':
            transparent[m['name']]=dict(mode=mode,alpha=limits,double_sided=m.get('doubleSided',False))
    r['materials']={'count':len(d['materials']),'images_decoded':len(alpha),'images_referenced':len(used),'transparent':transparent}
    meshes={n['mesh']:n.get('skin') for n in nodes if 'mesh' in n}
    check(len(meshes)==len(d['meshes']) and set(meshes.values())=={0},'skin assignments')
    lo=np.full(3,np.inf)
    hi=-lo
    uvlo,uvhi=lo[:2].copy(),hi[:2].copy()
    count=collections.Counter(vertices=0,triangles=0,zero_area=0,uv_collapsed=0,mapped_uv_collapsed=0,uv_outside_unit=0)
    ground={}
    outside=collections.Counter()
    influence=np.zeros(len(ids),int)
    werr=nerr=0.
    bent={'L':[],'R':[]}
    handsets={}
    for side,prefix in [('L','Relaxed_'),('R','Raised_')]:
        digits=['index','middle','ring','little','thumb']
        if side=='R': digits=[s.title() for s in digits]
        handsets[side]={prefix+'palm',*(prefix+s+suffix for s in digits for suffix in ('','_nail'))}
    check(len({m['name'] for m in d['meshes']})==len(d['meshes']),'duplicate mesh names')
    issues={}
    for idx,m in enumerate(d['meshes']):
        name=m['name']
        for prim in m['primitives']:
            check(prim.get('mode',4)==4,'non-triangle')
            at={k:data[v] for k,v in prim['attributes'].items()}
            p,n,u,j,w=[at[k] for k in ['POSITION','NORMAL','TEXCOORD_0','JOINTS_0','WEIGHTS_0']]
            check(len(set(map(len,at.values())))==1 and j.max()<len(ids) and w.min()>=0 and w.max()<=1,name+' attributes')
            if 'COLOR_0' in at:
                c=at['COLOR_0']
                check(c.min()>=0 and c.max()<=1,name+' color')
                if c.shape[1]==4 and c[:,3].min()!=1: count['nontrivial_vertex_alpha']+=len(c)
            f=data[prim['indices']].reshape(-1,3)
            check(f.max()<len(p) and prim['material']<len(d['materials']),name+' indices')
            influence+=np.bincount(j[w>0],minlength=len(ids))
            werr=max(werr,abs(w.astype(float).sum(1)-1).max())
            nerr=max(nerr,abs(np.linalg.norm(n,axis=1)-1).max())
            lo,hi=np.minimum(lo,p.min(0)),np.maximum(hi,p.max(0))
            uvlo,uvhi=np.minimum(uvlo,u.min(0)),np.maximum(uvhi,u.max(0))
            count.update(vertices=len(p),triangles=len(f),mixed_weights=int(((w>0).sum(1)>1).sum()),uv_outside_unit=int(((u<0)|(u>1)).any(1).sum()))
            a,b1,c=p.astype(float)[f].transpose(1,0,2)
            area=np.linalg.norm(np.cross(b1-a,c-a),axis=1)
            x,y,z=u.astype(float)[f].transpose(1,0,2)
            du,dv=(y-x).T
            eu,ev=(z-x).T
            bad=int((area==0).sum())
            flat=int((du*ev==dv*eu).sum())
            count.update(zero_area=bad,uv_collapsed=flat)
            if prim['material'] in mapped:
                outside_count=int(((u<0)|(u>1)).any(1).sum())
                if outside_count: outside[d['materials'][prim['material']]['name']]+=outside_count
                count.update(mapped_uv_collapsed=flat,mapped_triangles=len(f),mapped_uv_outside_unit=outside_count)
            if bad or flat: issues[name]=[bad,flat]
            if name in ('Sandal_sole_L','Sandal_sole_R'):
                # Rear and front depth deciles distinguish the lifted heel from the planted sole.
                rear,front=np.quantile(p[:,2],[.1,.9])
                ground[name]={'minimum_y_m':float(p[:,1].min()),'within_0.5mm':int((p[:,1]<=.0005).sum()),
                              'heel_minimum_y_m':float(p[p[:,2]<=rear,1].min()),
                              'toe_minimum_y_m':float(p[p[:,2]>=front,1].min())}
            for side in 'LR':
                elbow=names.index('forearm_'+side)
                wrist=names.index('hand_'+side)
                if (name in handsets[side] or name in ('Arm_'+side,'Set_in_sleeve_'+side,'Forest_folded_cuff_'+side)
                        or np.any(((j==elbow)|(j==wrist))&(w>0))):
                    bent.setdefault(side,[]).append((name,p.astype(float),j,w,f))
    r['geometry']=dict(count,meshes=len(meshes),normal_length_max_error=float(nerr),weight_sum_max_error=float(werr),unweighted_joints=[k for k,v in zip(names,influence) if v==0],bounds_m=[lo.tolist(),hi.tolist()],uv_bounds=[uvlo.tolist(),uvhi.tolist()],zero_area_and_collapsed_uv_by_mesh=issues)
    r['geometry']['mapped_uv_outside_by_material']=dict(outside)
    r['geometry']['default_repeat_sampler']=all('sampler' not in tex for tex in d['textures'])
    r['ground']=ground
    r['elbows']={}
    failures=[]
    for side in 'LR':
        e,h=names.index('forearm_'+side),names.index('hand_'+side)
        angles=[0,-2,-4,-6,-8,-6,-4,-2,0,2,4,6,8,6,4,2,0]
        check((names.index('arm_'+side),e) in links and (e,h) in links,'arm chain '+side)
        states=[world(ids[e],np.deg2rad(angle)) for angle in angles]
        transforms=[s@inv for s in states]
        def deform(t,p,j,w):
            out=np.zeros_like(p)
            for k in range(4):
                ix=w[:,k]>0
                if not ix.any(): continue
                a=t[j[ix,k],:3]
                out[ix]+=w[ix,k,None]*(np.einsum('nij,nj->ni',a[:,:,:3],p[ix])+a[:,:,3])
            return out
        ret=src=step=strain=0.
        moved={}
        shoulder=rest[names.index('arm_'+side),:3,3]
        hand_error=shoulder_drift=0.
        tested=set()
        arm_tested=False
        hand_influence={}
        strain_by_mesh={}
        arm_edge_stats={}
        for name,p,j,w,f in bent[side]:
            positions=[deform(t,p,j,w) for t in transforms]
            base,tip=positions[0],positions[4]
            src=max(src,np.linalg.norm(base-p,axis=1).max())
            ret=max(ret,np.linalg.norm(base-positions[-1],axis=1).max())
            step=max(step,max(np.linalg.norm(a-b,axis=1).max() for a,b in zip(positions,positions[1:])))
            moved[name]=np.linalg.norm(base-tip,axis=1).max()
            if name in handsets[side]:
                tested.add(name)
                hand_influence[name]=int(((j==h)&(w>0)).any(1).sum())
                # Rotating the forearm should carry the entire palm and all digits
                # together. Compare to the rigid transform of the forearm.
                for k in (4,12):
                    a=transforms[k][e]
                    expected=p@a[:3,:3].T+a[:3,3]
                    hand_error=max(hand_error,np.linalg.norm(positions[k]-expected,axis=1).max())
            if name=='Arm_'+side:
                arm_tested=True
                near=np.linalg.norm(p-shoulder,axis=1)<.05
                check(near.any(),'shoulder region '+side)
                for k in (4,12):
                    shoulder_drift=max(shoulder_drift,np.linalg.norm(positions[k][near]-base[near],axis=1).max())
            if name in ('Arm_'+side,'Set_in_sleeve_'+side,'Forest_folded_cuff_'+side):
                def edges(q):
                    tri=q[f]
                    return np.linalg.norm(tri-np.roll(tri,1,axis=1),axis=2)
                a=edges(base)
                ok=a>1e-5
                strain_by_mesh[name]=max(abs(edges(positions[k])[ok]/a[ok]-1).max() for k in (4,12))
                strain=max(strain,strain_by_mesh[name])
                if name=='Arm_'+side:
                    # One observation per undirected indexed edge, excluding
                    # edges below the same 10 micrometre threshold as above.
                    pair=np.stack([f,np.roll(f,1,axis=1)],axis=-1)[ok]
                    unique=np.unique(np.sort(pair,axis=1),axis=0,return_index=True)[1]
                    original=a[ok][unique]
                    for k in (4,12):
                        changed=edges(positions[k])[ok][unique]
                        delta=abs(changed/original-1.)
                        peak=delta.argmax()
                        arm_edge_stats[str(angles[k])]=dict(edges=int(len(delta)),
                            above_30_percent=int((delta>.30).sum()),relative_change_p95=float(np.quantile(delta,.95)),
                            max_relative_change=float(delta[peak]),peak_edge_at_rest_mm=float(1000*original[peak]),
                            peak_edge_in_pose_mm=float(1000*changed[peak]))
        link=max(abs(lengths(s)-lengths(rest)).max() for s in states)
        pivot=max(np.linalg.norm(s[e,:3,3]-rest[e,:3,3]) for s in states)
        palm='Relaxed_palm' if side=='L' else 'Raised_palm'
        motion=moved.get(palm,0.)
        r['elbows'][side]=dict(local_x_degrees=angles,affected_meshes=sum(bool(v>1e-6) for v in moved.values()),
            hand_displacement_m=motion,peak_step_m=step,arm_sleeve_max_relative_edge_change_over_10um=strain,
            edge_change_by_mesh=strain_by_mesh,arm_edges_by_degrees=arm_edge_stats,
            pivot_drift_m=pivot,bone_length_error_m=link,
            rest_vs_source_m=src,return_vs_rest_m=ret,shoulder_drift_m=shoulder_drift,
            hand_max_rigid_error_m=hand_error,hand_weighted_vertices_by_mesh=hand_influence,
            hand_missing=sorted(handsets[side]-tested))
        if not arm_tested or tested!=handsets[side] or not all(hand_influence.values()):
            failures.append('Missing arm, digit or hand attachment '+side)
        if motion<.001 or max(src,ret,link,pivot,shoulder_drift,hand_error)>1e-6:
            failures.append('Elbow pose or hand tracking '+side)
        if strain>.3:
            r['warnings'].append('Edge strain above 30% at elbow test '+side)
    warnings=r['warnings']
    if count['zero_area']: warnings.append('Zero-area geometry')
    if count['mapped_uv_collapsed']: warnings.append('Collapsed UV triangles on textured materials')
    if transparent: warnings.append('Blended layers may require per-view depth sorting. No renderer was tested.')
    if r['geometry']['unweighted_joints']: warnings.append('Joints without direct vertex influence are listed under geometry.')
    check(len(ground)==2 and lo[1]>=-1e-6 and all(x['within_0.5mm'] for x in ground.values()),'footwear contact within 0.5 mm')
    check(all(x['toe_minimum_y_m']<=.0005 for x in ground.values()),'toe contact')
    check(ground['Sandal_sole_L']['heel_minimum_y_m']<=.0005 and
          ground['Sandal_sole_R']['heel_minimum_y_m']>.005,'heel posture')
    check(not failures,', '.join(failures))
    check(werr<=1e-5 and nerr<1e-3,'weights or normals')
    r['ok']=True

if __name__=='__main__':
    report={'ok':False,'warnings':[]}
    try:
        audit(Path(sys.argv[1]),report)
    except Exception as exc:
        report['error']=repr(exc)
    Path(sys.argv[2]).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    sys.exit(0 if report['ok'] else 1)
