"""Read and validate the actual binary exported by FORMA, using only stdlib + NumPy.

This functional check does not certify artistic likeness or renderer interoperability.
"""
from __future__ import annotations
import argparse, hashlib, json, struct
from pathlib import Path
import numpy as np

def load(path):
    data=Path(path).read_bytes()
    if len(data)<28:raise ValueError('Truncated GLB')
    magic,version,length=struct.unpack_from('<4sII',data)
    if (magic,version,length)!=(b'glTF',2,len(data)):raise ValueError('Invalid GLB header')
    chunks={};off=12
    while off<len(data):
        n,kind=struct.unpack_from('<I4s',data,off);off+=8
        if n%4 or off+n>len(data):raise ValueError('Invalid chunk boundary')
        chunks[kind]=data[off:off+n];off+=n
    doc=json.loads(chunks[b'JSON']);binary=chunks.get(b'BIN\0',b'')
    if doc['buffers'][0]['byteLength']>len(binary):raise ValueError('Truncated buffer')
    def accessor(idx):
        a=doc['accessors'][idx];v=doc['bufferViews'][a['bufferView']]
        dtype=np.dtype({5120:'i1',5121:'u1',5122:'<i2',5123:'<u2',5125:'<u4',5126:'<f4'}[a['componentType']])
        width={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']]
        start=v.get('byteOffset',0)+a.get('byteOffset',0);stride=v.get('byteStride',width*dtype.itemsize)
        needed=(a['count']-1)*stride+width*dtype.itemsize
        if start+needed>v.get('byteOffset',0)+v['byteLength'] or start+needed>len(binary):raise ValueError('Accessor outside bufferView')
        out=np.ndarray((a['count'],width),dtype=dtype,buffer=binary,offset=start,strides=(stride,dtype.itemsize)).copy()
        return out[:,0] if width==1 else out
    return doc,binary,accessor

def inspect(path):
    doc,binary,accessor=load(path);triangles=0;vertices=0;norm_error=0.;weight_error=0.;lo=np.full(3,np.inf);hi=-lo
    for view in doc['bufferViews']:
        if view.get('byteOffset',0)%4 or view.get('byteOffset',0)+view['byteLength']>len(binary):raise ValueError('BufferView alignment/range error')
    for mesh in doc['meshes']:
        for p in mesh['primitives']:
            if p.get('mode',4)!=4:raise ValueError('Expected triangles')
            at=p['attributes'];v=accessor(at['POSITION']);f=accessor(p['indices'])
            if not np.isfinite(v).all() or len(f)%3 or f.min()<0 or f.max()>=len(v):raise ValueError('Invalid geometry')
            n=accessor(at['NORMAL']);norm_error=max(norm_error,float(np.max(abs(np.linalg.norm(n,axis=1)-1))))
            if not np.isfinite(n).all() or norm_error>.02:raise ValueError('Invalid normals')
            uv=accessor(at['TEXCOORD_0'])
            if len(uv)!=len(v) or not np.isfinite(uv).all():raise ValueError('Invalid UVs')
            if 'COLOR_0' in at:
                c=accessor(at['COLOR_0'])
                if len(c)!=len(v) or not np.isfinite(c).all() or c.min()<0 or c.max()>1.00001:raise ValueError('Invalid vertex colors')
            if 'JOINTS_0' in at:
                j=accessor(at['JOINTS_0']);w=accessor(at['WEIGHTS_0']);weight_error=max(weight_error,float(np.max(abs(w.sum(axis=1)-1))))
                if len(w)!=len(v) or not np.isfinite(w).all() or w.min()<0 or j.max()>=len(doc['skins'][0]['joints']) or weight_error>.0001:raise ValueError('Invalid skin weights')
            triangles+=len(f)//3;vertices+=len(v);lo=np.minimum(lo,v.min(axis=0));hi=np.maximum(hi,v.max(axis=0))
    return {'valid':True,'file':Path(path).name,'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            'bytes':Path(path).stat().st_size,'meshes':len(doc['meshes']),'vertices':vertices,'triangles':triangles,
            'materials':len(doc['materials']),'embedded_images':len(doc.get('images',[])),
            'bounds':[lo.tolist(),hi.tolist()],'max_normal_length_error':norm_error,'max_weight_sum_error':weight_error,
            'checks':['GLB header/chunks','buffer ranges/alignment','finite geometry','index range','normal lengths','UV count','color range','joint ranges/weight sums'],
            'visual_likeness_checked':False,'external_viewer_checked':False}

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('file');ap.add_argument('--report');a=ap.parse_args();r=inspect(a.file);s=json.dumps(r,indent=2,ensure_ascii=False)
    if a.report:Path(a.report).write_text(s,encoding='utf8')
    print(s)
