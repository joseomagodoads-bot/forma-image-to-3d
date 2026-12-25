"""Run bundled renderer: near and distant equal planes stop looking the same size."""
import tempfile,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from code_mesh import mesh
from scene_io import scene_binary
from local_stage import Stage,compile_local
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)
    def square(x,z,n):
        return mesh(n,[(x+u,v,z) for u,v in [(-.25,-.25),(.25,-.25),(.25,.25),(-.25,.25)]],[(0,1,2),(0,2,3)],'paper')
    scene_binary([square(-.62,.50,'near'),square(.62,-.50,'far')],{'paper':dict(color='#CCCCCC')},p/'model.f3')
    st=Stage(p,compile_local(p));st.bake(2)
    args=(400,300,0,0,0,0,0,2.4)
    def sizes(im):
        m=np.asarray(im)[:,:,0]>128
        return [int(m[:,:200].sum()),int(m[:,200:].sum())]
    a,b=sizes(st.view(*args,mode=2));c,d=sizes(st.view(*args,mode=2,perspective=(270.,2.5)))
    assert abs(a-b)<100 and min(a,b)>1000,(a,b)
    assert 2.08<c/d<2.43,(c,d)
    print('Actual CPU views: orthographic areas',a,b,'perspective areas',c,d)
