"""Isolated CPU viewer for arbitrary FORMA projects."""
import os,shutil,hashlib,subprocess,tempfile
from PIL import Image
from pathlib import Path
D=Path(__file__).resolve().parent
def compile_local(dest):
    src=D/'studio.cpp'
    tag=hashlib.sha256(src.read_bytes()+(D/'software_render.cpp').read_bytes()).hexdigest()[:14]
    output=dest/('studio_'+tag+('.exe' if os.name=='nt' else ''))
    compiler=os.getenv('CXX') or shutil.which('g++') or shutil.which('clang++')
    if not compiler:raise RuntimeError('C++17 compiler needed for previews. Use --model-only to export the GLB.')
    # Compile the supplied sources into a private temporary file.
    cmd=[compiler,'-std=c++17','-O3',str(src),'-o',str(output)]
    proc=subprocess.run(cmd+['-fopenmp'],capture_output=True)
    if proc.returncode:subprocess.run(cmd,check=True)
    return output

class Stage:
    def __init__(self,dest,program,name='model'):
        self.dest=dest
        self.bin=program; self.mesh=dest/(name+'.f3');self.ao=dest/(name+'.field')
    def bake(self,n):
        subprocess.run([self.bin,'bake',self.mesh,self.ao,str(n)],check=True)
    def view(self,w,h,yaw,pitch,x,y,z,extent,mode=0,roll=0,ss=1,perspective=None):
        with tempfile.TemporaryDirectory(dir=self.dest) as d:
            target=Path(d)/'photo.ppm'
            subprocess.run([self.bin,'view',self.mesh,self.ao,target,
                *map(str,(w*ss,h*ss,yaw,pitch,x,y,z,extent,mode,roll)),
                *([] if perspective is None else [str(perspective[0]*ss),str(perspective[1])])],check=True)
            with Image.open(target) as im:
                return im.resize((w,h),Image.Resampling.LANCZOS)
    def save(self,name,*args,**kw):
        out=self.dest/(name+'.png')
        self.view(*args,**kw).save(out)
        print(out.name,flush=True)
