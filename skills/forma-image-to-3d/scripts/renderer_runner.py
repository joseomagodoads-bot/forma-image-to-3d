"""Compile FORMA's own rasterizer with an available local C++ compiler."""
from pathlib import Path
import os,shlex,shutil,subprocess

def compile_renderer(target):
    target=Path(target);source=Path(__file__).with_name('software_render.cpp')
    if target.exists() and target.stat().st_mtime>=source.stat().st_mtime:return target
    command=shlex.split(os.environ.get('CXX',''))
    if not command:
        compiler=shutil.which('g++') or shutil.which('clang++')
        if not compiler:raise RuntimeError('No local C++17 compiler. GLB generation works; inspection render was not run.')
        command=[compiler]
    errors=[]
    for parallel in (True,False):
        args=command+['-std=c++17','-O3']+(['-fopenmp'] if parallel else [])+[str(source),'-o',str(target)]
        r=subprocess.run(args,capture_output=True,text=True)
        if r.returncode==0:return target
        errors.append(r.stderr)
    raise RuntimeError('Own rasterizer compilation failed: '+errors[-1][-2500:])
