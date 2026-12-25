#!/usr/bin/env python3
"""Independent synthetic test. Run python3 unseen.py SKILL_PATH/scripts

The test leaves the reconstructor unchanged. Each input contains a single
front view. The analytic side projection is reserved for evaluation.
"""
from pathlib import Path
from hashlib import sha256
from tempfile import TemporaryDirectory
import argparse
import json
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image


def subjects():
    """Centered solids in pixels, with z as depth."""
    y, x = np.mgrid[-160:160, -160:160] + .5
    z = x
    # Torus of major radius 95 and tube radius 33.
    ring = abs(np.hypot(x, y) - 95) <= 33
    side = np.hypot(z, np.maximum(abs(y) - 95, 0)) <= 33
    rgba = np.zeros((*ring.shape, 4), dtype=np.uint8)
    rgba[ring] = [235, 76, 34, 255]
    rgba[ring & (np.minimum(abs(x),abs(y)) < 15)] = [255, 249, 228, 255]
    yield 'A', 'Life ring', Image.fromarray(rgba), ring, side, 0, 66
    # Chew toy formed by four spheres and a horizontal capsule.
    bone = (np.hypot(abs(x)-86, abs(y)-21) <= 36) | (np.hypot(np.maximum(abs(x)-86, 0), y) <= 18)
    side = (np.hypot(z, abs(y)-21) <= 36) | (np.hypot(z, y) <= 18)
    rgb = np.full((*bone.shape, 3), [247, 246, 234], dtype=np.uint8)
    rgb[bone] = [22, 142, 161]
    rgb[bone & (abs(x) < 45) & ((x % 16) < 6)] = [240, 193, 50]
    yield 'B', 'Bone-shaped chew toy', Image.fromarray(rgb), bone, side, 2, 72


def raster(xy, faces):
    """Orthographic coverage at pixel centers, independent of the output mask."""
    pixels = np.zeros((320,320), bool)
    for i in range(0,len(faces),4096):
        tri = xy[faces[i:i+4096]] + 159.5
        low = np.ceil(tri.min(1)).astype(int)
        high = np.floor(tri.max(1)).astype(int)
        size = np.maximum(high-low+1,0)
        counts = size.prod(1)
        ids = np.repeat(np.arange(len(tri)),counts)
        k = np.arange(len(ids)) - (counts.cumsum()-counts)[ids]
        cols = size[ids,0]
        x,y = low[ids].T + np.array([k%cols,k//cols])
        ax, ay = tri[ids].transpose(2,0,1)
        cross = ((x[:,None]-ax)*(np.roll(ay,-1,1)-ay)
                 -(y[:,None]-ay)*(np.roll(ax,-1,1)-ax))
        hit = (np.all(cross>=0,1) | np.all(cross<=0,1)) & (np.ptp(cross,1)>0)
        pixels[y[hit],x[hit]] = True
    return pixels


def compare(dest, label, actual, expected):
    rgb = np.zeros((*actual.shape,3),np.uint8)
    rgb[expected] = [50,145,250]
    rgb[actual] = [254,97,72]
    rgb[expected & actual] = [230,230,230]
    Image.fromarray(rgb).save(dest/(label+'.png'))
    return round(float((actual & expected).sum()/(actual | expected).sum()),6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scripts', type=Path, help='Directory containing reconstruct.py and inspect_glb.py')
    parser.add_argument('--out', type=Path, default=Path.cwd()/'forma_holdout')
    options = parser.parse_args()
    base = options.out.resolve()
    base.mkdir(exist_ok=True, parents=True)
    scripts = options.scripts.resolve()
    sys.dont_write_bytecode = True
    sys.path.insert(0,str(scripts))
    from inspect_glb import load

    def run(path,dest):
        subprocess.run([sys.executable,'-B',str(scripts/'reconstruct.py'),'--subject-category','object','--form','medial',
                        '--samples','156','--image',str(path),'--out',str(dest)],
                       stdout=subprocess.DEVNULL, check=True)
        report=json.loads((dest/'audit.json').read_text(encoding='utf-8'))
        doc,_,get=load(dest/'model.glb')
        prim=doc['meshes'][0]['primitives'][0]
        vertices=get(prim['attributes']['POSITION'])
        faces=get(prim['indices']).reshape(-1,3)
        return report, vertices, faces

    tests=[]
    with TemporaryDirectory(dir=base) as scratch:
        tmp=Path(scratch)
        for ident, name, image, front, side, euler, thickness in subjects():
            path=tmp/(ident+'.png')
            image.save(path)
            dest=tmp/ident
            report, vertices, faces=run(path,dest)
            geo=report['geometry']
            # The exporter centers X/Z, places the base at zero, and normalizes
            # the longest dimension to two. Restore the known physical unit.
            span=np.ptp(np.where(front)[1])+1
            v=vertices.astype(float)*float(span)/2
            v[:,1]=v[:,1].max()/2-v[:,1]
            actual_front=raster(v[:,[0,1]],faces)
            actual_side=raster(v[:,[2,1]],faces)
            a=compare(dest,'front_diff',actual_front,front)
            b=compare(dest,'side_diff',actual_side,side)
            seg=np.asarray(Image.open(dest/'mask.png'))>127
            valid=bool(np.array_equal(seg,front) and geo['valid'] and not geo['open_edges']
                       and not geo['nonmanifold_edges'] and geo['euler']==euler
                       and a>=.96 and b>=.80 and actual_front[160,160]==front[160,160])
            tests.append(dict(id=ident, subject=name, synthetic=True,
                              input_sha256=report['input_sha256'], segmentation=report['segmentation']['method'],
                              mask_pixel_errors=int(np.count_nonzero(seg!=front)),
                              position_sha256=sha256(vertices.tobytes()).hexdigest(),
                              index_sha256=sha256(faces.tobytes()).hexdigest(),
                              vertices=len(v), triangles=len(faces), euler_expected=euler,
                              euler=geo['euler'], open_edges=geo['open_edges'], nonmanifold_edges=geo['nonmanifold_edges'],
                              front_iou=a, unseen_side_iou=b, depth_px_expected=thickness,
                              depth_px_observed=round(float(np.ptp(v[:,2])),3), passed=valid))
            if ident=='A':
                with TemporaryDirectory() as check:
                    renamed = Path(check)/'B.png'
                    shutil.copyfile(path,renamed)
                    _, vv, ff = run(renamed,Path(check)/'model')
                    invariant=bool(np.array_equal(vertices,vv) and np.array_equal(faces,ff))
        different=all(tests[0][k]!=tests[1][k] for k in ('position_sha256','index_sha256'))
        result=dict(method='medial',samples=156,inputs='Synthetic front views only, 320 by 320 pixels.',
                    criterion='Exact mask, valid GLB, preserved center, expected Euler number, zero open or nonmanifold edges, front IoU >= 0.96 and side IoU >= 0.80.',
                    comparison='GLB projections normalized by longest known dimension. Gray means agreement, blue means missing and coral means excess.',
                    cases=tests, same_mesh_after_renaming_A_as_B=invariant,
                    different_positions_and_indices=different, passed=bool(invariant and different and all(t['passed'] for t in tests)),
                    caveats=['Circular sections suit the medial assumption. The reference side view was withheld.',
                             'Absolute scale is supplied only during evaluation. A single view leaves depth ambiguous.',
                             'Two cases cannot establish artistic fidelity, performance on complex photos, unseen colors or absence of self-intersection.'])
        shutil.copytree(tmp,base/'holdout',dirs_exist_ok=True)
    text=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
    (base/'unseen.json').write_text(text+'\n', encoding='utf-8')
    print(text)
    if not result['passed']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
