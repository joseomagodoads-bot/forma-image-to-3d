"""Render six real views and a silent turntable with FORMA's own rasterizer."""
import argparse, concurrent.futures, json, os, subprocess
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from renderer_runner import compile_renderer

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--scene',required=True);ap.add_argument('--output',required=True);ap.add_argument('--frames',type=int,default=30);args=ap.parse_args()
    scene=Path(args.scene).resolve();out=Path(args.output).resolve();out.mkdir(parents=True,exist_ok=True);tmp=out/'frames';tmp.mkdir(exist_ok=True);exe=compile_renderer(out.parent/'renderer')
    specs=[('Front',0,0,.94,2.04),('Right',90,0,.94,2.04),('Back',180,0,.94,2.04),('Left',270,0,.94,2.04),('Top',0,89.5,.94,1.20),('Bottom',0,-89.5,.94,1.20)]
    def render(item):
        name,yaw,pitch,cy,extent,w,h,mode=item;ppm=tmp/(name+'.ppm');png=tmp/(name+'.png')
        subprocess.run([str(exe),str(scene),str(ppm),str(w*2),str(h*2),str(yaw),str(pitch),str(cy),str(extent),str(mode)],check=True,stdout=subprocess.DEVNULL,env={**os.environ,'OMP_NUM_THREADS':'2'})
        Image.open(ppm).resize((w,h),Image.Resampling.LANCZOS).save(png);ppm.unlink();return png
    tasks=[('view_'+str(i),a,b,c,d,600,850,0) for i,(n,a,b,c,d) in enumerate(specs)]
    tasks += [('turn_'+str(i).zfill(3),360*i/args.frames,0,.94,2.04,480,720,0) for i in range(args.frames)]
    tasks += [('clay',8,0,1.41,1.04,800,1120,1)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        paths=list(pool.map(render,tasks))
    try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',25)
    except OSError:font=ImageFont.load_default()
    board=Image.new('RGB',(1800,1840),'#101016');draw=ImageDraw.Draw(board)
    for i,(name,*_) in enumerate(specs):
        x=(i%3)*600;y=(i//3)*920;board.paste(Image.open(paths[i]),(x,y+52));draw.text((x+24,y+14),name,font=font,fill='#ddd9e5')
    board.save(out/'FORMA_v3_Six_Views.png')
    sequence=[Image.open(tmp/('turn_'+str(i).zfill(3)+'.png')).convert('RGB') for i in range(args.frames)]
    palette=sequence[0].quantize(colors=192)
    converted=[im.quantize(palette=palette,dither=Image.Dither.NONE) for im in sequence]
    converted[0].save(out/'FORMA_v3_Turntable_360.gif',save_all=True,append_images=converted[1:],duration=120,loop=0,optimize=False,disposal=2)
    Image.open(tmp/'clay.png').save(out/'FORMA_v3_Neutral_Geometry.png')
    Image.open(paths[0]).save(out/'FORMA_v3_Full_Body.png')
    (out/'render_manifest.json').write_text(json.dumps({'scene':str(scene),'views':[x[0] for x in specs],'turntable_frames':args.frames,'turntable_angle_step':360/args.frames,'source':'same exported model arrays, own rasterizer','inferred':'back, hidden body, hands, feet, lower dress'},indent=2),encoding='utf8')
    print('Six views, neutral geometry, full-body image and actual 360-degree GIF generated.')
if __name__=='__main__':main()
