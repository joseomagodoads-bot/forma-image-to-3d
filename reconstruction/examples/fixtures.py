"""Synthetic 2D input fixtures for testing image analysis, drawn entirely offline.
Run with python fixtures.py to regenerate the three RGB PNGs alongside this file.
No object labels, masks or geometry are provided to the downstream image reader.
"""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

S = 2
N = 600 * S
BG = (248, 247, 243)
y, x = np.mgrid[:N, :N].astype(np.float32) / S
rng = np.random.default_rng(31)


def path(start, *curves):
    """A closed silhouette from cubic Bezier segments in image pixels."""
    p = np.array(start)
    points = [tuple(p*S)]
    t = np.linspace(0, 1, 96)[:, None]
    for curve in curves:
        a,b,c = np.reshape(curve, (3,2))
        arc = (1-t)**3*p + 3*t*(1-t)**2*a + 3*t*t*(1-t)*b + t**3*c
        points.extend(map(tuple, arc*S))
        p = c
    mask = Image.new('1', (N,N))
    ImageDraw.Draw(mask).polygon(points, fill=1)
    return np.asarray(mask)


def ellipse(cx,cy,w,h):
    return ((x-cx)/w)**2 + ((y-cy)/h)**2 <= 1


def glow(u,v,w,h):
    return np.exp(-((x-u)/w)**2 - ((y-v)/h)**2)


def paint(mask, rgb, light=1., gleam=0.):
    for k, base in enumerate(rgb):
        layer = base*light + gleam
        pixels[...,k][mask] = layer if np.isscalar(layer) else layer[mask]


def grain(sz):
    a = rng.normal(size=(sz,sz)).astype(np.float32)
    return np.asarray(Image.fromarray(a).resize((N,N),Image.Resampling.BICUBIC))


def apple():
    body = path((295,151),
        (248,142,229,116,166,139), (56,180,48,314,106,432),
        (147,524,195,582,280,550), (329,533,345,572,403,546),
        (494,501,565,298,504,201), (442,102,384,119,295,151))
    r = ((x-296)/230)**2+((y-337)/222)**2
    skin = .60+.37*np.sqrt(np.clip(1-r,0,1))+.21*glow(175,225,145,150)
    skin += .055*glow(485,373,38,120)-.12*glow(368,493,162,135)
    skin += .023*grain(20)+.013*grain(120)+.014*grain(N)
    skin -= .46*glow(302,166,51,13)+.14*glow(326,155,57,28)
    light = 34*glow(182,225,100,65)+75*glow(165,224,32,35)
    light += 48*glow(183,205,32,12)+27*glow(423,172,42,15)
    light += 38*glow(148,252,12,26)+19*glow(495,263,16,69)
    paint(body,(228,24,32),skin,light)
    pixels[...,1][body] += (29*glow(157,392,92,110)+11*grain(25))[body]
    # Scattered lenticels on the skin.
    for i,j in rng.uniform([75,130],[525,554],(1600,2)):
        u,v = int(i*S),int(j*S)
        if body[v,u]:
            size = rng.integers(1,4)
            patch = pixels[v:v+size,u:u+size]
            patch += rng.uniform(.1,.45)*((255,190,114)-patch)
    stem = path((294,170), (294,132,281,95,251,68),
                (247,61,258,54,266,56), (296,91,309,132,306,170),
                (302,173,298,173,294,170))
    paint(stem,(103,59,29),.84+.08*grain(150),45*glow(285,107,7,29))
    paint(ellipse(259,62,8,4),(178,121,64))
    leaf = path((290,111),(334,38,386,44,460,34),
                (429,84,380,148,290,111))
    vein = y-(112-.28*(x-290)-.001*(x-290)**2)
    l = .81+.35*glow(388,62,88,42)+.035*grain(130)+.20*(vein<0)
    paint(leaf,(70,127,35),l,40*np.exp(-(vein/1.6)**2))
    paint(leaf & (np.abs(vein)<1.1),(154,181,66))


def mug():
    # Handle first, so the body occludes its inner ends.
    d = np.sqrt(((x-435)/104)**2+((y-300)/124)**2)
    ring = (d<1.17)&(d>.745)
    gloss = 23*np.exp(-((d-.94)/.115)**2)+33*glow(513,213,35,19)
    paint(ring,(23,162,158),.81+.19*(301-y)/125+.11*grain(9),gloss)
    body = path((48,105),(49,201,54,386,94,450),(118,491,145,483,153,506),
        (188,526,291,526,327,506),(336,481,363,492,387,450),
        (426,386,432,201,433,105),(361,84,107,84,48,105))
    u = (x-240)/192
    v = y-25*(1-u*u)
    light = .68+.33*np.sqrt(np.clip(1-u*u,0,1))-.21*u-.15*glow(267,484,162,43)
    light += .011*grain(N)+.012*grain(150)
    sheen = 28*glow(132,244,74,218)+37*glow(99+.00033*(y-151)**2,239,15,154)
    sheen += 32*glow(401-.00025*(y-150)**2,242,9,176)
    sheen += 14*glow(177,183,34,67)+10*np.sin(.33*x)*np.clip((y-300)/180,0,1)
    paint(body,(17,168,164),light,sheen)
    paint(body & (v>474),(190,144,83),light,8)
    paint(body & (abs(v-408)<4),(242,193,112),light,8)
    paint(body & (abs(v-422)<1.7),(244,210,148),light,8)
    paint(ellipse(240,105,192.5,31),(110,211,197),light,35)
    paint(ellipse(240,105,182,21),(11,107,105),.58+.64*glow(332,92,145,28),8)
    paint(ellipse(240,105,192,31) & ~ellipse(240,105,191,28) & (y>105),
          (48,181,175),light,34)


def bottle():
    body = path((252,72),(252,108,259,143,227,165),
        (199,186,187,206,187,240),(187,353,187,464,187,528),
        (187,553,199,564,221,564),(250,566,350,566,379,564),
        (401,564,413,553,413,528),(413,464,413,353,413,240),
        (413,206,401,186,373,165),(341,143,348,108,348,72))
    w = np.interp(y,[125,145,170,190,220,245],[48,52,80,100,112,113])
    u = (x-300)/w
    v = y - 9*(1-u*u)
    light = .71+.25*np.sqrt(np.clip(1-u*u,0,1))-.12*u+.006*grain(N)
    light -= .14*glow(299,558,196,13)+.11*glow(316,98,87,15)
    sheen = 23*np.exp(-((u+.64)/.21)**2)+14*np.exp(-((u-.92)/.07)**2)
    paint(body,(118,169,148),light,sheen)
    paint(body & (v>255)&(v<456),(231,218,181),light,sheen)
    for h,b,c in [(235,5,(202,152,79)),(270,3,(84,121,101)),(440,3,(84,121,101)),
                  (475,5,(202,152,79)),(515,20,(52,100,86))]:
        paint(body & (np.abs(v-h)<b),c,light,sheen)
    # Minimal sunrise emblem on the ivory band.
    paint(ellipse(300,351,38,38)&(y<358),(200,107,57),light)
    for i in range(3):
        wave = 364+10*i+3*np.sin((x-300)/10)
        paint((abs(y-wave)<2)&(abs(x-300)<49-i*7),(73,111,94),light)
    cap = ((abs(x-300)<60)&(y>=41)&(y<=87))|ellipse(300,41,60,8)|ellipse(300,87,60,8)
    rib = 6*np.cos(68*np.arcsin(np.clip((x-300)/60,-1,1)))
    paint(cap,(40,83,70),.93-(x-300)/155,12*glow(268,64,19,58)+rib)
    paint(ellipse(300,41,60,8),(98,138,120))
    paint(cap & (abs(y-(79+6*(1-((x-300)/60)**2)))<3),(195,143,67),light,sheen)


if __name__ == '__main__':
    for draw in (apple,mug,bottle):
        pixels = np.full((N,N,3), BG, np.float32)
        draw()
        image = Image.fromarray(np.clip(pixels,0,255).astype(np.uint8))
        image.resize((600,600),Image.Resampling.LANCZOS).save(Path(__file__).with_name(draw.__name__+'.png'))
