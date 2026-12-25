"""Periodic sports knit and lock textures. Columns cross the fibres."""
from pathlib import Path

import numpy as np
from PIL import Image


def _phase(n):
    return (np.arange(n) + .5) * (2*np.pi/n)


# Inferred stitch counts follow the UV spans of the torso, trim and leg panels.
# The reference resolves the folds but does not resolve individual yarns.
_KNIT = {
    'yellow': (1024, 512, 164, 84, .07),
    'green': (512, 128, 84, 16, .52),
    'navy': (512, 512, 76, 78, .11),
}
_HAIR = {'hair_dark': 62, 'hair': 41, 'hair_mid': 97, 'hair_light': 83}


def _knit(width, height, wales, courses, rib):
    u, v = _phase(width)[None, :], _phase(height)[:, None]
    # Bow successive rows of yarn around each wale to form paired loop legs.
    # Integer frequencies keep the small variations in tension periodic.
    x = wales*u + .16*np.sin(5*v+7*u) + .08*np.cos(3*v-17*u)
    y = courses*v + .20*np.sin(6*u-2*v) + .11*np.sin(11*v+9*u)
    stitch = y + 1.85*np.cos(x)
    loop = .49*np.cos(stitch) + .27*np.cos(x) - .15*np.cos(2*x)
    return (1-rib)*loop + rib*np.cos(x) + .06*np.cos(2*y-x)


def _locks(seed):
    u, v = _phase(512)[None, :], _phase(128)[:, None]
    rng = np.random.default_rng(seed)
    # A gentle lateral drift keeps the fine strands together as a lock turns.
    s = u + .012*np.sin(v+3*u) + .006*np.cos(2*v-7*u)
    height = np.zeros_like(s)
    for freq in rng.choice(np.arange(19, 117), 18, replace=False):
        a, b = rng.uniform(0, 2*np.pi, 2)
        height += np.cos(freq*s + a + .62*np.sin(v+b)) / np.sqrt(freq)
    return np.tanh(1.45*height)


def apply(mats, directory):
    """Attach PNGs in glTF channel order. Only the colour map uses sRGB."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for name in (*_KNIT, *_HAIR):
        if name not in mats:
            continue
        hair = name in _HAIR
        h = _locks(_HAIR[name]) if hair else _knit(*_KNIT[name])
        valley = np.clip(.5-.5*h, 0, 1)
        dye = [24., 29., 33.] if hair else [9., 9., 9.]
        color = 255 - valley[..., None]*dye
        rough = 231+21*valley if hair else 240+15*valley
        orm = np.stack([255-8*valley, rough, np.zeros_like(h)], -1)
        # Central differences wrap across both boundaries, including the UV split.
        du, dv = [np.roll(h, 1, ax)-np.roll(h, -1, ax) for ax in (1, 0)]
        normal = np.stack([.29*du, .29*dv, np.ones_like(h)], -1)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        normal = 127.5*(1+normal)
        mat = mats[name]
        mat.update(normal_strength=.18 if hair else .12, occlusion_strength=.48)
        for key, rgb in [('color_map', color), ('normal_map', normal), ('orm_map', orm)]:
            path = directory / f'{name}_{key}.png'
            Image.fromarray(np.rint(rgb).astype(np.uint8)).save(path)
            mat[key] = str(path)
