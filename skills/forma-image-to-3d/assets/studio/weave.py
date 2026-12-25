"""Periodic silk and lock textures. Columns cross the fibres, rows follow them."""
from pathlib import Path

import numpy as np
from PIL import Image


def _phase(n):
    return (np.arange(n) + .5) * (2*np.pi/n)


def _satin():
    u, v = _phase(512)[None, :], _phase(512)[:, None]
    # Five-end satin. Each binding point steps over by two threads.
    warp = 110*u + .23*np.sin(7*v+3*u) + .19*np.sin(17*u)
    weft = 90*v + .25*np.sin(5*u-6*v)
    tie = (.5 + .5*np.cos((warp-2*weft)/5))**5
    height = (.72-.43*tie)*np.cos(warp) + (.19+.42*tie)*np.cos(weft)
    return height + .08*np.sin(152*u + 2*np.sin(v))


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
    for name, seed in [('dress', 0), ('hair', 41), ('hair_mid', 97)]:
        if name not in mats:
            continue
        h = _locks(seed) if seed else _satin()
        valley = np.clip(.5-.5*h, 0, 1)
        dye = valley[..., None] * np.array([.95, 1., .72])
        color = 255 - dye*(19 if seed else 11)
        orm = np.stack([255-8*valley, 231+21*valley, np.zeros_like(h)], -1)
        # Central differences wrap across both boundaries, including the UV split.
        du, dv = [np.roll(h, 1, ax)-np.roll(h, -1, ax) for ax in (1, 0)]
        normal = np.stack([.29*du, .29*dv, np.ones_like(h)], -1)
        normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
        normal = 127.5*(1+normal)
        mat = mats[name]
        mat.update(normal_strength=.125 if seed else .08, occlusion_strength=.48)
        for key, rgb in [('color_map', color), ('normal_map', normal), ('orm_map', orm)]:
            path = directory / f'{name}_{key}.png'
            Image.fromarray(np.rint(rgb).astype(np.uint8)).save(path)
            mat[key] = str(path)
