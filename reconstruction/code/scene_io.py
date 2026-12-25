"""FORMA scene serialization for the original CPU rasterizer.

The original FM3D header/arrays are unchanged. An optional little-endian TEX0
suffix contains uint32 version=1, uint32 material_count, followed for each
material by float32 normal_strength/occlusion_strength and three RGB images
(color, ORM, normal). Each image has uint32 width/height/channels, then uint8
row-major pixels; absent images have a zero header and no data. Rows increase
with UV V, matching glTF. Color pixels remain sRGB; ORM/normal are linear data.
Old readers ignore the suffix and the new reader also accepts old FM3D files.
Only NumPy mathematics and Pillow PNG decoding are used.
"""
from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
from PIL import Image

from code_mesh import _linear, hexrgb, normals


def _write_texture(fh, path):
    if not path:
        fh.write(struct.pack('<III', 0, 0, 0))
        return
    with Image.open(Path(path)) as image:
        pixels = np.asarray(image.convert('RGB'), dtype=np.uint8)
    height, width, channels = pixels.shape
    if not (0 < width <= 16384 and 0 < height <= 16384):
        raise ValueError(f'Invalid texture dimensions: {path}')
    fh.write(struct.pack('<III', width, height, channels))
    fh.write(pixels.tobytes(order='C'))


def scene_binary(parts, mats, path):
    """Write exactly the same meshes/materials used by the GLB exporter."""
    allv, allf = [], []
    index = 0
    mnames = list(dict.fromkeys(p['material'] for p in parts))
    mm = {name: i for i, name in enumerate(mnames)}
    for part in parts:
        vertices = np.asarray(part['vertices'], np.float32)
        faces = np.asarray(part['faces'], np.uint32)
        ns = part.get('normals')
        if ns is None:
            ns = normals(vertices, faces)
        colors = part.get('colors')
        if colors is None:
            colors = np.ones((len(vertices), 3), np.float32)
        colors = np.clip(np.asarray(colors, np.float32), 0, 1)
        uv = np.asarray(part.get('uv', np.zeros((len(vertices), 2))), np.float32)
        allv.append(np.column_stack([vertices, ns, colors, uv]).astype('<f4'))
        allf.append(np.column_stack([faces + index, np.full(len(faces), mm[part['material']], dtype=np.uint32)]).astype('<u4'))
        index += len(vertices)
    vertices = np.vstack(allv) if allv else np.empty((0, 11), dtype='<f4')
    faces = np.vstack(allf) if allf else np.empty((0, 4), dtype='<u4')
    ma = []
    for name in mnames:
        m = mats[name]
        ma.append(list(_linear(hexrgb(m['color']))) + [m.get('roughness', .45), m.get('metallic', 0), (-float(m['opacity']) if m.get('opacity',1)<1 else m.get('subsurface',0)), m.get('kind', 0), m.get('emission', 0)])
    with open(path, 'wb') as fh:
        fh.write(struct.pack('<4sIII', b'FM3D', len(vertices), len(faces), len(ma)))
        fh.write(vertices.tobytes())
        fh.write(faces.tobytes())
        fh.write(np.asarray(ma, dtype='<f4').tobytes())
        if any(mats[n].get(k) for n in mnames for k in ('color_map', 'orm_map', 'normal_map')):
            fh.write(struct.pack('<4sII', b'TEX0', 1, len(mnames)))
            for name in mnames:
                material = mats[name]
                fh.write(struct.pack('<ff', material.get('normal_strength', .14), material.get('occlusion_strength', 1.0)))
                for key in ('color_map', 'orm_map', 'normal_map'):
                    _write_texture(fh, material.get(key))
