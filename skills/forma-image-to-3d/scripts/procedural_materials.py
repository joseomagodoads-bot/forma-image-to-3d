"""Reproducible skin and satin microtextures authored with array mathematics.

No photograph, image-to-3D service, noise package, modeling library, or rendering
engine is used. Pillow only encodes/decodes PNGs. The six outputs are tileable
UV0 textures. Color maps are near-white sRGB multipliers for the existing base
color; they do not replace facial geometry, pigmentation, or vertex colors.
Normal and ORM maps contain linear data; ORM = occlusion, roughness, metallic.

Integration::
    from procedural_materials import generate
    for name, patch in generate(output_dir / 'textures').items():
        materials[name].update(patch)

The GLB writer must map color_map to baseColorTexture, normal_map to
normalTexture, and orm_map to metallicRoughnessTexture and occlusionTexture.
The returned roughness=1.0 is intentional: green stores absolute roughness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

SEED = 1116
MATERIAL_NAMES = ('skin', 'dress')


def _periodic_blur(field: np.ndarray, sigma: float) -> np.ndarray:
    """Own separable Gaussian blur with wrap boundary, without image filters."""
    radius = max(1, int(np.ceil(3.0 * sigma)))
    offsets = np.arange(-radius, radius + 1)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights /= weights.sum()
    out = np.asarray(field, dtype=np.float64)
    for axis in (0, 1):
        source = out
        out = np.zeros_like(source)
        for offset, weight in zip(offsets, weights):
            out += weight * np.roll(source, int(offset), axis=axis)
    return out


def _standardize(field: np.ndarray) -> np.ndarray:
    centered = field - np.mean(field)
    return centered / max(float(np.std(centered)), 1.0e-12)


def _coherent(rng: np.random.Generator, size: int, sigma: float) -> np.ndarray:
    return _standardize(_periodic_blur(rng.standard_normal((size, size)), sigma))


def _normal_from_height(height: np.ndarray, rms_slope: float) -> np.ndarray:
    """Tangent +X,+Y,+Z normals, using derivatives on the periodic UV domain.

    Array rows are increasing V. The green component uses -dH/dV. A viewer
    derives its bitangent from the actual mesh UVs, as with glTF normal maps.
    No green inversion is needed when attaching these PNGs to UV0.
    """
    dx = 0.5 * (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1))
    dy = 0.5 * (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0))
    rms = max(float(np.sqrt(np.mean(dx * dx + dy * dy))), 1.0e-12)
    # Bounded slopes avoid isolated deep pores or energetic specular speckles.
    dx = 0.55 * np.tanh(dx * (rms_slope / rms) / 0.55)
    dy = 0.55 * np.tanh(dy * (rms_slope / rms) / 0.55)
    n = np.stack((-dx, -dy, np.ones_like(height)), axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n


def _srgb(linear_rgb: np.ndarray) -> np.ndarray:
    x = np.clip(linear_rgb, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1.0 / 2.4) - 0.055)


def _quantize(a: np.ndarray) -> np.ndarray:
    if not np.isfinite(a).all():
        raise ValueError('Procedural map contains a non-finite value')
    return np.rint(np.clip(a, 0.0, 1.0) * 255.0).astype(np.uint8)


def _skin(rng: np.random.Generator, size: int) -> dict[str, np.ndarray]:
    s = size / 512.0
    fine = _coherent(rng, size, 0.85 * s)
    medium = _coherent(rng, size, 2.2 * s)
    broad = _coherent(rng, size, 7.0 * s)
    # Sparse stochastic depressions remain strictly in the normal map. Their
    # positions have no relationship to mesh rows, latitude, or face rings.
    seeds = np.maximum(rng.standard_normal((size, size)) - 2.0, 0.0)
    pores = _standardize(_periodic_blur(seeds, 1.0 * s))
    height = 0.42 * fine + 0.32 * medium + 0.10 * broad - 0.16 * pores
    normal = _normal_from_height(height, 0.19)
    # Broad very low amplitude tint is cosmetic microvariation, not freckles
    # or baked shadows. Albedo is deliberately independent from pore depth.
    tone = np.tanh(_coherent(rng, size, 12.0 * s) / 2.0)
    grain = np.tanh(medium / 2.0)
    color_linear = np.empty((size, size, 3), dtype=np.float64)
    color_linear[..., 0] = 0.987 + 0.004 * tone + 0.0012 * grain
    color_linear[..., 1] = 0.981 + 0.005 * tone + 0.0010 * grain
    color_linear[..., 2] = 0.978 + 0.005 * tone + 0.0010 * grain
    roughness = 0.58 + 0.024 * np.tanh((0.72 * medium + 0.28 * broad) / 1.7)
    orm = np.stack((np.ones_like(roughness), roughness, np.zeros_like(roughness)), axis=-1)
    return {'normal': _quantize(normal * 0.5 + 0.5),
            'orm': _quantize(orm), 'color': _quantize(_srgb(color_linear))}


def _dress(rng: np.random.Generator, size: int) -> dict[str, np.ndarray]:
    s = size / 512.0
    v, u = np.meshgrid(np.arange(size) / size, np.arange(size) / size, indexing='ij')
    # Fine warp and weft: subdued satin-like surface detail. The large folds
    # remain the responsibility of the independently authored garment mesh.
    warp = np.cos(2.0 * np.pi * 96.0 * u)
    weft = np.cos(2.0 * np.pi * 72.0 * v)
    interlace = np.sin(2.0 * np.pi * (24.0 * u - 24.0 * v))
    fine = _coherent(rng, size, 1.1 * s)
    variation = _coherent(rng, size, 7.0 * s)
    height = 0.56 * warp + 0.30 * weft + 0.08 * warp * weft * interlace + 0.06 * fine
    normal = _normal_from_height(height, 0.25)
    cloth = np.tanh((0.5 * warp + 0.3 * weft + 0.2 * variation) / 1.6)
    color_linear = np.empty((size, size, 3), dtype=np.float64)
    color_linear[..., 0] = 0.975 + 0.010 * cloth
    color_linear[..., 1] = 0.975 + 0.010 * cloth
    color_linear[..., 2] = 0.981 + 0.009 * cloth
    roughness = 0.35 + 0.025 * cloth + 0.012 * np.tanh(variation / 2.0)
    orm = np.stack((np.ones_like(roughness), roughness, np.zeros_like(roughness)), axis=-1)
    return {'normal': _quantize(normal * 0.5 + 0.5),
            'orm': _quantize(orm), 'color': _quantize(_srgb(color_linear))}


def generate(output_dir: str | Path, size: int = 512, seed: int = SEED) -> dict[str, dict]:
    """Write six RGB PNGs and return mergeable material dictionaries.

    size may be 512 or 1024. Independent deterministic seeds isolate the two
    materials. No external resources are opened; source images are never used.
    Outputs use REPEAT on both UV axes and no baked ambient occlusion.
    """
    if size not in (512, 1024):
        raise ValueError('Map size must be 512 or 1024')
    output = Path(output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    result = {}
    for index, (name, function, strength) in enumerate((('skin', _skin, 0.14), ('dress', _dress, 0.18))):
        rng = np.random.Generator(np.random.PCG64(seed + index * 10007))
        arrays = function(rng, size)
        maps = {}
        for kind, pixels in arrays.items():
            if pixels.shape != (size, size, 3) or pixels.dtype != np.uint8:
                raise ValueError(f'{name} {kind}: invalid RGB pixel array')
            path = output / f'{name}_{kind}_{size}.png'
            Image.fromarray(pixels).save(path, format='PNG', optimize=False, compress_level=9)
            maps[f'{kind}_map'] = str(path)
        result[name] = {**maps, 'normal_strength': strength,
                        'roughness': 1.0, 'metallic': 0.0, 'occlusion_strength': 1.0}
    return result


def validate_maps(materials: dict[str, dict], size: int = 512) -> dict:
    """Decode actual saved PNG bytes and verify material-data invariants."""
    evidence = {}
    for name in MATERIAL_NAMES:
        evidence[name] = {}
        for kind in ('normal', 'orm', 'color'):
            path = Path(materials[name][f'{kind}_map'])
            with Image.open(path) as im:
                if im.mode != 'RGB' or im.size != (size, size) or im.format != 'PNG':
                    raise AssertionError(f'{path.name}: wrong format, mode, or dimensions')
                pixels = np.asarray(im).astype(np.float64)
            if not np.isfinite(pixels).all():
                raise AssertionError(f'{path.name}: non-finite pixels')
            stats = {'file': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                     'bytes': path.stat().st_size, 'dimensions': [size, size],
                     'channel_min': pixels.min(axis=(0, 1)).astype(int).tolist(),
                     'channel_max': pixels.max(axis=(0, 1)).astype(int).tolist(),
                     'channel_mean': np.mean(pixels, axis=(0, 1)).round(5).tolist()}
            if kind == 'normal':
                normals = pixels / 255.0 * 2.0 - 1.0
                lengths = np.linalg.norm(normals, axis=-1)
                if not (float(normals[..., 2].min()) > 0.75 and np.max(np.abs(lengths - 1.0)) < 0.01):
                    raise AssertionError(f'{path.name}: invalid encoded tangent normals')
                scaled = normals.copy()
                scaled[..., :2] *= materials[name]['normal_strength']
                scaled /= np.linalg.norm(scaled, axis=-1, keepdims=True)
                stats['decoded_length_range'] = [float(lengths.min()), float(lengths.max())]
                stats['effective_tilt_degrees_p99'] = float(np.percentile(np.degrees(np.arccos(np.clip(scaled[..., 2], -1, 1))), 99))
            elif kind == 'orm':
                if not (np.all(pixels[..., 0] == 255) and np.all(pixels[..., 2] == 0)):
                    raise AssertionError(f'{path.name}: AO or metallic channel changed')
                stats['roughness_range'] = [float(pixels[..., 1].min() / 255.0), float(pixels[..., 1].max() / 255.0)]
            else:
                if float(pixels.min()) < 248.0:
                    raise AssertionError(f'{path.name}: albedo modulation is too strong')
            evidence[name][kind] = stats
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True)
    parser.add_argument('--size', type=int, choices=(512, 1024), default=512)
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    materials = generate(args.output, args.size, args.seed)
    print(json.dumps({'materials': materials, 'validation': validate_maps(materials, args.size)}, indent=2))


if __name__ == '__main__':
    main()
