"""Geometry-preserving UV repair; stdlib + NumPy, no external unwrap engine.

U seams become explicit vertex splits. Collapsed UV triangles get independent
local dominant-plane charts in metres for repeating, low-contrast microtextures.
This is not a packed artist-authored atlas and does not remove geometric defects.
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np

CHANNELS = ('vertices', 'normals', 'colors', 'joints', 'weights')
UV_EPS = 1e-14
GEOMETRY_EPS = 1e-14


def _area2(tri):
    d1, d2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    return np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])


def _normals(v, f):
    tri = v[f].astype(np.float64)
    face = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    out = np.zeros(v.shape, np.float64)
    for j in range(3):
        np.add.at(out, f[:, j], face)
    return (out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-15)).astype(np.float32)


def _seams(v, f, uv, metadata):
    """Conservative ring-neighbor evidence prevents wrapping broad planar charts.

    A ring vertex at the wrap edge must also have a short non-wrap edge on its
    constant-V row. Both ends need that evidence. Explicit uv_periodic_u True
    bypasses the evidence, False disables wrapping. Caps use fallback charts.
    """
    tri = uv[f]
    span = np.ptp(tri[:, :, 0], axis=1)
    finite = np.isfinite(tri).all(axis=(1, 2))
    bounded = (tri[:, :, 0].min(1) >= -1e-7) & (tri[:, :, 0].max(1) <= 1 + 1e-7)
    candidate = finite & bounded & (span > .5) & (np.ptp(tri[:, :, 1], axis=1) > 1e-9)
    if metadata is False:
        return np.zeros(len(f), bool), 'explicit_nonperiodic'
    if metadata is True:
        return candidate, 'explicit_periodic_u'
    evidence = np.zeros(len(v), bool)
    edges = np.concatenate((f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]))
    delta = np.abs(uv[edges[:, 0]] - uv[edges[:, 1]])
    short = (delta[:, 0] > 1e-8) & (delta[:, 0] <= .375) & (delta[:, 1] <= 1e-7)
    evidence[edges[short].reshape(-1)] = True
    allowed = np.zeros(len(f), bool)
    for j, k in ((0, 1), (1, 2), (2, 0)):
        crossing = np.abs(tri[:, j, 0] - tri[:, k, 0]) > .5
        allowed |= crossing & evidence[f[:, j]] & evidence[f[:, k]]
    return candidate & allowed, 'constant_v_ring_neighbor_heuristic'


def repair(parts):
    """Mutate mesh dictionaries in place and return a JSON-serializable receipt.

    Existing normals are copied exactly. If absent, smoothing normals are frozen
    before any UV splitting. Every original triangle corner retains its original
    position, normal, color, joint and weight. Only index splits and UVs change.
    """
    report = {'method': 'periodic_u_vertex_splits_and_local_dominant_plane_charts',
              'source': 'scripts/uv_cleanup.py',
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'atlas_type': 'overlapping_repeating_microtexture_charts_not_packed_atlas',
              'texture_sampling': 'repeat', 'parts': [], 'vertices_added': 0,
              'seam_triangles_repaired': 0, 'collapsed_uv_triangles_repaired': 0,
              'remaining_visible_collapsed_uv_triangles': 0,
              'geometry_and_attributes_preserved': True}
    for p in parts:
        v = np.asarray(p['vertices']); f = np.asarray(p['faces'], np.int64)
        if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
            raise ValueError(str(p.get('name')) + ': invalid positions')
        if not len(f):
            continue
        n = len(v)
        original_uv = np.asarray(p.get('uv', np.zeros((n, 2))), np.float32)
        if original_uv.shape != (n, 2):
            raise ValueError(str(p.get('name')) + ': UV count does not match vertices')
        if p.get('normals') is None:
            p['normals'] = _normals(v, f)
        for key in CHANNELS:
            if p.get(key) is not None and len(p[key]) != n:
                raise ValueError(str(p.get('name')) + ': invalid channel ' + key)
        original_channels = {k: np.asarray(p[k]) for k in CHANNELS if p.get(k) is not None}
        uv = np.nan_to_num(original_uv, nan=0., posinf=0., neginf=0.).copy()
        out_faces = f.copy(); sources = list(range(n)); additions = []
        cache = {}
        def vertex(index, value):
            value = np.asarray(value, np.float32)
            if np.array_equal(value, uv[index]):
                return int(index)
            key = (int(index), value.tobytes())
            if key not in cache:
                cache[key] = n + len(additions)
                additions.append(value); sources.append(int(index))
            return cache[key]
        seam, detection = _seams(v, f, original_uv, p.get('uv_periodic_u'))
        adjusted = uv[f].copy()
        seam_ids = np.flatnonzero(seam)
        for ti in seam_ids:
            values = adjusted[ti]
            low = values[:, 0] < .5
            values[low, 0] += 1.
            # Only accept a genuinely shorter periodic interpolation.
            if np.ptp(values[:, 0]) >= np.ptp(uv[f[ti], 0]):
                adjusted[ti] = uv[f[ti]]; seam[ti] = False
        xyz = v[f].astype(np.float64)
        face_vectors = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        visible = np.linalg.norm(face_vectors, axis=1) > GEOMETRY_EPS
        bad = visible & ((_area2(adjusted.astype(np.float64)) <= UV_EPS) |
                         ~np.isfinite(original_uv[f]).all(axis=(1, 2)))
        scale = float(p.get('uv_microtexture_cycles_per_metre', 32.))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('uv_microtexture_cycles_per_metre must be positive')
        for ti in np.flatnonzero(bad):
            axes = [a for a in range(3) if a != int(np.argmax(np.abs(face_vectors[ti])))]
            # Local origin avoids float32 cancellation for very small triangles.
            adjusted[ti] = ((xyz[ti] - xyz[ti, 0])[:, axes] * scale).astype(np.float32)
        changed = np.flatnonzero(seam | bad)
        for ti in changed:
            out_faces[ti] = [vertex(idx, tex) for idx, tex in zip(f[ti], adjusted[ti])]
        source = np.asarray(sources, np.int64)
        new_uv = np.vstack((uv, np.asarray(additions, np.float32).reshape(-1, 2)))
        for key, channel in original_channels.items():
            p[key] = channel[source]
            if not np.array_equal(p[key][out_faces], channel[f]):
                raise AssertionError(str(p.get('name')) + ': changed triangle channel ' + key)
        p['faces'] = out_faces.astype(np.int32); p['uv'] = new_uv
        remaining = int(np.sum(visible & (_area2(new_uv[out_faces].astype(np.float64)) <= UV_EPS)))
        if remaining or not np.isfinite(new_uv).all():
            raise ValueError(str(p.get('name')) + ': failed UV cleanup')
        item = {'name': p.get('name', ''), 'vertices_before': n, 'vertices_after': len(source),
                'vertices_added': len(additions), 'triangles': len(f),
                'seam_detection': detection, 'seam_triangles_repaired': int(seam.sum()),
                'collapsed_uv_triangles_repaired': int(bad.sum()),
                'geometrically_degenerate_triangles_untouched': int((~visible).sum()),
                'remaining_visible_collapsed_uv_triangles': remaining,
                'fallback_cycles_per_metre': scale,
                'uv_bounds': [new_uv.min(0).tolist(), new_uv.max(0).tolist()],
                'geometry_bounds': [v.min(0).tolist(), v.max(0).tolist()]}
        report['parts'].append(item)
        for k in ('vertices_added', 'seam_triangles_repaired', 'collapsed_uv_triangles_repaired',
                  'remaining_visible_collapsed_uv_triangles'):
            report[k] += item[k]
    return report
