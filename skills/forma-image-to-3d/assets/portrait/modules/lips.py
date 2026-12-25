"""Sculpted lip volumes and a restrained smile, using only arithmetic + NumPy.

This is a three-dimensional surface component. No face photograph, modeling
application, generator endpoint, or geometry library is used.
Coordinate contract: Y up, +Z toward the viewer, dimensions in metres.
"""
from __future__ import annotations

import math
from pathlib import Path
import importlib.util
import numpy as np


def _anatomy_module():
    """Read the same authored head surface used by the anatomy specialist."""
    path = Path(__file__).with_name('anatomy.py')
    spec = importlib.util.spec_from_file_location('forma_anatomy_for_lips', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ANATOMY = _anatomy_module()
MOUTH_Y = 1.522
HALF_WIDTH = .033


def smile_y(u):
    """A slight asymmetric smile, with corners raised rather than a painted line."""
    return MOUTH_Y + .0034*abs(float(u))**1.8 + .00110*float(u)


def aperture(u):
    return .0024*max(.00001, 1-float(u)**2)**.82


def _mesh(name, vertices, faces, uv, material, colors=None):
    out = dict(name=name, vertices=np.asarray(vertices, np.float32),
               faces=np.asarray(faces, np.int32), uv=np.asarray(uv, np.float32),
               material=material, bone='head', component='lips',
               inferred=True)
    if colors is not None:
        out['colors'] = np.asarray(colors, np.float32)
    return out


def _close_front_patch(name, vertices, faces, uv, material, colors=None,
                       rear_offset=-.00020):
    """Close a front patch against the facial surface, retaining edge winding."""
    vertices = np.asarray(vertices, float)
    faces = np.asarray(faces, np.int32)
    tri = vertices[faces]
    avg = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]).sum(axis=0)
    if avg[2] < 0:
        faces = faces[:, ::-1]
    n = len(vertices)
    back = vertices.copy()
    for i, p in enumerate(back):
        back[i, 2] = ANATOMY.face_surface(float(p[0]), float(p[1])) + rear_offset
    counts = {}
    oriented = {}
    for face in faces:
        for a, b in zip(face, np.roll(face, -1)):
            edge = (min(int(a), int(b)), max(int(a), int(b)))
            counts[edge] = counts.get(edge, 0) + 1
            oriented[edge] = (int(a), int(b))
    all_faces = faces.tolist() + (faces[:, ::-1] + n).tolist()
    for edge, count in counts.items():
        if count == 1:
            a, b = oriented[edge]
            all_faces.extend([[b, a, a+n], [b, a+n, b+n]])
    vv = np.vstack((vertices, back))
    uu = np.vstack((uv, uv))
    cc = np.vstack((colors, colors)) if colors is not None else None
    return _mesh(name, vv, all_faces, uu, material, cc)


def lip_volume(upper, columns=96, rows=18):
    vertices, uv, faces, colors = [], [], [], []
    # Keeping the extreme column infinitesimally inside each end gives the closed
    # lip shell a tiny physical thickness rather than zero-area corner faces.
    for i, u in enumerate(np.linspace(-.999, .999, columns)):
        x = HALF_WIDTH*u
        mid = smile_y(u)
        taper = max(.00001, 1-u*u)**.76
        hole = aperture(u)
        if upper:
            # Two small upper peaks around the central philtral trough.
            cupid = .0016*math.exp(-((abs(u)-.25)/.22)**2)
            outer_y = mid + (.0048+cupid)*taper
            inner_y = mid + hole*.50
        else:
            outer_y = mid - .0082*taper
            inner_y = mid - hole*.50
        for j, t in enumerate(np.linspace(0, 1, rows)):
            y = outer_y*(1-t) + inner_y*t
            base_z = ANATOMY.face_surface(float(x), float(y))
            # Natural vermilion volume: nearly flush at skin edge, rounded body,
            # and an inner rim just ahead of the mouth aperture.
            # Zero derivative at the skin boundary, avoiding a raised outline.
            ridge = (math.sin(math.pi*t)**1.8) * (.0036 if upper else .0049)
            rim = .00055*t*t
            z = base_z + .00006 + taper*(ridge+rim)
            # Fine vertical lip furrows are geometry measured in micrometres,
            # avoiding the painted glossy stripe look.
            z -= .000025*math.sin(61*u + .35*math.sin(9*t))**2*math.sin(math.pi*t)*taper
            vertices.append([x, y, z])
            uv.append([(u+1)*.5, t*.5 + (0 if upper else .5)])
            # Multipliers of the physically chosen lip material, not RGB pixels.
            lift = (.035 if not upper else .01)*math.sin(math.pi*t)*taper
            edge_light = .06*(1-t)**3
            colors.append([1+lift+edge_light, 1+lift*.7+edge_light,
                           1+lift*.5+edge_light])
    for i in range(columns-1):
        for j in range(rows-1):
            a = i*rows+j; b = a+1; c = a+rows; d = c+1
            faces.extend([[a, c, b], [b, c, d]])
    return _close_front_patch('Face/Lip_Upper_Cupid' if upper else 'Face/Lip_Lower_Volume',
                             vertices, faces, np.asarray(uv), 'skin_lip',
                             np.asarray(colors))


def mouth_slit(columns=100, rows=8):
    vertices, uv, faces = [], [], []
    for i, u in enumerate(np.linspace(-.999, .999, columns)):
        x = HALF_WIDTH*u
        mid = smile_y(u)
        hole = aperture(u)
        for j, t in enumerate(np.linspace(-.54, .54, rows)):
            y = mid + hole*t
            z = ANATOMY.face_surface(float(x), float(y)) + .00030
            # Behind the lip rims; this is a shallow recess over an intact head
            # surface, not a claim of a fully carved oral cavity or jaw interior.
            vertices.append([x, y, z])
            uv.append([(u+1)*.5, (t+.54)/1.08])
    for i in range(columns-1):
        for j in range(rows-1):
            a=i*rows+j; b=a+1; c=a+rows; d=c+1
            faces.extend([[a, c, b], [b, c, d]])
    return _close_front_patch('Face/Smile_Shallow_Recess', vertices, faces,
                             np.asarray(uv), 'mouth_inner')


def upper_tooth_sliver(columns=56, rows=5):
    """The reference parts the lips softly; only a restrained ivory edge shows."""
    vertices, uv, faces = [], [], []
    for i, u in enumerate(np.linspace(-.44, .51, columns)):
        x = HALF_WIDTH*u
        mid = smile_y(u)
        hole = aperture(u)
        end_fade = math.sin(math.pi*(u+.44)/.95)**.8
        for j, t in enumerate(np.linspace(0, 1, rows)):
            y = mid + hole*.38 - t*.00080*max(.03, end_fade)
            z = ANATOMY.face_surface(float(x), float(y)) + .00040
            vertices.append([x, y, z])
            uv.append([(u+.44)/.95, t])
    for i in range(columns-1):
        for j in range(rows-1):
            a=i*rows+j; b=a+1; c=a+rows; d=c+1
            faces.extend([[a, b, c], [b, d, c]])
    return _close_front_patch('Face/Upper_Teeth_Subtle_Edge', vertices, faces,
                             np.asarray(uv), 'teeth')


def build(ctx=None):
    ctx = ctx or {}
    result = [lip_volume(True), lip_volume(False), mouth_slit()]
    if ctx.get('show_tooth_sliver', True):
        result.append(upper_tooth_sliver())
    return result


def selftest():
    parts = build({})
    report = dict(parts=len(parts), vertices=0, triangles=0, degenerate_triangles=0,
                  invalid_indices=0, all_finite=True, boundary_edges=0,
                  nonmanifold_edges=0, outward_winding=True)
    for p in parts:
        v, f = p['vertices'], p['faces']
        report['vertices'] += len(v); report['triangles'] += len(f)
        report['all_finite'] &= bool(np.isfinite(v).all())
        report['invalid_indices'] += int(((f<0)|(f>=len(v))).sum())
        tri = v[f]
        cross = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
        report['degenerate_triangles'] += int((np.linalg.norm(cross, axis=1)<1e-14).sum())
        v64 = tri.astype(np.float64)
        signed_volume = np.einsum('ij,ij->i', v64[:, 0],
                                 np.cross(v64[:, 1], v64[:, 2])).sum()/6
        report['outward_winding'] &= bool(signed_volume > 0)
        edges = np.concatenate([f[:,[0,1]], f[:,[1,2]], f[:,[2,0]]])
        edges.sort(axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        report['boundary_edges'] += int((counts==1).sum())
        report['nonmanifold_edges'] += int((counts>2).sum())
    return report


if __name__ == '__main__':
    import json
    print(json.dumps(selftest(), indent=2))
