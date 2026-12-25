"""FORМA portrait hair, built from mathematical surfaces only.

Y up, +Z front.  No modeller, geometry package, external reconstruction API,
or photograph-plane is used.  ``build(ctx)`` returns triangle meshes grouped
by material, each with vertices, faces, UVs and a rig-bone name.

The source establishes the visible violet-black side part, diagonal fringe,
and flowing locks.  The back arrangement and full strand layout are inferred.
"""
from __future__ import annotations

import math
import numpy as np


TAU = 2.0 * math.pi


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def _catmull(points, count):
    """Centripetal-like Hermite interpolation, endpoint-safe and deterministic."""
    points = np.asarray(points, dtype=np.float64)
    if len(points) < 2:
        raise ValueError("A hair guide requires at least two positions")
    distance = np.linalg.norm(np.diff(points, axis=0), axis=1)
    knots = np.r_[0.0, np.cumsum(np.maximum(distance, 1e-6))]
    tangents = np.empty_like(points)
    tangents[0] = (points[1] - points[0]) / (knots[1] - knots[0])
    tangents[-1] = (points[-1] - points[-2]) / (knots[-1] - knots[-2])
    for i in range(1, len(points) - 1):
        tangents[i] = (points[i + 1] - points[i - 1]) / (knots[i + 1] - knots[i - 1])
    result = []
    for q in np.linspace(0.0, knots[-1], count):
        i = min(int(np.searchsorted(knots, q, side="right") - 1), len(points) - 2)
        i = max(0, i)
        dt = knots[i + 1] - knots[i]
        t = (q - knots[i]) / dt
        h00 = 2*t*t*t - 3*t*t + 1
        h10 = t*t*t - 2*t*t + t
        h01 = -2*t*t*t + 3*t*t
        h11 = t*t*t - t*t
        result.append(h00*points[i] + h10*dt*tangents[i] + h01*points[i + 1] + h11*dt*tangents[i + 1])
    return np.asarray(result)


def _frames(path, outward):
    """Parallel transport keeps curled locks from twisting into hard rods."""
    tangent = np.gradient(path, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1)[:, None], 1e-12)
    normal = _unit(outward)
    if abs(np.dot(normal, tangent[0])) > .93:
        normal = np.array([0.0, 0.0, 1.0])
    width = np.cross(tangent[0], normal)
    if np.linalg.norm(width) < 1e-6:
        width = np.cross(tangent[0], [1.0, 0.0, 0.0])
    width = _unit(width)
    widths, normals = [], []
    for t in tangent:
        width = width - t * np.dot(width, t)
        width = _unit(width)
        n = _unit(np.cross(width, t))
        widths.append(width.copy())
        normals.append(n)
    return np.asarray(widths), np.asarray(normals), tangent


class _Bucket:
    def __init__(self, name, material, bone="head"):
        self.name, self.material, self.bone = name, material, bone
        self.vertices, self.faces, self.uv = [], [], []

    def append(self, vertices, faces, uv):
        offset = len(self.vertices)
        self.vertices.extend(np.asarray(vertices).tolist())
        self.faces.extend((np.asarray(faces, dtype=np.int64) + offset).tolist())
        self.uv.extend(np.asarray(uv).tolist())

    def mesh(self):
        return {
            "name": self.name,
            "vertices": np.asarray(self.vertices, dtype=np.float32),
            "faces": np.asarray(self.faces, dtype=np.int32),
            "uv": np.asarray(self.uv, dtype=np.float32),
            "material": self.material,
            "bone": self.bone,
            "component": "hair",
            "inferred": True,
            "description": "Procedural curved hair surfaces and strand tubes; no image projection.",
        }


def _tube(path, width, depth, outward, sides=8, phase=0.0):
    path = np.asarray(path, dtype=np.float64)
    count = len(path)
    w_axis, n_axis, tangent = _frames(path, outward)
    width = np.broadcast_to(np.asarray(width, dtype=np.float64), (count,))
    depth = np.broadcast_to(np.asarray(depth, dtype=np.float64), (count,))
    verts, uv, faces = [], [], []
    for i in range(count):
        for j in range(sides + 1):
            a = TAU * j / sides + phase
            verts.append(path[i] + width[i] * math.cos(a) * w_axis[i] + depth[i] * math.sin(a) * n_axis[i])
            uv.append([j / sides, i / max(1, count - 1)])
    stride = sides + 1
    for i in range(count - 1):
        for j in range(sides):
            a = i*stride+j
            b, c, d = a+1, a+stride, a+stride+1
            faces.extend([[a, b, c], [b, d, c]])
    lo, hi = len(verts), len(verts)+1
    verts.extend([path[0].tolist(), path[-1].tolist()])
    uv.extend([[.5, 0.0], [.5, 1.0]])
    for j in range(sides):
        faces.extend([[lo, j+1, j], [hi, (count-1)*stride+j, (count-1)*stride+j+1]])
    verts = np.asarray(verts)
    faces = np.asarray(faces, dtype=np.int32)
    # Confirm local outward winding rather than relying on coordinate conventions.
    a, b, c = verts[faces[0]]
    radial = (a+b+c)/3 - (path[0]*2 + path[1])/3
    if float(np.dot(np.cross(b-a, c-a), radial)) < 0:
        faces = faces[:, ::-1]
    return verts, faces, np.asarray(uv), w_axis, n_axis


def _scalp():
    """Cranial shell with a real hairline: the face and eye area remain open."""
    verts, faces, uv = [], [], []
    around, rows = 88, 27
    for iy in range(rows):
        u = (iy + .07)/(rows - .93)
        for j in range(around + 1):
            a = TAU*j/around
            front = max(0.0, math.sin(a))
            back = max(0.0, -math.sin(a))
            theta_max = 1.81 - .62*front**2 + .31*back
            theta = theta_max*u
            root_ripple = .00024*(math.cos(5*a+3*theta)+.36*math.sin(11*a-2*theta))*math.sin(theta)
            x = (.164+root_ripple)*math.sin(theta)*math.cos(a)
            y = 1.640 + .201*math.cos(theta)
            z = -.007 + (.155+root_ripple)*math.sin(theta)*math.sin(a)
            verts.append([x, y, z])
            uv.append([j/around, iy/(rows-1)])
    for i in range(rows-1):
        for j in range(around):
            a = i*(around+1)+j
            b, c, d = a+1, a+around+1, a+around+2
            faces.extend([[a, b, c], [b, d, c]])
    # Top is capped; hairline is deliberately open and buried into root locks.
    cap = len(verts)
    verts.append([0, 1.841, -.007]);uv.append([.5, 0.0])
    for j in range(around):
        faces.append([cap, j, j+1])
    return np.asarray(verts), np.asarray(faces, dtype=np.int32), np.asarray(uv)


def _guides():
    """Shared lock design, derived from the visible side part and S-shaped ends."""
    result = []
    # Back locks overlap in width but terminate at varying lengths. No flat cape.
    for k in range(20):
        a = math.pi + math.pi*(k+.5)/20
        c, s = math.cos(a), math.sin(a)
        tip = 1.035 + .105*math.sin(k*1.91)
        wobble = .021*math.sin(k*1.27)
        pts = [
            [c*.105, 1.782, s*.112-.005],
            [c*.149, 1.684, s*.153-.010],
            [c*.166, 1.564, s*.166-.007],
            [c*.182+wobble*.2, 1.424, s*.175],
            [c*.205+wobble*.6, 1.285, s*.180+.008],
            [c*.215+wobble, 1.135, s*.181+.024],
            [c*.199-wobble*.3, tip, s*.166+.040],
        ]
        result.append(("back_%02d" % k, pts, .024, .010, [c, 0, s], "back"))
    # Side masses curve away from the face, then curl back over the shoulder.
    for sign in (-1, 1):
        for k in range(7):
            t = k/6
            end = .99+.16*t + (.045 if sign > 0 else 0)
            yoff = .023*math.sin(k*1.7)
            pts = [
                [sign*(.112+.025*t), 1.769, .071-.065*t],
                [sign*(.151+.024*t), 1.677, .111-.048*t],
                [sign*(.165+.022*t), 1.567, .130-.049*t],
                [sign*(.179+.035*t), 1.461, .121-.034*t],
                [sign*(.218+.039*t), 1.354, .145-.026*t],
                [sign*(.246+.029*t), 1.243+yoff, .137-.021*t],
                [sign*(.220+.025*t), 1.126+yoff, .178-.025*t],
                [sign*(.252+.031*t), end, .168-.024*t],
            ]
            result.append(("side_%s_%02d" % (sign, k), pts, .023-.003*t, .008, [sign*.45, .06, 1.0], "side"))
    # Crown sweep: root part is asymmetrical, front pieces flow in a diagonal fan.
    for k in range(13):
        a = .12 + 2.93*k/12
        c, s = math.cos(a), math.sin(a)
        pts = [
            [-.041+.008*math.sin(k), 1.836, .008-.006*k/12],
            [c*.074-.010, 1.826, s*.066-.021],
            [c*.128, 1.788, s*.116-.018],
            [c*.158, 1.718, s*.144-.022],
            [c*.162, 1.649+.022*math.cos(k), s*.142-.018],
        ]
        # These lie on the top/lateral scalp, not across the eye opening.
        if s > .60:
            pts[-1][1] = 1.704+.008*math.cos(k)
            pts[-1][0] = c*.137
        result.append(("crown_%02d" % k, pts, .018, .0065, [c*.6, .55, s], "crown"))
    # Wide diagonal frontal groups, tapered between or outside the eyes.
    fringe = [
        ([[-.042,1.831,.049],[-.094,1.799,.113],[-.126,1.732,.150],[-.132,1.672,.151],[-.141,1.620,.131]], .022,.007),
        ([[-.041,1.829,.061],[-.074,1.779,.146],[-.088,1.718,.167],[-.099,1.677,.166],[-.108,1.660,.159]], .024,.007),
        ([[-.033,1.825,.072],[-.036,1.764,.159],[-.022,1.718,.170],[.003,1.674,.165],[.009,1.638,.150]], .019,.006),
        ([[-.021,1.824,.069],[.015,1.779,.145],[.049,1.738,.166],[.092,1.705,.157],[.132,1.691,.129]], .022,.006),
        ([[-.010,1.827,.065],[.043,1.795,.128],[.090,1.754,.145],[.130,1.708,.130],[.150,1.663,.100]], .021,.006),
    ]
    for k,(pts,w,d) in enumerate(fringe):
        result.append(("fringe_%02d" % k, pts, w, d, [0,.15,1], "fringe"))
    # Face framing wisps curve beside cheeks; they never duplicate a face texture.
    for sign in (-1, 1):
        for k in range(3):
            t = k/2
            pts = [[sign*(.124+.010*t),1.705,.146],
                   [sign*(.143+.009*t),1.607,.143],
                   [sign*(.141+.018*t),1.504,.144],
                   [sign*(.120+.032*t),1.438,.154],
                   [sign*(.149+.046*t),1.379-.018*t,.162]]
            result.append(("cheek_%s_%d"%(sign,k),pts,.0045,.0025,[sign*.3,0,1],"wisp"))
    return result


def _rooted_path(controls, count, kind):
    """Bury closed root caps inside the continuous cranial shell.

    The previous guides began outside the shell with almost their full width.
    A short inward lead-in removes that exposed cut edge without using cards.
    """
    controls = np.asarray(controls, dtype=np.float64)
    center = np.array([0.0, 1.640, -.007])
    radii = np.array([.164, .201, .155])
    first = controls[0].copy()
    if kind == "wisp":
        first = np.array([math.copysign(.100, first[0]), 1.776, .082])
    radial = first - center
    radius = float(np.linalg.norm(radial / radii))
    buried = center + radial * min(.90 / max(radius, 1e-9), .94)
    return _catmull(np.vstack([buried, controls]), count)


def build(ctx=None):
    """Return contiguous triangle meshes; ctx may supply hair_density in [0.3,1.5]."""
    ctx = ctx or {}
    density = min(1.5, max(.3, float(ctx.get("hair_density", 1.0))))
    random = np.random.default_rng(8291116)
    buckets = {
        "mass": _Bucket("Hair/Primary_dark_locks", "hair"),
        "secondary": _Bucket("Hair/Secondary_violet_locks", "hair_mid"),
        "fibers": _Bucket("Hair/Directional_fine_strands", "hair_fiber"),
        "subtle": _Bucket("Hair/Subtle_strand_variation", "hair_soft"),
        "flyaway": _Bucket("Hair/Flyaway_silhouette", "hair_fiber"),
    }
    scalp = _Bucket("Hair/Cranial_roots", "hair")
    scalp.append(*_scalp())
    guide_count = 0
    strand_count = 0
    for gi,(name,controls,max_width,max_depth,outward,kind) in enumerate(_guides()):
        count = 42 if kind in ("side","back") else 34
        path = _rooted_path(controls, count, kind)
        t = np.linspace(0,1,count)
        # Vary the broad flow, retaining the authored silhouette and face clearance.
        wa, na, _ = _frames(path, outward)
        variation = np.sin(np.pi*t)**1.4
        phase = random.uniform(0, TAU)
        path += (variation*.0014*np.sin(7.3*t+phase))[:,None]*wa
        path += (variation*.0007*np.sin(10.1*t+phase*.7))[:,None]*na
        # A small closed root expands only after emerging from the scalp.
        distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path,axis=0),axis=1))]
        opening = np.clip(distance/(.047 if kind in ("side","back") else .034),0,1)
        opening = .025 + .975*opening*opening*(3-2*opening)
        taper = (1-t**2.2)**.83
        profile = opening*(.87+.13*np.sin(np.pi*t))*np.maximum(.009,taper)
        grouping = .91+.09*np.sin(5.7*t+phase)+.035*np.sin(13.3*t+phase*.41)
        # Rounder, slightly narrower clumps reduce broad flattened ribbon sections.
        widths = max_width*profile*grouping*(.91 if kind != "wisp" else 1.0)
        depths = max_depth*profile*(1.04+.09*np.sin(8.2*t+phase))
        verts,faces,uv,w_axis,n_axis = _tube(path,widths,depths,outward,sides=10 if kind=="fringe" else 8)
        bucket = buckets["secondary"] if gi%9==3 else buckets["mass"]
        bucket.append(verts,faces,uv)
        guide_count += 1
        # Fine fibers sit on the curved surface, not random disconnected spaghetti.
        n_strands = max(3,int((12 if kind in ("side","back","fringe") else 8)*density))
        for j in range(n_strands):
            # Cluster around uneven bundle centers; fibers do not form equal tracks.
            bundle = random.choice([.30,.48,.72], p=[.31,.43,.26])
            a = math.pi*np.clip(bundle+random.normal(0,.068),.14,.86)
            jitter = random.uniform(-.00020,.00008)
            drift = random.uniform(.035,.105)*np.sin(t*random.uniform(4,9)+phase+j*.91)
            point = path + (widths*np.cos(a+drift))[:,None]*w_axis
            point += (depths*np.sin(a+drift)+.00010+jitter)[:,None]*n_axis
            # Most strands follow their host lock; endpoints become softer loose fibers.
            point += (.0006*np.sin(t*14+j*.9)*t*(1-t))[:,None]*w_axis
            # Stagger fine ends and starts. Buried lead-ins avoid fresh cut edges.
            start = int(random.integers(0,3))
            stop = max(start+5,count-int(random.integers(0,5)))
            fiber = point[start:stop].copy()
            fiber[:min(3,len(fiber))] -= np.linspace(.00055,0,min(3,len(fiber)))[:,None]*n_axis[start:start+min(3,len(fiber))]
            sampled = _catmull(fiber[::3].tolist()+[fiber[-1].tolist()], 26 if kind in ("side","back") else 22)
            tt = np.linspace(0,1,len(sampled))
            radius = random.uniform(.000095,.00018)*(1-.94*tt**2.6)*(.16+.84*np.minimum(1,tt/.13))
            v,f,tex,_,_ = _tube(sampled,radius,radius,outward,sides=4,phase=random.uniform(0,TAU))
            sb = buckets["fibers"] if (j+gi)%5==0 else buckets["subtle"]
            sb.append(v,f,tex)
            strand_count += 1
    # A restrained set of free fibers breaks the manufactured silhouette.
    for side in (-1,1):
        for i in range(15):
            t = i/14
            phase = random.uniform(0,TAU)
            controls = [
                [side*(.116+.034*t),1.767,.051-.04*t],
                [side*(.181+.018*t),1.638,.036-.04*t],
                [side*(.199+.052*t),1.492,.068-.03*t],
                [side*(.267+.025*t),1.331,.115-.04*t],
                [side*(.250+.043*t),1.188+.023*math.sin(phase),.174-.04*t],
                [side*(.216+.085*t),1.078+.052*math.cos(phase),.187-.04*t],
            ]
            path = _catmull(controls,34)
            tt = np.linspace(0,1,len(path))
            radius = (.00017+.00005*random.random())*(1-.92*tt**2)
            v,f,uv,_,_ = _tube(path,radius,radius,[side*.4,0,1],sides=4)
            buckets["flyaway"].append(v,f,uv)
            strand_count += 1
    meshes = [scalp.mesh()] + [b.mesh() for b in buckets.values() if b.vertices]
    for m in meshes:
        m["metadata"] = {
            "generator": "FORMA specialized hair agent",
            "guide_locks": guide_count,
            "strand_count": strand_count,
            "source_visible_traits": "Violet-black side part, diagonal fringe, long asymmetric curls",
            "hidden_geometry": "Back roots and unseen strand paths inferred",
            "units": "m",
            "coordinate_system": "Y-up, +Z front",
        }
    return meshes


if __name__ == "__main__":
    meshes = build({})
    for mesh in meshes:
        print(mesh["name"],len(mesh["vertices"]),len(mesh["faces"]),mesh["material"])
    print("TOTAL",sum(len(m["faces"]) for m in meshes),"triangles")
