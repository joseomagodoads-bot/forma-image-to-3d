"""Turn an upright vessel profile, then fuse any visible side loops.

The input and returned positions use the unflipped image lattice of medial.nets.
A single field defines wall, foot and handles, including the rounded rim.
Only the source projection is pitched. The resulting vessel stands upright.
"""
import numpy as np
from medial import envelope


def _profile(m):
    yy = np.flatnonzero(m.any(1))
    if len(yy) < 7:
        raise ValueError('Vessel profile too small')
    # Widest horizontal run ignores detached handle arcs. A robust centre
    # estimate keeps the axis steady across rows where an arc joins the body.
    bounds = []
    for row in m[yy]:
        spans = (np.flatnonzero(np.diff(row)).reshape(-1, 2) + .5)
        bounds.append(spans[np.argmax(spans[:, 1] - spans[:, 0])])
    l, r = np.array(bounds).T
    centers = (l + r) / 2
    peak = np.bincount(np.rint(centers * 2).astype(int)).argmax() / 2
    cx = np.median(centers[np.abs(centers - peak) <= max(1., (r-l).max()*.025)])
    rad = np.minimum(cx - l, r - cx)
    rad = np.where(abs(centers-cx) < 1.1, (r-l)/2, rad)
    good = rad > 1.
    if good.sum() < 6 or rad.max() < 3:
        raise ValueError('Cannot determine the vessel axis. Use a frontal view.')
    rad = np.interp(np.arange(len(m)), yy[good], rad[good])
    # Fit the visible half-ellipse of the top. Test a flat cap too.
    first, last = yy[0], yy[-1]
    count = min(max(3, int(.43*rad.max()+1)), max(3, len(yy)//5))
    edge = rad[first:first+count]
    offset = np.arange(count) + .5
    candidates = np.arange(0., count-.25, .25)
    shape = np.sqrt(1-np.maximum(0, 1-offset[None,:]/np.maximum(.01,candidates[:,None]))**2)
    mouth = (shape @ edge)/(shape*shape).sum(1)
    fit = np.mean(np.abs(shape*mouth[:,None] - edge), axis=1)
    fit[candidates > .47*mouth] = np.inf
    best = fit.argmin()
    rise = candidates[best]
    pitch = rise / mouth[best]
    top = first - .5 + rise
    # A projected lower ellipse usually blends into a bevel. Approximate
    # its extent with the local support radius rather than the maximum width.
    bottom = last + .5 - pitch*rad[max(first, last-round(pitch*rad.max()))]
    rad[:int(np.ceil(top))] = mouth[best]
    rad[int(np.floor(bottom))+1:] = rad[int(np.floor(bottom))]
    for _ in range(2):
        rad = np.convolve(np.pad(rad, 2, mode='edge'), [1,4,6,4,1], 'valid')/16
    return cx, rad, top, bottom, pitch


def _surface(solid, value, zbase):
    """Dual cells at sign crossings of a field in X, Y, Z order."""
    cells, pts = [], []
    for axis in range(3):
        e, u, v = np.roll(np.eye(3, dtype='i'), -axis, 0)
        start = np.argwhere(np.diff(solid, axis=axis)).astype('i')
        a, b = value(*start.T), value(*(start + e).T)
        a = np.where(solid[tuple(start.T)], np.maximum(.02,a), np.minimum(-.02,a))
        b = np.where(solid[tuple((start+e).T)], np.maximum(.02,b), np.minimum(-.02,b))
        p = start + e * np.clip(a/(a-b), .001, .999)[:,None]
        ring = start[:,None,:] - np.array([0*u, u, u+v, v])
        ring[a < 0] = ring[a < 0, ::-1]
        cells.append(np.ravel_multi_index(tuple(ring.transpose(2,0,1)), solid.shape))
        pts.append(p)
    _, idx = np.unique(np.concatenate(cells).ravel(), return_inverse=True)
    idx = idx.ravel()
    weight = np.bincount(idx)[:,None]
    xyz = np.column_stack([np.bincount(idx, weights=c.repeat(4)) for c in np.vstack(pts).T])/weight
    xyz[:,2] -= zbase
    quads = idx.reshape(-1,4)
    neighbor = np.roll(quads, 1, axis=1).ravel()
    for amount in (.48,)*5 + (-.42,)*2:
        mean = np.column_stack([np.bincount(idx, weights=c[neighbor]) for c in xyz.T])/weight
        xyz += amount*(mean-xyz)
    return xyz, quads[:, [0,1,2,0,2,3]].reshape(-1,3).astype('i')


def vessel(m, hollow=True):
    """Return xyz, outward triangles, palette sample XY, linear RGB multiplier."""
    m = np.asarray(m, dtype=bool)
    if m.ndim != 2 or any(np.take(m, [0,-1], axis=a).any() for a in [0,1]):
        raise ValueError('The silhouette needs an empty border')
    cx, radius, top, bottom, pitch = _profile(m)
    rows, cols = m.shape
    height = bottom-top
    rim = np.interp(top, np.arange(rows), radius)
    wall = max(2.25, .056*rim)
    # On steep shoulders, a fixed radial wall would almost vanish in
    # the normal direction. Thicken these sections before sampling.
    thickness = wall*np.hypot(1., np.gradient(radius))
    floor = bottom - max(1.65*wall, .07*height)
    if hollow and (floor-top < 3 or rim < wall+1):
        raise ValueError('Increase resolution to model the cavity')
    # Detect excursions beyond the turned silhouette, then overlap the loop
    # roots with the side wall. Hollowing is applied *after* the union.
    dx = np.abs(np.arange(cols)-cx)
    over = dx[None,:]-radius[:,None]
    active = (np.arange(rows) >= top) & (np.arange(rows) <= bottom)
    reach = np.where(m & active[:,None], over, 0).max(axis=1)
    loop = None
    if reach.max() > max(3., .09*radius.max()):
        keep = reach > max(1.3, .025*radius.max())
        handle = m & keep[:,None] & (over > -max(2., .11*radius.max()))
        loop = envelope(handle)
    zbase = int(np.ceil(max(radius.max(), np.sqrt(loop.max()) if loop is not None else 0)))+3
    def field(x, y, k):
        z = k-zbase
        dist = np.hypot(dx[x], z)
        side = radius[y]-dist
        outer = side
        if loop is not None:
            q = loop[y,x]
            arc = (q-z*z)/np.maximum(1., np.sqrt(np.maximum(q,0))+abs(z))
            outer = np.maximum(side, arc)
        result = np.minimum(outer, np.minimum(y-top, bottom-y))
        if hollow:
            result = np.minimum(result, np.maximum(thickness[y]-side, y-floor))
        return result
    solid = np.empty((cols, rows, 2*zbase+1), dtype=bool)
    x, y = np.ogrid[:cols,:rows]
    for k in range(zbase+1):
        solid[:,:,k] = solid[:,:,-1-k] = field(x,y,k) > 0
    # Resolve diagonal-only contact between a handle and the wall on
    # shared voxel faces. Fill the closer of the two exterior corners.
    for _ in range(4 if loop is not None else 0):
        changed = False
        for axis in range(3):
            grid = np.moveaxis(solid, axis, 2)
            a, b = grid[1:,1:], grid[:-1,:-1]
            c, d = grid[1:,:-1], grid[:-1,1:]
            i, j, k = np.nonzero((a == b) & (a != c) & (c == d))
            if not len(i):
                continue
            changed = True
            u = a[i,j,k].astype(int)
            def coords(di, dj):
                parts = [i+di, j+dj]
                parts.insert(axis,k)
                return tuple(parts)
            l, r = coords(0,u), coords(1,1-u)
            choose = field(*l) > field(*r)
            solid[tuple(np.where(choose,x,y) for x,y in zip(l,r))] = True
        if not changed:
            break
    xyz, faces = _surface(solid, field, zbase)
    x, y, z = xyz.T
    xy = np.column_stack([x, y + pitch*z])
    shade = np.ones_like(xyz)
    if hollow:
        depth = np.clip((y-top)/(floor-top), 0., 1.)
        gap = np.interp(y, np.arange(rows), radius)-np.hypot(x-cx,z)
        inside = np.clip((gap/wall-.4)*2., 0., 1.)*(y < (bottom+floor)/2)
        # Reuse the visible inner glaze instead of extending logos or bands
        # into the cup. Deeper areas receive gradual ambient attenuation.
        target = np.column_stack([cx + .72*rim*(x-cx)/np.maximum(rim,np.hypot(x-cx,z)),
                                  top - .28*pitch*rim + depth*.25*pitch*rim])
        xy += inside[:,None]*(target-xy)
        shade *= (1-inside*(.06+.56*np.sqrt(depth)))[:,None]
    return xyz, faces, xy, shade
