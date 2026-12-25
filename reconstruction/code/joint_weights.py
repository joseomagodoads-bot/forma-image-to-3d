"""Skin the posed figure using the same image-space sections as its patterns."""
import numpy as np
from pose import calibration


def _ramp(v, lo, hi):
    t = np.clip((v-lo)/(hi-lo), 0., 1.)
    return t*t*(3.-2.*t)


def _hinge(xyz, a, pivot, b, width):
    # Bisect the two segment directions. This keeps the fold perpendicular
    # to the limb even where the near forearm turns toward the camera.
    u, v = pivot-a, b-pivot
    axis = u/np.linalg.norm(u) + v/np.linalg.norm(v)
    dist = (xyz-pivot) @ (axis/np.linalg.norm(axis))
    return _ramp(dist, -width, width)


def _raised_fold(part):
    # The raised loft has periodic columns followed by the two cap centres.
    # Measure arclength in world space separately along each column. The
    # compressed inner elbow has much less travel than the outer contour.
    cols = len(np.unique(part['uv'][:-2,0]))
    rings = part['vertices'][:-2].astype(float).reshape(-1,cols,3)
    steps = np.linalg.norm(np.diff(rings,axis=0),axis=2)
    arc = np.vstack((np.zeros(cols),np.cumsum(steps,axis=0)))
    # Section 10 is the crease in arms._raised. Ease between the shoulder
    # and wrist independently so all columns cross 50% at the same ring.
    start,mid,end = np.rint((len(rings)-1)*np.array([.19,.50,.925])).astype(int)
    t = (arc-arc[mid])/np.where(arc<arc[mid],arc[mid]-arc[start],arc[end]-arc[mid])
    t = np.clip(t,-1.,1.)
    t *= .82+.18*t*t
    return np.r_[_ramp(t,-1.,1.).ravel(),0.,1.]


def weights(parts, bones):
    """Set four glTF influences per vertex in place, preserving bind geometry."""
    ids = {b['name']: i for i, b in enumerate(bones)}
    piv = {b['name']: calibration.screen(b['position']) for b in bones}
    waist, neck, skull = [piv[k][1] for k in ('spine', 'neck', 'head')]
    for p in parts:
        bone, module = p['bone'], p.get('source_module')
        n = len(p['vertices'])
        j = np.zeros((n, 4), np.uint16)
        w = np.zeros((n, 4), np.float32)
        j[:, 0], w[:, 0] = ids[bone], 1.
        p.update(joints=j, weights=w)
        if bone in ('head', 'root') or not n:
            continue

        def blend(a, b, t, mask=None):
            sel = slice(None) if mask is None else mask
            j[sel, 0], j[sel, 1] = ids[a], ids[b]
            w[sel, 1] = t[sel]
            w[sel, 0] = 1.-w[sel, 1]

        xyz = calibration.screen(p['vertices'])
        x, y, z = xyz.T
        kind, _, side = bone.partition('_')
        if kind in ('arm', 'forearm', 'hand'):
            arm, lower, hand = [k+'_'+side for k in ('arm', 'forearm', 'hand')]
            shoulder, elbow, wrist = [piv[k] for k in (arm, lower, hand)]
            # The wrist of the raised arm projects back over its biceps.
            # Use local distance along the last section of the forearm
            # (including the bracelet), never the screen height alone.
            distal = np.array([-1.7,5.74,.5] if side=='L' else [-2.28,-5.54,-.24])
            d = (xyz-wrist) @ (distal/np.linalg.norm(distal))
            cuff = _ramp(d,-20.,22.)
            if kind == 'hand' or module == 'jewels':
                blend(lower,hand,cuff)
                continue
            travel = elbow-shoulder
            reach = (xyz-shoulder) @ (travel/np.linalg.norm(travel))
            outside = (x-shoulder[0]) * (1 if side == 'R' else -1)
            cap = _ramp(reach+.45*outside,-32.,54.)
            blend('chest',arm,cap)
            if module=='sleeves':
                continue
            if side=='R' and module=='arms':
                fold = _raised_fold(p)
                # Overlap the shoulder and wrist fields with the elbow field
                # without a hard spatial cutoff through the folded surface.
                root = (1.-cap)*(1.-_ramp(p['uv'][:,1],.19,.28))
                palm = cuff*_ramp(p['uv'][:,1],.78,.85)
                j[:] = [ids['chest'],ids[arm],ids[lower],ids[hand]]
                w[:] = np.stack(((1.-fold)*root,(1.-fold)*(1.-root),
                                 fold*(1.-palm),fold*palm),axis=1)
            else:
                fold = _hinge(xyz,shoulder,elbow,wrist,38.)
                blend(arm,lower,fold,reach>91.)
                blend(lower,hand,cuff,np.linalg.norm(xyz-wrist,axis=1)<57.)
        elif kind in ('thigh','shin','foot'):
            thigh, shin, foot, toe = [k+'_'+side for k in ('thigh','shin','foot','toe')]
            hip, knee, ankle = [piv[k] for k in (thigh,shin,foot)]
            # Preserve the footbed and the straps as a unit on the foot.
            if module=='sandals':
                continue
            blend(thigh,shin,_hinge(xyz,hip,knee,ankle,63.))
            share = _ramp(y-hip[1],-34.,70.)
            if module=='shorts':
                # Keep the shared centre seam on the pelvis.
                share *= _ramp(abs(x-454.),7.,42.)
            blend('hips',thigh,share,y<hip[1]+115.)
            blend(shin,foot,_ramp(y-ankle[1],-28.,27.),y>ankle[1]-45.)
            if module=='feet':
                # Shorter lateral digits begin further back than the hallux.
                # Match the same field on the instep, pads and enamel.
                tx,ty,tz = piv[toe]
                outer = (x-tx)*(-1 if side=='L' else 1)
                start = tz-(44. if side=='L' else 48.)-.4*np.maximum(outer-14.,0.)
                blend(foot,toe,_ramp(z-start,0.,36.),z>start)
        elif bone in ('chest', 'spine', 'hips', 'neck'):
            # Identical waist profile on the skin, seams, trim and waistband.
            blend('chest', 'spine', _ramp(y-waist, -95., -27.))
            blend('spine', 'hips', _ramp(y-waist, -23., 40.), y >= waist-25.)
            if module in ('bust', 'chain', 'jersey') or bone == 'neck':
                # Keep the collar on the neck, fading toward the clavicles.
                turn = _ramp(y-neck, 2., 39.)
                turn = 1.-(1.-turn)*(1.-_ramp(abs(x-piv['neck'][0]), 32., 53.))
                blend('neck', 'chest', turn, y < neck+50.)
                blend('head', 'neck', _ramp(y-skull, -15., 34.), y < skull+40.)
            if module in ('bust','jersey'):
                for s, direction in (('L', -1.), ('R', 1.)):
                    a = 'arm_'+s
                    dx, dy, dz = (xyz-piv[a]).T
                    # Only the outer shoulder cap follows the upper arm.
                    distance = np.sqrt(dx*dx + (.83*dy)**2 + dz*dz)
                    axis = piv['forearm_'+s]-piv[a]
                    travel = (xyz-piv[a]) @ (axis/np.linalg.norm(axis))
                    share = _ramp(travel+.45*direction*dx,-32.,54.)
                    share *= 1.-_ramp(distance, 27., 55.)
                    share *= _ramp(y-neck, 11., 40.)
                    # Transfer only chest weight so the neck transition remains
                    # continuous where the two envelopes touch.
                    for slot in (0, 1):
                        sel = (share > 0.) & (j[:, slot] == ids['chest'])
                        j[sel, 2] = ids[a]
                        w[sel, 2] = w[sel, slot]*share[sel]
                        w[sel, slot] -= w[sel, 2]
    return parts
