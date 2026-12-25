"""Apply linear-light skin tints before rotating the head."""
import numpy as np


def tone(parts):
    """Modulate existing vertex colors in local millimeters."""
    for p in parts:
        if p['material'] != 'skin':
            continue
        xyz = np.asarray(p['vertices']) * 1000.
        x, y, z = xyz.T
        a = np.abs(x)
        density = np.zeros_like(xyz, dtype=float)

        def spot(cx, cy, rx, ry):
            return np.exp(-((a-cx)/rx)**2 - ((y-cy)/ry)**2)

        def wash(mask, rgb):
            density[:] += mask[:, None] * rgb

        if p.get('bone') == 'head' or p['name'] == 'visage':
            front = np.clip((z-15)/48, 0., 1.)
            # Blush rises toward the temples and softens near the nose.
            cheek = spot(66, 1609+.19*(a-66), 37, 19)
            glow = spot(53, 1617+.16*(a-53), 18, 6)
            wash(front * (cheek*(1-.27*glow) + .27*spot(55, 1609, 61, 31)),
                 (.026, .395, .275))
            wash(front * spot(0, 1601, 16, 12)*(1-.76*spot(0, 1605, 5, 5)),
                 (.009, .135, .117))
            wash(front * spot(8, 1596, 6, 3.5), (.048, .118, .094))
            wash(front * spot(0, 1565, 28, 12), (.025, .14, .12))
            # Plum shading at the outer corner and pink under the brow.
            arch = 1681-.006*(a-55)**2
            wash(front * spot(56, arch-2, 37, 6), (.06, .105, .076))
            wash(front * spot(58, arch-19, 37, 11), (.105, .24, .16))
            wash(front * spot(80, 1649, 18, 14), (.20, .38, .245))
            wash(front * spot(23, 1643, 14, 11), (.06, .15, .125))
            wash(spot(0, 1769-.004*a*a, 179, 52), (.16, .24, .2))
            wash(spot(123, 1624, 20, 46), (.04, .21, .155))
        else:
            if p['name']=='Torso':
                shade=np.exp(-((x-136)/43)**2-((y-1381)/52)**2)*np.clip((z-8)/60,0,1)
                wash(shade,(.117,.179,.179))
            # Preserve light base color between the collarbone and shoulders.
            collar = 1377+.18*a
            chest = np.exp(-((z-60)/55)**2)
            light = np.maximum(chest*spot(84, collar, 73, 9),
                               spot(178, 1430, 46, 26)*np.exp(-(z/65)**2))
            wash(1-light, (.012, .047, .044))
            wash(chest * spot(75, collar+17, 65, 14), (.065, .12, .10))
            wash(spot(0, 1518, 60, 60), (.09, .17, .135))
            for joint, radius in [((-225,1117,18), 62), ((248,1136,95), 62),
                                  ((-122,788,149), 73), ((114,1420,151), 71)]:
                wash(np.exp(-np.sum(((xyz-joint)/radius)**2, axis=1)), (.018, .15, .12))
        p['colors'] = (p.get('colors', 1.) * np.exp(-density)).astype('f')
    return parts
