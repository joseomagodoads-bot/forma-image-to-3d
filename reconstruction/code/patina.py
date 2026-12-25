"""Apply translucent skin colors in linear light before rotating the head."""
import numpy as np


def tone(parts):
    """Adjust existing vertex colors in local coordinates measured in millimeters."""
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
            # Blush rises toward the temples and fades near the nose.
            cheek = spot(66, 1609+.19*(a-66), 37, 19)
            glow = spot(53, 1617+.16*(a-53), 18, 6)
            wash(front * (cheek*(1-.27*glow) + .27*spot(55, 1609, 61, 31)),
                 (.023, .312, .231))
            wash(front * spot(0, 1601, 16, 12)*(1-.76*spot(0, 1605, 5, 5)),
                 (.009, .135, .117))
            wash(front * spot(8, 1596, 6, 3.5), (.048, .118, .094))
            wash(front * spot(0, 1565, 28, 12), (.025, .14, .12))
            # Blend plum at the outer corner and pink beneath the eyebrow.
            arch = 1681-.006*(a-55)**2
            wash(front * spot(56, arch-2, 37, 6), (.06, .105, .076))
            wash(front * spot(58, arch-19, 37, 11), (.105, .24, .16))
            wash(front * spot(80, 1649, 18, 14), (.20, .38, .245))
            wash(front * spot(23, 1643, 14, 11), (.06, .15, .125))
            wash(spot(0, 1769-.004*a*a, 179, 52), (.16, .24, .2))
            wash(spot(123, 1624, 20, 46), (.04, .21, .155))
        p['colors'] = (p.get('colors', 1.) * np.exp(-density)).astype('f')
    return parts
