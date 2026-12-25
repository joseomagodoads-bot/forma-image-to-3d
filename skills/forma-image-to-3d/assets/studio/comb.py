"""Finishing strands defined in millimeters on the unposed head."""
from collections import defaultdict
import numpy as np
from loom import smooth, sweep, union
from locks import lock
import crown, fringe, curls, mantle


def _trace(mesh, column, drift, lift, offset):
    """Track the actual lock rings as the strand emerges and returns."""
    n = np.flatnonzero(mesh['uv'][:, 1] > 0)[0]
    rings = mesh['vertices'][:-2].reshape(-1, n, 3).astype(float)*1000
    rows = rings[2+offset:-2]
    t = np.linspace(0, 1, len(rows))
    arch = np.sin(np.pi*t)
    angle = n*(column+drift*arch*np.cos(np.pi*t+.4*offset))
    k = np.floor(angle).astype(int)
    i = np.arange(len(rows))
    v = rows[i, k % n]
    v += (angle-k)[:, None]*(rows[i, (k+1) % n]-v)
    normal = v - rows.mean(1)
    normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(.001)
    separation = lift*arch**1.15 - 1.35*(1-arch)**4
    path = v + separation[:, None]*normal
    # Filter ridge noise while preserving curved tips.
    path[1:-1] = (path[:-2]+2*path[1:-1]+path[2:])*.25
    return path


def build(ctx):
    groups = defaultdict(list)
    parts = []

    def thread(region, path, radius, shade='hair_dark'):
        t = np.linspace(0, 1, len(path))
        width = radius*.001*(.054 + np.sin(t*np.pi)**.69*(1.13-.39*t))
        strand = sweep('filo', path*.001, width, shade, sides=6, depth=.76*width)
        groups[(region, shade)].append(strand)

    # Hair folds back from the temple to the upper ear.
    # Fans start inside the cap and end beneath the long locks.
    fan = np.array([[102,1745,68,4,3], [127,1707,64,12,6],
                    [137,1684,42,13,7], [143,1675,15,11,6],
                    [147,1676,-9,10,5], [149,1664,-35,8,4],
                    [149,1638,-58,2,1], [145,1616,-70,.2,.15]])
    for i in range(3):
        g = fan.copy()
        g[:, 0] += i*np.array([0,1,1,1,1,1,0,0])
        g[:, 1] += i*np.array([0,16,17,14,11,5,-2,-6])
        g[:, 2] -= i*np.array([0,5,5,3,0,2,5,6])
        parts.append(lock('Tuck_%d'%i, g*.001, 'hair' if i else 'hair_dark',
                          317+i, 5, 16, axis=[0,1,0], twist=-.25))

    # Use three paths per main lock. Each group has its own
    # transport frame that defines the outer side.
    def follow(mesh, region, base, scale, count):
        for j in range(count):
            f = len(groups[(region,'hair_dark')]) + j + len(mesh['name'])
            side = [-.096,.047,.133][j] + .024*np.cos(2.31*f)
            drift = (.054+.024*np.sin(f))*(-1 if j==1 else 1)
            lift = [.79,1.26,3.1][j]*scale
            path = _trace(mesh,base+side,drift,lift,f%5)
            shade = 'hair_dark' if j<2 else ('hair_mid' if f%3 else 'hair')
            thread(region, path, [.72,.52,.68][j]*scale**.5, shade)

    for m in parts:
        follow(m, 'Tuck', .25, .81, 2)
    for m in crown.build(ctx)[1:]:
        follow(m, 'Crown', .75, 1.12, 3)
    for m in fringe.build(ctx):
        if m['name'].split('_')[-1] in ('wing','sickle','temple','hollow','fold',
                'arc','billow','ripple','trace','shade','tine','fall','curl','hook'):
            follow(m, 'Fringe', .75, .93, 3)
    for m in curls.build(ctx):
        label = m['name'][5:]
        if label in ('crest','swell','inside','outside','under','collar'):
            follow(m, 'Shoulder', .20, 1.77, 3)
        elif label in ('eddy','flick','loop','temple','veil','neck'):
            follow(m, 'Edges', .31 if label=='temple' else .23, 1.12, 2)
    for m in mantle.build(ctx)[9:]:
        if m['name'] not in ('cascade_21','cascade_24'):
            follow(m, 'Back', .75, 1.67, 2)

    # Loose half-turns rooted at the fringe with independent tips.
    def arc(zone, r, *coords, shade='hair_dark'):
        thread(zone, smooth(coords, 6), r, shade)
    arc('Part',.72,(-32,1794,86),(-34,1812,89),(-19,1834,71),
        (20,1851,28),(65,1834,-6),(90,1804,-29), shade='hair_mid')
    arc('Part',.68,(-26,1802,85),(-44,1808,94),(-75,1791,101),
        (-102,1750,105),(-110,1707,99))
    arc('Brow',.77,(-37,1781,113),(-52,1743,149),(-45,1697,150),
        (-27,1666,134),(-8,1653,127),(7,1650,119))
    arc('Brow',.66,(-20,1775,125),(-3,1741,155),(2,1697,152),
        (-4,1665,137),(-16,1646,119),(-21,1643,113))
    arc('Brow',.53,(22,1750,134),(43,1717,144),(64,1686,132),
        (82,1671,110),(99,1666,95))
    arc('Brow',.63,(-74,1750,118),(-80,1702,128),(-83,1668,120),
        (-80,1646,111),(-73,1638,108))
    arc('Cheeks',.81,(-111,1672,99),(-113,1638,107),(-104,1616,104),
        (-85,1601,101),(-63,1599,105))
    arc('Cheeks',.58,(-107,1641,94),(-105,1618,101),(-92,1598,98),
        (-73,1588,96),(-60,1588,96))
    arc('Cheeks',.78,(101,1661,92),(97,1628,101),(90,1604,101),
        (76,1587,105),(58,1581,107))
    arc('Cheeks',.67,(112,1662,86),(110,1615,88),(94,1577,92),
        (78,1559,95),(61,1552,95))
    arc('Cheeks',.87,(127,1689,51),(138,1667,38),(137,1648,24),
        (129,1626,31),(120,1609,39),(114,1593,43))
    arc('Cheeks',.67,(121,1666,55),(128,1642,45),(122,1617,47),
        (108,1591,53),(103,1574,53))
    arc('Loose',1.04,(105,1645,84),(110,1593,84),(88,1547,83),
        (49,1496,77),(36,1452,73),(50,1424,79),(87,1411,65))
    arc('Loose',1.17,(-136,1686,61),(-179,1642,79),(-194,1589,97),
        (-184,1540,98),(-152,1517,111),(-119,1516,122), shade='hair')
    arc('Loose',.71,(-145,1656,74),(-180,1607,106),(-173,1556,111),
        (-139,1518,128),(-105,1496,127),(-83,1499,116), shade='hair_mid')
    arc('Loose',1.18,(-154,1583,76),(-181,1535,99),(-214,1478,113),
        (-219,1431,132),(-199,1404,154),(-155,1402,166))
    arc('Loose',.97,(-89,1530,87),(-75,1479,119),(-91,1427,151),
        (-143,1377,175),(-191,1351,178),(-210,1326,152))
    arc('Loose',1.14,(-190,1396,135),(-231,1356,142),(-236,1305,127),
        (-202,1263,132),(-146,1242,157),(-114,1218,168),shade='hair')
    arc('Loose',1.1,(-133,1290,163),(-126,1244,186),(-158,1191,170),
        (-171,1148,156),(-147,1116,136),(-116,1119,120))
    arc('Loose',.92,(128,1738,18),(160,1692,5),(182,1629,-18),
        (208,1579,-22),(207,1534,-29),(177,1510,-61),shade='hair')
    arc('Loose',1.02,(142,1694,-33),(158,1640,-19),(168,1566,-25),
        (145,1497,-52),(106,1452,-86),(93,1411,-120))
    return parts + [union('Wisp_'+zone+'_'+shade, group)
                    for (zone, shade), group in groups.items()]
