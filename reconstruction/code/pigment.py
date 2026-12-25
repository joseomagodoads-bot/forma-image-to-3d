"""brazil-10.jpeg, 1008 x 1792, sRGB. Pixel centers measured from top left.

OBSERVED follows PATCHES in order. Each value is the channel median of a
5 x 5 window, reduced to 3 x 3 for the iris, lip and pendant's green facet.
"""
PATCHES={'hair': (484, 81),
 'hair_mid': (497, 93),
 'hair_dark': (616, 612),
 'hair_light': (403, 135),
 'skin': (529, 936),
 'forehead': (466, 172),
 'arm': (691, 444),
 'blush': (459, 245),
 'iris': (450, 222),
 'lip': (504, 263),
 'dress': (461, 446),
 'dress_light': (439, 454),
 'gem': (513, 408),
 'lining': (526, 869),
 'green': (512, 376),
 'navy': (354, 765),
 'polish': (483, 1719)}
OBSERVED=['#291e1c', '#4c3531', '#141110', '#7f5f4d', '#cd885f', '#cb8b65', '#d08f67',
 '#ca7c58', '#945d34', '#dc7e64', '#f9ce4b', '#fad251', '#5c9239', '#e9e0de',
 '#2b713f', '#2b4e90', '#2e653a']

# Inferred base colors. Restore the warmth lost under the blue studio rim,
# allowing for the lock vertex tints and the additional hair shading factor.
# Assume the shirt contributes a yellow cast to the green pendant.
SWATCH=dict(skin='#d28a5c',lip='#c75c4a',gem='#11824a',polish='#106136',
            hair_dark='#21130e',hair='#372014',hair_mid='#553322',hair_light='#895332',
            yellow='#ffd12c',green='#00844a',navy='#214896',white='#fffcf6',
            dress='#ffd12c',dress_light='#ffdf65')
