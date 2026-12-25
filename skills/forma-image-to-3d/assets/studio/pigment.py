"""Portrait pigments in sRGB. The exporter converts to linear light.

MEASUREMENTS stores (x, y, radius, median_sRGB) for the 1152 by 1728 source.
Origin is at top left. Each channel uses the median of a centered square
of width 2 * radius + 1. Studio lights add the reflections.
"""

MEASUREMENTS = {
    "hair_dark":  (315,  920, 13, "#1A192A"),
    "hair":       (735,  105, 10, "#322D44"),
    "hair_mid":   (341,  344, 11, "#513F5F"),
    "hair_light": (505,  226,  7, "#5C476A"),
    "skin":       (642,  674, 16, "#D4A8A6"),
    "blush":      (675,  550, 13, "#CE8689"),
    "lip":        (598,  778,  2, "#CB8185"),
    "iris":       (613,  493,  3, "#725487"),
    "iris_deep":  (648,  464,  3, "#2D223F"),
    "iris_light": (633,  501,  3, "#C392AF"),
    "dress":      (715, 1621, 10, "#191925"),
    "dress_light":(539, 1611,  9, "#453849"),
    "gem":        (876,  726,  5, "#8C62AB"),
    "lash":       (663,  444,  3, "#21181F"),
}

# Estimate albedo for warm key and cool fill lights.
# Keep room for shadow detail on satin folds and hair locks.
# Blend the blush tint locally over the skin base.
SWATCH = {
    "hair_dark":   "#28243A",
    "hair":        "#38324B",
    "hair_mid":    "#493E5C",
    "hair_light":  "#665274",
    "skin":        "#F0B6B2",
    "blush":       "#E87F89",
    "lip":         "#C8707C",
    "iris":        "#7F609D",
    "iris_deep":   "#392A4C",
    "iris_light":  "#D9A6D7",
    "dress":       "#2B2739",
    "dress_light": "#41374D",
    "gem":         "#996DC5",
    "lash":        "#281B2A",
}
