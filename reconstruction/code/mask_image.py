"""Isolate a subject using a mask, alpha channel or uniform background."""

import math

import numpy as np
from PIL import Image


class MaskError(ValueError):
    """Segmentation requires a clearer reference or mask."""


_HINT = "Use a transparent PNG or supply a white mask on a black background."


def _border(a):
    return np.concatenate((a[0], a[-1], a[1:-1, 0], a[1:-1, -1]))


def _clean(fg):
    """Group horizontal runs by eight-way connectivity to preserve narrow stems and openings."""
    parents, areas, runs = [], [], []

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    prev = []
    for y, row in enumerate(fg):
        ends = np.flatnonzero(np.diff(row, prepend=False, append=False))
        cur = []
        j = 0
        for x0, x1 in ends.reshape(-1, 2).tolist():
            # Exclusive end. Equal start and end coordinates across rows indicate a diagonal.
            while j < len(prev) and prev[j][1] < x0:
                j += 1
            k, label = j, None
            while k < len(prev) and prev[k][0] <= x1:
                r = root(prev[k][2])
                if label is None:
                    label = r
                elif r != label:
                    parents[r] = label
                    areas[label] += areas[r]
                    areas[r] = 0
                k += 1
            if label is None:
                label = len(parents)
                parents.append(label)
                areas.append(0)
            areas[label] += x1 - x0
            cur.append((x0, x1, label))
            runs.append((y, x0, x1, label))
        prev = cur
        if len(runs) > 500_000:
            raise MaskError("The silhouette has too many fragments. " + _HINT)

    largest = max(areas, default=0)
    if largest < max(4, fg.size // 10000):
        raise MaskError("No clear object found. Crop closer to the object. " + _HINT)
    minimum = max(4, int(largest * 0.001))
    kept = [n for n in areas if n >= minimum]
    if largest < 0.4 * sum(kept) or sum(kept) < 0.5 * sum(areas):
        raise MaskError("Too many separate regions. Isolate one object. " + _HINT)
    for y, x0, x1, label in runs:
        if areas[root(label)] < minimum:
            fg[y, x0:x1] = False
    return dict(components=len(kept), removed_pixels=sum(areas) - sum(kept))


def _by_color(rgb, tolerance):
    edge = _border(rgb).astype(np.int16)
    bg = np.rint(np.median(edge, axis=0)).astype(np.int16)
    distances = np.abs(edge - bg).max(axis=1)
    # Estimate noise from the median so the subject can touch the border.
    noise = float(np.median(distances))
    if tolerance is None:
        tolerance = min(48, max(6, math.ceil(3.5 * noise + 2)))
    try:
        tol = float(tolerance)
    except (ValueError, TypeError, OverflowError):
        tol = math.nan
    if not 0 <= tol <= 255:
        raise MaskError("Specify an RGB tolerance between 0 and 255.")
    support = float(np.mean(distances <= tol))
    if support < 0.60 or noise > 22:
        raise MaskError("The border has no consistent background color. " + _HINT)
    # Classify the interior too, preserving openings in handles and rings.
    fg = np.zeros(rgb.shape[:2], dtype=bool)
    for channel in range(3):
        fg |= np.abs(rgb[..., channel].astype(np.int16) - bg[channel]) > tol
    return fg, dict(method="border", background_rgb=bg.tolist(),
                    tolerance=tol, border_support=support)


def segment(image, mask=None, tolerance=None):
    """Return a Boolean [y,x] array and JSON-compatible diagnostics.

    An explicit mask (L >= 128) takes precedence and preserves isolated details.
    Without alpha, tolerance sets the maximum difference per RGB channel.
    """
    if mask is not None:
        if mask.size != image.size:
            raise MaskError("The mask and image must have identical dimensions.")
        fg = np.asarray(mask.convert("L")) >= 128
        if not fg.any():
            raise MaskError("The mask is empty. Paint the object white.")
        diag = dict(method="mask", threshold=128, removed_pixels=0)
    else:
        if min(image.size) < 3:
            raise MaskError("Use a larger image with a margin around the subject.")
        image = image if image.mode == "RGBA" else image.convert("RGBA")
        rgba = np.asarray(image)
        alpha = rgba[..., 3]
        histogram = np.asarray(image.getchannel("A").histogram())
        if histogram[0] == alpha.size:
            raise MaskError("The entire image is transparent. Supply a visible subject.")
        base = float(np.median(_border(alpha)))
        # Preserve a translucent subject even if an isolated pixel is opaque.
        count = int(histogram[int(base) + 1:].sum())
        rank = max(1, math.ceil(count * 0.01))
        peak = 255 - int(np.searchsorted(histogram[::-1].cumsum(), rank))
        if base <= 0.45 * peak and peak - base >= 8:
            threshold = math.ceil((base + peak) / 2)
            fg = alpha >= threshold
            diag = dict(method="alpha", threshold=threshold)
        else:
            fg, diag = _by_color(rgba[..., :3], tolerance)
            fg &= alpha > 0
        diag.update(_clean(fg))

    rows = np.flatnonzero(fg.any(axis=1))
    cols = np.flatnonzero(fg.any(axis=0))
    diag.update(foreground_pixels=int(fg.sum()), coverage=float(fg.mean()),
                bbox=[int(cols[0]), int(rows[0]), int(cols[-1])+1, int(rows[-1])+1],
                touches_border=bool(_border(fg).any()))
    return fg, diag


if __name__ == "__main__":
    import json

    shape = np.zeros((72, 96), dtype=bool)
    shape[20:65, 10:70] = True
    shape[30:55, 60:85] = True
    shape[35:50, 70:80] = False
    shape[:20, 30] = True
    noisy = np.random.default_rng(1).integers(-5, 6, (72, 96, 3))
    rgb = (noisy + [42, 188, 120]).astype(np.uint8)
    rgb[shape] = rgb[5, 2] = (255, 255, 255)
    ref = Image.fromarray(rgb).convert("RGBA")
    auto, info = segment(ref)
    assert np.array_equal(auto, shape) and info["removed_pixels"] == 1
    json.dumps(info, allow_nan=False)
    ref.putalpha(Image.fromarray(np.uint8(shape) * 110))
    ref.putpixel((2, 5), (255, 255, 255, 255))
    auto, info = segment(ref)
    assert info["method"] == "alpha" and np.array_equal(auto, shape)
    explicit = Image.fromarray(np.uint8(~shape) * 255)
    assert np.array_equal(segment(ref, explicit)[0], ~shape)
    for invalid in (Image.new("RGBA", ref.size), Image.new("RGB", ref.size),
                    Image.fromarray(np.random.default_rng(2).integers(
                        0, 256, rgb.shape, dtype=np.uint8))):
        try:
            segment(invalid)
        except MaskError:
            continue
        raise AssertionError("Ambiguous mask accepted")
    print("Mask tests passed.")
