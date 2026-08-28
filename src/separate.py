"""Splitting touching objects - distance transform + watershed.

None of the three mandated segmentation methods can separate coins that touch:
they all return one connected region. This module implements the classical
remedy (Task 7 / Critical Analysis Q7): the Euclidean distance transform of the
binary mask peaks at each object's centre, those peaks seed a watershed, and the
watershed lines cut the blob along the necks between coins.

Results are reported both WITHOUT and WITH this step, to show its effect.
"""
import cv2
import numpy as np


def distance_watershed(mask, rel_thresh=0.45, min_distance=None):
    """Split a binary mask into separate objects.

    rel_thresh - sure-foreground is dist > rel_thresh * max(dist) taken PER
                 connected component, so a small coin beside a large one is not
                 swallowed by the larger one's distance peak.

    Returns an int32 label image (0 = background, 1..n = objects).
    """
    m = (mask > 0).astype(np.uint8)
    if m.sum() == 0:
        return np.zeros(m.shape, np.int32)

    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)

    # per-component thresholding of the distance map
    n, lab = cv2.connectedComponents(m, 8)
    sure_fg = np.zeros(m.shape, np.uint8)
    for i in range(1, n):
        comp = (lab == i)
        d = dist * comp
        peak = d.max()
        if peak <= 0:
            continue
        t = rel_thresh * peak if min_distance is None else max(rel_thresh * peak, min_distance)
        sure_fg[(d >= t) & comp] = 255

    sure_bg = cv2.dilate(m * 255, np.ones((3, 3), np.uint8), iterations=5)
    unknown = cv2.subtract(sure_bg, sure_fg)

    n_mark, markers = cv2.connectedComponents(sure_fg, 8)
    markers = markers + 1
    markers[unknown == 255] = 0

    rgb = cv2.cvtColor(m * 255, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(rgb, markers)

    out = np.zeros(m.shape, np.int32)
    k = 0
    for i in range(2, n_mark + 1):
        region = (markers == i) & (m > 0)
        if region.sum() > 0:
            k += 1
            out[region] = k
    return out


def labels_to_mask(labels):
    """Binary mask with 1px gaps between adjacent objects (watershed lines)."""
    return ((labels > 0).astype(np.uint8)) * 255
