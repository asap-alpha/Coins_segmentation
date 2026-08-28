"""Edge-based circle detection - the improvement path for the hard frames.

Motivation
----------
On the lined-paper frames the silver coins are separable from the paper by
neither intensity (0.06 sigma) nor chroma (they are neutral grey, like the
paper). Every region-based method - thresholding, region growing and K-means
alike - therefore fails, because all three decide membership from pixel
appearance, and here the appearance is genuinely the same.

What still distinguishes a coin is its BOUNDARY: the rim produces a closed,
approximately circular edge. The Hough circle transform accumulates votes for
circle centres and radii from that edge evidence, so it succeeds precisely
where region-based segmentation cannot. It also separates touching coins for
free, because each rim votes for its own centre.

This is the concrete answer to "how could techniques studied in earlier weeks
improve the segmentation results?" - edge detection plus the Hough transform.
"""
import cv2
import numpy as np


def detect_circles(img, dp=1.2, min_dist_frac=0.06, param1=120, param2=55,
                   min_r_frac=0.025, max_r_frac=0.16, blur=9):
    """Return a list of (x, y, r) circles in pixel units."""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (blur, blur), 2)
    w = g.shape[1]
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=dp,
                         minDist=max(8, int(min_dist_frac * w)),
                         param1=param1, param2=param2,
                         minRadius=max(3, int(min_r_frac * w)),
                         maxRadius=int(max_r_frac * w))
    if c is None:
        return []
    return [tuple(map(float, v)) for v in c[0]]


def circles_to_mask(shape, circles):
    """Rasterise circles into a binary mask (filled discs)."""
    m = np.zeros(shape[:2], np.uint8)
    for (x, y, r) in circles:
        cv2.circle(m, (int(round(x)), int(round(y))), int(round(r)), 255, -1)
    return m


def circles_to_labels(shape, circles):
    """Label image, one label per circle - keeps touching coins separate."""
    lab = np.zeros(shape[:2], np.int32)
    for i, (x, y, r) in enumerate(sorted(circles, key=lambda c: -c[2]), 1):
        tmp = np.zeros(shape[:2], np.uint8)
        cv2.circle(tmp, (int(round(x)), int(round(y))), int(round(r)), 255, -1)
        lab[(tmp > 0) & (lab == 0)] = i
    return lab


def refine_with_mask(circles, region_mask, min_overlap=0.35):
    """Keep only circles that overlap a region-based mask.

    Used when combining Hough with one of the three mandated methods: the
    region mask supplies appearance evidence, the circles supply shape and
    instance separation, and requiring both suppresses spurious circles found
    in background texture.
    """
    if region_mask is None or (region_mask > 0).sum() == 0:
        return circles
    keep = []
    for (x, y, r) in circles:
        tmp = np.zeros(region_mask.shape, np.uint8)
        cv2.circle(tmp, (int(round(x)), int(round(y))), int(round(r)), 255, -1)
        inter = ((tmp > 0) & (region_mask > 0)).sum()
        if inter / max((tmp > 0).sum(), 1) >= min_overlap:
            keep.append((x, y, r))
    return keep


def nms_circles(circles, centre_frac=0.6, iou_thresh=0.55):
    """Non-maximum suppression for circles.

    HoughCircles commonly returns several concentric detections for one coin
    (rim, inner disc of a bimetallic coin, and radii in between). Two circles
    are treated as the same object when one centre falls well inside the other,
    or when their areas overlap substantially. The larger circle is kept, since
    the coin's outer rim is the boundary we want to measure.
    """
    kept = []
    for (x, y, r) in sorted(circles, key=lambda c: -c[2]):
        dup = False
        for (kx, ky, kr) in kept:
            d = np.hypot(x - kx, y - ky)
            if d < centre_frac * max(kr, r):
                dup = True
                break
            if d < kr + r:                                  # circles intersect
                # cheap circle-circle intersection area
                if d <= abs(kr - r):
                    inter = np.pi * min(kr, r) ** 2
                else:
                    a1 = np.arccos(np.clip((d*d + r*r - kr*kr) / (2*d*r), -1, 1))
                    a2 = np.arccos(np.clip((d*d + kr*kr - r*r) / (2*d*kr), -1, 1))
                    inter = (r*r*(a1 - np.sin(2*a1)/2) + kr*kr*(a2 - np.sin(2*a2)/2))
                union = np.pi*r*r + np.pi*kr*kr - inter
                if union > 0 and inter/union >= iou_thresh:
                    dup = True
                    break
        if not dup:
            kept.append((x, y, r))
    return kept
