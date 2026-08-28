"""The three segmentation methods mandated by the question.

  1. Thresholding    - global (Otsu) and adaptive
  2. Region growing  - implemented from scratch (no OpenCV segmentation call)
  3. K-means         - clustering in colour space

All three return a binary uint8 mask (255 = object).

Polarity assumption
-------------------
Coins occupy a minority of every frame in this dataset, so where a method
produces two classes we keep the SMALLER one as the object. This assumption is
stated in the report; it is what lets a single pipeline handle both dark coins
on white paper and bright coins on a dark desk.
"""
from collections import deque
import cv2
import numpy as np

from common import clean_mask, to_gray


def _pick_minority(mask):
    """Given a binary mask, return whichever class covers less of the frame."""
    frac = (mask > 0).mean()
    return mask if frac <= 0.5 else cv2.bitwise_not(mask)


# ----------------------------------------------------------- 1. THRESHOLDING

def threshold_global(gray, value=None):
    """Global thresholding. value=None uses Otsu's automatic threshold."""
    if value is None:
        t, m = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        t, m = cv2.threshold(gray, value, 255, cv2.THRESH_BINARY)
    return _pick_minority(m), t


def threshold_adaptive(gray, block=51, C=5, method='gaussian'):
    """Adaptive thresholding - threshold computed per neighbourhood.

    Expected to beat global thresholding wherever illumination is uneven.
    """
    block = block if block % 2 == 1 else block + 1
    m = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C if method == 'gaussian'
        else cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY, block, C)
    return _pick_minority(m)


# ---------------------------------------------------------- 2. REGION GROWING

def region_growing(gray, seeds, tolerance=18, connectivity=8, use_running_mean=True):
    """Seeded region growing, implemented explicitly.

    Starting from each seed, neighbouring pixels are appended to the region
    while they satisfy the similarity criterion. Two criteria are supported:

      use_running_mean=True   |I(p) - mean(region)| <= tolerance   (adaptive)
      use_running_mean=False  |I(p) - I(seed)|     <= tolerance   (fixed)

    The running-mean variant tolerates gradual shading across an object; the
    fixed-seed variant is stricter and more prone to under-growing.
    """
    h, w = gray.shape
    g = gray.astype(np.float64)
    out = np.zeros((h, w), np.uint8)
    visited = np.zeros((h, w), bool)

    if connectivity == 8:
        nbrs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    else:
        nbrs = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    for (sy, sx) in seeds:
        if not (0 <= sy < h and 0 <= sx < w) or visited[sy, sx]:
            continue
        total = g[sy, sx]
        count = 1
        seed_val = g[sy, sx]
        q = deque([(sy, sx)])
        visited[sy, sx] = True
        out[sy, sx] = 255
        while q:
            y, x = q.popleft()
            ref = (total / count) if use_running_mean else seed_val
            for dy, dx in nbrs:
                ny, nx = y + dy, x + dx
                if not (0 <= ny < h and 0 <= nx < w) or visited[ny, nx]:
                    continue
                if abs(g[ny, nx] - ref) <= tolerance:
                    visited[ny, nx] = True
                    out[ny, nx] = 255
                    total += g[ny, nx]
                    count += 1
                    q.append((ny, nx))
    return out


def auto_seeds(gray, n_per_object=1, strategy='distance'):
    """Automatic seed placement, so region growing can run unsupervised.

    'distance' - rough Otsu foreground, then the pixel furthest from any
                 boundary inside each connected component (its "core").
    'centre'   - a single seed at the image centre.
    'grid'     - a regular grid of seeds across the frame.

    The report compares these, which is what "investigate the effect of
    seed-point selection" asks for.
    """
    h, w = gray.shape
    if strategy == 'centre':
        return [(h // 2, w // 2)]
    if strategy == 'grid':
        ys = np.linspace(h * 0.2, h * 0.8, 4).astype(int)
        xs = np.linspace(w * 0.2, w * 0.8, 4).astype(int)
        return [(int(y), int(x)) for y in ys for x in xs]

    rough, _ = threshold_global(gray)
    rough = clean_mask(rough)
    n, lab, st, _ = cv2.connectedComponentsWithStats(rough, 8)
    seeds = []
    for i in range(1, n):
        comp = (lab == i).astype(np.uint8)
        dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
        if n_per_object == 1:
            _, _, _, mx = cv2.minMaxLoc(dist)
            seeds.append((int(mx[1]), int(mx[0])))
        else:
            ys, xs = np.where(dist > 0.6 * dist.max())
            idx = np.linspace(0, len(ys) - 1, n_per_object).astype(int)
            seeds += [(int(ys[j]), int(xs[j])) for j in idx]
    return seeds


# ---------------------------------------------------------------- 3. K-MEANS

def kmeans_segment(img, K=2, use_colour=True, use_position=False, attempts=5):
    """K-means clustering of pixels, then selection of the object cluster.

    Features are L*a*b* colour (perceptually closer to how the gold rim and
    silver centre differ from paper) or plain intensity. With K>2 the clusters
    are ranked and the smallest non-background ones are merged into the object.
    """
    if use_colour:
        feat = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32)
    else:
        feat = to_gray(img).reshape(-1, 1).astype(np.float32)

    if use_position:
        h, w = img.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        pos = np.stack([yy.ravel(), xx.ravel()], 1).astype(np.float32)
        pos *= 255.0 / max(h, w)
        feat = np.hstack([feat, pos])

    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    cv2.setRNGSeed(0)
    _, labels, centres = cv2.kmeans(feat, K, None, crit, attempts, cv2.KMEANS_PP_CENTERS)
    labels = labels.reshape(img.shape[:2])

    # background = the single largest cluster; object = everything else,
    # but only clusters that together stay a minority of the frame.
    sizes = [(int((labels == k).sum()), k) for k in range(K)]
    sizes.sort(reverse=True)
    bg = sizes[0][1]
    mask = ((labels != bg).astype(np.uint8)) * 255
    if (mask > 0).mean() > 0.5:                    # background was fragmented
        mask = ((labels == sizes[-1][1]).astype(np.uint8)) * 255
    return mask, labels


SEG_METHODS = ('threshold_global', 'threshold_adaptive', 'region_growing', 'kmeans')
