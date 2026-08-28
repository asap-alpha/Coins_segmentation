"""Shared utilities: dataset access, preprocessing, visualisation.

CSCD608 Q4 - Automated Image Segmentation and Object Measurement (coins).
"""
import os, csv, time
import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data')
CAPTURED = os.path.join(DATA, 'captured')
GT = os.path.join(DATA, 'ground_truth')
RESULTS = os.path.join(ROOT, 'results')

# Published diameters of the Ghanaian coins in this dataset (mm).
# Sources: Numista / Foronum / updown.ru coin catalogues.
COIN_DIAMETERS_MM = {
    '2 cedis bimetallic 2019': 27.6,
    '50 pesewas': 26.4,
    '1 cedi bimetallic 2022': 26.0,
    '20 pesewas': 23.5,
    '10 pesewas': 20.4,
}
# NOTE two of the five denominations are bimetallic (2 cedis and 1 cedi) and
# they differ by only 1.6 mm, so "the coin with the brass ring" does NOT
# identify a unique reference diameter. Calibration therefore fits a single
# scale against the whole catalogue rather than trusting one coin - see
# measure.calibrate_by_catalogue.
CEDI_1_DIAMETER_MM = 26.0

WORK_WIDTH = 1200   # images are downscaled to this width for processing

# K-means initialises its centres randomly, so results vary between runs unless
# the RNG is pinned. Every experiment in this project is therefore deterministic
# and reproducible; the run-to-run variability that seeding hides is measured
# separately and reported (experiment E9).
RNG_SEED = 0
cv2.setRNGSeed(RNG_SEED)


def load_manifest():
    """Return the dataset manifest as a list of dicts."""
    with open(os.path.join(DATA, 'manifest.csv')) as f:
        return list(csv.DictReader(f))


def image_path(row):
    return os.path.join(CAPTURED, row['group'], row['filename'])


def load(path, width=WORK_WIDTH):
    """Read an image and downscale to a fixed working width (keeps aspect)."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    if width and img.shape[1] > width:
        s = width / img.shape[1]
        img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img


# ---------------------------------------------------------------- preprocessing

def to_gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def preprocess(img, method='gaussian', ksize=5):
    """Denoise while preserving object boundaries.

    Two filters are compared in the experiments:
      gaussian - fast, linear, blurs edges along with noise
      bilateral - edge-preserving, slower
    """
    g = to_gray(img)
    if method == 'none':
        return g
    if method == 'gaussian':
        return cv2.GaussianBlur(g, (ksize, ksize), 0)
    if method == 'median':
        return cv2.medianBlur(g, ksize)
    if method == 'bilateral':
        return cv2.bilateralFilter(g, 9, 75, 75)
    raise ValueError(method)


def add_gaussian_noise(img, sigma):
    """Additive Gaussian noise, for the controlled noise-sensitivity study."""
    n = np.random.normal(0, sigma, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- mask cleanup

def fill_holes(mask):
    """Fill interior holes: a coin imaged as a bright rim around a darker centre
    (or vice versa) segments as a ring. Flood-filling the background from the
    border and inverting converts such rings into solid discs."""
    m = (mask > 0).astype(np.uint8) * 255
    h, w = m.shape
    # pad with a 1px background border so the flood seed is guaranteed to be
    # background even when a foreground region touches the frame edge
    big = np.zeros((h + 2, w + 2), np.uint8)
    big[1:-1, 1:-1] = m
    ff = big.copy()
    cv2.floodFill(ff, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 255)
    holes = cv2.bitwise_not(ff)[1:-1, 1:-1]
    return m | holes


def clean_mask(mask, open_k=5, close_k=7, min_area_frac=0.0005, fill=True):
    """Morphological cleanup + removal of specks.

    Kept deliberately simple and identical across all three segmentation
    methods so the comparison stays fair.
    """
    m = (mask > 0).astype(np.uint8) * 255
    if open_k:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (open_k, open_k))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    if close_k:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_k, close_k))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    if fill:
        m = fill_holes(m)
    # drop components smaller than a fraction of the frame
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = np.zeros_like(m)
    min_area = min_area_frac * m.size
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= min_area:
            out[lab == i] = 255
    return out


def touches_border(mask, comp_label, lab):
    """True if a labelled component touches the frame edge (invalid for measurement)."""
    m = (lab == comp_label)
    return m[0, :].any() or m[-1, :].any() or m[:, 0].any() or m[:, -1].any()


# ---------------------------------------------------------------- visualisation

def overlay(img, mask, colour=(0, 255, 0), thickness=2, alpha=0.25):
    """Draw mask boundary + translucent fill on a copy of the image."""
    out = img.copy()
    tint = out.copy()
    tint[mask > 0] = colour
    out = cv2.addWeighted(tint, alpha, out, 1 - alpha, 0)
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8),
                               cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, cnts, -1, colour, thickness)
    return out


def grid(images, titles, cols=3, cell=(420, 320), title_h=28):
    """Assemble a labelled contact grid for figures in the report."""
    rows = int(np.ceil(len(images) / cols))
    W, H = cell
    sheet = np.full((rows * (H + title_h), cols * W, 3), 30, np.uint8)
    for i, (im, t) in enumerate(zip(images, titles)):
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        h, w = im.shape[:2]
        s = min(W / w, H / h)
        im = cv2.resize(im, (int(w * s), int(h * s)))
        r, c = divmod(i, cols)
        y0 = r * (H + title_h) + title_h
        x0 = c * W + (W - im.shape[1]) // 2
        sheet[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
        cv2.putText(sheet, t[:46], (c * W + 6, r * (H + title_h) + 19),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 220, 255), 1, cv2.LINE_AA)
    return sheet


class Timer:
    """Context manager used to record processing time per method."""
    def __enter__(self):
        self.t = time.perf_counter(); return self
    def __exit__(self, *a):
        self.ms = (time.perf_counter() - self.t) * 1000


# ------------------------------------------------- feature representations
#
# Key dataset finding: on the lined-paper frames the coins and the paper have
# almost identical grey levels (coin mean 185.9 vs paper 183.8 - a separation of
# 0.06 sigma). Intensity thresholding therefore CANNOT separate them; Otsu
# instead splits off the dark desk edge. Coins are distinguished not by
# brightness but by SURFACE RELIEF, which shows up as high local gradient /
# local variance. Measured separation on the same frame:
#
#     grey level          0.06 sigma   (useless)
#     LAB b*              0.52 sigma   (helps for the gold rim only)
#     local std, k=15     1.81 sigma
#     gradient magnitude  1.98 sigma   (best)
#
# So the pipeline offers a choice of representation, and the report compares
# them. This is the "analyse the characteristics of the input and select an
# appropriate representation" step.

def local_std(gray, k=15):
    """Local standard deviation - a simple texture/relief measure."""
    x = gray.astype(np.float32)
    m = cv2.blur(x, (k, k))
    m2 = cv2.blur(x * x, (k, k))
    return np.sqrt(np.maximum(m2 - m * m, 0))


def gradient_magnitude(gray, ksize=3, smooth=15):
    """Sobel gradient magnitude, smoothed into a dense 'edge energy' map."""
    x = gray.astype(np.float32)
    gx = cv2.Sobel(x, cv2.CV_32F, 1, 0, ksize)
    gy = cv2.Sobel(x, cv2.CV_32F, 0, 1, ksize)
    mag = cv2.magnitude(gx, gy)
    if smooth:
        mag = cv2.blur(mag, (smooth, smooth))
    return mag


def _norm8(x):
    x = x.astype(np.float32)
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-6:
        return np.zeros(x.shape, np.uint8)
    return ((x - lo) * (255.0 / (hi - lo))).astype(np.uint8)


def feature_map(img, kind='gradient', k=15):
    """Return an 8-bit single-channel representation for segmentation.

    kind: 'intensity' | 'texture' | 'gradient' | 'lab_b'
    """
    g = to_gray(img)
    if kind == 'intensity':
        return g
    if kind == 'texture':
        return _norm8(local_std(g, k))
    if kind == 'gradient':
        return _norm8(gradient_magnitude(g, 3, k))
    if kind == 'lab_b':
        return cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 2]
    raise ValueError(kind)


def flatten_illumination(gray, frac=0.14, mode='both'):
    """Remove slowly-varying illumination with a morphological top-hat.

    A structuring element LARGER than any coin cannot fit inside a coin, so
    opening the image with it estimates the background alone. Subtracting that
    estimate leaves small bright objects (top-hat); the dual (black-hat) leaves
    small dark objects.

    This is the direct remedy for the failure global thresholding shows on the
    shadowed frames, where Otsu splits the lighting gradient rather than the
    object. Returns (tophat, blackhat) when mode='both'.
    """
    h, w = gray.shape
    # The background is smooth by construction, so the expensive large-kernel
    # opening/closing is computed on a quarter-scale copy and the resulting
    # background estimate is resized back. Visually identical, ~16x faster.
    scale = 0.25 if min(h, w) > 400 else 1.0
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \
        if scale != 1.0 else gray
    k = int(frac * min(small.shape))
    k = max(15, k | 1)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg_open = cv2.morphologyEx(small, cv2.MORPH_OPEN, se)
    bg_close = cv2.morphologyEx(small, cv2.MORPH_CLOSE, se)
    if scale != 1.0:
        bg_open = cv2.resize(bg_open, (w, h), interpolation=cv2.INTER_LINEAR)
        bg_close = cv2.resize(bg_close, (w, h), interpolation=cv2.INTER_LINEAR)
    top = cv2.subtract(gray, bg_open)
    black = cv2.subtract(bg_close, gray)
    if mode == 'tophat':
        return top
    if mode == 'blackhat':
        return black
    return top, black
