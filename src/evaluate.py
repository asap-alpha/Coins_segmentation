"""Segmentation and counting metrics.

Pixel-level  : IoU, precision, recall, F1 (object vs background)
Object-level : count error, and per-coin matching by centre distance
Measurement  : predicted diameter in mm vs the published catalogue value
"""
import numpy as np


def pixel_metrics(pred, gt):
    """IoU / precision / recall / F1 between two binary masks."""
    p = pred > 0
    g = gt > 0
    tp = float(np.logical_and(p, g).sum())
    fp = float(np.logical_and(p, ~g).sum())
    fn = float(np.logical_and(~p, g).sum())
    union = tp + fp + fn
    iou = tp / union if union else 1.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return dict(iou=iou, precision=prec, recall=rec, f1=f1,
                tp=tp, fp=fp, fn=fn)


def match_objects(objects, gt_circles, tol_frac=0.5):
    """Greedy match of detections to ground-truth coins by centre distance.

    A detection matches a ground-truth coin when its centre lies within
    tol_frac * r of that coin's centre. Returns (matches, n_tp, n_fp, n_fn).
    """
    unused = list(range(len(gt_circles)))
    matches = []
    tp = 0
    for o in sorted(objects, key=lambda o: -o['area_px']):
        cx, cy = o['centroid']
        best, bestd = None, None
        for j in unused:
            gx, gy, gr = gt_circles[j]
            d = float(np.hypot(cx - gx, cy - gy))
            if d <= tol_frac * gr and (bestd is None or d < bestd):
                best, bestd = j, d
        if best is not None:
            unused.remove(best)
            matches.append((o, gt_circles[best], bestd))
            tp += 1
    fp = len(objects) - tp
    fn = len(unused)
    return matches, tp, fp, fn


def detection_prf(tp, fp, fn):
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return dict(precision=prec, recall=rec, f1=f1, tp=tp, fp=fp, fn=fn)


def diameter_errors(matches, mm_per_px):
    """Absolute and relative diameter error per matched coin, in mm."""
    out = []
    if not mm_per_px:
        return out
    for o, (gx, gy, gr), d in matches:
        pred_mm = o['equiv_diameter_px'] * mm_per_px
        true_mm = 2 * gr * mm_per_px
        out.append(dict(pred_mm=pred_mm, gt_mm=true_mm,
                        abs_err_mm=abs(pred_mm - true_mm),
                        rel_err_pct=100 * abs(pred_mm - true_mm) / true_mm))
    return out


def summarise(rows, keys):
    """Mean of each key over a list of metric dicts."""
    out = {}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = float(np.mean(vals)) if vals else float('nan')
    return out


def objects_to_mask(shape, objects):
    """Render the pipeline's accepted objects into a binary mask.

    Evaluation must score what the system actually reports - the filtered
    objects - not the raw segmentation output, which still contains background
    regions the shape filter later removes.
    """
    import cv2
    import numpy as np
    m = np.zeros(shape[:2], np.uint8)
    for o in objects:
        cv2.drawContours(m, [o['contour']], -1, 255, -1)
    return m
