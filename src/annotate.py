"""Ground-truth mask creation.

Coins are circles, so a ground-truth mask is fully specified by a list of
(x, y, r) per image. Two modes:

  propose  - generate candidate circles for a human to check and correct
  manual   - click the centre then the rim of each coin (matplotlib window)

Whatever the mode, the stored JSON is the ground truth and every mask is
rendered from it. Proposals must be visually verified before use; the review
sheet written by `propose` exists for exactly that purpose, and the report
states that ground truth was produced by assisted annotation with human
verification.
"""
import json
import os
import sys

import cv2
import numpy as np

import common
import hough as H
import pipeline as P

GT_JSON = os.path.join(common.GT, 'circles.json')


def load_gt():
    if os.path.exists(GT_JSON):
        with open(GT_JSON) as f:
            return json.load(f)
    return {}


def save_gt(gt):
    os.makedirs(common.GT, exist_ok=True)
    with open(GT_JSON, 'w') as f:
        json.dump(gt, f, indent=1)


def gt_mask(shape, circles):
    """Render a ground-truth binary mask from stored circles."""
    return H.circles_to_mask(shape, [tuple(c) for c in circles])


def gt_labels(shape, circles):
    return H.circles_to_labels(shape, [tuple(c) for c in circles])


def propose(rows, out_sheet=None):
    """Propose circles for each row; returns {filename: [[x,y,r],...]}."""
    gt = load_gt()
    review, titles = [], []
    for r in rows:
        img = common.load(common.image_path(r))
        circles = H.nms_circles(H.detect_circles(img))
        region = P.coarse_object_mask(img)
        kept = H.refine_with_mask(circles, region, min_overlap=0.3)
        exp = int(r['expected_count'])
        # if agreement with the appearance mask loses coins the manifest says
        # are present, fall back to the unfiltered circles: for proposals recall
        # matters more than precision, since a human checks the result anyway
        if len(kept) < exp:
            kept = circles
        kept = sorted(kept, key=lambda c: -c[2])[:exp] if kept else []
        gt[r['filename']] = [[round(v, 1) for v in c] for c in kept]

        vis = img.copy()
        for (x, y, rr) in kept:
            cv2.circle(vis, (int(x), int(y)), int(rr), (0, 255, 0), 2)
            cv2.drawMarker(vis, (int(x), int(y)), (0, 0, 255), cv2.MARKER_CROSS, 10, 2)
        review.append(vis)
        titles.append(f"{r['filename'][:30]} n={len(kept)}/{exp}")
    save_gt(gt)
    if out_sheet:
        cv2.imwrite(out_sheet, common.grid(review, titles, cols=3, cell=(460, 340)),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
    return gt


def manual(filename):
    """Click centre then rim for each coin; press Enter to finish."""
    import matplotlib
    matplotlib.use('MacOSX')
    import matplotlib.pyplot as plt
    row = next(r for r in common.load_manifest() if r['filename'] == filename)
    img = common.load(common.image_path(row))
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title(f'{filename}\nclick CENTRE then RIM of each coin; Enter when done')
    pts = plt.ginput(n=-1, timeout=0)
    plt.close(fig)
    circles = []
    for i in range(0, len(pts) - 1, 2):
        (cx, cy), (rx, ry) = pts[i], pts[i + 1]
        circles.append([round(cx, 1), round(cy, 1),
                        round(float(np.hypot(rx - cx, ry - cy)), 1)])
    gt = load_gt()
    gt[filename] = circles
    save_gt(gt)
    print(f'{filename}: {len(circles)} coin(s) recorded')
    return circles


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == 'manual':
        manual(sys.argv[2])
    else:
        rows = common.load_manifest()
        sel = [r for r in rows if r['filename'] in GT_SUBSET] if 'GT_SUBSET' in globals() else rows
        propose(sel, os.path.join(common.RESULTS, 'gt_proposals.jpg'))
