"""Figures for the report. Each function writes one image into results/figures/."""
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import annotate as A
import common
import hough as H
import measure as M
import pipeline as P
import segmentation as S
import separate as SEP

FIG = os.path.join(common.RESULTS, 'figures')


def _save(name, img):
    os.makedirs(FIG, exist_ok=True)
    p = os.path.join(FIG, name)
    cv2.imwrite(p, img, [cv2.IMWRITE_JPEG_QUALITY, 93])
    print('  ', p)
    return p


def _pick(fn):
    import glob
    return glob.glob(os.path.join(common.CAPTURED, '*', fn))[0]


def f1_dataset():
    """One representative image per surface / condition."""
    rows = common.load_manifest()
    seen, ims, ts = set(), [], []
    for r in rows:
        key = (r['group'], r['surface'])
        if key in seen:
            continue
        seen.add(key)
        ims.append(common.load(_pick(r['filename']), 380))
        ts.append(f"{r['group'].split('_')[0]} / {r['surface']}")
    return _save('F1_dataset.jpg', common.grid(ims, ts, cols=4, cell=(360, 270)))


def f2_separation():
    """Why intensity thresholding cannot work on the lined-paper frames."""
    img = common.load(_pick('V_five_separated_f0599.jpg'))
    g = common.to_gray(img)
    gtc = A.load_gt().get('V_five_separated_f0599.jpg', [])
    coin = np.zeros(g.shape, bool)
    for (x, y, r) in gtc:
        cv2.circle(coin.view(np.uint8), (int(x), int(y)), int(r), 1, -1)
    coin = coin.view(np.uint8).astype(bool)
    bg = ~coin

    feats = {'grey level': g.astype(np.float32),
             'LAB b*': cv2.cvtColor(img, cv2.COLOR_BGR2LAB)[:, :, 2].astype(np.float32),
             'local std (k=15)': common.local_std(g, 15),
             'gradient magnitude': common.gradient_magnitude(g, 3, 15)}

    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    for ax, (name, F) in zip(axes, feats.items()):
        c, b = F[coin], F[bg]
        sep = abs(c.mean() - b.mean()) / (F.std() + 1e-6)
        lo, hi = float(F.min()), float(np.percentile(F, 99.5))
        bins = np.linspace(lo, hi, 60)
        ax.hist(b.ravel(), bins=bins, alpha=.6, density=True, label='paper', color='#7aa6c2')
        ax.hist(c.ravel(), bins=bins, alpha=.6, density=True, label='coins', color='#d98c5f')
        ax.set_title(f'{name}\nseparation = {sep:.2f}$\\sigma$', fontsize=10)
        ax.set_yticks([]); ax.legend(fontsize=8)
    fig.suptitle('Coin vs background separability, V_five_separated_f0599 '
                 '(silver coins on white lined paper)', fontsize=11)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    p = os.path.join(FIG, 'F2_separability.png')
    fig.savefig(p, dpi=140); plt.close(fig); print('  ', p)
    return p


def f3_methods():
    """The three mandated methods on the same high-contrast still."""
    img = common.load(_pick('B_white_leather_8689.jpeg'))
    ims, ts = [img], ['original']
    for m, label in [('threshold_global', 'thresholding (Otsu)'),
                     ('region_growing', 'region growing'),
                     ('kmeans', 'K-means (K=2)')]:
        out = P.run(img, method=m, split=True)
        ims.append(M.annotate(img, out['objects']))
        ts.append(f"{label}  n={out['count']}")
    return _save('F3_three_methods.jpg', common.grid(ims, ts, cols=2, cell=(520, 400)))


def f4_illumination():
    """Global thresholding under a shadow gradient, and the top-hat remedy."""
    img = common.load(_pick('I_cream_surface_8707.jpeg'))
    g = common.preprocess(img)
    naive, t = S.threshold_global(g)
    naive = common.clean_mask(naive)
    top, black = common.flatten_illumination(g, frac=0.22)
    fixed, _ = S.threshold_global(black)
    fixed = common.clean_mask(fixed)
    o1, _ = M.extract_objects(naive)
    o2, _ = M.extract_objects(fixed)
    ims = [img, cv2.cvtColor(black, cv2.COLOR_GRAY2BGR),
           common.overlay(img, naive, (0, 200, 255)),
           common.overlay(img, fixed, (0, 255, 80))]
    ts = ['original (shadow across frame)', 'after black-hat flattening',
          f'Otsu on raw intensity: {len(o1)} object(s)',
          f'Otsu after flattening: {len(o2)} object(s)']
    return _save('F4_illumination.jpg', common.grid(ims, ts, cols=2, cell=(520, 400)))


def f5_touching():
    """Touching coins: merged blob, watershed split, Hough split."""
    ims, ts = [], []
    for fn in ['V_touch3_b_f0468.jpg', 'V_overlap2_a_f0624.jpg']:
        img = common.load(_pick(fn))
        base = P.run(img, method='threshold_global', split=False)
        ws = P.run(img, method='threshold_global', split=True)
        hy = P.run_hybrid(img)
        ims += [img, common.overlay(img, base['mask'], (0, 200, 255)),
                M.annotate(img, ws['objects']), M.annotate(img, hy['objects'])]
        ts += [fn[:24], f"region mask: {base['count']} object(s)",
               f"+ watershed: {ws['count']}", f"+ Hough: {hy['count']}"]
    return _save('F5_touching.jpg', common.grid(ims, ts, cols=4, cell=(400, 300)))


def f6_measurements():
    """Final annotated output with millimetre measurements."""
    ims, ts = [], []
    for fn in ['V_five_separated_f0599.jpg', 'V_five_row_sizes_f0725.jpg',
               'V_touch3_b_f0468.jpg', 'B_white_leather_8689.jpeg']:
        img = common.load(_pick(fn))
        out = P.run_hybrid(img)
        ims.append(M.annotate(img, out['objects']))
        mm = out['mm_per_px']
        ts.append(f"{fn[:24]}  n={out['count']}" + (f"  {mm:.4f} mm/px" if mm else ''))
    return _save('F6_measurements.jpg', common.grid(ims, ts, cols=2, cell=(560, 400)))


def f7_stages():
    """Every intermediate stage of the pipeline on a single image.

    Required deliverable: "visualisation of intermediate and final results".
    """
    img = common.load(_pick('V_five_separated_f0599.jpg'))
    g = common.to_gray(img)
    blur = common.preprocess(img, 'gaussian', 5)
    feat = common.feature_map(img, 'gradient')
    mask, info = P.segment(img, method='threshold_global')
    clean = common.clean_mask(mask, open_k=5, close_k=15)
    region = P.coarse_object_mask(img)
    circles = H.nms_circles(H.detect_circles(img))
    kept = H.refine_with_mask(circles, region, min_overlap=0.35)
    objs = M.objects_from_circles(img.shape, kept)
    mm = M.calibrate_mm_per_px(objs, img)
    M.apply_calibration(objs, mm)

    ring = img.copy()
    for (x, y, r) in circles:
        cv2.circle(ring, (int(x), int(y)), int(r), (0, 180, 255), 2)

    ims = [img,
           cv2.cvtColor(g, cv2.COLOR_GRAY2BGR),
           cv2.cvtColor(blur, cv2.COLOR_GRAY2BGR),
           cv2.cvtColor(feat, cv2.COLOR_GRAY2BGR),
           cv2.cvtColor(clean, cv2.COLOR_GRAY2BGR),
           common.overlay(img, region, (255, 200, 0)),
           ring,
           M.annotate(img, objs)]
    ts = ['1. input',
          '2. greyscale',
          '3. Gaussian filtering',
          '4. representation (gradient)',
          '5. segmented + morphology',
          '6. appearance mask',
          f'7. Hough circles ({len(circles)} raw)',
          f'8. final: {len(objs)} objects, mm']
    return _save('F7_pipeline_stages.jpg', common.grid(ims, ts, cols=4, cell=(400, 300)))


ALL = dict(F1=f1_dataset, F2=f2_separation, F3=f3_methods, F4=f4_illumination,
           F5=f5_touching, F6=f6_measurements, F7=f7_stages)

if __name__ == '__main__':
    import sys
    for k in (sys.argv[1:] or list(ALL)):
        print(k); ALL[k]()
