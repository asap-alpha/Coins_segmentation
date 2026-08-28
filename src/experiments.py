"""All experiments required by the question, writing CSV tables + figures.

  E1  three-method comparison  (accuracy, time, noise, illumination)
  E2  thresholding parameter sweep
  E3  region-growing seed strategy and tolerance
  E4  K-means choice of K
  E5  preprocessing filter comparison
  E6  counting: with and without touching-object separation
  E7  measurement validation against published coin diameters
"""
import csv
import os
import time

import cv2
import numpy as np

import annotate as A
import common
import evaluate as E
import measure as M
import pipeline as P
import segmentation as S

RES = common.RESULTS
METHODS = ['threshold_global', 'threshold_adaptive', 'region_growing', 'kmeans']

# Experiments run at a reduced working width. Region growing is an explicit
# Python breadth-first search, so its cost grows with pixel count; 700px keeps
# the full sweep tractable while leaving every coin over 60px across. The
# timing column is therefore comparable BETWEEN methods, which is what the
# comparison needs, rather than an absolute figure for full-resolution images.
common.WORK_WIDTH = 700


def _write(name, rows):
    if not rows:
        return
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, name)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print('  wrote', path)
    return path


def _eval_one(img, gt_circles, method, **kw):
    gtm = A.gt_mask(img.shape, gt_circles)
    t0 = time.perf_counter()
    out = P.run(img, method=method, **kw)
    ms = (time.perf_counter() - t0) * 1000
    pred = E.objects_to_mask(img.shape, out['objects'])
    m = E.pixel_metrics(pred, gtm)
    m.update(ms=ms, count=out['count'], n_gt=len(gt_circles),
             representation=out['info'].get('representation'))
    return m


def gt_rows():
    gt = A.load_gt()
    rows = [r for r in common.load_manifest() if r['filename'] in gt]
    return rows, gt


# ------------------------------------------------------------------ E1

def e1_three_methods():
    """Accuracy, speed, noise sensitivity and illumination sensitivity."""
    rows, gt = gt_rows()
    out = []
    for method in METHODS:
        clean, noisy, times = [], [], []
        for r in rows:
            img = common.load(common.image_path(r))
            c = gt[r['filename']]
            m = _eval_one(img, c, method)
            clean.append(m)
            times.append(m['ms'])

            g = common.to_gray(img)
            nz = common.add_gaussian_noise(g, 20)
            nimg = cv2.cvtColor(nz, cv2.COLOR_GRAY2BGR)
            noisy.append(_eval_one(nimg, c, method))

        s = E.summarise(clean, ['iou', 'precision', 'recall', 'f1'])
        sn = E.summarise(noisy, ['iou', 'f1'])
        illum = [m for m, r in zip(clean, rows) if r['group'] == 'I_illumination']
        si = E.summarise(illum, ['iou']) if illum else {'iou': float('nan')}
        out.append(dict(method=method,
                        iou=round(s['iou'], 3), precision=round(s['precision'], 3),
                        recall=round(s['recall'], 3), f1=round(s['f1'], 3),
                        ms_mean=round(float(np.mean(times)), 1),
                        iou_noisy_sigma20=round(sn['iou'], 3),
                        iou_drop_noise=round(s['iou'] - sn['iou'], 3),
                        iou_illumination_subset=round(si['iou'], 3)))
    return _write('E1_three_methods.csv', out), out


# ------------------------------------------------------------------ E2

def e2_threshold_sweep():
    rows, gt = gt_rows()
    out = []
    for val in [None, 60, 80, 100, 120, 140, 160, 180, 200]:
        ms = []
        for r in rows:
            img = common.load(common.image_path(r))
            ms.append(_eval_one(img, gt[r['filename']], 'threshold_global',
                                thr_value=val))
        s = E.summarise(ms, ['iou', 'f1'])
        out.append(dict(threshold='Otsu (auto)' if val is None else val,
                        iou=round(s['iou'], 3), f1=round(s['f1'], 3),
                        mean_count=round(float(np.mean([m['count'] for m in ms])), 2)))
    for block in [21, 51, 101, 151]:
        for C in [2, 5, 10]:
            ms = [_eval_one(common.load(common.image_path(r)), gt[r['filename']],
                            'threshold_adaptive', block=block, C=C) for r in rows]
            s = E.summarise(ms, ['iou', 'f1'])
            out.append(dict(threshold=f'adaptive b={block} C={C}',
                            iou=round(s['iou'], 3), f1=round(s['f1'], 3),
                            mean_count=round(float(np.mean([m['count'] for m in ms])), 2)))
    return _write('E2_threshold_sweep.csv', out), out


# ------------------------------------------------------------------ E3

def e3_region_growing():
    # Region growing is an explicit Python BFS and costs ~4s per image here, so
    # the full 24-configuration sweep runs on a 6-image subset spanning the
    # high-contrast stills and the low-contrast paper frames.
    rows, gt = gt_rows()
    rows = rows[::2]
    out = []
    for strategy in ['distance', 'centre', 'grid']:
        for tol in [8, 15, 25, 40]:
            for rm in [True, False]:
                ms = [_eval_one(common.load(common.image_path(r)), gt[r['filename']],
                                'region_growing', seed_strategy=strategy,
                                tolerance=tol, use_running_mean=rm) for r in rows]
                s = E.summarise(ms, ['iou', 'f1'])
                out.append(dict(seed_strategy=strategy, tolerance=tol,
                                criterion='running mean' if rm else 'seed value',
                                iou=round(s['iou'], 3), f1=round(s['f1'], 3),
                                ms=round(float(np.mean([m['ms'] for m in ms])), 1)))
    return _write('E3_region_growing.csv', out), out


# ------------------------------------------------------------------ E4

def e4_kmeans_K():
    rows, gt = gt_rows()
    out = []
    for K in [2, 3, 4, 5, 6, 8]:
        ms = [_eval_one(common.load(common.image_path(r)), gt[r['filename']],
                        'kmeans', K=K) for r in rows]
        s = E.summarise(ms, ['iou', 'f1'])
        out.append(dict(K=K, iou=round(s['iou'], 3), f1=round(s['f1'], 3),
                        ms=round(float(np.mean([m['ms'] for m in ms])), 1),
                        mean_count=round(float(np.mean([m['count'] for m in ms])), 2)))
    return _write('E4_kmeans_K.csv', out), out


# ------------------------------------------------------------------ E5

def e5_filters():
    rows, gt = gt_rows()
    out = []
    for filt in ['none', 'gaussian', 'median', 'bilateral']:
        for sigma in [0, 10, 25]:
            ms = []
            for r in rows:
                img = common.load(common.image_path(r))
                if sigma:
                    g = common.add_gaussian_noise(common.to_gray(img), sigma)
                    img = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
                ms.append(_eval_one(img, gt[r['filename']], 'threshold_global',
                                    filt=filt))
            s = E.summarise(ms, ['iou', 'f1'])
            out.append(dict(filter=filt, noise_sigma=sigma,
                            iou=round(s['iou'], 3), f1=round(s['f1'], 3),
                            ms=round(float(np.mean([m['ms'] for m in ms])), 1)))
    return _write('E5_filters.csv', out), out


# ------------------------------------------------------------------ E6

def e6_counting():
    """Counting accuracy, and the effect of the touching-object remedies."""
    rows = common.load_manifest()
    out = []
    configs = [('region-based, no split', dict(split=False)),
               ('region-based + watershed', dict(split=True))]
    for name, kw in configs:
        exact = tp = fp = fn = 0
        for r in rows:
            img = common.load(common.image_path(r))
            res = P.run(img, method='threshold_global', **kw)
            e = int(r['expected_count'])
            exact += res['count'] == e
            tp += min(res['count'], e)
            fp += max(0, res['count'] - e)
            fn += max(0, e - res['count'])
        out.append(dict(config=name, exact=f'{exact}/{len(rows)}',
                        exact_pct=round(100 * exact / len(rows), 1), **E.detection_prf(tp, fp, fn)))
    exact = tp = fp = fn = 0
    for r in rows:
        img = common.load(common.image_path(r))
        res = P.run_hybrid(img)
        e = int(r['expected_count'])
        exact += res['count'] == e
        tp += min(res['count'], e); fp += max(0, res['count'] - e); fn += max(0, e - res['count'])
    out.append(dict(config='hybrid (region + Hough)', exact=f'{exact}/{len(rows)}',
                    exact_pct=round(100 * exact / len(rows), 1), **E.detection_prf(tp, fp, fn)))

    # restricted to the touching subset, which is what the remedies target
    touch = [r for r in rows if r['touching'] == 'yes']
    for name, fn_run in [('region-based + watershed', lambda i: P.run(i, split=True)),
                         ('hybrid (region + Hough)', P.run_hybrid)]:
        ex = 0
        for r in touch:
            img = common.load(common.image_path(r))
            ex += fn_run(img)['count'] == int(r['expected_count'])
        out.append(dict(config=f'{name} [touching subset]', exact=f'{ex}/{len(touch)}',
                        exact_pct=round(100 * ex / len(touch), 1),
                        precision='', recall='', f1='', tp='', fp='', fn=''))
    return _write('E6_counting.csv', out), out


# ------------------------------------------------------------------ E7

def e7_measurement():
    """Predicted diameters against the published catalogue.

    Only frames with two or more coins are included: with a single coin the
    scale is indeterminate (Section 3.8), so a single-coin "measurement" would
    simply restate the assumed reference and carry no information.
    """
    rows, gt = gt_rows()
    out = []
    for r in rows:
        if int(r['expected_count']) < 2:
            continue
        img = common.load(common.image_path(r))
        res = P.run_hybrid(img)
        if not res['objects'] or not res['mm_per_px']:
            continue
        for o in sorted(res['objects'], key=lambda o: -o['equiv_diameter_px']):
            pred = o['equiv_diameter_px'] * res['mm_per_px']
            name = o.get('denomination')
            cat = common.COIN_DIAMETERS_MM.get(name)
            out.append(dict(image=r['filename'],
                            n_coins=res['count'],
                            fit_rms_pct=res['info']['calibration_rms_pct'],
                            pred_mm=round(pred, 2),
                            assigned_denomination=name or 'unmatched',
                            catalogue_mm=cat if cat else '',
                            abs_err_mm=round(abs(pred - cat), 2) if cat else '',
                            rel_err_pct=round(100 * abs(pred - cat) / cat, 2) if cat else ''))
    return _write('E7_measurement.csv', out), out


ALL = dict(E1=e1_three_methods, E2=e2_threshold_sweep, E3=e3_region_growing,
           E4=e4_kmeans_K, E5=e5_filters, E6=e6_counting, E7=e7_measurement)



# ------------------------------------------------------------------ E8

def e8_object_table():
    """Full per-object analysis: the measurements Task 8 asks for.

    count, area, perimeter, centroid, bounding box and size, for every object
    detected in a set of representative images, reported in both pixels and
    millimetres.
    """
    want = ['V_five_separated_f0599.jpg', 'V_five_row_sizes_f0725.jpg',
            'V_touch3_b_f0468.jpg', 'V_overlap2_a_f0624.jpg',
            'B_white_leather_8689.jpeg', 'G_dark_desk_8717.jpeg']
    rows = [r for r in common.load_manifest() if r['filename'] in want]
    out = []
    for r in rows:
        img = common.load(common.image_path(r))
        res = P.run_hybrid(img)
        mm = res['mm_per_px']
        for i, o in enumerate(sorted(res['objects'], key=lambda o: -o['area_px']), 1):
            x, y, w, h = o['bbox']
            cx, cy = o['centroid']
            out.append(dict(
                image=r['filename'], count_in_image=res['count'], object=i,
                area_px=int(round(o['area_px'])),
                area_mm2=round(o['area_px'] * mm ** 2, 1) if mm else '',
                perimeter_px=int(round(o['perimeter_px'])),
                perimeter_mm=round(o['perimeter_px'] * mm, 1) if mm else '',
                centroid_x=int(round(cx)), centroid_y=int(round(cy)),
                bbox_x=x, bbox_y=y, bbox_w=w, bbox_h=h,
                diameter_px=int(round(o['equiv_diameter_px'])),
                diameter_mm=round(o['equiv_diameter_px'] * mm, 1) if mm else '',
                circularity=round(o['circularity'], 3)))
    return _write('E8_object_measurements.csv', out), out


ALL['E8'] = e8_object_table




# ------------------------------------------------------------------ E9

def e9_kmeans_stability():
    """How reproducible is K-means across random initialisations?

    K-means seeds its centres randomly. Every other experiment pins the RNG so
    results are reproducible, but that hides real variability, which is itself
    a property worth reporting: an unstable method is harder to trust than a
    deterministic one of equal average accuracy.
    """
    rows, gt = gt_rows()
    out = []
    for K in [2, 3, 4, 6]:
        runs = []
        for rep in range(5):
            # the pipeline re-seeds before every kmeans call, reading
            # common.RNG_SEED, so the seed must be changed THERE - calling
            # cv2.setRNGSeed here would simply be overridden and every repeat
            # would return an identical result.
            common.RNG_SEED = 1000 + rep
            ms = [_eval_one(common.load(common.image_path(r)), gt[r['filename']],
                            'kmeans', K=K) for r in rows]
            runs.append(E.summarise(ms, ['iou'])['iou'])
        common.RNG_SEED = 0
        out.append(dict(K=K, runs=5,
                        iou_mean=round(float(np.mean(runs)), 3),
                        iou_std=round(float(np.std(runs)), 3),
                        iou_min=round(float(np.min(runs)), 3),
                        iou_max=round(float(np.max(runs)), 3),
                        spread=round(float(np.max(runs) - np.min(runs)), 3)))
    return _write('E9_kmeans_stability.csv', out), out


ALL['E9'] = e9_kmeans_stability


if __name__ == '__main__':
    import sys
    keys = sys.argv[1:] or list(ALL)
    for k in keys:
        print(f'--- {k}')
        ALL[k]()
