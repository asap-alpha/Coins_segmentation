"""End-to-end pipeline: image -> preparation -> segmentation -> boundary ->
objects -> measurements.

The polarity problem
--------------------
A coin may be darker than its background (coin on white paper) or brighter
(coin on a dark desk). A fixed rule fails on half the dataset. Instead both
polarities are segmented and the one whose candidates are most COIN-LIKE is
kept, scored by circularity x solidity over plausible-area components. This
uses prior shape knowledge rather than a brightness assumption, and is stated
as such in the report.
"""
import cv2
import numpy as np

import common
import measure as M
import segmentation as S
import separate as SEP


def shape_score(mask, min_area_frac=0.0008, max_area_frac=0.25, good=0.55):
    """Total coin-like evidence in a mask.

    Each plausible-area component contributes circularity x solidity, and only
    components above `good` count. Summing rather than taking the maximum is
    essential for the multi-coin frames: a representation that isolates five
    clean coins must outscore one that finds a single clean coin and misses the
    rest.
    """
    m = (mask > 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    best = 0.0
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if not (min_area_frac * m.size <= a <= max_area_frac * m.size):
            continue
        comp = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        p = cv2.arcLength(c, True)
        if p <= 0:
            continue
        circ = 4 * np.pi * a / (p * p)
        hull = cv2.contourArea(cv2.convexHull(c))
        sol = a / hull if hull > 0 else 0
        v = float(circ * sol)
        if v >= good:
            best += v
        else:
            best = max(best, v * 0.5)   # weak evidence, so it can still rank
    return best


def _clean(mask, open_k, close_k):
    return common.clean_mask(mask, open_k=open_k, close_k=close_k)


SEARCH_WIDTH = 420          # representation search runs on a downscaled copy
TOP_N = 6                   # shortlist re-scored at full resolution
PER_FAMILY = 2              # at most this many variants from each cue family                   # shortlist re-scored at full resolution          # representation search runs on a downscaled copy


def variant_family(name):
    """Group representations by the physical cue they exploit."""
    if name.startswith(('lab_a', 'lab_b', 'hsv_s')):
        return 'chroma'
    if name in ('texture', 'gradient'):
        return 'relief'
    return 'intensity'


def build_variants(img, f, ksize=5, flatten=True):
    """All candidate single-channel representations of one image.

    Which one works depends entirely on the scene: intensity for a dark coin on
    white paper, a top-hat for a coin under a shading gradient, chroma for a
    gold coin on a blue surface, texture where object and background share the
    same brightness. The pipeline searches them rather than assuming one.
    """
    variants = [('raw', f)]
    if not flatten:
        return variants
    for frac in (0.12, 0.22, 0.35):
        top, black = common.flatten_illumination(f, frac=frac)
        variants += [(f'tophat{frac}', top), (f'blackhat{frac}', black)]
    variants.append(('clahe', cv2.createCLAHE(2.5, (8, 8)).apply(f)))

    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    for cname, ch in (('lab_a', lab[:, :, 1]), ('lab_b', lab[:, :, 2]),
                      ('hsv_s', hsv[:, :, 1])):
        ch = cv2.GaussianBlur(ch, (ksize, ksize), 0)
        t, b = common.flatten_illumination(ch, frac=0.22)
        variants += [(cname, ch), (cname + '_top', t), (cname + '_black', b)]

    variants.append(('texture', common.feature_map(img, 'texture')))
    variants.append(('gradient', common.feature_map(img, 'gradient')))
    return variants


def build_one(img, f, name, ksize=5):
    """Rebuild a single named representation at full resolution.

    Only the winner of the coarse search is recomputed, because the large
    structuring elements used by the top-hat variants are expensive.
    """
    if name == 'raw':
        return f
    if name.startswith('tophat') or name.startswith('blackhat'):
        frac = float(name.replace('tophat', '').replace('blackhat', ''))
        top, black = common.flatten_illumination(f, frac=frac)
        return top if name.startswith('tophat') else black
    if name == 'clahe':
        return cv2.createCLAHE(2.5, (8, 8)).apply(f)
    if name == 'texture':
        return common.feature_map(img, 'texture')
    if name == 'gradient':
        return common.feature_map(img, 'gradient')
    base = name.split('_')[0] + '_' + name.split('_')[1]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    ch = {'lab_a': lab[:, :, 1], 'lab_b': lab[:, :, 2], 'hsv_s': hsv[:, :, 1]}[base]
    ch = cv2.GaussianBlur(ch, (ksize, ksize), 0)
    if name.endswith('_top'):
        return common.flatten_illumination(ch, frac=0.22)[0]
    if name.endswith('_black'):
        return common.flatten_illumination(ch, frac=0.22)[1]
    return ch


def _candidates(f, method, img, thr_value=None, block=51, C=5,
                seed_strategy='distance', tolerance=18, use_running_mean=True,
                K=2, use_colour=True):
    """Binary candidate masks from one method on one representation."""
    if method == 'threshold_global':
        if thr_value is None:
            t, raw = cv2.threshold(f, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            t, raw = cv2.threshold(f, thr_value, 255, cv2.THRESH_BINARY)
        return [('dark', cv2.bitwise_not(raw)), ('bright', raw)], {'threshold': float(t)}

    if method == 'threshold_adaptive':
        b = block if block % 2 else block + 1
        raw = cv2.adaptiveThreshold(f, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, b, C)
        return [('dark', cv2.bitwise_not(raw)), ('bright', raw)], {'block': b, 'C': C}

    if method == 'region_growing':
        seeds = S.auto_seeds(f, strategy=seed_strategy)
        rg = S.region_growing(f, seeds, tolerance=tolerance,
                              use_running_mean=use_running_mean)
        return ([('grown', rg), ('complement', cv2.bitwise_not(rg))],
                {'n_seeds': len(seeds), 'tolerance': tolerance,
                 'seed_strategy': seed_strategy})

    if method == 'kmeans':
        src = cv2.cvtColor(f, cv2.COLOR_GRAY2BGR)
        X = (cv2.cvtColor(src, cv2.COLOR_BGR2LAB).reshape(-1, 3)
             if use_colour else f.reshape(-1, 1)).astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
        cv2.setRNGSeed(common.RNG_SEED)
        _, labels, _ = cv2.kmeans(X, K, None, crit, 5, cv2.KMEANS_PP_CENTERS)
        labels = labels.reshape(f.shape[:2])
        return ([(f'cluster{k}', ((labels == k).astype(np.uint8)) * 255) for k in range(K)],
                {'K': K})

    raise ValueError(method)


def good_components(mask, min_area_frac=0.0008, max_area_frac=0.25, good=0.55):
    """Keep only the components of a mask that are themselves coin-like."""
    m = (mask > 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    out = np.zeros(m.shape, np.uint8)
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if not (min_area_frac * m.size <= a <= max_area_frac * m.size):
            continue
        comp = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        p = cv2.arcLength(c, True)
        hull = cv2.contourArea(cv2.convexHull(c))
        if p <= 0 or hull <= 0:
            continue
        circ = 4 * np.pi * a / (p * p)
        if circ * (a / hull) >= good:
            out[lab == i] = 255
    return out


def fuse_masks(masks, min_area_frac=0.0008, good=0.55):
    """Union of the coin-like components of several candidate masks.

    Necessary because no single representation separates every coin from the
    paper: the bimetallic coins are found by chroma (LAB a*/b*), while the
    silver coins are chromatically identical to white paper and are only found
    by surface relief (texture/gradient). Fusing the coin-like components of the
    best-scoring representations recovers both, without importing their junk -
    a component only joins the union if it is circular and solid on its own.
    """
    acc = None
    for m in masks:
        g = good_components(m, min_area_frac=min_area_frac, good=good)
        acc = g if acc is None else cv2.bitwise_or(acc, g)
    return acc if acc is not None else np.zeros_like(masks[0])


def _prep(img, feature, filt, ksize):
    f = common.feature_map(img, feature)
    return common.preprocess(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR), filt, ksize)


def segment(img, method='threshold_global', feature='intensity',
            filt='gaussian', ksize=5, open_k=5, close_k=15, flatten=True,
            representation=None, polarity=None, fuse=True, **kw):
    """Segment, choosing representation and polarity by shape evidence.

    Coarse-to-fine: the search runs on a downscaled copy (fast), then the
    winning configuration is re-applied at full working resolution. Passing
    `representation`/`polarity` skips the search, which is what the parameter
    -sweep experiments use so that only the swept parameter varies.
    """
    if representation is None or polarity is None:
        h, w = img.shape[:2]
        s = SEARCH_WIDTH / w
        small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        fs = _prep(small, feature, filt, ksize)
        ok = max(3, int(open_k * s) | 1), max(3, int(close_k * s) | 1)
        scored = []
        for vname, fv in build_variants(small, fs, ksize, flatten):
            cands, _ = _candidates(fv, method, small, **kw)
            for pname, raw in cands:
                c = common.clean_mask(raw, open_k=ok[0], close_k=ok[1])
                scored.append((shape_score(c), vname, pname))
        scored.sort(key=lambda x: -x[0])
        # Force family diversity. The families respond to different physical
        # cues, and a coin invisible to one may be obvious to another: on white
        # paper the bimetallic coins show up in chroma and the silver coins only
        # in relief. Taking the global top-N alone fills the shortlist with one
        # family and the fusion step then has nothing to add.
        shortlist, seen = [], {}
        for entry in scored:
            fam = variant_family(entry[1])
            if seen.get(fam, 0) < PER_FAMILY:
                seen[fam] = seen.get(fam, 0) + 1
                shortlist.append(entry)
        shortlist = shortlist[:TOP_N]
    else:
        shortlist = [(0.0, representation, polarity)]

    # re-score the shortlist at full working resolution: fine detail (scratches,
    # weave, grain) that disappears in the downscaled copy can change the ranking
    f = _prep(img, feature, filt, ksize)
    best = None
    full_masks = []
    for _, vname, pname in shortlist:
        fv = build_one(img, f, vname, ksize)
        cands, cinfo = _candidates(fv, method, img, **kw)
        raw = dict(cands).get(pname)
        if raw is None:
            continue
        m = common.clean_mask(raw, open_k=open_k, close_k=close_k)
        sc = shape_score(m)
        full_masks.append((vname + ':' + pname, m))
        if best is None or sc > best[0]:
            best = (sc, vname, pname, m, cinfo)

    sc, vname, pname, mask, info = best
    info = dict(info)
    info.update(representation=vname, polarity=pname, shape_score=round(sc, 3))

    if fuse and len(full_masks) > 1:
        fused = fuse_masks([m for _, m in full_masks])
        if shape_score(fused) > sc:
            info['representation'] = 'fused(' + '+'.join(
                n for n, _ in full_masks[:3]) + ')'
            info['shape_score'] = round(shape_score(fused), 3)
            return fused, info
    return mask, info


def run(img, method='threshold_global', feature='intensity', split=True,
        rel_thresh=0.5, min_circularity=0.6, min_solidity=0.85,
        calibrate=True, **kw):
    """Full pipeline. Returns dict with mask, objects, timings and info."""
    with common.Timer() as t_seg:
        mask, info = segment(img, method=method, feature=feature, **kw)

    with common.Timer() as t_split:
        if split:
            labels = SEP.distance_watershed(mask, rel_thresh=rel_thresh)
            work = SEP.labels_to_mask(labels)
        else:
            work = mask

    objs, rejected = M.extract_objects(work, min_circularity=min_circularity,
                                       min_solidity=min_solidity)
    mm_per_px = M.calibrate_mm_per_px(objs, img) if calibrate else None
    M.apply_calibration(objs, mm_per_px)

    return dict(mask=mask, work_mask=work, objects=objs, rejected=rejected,
                info=info, mm_per_px=mm_per_px,
                ms_segment=t_seg.ms, ms_split=t_split.ms,
                count=len(objs))


def coarse_object_mask(img, method='threshold_global', good=0.25, **kw):
    """A permissive appearance mask: where might objects be at all?

    Deliberately looser than the final mask - merged blobs and slightly
    non-circular regions are kept, because the Hough stage supplies the shape
    reasoning and the instance separation. Used only by `run_hybrid`.
    """
    h, w = img.shape[:2]
    s = SEARCH_WIDTH / w
    small = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    fs = _prep(small, 'intensity', 'gaussian', 5)
    acc = None
    seen = {}
    scored = []
    for vname, fv in build_variants(small, fs, 5, True):
        cands, _ = _candidates(fv, method, small, **kw)
        for pname, raw in cands:
            c = common.clean_mask(raw, open_k=3, close_k=7)
            scored.append((shape_score(c, good=good), vname, pname))
    scored.sort(key=lambda x: -x[0])
    picks = []
    for sc, vname, pname in scored:
        fam = variant_family(vname)
        if seen.get(fam, 0) < 2:
            seen[fam] = seen.get(fam, 0) + 1
            picks.append((vname, pname))
    f = _prep(img, 'intensity', 'gaussian', 5)
    for vname, pname in picks[:6]:
        fv = build_one(img, f, vname, 5)
        cands, _ = _candidates(fv, method, img, **kw)
        raw = dict(cands).get(pname)
        if raw is None:
            continue
        m = common.clean_mask(raw, open_k=5, close_k=15)
        g = good_components(m, good=good)
        acc = g if acc is None else cv2.bitwise_or(acc, g)
    return acc if acc is not None else np.zeros(img.shape[:2], np.uint8)


def run_hybrid(img, method='threshold_global', min_overlap=0.35,
               min_circularity=0.55, **hough_kw):
    """Region evidence + Hough circles.

    Neither half is sufficient alone on this dataset:
      * region-based segmentation is reliable on the high-contrast stills but
        cannot see silver coins on white paper, and merges touching coins;
      * the Hough transform finds and separates those coins from rim edges
        alone, but hallucinates circles in strong background texture (267
        spurious circles on the woven-fabric frame).
    Requiring agreement - a circle is kept only where the appearance mask also
    says "object" - removes the spurious circles while retaining the coins
    region methods miss, because the loose mask does respond to coin rims.
    """
    import hough as H
    region = coarse_object_mask(img, method=method)
    circles = H.nms_circles(H.detect_circles(img, **hough_kw))
    kept = H.refine_with_mask(circles, region, min_overlap=min_overlap)
    mask = H.circles_to_mask(img.shape, kept)
    objs = M.objects_from_circles(img.shape, kept)
    rejected = []
    mm, cal_method, rms, assign = M.calibrate(objs, img)
    M.apply_calibration(objs, mm)
    for o, name, pred in assign:
        o['denomination'] = name
    return dict(mask=mask, region_mask=region, circles=circles, kept=kept,
                objects=objs, rejected=rejected, count=len(objs), mm_per_px=mm,
                calibration=cal_method, calibration_rms=rms,
                info={'n_circles_raw': len(circles), 'n_circles_kept': len(kept),
                      'calibration': cal_method,
                      'calibration_rms_pct': None if rms is None else round(100 * rms, 2)})
