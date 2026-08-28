"""Object extraction, shape filtering and measurement.

Segmentation alone returns every region that differs from the background -
including the desk edge and the ruled lines on the paper. Classical shape
descriptors are used to keep only plausible coin candidates. The same filter is
applied to all three methods so the comparison stays fair.
"""
import cv2
import numpy as np

from common import CEDI_1_DIAMETER_MM, COIN_DIAMETERS_MM as CATALOGUE


def _circularity(area, perim):
    return 0.0 if perim <= 0 else float(4 * np.pi * area / (perim ** 2))


def extract_objects(mask, min_area_frac=0.0008, max_area_frac=0.25,
                    min_circularity=0.65, min_solidity=0.85,
                    max_aspect=1.6, drop_border=True):
    """Turn a binary mask into a list of measured coin candidates.

    Filters (all classical shape descriptors):
      area         - rejects specks and whole-background regions
      circularity  - 4*pi*A/P^2; a perfect circle is 1.0, ruled lines are ~0
      solidity     - area / convex-hull area; rejects ragged leaked regions
      aspect ratio - of the fitted min-area rectangle; rejects elongated strips
      border       - regions touching the frame edge have invalid area/perimeter
    """
    m = (mask > 0).astype(np.uint8)
    n, lab, st, cent = cv2.connectedComponentsWithStats(m, 8)
    H, W = m.shape
    objs, rejected = [], []
    for i in range(1, n):
        area = int(st[i, cv2.CC_STAT_AREA])
        comp = (lab == i).astype(np.uint8)
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        perim = float(cv2.arcLength(c, True))
        circ = _circularity(area, perim)
        hull = cv2.convexHull(c)
        ha = float(cv2.contourArea(hull))
        solidity = area / ha if ha > 0 else 0.0
        (rx, ry), (rw, rh), rang = cv2.minAreaRect(c)
        aspect = max(rw, rh) / max(min(rw, rh), 1e-6)
        x, y, w, h = (st[i, cv2.CC_STAT_LEFT], st[i, cv2.CC_STAT_TOP],
                      st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT])
        border = (x == 0 or y == 0 or x + w >= W or y + h >= H)
        _, radius = cv2.minEnclosingCircle(c)

        rec = dict(label=i, area_px=area, perimeter_px=perim,
                   centroid=(float(cent[i][0]), float(cent[i][1])),
                   bbox=(int(x), int(y), int(w), int(h)),
                   circularity=circ, solidity=float(solidity),
                   aspect=float(aspect),
                   equiv_diameter_px=float(2 * np.sqrt(area / np.pi)),
                   enclosing_radius_px=float(radius),
                   touches_border=bool(border), contour=c)

        ok = (min_area_frac * m.size <= area <= max_area_frac * m.size
              and circ >= min_circularity
              and solidity >= min_solidity
              and aspect <= max_aspect
              and not (drop_border and border))
        (objs if ok else rejected).append(rec)
    objs.sort(key=lambda o: -o['area_px'])
    return objs, rejected


def mean_saturation(img, obj):
    """Mean HSV saturation inside an object - high for the brass-ringed
    bimetallic 1 cedi, low for the neutral-grey pesewa coins."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    m = np.zeros(img.shape[:2], np.uint8)
    cv2.drawContours(m, [obj['contour']], -1, 255, -1)
    return float(hsv[:, :, 1][m > 0].mean()) if (m > 0).any() else 0.0


def calibrate_mm_per_px(objects, img=None,
                        reference_diameter_mm=CEDI_1_DIAMETER_MM,
                        sat_threshold=60.0):
    """Pixels -> millimetres from a coin of known diameter.

    The 1 cedi is bimetallic: its brass ring is strongly saturated while every
    pesewa coin is neutral grey, so it can be identified from appearance rather
    than assumed. Picking "the largest coin" would be wrong here, because the
    50 pesewas (26.4 mm) is fractionally LARGER than the 1 cedi (26.0 mm).

    Falls back to the largest object when no image is supplied or no bimetallic
    coin is present; in that case the reference is 26.0-26.4 mm depending on
    denomination, a systematic uncertainty of about 0.8% which is reported.
    """
    if not objects:
        return None
    ref = None
    if img is not None:
        sats = [(mean_saturation(img, o), o) for o in objects]
        best = max(sats, key=lambda t: t[0])
        if best[0] >= sat_threshold:
            ref = best[1]
    if ref is None:
        ref = max(objects, key=lambda o: o['equiv_diameter_px'])
    return reference_diameter_mm / ref['equiv_diameter_px']


def apply_calibration(objects, mm_per_px):
    """Attach millimetre measurements to each object in place."""
    for o in objects:
        if mm_per_px is None:
            o['area_mm2'] = o['perimeter_mm'] = o['diameter_mm'] = None
        else:
            o['area_mm2'] = o['area_px'] * mm_per_px ** 2
            o['perimeter_mm'] = o['perimeter_px'] * mm_per_px
            o['diameter_mm'] = o['equiv_diameter_px'] * mm_per_px
    return objects


def annotate(img, objects, mm=True, colour=(0, 230, 60)):
    """Draw boundary, bounding box, centroid and measurements on the image."""
    out = img.copy()
    for k, o in enumerate(objects, 1):
        cv2.drawContours(out, [o['contour']], -1, colour, 2)
        x, y, w, h = o['bbox']
        cv2.rectangle(out, (x, y), (x + w, y + h), (255, 180, 0), 1)
        cx, cy = map(int, o['centroid'])
        cv2.drawMarker(out, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 12, 2)
        if mm and o.get('diameter_mm'):
            txt = f"#{k} {o['diameter_mm']:.1f}mm"
        else:
            txt = f"#{k} {o['equiv_diameter_px']:.0f}px"
        cv2.putText(out, txt, (x, max(14, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, txt, (x, max(14, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, f"count = {len(objects)}", (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, f"count = {len(objects)}", (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (60, 255, 60), 2, cv2.LINE_AA)
    return out


def objects_from_circles(shape, circles):
    """Build measurement records directly from Hough circle parameters.

    Rasterising overlapping circles into one label image clips the coin behind
    into a crescent, which then fails the circularity test even though the coin
    itself is a perfect disc. Measuring from (x, y, r) instead reports each
    coin's true geometry and handles partial occlusion correctly.
    """
    H, W = shape[:2]
    objs = []
    for (x, y, r) in sorted(circles, key=lambda c: -c[2]):
        area = float(np.pi * r * r)
        perim = float(2 * np.pi * r)
        cont = cv2.ellipse2Poly((int(round(x)), int(round(y))),
                                (int(round(r)), int(round(r))), 0, 0, 360, 5)
        cont = cont.reshape(-1, 1, 2).astype(np.int32)
        bx, by = int(round(x - r)), int(round(y - r))
        objs.append(dict(
            label=len(objs) + 1, area_px=area, perimeter_px=perim,
            centroid=(float(x), float(y)),
            bbox=(bx, by, int(round(2 * r)), int(round(2 * r))),
            circularity=1.0, solidity=1.0, aspect=1.0,
            equiv_diameter_px=float(2 * r), enclosing_radius_px=float(r),
            touches_border=bool(bx < 0 or by < 0 or bx + 2 * r > W or by + 2 * r > H),
            contour=cont))
    return objs


def calibrate_by_catalogue(objects, catalogue=None, tol=0.35, unique=False):
    """Fit one pixels->mm scale that best explains ALL detected coins.

    Identifying the reference coin by appearance fails on this dataset: two of
    the five denominations are bimetallic (2 cedis 27.6 mm and 1 cedi 26.0 mm)
    and both show the same brass ring, so "the saturated coin" is ambiguous and
    picking the wrong one biases every measurement by 6%.

    Instead the scale itself is fitted. Each (object, catalogue diameter) pair
    proposes a candidate scale; for each candidate every object is assigned to
    its nearest catalogue diameter and the total squared relative error is
    computed. The scale with the lowest error wins. With three or more coins in
    frame the denominations act as a ruler collectively, and no single coin has
    to be identified in advance.

    Returns (mm_per_px, assignments, rms_relative_error) or (None, [], None).
    """
    if not objects:
        return None, [], None
    cat = list((catalogue or CATALOGUE).items())
    dia = [o['equiv_diameter_px'] for o in objects]

    best = None
    for d_px in dia:
        for _, d_mm in cat:
            s = d_mm / d_px
            preds = [o['equiv_diameter_px'] * s for o in objects]
            if unique and len(objects) <= len(cat):
                # one denomination per coin: solve the assignment optimally
                from scipy.optimize import linear_sum_assignment
                C = np.array([[((p - v) / v) ** 2 for _, v in cat] for p in preds])
                ri, ci = linear_sum_assignment(C)
                err = float(C[ri, ci].mean())
                assign = [(objects[i], cat[j][0], preds[i]) for i, j in zip(ri, ci)]
            else:
                err, assign = 0.0, []
                for o, pred in zip(objects, preds):
                    name, val = min(cat, key=lambda kv: abs(kv[1] - pred))
                    rel = (pred - val) / val
                    if abs(rel) > tol:
                        err += tol ** 2
                        assign.append((o, None, pred))
                    else:
                        err += rel ** 2
                        assign.append((o, name, pred))
                err /= len(objects)
            if best is None or err < best[0]:
                best = (err, s, assign)
    err, s, assign = best
    return s, assign, float(np.sqrt(err))


def calibrate(objects, img=None, min_coins_for_fit=2):
    """Choose and apply the appropriate calibration strategy.

    >= 2 coins : fit one scale against the whole catalogue. The denominations
                 act as a ruler collectively and no coin need be identified in
                 advance. The RMS residual is returned as a confidence measure.
    1 coin     : the scale is INDETERMINATE from the image alone - a single disc
                 is consistent with any denomination. Nothing is invented; None
                 is returned and measurements stay in pixels. (A single
                 bimetallic coin narrows it only to 26.0 or 27.6 mm, a 6%
                 ambiguity, which is not good enough to report as a measurement.)

    Returns (mm_per_px, method, rms_rel_err, assignments).
    """
    if not objects:
        return None, 'no objects', None, []
    if len(objects) >= min_coins_for_fit:
        s, assign, rms = calibrate_by_catalogue(objects)
        return s, 'catalogue fit', rms, assign
    return None, 'indeterminate (single coin)', None, []
