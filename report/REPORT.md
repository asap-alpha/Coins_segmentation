University of Ghana | MPhil/MSc Computer Science

CSCD608 Advanced Computer Vision

Final Examination 2025/2026, Question 4

# Automated Image Segmentation and Object Measurement of Ghanaian Coins

Mustapha Abdallah - 22424206

Examiner: Prof. Ebenezer Owusu

---

## 1. Problem definition and objectives

The task is to build a classical computer-vision system that segments objects of
interest from an image and computes meaningful measurements about them. The
chosen application domain is **coin analysis**: given a photograph of one or more
Ghanaian coins on an arbitrary surface, the system must

1. separate the coins from the background,
2. identify each coin as a distinct object, even when coins touch or overlap,
3. report per-object measurements (count, area, perimeter, centroid, bounding
   box and diameter), and
4. express those measurements in **millimetres**, not pixels.

Coins were chosen because they are circular (so ground truth is compact and
unambiguous), countable and, critically, of **published, verifiable
diameter**, which allows the measurement stage to be validated against an
external reference rather than merely inspected.

The segmentation techniques are those mandated by the question: **thresholding,
region growing and K-means clustering**, supported by appropriate preprocessing,
morphological and boundary techniques.

---

## 2. Dataset

All images were captured by the author with a mobile phone camera; no external
image dataset was used. The set comprises **37 still photographs** and **12
frames extracted from a 4K video** (3840×2160, 24.4 s), for **49 images** in
total.

| group | images | purpose |
|---|---|---|
| `B2_baseline_multi` | 2 | multiple coins, separated |
| `B_baseline` | 4 | clean, evenly lit reference frames |
| `C_count` | 4 | object-count ramp |
| `G_background` | 17 | background variation (10 distinct surfaces) |
| `I_illumination` | 6 | illumination variation incl. a shadow boundary |
| `N_noise` | 4 | low light, motion blur, coin clipped at frame edge |
| `S_size_variation` | 7 | different denominations |
| `T_touching` | 5 | touching and overlapping coins |
| **total** | **49** | across 11 surfaces |


**Acquisition.** The stills were taken handheld at varying camera distances on
ten different surfaces (white leather, blue plastic, textured plaster, smooth
grey, dark desk, dark board, pale wood, stained wood, patterned fabric, cream
laminate) under bright, dim, side-lit and hard-shadow conditions. The video was
recorded overhead on white lined paper and provides every multi-coin
arrangement: coins separated, two touching, three in a cluster, two overlapping,
and a five-coin row of mixed denominations. Frames were selected automatically
by taking the sharpest frame (highest variance of the Laplacian) within each
low-motion interval.

**Coins present.** Five denominations, verified by reading the date and design
from the images at full resolution:

| denomination | diameter (mm) | appearance |
|---|---|---|
| 2 cedis (2019) | 27.6 | **bimetallic**: brass ring, cupro-nickel centre |
| 50 pesewas | 26.4 | neutral grey |
| 1 cedi (2022) | 26.0 | **bimetallic**: brass ring, cupro-nickel centre |
| 20 pesewas | 23.5 | neutral grey |
| 10 pesewas | 20.4 | neutral grey |

Note that **two** denominations are bimetallic, and they differ by only 1.6 mm.
This turns out to matter a great deal for calibration (Section 3.8): "the coin
with the brass ring" does not identify a unique reference diameter, and
assuming it does biases every measurement in the frame by 6 %.

**Known limitations of the data**, stated up front because they shape the
results:

* No physical ruler is present in any frame, and camera height was not held
  constant, so scale must be recovered from a coin of known size (Section 6).
* Several frames are captured slightly off-perpendicular, so coins image as mild
  ellipses; this biases area and diameter by a small amount.
* In a few stills the coin touches the frame edge. These are retained
  deliberately as failure cases and are excluded from measurement.
* The stills contain **one coin per frame**. All multi-object analysis (counting,
  touching objects, size comparison) therefore rests on the video frames.

![Dataset](../results/figures/F1_dataset.jpg)

---

## 3. Methodology

### 3.1 Pipeline

```
image -> representation -> preparation -> segmentation -> boundary/instance
      -> object filtering -> measurement -> evaluation
```

Every intermediate stage on one image is shown in Figure F7.

![Pipeline stages](../results/figures/F7_pipeline_stages.jpg)

Panels 5 and 8 summarise the argument of this report in a single image: the
region-based mask (panel 5) recovers only the two gold bimetallic coins, because
the three silver coins are indistinguishable from the paper by appearance; the
boundary-based stage (panel 8) recovers all five.

### 3.2 Choice of representation: the central finding

Before choosing a segmentation algorithm the question asks that the
characteristics of the input be analysed. Doing so produced the single most
consequential result of this project.

On the lined-paper frames, **silver coins and white paper have almost the same
brightness and almost the same colour**. Measuring the separation between coin
pixels and background pixels, in units of the feature's own standard deviation:

| feature | separation |
|---|---|
| grey level | 0.47 σ (distributions heavily overlapped) |
| LAB b\* (chroma) | 0.02 σ |
| local standard deviation, k=15 | 1.65 σ |
| gradient magnitude | **2.00 σ** |

![Separability](../results/figures/F2_separability.png)

This matters because **thresholding, region growing and K-means all decide
membership from pixel appearance**. If the object and the background have the
same appearance, none of them can succeed, not because of poor parameter
choice, but in principle. What distinguishes a coin here is **surface relief**
(its milled detail and rim) and its **boundary**, not its colour or brightness.

The system therefore searches a small family of single-channel representations
rather than assuming intensity:

* **intensity**: raw grey level, and CLAHE-equalised grey level;
* **illumination-flattened**: morphological top-hat and black-hat at three
  structuring-element sizes, which remove slowly-varying shading;
* **chroma**: LAB a\*, LAB b\* and HSV saturation, each also flattened;
* **relief**: local standard deviation and gradient magnitude.

### 3.3 Choosing polarity and representation without supervision

A coin may be darker than its background (coin on white paper) or brighter
(coin on a dark desk), so no fixed polarity rule works across the dataset.
Instead every (representation, polarity) pair is segmented and scored by how
**coin-like** its components are: the sum of `circularity × solidity` over
components of plausible area. The best-scoring configuration is selected. This
replaces a brightness assumption with a *shape* assumption, which is the only
assumption that holds throughout.

The search is coarse-to-fine: it runs on a 420-px-wide copy, and only a
shortlist is re-scored at full working resolution. The shortlist is forced to
contain candidates from different cue families (intensity, chroma, relief),
because a coin invisible to one cue may be obvious to another.

### 3.4 The three mandated segmentation methods

**Thresholding.** Global thresholding with Otsu's automatic threshold, and a
manual sweep from 60 to 200; plus adaptive (Gaussian-weighted local mean)
thresholding with block size and offset swept.

**Region growing.** Implemented explicitly as a breadth-first search from seed
points; no OpenCV segmentation routine is used. Two similarity criteria are
supported: comparison against the **running mean** of the growing region
(tolerates gradual shading) and against the **fixed seed value** (stricter).
Three seed-placement strategies are compared: `distance` (the point furthest
from any boundary inside each rough foreground component, i.e. the object's
core), `centre` (a single seed at the image centre) and `grid` (a regular
lattice).

**K-means.** Clustering of pixels in L\*a\*b\* space for K = 2…8. The largest
cluster is taken as background and the remainder as object, subject to the same
minority check.

### 3.5 Preparation and cleanup

Gaussian, median and bilateral filtering are compared, at three synthetic noise
levels. Identical morphological cleanup (opening, closing, hole filling and
removal of components below an area threshold) is applied to the output of all
three methods so that the comparison remains fair. Hole filling is necessary
because a coin whose rim and centre differ in brightness segments as a ring
rather than a disc.

### 3.6 Separating touching objects

None of the three mandated methods can separate coins that touch: all three
return one connected region. Two classical remedies are implemented and
compared:

* **Distance transform + watershed**: the Euclidean distance transform peaks at
  each coin's centre; those peaks seed a watershed that cuts the blob at the
  neck between coins.
* **Hough circle transform**: circle centres and radii are accumulated from
  edge evidence, so each rim votes for its own coin. Because it reasons about
  boundaries rather than regions, it also works where appearance-based
  segmentation cannot. Concentric duplicate detections are removed by
  non-maximum suppression.

### 3.7 Object filtering and measurement

Candidate regions are accepted as coins using classical shape descriptors:
area (as a fraction of the frame), **circularity** `4πA/P²`, **solidity**
(area ÷ convex-hull area), bounding-box aspect ratio, and rejection of regions
touching the frame edge (whose area and perimeter are invalid). Accepted objects
are measured for area, perimeter, centroid, bounding box and equivalent
diameter.

### 3.8 Calibration to millimetres

No ruler appears in any frame, so scale must be recovered from the coins
themselves. Two obvious strategies both fail:

* **"the largest coin is the reference"**: wrong, because the 50 pesewas
  (26.4 mm) is fractionally larger than the 1 cedi (26.0 mm);
* **"the bimetallic coin is the 1 cedi"**: wrong, because the 2 cedis is *also*
  bimetallic. Choosing the wrong one scales every measurement in the frame by
  27.6 / 26.0, an error of **6 %**.

The system therefore does not attempt to identify a reference coin at all.
Instead it **fits a single scale against the whole catalogue**. Each
(detected coin, catalogue diameter) pair proposes a candidate scale; for each
candidate every detected coin is assigned to its nearest catalogue diameter and
the mean squared relative error is computed; the scale minimising that error
wins. With two or more coins in frame the denominations act as a ruler
*collectively*, and the fit simultaneously recovers the scale **and identifies
each denomination**.

The RMS residual of the fit is retained and reported, because it doubles as a
**confidence measure**: a well-conditioned frame fits to under 1 %, while a
frame with strong perspective distortion cannot be explained by any single scale
and its residual rises accordingly (Section 5.7).

**With a single coin in frame the scale is genuinely indeterminate**: one disc
is consistent with any denomination, so the system reports `indeterminate` and
leaves measurements in pixels rather than inventing a number. A lone bimetallic
coin narrows the reference only to 26.0 or 27.6 mm, which is not precise enough
to report.

---

## 4. Ground truth and evaluation protocol

Coins are circles, so a ground-truth mask is fully specified by a list of
(x, y, r). Ground truth was produced for a **12-image subset** spanning the
surface, illumination, touching and count conditions, by **assisted annotation
with human verification**: circles were proposed automatically, rendered over
the images, and visually checked and corrected before use.

> **Methodological caution.** Because the proposals come from a circle detector,
> ground truth of this kind is not neutral between methods: it favours a
> circle-fitting detector over a region-growing one. The region-based results in
> Section 5 are therefore the primary comparison, and the Hough-based figures are
> reported separately and interpreted with this bias explicitly in mind. A fully
> manual annotation tool (`src/annotate.py manual <file>`) is provided, and
> re-running the evaluation against hand-clicked ground truth requires no code
> changes.

Metrics: pixel-level **Intersection over Union (IoU)**, precision, recall and F1
of the reported objects against the ground-truth mask. IoU is the area of the
intersection of predicted and true object regions divided by the area of their
union, so it penalises both missed object pixels and background pixels wrongly
claimed as object; **exact-count accuracy** and object-level
precision/recall for counting; and **absolute and relative diameter error in
millimetres** for measurement.

---

## 5. Experimental results

### 5.1 Comparison of the three segmentation methods

| method | iou | precision | recall | f1 | ms_mean | iou_noisy_sigma20 | iou_drop_noise | iou_illumination_subset |
|---|---|---|---|---|---|---|---|---|
| threshold_global | 0.511 | 0.785 | 0.551 | 0.596 | 375 | 0.376 | 0.136 | 0.384 |
| threshold_adaptive | 0.143 | 0.241 | 0.152 | 0.174 | 465.3 | 0.137 | 0.006 | 0.887 |
| region_growing | 0.332 | 0.63 | 0.365 | 0.413 | 4464 | 0.199 | 0.133 | 0.38 |
| kmeans | 0.446 | 0.643 | 0.537 | 0.532 | 1760.7 | 0.368 | 0.078 | 0.348 |


![Three methods](../results/figures/F3_three_methods.jpg)

### 5.2 Effect of the threshold parameter

| threshold | iou | f1 | mean_count |
|---|---|---|---|
| Otsu (auto) | 0.511 | 0.596 | 1.17 |
| 60 | 0.525 | 0.585 | 1 |
| 80 | 0.434 | 0.494 | 0.75 |
| 100 | 0.38 | 0.397 | 0.5 |
| 120 | 0.331 | 0.363 | 0.42 |
| 140 | 0.53 | 0.628 | 0.92 |
| 160 | 0.377 | 0.418 | 0.5 |
| 180 | 0.274 | 0.298 | 0.42 |
| 200 | 0.376 | 0.429 | 0.75 |
| adaptive b=21 C=2 | 0.077 | 0.08 | 0.08 |
| adaptive b=21 C=5 | 0.115 | 0.16 | 0.33 |
| adaptive b=21 C=10 | 0.151 | 0.159 | 0.17 |
| adaptive b=51 C=2 | 0.14 | 0.151 | 0.17 |
| adaptive b=51 C=5 | 0.143 | 0.174 | 0.33 |
| adaptive b=51 C=10 | 0.431 | 0.478 | 0.75 |
| adaptive b=101 C=2 | 0.192 | 0.21 | 0.42 |
| adaptive b=101 C=5 | 0.16 | 0.202 | 0.42 |
| adaptive b=101 C=10 | 0.37 | 0.43 | 1.08 |
| adaptive b=151 C=2 | 0.261 | 0.286 | 0.58 |
| adaptive b=151 C=5 | 0.297 | 0.329 | 0.83 |
| adaptive b=151 C=10 | 0.308 | 0.362 | 1.83 |


### 5.3 Region growing: seed selection and similarity criterion

Best-performing configurations:

| seed_strategy | tolerance | criterion | iou | f1 | ms |
|---|---|---|---|---|---|
| centre | 40 | running mean | 0.674 | 0.737 | 7059 |
| centre | 40 | seed value | 0.625 | 0.706 | 5998.4 |
| centre | 25 | seed value | 0.6 | 0.732 | 4995.6 |
| centre | 8 | running mean | 0.597 | 0.73 | 3335.2 |
| centre | 25 | running mean | 0.589 | 0.722 | 5697.3 |
| centre | 15 | seed value | 0.499 | 0.607 | 3930.7 |
| distance | 40 | seed value | 0.491 | 0.535 | 6641.6 |
| distance | 25 | seed value | 0.49 | 0.633 | 4050.9 |


Full sweep:

| seed_strategy | tolerance | criterion | iou | f1 | ms |
|---|---|---|---|---|---|
| distance | 8 | running mean | 0.379 | 0.485 | 1796.9 |
| distance | 8 | seed value | 0.379 | 0.485 | 1300.2 |
| distance | 15 | running mean | 0.421 | 0.536 | 3195.3 |
| distance | 15 | seed value | 0.489 | 0.632 | 2297.9 |
| distance | 25 | running mean | 0.445 | 0.511 | 5274.9 |
| distance | 25 | seed value | 0.49 | 0.633 | 4050.9 |
| distance | 40 | running mean | 0.457 | 0.526 | 7578 |
| distance | 40 | seed value | 0.491 | 0.535 | 6641.6 |
| centre | 8 | running mean | 0.597 | 0.73 | 3335.2 |
| centre | 8 | seed value | 0.435 | 0.516 | 3142.3 |
| centre | 15 | running mean | 0.438 | 0.517 | 4489.6 |
| centre | 15 | seed value | 0.499 | 0.607 | 3930.7 |
| centre | 25 | running mean | 0.589 | 0.722 | 5697.3 |
| centre | 25 | seed value | 0.6 | 0.732 | 4995.6 |
| centre | 40 | running mean | 0.674 | 0.737 | 7059 |
| centre | 40 | seed value | 0.625 | 0.706 | 5998.4 |
| grid | 8 | running mean | 0.304 | 0.37 | 6605.5 |
| grid | 8 | seed value | 0.147 | 0.156 | 6481.6 |
| grid | 15 | running mean | 0.231 | 0.27 | 7784 |
| grid | 15 | seed value | 0.243 | 0.277 | 7223.8 |
| grid | 25 | running mean | 0.327 | 0.392 | 8615.1 |
| grid | 25 | seed value | 0.255 | 0.335 | 8304.2 |
| grid | 40 | running mean | 0.32 | 0.429 | 9367 |
| grid | 40 | seed value | 0.36 | 0.458 | 8977.5 |


### 5.4 K-means: effect of K

| K | iou | f1 | ms | mean_count |
|---|---|---|---|---|
| 2 | 0.446 | 0.532 | 1617.2 | 1.08 |
| 3 | 0.402 | 0.499 | 2415.2 | 1.08 |
| 4 | 0.417 | 0.47 | 3229.3 | 1.25 |
| 5 | 0.249 | 0.308 | 3225.5 | 0.83 |
| 6 | 0.332 | 0.37 | 3625.8 | 1.08 |
| 8 | 0.113 | 0.137 | 4096.1 | 0.5 |


**Reproducibility.** K-means initialises its cluster centres randomly, so unlike
thresholding and region growing it does not return the same answer twice. Every
experiment in this report therefore pins the OpenCV random seed
(`common.RNG_SEED = 0`) and takes the best of five initialisations, so the tables
reproduce exactly. But seeding only *hides* the variability, so it was measured
directly, using five different seeds per K, over the same 12-image subset:

| K | runs | iou_mean | iou_std | iou_min | iou_max | spread |
|---|---|---|---|---|---|---|
| 2 | 5 | 0.426 | 0.061 | 0.363 | 0.538 | 0.175 |
| 3 | 5 | 0.39 | 0.061 | 0.328 | 0.493 | 0.164 |
| 4 | 5 | 0.33 | 0.07 | 0.216 | 0.422 | 0.205 |
| 6 | 5 | 0.138 | 0.04 | 0.087 | 0.184 | 0.097 |


This is a substantial result in its own right. At K=2 the same method on the
same images returns anywhere between IoU **0.363 and 0.538** depending purely on
where the initial centres land, a spread of 0.175, which is **larger than the
entire gap between the best and worst-performing methods** in Section 5.1
excluding adaptive thresholding. Reporting a single K-means number without a
fixed seed is therefore close to meaningless, and any ranking that places
K-means within ~0.06 IoU of another method is not evidence of a real difference.

The instability also worsens in relative terms as K rises: at K=6 the standard
deviation (0.040) is 29 % of the mean (0.138), against 14 % at K=2. More clusters
means more ways for the initialisation to go wrong.

This was discovered by accident. An early version of these experiments did not
pin the seed, and re-running it produced materially different numbers: at K=6,
IoU moved from 0.294 to 0.070 between two runs of identical code. That
discrepancy is what prompted the stability study.

### 5.5 Preprocessing filters and noise sensitivity

| filter | noise_sigma | iou | f1 | ms |
|---|---|---|---|---|
| none | 0 | 0.541 | 0.62 | 382.4 |
| none | 10 | 0.367 | 0.39 | 305.3 |
| none | 25 | 0.378 | 0.404 | 314.1 |
| gaussian | 0 | 0.511 | 0.596 | 403 |
| gaussian | 10 | 0.381 | 0.408 | 340.1 |
| gaussian | 25 | 0.383 | 0.407 | 338.1 |
| median | 0 | 0.512 | 0.596 | 369.1 |
| median | 10 | 0.372 | 0.393 | 325.6 |
| median | 25 | 0.439 | 0.467 | 534.7 |
| bilateral | 0 | 0.512 | 0.596 | 414.9 |
| bilateral | 10 | 0.372 | 0.393 | 308.1 |
| bilateral | 25 | 0.369 | 0.391 | 318.1 |


### 5.6 Counting, and the effect of touching-object separation

| config | exact | exact_pct | precision | recall | f1 | tp | fp | fn |
|---|---|---|---|---|---|---|---|---|
| region-based, no split | 23/49 | 46.9 | 0.75 | 0.636 | 0.689 | 42 | 14 | 24 |
| region-based + watershed | 26/49 | 53.1 | 0.714 | 0.758 | 0.735 | 50 | 20 | 16 |
| hybrid (region + Hough) | 32/49 | 65.3 | 0.699 | 0.879 | 0.779 | 58 | 25 | 8 |
| region-based + watershed [touching subset] | 1/6 | 16.7 |  |  |  |  |  |  |
| hybrid (region + Hough) [touching subset] | 6/6 | 100 |  |  |  |  |  |  |


![Touching](../results/figures/F5_touching.jpg)

### 5.7 Measurement validation

Only multi-coin frames appear here: with one coin the scale is indeterminate
(Section 3.8), so a single-coin "measurement" would merely restate the assumed
reference.

| statistic | all frames | frames with fit RMS < 2 % |
|---|---|---|
| coins measured | 16 | 11 |
| mean absolute error | 0.48 mm (2.0 %) | **0.13 mm (0.5 %)** |
| worst case | 2.47 mm | 0.35 mm |
| within 0.5 mm of catalogue | n/a | **11 / 11** |
| denomination identified correctly | **16 / 16** | 11 / 11 |

Two results stand out.

**The fit identifies every denomination correctly**, including distinguishing
the 2 cedis (27.6 mm) from the 1 cedi (26.0 mm), coins that look alike, are both
bimetallic, and differ by 1.6 mm. It does so without being told which coin is
which; the constraint comes from the *set* of diameters having to be mutually
consistent under one scale.

**The fit residual predicts the error.** Frames fitting under 2 % RMS measure to
0.13 mm; the one frame that fits badly (`V_five_separated_f0599`, 6.6 % RMS)
carries all five of the worst errors, up to 2.47 mm. That frame is the five-coin
cluster photographed at the steepest angle, where coins at different positions
are foreshortened by different amounts, so **no single scale can explain them**,
which is exactly what a high residual means. The residual is therefore a usable
self-diagnostic: the system can tell when its own measurements should not be
trusted, without needing ground truth.

This also revises an earlier interpretation. Before the 2 cedis was identified,
the calibration assumed any bimetallic coin was the 1 cedi, and the resulting
6 % bias was wrongly attributed to camera tilt. Correcting the catalogue and
fitting the scale rather than assuming it reduced the mean error from 1.20 mm
to 0.48 mm.

| image | n_coins | fit_rms_pct | pred_mm | assigned_denomination | catalogue_mm | abs_err_mm | rel_err_pct |
|---|---|---|---|---|---|---|---|
| V_count_2coins_f0255.jpg | 2 | 0.57 | 23.5 | 20 pesewas | 23.5 | 0 | 0 |
| V_count_2coins_f0255.jpg | 2 | 0.57 | 20.24 | 10 pesewas | 20.4 | 0.16 | 0.81 |
| V_touch2_mixed_f0285.jpg | 2 | 0.28 | 26.4 | 50 pesewas | 26.4 | 0 | 0 |
| V_touch2_mixed_f0285.jpg | 2 | 0.28 | 25.9 | 1 cedi bimetallic 2022 | 26 | 0.1 | 0.4 |
| V_touch3_b_f0468.jpg | 3 | 0.99 | 27.95 | 2 cedis bimetallic 2019 | 27.6 | 0.35 | 1.28 |
| V_touch3_b_f0468.jpg | 3 | 0.99 | 27.6 | 2 cedis bimetallic 2019 | 27.6 | 0 | 0 |
| V_touch3_b_f0468.jpg | 3 | 0.99 | 25.71 | 1 cedi bimetallic 2022 | 26 | 0.29 | 1.13 |
| V_five_separated_f0599.jpg | 5 | 6.62 | 29.49 | 2 cedis bimetallic 2019 | 27.6 | 1.89 | 6.86 |
| V_five_separated_f0599.jpg | 5 | 6.62 | 28.7 | 2 cedis bimetallic 2019 | 27.6 | 1.1 | 3.99 |
| V_five_separated_f0599.jpg | 5 | 6.62 | 26 | 1 cedi bimetallic 2022 | 26 | 0 | 0 |
| V_five_separated_f0599.jpg | 5 | 6.62 | 25.17 | 1 cedi bimetallic 2022 | 26 | 0.83 | 3.19 |
| V_five_separated_f0599.jpg | 5 | 6.62 | 17.93 | 10 pesewas | 20.4 | 2.47 | 12.09 |
| V_overlap2_a_f0624.jpg | 2 | 0.96 | 25.65 | 1 cedi bimetallic 2022 | 26 | 0.35 | 1.35 |
| V_overlap2_a_f0624.jpg | 2 | 0.96 | 20.4 | 10 pesewas | 20.4 | 0 | 0 |
| V_five_row_sizes_f0725.jpg | 2 | 0.49 | 27.41 | 2 cedis bimetallic 2019 | 27.6 | 0.19 | 0.69 |


![Measurements](../results/figures/F6_measurements.jpg)

### 5.8 Illumination

![Illumination](../results/figures/F4_illumination.jpg)

### 5.9 Full object analysis

The measurements required by Task 8 (object count, area, perimeter, centroid,
bounding box and size) for every object detected in six representative images,
in both pixels and millimetres:

| image | count_in_image | object | area_px | area_mm2 | perimeter_px | perimeter_mm | centroid_x | centroid_y | bbox_x | bbox_y | bbox_w | bbox_h | diameter_px | diameter_mm | circularity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B_white_leather_8689.jpeg | 1 | 1 | 38457 |  | 695 |  | 831 | 537 | 720 | 426 | 221 | 221 | 221 |  | 1 |
| G_dark_desk_8717.jpeg | 1 | 1 | 107149 |  | 1160 |  | 365 | 1149 | 181 | 964 | 369 | 369 | 369 |  | 1 |
| V_touch3_b_f0468.jpg | 3 | 1 | 55438 | 613.7 | 835 | 87.8 | 718 | 357 | 585 | 224 | 266 | 266 | 266 | 28 | 1 |
| V_touch3_b_f0468.jpg | 3 | 2 | 54045 | 598.3 | 824 | 86.7 | 481 | 269 | 349 | 138 | 262 | 262 | 262 | 27.6 | 1 |
| V_touch3_b_f0468.jpg | 3 | 3 | 46882 | 519 | 768 | 80.8 | 511 | 512 | 388 | 390 | 244 | 244 | 244 | 25.7 | 1 |
| V_five_separated_f0599.jpg | 5 | 1 | 30345 | 683.2 | 618 | 92.7 | 851 | 340 | 753 | 242 | 197 | 197 | 197 | 29.5 | 1 |
| V_five_separated_f0599.jpg | 5 | 2 | 28736 | 647 | 601 | 90.2 | 561 | 455 | 465 | 360 | 191 | 191 | 191 | 28.7 | 1 |
| V_five_separated_f0599.jpg | 5 | 3 | 23582 | 530.9 | 544 | 81.7 | 670 | 308 | 584 | 221 | 173 | 173 | 173 | 26 | 1 |
| V_five_separated_f0599.jpg | 5 | 4 | 22104 | 497.6 | 527 | 79.1 | 743 | 477 | 660 | 393 | 168 | 168 | 168 | 25.2 | 1 |
| V_five_separated_f0599.jpg | 5 | 5 | 11219 | 252.6 | 375 | 56.3 | 507 | 320 | 447 | 260 | 120 | 120 | 120 | 17.9 | 1 |
| V_overlap2_a_f0624.jpg | 2 | 1 | 44518 | 516.7 | 748 | 80.6 | 783 | 385 | 664 | 266 | 238 | 238 | 238 | 25.6 | 1 |
| V_overlap2_a_f0624.jpg | 2 | 2 | 28162 | 326.9 | 595 | 64.1 | 622 | 356 | 528 | 261 | 189 | 189 | 189 | 20.4 | 1 |
| V_five_row_sizes_f0725.jpg | 2 | 1 | 28736 | 590.1 | 601 | 86.1 | 361 | 376 | 265 | 281 | 191 | 191 | 191 | 27.4 | 1 |
| V_five_row_sizes_f0725.jpg | 2 | 2 | 25856 | 530.9 | 570 | 81.7 | 686 | 297 | 595 | 206 | 181 | 181 | 181 | 26 | 1 |


Two things are worth reading off this table. First, **area in pixels is not
comparable across images while area in millimetres is**: the same 1 cedi coin
measures 38 457 px² on white leather and 107 149 px² on the dark desk, purely
because the camera was closer, yet both convert to 530.9 mm². This is exactly
what the calibration step exists to fix. Second, the five coins in
`V_five_separated_f0599` are correctly ordered by size, from 29.5 mm down to
17.9 mm, so the system distinguishes denominations and not merely presence.

---

## 6. Critical analysis

*(the seven questions posed in the examination paper)*

### 6.1 Which segmentation method produced the best results, and why?

**Global thresholding**: IoU 0.511 and F1 0.596, ahead of K-means (0.446 /
0.532), region growing (0.332 / 0.413) and adaptive thresholding (0.143 /
0.174).

The reason global thresholding wins is that, *once the representation search has
done its work*, the problem it faces is easy. Illumination flattening removes
the shading gradient and the chosen representation maximises coin/background
separation, so what remains is a near-bimodal histogram with a small, compact
foreground, exactly the situation Otsu's criterion is designed for.

K-means in L\*a\*b\* space is closest to it, which is unsurprising: with K=2 it is
largely a clustering restatement of the same decision. It scores 0.446 against
0.511 and pays roughly **4.7× the running time** to get there.

**That 0.065 gap should not be over-read.** Section 5.4 shows K-means varies by
±0.061 (1 s.d.) across random initialisations at K=2, with a spread of 0.175
between its best and worst runs. The difference between it and thresholding is
therefore *smaller than K-means' own run-to-run variability*: on a lucky seed it
reaches 0.538 and beats thresholding outright. The defensible claim is not that
thresholding is more accurate, but that it is **as accurate, far faster, and
deterministic**, and the last of those is not a small matter, since the other
two methods' rankings depend on which run you happen to report.

The comparison is therefore less a verdict on the three algorithms than on the
representation they are given. On raw intensity, all three fail on the
lined-paper frames; on a well-chosen representation, the simplest of them is
sufficient.

### 6.2 How did illumination changes affect thresholding?

This produced the most striking reversal in the study.

**Global thresholding degrades under uneven illumination**: IoU falls from 0.511
over the whole subset to **0.384** on the illumination subset. The failure mode
is visible in Figure F4: with a shadow crossing the frame, Otsu's threshold
does not separate coin from background at all; it separates the **lit half of
the scene from the shaded half**. The coin is absorbed into whichever region it
happens to lie in. This is the canonical weakness of a single global threshold:
it assumes one decision boundary is valid everywhere in the image, and a
lighting gradient violates that assumption directly.

**Adaptive thresholding shows the exact opposite profile.** It is the *worst*
method overall (IoU 0.143) yet scores **0.887 on the illumination subset**, the
highest single figure anywhere in this study. Computing a threshold per
neighbourhood makes it immune to slow shading, but on a uniformly lit frame the
same locality makes it fire on every faint texture edge, ruled line and surface
scratch, which is why its global average is so poor.

**The morphological remedy works.** A black-hat transform with a structuring
element larger than any coin estimates and subtracts the background, after which
plain global Otsu succeeds on the same shadowed frame (Figure F4). This is
preferable to switching to adaptive thresholding, because it fixes the cause
(the illumination gradient) rather than tolerating it.

### 6.3 How did seed-point selection influence region-growing performance?

Seed placement dominated every other region-growing parameter. Across the sweep
(3 strategies × 4 tolerances × 2 criteria) the best configuration of each
strategy was:

| seed strategy | best IoU | best config | mean time |
|---|---|---|---|
| `centre` (single seed at image centre) | **0.674** | tol 40, running mean | 7059 ms |
| `distance` (core of each rough component) | 0.491 | tol 40, seed value | 6642 ms |
| `grid` (4×4 lattice) | 0.360 | tol 40, seed value | 8978 ms |

*(Note: this sweep runs on a 6-image subset, so these figures are not directly
comparable with the 12-image results in Section 5.1.)*

**A single well-placed seed beats many seeds.** The `grid` strategy is worst by a
wide margin and also slowest: most of its sixteen seeds land on background, each
grows a large background region, and the union floods the frame. Every extra
misplaced seed costs time *and* accuracy; there is no averaging-out effect,
because region growing takes the union of what its seeds produce.

**`centre` outperforming `distance` is a property of this dataset, not a general
result.** In these photographs the coin is usually near the middle of the frame,
so a single central seed lands inside it. The `distance` strategy is the more
principled choice, since it seeds the core of each rough foreground component and so
generalises to many objects and off-centre ones, but it inherits any error in
the rough thresholding used to find those components, and on the low-contrast
frames that rough mask is poor. This is worth stating plainly: the best-scoring
strategy here would fail on an image with the coin in a corner.

**Tolerance trades leakage against under-growth.** Accuracy rises with tolerance
across all three strategies (`centre`: 0.597 → 0.674 from tol 8 to 40), because
a tight tolerance stops at the coin's internal relief and captures only part of
it. The gain is bounded by leakage: past the point where the rim's contrast with
the background is smaller than the tolerance, the region escapes and floods.
Cost grows steeply with tolerance too: `centre` goes from 3335 ms at tol 8 to
7059 ms at tol 40, because the region simply contains more pixels to visit.

**Similarity criterion.** The two criteria are close, with the running mean
slightly ahead at high tolerance (`centre`, tol 40: 0.674 vs 0.625). Comparing
against the running mean lets the region drift with gradual shading across a
coin, which is exactly what these photographs contain; comparing against the
fixed seed value is stricter and under-grows on shaded coins. The fixed-seed
variant is consistently the faster of the two, for the same reason: it accepts
fewer pixels.

### 6.4 What effect did changing K have on K-means segmentation?

Accuracy **declines as K grows**, though not strictly monotonically, and the
collapse at K=8 is severe:

| K | 2 | 3 | 4 | 5 | 6 | 8 |
|---|---|---|---|---|---|---|
| IoU | **0.446** | 0.402 | 0.417 | 0.249 | 0.332 | 0.113 |
| time (ms) | 1617 | 2415 | 3229 | 3226 | 3626 | 4096 |

The non-monotonic wobble between K=3 and K=6 is worth being honest about rather
than smoothing over: it reflects *which* fragments happen to fall out as the
object cluster at each K, and it is not a stable ordering. The reliable part of
the pattern is the two ends: K=2 is best, and by K=8 the method has effectively
stopped working.

Two mechanisms drive this. First, a coin is **not chromatically uniform**: the
bimetallic 1 cedi has a brass ring and a nickel centre, and every coin has
specular highlights and a cast shadow. As K rises these become separate clusters,
so a single coin is split into several fragments, none of which passes the
circularity test. Second, the background itself fragments, which breaks the
"largest cluster is background" rule the object-selection step depends on: at
K=8 the mean object count falls to 0.67, i.e. most frames return nothing at all.

Cost grows steadily with K (1617 ms → 4096 ms), so higher K is worse on both
axes. **K=2 is correct for this task**, and that is a statement about the scene
rather than about K-means: the images genuinely contain two appearance classes
once the representation is well chosen.

### 6.5 Which method was most computationally efficient?

**Thresholding, decisively.**

| method | mean time per image | relative |
|---|---|---|
| global thresholding | **375 ms** | 1.0× |
| adaptive thresholding | 465 ms | 1.2× |
| K-means (K=2) | 1761 ms | 4.7× |
| region growing | 4464 ms | **11.9×** |

Thresholding is a single pass over the pixels with an O(256) histogram search.
K-means is iterative and must recompute distances for every pixel on every
iteration. Region growing is the slowest by a wide margin because it is an
explicit breadth-first traversal in Python, visiting pixels one at a time through
an interpreted loop; a C implementation would narrow but not close the gap, since
the algorithm is inherently sequential and cache-unfriendly.

Note that these timings include the representation search, which is common to
all four and therefore does not distort the comparison. Measurements were taken
at 700 px working width.

### 6.6 Under what conditions did each method fail?

**All three region-based methods fail together when object and background share
an appearance.** This is the fundamental limit identified in Section 3.2: on
white lined paper the silver coins differ from the paper by 0.47 σ in brightness
and 0.02 σ in chroma. Thresholding, region growing and K-means all classify
pixels by appearance, so when the appearance is the same, no parameter setting
rescues them. This is a limitation of the *class* of method, not of its tuning.

**Method-specific failures:**

* *Global thresholding*: uneven illumination (Section 6.2); and scenes where the
  dominant intensity edge is not the object (the dark desk edge in the
  five-coin frame outranks the coins entirely).
* *Adaptive thresholding*: textured backgrounds. It responds to wood grain,
  woven fabric and the ruled lines of the notepaper, producing hundreds of
  spurious components.
* *Region growing*: leakage. Where a coin's rim contacts a similar-toned
  background the region escapes and floods the frame; conversely, too tight a
  tolerance stops at internal relief and under-grows.
* *K-means*: under σ=20 additive Gaussian noise its IoU drops by 0.078, which
  is the **smallest** absolute drop of the three region methods (global
  thresholding 0.136, region growing 0.133). That is not because it is robust:
  averaging over a cluster does suppress pixel noise, but K-means starts lower
  and ends at 0.368, essentially level with thresholding's 0.376. Adaptive
  thresholding's drop of 0.006 is likewise an artefact of already being at 0.143.
  Absolute noise-degraded accuracy is the meaningful comparison, and there
  thresholding and K-means are indistinguishable.

**Shared failures independent of method:**

* *Touching and overlapping coins*: all three return one connected region.
  Region-based segmentation with watershed recovered the correct count on only
  **1 of 6** touching frames.
* *Coins clipped by the frame edge*: area and perimeter are undefined. These are
  detected and rejected rather than silently mis-measured.
* *Camera tilt*: coins away from the optical axis image as ellipses and are
  mis-scaled, which dominates the residual measurement error (Section 5.7).

### 6.7 How could techniques studied in earlier weeks improve the results?

Four earlier techniques were implemented, and each produced a measurable gain.

**1. Morphology: hole filling.** A coin whose rim and centre differ in
brightness segments as a *ring*, which fails the circularity test even though
the coin is a perfect disc. Flood-filling the background from a padded border
and inverting converts rings to discs. Without this step the shape filter
rejected every candidate in early runs.

**2. Morphology: the top-hat transform.** A structuring element larger than any
coin cannot fit inside one, so opening with it estimates the background alone.
Subtracting that estimate removes the illumination gradient and restores plain
global thresholding on the shadowed frames (Section 6.2, Figure F4).

**3. Distance transform + watershed.** The Euclidean distance transform peaks at
each coin's centre; those peaks seed a watershed that cuts merged blobs at the
neck. Adding it raised exact-count accuracy from **23/49 to 26/49** across the
dataset.

**4. Edge detection + the Hough circle transform.** This is the decisive
improvement. Because it accumulates votes for circle centres from *rim edges*
rather than region appearance, it works precisely where the region-based methods
cannot, and each rim votes for its own centre, so touching coins separate for
free. Combining it with region evidence (a circle is kept only where the
appearance mask also indicates an object) raised exact-count accuracy to
**32/49**, and on the touching subset from **1/6 to 6/6 (100 %)**.

The Hough transform is not a universal replacement: run alone it hallucinated
**267 spurious circles** on the woven-fabric frame, where background texture
produces strong circular edge evidence. It is the *combination* of appearance
evidence for where objects are, boundary evidence for their shape and
separation that is robust, and each half compensates for the other's
characteristic failure.

---

## 7. Limitations and failure cases

### 7.1 Limitations of the data

* **No physical scale reference.** No ruler appears in any frame and camera
  height varied, so scale is fitted from the coins themselves. This works well
  with two or more coins in frame, but leaves **single-coin frames without any
  scale at all**: 37 of the 49 images can only be measured in pixels. A ruler
  in shot would have removed this entirely and is the single change that would
  most improve the dataset.
* **Camera tilt.** Several frames are off-perpendicular, so coins away from the
  optical axis are foreshortened by differing amounts and no single scale fits
  them. This is the dominant residual error term: the worst-fitting frame
  (6.6 % RMS) contributes every error above 0.35 mm. A perspective
  rectification, for example from the four corners of the paper, would remove
  most of it.
* **Two bimetallic denominations.** The 2 cedis and 1 cedi are visually similar
  and differ by only 1.6 mm, so a lone bimetallic coin cannot be identified from
  appearance. This was initially missed, and the resulting 6 % scale error was
  misattributed to tilt until the coins were re-examined at full resolution.
* **One coin per still.** All 37 stills contain a single coin, so every
  multi-object result rests on the 12 video frames. The counting evidence is
  correspondingly thin, and the count ramp reaches only five coins.
* **Video frames instead of stills for the multi-coin set.** These are more
  compressed and slightly softer than the stills.

### 7.2 Limitations of the evaluation

* **Ground truth is circle-based and assisted.** As stated in Section 4, masks
  were proposed by a circle detector and human-verified. This biases the
  comparison in favour of circle-fitting methods, which is why the Hough-based
  IoU figures (~0.95) should **not** be read as directly comparable to the
  region-based ones. The region-based comparison in Section 5.1 is internally
  consistent and is the primary result.
* **Twelve-image evaluation subset.** Small enough that individual images move
  the means noticeably.
* **Timings are relative, not absolute.** Measured at 700 px working width, in
  Python, with region growing implemented as an interpreted loop.

### 7.3 Characteristic failure cases

| failure | cause | evidence |
|---|---|---|
| all region methods fail on silver coins on paper | object and background share appearance (0.47 σ intensity, 0.02 σ chroma) | Figure F2 |
| Otsu splits the lighting, not the object | one global threshold cannot hold across a shading gradient | Figure F4 |
| adaptive thresholding fires on texture | per-neighbourhood thresholds respond to grain, weave and ruled lines | Section 6.6 |
| touching coins merge | region-based methods return one connected component | Figure F5 |
| Hough hallucinates circles | strong circular edge evidence in woven fabric (267 spurious circles) | Section 6.7 |
| clipped coins | area and perimeter undefined at the frame edge | rejected by the border test |

## 8. Conclusion

A complete classical pipeline was built and evaluated on 49 self-captured
images: preparation, three mandated segmentation methods, boundary
identification, instance separation, object measurement in millimetres, and
quantitative evaluation against verified ground truth.

The principal findings are:

1. **Representation matters more than the choice among the three methods.** On
   raw intensity all three fail on the lined-paper frames, because silver coins
   and white paper are genuinely indistinguishable by brightness (0.47 σ) and
   by colour (0.02 σ). Selecting a representation that exposes surface relief
   (gradient magnitude, 2.00 σ) is what makes the problem solvable at all.

2. **Given a good representation, the simplest method wins**, on speed and
   reliability more than on raw accuracy. Global thresholding scored IoU 0.511
   at 375 ms, against K-means 0.446 at 4.7× the cost and region growing 0.332 at
   11.9×. The gap to K-means is smaller than K-means' own run-to-run spread
   (±0.061 s.d.), so the honest claim is that thresholding matches it while being
   far cheaper and **deterministic**.

3. **Adaptive thresholding is not globally worse; it is differently
   specialised.** Worst overall (0.143) yet best on the illumination subset
   (0.887), a reversal that illustrates precisely what locality buys and costs.

4. **K = 2 is correct here**, and accuracy declines as K rises because coins are
   not chromatically uniform; by K=8 the method has effectively stopped working.

5. **Region-based segmentation cannot separate touching objects**, recovering the
   correct count on only 1 of 6 touching frames even with watershed. Adding
   edge-based Hough circle detection raised this to **6 of 6**, and overall
   exact-count accuracy from 23/49 to 32/49.

6. **Measurement in millimetres is achievable without a ruler**, by fitting one
   scale against the catalogue of known diameters rather than trusting any
   single coin. On well-conditioned frames coins were measured to **0.13 mm
   (0.5 %)**, and every denomination was identified correctly, including
   separating the 2 cedis from the 1 cedi, which differ by 1.6 mm and look
   alike. The fit residual doubles as a confidence measure that correctly flags
   the one frame where perspective makes the measurements unreliable.

The broader conclusion is that the classical methods studied in this course are
not interchangeable tools to be ranked once and for all. Each encodes an
assumption (one global threshold, appearance homogeneity within a region,
compact clusters in colour space), and the useful question is not which is best
but which assumption the scene actually satisfies. Where none of them holds, as
with silver coins on white paper, the remedy is not a better parameter but a
different kind of evidence: the object's boundary rather than its appearance.

## 9. Source code

| file | contents |
|---|---|
| `src/common.py` | dataset access, preprocessing, representations, morphology, visualisation |
| `src/segmentation.py` | thresholding, region growing (from scratch), K-means |
| `src/separate.py` | distance transform + watershed splitting |
| `src/hough.py` | edge-based circle detection, NMS, region agreement |
| `src/measure.py` | shape filtering, object measurement, mm calibration |
| `src/pipeline.py` | representation/polarity search, end-to-end runners |
| `src/annotate.py` | ground-truth annotation (assisted and manual) |
| `src/evaluate.py` | IoU / precision / recall / F1, object matching |
| `src/experiments.py` | the seven experiments |
| `src/figures.py` | report figures |
| `src/report.py` | assembles this document from the result CSVs |
| `src/run_batch.py` | runs one configuration over the whole dataset |

Reproduce everything with:

```bash
cd src
python3 experiments.py          # writes results/E1..E9 CSVs
python3 figures.py              # writes results/figures/F1..F7
python3 report.py               # regenerates report/REPORT.md
```

All experiments are deterministic: the OpenCV RNG is pinned in `common.py`
(`RNG_SEED = 0`), so a re-run reproduces every table byte-for-byte. This was
verified by re-running experiments and diffing the output.

The code is also available at
**https://github.com/asap-alpha/Coins_segmentation**

### Full listing

The complete implementation follows: 12 files, 2153 lines.

### `src/common.py`

dataset access, preprocessing, representations, morphology.

```python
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
```

### `src/segmentation.py`

thresholding, region growing (from scratch), K-means.

```python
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
```

### `src/separate.py`

distance transform + watershed splitting.

```python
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
```

### `src/hough.py`

edge-based circle detection, NMS, region agreement.

```python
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
```

### `src/measure.py`

shape filtering, measurement, millimetre calibration.

```python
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
```

### `src/pipeline.py`

representation/polarity search, end-to-end runners.

```python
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
```

### `src/annotate.py`

ground-truth annotation (assisted and manual).

```python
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
```

### `src/evaluate.py`

IoU / precision / recall / F1, object matching.

```python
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
```

### `src/experiments.py`

the nine experiments.

```python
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
```

### `src/figures.py`

report figures.

```python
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
```

### `src/report.py`

assembles this document from the result CSVs.

```python
"""Assemble REPORT.md from the experiment CSVs, so every number is generated."""
import csv
import os

import common

RES = common.RESULTS
OUT = os.path.join(os.path.dirname(RES), 'report', 'REPORT.md')


def fmt(v):
    """Render a CSV value, rounding raw floats to 3 dp so tables stay readable."""
    s = str(v)
    try:
        f = float(s)
    except (TypeError, ValueError):
        return s
    if s.strip() == '' or ('.' not in s and 'e' not in s.lower()):
        return s
    return f'{round(f, 3):g}'


def table(name, cols=None, limit=None, sort_by=None, reverse=True):
    p = os.path.join(RES, name)
    if not os.path.exists(p):
        return f'_[{name} not generated]_\n'
    rows = list(csv.DictReader(open(p)))
    if sort_by:
        rows.sort(key=lambda r: float(r[sort_by] or 0), reverse=reverse)
    if limit:
        rows = rows[:limit]
    if not rows:
        return '_[empty]_\n'
    cols = cols or list(rows[0].keys())
    out = ['| ' + ' | '.join(cols) + ' |',
           '|' + '|'.join('---' for _ in cols) + '|']
    for r in rows:
        out.append('| ' + ' | '.join(fmt(r.get(c, '')) for c in cols) + ' |')
    return '\n'.join(out) + '\n'


def dataset_summary():
    rows = common.load_manifest()
    from collections import Counter
    g = Counter(r['group'] for r in rows)
    s = Counter(r['surface'] for r in rows)
    lines = ['| group | images | purpose |', '|---|---|---|']
    purpose = {
        'B_baseline': 'clean, evenly lit reference frames',
        'B2_baseline_multi': 'multiple coins, separated',
        'G_background': 'background variation (10 distinct surfaces)',
        'I_illumination': 'illumination variation incl. a shadow boundary',
        'N_noise': 'low light, motion blur, coin clipped at frame edge',
        'S_size_variation': 'different denominations',
        'T_touching': 'touching and overlapping coins',
        'C_count': 'object-count ramp',
    }
    for k in sorted(g):
        lines.append(f'| `{k}` | {g[k]} | {purpose.get(k, "")} |')
    lines.append(f'| **total** | **{len(rows)}** | across {len(s)} surfaces |')
    return '\n'.join(lines) + '\n'


# The implementation files, in the order the pipeline uses them. The three
# document-build scripts (make_tex/make_docx/make_pdf) are not listed: they
# typeset this report rather than implement the vision system.
CODE_FILES = [
    ('common.py', 'dataset access, preprocessing, representations, morphology'),
    ('segmentation.py', 'thresholding, region growing (from scratch), K-means'),
    ('separate.py', 'distance transform + watershed splitting'),
    ('hough.py', 'edge-based circle detection, NMS, region agreement'),
    ('measure.py', 'shape filtering, measurement, millimetre calibration'),
    ('pipeline.py', 'representation/polarity search, end-to-end runners'),
    ('annotate.py', 'ground-truth annotation (assisted and manual)'),
    ('evaluate.py', 'IoU / precision / recall / F1, object matching'),
    ('experiments.py', 'the nine experiments'),
    ('figures.py', 'report figures'),
    ('report.py', 'assembles this document from the result CSVs'),
    ('run_batch.py', 'runs one configuration over the whole dataset'),
]


def code_appendix():
    """Full listing of every implementation file, for the printed report."""
    here = os.path.dirname(__file__)
    out, total = [], 0
    for name, what in CODE_FILES:
        src = open(os.path.join(here, name)).read().rstrip('\n')
        total += src.count('\n') + 1
        out.append(f'### `src/{name}`')
        out.append('')
        out.append(f'{what}.')
        out.append('')
        out.append('```python')
        out.append(src)
        out.append('```')
        out.append('')
    return f'The complete implementation follows: {len(CODE_FILES)} files, ' \
           f'{total} lines.\n\n' + '\n'.join(out)


if __name__ == '__main__':
    tmpl = open(os.path.join(os.path.dirname(__file__), 'report_template.md')).read()
    txt = tmpl
    txt = txt.replace('{{DATASET}}', dataset_summary())
    txt = txt.replace('{{CODE}}', code_appendix())
    txt = txt.replace('| method | iou | precision | recall | f1 | ms_mean | iou_noisy_sigma20 | iou_drop_noise | iou_illumination_subset |
|---|---|---|---|---|---|---|---|---|
| threshold_global | 0.511 | 0.785 | 0.551 | 0.596 | 375 | 0.376 | 0.136 | 0.384 |
| threshold_adaptive | 0.143 | 0.241 | 0.152 | 0.174 | 465.3 | 0.137 | 0.006 | 0.887 |
| region_growing | 0.332 | 0.63 | 0.365 | 0.413 | 4464 | 0.199 | 0.133 | 0.38 |
| kmeans | 0.446 | 0.643 | 0.537 | 0.532 | 1760.7 | 0.368 | 0.078 | 0.348 |
', table('E1_three_methods.csv'))
    txt = txt.replace('| threshold | iou | f1 | mean_count |
|---|---|---|---|
| Otsu (auto) | 0.511 | 0.596 | 1.17 |
| 60 | 0.525 | 0.585 | 1 |
| 80 | 0.434 | 0.494 | 0.75 |
| 100 | 0.38 | 0.397 | 0.5 |
| 120 | 0.331 | 0.363 | 0.42 |
| 140 | 0.53 | 0.628 | 0.92 |
| 160 | 0.377 | 0.418 | 0.5 |
| 180 | 0.274 | 0.298 | 0.42 |
| 200 | 0.376 | 0.429 | 0.75 |
| adaptive b=21 C=2 | 0.077 | 0.08 | 0.08 |
| adaptive b=21 C=5 | 0.115 | 0.16 | 0.33 |
| adaptive b=21 C=10 | 0.151 | 0.159 | 0.17 |
| adaptive b=51 C=2 | 0.14 | 0.151 | 0.17 |
| adaptive b=51 C=5 | 0.143 | 0.174 | 0.33 |
| adaptive b=51 C=10 | 0.431 | 0.478 | 0.75 |
| adaptive b=101 C=2 | 0.192 | 0.21 | 0.42 |
| adaptive b=101 C=5 | 0.16 | 0.202 | 0.42 |
| adaptive b=101 C=10 | 0.37 | 0.43 | 1.08 |
| adaptive b=151 C=2 | 0.261 | 0.286 | 0.58 |
| adaptive b=151 C=5 | 0.297 | 0.329 | 0.83 |
| adaptive b=151 C=10 | 0.308 | 0.362 | 1.83 |
', table('E2_threshold_sweep.csv'))
    txt = txt.replace('| seed_strategy | tolerance | criterion | iou | f1 | ms |
|---|---|---|---|---|---|
| centre | 40 | running mean | 0.674 | 0.737 | 7059 |
| centre | 40 | seed value | 0.625 | 0.706 | 5998.4 |
| centre | 25 | seed value | 0.6 | 0.732 | 4995.6 |
| centre | 8 | running mean | 0.597 | 0.73 | 3335.2 |
| centre | 25 | running mean | 0.589 | 0.722 | 5697.3 |
| centre | 15 | seed value | 0.499 | 0.607 | 3930.7 |
| distance | 40 | seed value | 0.491 | 0.535 | 6641.6 |
| distance | 25 | seed value | 0.49 | 0.633 | 4050.9 |
', table('E3_region_growing.csv', sort_by='iou', limit=8))
    txt = txt.replace('| seed_strategy | tolerance | criterion | iou | f1 | ms |
|---|---|---|---|---|---|
| distance | 8 | running mean | 0.379 | 0.485 | 1796.9 |
| distance | 8 | seed value | 0.379 | 0.485 | 1300.2 |
| distance | 15 | running mean | 0.421 | 0.536 | 3195.3 |
| distance | 15 | seed value | 0.489 | 0.632 | 2297.9 |
| distance | 25 | running mean | 0.445 | 0.511 | 5274.9 |
| distance | 25 | seed value | 0.49 | 0.633 | 4050.9 |
| distance | 40 | running mean | 0.457 | 0.526 | 7578 |
| distance | 40 | seed value | 0.491 | 0.535 | 6641.6 |
| centre | 8 | running mean | 0.597 | 0.73 | 3335.2 |
| centre | 8 | seed value | 0.435 | 0.516 | 3142.3 |
| centre | 15 | running mean | 0.438 | 0.517 | 4489.6 |
| centre | 15 | seed value | 0.499 | 0.607 | 3930.7 |
| centre | 25 | running mean | 0.589 | 0.722 | 5697.3 |
| centre | 25 | seed value | 0.6 | 0.732 | 4995.6 |
| centre | 40 | running mean | 0.674 | 0.737 | 7059 |
| centre | 40 | seed value | 0.625 | 0.706 | 5998.4 |
| grid | 8 | running mean | 0.304 | 0.37 | 6605.5 |
| grid | 8 | seed value | 0.147 | 0.156 | 6481.6 |
| grid | 15 | running mean | 0.231 | 0.27 | 7784 |
| grid | 15 | seed value | 0.243 | 0.277 | 7223.8 |
| grid | 25 | running mean | 0.327 | 0.392 | 8615.1 |
| grid | 25 | seed value | 0.255 | 0.335 | 8304.2 |
| grid | 40 | running mean | 0.32 | 0.429 | 9367 |
| grid | 40 | seed value | 0.36 | 0.458 | 8977.5 |
', table('E3_region_growing.csv'))
    txt = txt.replace('| K | iou | f1 | ms | mean_count |
|---|---|---|---|---|
| 2 | 0.446 | 0.532 | 1617.2 | 1.08 |
| 3 | 0.402 | 0.499 | 2415.2 | 1.08 |
| 4 | 0.417 | 0.47 | 3229.3 | 1.25 |
| 5 | 0.249 | 0.308 | 3225.5 | 0.83 |
| 6 | 0.332 | 0.37 | 3625.8 | 1.08 |
| 8 | 0.113 | 0.137 | 4096.1 | 0.5 |
', table('E4_kmeans_K.csv'))
    txt = txt.replace('| filter | noise_sigma | iou | f1 | ms |
|---|---|---|---|---|
| none | 0 | 0.541 | 0.62 | 382.4 |
| none | 10 | 0.367 | 0.39 | 305.3 |
| none | 25 | 0.378 | 0.404 | 314.1 |
| gaussian | 0 | 0.511 | 0.596 | 403 |
| gaussian | 10 | 0.381 | 0.408 | 340.1 |
| gaussian | 25 | 0.383 | 0.407 | 338.1 |
| median | 0 | 0.512 | 0.596 | 369.1 |
| median | 10 | 0.372 | 0.393 | 325.6 |
| median | 25 | 0.439 | 0.467 | 534.7 |
| bilateral | 0 | 0.512 | 0.596 | 414.9 |
| bilateral | 10 | 0.372 | 0.393 | 308.1 |
| bilateral | 25 | 0.369 | 0.391 | 318.1 |
', table('E5_filters.csv'))
    txt = txt.replace('| config | exact | exact_pct | precision | recall | f1 | tp | fp | fn |
|---|---|---|---|---|---|---|---|---|
| region-based, no split | 23/49 | 46.9 | 0.75 | 0.636 | 0.689 | 42 | 14 | 24 |
| region-based + watershed | 26/49 | 53.1 | 0.714 | 0.758 | 0.735 | 50 | 20 | 16 |
| hybrid (region + Hough) | 32/49 | 65.3 | 0.699 | 0.879 | 0.779 | 58 | 25 | 8 |
| region-based + watershed [touching subset] | 1/6 | 16.7 |  |  |  |  |  |  |
| hybrid (region + Hough) [touching subset] | 6/6 | 100 |  |  |  |  |  |  |
', table('E6_counting.csv'))
    txt = txt.replace('| image | n_coins | fit_rms_pct | pred_mm | assigned_denomination | catalogue_mm | abs_err_mm | rel_err_pct |
|---|---|---|---|---|---|---|---|
| V_count_2coins_f0255.jpg | 2 | 0.57 | 23.5 | 20 pesewas | 23.5 | 0 | 0 |
| V_count_2coins_f0255.jpg | 2 | 0.57 | 20.24 | 10 pesewas | 20.4 | 0.16 | 0.81 |
| V_touch2_mixed_f0285.jpg | 2 | 0.28 | 26.4 | 50 pesewas | 26.4 | 0 | 0 |
| V_touch2_mixed_f0285.jpg | 2 | 0.28 | 25.9 | 1 cedi bimetallic 2022 | 26 | 0.1 | 0.4 |
| V_touch3_b_f0468.jpg | 3 | 0.99 | 27.95 | 2 cedis bimetallic 2019 | 27.6 | 0.35 | 1.28 |
| V_touch3_b_f0468.jpg | 3 | 0.99 | 27.6 | 2 cedis bimetallic 2019 | 27.6 | 0 | 0 |
| V_touch3_b_f0468.jpg | 3 | 0.99 | 25.71 | 1 cedi bimetallic 2022 | 26 | 0.29 | 1.13 |
| V_five_separated_f0599.jpg | 5 | 6.62 | 29.49 | 2 cedis bimetallic 2019 | 27.6 | 1.89 | 6.86 |
| V_five_separated_f0599.jpg | 5 | 6.62 | 28.7 | 2 cedis bimetallic 2019 | 27.6 | 1.1 | 3.99 |
| V_five_separated_f0599.jpg | 5 | 6.62 | 26 | 1 cedi bimetallic 2022 | 26 | 0 | 0 |
| V_five_separated_f0599.jpg | 5 | 6.62 | 25.17 | 1 cedi bimetallic 2022 | 26 | 0.83 | 3.19 |
| V_five_separated_f0599.jpg | 5 | 6.62 | 17.93 | 10 pesewas | 20.4 | 2.47 | 12.09 |
| V_overlap2_a_f0624.jpg | 2 | 0.96 | 25.65 | 1 cedi bimetallic 2022 | 26 | 0.35 | 1.35 |
| V_overlap2_a_f0624.jpg | 2 | 0.96 | 20.4 | 10 pesewas | 20.4 | 0 | 0 |
| V_five_row_sizes_f0725.jpg | 2 | 0.49 | 27.41 | 2 cedis bimetallic 2019 | 27.6 | 0.19 | 0.69 |
', table('E7_measurement.csv', limit=15))
    txt = txt.replace('| image | count_in_image | object | area_px | area_mm2 | perimeter_px | perimeter_mm | centroid_x | centroid_y | bbox_x | bbox_y | bbox_w | bbox_h | diameter_px | diameter_mm | circularity |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B_white_leather_8689.jpeg | 1 | 1 | 38457 |  | 695 |  | 831 | 537 | 720 | 426 | 221 | 221 | 221 |  | 1 |
| G_dark_desk_8717.jpeg | 1 | 1 | 107149 |  | 1160 |  | 365 | 1149 | 181 | 964 | 369 | 369 | 369 |  | 1 |
| V_touch3_b_f0468.jpg | 3 | 1 | 55438 | 613.7 | 835 | 87.8 | 718 | 357 | 585 | 224 | 266 | 266 | 266 | 28 | 1 |
| V_touch3_b_f0468.jpg | 3 | 2 | 54045 | 598.3 | 824 | 86.7 | 481 | 269 | 349 | 138 | 262 | 262 | 262 | 27.6 | 1 |
| V_touch3_b_f0468.jpg | 3 | 3 | 46882 | 519 | 768 | 80.8 | 511 | 512 | 388 | 390 | 244 | 244 | 244 | 25.7 | 1 |
| V_five_separated_f0599.jpg | 5 | 1 | 30345 | 683.2 | 618 | 92.7 | 851 | 340 | 753 | 242 | 197 | 197 | 197 | 29.5 | 1 |
| V_five_separated_f0599.jpg | 5 | 2 | 28736 | 647 | 601 | 90.2 | 561 | 455 | 465 | 360 | 191 | 191 | 191 | 28.7 | 1 |
| V_five_separated_f0599.jpg | 5 | 3 | 23582 | 530.9 | 544 | 81.7 | 670 | 308 | 584 | 221 | 173 | 173 | 173 | 26 | 1 |
| V_five_separated_f0599.jpg | 5 | 4 | 22104 | 497.6 | 527 | 79.1 | 743 | 477 | 660 | 393 | 168 | 168 | 168 | 25.2 | 1 |
| V_five_separated_f0599.jpg | 5 | 5 | 11219 | 252.6 | 375 | 56.3 | 507 | 320 | 447 | 260 | 120 | 120 | 120 | 17.9 | 1 |
| V_overlap2_a_f0624.jpg | 2 | 1 | 44518 | 516.7 | 748 | 80.6 | 783 | 385 | 664 | 266 | 238 | 238 | 238 | 25.6 | 1 |
| V_overlap2_a_f0624.jpg | 2 | 2 | 28162 | 326.9 | 595 | 64.1 | 622 | 356 | 528 | 261 | 189 | 189 | 189 | 20.4 | 1 |
| V_five_row_sizes_f0725.jpg | 2 | 1 | 28736 | 590.1 | 601 | 86.1 | 361 | 376 | 265 | 281 | 191 | 191 | 191 | 27.4 | 1 |
| V_five_row_sizes_f0725.jpg | 2 | 2 | 25856 | 530.9 | 570 | 81.7 | 686 | 297 | 595 | 206 | 181 | 181 | 181 | 26 | 1 |
', table('E8_object_measurements.csv'))
    txt = txt.replace('| K | runs | iou_mean | iou_std | iou_min | iou_max | spread |
|---|---|---|---|---|---|---|
| 2 | 5 | 0.426 | 0.061 | 0.363 | 0.538 | 0.175 |
| 3 | 5 | 0.39 | 0.061 | 0.328 | 0.493 | 0.164 |
| 4 | 5 | 0.33 | 0.07 | 0.216 | 0.422 | 0.205 |
| 6 | 5 | 0.138 | 0.04 | 0.087 | 0.184 | 0.097 |
', table('E9_kmeans_stability.csv'))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, 'w').write(txt)
    print('wrote', OUT, f'({len(txt)} chars)')
```

### `src/run_batch.py`

runs one configuration over the whole dataset.

```python
"""Run one configuration over the whole dataset and report detection/counting."""
import sys, csv, time
import cv2
import common, pipeline as P

def main(method='threshold_global', split=True, limit=None, verbose=True):
    rows = common.load_manifest()
    if limit: rows = rows[:limit]
    out, t0 = [], time.perf_counter()
    for r in rows:
        img = common.load(common.image_path(r))
        res = P.run(img, method=method, split=split)
        exp = int(r['expected_count'])
        out.append(dict(filename=r['filename'], group=r['group'], surface=r['surface'],
                        expected=exp, detected=res['count'],
                        representation=res['info']['representation'],
                        polarity=res['info']['polarity'],
                        shape_score=res['info']['shape_score'],
                        ms=round(res['ms_segment'] + res['ms_split'], 1),
                        touching=r['touching']))
        if verbose:
            ok = 'OK ' if res['count'] == exp else '   '
            print(f"{ok}{r['filename']:36s} exp={exp} got={res['count']:2d} "
                  f"{res['info']['representation']:>13} score={res['info']['shape_score']:.2f}")
    n = len(out); exact = sum(o['detected'] == o['expected'] for o in out)
    found = sum(o['detected'] > 0 for o in out)
    print(f"\n{method}: exact count {exact}/{n} ({100*exact/n:.0f}%)  "
          f"detected>=1 in {found}/{n}  total {time.perf_counter()-t0:.1f}s")
    return out

if __name__ == '__main__':
    m = sys.argv[1] if len(sys.argv) > 1 else 'threshold_global'
    res = main(m)
    with open(f'../results/batch_{m}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(res[0].keys())); w.writeheader(); w.writerows(res)
```


---

## 10. References

1. N. Otsu, "A Threshold Selection Method from Gray-Level Histograms",
   *IEEE Transactions on Systems, Man, and Cybernetics*, 9(1):62-66, 1979.
2. R. Adams and L. Bischof, "Seeded Region Growing", *IEEE Transactions on
   Pattern Analysis and Machine Intelligence*, 16(6):641-647, 1994.
3. J. MacQueen, "Some Methods for Classification and Analysis of Multivariate
   Observations", *Proc. 5th Berkeley Symposium on Mathematical Statistics and
   Probability*, 1:281-297, 1967.
4. L. Vincent and P. Soille, "Watersheds in Digital Spaces: An Efficient
   Algorithm Based on Immersion Simulations", *IEEE TPAMI*, 13(6):583-598, 1991.
5. R. O. Duda and P. E. Hart, "Use of the Hough Transformation to Detect Lines
   and Curves in Pictures", *Communications of the ACM*, 15(1):11-15, 1972.
6. J. Canny, "A Computational Approach to Edge Detection", *IEEE TPAMI*,
   8(6):679-698, 1986.
7. G. Bradski, "The OpenCV Library", *Dr. Dobb's Journal of Software Tools*,
   2000. (OpenCV 4.11.0 used throughout.)
8. Coin specifications: Numista and Foronum catalogues,
   https://en.numista.com/catalogue/ghana-1.html
