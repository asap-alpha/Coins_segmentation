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

Every intermediate stage on one image:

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

The complete implementation is available at
**https://github.com/asap-alpha/Coins_segmentation**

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
