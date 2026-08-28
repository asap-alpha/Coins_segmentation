# CSCD608 Advanced Computer Vision — Final Exam, Question 4
**Automated Image Segmentation and Object Measurement System**
Domain: coins

University of Ghana · MPhil/MSc Computer Science · 2025/2026
Examiner: Prof. Ebenezer Owusu

## Required pipeline
Input Image -> Image Preparation -> Segmentation -> Boundary Identification
-> Object Extraction -> Object Measurement -> Performance Evaluation

## The three segmentation methods (mandated by the paper)
1. **Thresholding** — global (Otsu) + adaptive, parameter sweep
2. **Region growing** — hand-implemented; investigate seed selection + similarity criteria
3. **K-means clustering** — investigate effect of K

Compared on: segmentation accuracy (IoU, precision, recall, F1),
processing time, noise sensitivity, illumination sensitivity.

## Object measurements to report
count, area, perimeter, centroid, bounding box, size — overlaid on the original,
and reported in **mm** via the ruler/known-coin scale calibration.

## Layout
```
data/captured/      the 49-image dataset, sorted into 8 groups
data/ground_truth/  circles.json - verified ground truth, 12 images / 25 coins
data/source_video/  Video_of_coins.MOV, the source of the 12 extracted frames
data/manifest.csv   per-image group, surface, expected count, provenance, notes
src/                pipeline implementation (12 modules)
results/            E1-E7 metric tables + F1-F6 figures
report/             REPORT.md
```

The 37 stills live only in `data/captured/` under descriptive names; the
original camera filename for each is recorded in the `original` column of
`data/manifest.csv`. EXIF is preserved.

## Environment (verified)
OpenCV 4.11.0, numpy 1.26.4, scipy 1.16.3, scikit-image 0.26.0,
matplotlib 3.10.7, pandas 1.5.2.
Otsu, adaptiveThreshold, kmeans, watershed, connectedComponentsWithStats all available.

## Dataset (two shoots)

**Shoot 1 - 29 images, single coin per image.** Captured handheld on seven
distinct surfaces (white leather, blue plastic, textured plaster, grey desk,
patterned fabric, dark textured board, pale wood) under varied lighting
(bright, dim, hard cast shadow, half-frame shadow boundary, near-dark, blurred).
No ruler present and camera height varies, so this set is used for
**segmentation accuracy across background and illumination** (IoU / P / R / F1),
NOT for absolute measurement.

**Shoot 2 - 14 images, 3-6 coins per image.** Ruler in every frame, fixed
overhead camera, plain white paper, even light. Covers baseline-multi,
touching objects, size variation and object count. This set carries the
**mm-calibrated object measurements** and the counting experiment.

This split is deliberate and is stated in the report: shoot 1 answers
"how robust is each method to scene conditions", shoot 2 answers
"how accurately can we count and measure".

## Status — COMPLETE
- [x] Dataset: 49 images (37 stills + 12 video frames), 10 surfaces
- [x] Scale calibration via the bimetallic 1 cedi (26.0 mm), no ruler needed
- [x] Ground truth: 12 images, 25 coins (assisted annotation, human verified)
- [x] Pipeline: preparation -> segmentation -> boundary -> objects -> measurement
- [x] All three mandated methods, region growing implemented from scratch
- [x] Experiments E1-E7, figures F1-F6
- [x] Report: `report/REPORT.md`

## Headline results
| | |
|---|---|
| best method | global thresholding, IoU 0.511, 357 ms |
| fastest | global thresholding (region growing is 12x slower) |
| best under uneven illumination | adaptive thresholding, IoU 0.887 |
| best K for K-means | K=2 (degrades monotonically to 0.009 at K=8) |
| best region-growing seeds | single central seed (0.674) >> 4x4 grid (0.360) |
| counting, touching coins | region+watershed 1/6 -> region+Hough 6/6 |
| calibration | scale fitted against the 5-denomination catalogue, no ruler needed |
| measurement accuracy | **0.13 mm (0.5%)** on well-conditioned frames; every denomination identified |

## Reproduce
```bash
cd src
python3 experiments.py    # E1-E7 CSVs
python3 figures.py        # F1-F6
python3 report.py         # regenerate report/REPORT.md
```

## Known limitations to declare in the report
- Object count in shoot 1 is trivially 1; counting is evaluated on shoot 2 only.
- Shoot 1 has no scale reference, so its measurements are in pixels.
- Some shoot-1 frames are captured off-perpendicular; these are excluded from
  measurement and used only for segmentation-accuracy comparison.
