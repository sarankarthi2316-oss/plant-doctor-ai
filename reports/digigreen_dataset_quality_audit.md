# DigiGreen Dataset Quality Audit

## 1. Dataset Overview

- Dataset: DigiGreen Crop Disease Images
- Source: https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images
- License: CC BY 4.0
- Annotation rows: 1,026
- Unique photographs: 989
- Diagnosis labels: 88
- Crop labels: 74

## 2. Image Integrity

- Expected images: 989
- Images found: 989
- Missing images: 0
- Invalid JPEG files: 0
- Colour mode: RGB for all 989 images
- Unique image dimensions: 57
- Minimum dimensions: 664 x 500
- Maximum dimensions: 1000 x 1000

All expected image files were present and passed the recorded image-integrity checks.

## 3. Annotation Quality Findings

### Duplicate reviews
- 37 photographs have two annotation rows each.
- These account for 74 annotation rows.
- 27 duplicate-reviewed photographs have differing diagnosis strings.
- Differing strings do not automatically establish an expert disagreement.

### Crop-label conflicts
Nine photographs have conflicting crop labels. These require manual review before use.

### Healthy-versus-diseased conflicts
Five photographs have both healthy and disease/nutrient annotations:
- 00811.jpg
- 00799.jpg
- 00348.jpg
- 00692.jpg
- 00276.jpg

Keep these five photographs out of training until their annotations are reviewed.

### Multiple diagnoses
- 104 annotation rows contain multiple diagnoses.
- These represent 103 unique photographs.
- Keep disease, pest and nutrient labels separate. Do not create artificial combined classes.

## 4. Provisional Diagnosis Categories

| Category | Number of labels |
|---|---:|
| Disease | 46 |
| Pest | 35 |
| Nutrient Deficiency | 6 |
| Healthy | 1 |
| Total | 88 |

These are provisional taxonomy assignments, not independent agronomic verification.

## 5. Nutrient Deficiency Findings

DigiGreen contains 46 nutrient-deficiency annotation rows across 46 unique photographs.

| Nutrient label | Annotation rows |
|---|---:|
| Nitrogen | 20 |
| Potassium | 10 |
| Phosphorus | 6 |
| Boron | 6 |
| Calcium | 3 |
| Magnesium | 1 |

No iron or zinc deficiency labels were found in the audited DigiGreen annotations.

This is a limited dataset for nutrient classification. Additional dedicated nutrient datasets are needed.

## 6. Visual Screening of 50 Photographs

A convenience sample of 50 unique photographs was visually screened:
- 10 initial mixed samples.
- 10 disease samples.
- 10 pest samples.
- 10 nutrient-deficiency samples.
- 10 healthy samples.

### Visual assessment summary

| Assessment | Images |
|---|---:|
| Inconclusive | 22 |
| Possible consistency | 10 |
| Visually consistent | 1 |
| Insufficient detail | 3 |
| Possible yellowing | 3 |
| Possible leaf symptoms | 1 |
| Appears generally healthy | 5 |
| Harvested produce; unsuitable for plant-health assessment | 1 |
| Image quality unclear | 1 |
| Field-level image lacks detail | 1 |
| Visible leaf spots | 1 |
| Possible leaf discoloration | 1 |
| Total | 50 |

### Review status summary

| Review status | Images |
|---|---:|
| Expert verification needed | 34 |
| Closer inspection needed | 9 |
| Visual screening | 5 |
| Review suitability | 1 |
| Flag for expert verification | 1 |
| Total | 50 |

A total of 45 photographs were flagged for additional review in this 50-image sample. This does not mean that 45 of all 989 photographs are unsuitable.

Visual screening is preliminary. It does not confirm disease identity, pest identity or nutrient deficiency.

## 7. Recommendations for Plant Doctor V2

1. Preserve the original annotation files.
2. Manually review the five healthy-versus-diseased conflict photographs.
3. Review the nine crop-label conflicts.
4. Investigate duplicate-reviewed photographs with differing diagnosis strings.
5. Review the 45 flagged sample photographs before deciding their training suitability.
6. Keep disease, pest, nutrient deficiency and healthy categories separate.
7. Split data by unique photograph to prevent duplicate leakage across training, validation and test sets.
8. Preserve existing independent test datasets.
9. Do not use visual screening alone to relabel photographs.
10. Record dataset source and license information for attribution.

## 8. Limitations

- The 50-image visual sample is not statistically representative of all 989 photographs.
- Contact-sheet screening cannot establish definitive agronomic diagnoses.
- Annotation counts are not equivalent to unique photograph counts.
- The dataset has substantial geographic and crop-class imbalance.
- Some diagnosis labels may require expert taxonomy review.
- Dataset auditing does not constitute model training or performance evaluation.

## 9. Current Project Status

- DigiGreen download: completed.
- Annotation audit: completed.
- Image integrity checks: completed.
- Conflict reports: generated.
- 50-image visual screening: completed.
- Dataset quality report: created.
- Plant Doctor V2 training: not started.
- V2 model evaluation: not started.

## 10. Citation

Digital Green. (2026). Crop Disease Expert Annotations.
https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images

License: CC BY 4.0.
