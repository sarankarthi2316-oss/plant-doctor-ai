# ICAR Rice and Maize Dataset Quality Audit

## 1. Dataset Overview

Dataset: ICAR Rice and Maize Dataset
Location: `data/external_datasets/icar_rice_maize`
Source archive: `Rice_and_Maize_Dataset.zip`

The dataset contains rice and maize images covering:
- Disease categories
- Insect-pest categories
- Healthy crop samples

Total extracted JPG images: **852**

## 2. Dataset Inventory

### Maize
- Disease: 200 images
- Healthy: 50 images
- Insect pests: 150 images
- Total: 400 images

### Rice
- Disease: 200 images
- Healthy: 50 images
- Insect pests: 202 images
- Total: 452 images

### Total
852 images.

## 3. Image Integrity Audit

Results:
- Total images checked: 852
- Valid images: 852
- Invalid images: 0
- RGB images: 852
- Unique dimension combinations: 90
- Smallest image: 337 Ã— 357
- Largest image: 6944 Ã— 9248

Image dimensions vary considerably.

Preprocessing should preserve aspect ratio and avoid unnecessary image distortion.

## 4. Exact Duplicate Audit

Method: SHA256 hashing.

Results:
- Duplicate groups: 17
- Files involved: 34
- Duplicate pairs: 17

All identified duplicate pairs belong to the same class folder.

No cross-class exact duplicate conflicts were identified among these pairs.

Duplicate report: `reports/icar_exact_duplicates.csv`

Original files have not been deleted.

Duplicates must be considered during dataset splitting to prevent identical images from appearing across training, validation and test sets.

## 5. Visual Quality Audit

A preliminary visual screening was conducted using random samples from the dataset.

### Rice Disease
- 4 classes
- 10 images sampled per class
- 40 images screened

### Rice Insect Pests
- 4 classes
- 10 images sampled per class
- 40 images screened

### Maize Disease
- 4 classes
- 10 images sampled per class
- 40 images screened

### Maize Insect Pests
- 3 classes
- 10 images sampled per class
- 30 images screened

Total preliminary visual sample: **150 images**.

### Visual Audit Reports
- `icar_rice_disease_visual_audit.csv`
- `icar_rice_pest_visual_audit.csv`
- `icar_maize_disease_visual_audit.csv`
- `icar_maize_pest_visual_audit.csv`

### Contact Sheets
- `icar_rice_disease_contact_sheet.jpg`
- `icar_rice_pest_contact_sheet.jpg`
- `icar_maize_disease_contact_sheet.jpg`
- `icar_maize_pest_contact_sheet.jpg`

Visual screening observations:
- Images generally show relevant rice and maize plants.
- Disease samples show visible leaf or plant symptoms.
- Pest samples include insects, larvae and plant damage.
- Image quality and symptom visibility vary.
- Some images require closer inspection.
- Visual screening does not establish diagnostic accuracy.

Expert verification status: Pending.

## 6. Important Dataset Findings

### Maize Fall Armyworm Categories

The dataset contains two separate folders:

- `02_fall_armyworm` â€“ 50 images
- `03_FAW_symptoms` â€“ 50 images

A targeted visual comparison was conducted using a contact sheet containing 10 sampled images from each folder.

#### 02_fall_armyworm

Preliminary observations:
- Primarily contains images focused on Fall Armyworm insects and larvae.
- Some images show insects alongside maize plant damage.
- Image dimensions vary considerably.

#### 03_FAW_symptoms

Preliminary observations:
- Primarily contains field images of maize plants and leaves.
- Visible feeding damage, holes and leaf symptoms are present in the sampled images.
- The first 10 inspected images share dimensions of 4896 Ã— 3672 pixels.

#### Finding

The sampled images show a visual distinction between pest-focused images and crop-damage-focused images.

These folders should be considered for separate recognition tasks:

1. Fall Armyworm pest identification.
2. Fall Armyworm-related crop damage recognition.

They should not automatically be treated as two different pest species or interchangeable classification labels.

This finding is based on preliminary visual screening. Expert verification and source-label confirmation are still pending.

Comparison contact sheet: `reports/faw_comparison_contact_sheet.jpg`

Additional targeted visual audit:

- `reports/faw_comparison_visual_audit.csv`
- 10 Fall Armyworm images and 10 FAW symptom images.
- These are additional comparison samples and are not all unique relative to the original visual audit.
- Expert verification remains pending.

### Image Quality

Some images have:
- Blurry or distant symptoms
- Variable lighting
- Different backgrounds
- Watermarks
- Different image dimensions

These issues should be considered during preprocessing.

## 7. Limitations

1. Only a sample of 150 images underwent the initial preliminary visual screening.
2. Individual expert diagnosis has not been completed.
3. Folder names are currently the primary source of class labels.
4. Duplicate images have been identified but not removed.
5. Near-duplicate images have not yet been fully audited.
6. Cross-class label consistency requires further review.
7. Dataset splitting and model evaluation have not started.

## 8. Recommendations

1. Preserve the original dataset.
2. Investigate duplicate groups before splitting.
3. Keep disease, pest and healthy labels separate.
4. Investigate the distinction between FAW insects and FAW symptoms.
5. Review suspicious samples manually.
6. Preserve aspect ratio during image preprocessing.
7. Use stratified splitting where appropriate.
8. Keep test data isolated from model training and tuning.
9. Record dataset source and applicable usage licence.

## 9. Current Status

Dataset extraction: Completed
Image integrity audit: Completed
RGB audit: Completed
Dimension audit: Completed
Exact duplicate audit: Completed
Preliminary visual screening: Completed
Expert verification: Pending
Dataset preparation: Pending
V2 training: Not started
V2 evaluation: Not started
