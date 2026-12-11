# Plant Doctor AI - model package (evaluation build)

Plant-leaf disease classifier (38 classes, 14 crops) built on MobileNetV2 transfer learning.
This package contains the trained model, source code, class labels and a bundled test set so the
model can be evaluated on another machine **without retraining**.

## Status (please read)
- This is a **work-in-progress model**, not a finished product. Fine-tuning completed **9 of 10 planned epochs**;
  `models/top_best.weights.h5` is the best checkpoint (epoch 9). `models/ft_last.weights.h5` is identical in epoch (9).
- Validation results logged during training are in `models/ft_state.json` (PlantDoc-val accuracy ~63%, PlantVillage-val ~97%).
- **Test-set evaluation is what `src/evaluate.py` produces; no final test numbers are claimed in this README.**
- **Not done yet:** confidence calibration / "Uncertain" threshold, final packaged single-file model,
  Flask backend, MySQL integration, React frontend, nutrient-deficiency module.
- Supported crops only: apple, blueberry, cherry, corn, grape, orange, peach, bell pepper, potato, raspberry,
  soybean, squash, strawberry, tomato. **No rice, wheat, cotton, sugarcane, etc.** Predictions are AI suggestions, not diagnoses.

## Quick start (Windows)
Python 3.10-3.12 (64-bit) recommended.
```bat
cd plantdoctor
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python src\evaluate.py --limit 40      :: quick smoke test
python src\evaluate.py                 :: full evaluation (~2,100 images, a few minutes on CPU)
```
Outputs go to `reports\`: `test_results.json`, `confusion_matrix_<set>.csv`, `per_class_report_<set>.csv`, `predictions_<set>.csv`.

Verify the checkpoint was not altered (should match `CHECKSUMS.sha256`):
```bat
certutil -hashfile models\top_best.weights.h5 SHA256
```

## Test sets (`test_data/`)
| Set | Images | What it is |
|---|---|---|
| `plantvillage_test` | 1,871 | Held-out PlantVillage images (lab-style photos), group-aware split, ~in-distribution |
| `plantdoc_test` | 236 | Official PlantDoc test split (real field photos) - the more honest real-world measure |

`test_data/test_manifest.csv` lists file, dataset, label and label index. PlantDoc training images that near-duplicated
a test image were removed from training. Caveat: PlantVillage has no leaf IDs, so a different photo of the same physical
leaf could still occur across its train/test split; treat PlantVillage numbers as optimistic.
To test your own images, add rows to the manifest (`file` relative to `test_data/`, a `dataset` name, `label`, `label_idx` matching `data/classes.json`).

## Model
- `src/mobilenet_keras.py` - MobileNetV2 (alpha 1.0), 160x160 input, split into **bottom** (stem..blocks.4, frozen ImageNet weights)
  and **top** (blocks.5-6, head conv, GAP; fine-tuned) + Dropout(0.3) + Dense(38).
- ImageNet weights: `weights/mobilenetv2_100.pth` (timm `mobilenetv2_100_ra-b33bc2c4`), read by `src/read_pth.py` (no PyTorch needed).
  **The checkpoint holds only the fine-tuned top part; the frozen bottom comes from this .pth file - keep both.**
- `src/preprocess.py` - the exact preprocessing (PIL bilinear squash-resize to 160x160; ImageNet normalisation is inside the model).
  Any future backend must reuse it.
- Class labels: `data/classes.json` (38 names, index = model output).

## Layout
```
config.json  requirements.txt  CHECKSUMS.sha256  README.md
src/        model, preprocessing, evaluate.py, training/extraction scripts
models/     top_best.weights.h5 (best), ft_last.weights.h5, ft_state.json (training log)
weights/    mobilenetv2_100.pth (ImageNet backbone weights)
data/       classes.json, manifest.csv (split manifest; paths inside are from the original Linux sandbox)
test_data/  images + test_manifest.csv
reports/    evaluation outputs (written by evaluate.py)
```

## Re-training (optional, not needed for evaluation)
Not included: the raw datasets (PlantVillage: github.com/spMohanty/PlantVillage-Dataset, PlantDoc: github.com/pratikkayal/PlantDoc-Dataset)
and the 640 MB activation cache. Order: `prepare_manifest.py` (edit `ROOT` at the top to your dataset path) -> `extract_features.py`
-> `probe.py` (baseline) -> `finetune.py` (resumable). Do not run `finetune.py` in this folder unless you want to overwrite
`models/top_best.weights.h5` - copy the folder first.
