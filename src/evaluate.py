"""Evaluate the trained Plant Doctor AI model on the bundled test set.

Read-only: loads weights/mobilenetv2_100.pth + models/top_best.weights.h5, runs inference, writes reports.
It never trains and never writes to the models/ folder.

Usage (from the project root):
    python src/evaluate.py                    # full evaluation
    python src/evaluate.py --limit 50         # quick smoke test (first 50 images per dataset)
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import keras
from keras import layers
from read_pth import load_pth
from mobilenet_keras import build_parts, load_timm_weights, normalize_layer
from preprocess import load_image, to_array
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report)

def build_model(ckpt):
    bottom, top = build_parts()
    load_timm_weights(bottom, top, load_pth(str(ROOT / "weights" / "mobilenetv2_100.pth")))
    def freeze_bn(m):
        for l in m.layers:
            if isinstance(l, keras.Model): freeze_bn(l)
            elif isinstance(l, layers.BatchNormalization): l.trainable = False
    freeze_bn(top)
    classes = json.load(open(ROOT / "data" / "classes.json"))
    head = keras.Sequential([top, layers.Dropout(0.3, name="drop"), layers.Dense(len(classes), name="classifier")], name="top_model")
    head.load_weights(str(ckpt))
    return bottom, head, normalize_layer(), classes

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""): h.update(chunk)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=str(ROOT / "models" / "top_best.weights.h5"))
    ap.add_argument("--manifest", default=str(ROOT / "test_data" / "test_manifest.csv"))
    ap.add_argument("--out", default=str(ROOT / "reports"))
    ap.add_argument("--limit", type=int, default=0, help="max images per dataset (0 = all)")
    ap.add_argument("--batch", type=int, default=25)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    print("checkpoint:", a.checkpoint); print("sha256    :", sha256(a.checkpoint))
    bottom, head, norm, classes = build_model(a.checkpoint)
    man = pd.read_csv(a.manifest); results = {}
    for ds, sub in man.groupby("dataset"):
        if a.limit: sub = sub.sample(min(a.limit, len(sub)), random_state=0) if a.limit < len(sub) else sub
        y = sub.label_idx.values; probs = []; t_infer = 0.0
        paths = [str(Path(a.manifest).parent / f) for f in sub.file]
        for k in range(0, len(paths), a.batch):
            X = np.stack([to_array(load_image(p)) for p in paths[k:k + a.batch]])
            t = time.perf_counter()
            logits = head(bottom(norm(X), training=False), training=False).numpy()
            t_infer += time.perf_counter() - t
            e = np.exp(logits - logits.max(1, keepdims=True)); probs.append(e / e.sum(1, keepdims=True))
        P = np.concatenate(probs); pred = P.argmax(1)
        pr, rc, f1, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
        wpr, wrc, wf1, _ = precision_recall_fscore_support(y, pred, average="weighted", zero_division=0)
        res = dict(n_images=int(len(y)), accuracy=float(accuracy_score(y, pred)), macro_precision=float(pr), macro_recall=float(rc),
                   macro_f1=float(f1), weighted_f1=float(wf1), mean_confidence=float(P.max(1).mean()),
                   model_inference_ms_per_image=round(1000 * t_infer / len(y), 2))
        results[ds] = res
        print(f"\n=== {ds} ===  " + "  ".join(f"{k}={v}" for k, v in res.items()))
        labels = sorted(set(y) | set(pred))
        cm = confusion_matrix(y, pred, labels=list(range(len(classes))))
        pd.DataFrame(cm, index=classes, columns=classes).to_csv(out / f"confusion_matrix_{ds}.csv")
        rep = classification_report(y, pred, labels=labels, target_names=[classes[i] for i in labels], output_dict=True, zero_division=0)
        pd.DataFrame(rep).T.to_csv(out / f"per_class_report_{ds}.csv")
        pd.DataFrame(dict(file=sub.file.values, true=[classes[i] for i in y], predicted=[classes[i] for i in pred],
                          confidence=P.max(1).round(4), correct=(pred == y))).to_csv(out / f"predictions_{ds}.csv", index=False)
    results["_meta"] = dict(checkpoint=os.path.basename(a.checkpoint), checkpoint_sha256=sha256(a.checkpoint), limit=a.limit,
                            note="Uncalibrated softmax confidences; no Uncertain threshold applied.")
    json.dump(results, open(out / ("test_results_smoke.json" if a.limit else "test_results.json"), "w"), indent=2)
    print("\nReports written to", out)

if __name__ == "__main__":
    main()
