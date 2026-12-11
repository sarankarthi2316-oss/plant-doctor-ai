"""Run the frozen MobileNetV2 bottom (stem..blocks.4) once and cache activations (resumable)."""
import os, sys, time, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import keras
from read_pth import load_pth
from mobilenet_keras import build_parts, load_timm_weights, normalize_layer
from preprocess import load_image, to_array, augment, IMG_SIZE

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CACHE = os.path.join(BASE, "cache"); os.makedirs(CACHE, exist_ok=True)
SHARD, BUDGET = 400, float(os.environ.get("BUDGET", 255))
VIEWS = {("plantvillage", "train"): 2, ("plantdoc_train", "train"): 6}     # augmented copies for training sets
man = pd.read_csv(f"{BASE}/data/manifest.csv")
jobs = []
for i, r in man.iterrows():
    for v in range(VIEWS.get((r.dataset, r.split), 1)):
        jobs.append((i, v, r.split, r.dataset, int(r.label_idx)))
jobs = pd.DataFrame(jobs, columns=["row", "view", "split", "dataset", "label_idx"])
jobs.to_csv(f"{CACHE}/jobs.csv", index=False)
n_shards = (len(jobs) + SHARD - 1) // SHARD

bottom, top = build_parts(); load_timm_weights(bottom, top, load_pth(f"{BASE}/weights/mobilenetv2_100.pth"))
norm = normalize_layer(); 
t0 = time.time(); done = 0
for s in range(n_shards):
    f = f"{CACHE}/shard_{s:04d}.npy"
    if os.path.exists(f): continue
    if time.time() - t0 > BUDGET: break
    sub = jobs.iloc[s * SHARD:(s + 1) * SHARD]; X = []
    for _, j in sub.iterrows():
        im = load_image(man.path[j.row])
        if j.view > 0: im = augment(im, np.random.default_rng(int(j.row) * 100 + int(j.view)))
        X.append(to_array(im))
    X = np.stack(X)
    A = np.concatenate([bottom(norm(X[k:k+25]), training=False).numpy().astype(np.float16) for k in range(0, len(X), 25)])
    np.save(f + ".tmp.npy", A); os.replace(f + ".tmp.npy", f); done += 1
have = sum(os.path.exists(f"{CACHE}/shard_{s:04d}.npy") for s in range(n_shards))
print(f"shards done: {have}/{n_shards} (+{done} this call), jobs={len(jobs)}, activation shape per image={A.shape[1:] if done else '?'}, elapsed {time.time()-t0:.0f}s")
