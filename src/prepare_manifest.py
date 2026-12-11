"""Build the dataset manifest: unified labels, near-duplicate grouping, leak-free splits."""
import os, sys, random, json, numpy as np, pandas as pd
from PIL import Image, ImageFile
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.model_selection import StratifiedGroupKFold
ImageFile.LOAD_TRUNCATED_IMAGES = True

ROOT = "/home/claude/data"
PV = f"{ROOT}/PlantVillage-Dataset/raw/color"
PD = f"{ROOT}/PlantDoc-Dataset"
OUT = "/home/claude/plantdoctor/data"; os.makedirs(OUT, exist_ok=True)
PER_CLASS, SEED, T = 300, 42, int(os.environ.get("DUP_T", 30))   # T = max Hamming distance (of 272 bits) to call two images duplicates
random.seed(SEED); np.random.seed(SEED)

PD2PV = {
 "Apple Scab Leaf": "Apple___Apple_scab", "Apple leaf": "Apple___healthy", "Apple rust leaf": "Apple___Cedar_apple_rust",
 "Bell_pepper leaf": "Pepper,_bell___healthy", "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
 "Blueberry leaf": "Blueberry___healthy", "Cherry leaf": "Cherry_(including_sour)___healthy",
 "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot", "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
 "Corn rust leaf": "Corn_(maize)___Common_rust_", "Peach leaf": "Peach___healthy",
 "Potato leaf early blight": "Potato___Early_blight", "Potato leaf late blight": "Potato___Late_blight",
 "Raspberry leaf": "Raspberry___healthy", "Soyabean leaf": "Soybean___healthy", "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
 "Strawberry leaf": "Strawberry___healthy", "Tomato Early blight leaf": "Tomato___Early_blight",
 "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot", "Tomato leaf": "Tomato___healthy",
 "Tomato leaf bacterial spot": "Tomato___Bacterial_spot", "Tomato leaf late blight": "Tomato___Late_blight",
 "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus", "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
 "Tomato mold leaf": "Tomato___Leaf_Mold", "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
 "grape leaf": "Grape___healthy", "grape leaf black rot": "Grape___Black_rot",
}
CLASSES = sorted(os.listdir(PV))
assert set(PD2PV.values()) <= set(CLASSES), set(PD2PV.values()) - set(CLASSES)

def hash_bits(path):
    """272-bit dHash for each of the 8 flips/rotations -> (8, 272) array of +-1."""
    im = Image.open(path); im.draft("L", (64, 64))
    g = np.asarray(im.convert("L").resize((17, 17), Image.BILINEAR), dtype=np.float32)
    out = []
    for k in range(4):
        r = np.rot90(g, k)
        for v in (r, np.fliplr(r)):
            out.append(np.where((v[:, 1:] > v[:, :-1]).ravel(), 1, -1).astype(np.int16))
    return np.stack(out)

def min_dist(A_bits, B_bits):
    """min Hamming distance between A[i] (identity) and any of B[j]'s 8 variants -> (nA, nB)."""
    nB = len(B_bits); L = A_bits.shape[-1]
    D = A_bits[:, 0, :] @ B_bits.reshape(nB * 8, L).T
    return ((L - D) / 2).reshape(len(A_bits), nB, 8).min(axis=2)

def group_ids(bits):
    D = min_dist(bits, bits); np.fill_diagonal(D, 999)
    adj = coo_matrix(np.minimum(D, D.T) <= T)
    return connected_components(adj, directed=False)[1], D.min(axis=1)

rows = []
# ---------- PlantVillage subset ----------
pv_nn = []
for ci, c in enumerate(CLASSES):
    files = sorted(os.listdir(f"{PV}/{c}")); random.shuffle(files); files = files[:PER_CLASS]
    paths = [f"{PV}/{c}/{f}" for f in files]
    bits = np.stack([hash_bits(p) for p in paths])
    g, nn = group_ids(bits); pv_nn += nn.tolist()
    for p, gi in zip(paths, g): rows.append(dict(path=p, dataset="plantvillage", label=c, group=f"pv|{c}|{gi}"))
    print(f"PV {ci+1}/{len(CLASSES)} {c}: {len(paths)} imgs -> {len(set(g))} groups", flush=True)
# ---------- PlantDoc ----------
def pd_items(split):
    items = []
    for c in sorted(os.listdir(f"{PD}/{split}")):
        for f in sorted(os.listdir(f"{PD}/{split}/{c}")):
            if f.lower().endswith((".jpg", ".jpeg", ".png")): items.append((f"{PD}/{split}/{c}/{f}", PD2PV[c]))
    return items
tr, te = pd_items("train"), pd_items("test")
tr_bits = np.stack([hash_bits(p) for p, _ in tr]); te_bits = np.stack([hash_bits(p) for p, _ in te])
leak = (min_dist(te_bits, tr_bits) <= T)             # (n_test, n_train)
drop = set(np.where(leak.any(axis=0))[0].tolist())
print(f"PlantDoc: {len(tr)} train, {len(te)} test; removing {len(drop)} train images that near-duplicate a test image")
keep = [i for i in range(len(tr)) if i not in drop]
g_tr, _ = group_ids(tr_bits[keep])
for k, gi in zip(keep, g_tr): rows.append(dict(path=tr[k][0], dataset="plantdoc_train", label=tr[k][1], group=f"pdtr|{gi}"))
g_te, _ = group_ids(te_bits)
for (p, c), gi in zip(te, g_te): rows.append(dict(path=p, dataset="plantdoc_test", label=c, group=f"pdte|{gi}", split="test"))
df = pd.DataFrame(rows); df["split"] = df.get("split")
# ---------- group-aware stratified splits ----------
def assign(sub, n_splits, names):
    y = sub["label"].values; g = sub["group"].values
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    sp = np.empty(len(sub), dtype=object)
    for fold, (_, idx) in enumerate(skf.split(np.zeros(len(sub)), y, g)): sp[idx] = names[fold]
    return sp
m = df.dataset == "plantvillage"
df.loc[m, "split"] = assign(df[m], 6, ["test", "val", "train", "train", "train", "train"])
m = df.dataset == "plantdoc_train"
df.loc[m, "split"] = assign(df[m], 5, ["val", "train", "train", "train", "train"])
# sanity: no group spans two splits
chk = df.groupby("group")["split"].nunique(); assert (chk == 1).all(), "group leakage!"
df["label_idx"] = df.label.map({c: i for i, c in enumerate(CLASSES)})
df.to_csv(f"{OUT}/manifest.csv", index=False)
json.dump(CLASSES, open(f"{OUT}/classes.json", "w"), indent=1)
print("\nNearest-neighbour distance quantiles (PV, bits of 272):", np.percentile(pv_nn, [1, 5, 25, 50, 75]).round(1).tolist())
print(df.groupby(["dataset", "split"]).size().unstack(fill_value=0))
print("max group size:", df.groupby("group").size().max(), "| groups with >1 image:", int((df.groupby("group").size() > 1).sum()))
