import os, sys, json, numpy as np, pandas as pd
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
sys.path.insert(0, os.path.dirname(__file__))
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); CACHE = os.path.join(BASE, "cache")
CLASSES = json.load(open(f"{BASE}/data/classes.json")); NC = len(CLASSES)

def load_cache():
    jobs = pd.read_csv(f"{CACHE}/jobs.csv"); n = len(jobs); SHARD = 400
    A = np.empty((n, 10, 10, 96), dtype=np.float16)
    for s in range((n + SHARD - 1) // SHARD):
        sh = np.load(f"{CACHE}/shard_{s:04d}.npy"); A[s * SHARD: s * SHARD + len(sh)] = sh
    return jobs, A

def subsets(jobs):
    ix = lambda ds, sp: np.where((jobs.dataset == ds) & (jobs.split == sp))[0]
    return {"pv_train": ix("plantvillage", "train"), "pv_val": ix("plantvillage", "val"), "pv_test": ix("plantvillage", "test"),
            "pd_train": ix("plantdoc_train", "train"), "pd_val": ix("plantdoc_train", "val"), "pd_test": ix("plantdoc_test", "test")}

def metrics(y, p):
    from sklearn.metrics import precision_recall_fscore_support, accuracy_score
    pr, rc, f1, _ = precision_recall_fscore_support(y, p, average="macro", zero_division=0)
    return dict(acc=float(accuracy_score(y, p)), precision=float(pr), recall=float(rc), f1=float(f1), n=int(len(y)))
