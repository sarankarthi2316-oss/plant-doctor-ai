"""Stage 1: linear probe on frozen ImageNet features (baseline + control for the weight conversion)."""
import time, keras
from common import *
from read_pth import load_pth
from mobilenet_keras import build_parts, load_timm_weights
jobs, A = load_cache(); S = subsets(jobs); y = jobs.label_idx.values
bottom, top = build_parts(); load_timm_weights(bottom, top, load_pth(f"{BASE}/weights/mobilenetv2_100.pth"))
def feats(ix): return np.concatenate([top(A[ix[k:k+256]].astype("float32"), training=False).numpy() for k in range(0, len(ix), 256)])
t = time.time(); F = {k: feats(v) for k, v in S.items()}; print("features %.0fs" % (time.time() - t), {k: v.shape for k, v in F.items()})
np.savez_compressed(f"{CACHE}/pooled_pretrained.npz", **F)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
tr = np.concatenate([S["pv_train"], S["pd_train"]]); Xtr = np.concatenate([F["pv_train"], F["pd_train"]])
sc = StandardScaler().fit(Xtr)
clf = LogisticRegression(C=0.05, max_iter=300).fit(sc.transform(Xtr), y[tr])
for k in ["pv_val", "pv_test", "pd_val", "pd_test"]:
    print(f"LINEAR PROBE {k:8s}", {a: round(b, 4) for a, b in metrics(y[S[k]], clf.predict(sc.transform(F[k]))).items()})
# control: same probe on RANDOMLY initialised network (should be far worse if the pretrained conversion is working)
rb, rt = build_parts()
def rfeats(ix): return np.concatenate([rt(rb(np.zeros((1,160,160,3),"float32")) if False else A[ix[k:k+256]].astype("float32"), training=False).numpy() for k in range(0, len(ix), 256)])
Fr = {k: rfeats(S[k]) for k in ["pv_train", "pd_train", "pd_test"]}
Xr = np.concatenate([Fr["pv_train"], Fr["pd_train"]]); sc2 = StandardScaler().fit(Xr)
# note: random *top* on pretrained bottom -> isolates the top; also informative
clf2 = LogisticRegression(C=0.05, max_iter=300).fit(sc2.transform(Xr), y[tr])
print("CONTROL (random top layers) pd_test acc:", round(metrics(y[S["pd_test"]], clf2.predict(sc2.transform(Fr["pd_test"])))["acc"], 4))
