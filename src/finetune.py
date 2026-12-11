"""Stage 2: fine-tune blocks.5-6 + head conv + classifier on cached bottom activations (resumable)."""
import time, math, keras
from keras import layers
from common import *
from read_pth import load_pth
from mobilenet_keras import build_parts, load_timm_weights
EPOCHS, BS, LR, BUDGET = int(os.environ.get("EPOCHS", 10)), 128, 3e-4, float(os.environ.get("BUDGET", 240))
os.makedirs(f"{BASE}/models", exist_ok=True); os.makedirs(f"{BASE}/reports", exist_ok=True)
STATE = f"{BASE}/models/ft_state.json"; LAST = f"{BASE}/models/ft_last.weights.h5"; BEST = f"{BASE}/models/top_best.weights.h5"
t0 = time.time()
jobs, A = load_cache(); S = subsets(jobs); y = jobs.label_idx.values
bottom, top = build_parts(); load_timm_weights(bottom, top, load_pth(f"{BASE}/weights/mobilenetv2_100.pth"))
def set_bn_frozen(m):
    for l in m.layers:
        if isinstance(l, keras.Model): set_bn_frozen(l)
        elif isinstance(l, layers.BatchNormalization): l.trainable = False
set_bn_frozen(top)
model = keras.Sequential([top, layers.Dropout(0.3, name="drop"), layers.Dense(NC, name="classifier")], name="top_model")
opt = keras.optimizers.AdamW(learning_rate=LR, weight_decay=1e-4)
loss_fn = keras.losses.CategoricalCrossentropy(label_smoothing=0.1, from_logits=True)
model.compile(optimizer=opt, loss=loss_fn)
st = json.load(open(STATE)) if os.path.exists(STATE) else dict(epoch=0, best=-1, log=[])
if st["epoch"] > 0:
    model.load_weights(LAST)
    # rebuild optimizer slots by one zero-lr step so resumed training is stable
tr = np.concatenate([S["pv_train"], S["pd_train"]])
cnt = np.bincount(y[tr], minlength=NC).astype(float); cw = (len(tr) / (NC * np.maximum(cnt, 1))) ** 0.5
sw_all = cw[y[tr]]; sw_all = sw_all / sw_all.mean()
def predict(ix):
    return np.concatenate([model(A[ix[k:k+256]].astype("float32"), training=False).numpy() for k in range(0, len(ix), 256)])
print(f"setup {time.time()-t0:.0f}s; resuming at epoch {st['epoch']}/{EPOCHS}; train samples={len(tr)}", flush=True)
while st["epoch"] < EPOCHS and time.time() - t0 < BUDGET:
    ep = st["epoch"]; e0 = time.time()
    opt.learning_rate.assign(LR * (0.5 * (1 + math.cos(math.pi * ep / EPOCHS))) * min(1.0, (ep + 1) / 1.5))
    rng = np.random.default_rng(1000 + ep); perm = rng.permutation(len(tr)); losses = []
    for k in range(0, len(perm) - BS + 1, BS):
        b = perm[k:k+BS]; xb = A[tr[b]].astype("float32"); yb = keras.utils.to_categorical(y[tr[b]], NC)
        losses.append(float(model.train_on_batch(xb, yb, sample_weight=sw_all[b])))
    rec = dict(epoch=ep + 1, loss=float(np.mean(losses)), secs=round(time.time() - e0))
    for name in ["pd_val", "pv_val"]:
        rec[name] = metrics(y[S[name]], predict(S[name]).argmax(1))
    score = 0.7 * rec["pd_val"]["f1"] + 0.3 * rec["pv_val"]["f1"]; rec["score"] = score
    if score > st["best"]: st["best"] = score; model.save_weights(BEST); rec["best"] = True
    st["epoch"] = ep + 1; st["log"].append(rec); model.save_weights(LAST); json.dump(st, open(STATE, "w"), indent=1)
    print(f"epoch {ep+1}/{EPOCHS} loss={rec['loss']:.3f} pd_val acc={rec['pd_val']['acc']:.3f} f1={rec['pd_val']['f1']:.3f} | pv_val acc={rec['pv_val']['acc']:.3f} | {rec['secs']}s {'*best*' if rec.get('best') else ''}", flush=True)
print("done" if st["epoch"] >= EPOCHS else "paused; re-run to continue")
