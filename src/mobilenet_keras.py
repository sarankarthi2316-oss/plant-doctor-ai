"""MobileNetV2 (alpha=1.0) in Keras, loadable with timm/PyTorch ImageNet weights.

Layout follows timm `mobilenetv2_100` so the PyTorch checkpoint can be converted
tensor-by-tensor. Padding is symmetric (PyTorch convention) rather than TF-"same".
Split into `bottom` (stem..blocks.4) and `top` (blocks.5..head) so the top part can be
fine-tuned on cached bottom activations (cheap on CPU).
"""
import numpy as np
import keras
from keras import layers

MEAN = np.array([0.485, 0.456, 0.406], dtype="float32")
STD = np.array([0.229, 0.224, 0.225], dtype="float32")
EPS = 1e-5
# (out_channels, repeats, first_stride) for timm blocks.1 .. blocks.6 ; expansion 6
STAGES = [(24, 2, 2), (32, 3, 2), (64, 4, 2), (96, 3, 1), (160, 3, 2), (320, 1, 1)]

def _n(s): return s.replace(".", "_")

def _conv(x, f, k, s, name):
    if s == 2 and k == 3:
        x = layers.ZeroPadding2D(1, name=_n(name) + "_pad")(x); pad = "valid"
    else:
        pad = "same"
    return layers.Conv2D(f, k, strides=s, padding=pad, use_bias=False, name=_n(name))(x)

def _dw(x, k, s, name):
    if s == 2:
        x = layers.ZeroPadding2D(1, name=_n(name) + "_pad")(x); pad = "valid"
    else:
        pad = "same"
    return layers.DepthwiseConv2D(k, strides=s, padding=pad, use_bias=False, name=_n(name))(x)

def _bn(x, name): return layers.BatchNormalization(epsilon=EPS, name=_n(name))(x)
def _act(x, name): return layers.ReLU(6.0, name=_n(name))(x)

def _block(in_ch, out_ch, stride, expand, name, first=False):
    inp = layers.Input((None, None, in_ch))
    if first:  # depthwise-separable block (blocks.0.0)
        x = _act(_bn(_dw(inp, 3, stride, f"{name}.conv_dw"), f"{name}.bn1"), f"{name}.act1")
        x = _bn(_conv(x, out_ch, 1, 1, f"{name}.conv_pw"), f"{name}.bn2")
    else:
        mid = in_ch * expand
        x = _act(_bn(_conv(inp, mid, 1, 1, f"{name}.conv_pw"), f"{name}.bn1"), f"{name}.act1")
        x = _act(_bn(_dw(x, 3, stride, f"{name}.conv_dw"), f"{name}.bn2"), f"{name}.act2")
        x = _bn(_conv(x, out_ch, 1, 1, f"{name}.conv_pwl"), f"{name}.bn3")
    if stride == 1 and in_ch == out_ch:
        x = layers.Add(name=_n(name) + "_add")([inp, x])
    return keras.Model(inp, x, name=_n(name))

def build_parts(n_classes=None, dropout=0.2):
    stem_in = layers.Input((None, None, 3))
    x = _act(_bn(_conv(stem_in, 32, 3, 2, "conv_stem"), "bn1"), "act1")
    stem = keras.Model(stem_in, x, name="stem")
    blocks = [[_block(32, 16, 1, 1, "blocks.0.0", first=True)]]
    ch = 16
    for si, (c, n, s) in enumerate(STAGES, start=1):
        stage = []
        for bi in range(n):
            stage.append(_block(ch, c, s if bi == 0 else 1, 6, f"blocks.{si}.{bi}"))
            ch = c
        blocks.append(stage)
    bottom = keras.Sequential([stem] + [b for st in blocks[:5] for b in st], name="bottom")   # stem + blocks.0-4
    top_layers = [b for st in blocks[5:] for b in st]                                          # blocks.5-6
    hin = layers.Input((None, None, 320))
    h = _act(_bn(_conv(hin, 1280, 1, 1, "conv_head"), "bn2"), "act2")
    head = keras.Model(hin, h, name="head_conv")
    top = keras.Sequential(top_layers + [head, layers.GlobalAveragePooling2D(name="gap")], name="top_features")
    return bottom, top

def normalize_layer():
    return layers.Normalization(mean=MEAN * 255.0, variance=(STD * 255.0) ** 2, name="imagenet_norm")

def _all_layers(model):
    for l in model.layers:
        if isinstance(l, keras.Model):
            yield from _all_layers(l)
        else:
            yield l

def load_timm_weights(bottom, top, sd):
    by_name = {l.name: l for l in list(_all_layers(bottom)) + list(_all_layers(top))}
    n_set = 0
    def setbn(prefix, name):
        nonlocal n_set
        by_name[_n(name)].set_weights([sd[f"{prefix}.weight"], sd[f"{prefix}.bias"],
                                       sd[f"{prefix}.running_mean"], sd[f"{prefix}.running_var"]]); n_set += 1
    def setconv(key, name, dw=False):
        nonlocal n_set
        w = sd[key]
        w = w.transpose(2, 3, 0, 1) if dw else w.transpose(2, 3, 1, 0)
        by_name[_n(name)].set_weights([w]); n_set += 1
    setconv("conv_stem.weight", "conv_stem"); setbn("bn1", "bn1")
    setbn("bn1", "bn1")
    for key in sd:
        if key.startswith("blocks.") and key.endswith("conv_dw.weight"):
            p = key[: -len(".conv_dw.weight")]
            setconv(key, f"{p}.conv_dw", dw=True)
        elif key.startswith("blocks.") and key.endswith((".conv_pw.weight", ".conv_pwl.weight")):
            setconv(key, key[: -len(".weight")])
        elif key.startswith("blocks.") and key.endswith(".running_var"):
            setbn(key[: -len(".running_var")], key[: -len(".running_var")])
    setconv("conv_head.weight", "conv_head"); setbn("bn2", "bn2")
    return n_set
