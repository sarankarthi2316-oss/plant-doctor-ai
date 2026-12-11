"""Shared image preprocessing (used by training AND the Flask backend, so they never diverge)."""
import io, numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = False
IMG_SIZE = 160

def load_image(src, size=IMG_SIZE):
    """path or bytes -> PIL RGB (JPEG draft-mode shortcut for very large photos)."""
    im = Image.open(io.BytesIO(src) if isinstance(src, (bytes, bytearray)) else src)
    if im.format == "JPEG":
        im.draft("RGB", (size * 2, size * 2))
    return im.convert("RGB")

def to_array(im, size=IMG_SIZE):
    """Squash-resize to size x size, float32 0..255, shape (size, size, 3)."""
    return np.asarray(im.resize((size, size), Image.BILINEAR), dtype=np.float32)

def augment(im, rng):
    """Field-photo style augmentation (no hue shift: colour is diagnostic)."""
    w, h = im.size
    scale, ratio = rng.uniform(0.55, 1.0), np.exp(rng.uniform(np.log(0.75), np.log(1.33)))
    cw, ch = int(min(w, w * np.sqrt(scale * ratio))), int(min(h, h * np.sqrt(scale / ratio)))
    x0, y0 = rng.integers(0, w - cw + 1), rng.integers(0, h - ch + 1)
    im = im.crop((x0, y0, x0 + cw, y0 + ch))
    if rng.random() < 0.5: im = im.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.3: im = im.transpose(Image.FLIP_TOP_BOTTOM)
    im = im.rotate(float(rng.uniform(-30, 30)), resample=Image.BILINEAR, fillcolor=(114, 114, 114))
    for enh in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
        im = enh(im).enhance(float(rng.uniform(0.7, 1.3)))
    if rng.random() < 0.2: im = im.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.4, 1.4))))
    return im
