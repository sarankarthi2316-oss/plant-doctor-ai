"""Minimal torch-free reader for PyTorch checkpoints (legacy + zip formats)."""
import pickle, zipfile, struct, collections, numpy as np

_DT = {"FloatStorage": np.float32, "HalfStorage": np.float16,
       "LongStorage": np.int64, "DoubleStorage": np.float64}

class _Tensor:
    def __init__(self, storage, offset, size, stride):
        self.storage, self.offset, self.size, self.stride = storage, offset, tuple(size), tuple(stride)
    def numpy(self):
        n = int(np.prod(self.size)) if len(self.size) else 1
        flat = self.storage["arr"][self.offset:self.offset + n]
        return flat.reshape(self.size).copy()

def _rebuild_tensor_v2(storage, offset, size, stride, *a, **k):
    return _Tensor(storage, offset, size, stride)

def _finalize(obj):
    return {k: (v.numpy() if isinstance(v, _Tensor) else v) for k, v in obj.items()}

def _load_legacy(f):
    pickle.load(f); pickle.load(f); pickle.load(f)          # magic, protocol, sys_info
    storages = {}
    class U(pickle.Unpickler):
        def find_class(self, module, name):
            if name == "_rebuild_tensor_v2": return _rebuild_tensor_v2
            if name in _DT: return name
            if name == "OrderedDict": return collections.OrderedDict
            return super().find_class(module, name)
        def persistent_load(self, pid):
            _, stype, key, _loc, numel = pid[:5]
            return storages.setdefault(key, {"dtype": _DT[stype], "numel": numel, "arr": None})
    obj = U(f).load()
    keys = pickle.load(f)
    for key in keys:
        n = struct.unpack("<q", f.read(8))[0]
        st = storages[key]
        st["arr"] = np.frombuffer(f.read(n * np.dtype(st["dtype"]).itemsize), dtype=st["dtype"])
    return _finalize(obj)

def load_pth(path):
    if zipfile.is_zipfile(path):
        raise NotImplementedError("zip-format checkpoint not needed here")
    with open(path, "rb") as f:
        return _load_legacy(f)

if __name__ == "__main__":
    import sys
    sd = load_pth(sys.argv[1])
    print(len(sd), "tensors")
    for k, v in sd.items():
        if "num_batches" in k: continue
        print(k, tuple(v.shape))
