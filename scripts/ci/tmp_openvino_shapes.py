"""Temporary measurement: dynamic or fixed input sizes with OpenVINO."""
import statistics as st, sys, time
from pathlib import Path
import numpy as np, onnxruntime as ort
print(ort.__version__, ort.get_available_providers())
root = Path(sys.argv[1]); rng = np.random.default_rng(0)
small = rng.random((20, 20), dtype=np.float32)
def image(n):
    k = -(-n // 20); return np.tile(np.kron(small, np.ones((k, k), np.float32))[:n, :n], (1, 3, 1, 1)) * 2 - 1
for name, size, dims in (("det_10g.onnx", 640, {"?": 640}), ("w600k_r50.onnx", 112, {"None": 1})):
    path = str(next(root.rglob(name))); x = image(size).astype(np.float32); sess = {}
    for kind in ("dynamic", "fixed", "CPU"):
        so = ort.SessionOptions(); so.log_severity_level = 3
        if kind == "fixed":
            for k, v in dims.items(): so.add_free_dimension_override_by_name(k, v)
        prov = ["CPUExecutionProvider"] if kind == "CPU" else [("OpenVINOExecutionProvider", {"device_type": "CPU"}), "CPUExecutionProvider"]
        t = time.perf_counter(); s = ort.InferenceSession(path, so, providers=prov); s.run(None, {s.get_inputs()[0].name: x})
        sess[kind] = s; print(f"{name} {kind}: ready in {time.perf_counter() - t:.1f}s {s.get_providers()[0]} {s.get_inputs()[0].shape}")
    n = sess["CPU"].get_inputs()[0].name; T = {k: [] for k in sess}; O = {}
    for _ in range(5):
        for k, s in sess.items():
            t = time.perf_counter()
            for _ in range(4): O[k] = s.run(None, {n: x})
            T[k].append((time.perf_counter() - t) / 4 * 1000)
    for k, v in T.items():
        a = np.concatenate([o.ravel() for o in O[k]]); b = np.concatenate([o.ravel() for o in O["CPU"]])
        print(f"  {k:8} {st.median(v):.0f} ms [{min(v):.0f}-{max(v):.0f}] similarity {float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))):.6f}")
