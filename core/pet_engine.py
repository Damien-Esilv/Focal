"""Cross-platform ONNX animal detection (MegaDetector v6) + individual Pet Re-ID + HSV collar signature."""
from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger("focal")

from core import gpu_guard
from core.config import CACHE_DIR, DEFAULT_PET_REID_VARIANT
from core.face_engine import (
    FaceEngine,
    load_person_ref_embeddings,
    resolve_person_references,
    save_person_ref_embeddings,
)
from core.hardware import (
    build_benchmark_fingerprint,
    build_session_options,
    detect_hardware_profile,
    get_provider_options,
    load_cached_dml_benchmark,
    provider_label,
)
from core.model_hub import (
    PET_DETECTOR_ID,
    PET_REID_BASE_ID,
    PET_REID_SMALL_ID,
    get_model_specs,
    is_model_installed,
    model_manager,
    pet_reid_id_for_variant,
)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

COLLAR_DIM = 24


def extract_collar_signature(crop_bgr: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Extract a 24-d L2-normalized HSV signature from the neck/chest zone of an animal crop
    to distinguish identical-breed pets by bright collars/harnesses/bandanas while ignoring
    neutral fur tones (white/black/brown/grey). Returns (hist_24, saturated_fraction).
    """
    if crop_bgr is None or crop_bgr.size == 0:
        return np.zeros(COLLAR_DIM, dtype=np.float32), 0.0
    h, w = crop_bgr.shape[:2]
    if h < 12 or w < 12:
        return np.zeros(COLLAR_DIM, dtype=np.float32), 0.0

    y1, y2 = int(h * 0.35), max(int(h * 0.72), int(h * 0.35) + 2)
    x1, x2 = int(w * 0.22), max(int(w * 0.78), int(w * 0.22) + 2)
    neck = crop_bgr[y1:y2, x1:x2]
    if neck.size == 0:
        return np.zeros(COLLAR_DIM, dtype=np.float32), 0.0

    if max(neck.shape[:2]) > 96:
        neck = cv2.resize(neck, (96, 96), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(neck, cv2.COLOR_BGR2HSV)
    hue = hsv[:, :, 0]
    sat = hsv[:, :, 1]
    val = hsv[:, :, 2]

    mask = (sat >= 150) & (val >= 60)
    strength = float(np.mean(mask))
    if not np.any(mask):
        return np.zeros(COLLAR_DIM, dtype=np.float32), 0.0

    # 18 circular hue bins (10 degrees each in OpenCV 0..179)
    h_vals = hue[mask].astype(np.float32)
    h_bins = np.histogram(h_vals, bins=18, range=(0.0, 180.0))[0].astype(np.float32)
    # Circular smoothing [0.15, 0.70, 0.15] for robustness to lighting shifts
    h_smooth = 0.70 * h_bins + 0.15 * np.roll(h_bins, 1) + 0.15 * np.roll(h_bins, -1)

    # 6 value/saturation bins weighted low so collar hue dominates over shared brightness
    s_vals = sat[mask].astype(np.float32)
    v_vals = val[mask].astype(np.float32)
    sv_bins = np.concatenate([
        np.histogram(s_vals, bins=3, range=(150.0, 256.0))[0].astype(np.float32),
        np.histogram(v_vals, bins=3, range=(60.0, 256.0))[0].astype(np.float32),
    ]) * 0.12

    vec = np.concatenate([h_smooth, sv_bins]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec, round(strength, 4)


def _letterbox(bgr: np.ndarray, size: int = 640) -> tuple[np.ndarray, float, int, int]:
    h, w = bgr.shape[:2]
    scale = min(size / max(w, 1), size / max(h, 1))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    pad_x = (size - nw) // 2
    pad_y = (size - nh) // 2
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
    return canvas, scale, pad_x, pad_y


def _square_pad_crop(bgr: np.ndarray, bbox: list[float], pad_ratio: float = 0.06, out_size: int = 224) -> tuple[np.ndarray, np.ndarray]:
    """Crop bbox with slight context margin, pad to square without distortion, and resize."""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw = max(1.0, x2 - x1)
    bh = max(1.0, y2 - y1)
    px = bw * pad_ratio
    py = bh * pad_ratio
    cx1 = max(0, int(round(x1 - px)))
    cy1 = max(0, int(round(y1 - py)))
    cx2 = min(w, int(round(x2 + px)))
    cy2 = min(h, int(round(y2 + py)))
    if cx2 <= cx1 or cy2 <= cy1:
        crop = bgr
    else:
        crop = bgr[cy1:cy2, cx1:cx2]

    ch, cw = crop.shape[:2]
    side = max(ch, cw, 1)
    sq = np.full((side, side, 3), 114, dtype=np.uint8)
    ox = (side - cw) // 2
    oy = (side - ch) // 2
    sq[oy : oy + ch, ox : ox + cw] = crop
    resized = cv2.resize(sq, (out_size, out_size), interpolation=cv2.INTER_LINEAR)
    return resized, crop


def decode_yolo_animal_detections(
    raw_out: np.ndarray,
    img_w: int,
    img_h: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    *,
    input_size: int = 640,
    animal_class_id: int = 0,
    conf_thresh: float = 0.38,
    nms_thresh: float = 0.45,
) -> list[dict[str, Any]]:
    """
    Parse YOLO / MegaDetector ONNX outputs across (1, 4+C, N), (1, N, 6), and (1, N, 5+C) layouts.
    Returns detections sorted by area * score descending.
    """
    arr = np.asarray(raw_out, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2 or arr.size == 0:
        return []

    boxes_xywh: list[list[float]] = []
    scores: list[float] = []

    if arr.shape[1] == 6 and arr.shape[0] <= 1000:
        # Post-NMS layout: [x1, y1, x2, y2, conf, cls]
        coord_scale = float(input_size) if float(np.max(arr[:, :4])) <= 2.0 else 1.0
        for row in arr:
            conf = float(row[4])
            cls_id = int(round(float(row[5])))
            if cls_id != animal_class_id or conf < conf_thresh:
                continue
            x1 = (float(row[0]) * coord_scale - pad_x) / scale
            y1 = (float(row[1]) * coord_scale - pad_y) / scale
            x2 = (float(row[2]) * coord_scale - pad_x) / scale
            y2 = (float(row[3]) * coord_scale - pad_y) / scale
            x1 = max(0.0, min(float(img_w), x1))
            y1 = max(0.0, min(float(img_h), y1))
            x2 = max(0.0, min(float(img_w), x2))
            y2 = max(0.0, min(float(img_h), y2))
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
                scores.append(conf)
    else:
        # Transpose (4+C, N) -> (N, 4+C) when needed
        if (arr.shape[0] < arr.shape[1] and arr.shape[0] <= 16) or (
            arr.shape[0] in (7, 8) and arr.shape[1] not in (7, 8)
        ):
            arr = arr.T
        ncols = arr.shape[1]
        if ncols < 5:
            return []

        has_objectness = ncols == 8  # YOLOv5/MDv5: [cx, cy, w, h, obj, c0, c1, c2]
        if has_objectness:
            cls_scores = arr[:, 5:] * arr[:, 4:5]
        else:
            cls_scores = arr[:, 4:]

        if cls_scores.shape[1] <= animal_class_id:
            return []
        best_cls = np.argmax(cls_scores, axis=1)
        animal_scores = cls_scores[:, animal_class_id]
        keep_mask = (best_cls == animal_class_id) & (animal_scores >= conf_thresh)
        cand = arr[keep_mask]
        cand_scores = animal_scores[keep_mask]
        if cand.shape[0] == 0:
            return []

        coord_scale = float(input_size) if float(np.max(cand[:, :4])) <= 2.0 else 1.0
        for row, conf in zip(cand, cand_scores):
            cx = float(row[0]) * coord_scale
            cy = float(row[1]) * coord_scale
            bw = float(row[2]) * coord_scale
            bh = float(row[3]) * coord_scale
            x1 = max(0.0, min(float(img_w), (cx - bw / 2.0 - pad_x) / scale))
            y1 = max(0.0, min(float(img_h), (cy - bh / 2.0 - pad_y) / scale))
            x2 = max(0.0, min(float(img_w), (cx + bw / 2.0 - pad_x) / scale))
            y2 = max(0.0, min(float(img_h), (cy + bh / 2.0 - pad_y) / scale))
            if x2 - x1 >= 8 and y2 - y1 >= 8:
                boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
                scores.append(float(conf))

    if not boxes_xywh:
        return []

    indices = cv2.dnn.NMSBoxes(boxes_xywh, scores, conf_thresh, nms_thresh)
    if len(indices) == 0:
        return []

    out: list[dict[str, Any]] = []
    w_f = float(max(img_w, 1))
    h_f = float(max(img_h, 1))
    for raw_i in np.asarray(indices).flatten():
        idx = int(raw_i)
        bx, by, bw, bh = boxes_xywh[idx]
        x1, y1, x2, y2 = bx, by, bx + bw, by + bh
        sc = float(scores[idx])
        area = max(0.0, bw * bh)
        out.append(
            {
                "bbox": [x1, y1, x2, y2],
                "bbox_norm": [
                    round(max(0.0, min(1.0, x1 / w_f)), 5),
                    round(max(0.0, min(1.0, y1 / h_f)), 5),
                    round(max(0.0, min(1.0, x2 / w_f)), 5),
                    round(max(0.0, min(1.0, y2 / h_f)), 5),
                ],
                "det_score": sc,
                "area": area,
            }
        )
    out.sort(key=lambda item: item["area"] * max(item["det_score"], 0.1), reverse=True)
    return out


def convert_int8_conv_weights(model_path: Path) -> bytes:
    """
    Rewrite signed ConvInteger weights as unsigned ones (weight + 128, zero point + 128): same results exactly.
    ONNX Runtime before 1.24 only runs unsigned weights on CPU (last release for Intel Macs: 1.23.2; ROCm pack: 1.22).
    """
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(model_path))
    inits = {init.name: init for init in model.graph.initializer}
    added: dict[str, str] = {}

    def _unsigned(name: str) -> str:
        if name not in added:
            shifted = (numpy_helper.to_array(inits[name]).astype(np.int16) + 128).astype(np.uint8)
            added[name] = f"{name}__uint8"
            model.graph.initializer.append(numpy_helper.from_array(shifted, added[name]))
        return added[name]

    for node in model.graph.node:
        if node.op_type != "ConvInteger" or node.input[1] not in inits:
            continue
        if inits[node.input[1]].data_type != onnx.TensorProto.INT8:
            continue
        node.input[1] = _unsigned(node.input[1])
        if len(node.input) > 3 and node.input[3]:
            node.input[3] = _unsigned(node.input[3])
        else:
            if "focal_zero_point_128" not in added:
                added["focal_zero_point_128"] = "focal_zero_point_128"
                model.graph.initializer.append(numpy_helper.from_array(np.array(128, dtype=np.uint8), "focal_zero_point_128"))
            while len(node.input) < 3:
                node.input.append("")
            del node.input[3:]
            node.input.append("focal_zero_point_128")
    used = {name for node in model.graph.node for name in node.input}
    kept = [init for init in model.graph.initializer if init.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    return model.SerializeToString()


class PetEngine:
    """Lazy-loaded MegaDetector v6 INT8 + open-noodle Pet Re-ID with cross-platform hardware acceleration."""

    def __init__(self, variant: str = DEFAULT_PET_REID_VARIANT) -> None:
        self._variant = variant if variant in ("base", "small") else "base"
        self._loaded_variant: str | None = None
        self._det_sess = None
        self._reid_sess = None
        self._lock = threading.Lock()
        self._loading = False
        self._error: str | None = None
        self._hardware = detect_hardware_profile()
        self._active_provider: str = self._hardware["primary_provider"]
        self._active_label: str = self._hardware["primary_label"]
        self._detector_provider = "CPUExecutionProvider"

    @property
    def variant(self) -> str:
        return self._variant

    def set_variant(self, variant: str) -> None:
        clean = variant if variant in ("base", "small") else "base"
        with self._lock:
            if clean != self._variant:
                self._variant = clean
                self._reid_sess = None
                self._loaded_variant = None

    @property
    def is_loaded(self) -> bool:
        return self._det_sess is not None and self._reid_sess is not None and self._loaded_variant == self._variant

    @property
    def active_provider(self) -> str:
        return self._active_provider

    @property
    def detector_provider(self) -> str:
        """The detector usually stays on the CPU, even when the rest runs on the GPU."""
        return self._detector_provider

    def unload(self) -> None:
        with self._lock:
            self._det_sess = None
            self._reid_sess = None
            self._loaded_variant = None
            self._error = None

    @property
    def status(self) -> dict[str, Any]:
        reid_id = pet_reid_id_for_variant(self._variant)
        return {
            "variant": self._variant,
            "detector_installed": is_model_installed(PET_DETECTOR_ID),
            "reid_installed": is_model_installed(reid_id),
            "loaded": self.is_loaded,
            "loading": self._loading,
            "error": self._error,
            "active_provider": self._active_provider,
            "active_label": self._active_label,
        }

    def _create_session(self, model_path: Path, cache_tag: str, dummy_shape: tuple[int, ...]):
        import onnxruntime as ort

        candidates = list(self._hardware["providers"])
        if "CPUExecutionProvider" not in candidates:
            candidates.append("CPUExecutionProvider")

        # MegaDetector v6 INT8 uses 145 ConvInteger + 126 DynamicQuantizeLinear ops that only exist on the CPU:
        # any accelerator splits the model into 100+ pieces and copies data back and forth. Measured on an
        # Apple M-series Mac: 139 ms on the CPU, 240 ms with CoreML. FP32 Pet Re-ID uses the full GPU.
        if cache_tag == PET_DETECTOR_ID:
            candidates = ["CPUExecutionProvider"]

        # Honor cached DirectML-vs-CPU benchmark decision on non-discrete GPUs (matches FaceEngine)
        if (
            "DmlExecutionProvider" in candidates
            and self._hardware.get("gpu_class") != "discrete_gpu"
            and load_cached_dml_benchmark(build_benchmark_fingerprint(self._hardware)) == "CPUExecutionProvider"
        ):
            candidates = ["CPUExecutionProvider"] + [p for p in candidates if p != "CPUExecutionProvider"]

        last_exc: Exception | None = None
        for idx, cand in enumerate(candidates):
            cand_provs = [cand, "CPUExecutionProvider"] if cand != "CPUExecutionProvider" else ["CPUExecutionProvider"]
            try:
                so = build_session_options(cand, self._hardware)
            except Exception:
                so = None
            cache_root = CACHE_DIR / "_ort_cache" / cache_tag
            prov_opts = []
            for p in cand_provs:
                opt = get_provider_options(p, cache_root=cache_root, hw_profile=self._hardware)
                if p == "CoreMLExecutionProvider":
                    sub_cache = cache_root / "coreml"
                    sub_cache.mkdir(parents=True, exist_ok=True)
                    opt["ModelCacheDirectory"] = str(sub_cache)
                prov_opts.append(opt)

            try:
                with gpu_guard.first_use(cache_tag, cand, self._hardware):
                    try:
                        sess = ort.InferenceSession(
                            str(model_path),
                            sess_options=so,
                            providers=cand_provs,
                            provider_options=prov_opts,
                        )
                    except Exception as exc:
                        if "ConvInteger" not in str(exc):
                            raise
                        logger.info("ONNX Runtime %s cannot run signed ConvInteger weights: converting them", ort.__version__)
                        sess = ort.InferenceSession(
                            convert_int8_conv_weights(model_path),
                            sess_options=so,
                            providers=cand_provs,
                            provider_options=prov_opts,
                        )
                    inp_name = sess.get_inputs()[0].name
                    sess.run(None, {inp_name: np.zeros(dummy_shape, dtype=np.float32)})
                    self._check_gpu_results(sess, model_path, cache_tag, cand, dummy_shape)
                bound = sess.get_providers()
                bound_primary = str(bound[0]) if bound else cand
                if cand != "CPUExecutionProvider" and bound_primary == "CPUExecutionProvider" and idx < len(candidates) - 1:
                    continue
                return sess, bound_primary
            except Exception as exc:
                last_exc = exc
                if cand == "CPUExecutionProvider":
                    raise
                logger.warning("PetEngine cannot use %s, trying the next provider: %s", cand, exc)
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Unable to load ONNX model: {model_path}")

    def _check_gpu_results(self, sess: Any, model_path: Path, tag: str, provider: str, shape: tuple[int, ...]) -> None:
        """Once per computer: a faulty driver can return wrong numbers without any error (see FaceEngine)."""
        if provider in ("CPUExecutionProvider", "CoreMLExecutionProvider") or gpu_guard.results_checked(tag, provider, self._hardware):
            return
        import onnxruntime as ort

        # smooth random image: large areas of colour, like a photo
        small = np.random.default_rng(0).random((shape[2] // 16, shape[3] // 16, 3), dtype=np.float32)
        image = np.transpose(cv2.resize(small, (shape[3], shape[2]), interpolation=cv2.INTER_CUBIC), (2, 0, 1))[None]
        inputs = {sess.get_inputs()[0].name: ((image - _IMAGENET_MEAN) / _IMAGENET_STD).astype(np.float32)}
        cpu = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        got = np.asarray(sess.run(None, inputs)[0], dtype=np.float64).ravel()
        want = np.asarray(cpu.run(None, inputs)[0], dtype=np.float64).ravel()
        similarity = float(got @ want / max(float(np.linalg.norm(got) * np.linalg.norm(want)), 1e-12))
        if not similarity > 0.99:  # also true for NaN
            raise gpu_guard.GpuSkipped(f"{provider} returns wrong results (similarity with the CPU: {similarity:.3f})")
        gpu_guard.mark_results_checked(tag, provider, self._hardware)

    def ensure_loaded(self, variant: str | None = None) -> tuple[Any, Any]:
        if variant is not None:
            self.set_variant(variant)
        if self.is_loaded:
            return self._det_sess, self._reid_sess

        reid_id = pet_reid_id_for_variant(self._variant)
        if not is_model_installed(PET_DETECTOR_ID) or not is_model_installed(reid_id):
            model_manager.ensure_models_blocking([PET_DETECTOR_ID, reid_id])

        specs = get_model_specs()
        det_path = Path(specs[PET_DETECTOR_ID]["required_files"][0])
        reid_path = Path(specs[reid_id]["required_files"][0])

        with self._lock:
            if self.is_loaded:
                return self._det_sess, self._reid_sess
            self._loading = True
            self._error = None
            try:
                if self._det_sess is None:
                    det_sess, det_prov = self._create_session(det_path, PET_DETECTOR_ID, (1, 3, 640, 640))
                    self._det_sess = det_sess
                    self._detector_provider = det_prov
                else:
                    det_prov = self._detector_provider

                if self._reid_sess is None or self._loaded_variant != self._variant:
                    reid_sess, reid_prov = self._create_session(reid_path, reid_id, (1, 3, 224, 224))
                    self._reid_sess = reid_sess
                    self._loaded_variant = self._variant
                else:
                    reid_prov = det_prov

                chosen = reid_prov if reid_prov != "CPUExecutionProvider" else det_prov
                self._active_provider = chosen
                self._active_label = provider_label(chosen)
                logger.info(
                    "PetEngine ready: provider=%s (%s), variant=%s, dml_device_id=%s",
                    self._active_provider,
                    self._active_label,
                    self._variant,
                    self._hardware.get("dml_device_id", 0),
                )
                return self._det_sess, self._reid_sess
            except Exception as exc:
                self._error = str(exc)
                raise
            finally:
                self._loading = False

    def extract_pets_from_bgr(self, bgr: np.ndarray | None) -> list[dict[str, Any]]:
        """Detect animals in `bgr`, compute 512-d Pet Re-ID embeddings + 24-d HSV collar signatures."""
        if bgr is None or bgr.size == 0:
            return []
        try:
            return self._extract_pets_from_bgr_once(bgr)
        except Exception as exc:
            if self._active_provider == "CPUExecutionProvider":
                raise
            logger.warning(
                "PetEngine provider %s failed at runtime (%s); hot-switching to CPUExecutionProvider",
                self._active_provider,
                exc,
            )
            with self._lock:
                self._det_sess = None
                self._reid_sess = None
                self._loaded_variant = None
                self._hardware = {**self._hardware, "providers": ["CPUExecutionProvider"]}
            return self._extract_pets_from_bgr_once(bgr)

    def _extract_pets_from_bgr_once(self, bgr: np.ndarray) -> list[dict[str, Any]]:
        det_sess, reid_sess = self.ensure_loaded()

        img_h, img_w = bgr.shape[:2]
        canvas, scale, pad_x, pad_y = _letterbox(bgr, size=640)
        rgb = canvas[:, :, ::-1].astype(np.float32) / 255.0
        det_inp = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...], dtype=np.float32)
        det_name = det_sess.get_inputs()[0].name
        det_out = det_sess.run(None, {det_name: det_inp})[0]

        dets = decode_yolo_animal_detections(det_out, img_w, img_h, scale, pad_x, pad_y)
        if not dets:
            return []

        reid_tensors: list[np.ndarray] = []
        collar_hists: list[np.ndarray] = []
        collar_strengths: list[float] = []

        for d in dets:
            sq224, raw_crop = _square_pad_crop(bgr, d["bbox"], pad_ratio=0.06, out_size=224)
            crop_rgb = sq224[:, :, ::-1].astype(np.float32) / 255.0
            normed = (np.transpose(crop_rgb, (2, 0, 1))[None, ...] - _IMAGENET_MEAN) / _IMAGENET_STD
            reid_tensors.append(np.ascontiguousarray(normed, dtype=np.float32))
            chist, cstr = extract_collar_signature(raw_crop)
            collar_hists.append(chist)
            collar_strengths.append(cstr)

        reid_inp = reid_sess.get_inputs()[0]
        reid_inp_name = reid_inp.name
        reid_shape = getattr(reid_inp, "shape", None) or ()
        fixed_batch_one = bool(len(reid_shape) >= 1 and isinstance(reid_shape[0], int) and reid_shape[0] == 1)
        if (
            fixed_batch_one
            or self._active_provider in ("CoreMLExecutionProvider", "DmlExecutionProvider", "OpenVINOExecutionProvider")
            or len(reid_tensors) == 1
        ):
            embs_list = [
                np.asarray(reid_sess.run(None, {reid_inp_name: t})[0][0], dtype=np.float32)
                for t in reid_tensors
            ]
            embs = np.stack(embs_list, axis=0)
        else:
            batch = np.concatenate(reid_tensors, axis=0)
            try:
                embs = np.asarray(reid_sess.run(None, {reid_inp_name: batch})[0], dtype=np.float32)
            except Exception:
                embs_list = [
                    np.asarray(reid_sess.run(None, {reid_inp_name: t})[0][0], dtype=np.float32)
                    for t in reid_tensors
                ]
                embs = np.stack(embs_list, axis=0)

        if not np.isfinite(embs).all():
            raise ValueError("the pet model returned invalid numbers")
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms = np.where(norms > 1e-8, norms, 1.0)
        embs = (embs / norms).astype(np.float32)

        results: list[dict[str, Any]] = []
        for idx, d in enumerate(dets):
            results.append(
                {
                    "embedding": embs[idx],
                    "bbox": d["bbox"],
                    "bbox_norm": d["bbox_norm"],
                    "det_score": d["det_score"],
                    "area": d["area"],
                    "collar_hist": collar_hists[idx],
                    "collar_strength": collar_strengths[idx],
                }
            )
        return results

    def analyze_reference_pets(self, path: Path) -> dict[str, Any]:
        bgr = FaceEngine.load_image_bgr(path)
        pets = self.extract_pets_from_bgr(bgr)
        faces_meta = [
            {
                "idx": idx,
                "bbox_norm": p["bbox_norm"],
                "det_score": round(float(p["det_score"]), 4),
                "collar_strength": p["collar_strength"],
            }
            for idx, p in enumerate(pets)
        ]
        if pets:
            embeddings = np.stack([p["embedding"] for p in pets], axis=0).astype(np.float32)
        else:
            embeddings = np.zeros((0, 512), dtype=np.float32)
        return {
            "face_count": len(faces_meta),
            "faces": faces_meta,
            "embeddings": embeddings,
            "det_score": faces_meta[0]["det_score"] if faces_meta else 0.0,
        }

    def build_pet_references_from_records(
        self,
        person_dir: Path,
        photos: list[dict[str, Any]],
        ref_cache_npz: Path,
    ) -> dict[str, Any]:
        """
        Build L2-normalized biometric vectors + HSV collar signatures from confirmed pet photos.
        """
        emb_map = load_person_ref_embeddings(ref_cache_npz)
        dirty_cache = False
        vectors: list[np.ndarray] = []
        collar_hists: list[np.ndarray] = []
        collar_strengths: list[float] = []

        for ph in photos:
            if not ph.get("valid"):
                continue
            fname = ph.get("filename")
            if not fname:
                continue
            fpath = person_dir / fname
            if not fpath.exists():
                continue

            sel_idx = ph.get("selected_face_idx")
            if sel_idx is None and "faces" not in ph:
                sel_idx = 0
            if sel_idx is None:
                continue

            embs = emb_map.get(fname)
            if embs is None or sel_idx >= embs.shape[0]:
                info = self.analyze_reference_pets(fpath)
                embs = info["embeddings"]
                emb_map[fname] = embs
                dirty_cache = True

            if embs is not None and 0 <= sel_idx < embs.shape[0]:
                vectors.append(np.asarray(embs[sel_idx], dtype=np.float32))
                # Extract collar HSV from the confirmed pet crop
                faces = ph.get("faces") or []
                if sel_idx < len(faces) and faces[sel_idx].get("bbox_norm"):
                    bgr = FaceEngine.load_image_bgr(fpath)
                    if bgr is not None and bgr.size > 0:
                        ih, iw = bgr.shape[:2]
                        bn = faces[sel_idx]["bbox_norm"]
                        bbox_px = [bn[0] * iw, bn[1] * ih, bn[2] * iw, bn[3] * ih]
                        _, raw_crop = _square_pad_crop(bgr, bbox_px, pad_ratio=0.06, out_size=224)
                        chist, cstr = extract_collar_signature(raw_crop)
                        if cstr >= 0.04:
                            collar_hists.append(chist)
                            collar_strengths.append(cstr)

        if dirty_cache:
            save_person_ref_embeddings(ref_cache_npz, emb_map)

        if len(vectors) >= 2:
            centroid = np.mean(np.stack(vectors, axis=0), axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 0:
                vectors.append((centroid / norm).astype(np.float32))

        collar_centroid: np.ndarray | None = None
        if collar_hists:
            cmean = np.mean(np.stack(collar_hists, axis=0), axis=0)
            cnorm = float(np.linalg.norm(cmean))
            if cnorm > 0:
                collar_centroid = (cmean / cnorm).astype(np.float32)

        return {
            "vectors": vectors,
            "collar_hist": collar_centroid,
            "collar_strength": float(np.mean(collar_strengths)) if collar_strengths else 0.0,
        }


def resolve_pet_references(
    photos: list[dict[str, Any]],
    emb_map: dict[str, np.ndarray],
) -> tuple[list[dict[str, Any]], int]:
    return resolve_person_references(
        photos,
        emb_map,
        match_threshold=0.50,
        margin_threshold=0.08,
        common_threshold=0.52,
    )


pet_engine = PetEngine()

model_manager.register_unload_hook(PET_DETECTOR_ID, pet_engine.unload)
model_manager.register_unload_hook(PET_REID_BASE_ID, pet_engine.unload)
model_manager.register_unload_hook(PET_REID_SMALL_ID, pet_engine.unload)
