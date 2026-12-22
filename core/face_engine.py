from __future__ import annotations

import inspect
import logging
import os
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

logger = logging.getLogger("focal")

from core import gpu_guard
from core.config import DEFAULT_FACE_SEARCH_DETAIL, DEFAULT_MODEL_NAME, FACE_SEARCH_SIZES
from core.hardware import (
    build_benchmark_fingerprint,
    build_session_options,
    detect_hardware_profile,
    get_provider_options,
    load_cached_dml_benchmark,
    provider_ctx_id,
    provider_label,
    save_cached_dml_benchmark,
)


from core.media_loader import load_image_bgr as _ml_load_image_bgr


def _compute_face_frontality(kps: Any, bbox: list[float]) -> float:
    """Estimate geometric face frontality (0..1) from InsightFace 5-point landmarks (eyes, nose, mouth)."""
    if kps is None:
        return 0.0
    try:
        pts = np.asarray(kps, dtype=np.float32)
        if pts.shape != (5, 2):
            return 0.0
        lx, ly = float(pts[0, 0]), float(pts[0, 1])
        rx, ry = float(pts[1, 0]), float(pts[1, 1])
        nx = float(pts[2, 0])
        eye_span = max(abs(rx - lx), 1e-4)
        nose_between = min(lx, rx) <= nx <= max(lx, rx)
        d_left = abs(nx - lx)
        d_right = abs(rx - nx)
        yaw_sym = (min(d_left, d_right) / max(d_left, d_right, 1e-4)) if nose_between else 0.15
        bw = max(float(bbox[2]) - float(bbox[0]), 1e-4)
        eye_ratio = min(1.0, (eye_span / bw) / 0.36)
        roll = abs(ry - ly) / eye_span
        roll_score = max(0.0, 1.0 - roll * 0.8)
        return round(float(max(0.0, min(1.0, yaw_sym * 0.55 + eye_ratio * 0.30 + roll_score * 0.15))), 4)
    except Exception:
        return 0.0


def _compute_face_sharpness(bgr: np.ndarray, bbox: list[float]) -> float:
    """Compute Laplacian variance strictly on the detected face crop (normalized to 112x112) so bokeh is not penalized."""
    try:
        h, w = bgr.shape[:2]
        x1 = max(0, min(w - 1, int(round(bbox[0]))))
        y1 = max(0, min(h - 1, int(round(bbox[1]))))
        x2 = max(x1 + 1, min(w, int(round(bbox[2]))))
        y2 = max(y1 + 1, min(h, int(round(bbox[3]))))
        crop = bgr[y1:y2, x1:x2]
        if crop.size == 0:
            return 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        if gray.shape[0] != 112 or gray.shape[1] != 112:
            gray = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA)
        return round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)
    except Exception:
        return 0.0


# OpenCV works outside Python's lock: the faces of one photo are measured at the same time.
_sharpness_pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="focal-sharpness")


def _only_new_faces(found: np.ndarray, known: np.ndarray) -> list[int]:
    """Rows of `found` that are neither a face of `known` nor a part of one (or the reverse)."""
    if known.shape[0] == 0:
        return list(range(found.shape[0]))
    top_left = np.maximum(found[:, None, :2], known[None, :, :2])
    bottom_right = np.minimum(found[:, None, 2:4], known[None, :, 2:4])
    shared = np.prod(np.clip(bottom_right - top_left, 0, None), axis=2)
    areas = [np.prod(np.clip(b[:, 2:4] - b[:, :2], 1e-6, None), axis=1) for b in (found, known)]
    covered = shared / np.minimum(areas[0][:, None], areas[1][None, :])
    return np.flatnonzero(covered.max(axis=1) < 0.5).tolist()


def _is_small_face(face: Any, photo: np.ndarray) -> bool:
    """Under 40 px on the 640 px copy: the larger search places the eyes and mouth more precisely."""
    x1, y1, x2, y2 = (float(v) for v in face.bbox[:4])
    return max(x2 - x1, y2 - y1) * 640 / max(photo.shape[:2]) < 40


class FaceEngine:
    """Lazy-loaded InsightFace (buffalo_l: SCRFD + ArcFace) with hardware auto-detection."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME, det_size: tuple[int, int] = (640, 640)) -> None:
        self.model_name = model_name
        self.det_size = det_size
        self._app = None
        self._lock = threading.Lock()
        self._loading = False
        self._error: str | None = None
        self._fallback_triggered = False
        self._larger_search_app = None  # processor-only copy, used if the GPU cannot do the larger search
        self._larger_search_ready: tuple[int, int] | None = None  # (app, size) that already worked once
        self._hardware = detect_hardware_profile()
        self._active_provider: str = self._hardware["primary_provider"]
        self._active_label: str = self._hardware["primary_label"]

    @property
    def is_loaded(self) -> bool:
        return self._app is not None

    def unload(self) -> None:
        """Release ONNX Runtime sessions so model files can be deleted cleanly (Windows/Linux/macOS)."""
        with self._lock:
            self._app = None
            self._larger_search_app = None
            self._error = None
            self._fallback_triggered = False

    @property
    def hardware(self) -> dict[str, Any]:
        return dict(self._hardware)

    @property
    def active_provider(self) -> str:
        return self._active_provider

    @property
    def status(self) -> dict[str, Any]:
        gpu_name = str(self._hardware.get("active_gpu_name") or "")
        phys_cores = int(self._hardware.get("physical_cores") or self._hardware["cpu_cores"])
        summary_accel = (
            f"{self._active_label} ({gpu_name})"
            if self._active_provider != "CPUExecutionProvider" and gpu_name
            else self._active_label
        )
        return {
            "model": self.model_name,
            "loaded": self._app is not None,
            "loading": self._loading,
            "error": self._error,
            "active_provider": self._active_provider,
            "active_label": self._active_label,
            "hardware": {
                "os_name": self._hardware["os_name"],
                "arch": self._hardware["arch"],
                "cpu_cores": self._hardware["cpu_cores"],
                "physical_cores": phys_cores,
                "gpu_name": gpu_name,
                "gpu_class": str(self._hardware.get("gpu_class") or "unknown"),
                "dml_device_id": int(self._hardware.get("dml_device_id") or 0),
                "primary_label": self._active_label,
                "summary": f"{self._hardware['os_name']} {self._hardware['arch']} · {phys_cores}c · {summary_accel}",
            },
        }

    @staticmethod
    def _inspect_bound_provider(app: Any) -> str | None:
        """Inspect actual ONNX Runtime provider bound inside loaded InsightFace models."""
        models = getattr(app, "models", None)
        if not isinstance(models, dict) or not models:
            return None
        bound: list[str] = []
        for model in models.values():
            sess = getattr(model, "session", None)
            getter = getattr(sess, "get_providers", None)
            if callable(getter):
                provs = getter()
                if provs:
                    bound.append(str(provs[0]))
        if not bound:
            return None
        for prov in bound:
            if prov != "CPUExecutionProvider":
                return prov
        return bound[0]

    @staticmethod
    def _build_face_analysis(
        face_analysis_cls: Any,
        model_name: str,
        providers: list[str],
        provider_options: list[dict[str, Any]],
        sess_options: Any,
    ) -> Any:
        sig = inspect.signature(face_analysis_cls.__init__)
        params = sig.parameters
        accepts_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

        kwargs: dict[str, Any] = {"name": model_name, "providers": providers}
        if "root" in params or accepts_kwargs:
            from core import config as cfg

            kwargs["root"] = str(cfg.INSIGHTFACE_ROOT)
        if "allowed_modules" in params or accepts_kwargs:
            kwargs["allowed_modules"] = ["detection", "recognition"]
        if accepts_kwargs:
            kwargs["provider_options"] = provider_options
            if sess_options is not None:
                kwargs["sess_options"] = sess_options
        return face_analysis_cls(**kwargs)

    def ensure_loaded(self):
        if self._app is not None:
            return self._app
        with self._lock:
            if self._app is not None:
                return self._app
            self._loading = True
            self._error = None
            try:
                from insightface.app import FaceAnalysis

                real_models = os.environ.get("FOCAL_OFFLINE_TESTS") != "1" and getattr(
                    FaceAnalysis, "__module__", ""
                ).startswith("insightface")
                if real_models:
                    from core.model_hub import HUMAN_MODEL_ID, is_model_installed, model_manager

                    if not is_model_installed(HUMAN_MODEL_ID):
                        model_manager.ensure_models_blocking([HUMAN_MODEL_ID])

                candidates = list(self._hardware["providers"])
                if "CPUExecutionProvider" not in candidates:
                    candidates.append("CPUExecutionProvider")

                dummy = np.zeros((self.det_size[1], self.det_size[0], 3), dtype=np.uint8)
                last_exc: Exception | None = None

                for idx, cand in enumerate(candidates):
                    cand_providers = [cand, "CPUExecutionProvider"] if cand != "CPUExecutionProvider" else ["CPUExecutionProvider"]
                    ctx_id = provider_ctx_id(cand)
                    try:
                        sess_opts = build_session_options(cand, self._hardware)
                    except Exception:
                        sess_opts = None
                    prov_opts = [get_provider_options(p, hw_profile=self._hardware) for p in cand_providers]

                    try:
                        with gpu_guard.first_use("faces", cand, self._hardware):
                            app = self._build_face_analysis(
                                FaceAnalysis,
                                self.model_name,
                                cand_providers,
                                prov_opts,
                                sess_opts,
                            )
                            app.prepare(ctx_id=ctx_id, det_size=self.det_size)
                            app.get(dummy)
                            # Also warm up ArcFace recognition model (dummy black image has 0 faces,
                            # so without this a broken GPU provider only fails on the first real photo)
                            models_dict = getattr(app, "models", None)
                            rec_m = models_dict.get("recognition") if isinstance(models_dict, dict) else None
                            if rec_m is not None and hasattr(rec_m, "get_feat"):
                                in_sz = getattr(rec_m, "input_size", (112, 112))
                                h_in = int(in_sz[1]) if isinstance(in_sz, (tuple, list)) and len(in_sz) >= 2 else 112
                                w_in = int(in_sz[0]) if isinstance(in_sz, (tuple, list)) and len(in_sz) >= 1 else 112
                                rec_m.get_feat([np.zeros((h_in, w_in, 3), dtype=np.uint8)])
                            bound_provider = self._inspect_bound_provider(app) or cand
                            if real_models:
                                self._check_gpu_results(FaceAnalysis, app, bound_provider)

                        # If ORT silently downgraded an accelerator to CPU and more accelerators remain, keep trying
                        if (
                            cand != "CPUExecutionProvider"
                            and bound_provider == "CPUExecutionProvider"
                            and idx < len(candidates) - 1
                        ):
                            continue

                        # Known discrete GPUs (NVIDIA / AMD RX / Intel Arc) skip benchmarking (0 ms overhead).
                        # Ambiguous / integrated GPUs (AMD Vega/680M/780M, Qualcomm, unknown) run a sustained
                        # benchmark ONCE and persist the winning provider in hw_bench.json.
                        if (
                            bound_provider == "DmlExecutionProvider"
                            and self._hardware.get("gpu_class") != "discrete_gpu"
                            and real_models
                        ):
                            fp = build_benchmark_fingerprint(self._hardware)
                            cached_winner = load_cached_dml_benchmark(fp)
                            if cached_winner == "CPUExecutionProvider":
                                app = self._build_cpu_app(FaceAnalysis)
                                bound_provider = "CPUExecutionProvider"
                                logger.info("DirectML vs CPU cached decision: selected=CPUExecutionProvider")
                            elif cached_winner == "DmlExecutionProvider":
                                logger.info("DirectML vs CPU cached decision: selected=DmlExecutionProvider")
                            else:
                                faster_cpu = self._pick_faster_cpu_over_dml(FaceAnalysis, app, fingerprint=fp)
                                if faster_cpu is not None:
                                    app = faster_cpu
                                    bound_provider = "CPUExecutionProvider"

                        self._active_provider = bound_provider
                        self._active_label = provider_label(bound_provider)
                        self._app = app
                        logger.info(
                            "FaceEngine ready: provider=%s (%s), gpu=%s, gpu_class=%s, dml_device_id=%s, physical_cores=%s, cpu_intra_threads=%s, intel_igpu_only=%s",
                            bound_provider,
                            self._active_label,
                            self._hardware.get("active_gpu_name") or "none",
                            self._hardware.get("gpu_class", "unknown"),
                            self._hardware.get("dml_device_id", 0),
                            self._hardware.get("physical_cores"),
                            self._hardware.get("cpu_intra_threads"),
                            self._hardware.get("intel_igpu_only", False),
                        )
                        return self._app
                    except Exception as exc:
                        last_exc = exc
                        if cand == "CPUExecutionProvider":
                            raise
                        logger.warning("FaceEngine cannot use %s, trying the next provider: %s", cand, exc)
                        continue

                if last_exc is not None:
                    raise last_exc
                raise RuntimeError("No ONNX Runtime execution provider could be initialized.")
            except Exception as exc:
                self._error = str(exc)
                raise
            finally:
                self._loading = False

    def _build_cpu_app(self, face_analysis_cls: Any) -> Any:
        app = self._build_face_analysis(
            face_analysis_cls,
            self.model_name,
            ["CPUExecutionProvider"],
            [get_provider_options("CPUExecutionProvider", hw_profile=self._hardware)],
            build_session_options("CPUExecutionProvider", self._hardware),
        )
        app.prepare(ctx_id=-1, det_size=self.det_size)
        return app

    def _check_gpu_results(self, face_analysis_cls: Any, app: Any, provider: str) -> None:
        """
        Some drivers compute without any error but return wrong numbers: people would silently not be found.
        Compare the GPU with the CPU once per computer and Focal version; raises GpuSkipped if they disagree.
        """
        if provider in ("CPUExecutionProvider", "CoreMLExecutionProvider"):
            return
        if gpu_guard.results_checked("faces", provider, self._hardware):
            return
        cpu_app = self._build_cpu_app(face_analysis_cls)
        rng = np.random.default_rng(0)
        for name, model in app.models.items():
            shape = (1, 3, self.det_size[1], self.det_size[0]) if name == "detection" else (1, 3, 112, 112)
            # smooth random image: large areas of colour, like a photo
            small = rng.random((shape[2] // 16, shape[3] // 16, 3), dtype=np.float32)
            image = cv2.resize(small, (shape[3], shape[2]), interpolation=cv2.INTER_CUBIC)
            blob = (np.transpose(image, (2, 0, 1))[None] * 2.0 - 1.0).astype(np.float32)
            outputs = []
            for session in (model.session, cpu_app.models[name].session):
                raw = session.run(None, {session.get_inputs()[0].name: blob})
                outputs.append(np.concatenate([np.asarray(o, dtype=np.float32).ravel() for o in raw]))
            gpu, cpu = outputs
            similarity = float(gpu @ cpu / max(float(np.linalg.norm(gpu) * np.linalg.norm(cpu)), 1e-9))
            if not similarity > 0.99:  # also catches NaN
                raise gpu_guard.GpuSkipped(f"{provider} gives wrong results ({name}: similarity {similarity:.3f})")
        gpu_guard.mark_results_checked("faces", provider, self._hardware)
        logger.info("FaceEngine: %s gives the same results as the CPU", provider)

    def _pick_faster_cpu_over_dml(
        self,
        face_analysis_cls: Any,
        dml_app: Any,
        *,
        fingerprint: str | None = None,
    ) -> Any | None:
        """Sustained multi-pass benchmark: DirectML vs tuned CPU MLAS (batched ArcFace); return CPU app if faster."""
        try:
            dml_det = getattr(dml_app, "det_model", None)
            dml_models = getattr(dml_app, "models", None)
            dml_rec = dml_models.get("recognition") if isinstance(dml_models, dict) else None
            if dml_det is None or dml_rec is None or not hasattr(dml_rec, "get_feat"):
                return None

            bench_img = np.zeros((480, 640, 3), dtype=np.uint8)
            bench_crops = [np.zeros((112, 112, 3), dtype=np.uint8) for _ in range(6)]

            # Warmup + 3 sustained passes on DirectML (avoids single-burst iGPU Turbo bias)
            dml_det.detect(bench_img, max_num=0, metric="default")
            dml_rec.get_feat([bench_crops[0]])
            t0 = time.perf_counter()
            for _ in range(3):
                dml_det.detect(bench_img, max_num=0, metric="default")
                for c in bench_crops:
                    dml_rec.get_feat([c])
            t_dml = time.perf_counter() - t0

            cpu_app = self._build_cpu_app(face_analysis_cls)
            cpu_det = getattr(cpu_app, "det_model", None)
            cpu_models = getattr(cpu_app, "models", None)
            cpu_rec = cpu_models.get("recognition") if isinstance(cpu_models, dict) else None
            if cpu_det is None or cpu_rec is None or not hasattr(cpu_rec, "get_feat"):
                return None

            # Warmup + 3 sustained passes on CPU (batched ArcFace)
            cpu_det.detect(bench_img, max_num=0, metric="default")
            cpu_rec.get_feat(bench_crops)

            t1 = time.perf_counter()
            for _ in range(3):
                cpu_det.detect(bench_img, max_num=0, metric="default")
                cpu_rec.get_feat(bench_crops)
            t_cpu = time.perf_counter() - t1

            choose_cpu = t_cpu <= t_dml * 1.05
            winner = "CPUExecutionProvider" if choose_cpu else "DmlExecutionProvider"
            if fingerprint:
                save_cached_dml_benchmark(fingerprint, winner, t_dml, t_cpu)
            logger.info(
                "DirectML vs CPU benchmark (3x6 faces): dml=%.3fs, cpu=%.3fs -> selected=%s",
                t_dml,
                t_cpu,
                winner,
            )
            if choose_cpu:
                return cpu_app
        except Exception:
            return None
        return None

    @staticmethod
    def load_image_bgr(path: Path) -> np.ndarray | None:
        """Load image at full original resolution (JPG/PNG/WEBP, HEIC/AVIF, RAW preview) -> BGR numpy array."""
        return _ml_load_image_bgr(path)

    def _detect_and_embed(self, app: Any, bgr: np.ndarray) -> list[Any]:
        """Run detection once + recognition (batched on CPU/CUDA, sequential on CoreML/DirectML)."""
        det_model = getattr(app, "det_model", None)
        models = getattr(app, "models", None)
        rec_model = models.get("recognition") if isinstance(models, dict) else None

        if det_model is None or rec_model is None or not hasattr(rec_model, "get_feat"):
            return self._run_with_cpu_fallback(app, bgr)

        try:
            bboxes, kpss = det_model.detect(bgr, max_num=0, metric="default")
        except Exception:
            return self._run_with_cpu_fallback(app, bgr)

        if bboxes is None or bboxes.shape[0] == 0:
            return []
        if kpss is None:
            return self._run_with_cpu_fallback(app, bgr)

        try:
            return self._embed_faces(rec_model, bgr, bboxes, kpss)
        except Exception:
            return self._run_with_cpu_fallback(app, bgr)

    def _embed_faces(self, rec_model: Any, bgr: np.ndarray, bboxes: np.ndarray, kpss: np.ndarray) -> list[Any]:
        """Recognise faces already located, on the full-size photo."""
        from insightface.app.common import Face
        from insightface.utils import face_align

        crops = [
            face_align.norm_crop(bgr, landmark=kpss[i], image_size=rec_model.input_size[0])
            for i in range(bboxes.shape[0])
        ]
        sequential_only = self._active_provider in (
            "CoreMLExecutionProvider",
            "DmlExecutionProvider",
            "OpenVINOExecutionProvider",
        )
        if sequential_only or len(crops) == 1:
            feats = [np.asarray(rec_model.get_feat([c])[0], dtype=np.float32).flatten() for c in crops]
        else:
            raw_feats = rec_model.get_feat(crops)
            feats = [np.asarray(raw_feats[i], dtype=np.float32).flatten() for i in range(len(crops))]
        if not all(np.isfinite(f).all() for f in feats):
            raise ValueError("the face model returned invalid numbers")

        results: list[Any] = []
        for i in range(bboxes.shape[0]):
            face = Face(bbox=bboxes[i, 0:4], kps=kpss[i], det_score=bboxes[i, 4])
            face.embedding = feats[i]
            results.append(face)
        return results

    def _add_smaller_faces(self, app: Any, bgr: np.ndarray, known: list[Any], size: int) -> list[Any]:
        """
        Search again on a larger copy of the photo and complete `known`, the faces of the standard search.
        The standard search is right about large faces, the larger one about small faces.
        """

        def boxes_of(faces: list[Any]) -> np.ndarray:
            return np.array([f.bbox for f in faces], dtype=np.float32).reshape(-1, 4)

        def search(with_app: Any) -> list[Any]:
            found, kpss = with_app.det_model.detect(bgr, input_size=(size, size), max_num=0, metric="default")
            if found is None or found.shape[0] == 0 or kpss is None:
                return known
            large = [f for f in known if not _is_small_face(f, bgr)]
            small = [f for f in known if _is_small_face(f, bgr)]
            new = _only_new_faces(found, boxes_of(large))
            if not new:
                return known
            still_unseen = _only_new_faces(boxes_of(small), found[new])
            added = self._embed_faces(with_app.models["recognition"], bgr, found[new], kpss[new])
            return large + added + [small[i] for i in still_unseen]

        if self._larger_search_app is None:
            try:
                if self._larger_search_ready == (id(app), size):
                    return search(app)
                with gpu_guard.first_use(f"faces-{size}", self._active_provider, self._hardware):
                    faces = search(app)
                self._larger_search_ready = (id(app), size)
                return faces
            except Exception as exc:
                if self._active_provider == "CPUExecutionProvider":
                    raise
                logger.warning("%s cannot search faces at %d px, using the processor: %s", self._active_provider, size, exc)
            from insightface.app import FaceAnalysis

            self._larger_search_app = self._build_cpu_app(FaceAnalysis)
        return search(self._larger_search_app)

    def _run_with_cpu_fallback(self, app: Any, bgr: np.ndarray) -> list[Any]:
        """Run app.get(bgr); if a GPU/NPU/OpenVINO provider fails at runtime, hot-switch to CPU once."""
        if self._fallback_triggered and self._app is not None and app is not self._app:
            return self._app.get(bgr)
        try:
            return app.get(bgr)
        except Exception as exc:
            if self._active_provider == "CPUExecutionProvider" and (self._app is None or app is self._app):
                raise
            logger.warning(
                "FaceEngine provider %s failed at runtime (%s); hot-switching to CPUExecutionProvider",
                self._active_provider,
                exc,
            )
            with self._lock:
                self._app = None
                self._fallback_triggered = True
                self._hardware = {**self._hardware, "providers": ["CPUExecutionProvider"]}
            cpu_app = self.ensure_loaded()
            return cpu_app.get(bgr)

    def _extract_faces_from_bgr(
        self, app, bgr: np.ndarray | None, detail: str = DEFAULT_FACE_SEARCH_DETAIL
    ) -> list[dict[str, Any]]:
        if bgr is None:
            return []
        active_app = self._app if (self._fallback_triggered and self._app is not None) else app
        h, w = bgr.shape[:2]
        w_f = float(max(w, 1))
        h_f = float(max(h, 1))
        faces = self._detect_and_embed(active_app, bgr)
        larger_size = FACE_SEARCH_SIZES.get(detail, 0)
        if larger_size:
            active_app = self._app if (self._fallback_triggered and self._app is not None) else app
            faces = self._add_smaller_faces(active_app, bgr, faces, larger_size)
        sharpness_of = [
            _sharpness_pool.submit(_compute_face_sharpness, bgr, np.asarray(f.bbox, dtype=np.float32).tolist())
            for f in faces
        ]
        results: list[dict[str, Any]] = []
        for f, sharpness in zip(faces, sharpness_of):
            emb = getattr(f, "normed_embedding", None)
            if emb is None:
                raw = getattr(f, "embedding", None)
                if raw is None:
                    continue
                norm = float(np.linalg.norm(raw))
                if norm == 0.0:
                    continue
                emb = raw / norm
            emb = np.asarray(emb, dtype=np.float32)
            bbox = np.asarray(f.bbox, dtype=np.float32).tolist()
            x1 = max(0.0, min(1.0, bbox[0] / w_f))
            y1 = max(0.0, min(1.0, bbox[1] / h_f))
            x2 = max(0.0, min(1.0, bbox[2] / w_f))
            y2 = max(0.0, min(1.0, bbox[3] / h_f))
            score = float(getattr(f, "det_score", 0.0))
            area = max(0.0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
            frontality = _compute_face_frontality(getattr(f, "kps", None), bbox)
            results.append(
                {
                    "embedding": emb,
                    "bbox": bbox,
                    "bbox_norm": [round(x1, 5), round(y1, 5), round(x2, 5), round(y2, 5)],
                    "det_score": score,
                    "area": area,
                    "sharpness": sharpness.result(),
                    "frontality": frontality,
                }
            )
        results.sort(key=lambda item: item["area"] * max(item["det_score"], 0.1), reverse=True)
        return results

    def extract_faces(self, path: Path) -> list[dict[str, Any]]:
        app = self.ensure_loaded()
        bgr = self.load_image_bgr(path)
        return self._extract_faces_from_bgr(app, bgr)

    def analyze_reference_faces(self, path: Path) -> dict[str, Any]:
        """Extract all faces (normalized bboxes + 512-d embeddings) from a reference photo."""
        faces = self.extract_faces(path)
        faces_meta = [
            {
                "idx": idx,
                "bbox_norm": f["bbox_norm"],
                "det_score": round(float(f["det_score"]), 4),
            }
            for idx, f in enumerate(faces)
        ]
        if faces:
            embeddings = np.stack([f["embedding"] for f in faces], axis=0).astype(np.float32)
        else:
            embeddings = np.zeros((0, 512), dtype=np.float32)
        return {
            "face_count": len(faces_meta),
            "faces": faces_meta,
            "embeddings": embeddings,
            "det_score": faces_meta[0]["det_score"] if faces_meta else 0.0,
        }

    def analyze_reference_image(self, path: Path) -> dict[str, Any]:
        info = self.analyze_reference_faces(path)
        if info["face_count"] == 0:
            return {
                "face_count": 0,
                "det_score": 0.0,
                "valid": False,
                "embedding": None,
            }
        return {
            "face_count": info["face_count"],
            "det_score": info["det_score"],
            "valid": True,
            "embedding": info["embeddings"][0],
        }

    def build_person_vectors(self, ref_paths: list[Path]) -> list[np.ndarray]:
        vectors: list[np.ndarray] = []
        for p in ref_paths:
            if not p.exists():
                continue
            info = self.analyze_reference_image(p)
            if info["valid"] and info["embedding"] is not None:
                vectors.append(np.asarray(info["embedding"], dtype=np.float32))
        if len(vectors) >= 2:
            centroid = np.mean(np.stack(vectors, axis=0), axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 0:
                vectors.append((centroid / norm).astype(np.float32))
        return vectors

    def build_person_vectors_from_records(
        self,
        person_dir: Path,
        photos: list[dict[str, Any]],
        ref_cache_npz: Path,
    ) -> list[np.ndarray]:
        """
        Build L2-normalized reference vectors ONLY from confirmed / clearly resolved photos.
        Strictly ignores 'ambiguous', unconfirmed 'auto_common', 'ignored', and 'no_face' photos
        so uncertain group photos never skew gallery search results.
        """
        emb_map = load_person_ref_embeddings(ref_cache_npz)
        dirty_cache = False
        vectors: list[np.ndarray] = []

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
            # Legacy photo record without 'faces' metadata
            if sel_idx is None and "faces" not in ph:
                sel_idx = 0
            if sel_idx is None:
                continue

            embs = emb_map.get(fname)
            if embs is None or sel_idx >= embs.shape[0]:
                info = self.analyze_reference_faces(fpath)
                embs = info["embeddings"]
                emb_map[fname] = embs
                dirty_cache = True
            if embs is not None and 0 <= sel_idx < embs.shape[0]:
                vectors.append(np.asarray(embs[sel_idx], dtype=np.float32))

        if dirty_cache:
            save_person_ref_embeddings(ref_cache_npz, emb_map)

        if len(vectors) >= 2:
            centroid = np.mean(np.stack(vectors, axis=0), axis=0)
            norm = float(np.linalg.norm(centroid))
            if norm > 0:
                vectors.append((centroid / norm).astype(np.float32))
        return vectors

    @staticmethod
    def load_index(cache_npz: Path) -> dict[str, Any] | None:
        if not cache_npz.exists():
            return None
        try:
            with np.load(cache_npz, allow_pickle=False) as data:
                indexed_files = list(data["indexed_files"].tolist())
                if "indexed_modes" in data:
                    indexed_modes = [str(m) for m in data["indexed_modes"].tolist()]
                else:
                    indexed_modes = ["human"] if indexed_files else []
                pet_variant = str(data["pet_variant"].item()) if "pet_variant" in data else "base"

                out: dict[str, Any] = {
                    "indexed_files": indexed_files,
                    "indexed_modes": indexed_modes,
                    "pet_variant": pet_variant,
                    "face_file_indices": np.asarray(data["face_file_indices"], dtype=np.int32),
                    "face_embeddings": np.asarray(data["face_embeddings"], dtype=np.float32),
                    "face_bboxes": np.asarray(data["face_bboxes"], dtype=np.float32),
                    "face_scores": np.asarray(data["face_scores"], dtype=np.float32),
                }
                for key in ("file_signatures", "file_modes", "file_details"):
                    if key in data and data[key].shape[0] == len(indexed_files):
                        out[key] = [str(v) for v in data[key].tolist()]
                if "face_bboxes_norm" in data:
                    out["face_bboxes_norm"] = np.asarray(data["face_bboxes_norm"], dtype=np.float32)
                if "face_sharpness" in data:
                    out["face_sharpness"] = np.asarray(data["face_sharpness"], dtype=np.float32)
                if "face_frontality" in data:
                    out["face_frontality"] = np.asarray(data["face_frontality"], dtype=np.float32)
                if "pet_embeddings" in data:
                    out["pet_file_indices"] = np.asarray(data["pet_file_indices"], dtype=np.int32)
                    out["pet_embeddings"] = np.asarray(data["pet_embeddings"], dtype=np.float32)
                    out["pet_bboxes"] = np.asarray(data["pet_bboxes"], dtype=np.float32)
                    out["pet_bboxes_norm"] = np.asarray(data["pet_bboxes_norm"], dtype=np.float32)
                    out["pet_scores"] = np.asarray(data["pet_scores"], dtype=np.float32)
                    out["pet_collar_hists"] = np.asarray(data["pet_collar_hists"], dtype=np.float32)
                    out["pet_collar_strengths"] = np.asarray(data["pet_collar_strengths"], dtype=np.float32)
                return out
        except Exception:
            return None

    @staticmethod
    def save_index(cache_npz: Path, index_data: dict[str, Any]) -> None:
        cache_npz.parent.mkdir(parents=True, exist_ok=True)
        indexed_files = np.array(index_data["indexed_files"], dtype=str)
        face_file_indices = np.asarray(index_data["face_file_indices"], dtype=np.int32)
        face_embeddings = np.asarray(index_data["face_embeddings"], dtype=np.float32)
        if face_embeddings.ndim != 2 or face_embeddings.shape[0] == 0:
            face_embeddings = np.zeros((0, 512), dtype=np.float32)
        face_bboxes = np.asarray(index_data["face_bboxes"], dtype=np.float32)
        if face_bboxes.ndim != 2 or face_bboxes.shape[0] == 0:
            face_bboxes = np.zeros((0, 4), dtype=np.float32)
        face_scores = np.asarray(index_data["face_scores"], dtype=np.float32)

        payload: dict[str, Any] = {
            "indexed_files": indexed_files,
            "face_file_indices": face_file_indices,
            "face_embeddings": face_embeddings,
            "face_bboxes": face_bboxes,
            "face_scores": face_scores,
        }
        for key in ("file_signatures", "file_modes", "file_details"):
            if index_data.get(key):
                payload[key] = np.array(list(index_data[key]), dtype=str)
        if "indexed_modes" in index_data and index_data["indexed_modes"] is not None:
            payload["indexed_modes"] = np.array(list(index_data["indexed_modes"]), dtype=str)
        if "pet_variant" in index_data and index_data["pet_variant"]:
            payload["pet_variant"] = np.array(str(index_data["pet_variant"]), dtype=str)
        if "face_bboxes_norm" in index_data and index_data["face_bboxes_norm"] is not None:
            face_bboxes_norm = np.asarray(index_data["face_bboxes_norm"], dtype=np.float32)
            if face_bboxes_norm.ndim != 2 or face_bboxes_norm.shape[0] == 0:
                face_bboxes_norm = np.zeros((0, 4), dtype=np.float32)
            payload["face_bboxes_norm"] = face_bboxes_norm
        if "face_sharpness" in index_data and index_data["face_sharpness"] is not None:
            payload["face_sharpness"] = np.asarray(index_data["face_sharpness"], dtype=np.float32)
        if "face_frontality" in index_data and index_data["face_frontality"] is not None:
            payload["face_frontality"] = np.asarray(index_data["face_frontality"], dtype=np.float32)
        if "pet_embeddings" in index_data and index_data["pet_embeddings"] is not None:
            pet_embs = np.asarray(index_data["pet_embeddings"], dtype=np.float32)
            if pet_embs.ndim != 2 or pet_embs.shape[0] == 0:
                pet_embs = np.zeros((0, 512), dtype=np.float32)
            pet_bboxes = np.asarray(index_data.get("pet_bboxes", np.zeros((0, 4), dtype=np.float32)), dtype=np.float32)
            if pet_bboxes.ndim != 2 or pet_bboxes.shape[0] == 0:
                pet_bboxes = np.zeros((0, 4), dtype=np.float32)
            pet_bboxes_norm = np.asarray(index_data.get("pet_bboxes_norm", np.zeros((0, 4), dtype=np.float32)), dtype=np.float32)
            if pet_bboxes_norm.ndim != 2 or pet_bboxes_norm.shape[0] == 0:
                pet_bboxes_norm = np.zeros((0, 4), dtype=np.float32)
            pet_collar_hists = np.asarray(index_data.get("pet_collar_hists", np.zeros((0, 24), dtype=np.float32)), dtype=np.float32)
            if pet_collar_hists.ndim != 2 or pet_collar_hists.shape[0] == 0:
                pet_collar_hists = np.zeros((0, 24), dtype=np.float32)
            payload["pet_file_indices"] = np.asarray(index_data.get("pet_file_indices", np.zeros((0,), dtype=np.int32)), dtype=np.int32)
            payload["pet_embeddings"] = pet_embs
            payload["pet_bboxes"] = pet_bboxes
            payload["pet_bboxes_norm"] = pet_bboxes_norm
            payload["pet_scores"] = np.asarray(index_data.get("pet_scores", np.zeros((0,), dtype=np.float32)), dtype=np.float32)
            payload["pet_collar_hists"] = pet_collar_hists
            payload["pet_collar_strengths"] = np.asarray(index_data.get("pet_collar_strengths", np.zeros((0,), dtype=np.float32)), dtype=np.float32)

        tmp_path = cache_npz.with_name(cache_npz.stem + ".tmp.npz")
        np.savez(tmp_path, **payload)
        tmp_path.replace(cache_npz)

    def index_event_photos(
        self,
        photo_paths: list[Path],
        cache_npz: Path,
        on_progress: Callable[[int, int, str], None] | None = None,
        cancel_event: threading.Event | None = None,
    ) -> dict[str, Any]:
        existing = self.load_index(cache_npz)
        if existing is not None:
            indexed_files: list[str] = list(existing["indexed_files"])
            file_indices_list: list[int] = existing["face_file_indices"].tolist()
            embeddings_list: list[np.ndarray] = [
                existing["face_embeddings"][i] for i in range(existing["face_embeddings"].shape[0])
            ]
            bboxes_list: list[np.ndarray] = [
                existing["face_bboxes"][i] for i in range(existing["face_bboxes"].shape[0])
            ]
            raw_norm = existing.get("face_bboxes_norm")
            bboxes_norm_list: list[np.ndarray] = (
                [raw_norm[i] for i in range(raw_norm.shape[0])]
                if raw_norm is not None and raw_norm.shape[0] == existing["face_bboxes"].shape[0]
                else [np.zeros(4, dtype=np.float32) for _ in range(existing["face_bboxes"].shape[0])]
            )
            scores_list: list[float] = existing["face_scores"].tolist()
        else:
            indexed_files = []
            file_indices_list = []
            embeddings_list = []
            bboxes_list = []
            bboxes_norm_list = []
            scores_list = []

        already_indexed = set(indexed_files)
        to_process = [p for p in photo_paths if p.name not in already_indexed]
        total = len(photo_paths)
        done_count = total - len(to_process)

        if on_progress and total > 0:
            on_progress(done_count, total, "Cache loaded" if done_count else "Starting")

        dirty = False
        if to_process:
            app = self.ensure_loaded()
            workers = self._hardware["decode_workers"]
            prefetch_limit = workers * 2

            # Parallel image-decode prefetch so I/O & EXIF transpose overlap with ONNX inference
            with ThreadPoolExecutor(max_workers=workers) as pool:
                pending = deque()
                path_iter = iter(to_process)

                for _ in range(min(prefetch_limit, len(to_process))):
                    p = next(path_iter)
                    pending.append((p, pool.submit(self.load_image_bgr, p)))

                while pending:
                    if cancel_event and cancel_event.is_set():
                        for _, fut in pending:
                            fut.cancel()
                        break

                    path, fut = pending.popleft()
                    try:
                        next_p = next(path_iter)
                        pending.append((next_p, pool.submit(self.load_image_bgr, next_p)))
                    except StopIteration:
                        pass

                    bgr = fut.result()
                    file_idx = len(indexed_files)
                    indexed_files.append(path.name)
                    faces = self._extract_faces_from_bgr(app, bgr)
                    for face in faces:
                        file_indices_list.append(file_idx)
                        embeddings_list.append(face["embedding"])
                        bboxes_list.append(np.asarray(face["bbox"], dtype=np.float32))
                        bboxes_norm_list.append(np.asarray(face["bbox_norm"], dtype=np.float32))
                        scores_list.append(float(face["det_score"]))
                    dirty = True
                    done_count += 1
                    if on_progress:
                        on_progress(done_count, total, path.name)
                    if done_count % 200 == 0:
                        self.save_index(
                            cache_npz,
                            {
                                "indexed_files": indexed_files,
                                "face_file_indices": np.array(file_indices_list, dtype=np.int32),
                                "face_embeddings": np.stack(embeddings_list, axis=0)
                                if embeddings_list
                                else np.zeros((0, 512), dtype=np.float32),
                                "face_bboxes": np.stack(bboxes_list, axis=0)
                                if bboxes_list
                                else np.zeros((0, 4), dtype=np.float32),
                                "face_bboxes_norm": np.stack(bboxes_norm_list, axis=0)
                                if bboxes_norm_list
                                else np.zeros((0, 4), dtype=np.float32),
                                "face_scores": np.array(scores_list, dtype=np.float32),
                            },
                        )

        index_data = {
            "indexed_files": indexed_files,
            "face_file_indices": np.array(file_indices_list, dtype=np.int32),
            "face_embeddings": np.stack(embeddings_list, axis=0)
            if embeddings_list
            else np.zeros((0, 512), dtype=np.float32),
            "face_bboxes": np.stack(bboxes_list, axis=0)
            if bboxes_list
            else np.zeros((0, 4), dtype=np.float32),
            "face_bboxes_norm": np.stack(bboxes_norm_list, axis=0)
            if bboxes_norm_list
            else np.zeros((0, 4), dtype=np.float32),
            "face_scores": np.array(scores_list, dtype=np.float32),
        }
        if dirty or not cache_npz.exists():
            self.save_index(cache_npz, index_data)
        return index_data


def match_people(
    index_data: dict[str, Any],
    people_vectors: dict[str, list[np.ndarray]],
    threshold: float,
    allowed_filenames: set[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """
    Evaluate each person independently against all indexed faces.
    A photo containing both Person A and Person B will appear in BOTH A and B's matches,
    and each match entry records `co_match_ids` (other matched person IDs on the same photo).
    """
    indexed_files: list[str] = index_data["indexed_files"]
    face_file_indices: np.ndarray = index_data["face_file_indices"]
    face_embeddings: np.ndarray = index_data["face_embeddings"]
    face_bboxes: np.ndarray | None = index_data.get("face_bboxes")
    face_bboxes_norm: np.ndarray | None = index_data.get("face_bboxes_norm")
    face_sharpness: np.ndarray | None = index_data.get("face_sharpness")

    matches_by_person: dict[str, dict[str, tuple[float, list[float] | None, list[float] | None, float | None]]] = {
        pid: {} for pid in people_vectors
    }
    if face_embeddings.shape[0] == 0 or not indexed_files:
        return {pid: [] for pid in people_vectors}

    for pid, vecs in people_vectors.items():
        if not vecs:
            continue
        ref_mat = np.stack([np.asarray(v, dtype=np.float32) for v in vecs], axis=0)
        sims = face_embeddings @ ref_mat.T
        best_per_face = np.max(sims, axis=1)

        hit_indices = np.where(best_per_face >= threshold)[0]
        for face_idx in hit_indices:
            file_idx = int(face_file_indices[face_idx])
            if file_idx < 0 or file_idx >= len(indexed_files):
                continue
            fname = indexed_files[file_idx]
            if allowed_filenames is not None and fname not in allowed_filenames:
                continue
            score = float(best_per_face[face_idx])
            prev_score = matches_by_person[pid].get(fname, (-1.0, None, None, None))[0]
            if score > prev_score:
                bbox_vals: list[float] | None = None
                if face_bboxes is not None and face_idx < face_bboxes.shape[0]:
                    raw_b = [float(v) for v in face_bboxes[face_idx][:4]]
                    if raw_b[2] > raw_b[0] and raw_b[3] > raw_b[1]:
                        bbox_vals = raw_b
                bbox_norm_vals: list[float] | None = None
                if face_bboxes_norm is not None and face_idx < face_bboxes_norm.shape[0]:
                    raw_bn = [round(float(v), 4) for v in face_bboxes_norm[face_idx][:4]]
                    if raw_bn[2] > raw_bn[0] and raw_bn[3] > raw_bn[1]:
                        bbox_norm_vals = raw_bn
                sharp_val: float | None = None
                if face_sharpness is not None and face_idx < face_sharpness.shape[0]:
                    sharp_val = round(float(face_sharpness[face_idx]), 2)
                matches_by_person[pid][fname] = (score, bbox_vals, bbox_norm_vals, sharp_val)

    file_to_people: dict[str, list[str]] = {}
    for pid, fdict in matches_by_person.items():
        for fname in fdict:
            file_to_people.setdefault(fname, []).append(pid)

    output: dict[str, list[dict[str, Any]]] = {}
    for pid, fdict in matches_by_person.items():
        rows = []
        for fname, (score, bbox_vals, bbox_norm_vals, sharp_val) in sorted(fdict.items(), key=lambda kv: kv[1][0], reverse=True):
            co_ids = [other for other in file_to_people.get(fname, []) if other != pid]
            row: dict[str, Any] = {
                "filename": fname,
                "score": round(score, 4),
                "co_match_ids": co_ids,
            }
            if bbox_vals is not None:
                row["bbox"] = bbox_vals
            if bbox_norm_vals is not None:
                row["bbox_norm"] = bbox_norm_vals
            if sharp_val is not None:
                row["sharpness"] = sharp_val
            rows.append(row)
        output[pid] = rows
    return output


def load_person_ref_embeddings(cache_npz: Path) -> dict[str, np.ndarray]:
    """Load per-person reference face embeddings mapping filename -> (K, 512) float32."""
    if not cache_npz.exists():
        return {}
    try:
        with np.load(cache_npz, allow_pickle=False) as data:
            filenames = list(data["filenames"].tolist())
            counts = data["counts"].tolist()
            all_embs = np.asarray(data["embeddings"], dtype=np.float32)
        out: dict[str, np.ndarray] = {}
        offset = 0
        for fname, cnt in zip(filenames, counts):
            c = int(cnt)
            out[fname] = all_embs[offset : offset + c] if c > 0 else np.zeros((0, 512), dtype=np.float32)
            offset += c
        return out
    except Exception:
        return {}


def save_person_ref_embeddings(cache_npz: Path, emb_map: dict[str, np.ndarray]) -> None:
    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    filenames = list(emb_map.keys())
    counts: list[int] = []
    chunks: list[np.ndarray] = []
    for fname in filenames:
        arr = np.asarray(emb_map[fname], dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] > 0:
            counts.append(arr.shape[0])
            chunks.append(arr)
        else:
            counts.append(0)
    all_embs = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 512), dtype=np.float32)
    tmp = cache_npz.with_name(cache_npz.stem + ".tmp.npz")
    np.savez(
        tmp,
        filenames=np.array(filenames, dtype=str),
        counts=np.array(counts, dtype=np.int32),
        embeddings=all_embs,
    )
    tmp.replace(cache_npz)


def resolve_person_references(
    photos: list[dict[str, Any]],
    emb_map: dict[str, np.ndarray],
    *,
    match_threshold: float = 0.45,
    margin_threshold: float = 0.10,
    common_threshold: float = 0.48,
) -> tuple[list[dict[str, Any]], int]:
    """
    Smart auto-resolution for a person's reference photos:
      1. Solo photos (1 face) & manually confirmed photos serve as reliable anchors.
      2. Group photos (2+ faces) are matched against reliable anchors:
         - Clear match (best >= match_threshold AND best - second >= margin_threshold)
           -> auto-selected ('auto_anchor', valid=True).
         - Doubt (no match, two faces too close, or no anchors yet)
           -> 'ambiguous' (valid=False, needs_confirmation=True, ignored in search).
      3. Bonus: if ZERO reliable anchors exist and >= 2 group photos exist, searches for
         a uniquely dominant common face across >= 2 group photos and marks it as
         'auto_common' with suggested_face_idx + needs_confirmation=True for 1-click confirmation.
    Returns (updated_photos, count_of_auto_resolved_group_photos).
    """
    updated = [dict(p) for p in photos]
    anchors: list[np.ndarray] = []

    # Pass 1: classify solo, no-face, ignored, and manual selections
    for ph in updated:
        fname = ph.get("filename", "")
        faces = ph.get("faces") or []
        face_count = int(ph.get("face_count", len(faces)))
        embs = emb_map.get(fname)
        mode = ph.get("selection_mode")

        if face_count == 0 or (embs is not None and embs.shape[0] == 0):
            ph["selected_face_idx"] = None
            ph["suggested_face_idx"] = None
            ph["selection_mode"] = "no_face"
            ph["selection_confidence"] = None
            ph["valid"] = False
            ph["needs_confirmation"] = False
            continue

        if mode == "ignored":
            ph["selected_face_idx"] = None
            ph["suggested_face_idx"] = None
            ph["valid"] = False
            ph["needs_confirmation"] = False
            continue

        if mode == "manual" and ph.get("selected_face_idx") is not None:
            sel = int(ph["selected_face_idx"])
            if 0 <= sel < face_count:
                ph["suggested_face_idx"] = None
                ph["valid"] = True
                ph["needs_confirmation"] = False
                if embs is not None and sel < embs.shape[0]:
                    anchors.append(np.asarray(embs[sel], dtype=np.float32))
                continue

        if face_count == 1:
            ph["selected_face_idx"] = 0
            ph["suggested_face_idx"] = None
            ph["selection_mode"] = "auto_solo"
            ph["selection_confidence"] = 1.0
            ph["valid"] = True
            ph["needs_confirmation"] = False
            if embs is not None and embs.shape[0] >= 1:
                anchors.append(np.asarray(embs[0], dtype=np.float32))

    # Pass 2: resolve 2+ face group photos against reliable anchors
    auto_resolved = 0
    unresolved_group_indices: list[int] = []

    for idx, ph in enumerate(updated):
        face_count = int(ph.get("face_count", len(ph.get("faces") or [])))
        if face_count < 2 or ph.get("selection_mode") in ("manual", "ignored"):
            continue

        fname = ph.get("filename", "")
        embs = emb_map.get(fname)
        if not anchors or embs is None or embs.shape[0] < 2:
            ph["selected_face_idx"] = None
            ph["suggested_face_idx"] = None
            ph["selection_mode"] = "ambiguous"
            ph["selection_confidence"] = None
            ph["valid"] = False
            ph["needs_confirmation"] = True
            unresolved_group_indices.append(idx)
            continue

        anchor_mat = np.stack(anchors, axis=0)  # (A, 512)
        sims = embs @ anchor_mat.T  # (K, A)
        best_per_face = np.max(sims, axis=1)  # (K,)
        order = np.argsort(-best_per_face)
        best_idx = int(order[0])
        best_score = float(best_per_face[best_idx])
        second_score = float(best_per_face[int(order[1])]) if len(order) > 1 else -1.0

        if best_score >= match_threshold and (best_score - second_score) >= margin_threshold:
            ph["selected_face_idx"] = best_idx
            ph["suggested_face_idx"] = None
            ph["selection_mode"] = "auto_anchor"
            ph["selection_confidence"] = round(best_score, 4)
            ph["valid"] = True
            ph["needs_confirmation"] = False
            if ph.get("faces") and best_idx < len(ph["faces"]):
                ph["det_score"] = ph["faces"][best_idx].get("det_score", ph.get("det_score", 0.0))
            auto_resolved += 1
        else:
            ph["selected_face_idx"] = None
            ph["suggested_face_idx"] = None
            ph["selection_mode"] = "ambiguous"
            ph["selection_confidence"] = round(best_score, 4)
            ph["valid"] = False
            ph["needs_confirmation"] = True
            unresolved_group_indices.append(idx)

    # Pass 3 (Bonus): when NO reliable anchors exist and >= 2 group photos exist,
    # look for a uniquely dominant common face across >= 2 group photos (visual confirmation required).
    if not anchors and len(unresolved_group_indices) >= 2:
        group_embs: dict[int, np.ndarray] = {}
        for p_idx in unresolved_group_indices:
            embs = emb_map.get(updated[p_idx].get("filename", ""))
            if embs is not None and embs.shape[0] >= 2:
                group_embs[p_idx] = embs

        if len(group_embs) >= 2:
            clusters: dict[frozenset[tuple[int, int]], float] = {}
            p_keys = list(group_embs.keys())
            for p_a in p_keys:
                embs_a = group_embs[p_a]
                for f_a in range(embs_a.shape[0]):
                    vec = embs_a[f_a]
                    members: list[tuple[int, int]] = [(p_a, f_a)]
                    sims_list: list[float] = []
                    for p_b in p_keys:
                        if p_b == p_a:
                            continue
                        embs_b = group_embs[p_b]
                        s_b = embs_b @ vec
                        ord_b = np.argsort(-s_b)
                        top1 = float(s_b[int(ord_b[0])])
                        top2 = float(s_b[int(ord_b[1])]) if len(ord_b) > 1 else -1.0
                        if top1 >= common_threshold and (top1 - top2) >= 0.08:
                            members.append((p_b, int(ord_b[0])))
                            sims_list.append(top1)
                    if len(members) >= 2:
                        key = frozenset(members)
                        mean_sim = float(np.mean(sims_list)) if sims_list else 0.0
                        if key not in clusters or mean_sim > clusters[key]:
                            clusters[key] = mean_sim

            if clusters:
                ranked = sorted(clusters.items(), key=lambda kv: (len(kv[0]), kv[1]), reverse=True)
                best_cluster, best_mean = ranked[0]
                best_size = len(best_cluster)
                # Ensure no competing disjoint cluster ties for the same max photo count
                has_competing_tie = any(
                    len(cl) == best_size and cl.isdisjoint(best_cluster)
                    for cl, _ in ranked[1:]
                )
                if not has_competing_tie:
                    for p_idx, f_idx in best_cluster:
                        ph = updated[p_idx]
                        ph["suggested_face_idx"] = f_idx
                        ph["selected_face_idx"] = None
                        ph["selection_mode"] = "auto_common"
                        ph["selection_confidence"] = round(best_mean, 4)
                        ph["valid"] = False
                        ph["needs_confirmation"] = True

    return updated, auto_resolved


engine = FaceEngine()

try:
    from core.model_hub import HUMAN_MODEL_ID, model_manager

    model_manager.register_unload_hook(HUMAN_MODEL_ID, engine.unload)
except Exception:
    pass
