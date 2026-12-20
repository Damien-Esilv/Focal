# Focal — Technical Architecture & Optimization Guide (AI Agent Reference)

> Quick-reference blueprint for coding agents. Summarizes how the local pipeline, hardware acceleration, caching, and zero-bloat installer work without needing to read every source file.

## 1. End-to-End Pipeline

1. **Source Ingestion (`core/scraper.py`)**:
   - **URL mode**: Multi-strategy HTML extractor (Envira/schema.org → Lightbox/Fancybox/PhotoSwipe → `<a href>` → `<picture>/<img srcset>` → embedded JSON → CSS backgrounds), optional access-code unlock, sub-gallery detection, quality tiers (`best`, `high`, `standard`), and pooled `requests.Session` (`HTTPAdapter(pool_connections=max_workers, pool_maxsize=max_workers)`).
   - **Folder mode**: Flat scan of `.jpg/.jpeg/.png/.webp` via `collect_local_images()`.
2. **Face & Pet Indexing (`core/face_engine.py`, `core/pet_engine.py`, `core/pipeline.py`)**:
   - **Human models**: `FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "recognition"])`. Only `det_10g.onnx` (SCRFD, `det_size=(640, 640)`) and `w600k_r50.onnx` (ArcFace, 512-d L2-normalized) are loaded — unused `1k3d68`, `2d106det`, and `genderage` models (~150 MB) are skipped.
   - **Animal models (`core/pet_engine.py`, `core/model_hub.py`)**: Downloaded strictly on demand when an Animal profile (`kind="pet"`) is selected or via Settings (`#settings-modal`). Uses **MegaDetector v6 INT8** (`mdv6-yolov9c-int8.onnx`, ~25 MB, universal class `0 = animal` covering dogs, cats, rabbits) followed by **`open-noodle/pet-recognition-base`** (~332 MB default, or `-small` ~85 MB) for 512-d individual metric Re-ID + a 24-d HSV **collar/harness signature** (`extract_collar_signature`).
   - **Owner context & collar disambiguation (`match_pets_with_context`)**: In grey/competitive zones (e.g. same-breed dogs), applies bounded HSV collar similarity (`±0.06`) and linked human owner co-occurrence/proximity boosts (`+0.055` to `+0.085`), assigning each detection to its highest-scoring pet.
   - **Fast JPEG decode**: `load_image_bgr()` inspects header dimensions via PIL; JPEGs/MPOs with `max(w, h) >= 2400` decode at 1/2 scale via `np.fromfile` + `cv2.imdecode(..., cv2.IMREAD_REDUCED_COLOR_2)` (Unicode-safe on Windows, ~2.8× faster, 4× less RAM), with PIL `exif_transpose` fallback. Decoded once per image even when scanning both humans and pets.
   - **Prefetch overlap**: `ThreadPoolExecutor(max_workers=decode_workers)` prefetches `2 * decode_workers` images ahead of ONNX inference.
   - **Batched recognition**: On non-CoreML backends (`CUDA`, `DirectML`, `ROCm`, `OpenVINO`, `CPU`), multi-face/multi-pet photos run batched `get_feat` / `[N, 3, 224, 224]` inference. On `CoreMLExecutionProvider`, inference runs single-crop (`batch=1`) to avoid CoreML shape recompilation.
   - **Index cache**: Uncompressed `np.savez` at `data/cache/<event_id>/embeddings.npz` (atomic `.tmp.npz` replace, checkpointed every 200 photos). Stores human `face_*` arrays, animal `pet_*` arrays, `indexed_modes`, and `pet_variant` so adding pets to an existing human cache never re-scans faces.
   - **Model Manager (`core/model_hub.py`)**: `GET /api/models`, `POST /api/models/download`, `POST /api/models/ensure-for-selection` (only downloads models required by `selected_person_ids`), SSE `/api/models/stream/{task_id}`, and `DELETE /api/models/{model_id}` (unloads ORT sessions first for Windows file-lock safety).
3. **Reference Resolution & Matching (`core/face_engine.py`)**:
   - Solo photos (`auto_solo`) and manually picked faces (`manual`) act as anchors to auto-resolve group photos (`auto_anchor`, cosine `>= 0.45` with margin `>= 0.10`), or suggest dominant common faces (`auto_common`).
   - Matching uses vectorized cosine similarity `face_embeddings @ ref_mat.T`.
4. **Quality Filters & Parallel Export (`core/pipeline.py`, `core/geo_exif.py`)**:
   - Optional blur (Laplacian variance `< 38.0`) & burst near-duplicate (64-bit dHash Hamming `<= 5`) filters compute metrics once per unique file in parallel using reduced grayscale decode (`IMREAD_REDUCED_GRAYSCALE_2`).
   - `prepare_metadata_plan()` parses `piexif.load(src)` **once per unique matched file**, computes optional GPS EXIF (`hybrid` or `overwrite`) and multi-day/overnight DateTime EXIF, and caches serialized `exif_bytes`.
   - `export_matches()` writes `<output_dir>/<event_name>/<person_name>/<file>` in parallel (`ThreadPoolExecutor`), reuses `face_bboxes_norm` directly without re-opening exported images, and prunes stale Focal-exported files.
5. **Local Server & UI (`app.py`, `static/`, `src-tauri/`)**:
   - FastAPI + SSE job stream (`/api/jobs/{id}/stream`) + SSE session keep-alive (`/api/session/stream`) + heartbeat auto-shutdown watchdog (`_HEARTBEAT_TTL_SEC = 1800s`, `_SHUTDOWN_GRACE_SEC = 8s`).
   - Cloud Drive resolvers (`core/cloud_sources.py`: Google Drive, iCloud Shared Albums, OneDrive, Dropbox, Google Photos), GitHub Releases update notifier (`core/updater.py`), centralized crash logging (`core/logging_utils.py`), and Tauri v2 desktop wrapper (`src-tauri/`).
   - Preview endpoints (`/api/events/{id}/preview/...`, `/api/people/{id}/photos/...`, `/face-crop`) use `Image.draft()` + a 128-entry in-memory LRU cache + `Cache-Control: private, max-age=300`.

## 2. Cross-Platform Hardware Matrix (`core/hardware.py` & `scripts/setup_runtime.py`)

| Platform / Arch | Preferred ORT Package | Execution Provider Priority | Critical Runtime Tuning |
|---|---|---|---|
| **macOS `arm64`** | `onnxruntime>=1.19.0` | `CoreMLExecutionProvider` → `CPU` | `MLComputeUnits=ALL`, `ModelCacheDirectory` enabled for **both** detection & recognition (`~/.insightface/cache/coreml/focal_v1`), `batch=1` for ArcFace |
| **macOS `x86_64` (Intel)** | `onnxruntime>=1.19.0,<=1.23.2` *(last Intel Mac wheel)* | `CPUExecutionProvider` *(opt-in CoreML via `FOCAL_PREFER_COREML_INTEL=1`)* | `intra_op_num_threads = physical_cores`, `inter_op_num_threads = 1`, `ORT_SEQUENTIAL` |
| **Windows NVIDIA (`x86_64`)** | `onnxruntime-gpu` (+ `nvidia-*-cu12` only if system CUDA missing) | `CUDAExecutionProvider` → `DmlExecutionProvider` → `CPU` | `ort.preload_dlls()`, `cudnn_conv_algo_search=HEURISTIC`, `arena_extend_strategy=kSameAsRequested` |
| **Windows AMD / Intel / ARM** | `onnxruntime-directml` | `DmlExecutionProvider` → `CPU` | `enable_mem_pattern = False`, `execution_mode = ORT_SEQUENTIAL`, `device_id = 0` |
| **Linux NVIDIA** | `onnxruntime-gpu` (+ `nvidia-*-cu12` if needed) | `CUDAExecutionProvider` → `CPU` | `ort.preload_dlls()`, heuristic cuDNN search |
| **Linux AMD ROCm** | `onnxruntime-rocm` | `ROCMExecutionProvider` → `CPU` | `arena_extend_strategy=kSameAsRequested` |
| **Linux Intel (`x86_64`)** | `onnxruntime-openvino` | `OpenVINOExecutionProvider` → `CPU` | Persistent `cache_dir` under `data/cache/_ort_cache/openvino` |

- **Zero-bloat install**: `scripts/setup_runtime.py --install-deps` installs app deps without `onnxruntime` and installs `insightface --no-deps` (preventing duplicate GUI `opencv-python` alongside `opencv-python-headless` and avoiding downloading CPU `onnxruntime` before GPU wheels). It probes the installed provider in a subprocess before accepting it.
- **Runtime safety**: `FaceEngine.ensure_loaded()` steps through each candidate `[provider, "CPUExecutionProvider"]`, runs a dummy warmup, and inspects `session.get_providers()` so silent ORT fallbacks are detected and accurately reported in `/api/status`.

## 3. Commands & Tests

```bash
# Install / re-detect hardware runtime
./install.sh

# Run server locally (macOS / Linux)
./start.sh

# Run full automated test suite (offline, skips auto-shutdown)
FOCAL_NO_AUTO_SHUTDOWN=1 FOCAL_OFFLINE_TESTS=1 .venv/bin/python -m pytest -v

# Syntax & lint checks (matches CI)
ruff check --select E9,F app.py core routes tests scripts
find static/js -name '*.js' -print0 | xargs -0 -n1 node --check
```
