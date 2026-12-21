"""On-demand AI model catalog, streaming downloader (SSE), and disk manager."""
from __future__ import annotations

import queue
import shutil
import threading
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any, Callable

import requests

import core.config as cfg

HUMAN_MODEL_ID = "human_buffalo_l"
PET_DETECTOR_ID = "pet_detector"
PET_REID_BASE_ID = "pet_reid_base"
PET_REID_SMALL_ID = "pet_reid_small"


def _human_dir() -> Path:
    return cfg.BUFFALO_DIR


def _models_dir() -> Path:
    return cfg.MODELS_DIR


def get_model_specs() -> dict[str, dict[str, Any]]:
    """Return declarative catalog of managed local ONNX models."""
    hdir = _human_dir()
    mdir = _models_dir()
    return {
        HUMAN_MODEL_ID: {
            "id": HUMAN_MODEL_ID,
            "category": "human",
            "variant": None,
            "is_default": True,
            "url": "https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip",
            "archive_type": "zip",
            "extract_members": ["det_10g.onnx", "w600k_r50.onnx"],
            "model_dir": hdir,
            "required_files": [hdir / "det_10g.onnx", hdir / "w600k_r50.onnx"],
            "estimated_mb": 325.5,
            "requires": [],
            "metrics": None,
        },
        PET_DETECTOR_ID: {
            "id": PET_DETECTOR_ID,
            "category": "pet_detection",
            "variant": None,
            "is_default": True,
            "url": "https://huggingface.co/flotek/megadetector-onnx/resolve/main/mdv6-yolov9c-int8.onnx",
            "archive_type": "raw",
            "model_dir": mdir / "pet_detector",
            "required_files": [mdir / "pet_detector" / "mdv6-yolov9c-int8.onnx"],
            "estimated_mb": 24.8,
            "requires": [],
            "metrics": None,
        },
        PET_REID_BASE_ID: {
            "id": PET_REID_BASE_ID,
            "category": "pet_reid",
            "variant": "base",
            "is_default": True,
            "url": "https://huggingface.co/open-noodle/pet-recognition-base/resolve/main/recognition/model.onnx",
            "archive_type": "raw",
            "model_dir": mdir / "pet_reid_base",
            "required_files": [mdir / "pet_reid_base" / "model.onnx"],
            "estimated_mb": 332.0,
            "requires": [PET_DETECTOR_ID],
            "metrics": {
                "dogs_top1": "61.2 %",
                "dogs_face_top1": "94.3 %",
                "cats_top1": "91.6 %",
                "eer_dogs": "4.7 %",
            },
        },
        PET_REID_SMALL_ID: {
            "id": PET_REID_SMALL_ID,
            "category": "pet_reid",
            "variant": "small",
            "is_default": False,
            "url": "https://huggingface.co/open-noodle/pet-recognition-small/resolve/main/recognition/model.onnx",
            "archive_type": "raw",
            "model_dir": mdir / "pet_reid_small",
            "required_files": [mdir / "pet_reid_small" / "model.onnx"],
            "estimated_mb": 85.1,
            "requires": [PET_DETECTOR_ID],
            "metrics": {
                "dogs_top1": "53.5 %",
                "dogs_face_top1": "89.9 %",
                "cats_top1": "91.3 %",
                "eer_dogs": "6.8 %",
            },
        },
    }


def pet_reid_id_for_variant(variant: str | None) -> str:
    return PET_REID_SMALL_ID if variant == "small" else PET_REID_BASE_ID


def is_model_installed(model_id: str) -> bool:
    spec = get_model_specs().get(model_id)
    if not spec:
        return False
    return all(Path(p).exists() and Path(p).stat().st_size > 1024 for p in spec["required_files"])


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    if path.is_file():
        return round(path.stat().st_size / (1024 * 1024), 1)
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return round(total / (1024 * 1024), 1)


def expand_required_models(model_ids: list[str]) -> tuple[list[str], list[str]]:
    """
    Expand requested model IDs with any missing dependencies (e.g. pet_detector for pet_reid_*).
    Returns (ordered_ids_to_download, auto_added_dependency_ids).
    """
    specs = get_model_specs()
    ordered: list[str] = []
    auto_added: list[str] = []
    seen: set[str] = set()

    for mid in model_ids:
        spec = specs.get(mid)
        if not spec:
            continue
        for dep in spec.get("requires", []):
            if dep not in seen and not is_model_installed(dep):
                seen.add(dep)
                ordered.append(dep)
                if dep not in model_ids:
                    auto_added.append(dep)
        if mid not in seen and not is_model_installed(mid):
            seen.add(mid)
            ordered.append(mid)

    return ordered, auto_added


class ModelDownloadTask:
    def __init__(self, task_id: str, model_ids: list[str], auto_added: list[str]) -> None:
        self.task_id = task_id
        self.status = "running"  # running | completed | cancelled | error
        self.error: str | None = None
        self.auto_added = list(auto_added)
        self.cancel_event = threading.Event()
        self._lock = threading.Lock()
        self._subscribers: list[queue.Queue[dict[str, Any]]] = []
        specs = get_model_specs()
        self.items: dict[str, dict[str, Any]] = {}
        self.order: list[str] = []
        for mid in model_ids:
            spec = specs.get(mid)
            if not spec:
                continue
            self.order.append(mid)
            self.items[mid] = {
                "id": mid,
                "status": "pending",
                "percent": 0.0,
                "downloaded_mb": 0.0,
                "total_mb": float(spec["estimated_mb"]),
                "error": None,
            }

    def enqueue_models(self, model_ids: list[str], auto_added: list[str]) -> list[str]:
        specs = get_model_specs()
        added: list[str] = []
        with self._lock:
            for dep in auto_added:
                if dep not in self.auto_added:
                    self.auto_added.append(dep)
            for mid in model_ids:
                if mid in self.items:
                    continue
                spec = specs.get(mid)
                if not spec:
                    continue
                self.order.append(mid)
                self.items[mid] = {
                    "id": mid,
                    "status": "pending",
                    "percent": 0.0,
                    "downloaded_mb": 0.0,
                    "total_mb": float(spec["estimated_mb"]),
                    "error": None,
                }
                added.append(mid)
        if added:
            self._emit()
        return added

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            items_list = [dict(self.items[mid]) for mid in self.order if mid in self.items]
            total_mb = sum(it["total_mb"] for it in items_list)
            dl_mb = sum(it["downloaded_mb"] for it in items_list)
            overall = round(min(100.0, (dl_mb / total_mb) * 100.0), 1) if total_mb > 0 else 0.0
            return {
                "task_id": self.task_id,
                "status": self.status,
                "error": self.error,
                "overall_percent": overall,
                "downloaded_mb": round(dl_mb, 1),
                "total_mb": round(total_mb, 1),
                "auto_added": list(self.auto_added),
                "items": items_list,
            }

    def update_item(self, model_id: str, **fields: Any) -> None:
        with self._lock:
            if model_id in self.items:
                self.items[model_id].update(fields)
        self._emit()

    def finish(self, status: str, error: str | None = None) -> None:
        with self._lock:
            self.status = status
            self.error = error
        self._emit()

    def _emit(self) -> None:
        snap = self.snapshot()
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait(snap)
            except queue.Full:
                pass

    def subscribe(self) -> queue.Queue[dict[str, Any]]:
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=200)
        with self._lock:
            self._subscribers.append(q)
        q.put_nowait(self.snapshot())
        return q

    def unsubscribe(self, q: queue.Queue[dict[str, Any]]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)


class ModelDownloadManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, ModelDownloadTask] = {}
        self._active_task_id: str | None = None
        self._unload_hooks: dict[str, Callable[[], None]] = {}

    def register_unload_hook(self, model_id: str, fn: Callable[[], None]) -> None:
        self._unload_hooks[model_id] = fn

    def get_active_task(self) -> ModelDownloadTask | None:
        with self._lock:
            if self._active_task_id:
                t = self._tasks.get(self._active_task_id)
                if t and t.status == "running":
                    return t
                self._active_task_id = None
            return None

    def get_task(self, task_id: str) -> ModelDownloadTask | None:
        return self._tasks.get(task_id)

    def get_models_status(self, active_pet_variant: str = "base") -> dict[str, Any]:
        specs = get_model_specs()
        active_task = self.get_active_task()
        active_items = active_task.snapshot()["items"] if active_task else []
        active_map = {it["id"]: it for it in active_items}

        items: list[dict[str, Any]] = []
        total_installed_mb = 0.0
        for mid, spec in specs.items():
            installed = is_model_installed(mid)
            disk_mb = _dir_size_mb(spec["model_dir"]) if installed else 0.0
            if installed:
                total_installed_mb += disk_mb
            dl_info = active_map.get(mid)
            items.append(
                {
                    "id": mid,
                    "category": spec["category"],
                    "variant": spec["variant"],
                    "is_default": spec["is_default"],
                    "installed": installed,
                    "disk_mb": disk_mb,
                    "estimated_mb": spec["estimated_mb"],
                    "requires": spec["requires"],
                    "metrics": spec["metrics"],
                    "downloading": bool(dl_info and dl_info["status"] in ("pending", "downloading")),
                    "download_state": dl_info,
                }
            )

        return {
            "active_pet_variant": active_pet_variant,
            "total_installed_mb": round(total_installed_mb, 1),
            "active_download": active_task.snapshot() if active_task else None,
            "models": items,
        }

    def start_download(self, model_ids: list[str]) -> dict[str, Any]:
        ordered, auto_added = expand_required_models(model_ids)
        if not ordered:
            return {
                "started": False,
                "already_installed": True,
                "auto_added": [],
                "task": None,
            }

        with self._lock:
            active = self._tasks.get(self._active_task_id) if self._active_task_id else None
            if active and active.status == "running":
                active.enqueue_models(ordered, auto_added)
                return {
                    "started": True,
                    "already_installed": False,
                    "auto_added": auto_added,
                    "task": active.snapshot(),
                }
            task_id = f"dl_{uuid.uuid4().hex[:10]}"
            task = ModelDownloadTask(task_id, ordered, auto_added)
            self._tasks[task_id] = task
            self._active_task_id = task_id

        th = threading.Thread(target=self._run_download_task, args=(task,), daemon=True)
        th.start()
        return {
            "started": True,
            "already_installed": False,
            "auto_added": auto_added,
            "task": task.snapshot(),
        }

    def cancel_download(self, task_id: str) -> bool:
        task = self._tasks.get(task_id)
        if not task or task.status != "running":
            return False
        task.cancel_event.set()
        return True

    def _download_single_model(self, task: ModelDownloadTask, model_id: str) -> None:
        spec = get_model_specs()[model_id]
        if is_model_installed(model_id):
            est = float(spec["estimated_mb"])
            task.update_item(model_id, status="completed", percent=100.0, downloaded_mb=est, total_mb=est)
            return

        model_dir = Path(spec["model_dir"])
        model_dir.mkdir(parents=True, exist_ok=True)
        url = spec["url"]

        if spec["archive_type"] == "zip":
            tmp_file = model_dir.parent / f"{model_dir.name}.zip.tmp"
        else:
            target = Path(spec["required_files"][0])
            tmp_file = target.with_suffix(target.suffix + ".tmp")

        task.update_item(model_id, status="downloading", percent=0.0, downloaded_mb=0.0)
        max_attempts = 5
        try:
            for attempt in range(1, max_attempts + 1):
                if task.cancel_event.is_set():
                    raise InterruptedError("Téléchargement annulé.")
                existing = tmp_file.stat().st_size if tmp_file.exists() else 0
                req_headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
                try:
                    with requests.get(
                        url,
                        headers=req_headers,
                        stream=True,
                        timeout=(20, 60),
                        allow_redirects=True,
                    ) as resp:
                        status_code = getattr(resp, "status_code", 200)
                        if status_code == 416 and existing > 0:
                            # Already fully downloaded in .tmp
                            break
                        resp.raise_for_status()
                        resuming = status_code == 206 and existing > 0
                        if not resuming:
                            existing = 0
                        cl = int(resp.headers.get("Content-Length") or 0)
                        total_bytes = existing + cl if cl > 0 else 0
                        total_mb = round(total_bytes / (1024 * 1024), 1) if total_bytes > 0 else float(spec["estimated_mb"])
                        downloaded = existing
                        last_emit_bytes = downloaded

                        mode = "ab" if resuming else "wb"
                        with tmp_file.open(mode) as f:
                            for chunk in resp.iter_content(chunk_size=131072):
                                if task.cancel_event.is_set():
                                    raise InterruptedError("Téléchargement annulé.")
                                if not chunk:
                                    continue
                                f.write(chunk)
                                downloaded += len(chunk)
                                if downloaded - last_emit_bytes >= 524288 or (total_bytes > 0 and downloaded >= total_bytes):
                                    last_emit_bytes = downloaded
                                    dl_mb = round(downloaded / (1024 * 1024), 1)
                                    pct = round(min(99.5, (dl_mb / max(total_mb, 0.1)) * 100.0), 1)
                                    task.update_item(
                                        model_id,
                                        status="downloading",
                                        percent=pct,
                                        downloaded_mb=dl_mb,
                                        total_mb=total_mb,
                                    )
                    break
                except requests.exceptions.SSLError as exc:
                    raise RuntimeError(
                        "Erreur SSL/TLS pendant le téléchargement du modèle "
                        "(vérifiez la date système, le pare-feu/proxy ou la révocation de certificat Windows) : "
                        f"{exc}"
                    ) from exc
                except (requests.RequestException, OSError):
                    if attempt >= max_attempts:
                        raise
                    time.sleep(min(2.0 * attempt, 6.0))

            if spec["archive_type"] == "zip":
                wanted = set(spec.get("extract_members") or [])
                with zipfile.ZipFile(tmp_file, "r") as zf:
                    for member in zf.infolist():
                        base = Path(member.filename).name
                        if not base or (wanted and base not in wanted):
                            continue
                        dest_path = model_dir / base
                        tmp_out = dest_path.with_suffix(".tmp")
                        with zf.open(member) as src_fp, tmp_out.open("wb") as dst_fp:
                            shutil.copyfileobj(src_fp, dst_fp)
                        tmp_out.replace(dest_path)
                tmp_file.unlink(missing_ok=True)
            else:
                target = Path(spec["required_files"][0])
                tmp_file.replace(target)

            final_mb = _dir_size_mb(model_dir) or float(spec["estimated_mb"])
            task.update_item(
                model_id,
                status="completed",
                percent=100.0,
                downloaded_mb=final_mb,
                total_mb=final_mb,
            )
        except Exception:
            tmp_file.unlink(missing_ok=True)
            if model_dir.is_dir():
                for stray_tmp in list(model_dir.glob("*.tmp")):
                    try:
                        stray_tmp.unlink(missing_ok=True)
                    except OSError:
                        pass
            if not is_model_installed(model_id):
                for req_path in spec["required_files"]:
                    try:
                        Path(req_path).unlink(missing_ok=True)
                    except OSError:
                        pass
                if model_dir.is_dir():
                    try:
                        model_dir.rmdir()
                    except OSError:
                        pass
            raise

    def _run_download_task(self, task: ModelDownloadTask) -> None:
        try:
            idx = 0
            while True:
                if task.cancel_event.is_set():
                    task.finish("cancelled")
                    return
                with task._lock:
                    if idx >= len(task.order):
                        break
                    mid = task.order[idx]
                    idx += 1
                self._download_single_model(task, mid)
            task.finish("completed")
        except InterruptedError:
            task.finish("cancelled")
        except Exception as exc:
            with task._lock:
                for mid in task.order:
                    if task.items[mid]["status"] == "downloading":
                        task.items[mid]["status"] = "error"
                        task.items[mid]["error"] = str(exc)
            task.finish("error", error=str(exc))
        finally:
            with self._lock:
                if self._active_task_id == task.task_id:
                    self._active_task_id = None

    def _wait_task_blocking(
        self,
        task: ModelDownloadTask,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        q = task.subscribe()
        try:
            while True:
                try:
                    snap = q.get(timeout=2.0)
                except queue.Empty:
                    snap = task.snapshot()
                if on_progress:
                    on_progress(snap)
                if snap["status"] in ("completed", "cancelled", "error"):
                    if snap["status"] == "error":
                        raise RuntimeError(snap.get("error") or "Échec du téléchargement du modèle.")
                    if snap["status"] == "cancelled":
                        raise InterruptedError("Téléchargement annulé.")
                    break
        finally:
            task.unsubscribe(q)

    def ensure_models_blocking(
        self,
        model_ids: list[str],
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """Ensure required models are present on disk; reuse active download or run synchronously."""
        ordered, _ = expand_required_models(model_ids)
        if not ordered:
            active = self.get_active_task()
            if active:
                self._wait_task_blocking(active, on_progress=on_progress)
            return

        res = self.start_download(model_ids)
        task_info = res.get("task")
        if not task_info:
            return
        task = self.get_task(task_info["task_id"])
        if task:
            self._wait_task_blocking(task, on_progress=on_progress)

    def delete_model(self, model_id: str) -> dict[str, Any]:
        spec = get_model_specs().get(model_id)
        if not spec:
            raise KeyError(f"Unknown model: {model_id}")

        active = self.get_active_task()
        if active:
            snap = active.snapshot()
            if any(it["id"] == model_id and it["status"] in ("pending", "downloading") for it in snap["items"]):
                raise RuntimeError("Impossible de supprimer un modèle en cours de téléchargement.")

        hook = self._unload_hooks.get(model_id)
        if callable(hook):
            hook()

        model_dir = Path(spec["model_dir"])
        if model_dir.exists():
            shutil.rmtree(model_dir, ignore_errors=True)

        # Also clean corresponding CoreML/ORT compiled caches if applicable
        if model_id == HUMAN_MODEL_ID:
            coreml_human = cfg.CACHE_DIR / "_ort_cache" / "coreml"
            if coreml_human.exists():
                shutil.rmtree(coreml_human, ignore_errors=True)
        elif model_id in (PET_DETECTOR_ID, PET_REID_BASE_ID, PET_REID_SMALL_ID):
            pet_cache = cfg.CACHE_DIR / "_ort_cache" / model_id
            if pet_cache.exists():
                shutil.rmtree(pet_cache, ignore_errors=True)

        return {"deleted": True, "model_id": model_id}


model_manager = ModelDownloadManager()
