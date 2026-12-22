"""On-demand Hardware Runtime Pack catalog, hardware recommendations, and crash-safe SSE downloader."""
from __future__ import annotations

import json
import logging
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger("focal")

from core.hardware import detect_hardware_profile, has_linux_rocm_libraries, provider_label
from core.runtime_bootstrap import (
    ACTIVE_FILE_NAME,
    COMPLETE_MARKER,
    MANIFEST_FILE_NAME,
    PENDING_DELETE_FILE,
    current_python_abi,
    discover_native_lib_dirs,
    get_bootstrap_state,
    get_runtime_dir,
)
from core.wheel_resolver import (
    _numpy_major,
    _version_bounds_for_package,
    extract_wheel_safe,
    resolve_pypi_package_wheel,
    select_compatible_wheel,
    verify_sha256,
)

WIN_OPENVINO_ID = "win_openvino"
WIN_CUDA12_ID = "win_cuda12"
LINUX_CUDA12_ID = "linux_cuda12"
LINUX_ROCM_ID = "linux_rocm"
LINUX_OPENVINO_ID = "linux_openvino"

_NVIDIA_CU12_PKGS = [
    "onnxruntime-gpu",
    "nvidia-cuda-runtime-cu12",
    "nvidia-cudnn-cu12",
    "nvidia-cublas-cu12",
    "nvidia-cufft-cu12",
    "nvidia-cuda-nvrtc-cu12",
    "nvidia-curand-cu12",
]

_ANSI_ESCAPE_RE = re.compile(r"(?:\x1b|\u2190)\[[0-9;?]*[A-Za-z]")
_ORT_TS_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}(?:\.\d+)?\s+")


def _decode_subprocess_output(raw: bytes | str | None) -> str:
    """Decode subprocess bytes cleanly, handling Windows ONNX Runtime UTF-16LE std::wclog + UTF-8 mix."""
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw.replace("\x00", "")
    if not raw:
        return ""
    if b"\x00" not in raw:
        return raw.decode("utf-8", errors="replace")

    data = raw
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        data = data[2:]

    # Split on UTF-16LE CRLF/LF first, then ASCII LF, so mixed UTF-16LE (ORT CLogSink)
    # and UTF-8 (Python stderr) lines are each decoded with the right encoding.
    chunks: list[bytes] = []
    for part in data.replace(b"\r\x00\n\x00", b"\n\x00").split(b"\n\x00"):
        if b"\x00" not in part:
            chunks.extend(part.split(b"\n"))
        else:
            chunks.append(part)

    lines: list[str] = []
    for chunk in chunks:
        if not chunk:
            continue
        nul_count = chunk.count(b"\x00")
        if nul_count >= max(1, len(chunk) // 4):
            aligned = chunk
            if len(aligned) % 2 == 1:
                aligned = aligned[1:] if aligned.startswith(b"\x00") else aligned + b"\x00"
            decoded = aligned.decode("utf-16-le", errors="replace").replace("\x00", "")
        else:
            decoded = chunk.decode("utf-8", errors="replace").replace("\x00", "")
        lines.append(decoded)
    return "\n".join(lines)


def _clean_probe_error(raw: str, max_len: int = 1200) -> str:
    """Strip NUL bytes, ANSI codes, and noisy timestamps while preserving readable multi-line error details."""
    text = str(raw or "").replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = _ANSI_ESCAPE_RE.sub("", text)
    lines: list[str] = []
    for line in text.splitlines():
        cleaned_line = re.sub(r"[ \t]+", " ", line).strip()
        cleaned_line = _ORT_TS_PREFIX_RE.sub("", cleaned_line).strip()
        if not cleaned_line:
            continue
        if not lines or lines[-1] != cleaned_line:
            lines.append(cleaned_line)
    cleaned = "\n".join(lines).strip()
    if len(cleaned) > max_len:
        cleaned = cleaned[: max_len - 1].rstrip() + "…"
    return cleaned or "provider unavailable"


def get_runtime_catalog(os_name: str | None = None, arch: str | None = None) -> dict[str, dict[str, Any]]:
    """Return strictly OS/architecture-filtered hardware runtime packs (empty on macOS)."""
    if os_name is None or arch is None:
        hw = detect_hardware_profile()
        os_name = os_name or hw["os_name"]
        arch = arch or hw["arch"]

    if os_name == "macOS":
        return {}

    if os_name == "Windows" and arch == "x86_64":
        return {
            WIN_OPENVINO_ID: {
                "id": WIN_OPENVINO_ID,
                "os_name": "Windows",
                "arch": "x86_64",
                "provider": "OpenVINOExecutionProvider",
                "short_label": "OpenVINO",
                "packages": ["onnxruntime-openvino", "openvino", "openvino-telemetry"],
                "package_bounds": {
                    "onnxruntime-openvino": ((1, 24, 0), (1, 25, 0)),
                    "openvino": ((2025, 4, 0), (2025, 5, 0)),
                    "openvino-telemetry": ((2023, 2, 0), (2099, 0, 0)),
                },
                "estimated_mb": 55.0,
                "prompt_eligible": True,
            },
            WIN_CUDA12_ID: {
                "id": WIN_CUDA12_ID,
                "os_name": "Windows",
                "arch": "x86_64",
                "provider": "CUDAExecutionProvider",
                "short_label": "CUDA 12",
                "packages": list(_NVIDIA_CU12_PKGS),
                "package_bounds": {
                    "onnxruntime-gpu": ((1, 19, 0), (1, 25, 0)),
                },
                "estimated_mb": 1725.0,
                "prompt_eligible": False,  # Windows NVIDIA already has fast built-in DirectML
            },
        }

    if os_name == "Linux" and arch == "x86_64":
        return {
            LINUX_CUDA12_ID: {
                "id": LINUX_CUDA12_ID,
                "os_name": "Linux",
                "arch": "x86_64",
                "provider": "CUDAExecutionProvider",
                "short_label": "CUDA 12",
                "packages": list(_NVIDIA_CU12_PKGS),
                "package_bounds": {
                    "onnxruntime-gpu": ((1, 19, 0), (1, 25, 0)),
                },
                "estimated_mb": 1830.0,
                "prompt_eligible": True,
            },
            LINUX_ROCM_ID: {
                "id": LINUX_ROCM_ID,
                "os_name": "Linux",
                "arch": "x86_64",
                "provider": "ROCMExecutionProvider",
                "short_label": "ROCm",
                "packages": ["onnxruntime-rocm"],
                "index_url_env": "FOCAL_ROCM_INDEX_URL",
                "default_index_url": "https://repo.radeon.com/rocm/manylinux/rocm-rel-7.0.2/",
                "estimated_mb": 196.0,
                "prompt_eligible": True,
            },
            LINUX_OPENVINO_ID: {
                "id": LINUX_OPENVINO_ID,
                "os_name": "Linux",
                "arch": "x86_64",
                "provider": "OpenVINOExecutionProvider",
                "short_label": "OpenVINO",
                # Linux onnxruntime-openvino wheel already bundles libopenvino natively
                "packages": ["onnxruntime-openvino"],
                "package_bounds": {
                    "onnxruntime-openvino": ((1, 24, 0), (1, 25, 0)),
                },
                "estimated_mb": 85.0,
                "prompt_eligible": True,
            },
        }

    return {}


def probe_staged_pack(site_dir: Path, provider: str, timeout: int = 60) -> tuple[bool, str]:
    """Run an isolated subprocess probe against `site_dir` before activating the runtime pack."""
    if getattr(sys, "frozen", False):
        cmd = [sys.executable, "--probe-runtime", str(site_dir), "--probe-provider", provider]
    else:
        run_server = Path(__file__).resolve().parent.parent / "scripts" / "run_server.py"
        cmd = [sys.executable, str(run_server), "--probe-runtime", str(site_dir), "--probe-provider", provider]

    kwargs: dict[str, Any] = {"capture_output": True, "timeout": timeout}
    if sys.platform == "win32":
        kwargs["creationflags"] = 0x08000000  # CREATE_NO_WINDOW
    try:
        proc = subprocess.run(cmd, **kwargs)
        err_txt = _decode_subprocess_output(proc.stderr).strip()
        out_txt = _decode_subprocess_output(proc.stdout).strip()
        msg = "\n".join(part for part in (err_txt, out_txt) if part)
        return proc.returncode == 0, msg
    except Exception as exc:
        return False, str(exc)


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            try:
                total += p.stat().st_size
            except OSError:
                pass
    return round(total / (1024 * 1024), 1)


def _read_active_pack_id(runtime_dir: Path) -> str | None:
    active_file = runtime_dir / ACTIVE_FILE_NAME
    if not active_file.is_file():
        return None
    try:
        data = json.loads(active_file.read_text(encoding="utf-8"))
        val = str(data.get("pack_id") or "").strip()
        return val or None
    except Exception:
        return None


def _recommend_packs_for_hw(hw: dict[str, Any], catalog: dict[str, dict[str, Any]]) -> tuple[str | None, list[str]]:
    """Determine (recommended_pack_id, visible_pack_ids) for the detected hardware."""
    os_name = hw.get("os_name")
    adapters_l = [str(a).lower() for a in (hw.get("gpu_adapters") or [])]
    active_gpu_l = str(hw.get("active_gpu_name") or "").lower()
    has_nvidia = any(
        token in name
        for name in (*adapters_l, active_gpu_l)
        for token in ("nvidia", "geforce", "quadro", "tesla", "rtx", "gtx")
    )
    has_amd = any("amd" in a or "radeon" in a for a in adapters_l) or (
        "amd" in active_gpu_l or "radeon" in active_gpu_l
    )
    has_intel_arc = any("intel" in a and "arc" in a for a in adapters_l) or (
        "intel" in active_gpu_l and "arc" in active_gpu_l
    )

    if os_name == "Windows":
        if hw.get("intel_igpu_only") and WIN_OPENVINO_ID in catalog:
            return WIN_OPENVINO_ID, [WIN_OPENVINO_ID]
        if has_nvidia and WIN_CUDA12_ID in catalog:
            return None, [WIN_CUDA12_ID]
        if has_intel_arc and WIN_OPENVINO_ID in catalog:
            return None, [WIN_OPENVINO_ID]
        if has_amd:
            # Built-in DirectML is already the native GPU backend for Windows AMD Radeon GPUs/APUs
            return None, []
        return None, ([WIN_OPENVINO_ID] if WIN_OPENVINO_ID in catalog else [])

    if os_name == "Linux":
        has_rocm = has_amd and Path("/dev/kfd").exists() and has_linux_rocm_libraries()
        if has_nvidia and LINUX_CUDA12_ID in catalog:
            return LINUX_CUDA12_ID, [LINUX_CUDA12_ID]
        if has_rocm and LINUX_ROCM_ID in catalog:
            return LINUX_ROCM_ID, [LINUX_ROCM_ID]
        if hw.get("intel_igpu_only") or any("intel" in a for a in adapters_l):
            if LINUX_OPENVINO_ID in catalog:
                return LINUX_OPENVINO_ID, [LINUX_OPENVINO_ID]
        if has_amd:
            return None, []
        return None, ([LINUX_OPENVINO_ID] if LINUX_OPENVINO_ID in catalog else [])

    return None, []


class RuntimeDownloadTask:
    def __init__(self, task_id: str, pack_id: str, estimated_mb: float) -> None:
        self.task_id = task_id
        self.pack_id = pack_id
        self.status = "running"
        self.stage = "resolving"
        self.percent = 0.0
        self.downloaded_mb = 0.0
        self.total_mb = float(estimated_mb)
        self.error: str | None = None
        self.activated = False
        self.restart_required = False
        self.cancel_event = threading.Event()
        self._lock = threading.Lock()
        self._subscribers: list[queue.Queue[dict[str, Any]]] = []

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "task_id": self.task_id,
                "pack_id": self.pack_id,
                "status": self.status,
                "stage": self.stage,
                "overall_percent": round(self.percent, 1),
                "downloaded_mb": round(self.downloaded_mb, 1),
                "total_mb": round(self.total_mb, 1),
                "error": self.error,
                "activated": self.activated,
                "restart_required": self.restart_required,
                "items": [
                    {
                        "id": self.pack_id,
                        "status": self.status if self.status != "running" else "downloading",
                        "stage": self.stage,
                        "percent": round(self.percent, 1),
                        "downloaded_mb": round(self.downloaded_mb, 1),
                        "total_mb": round(self.total_mb, 1),
                        "error": self.error,
                    }
                ],
            }

    def update(self, **fields: Any) -> None:
        with self._lock:
            for k, v in fields.items():
                if hasattr(self, k):
                    setattr(self, k, v)
        self._emit()

    def finish(self, status: str, error: str | None = None, *, activated: bool = False) -> None:
        with self._lock:
            self.status = status
            self.stage = status
            self.error = error
            self.activated = activated
            self.restart_required = activated
            if status == "completed":
                self.percent = 100.0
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


class RuntimePackManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._tasks: dict[str, RuntimeDownloadTask] = {}
        self._active_task_id: str | None = None
        self._cached_hw: dict[str, Any] | None = None

    def get_active_task(self) -> RuntimeDownloadTask | None:
        with self._lock:
            if self._active_task_id:
                t = self._tasks.get(self._active_task_id)
                if t and t.status == "running":
                    return t
                self._active_task_id = None
            return None

    def get_task(self, task_id: str) -> RuntimeDownloadTask | None:
        return self._tasks.get(task_id)

    def _get_hw(self, *, force_rescan: bool = False, hw_profile: dict[str, Any] | None = None) -> dict[str, Any]:
        if hw_profile is not None:
            return hw_profile
        if force_rescan or self._cached_hw is None:
            self._cached_hw = detect_hardware_profile()
        return self._cached_hw

    def get_status(
        self,
        *,
        hw_profile: dict[str, Any] | None = None,
        active_provider: str | None = None,
        settings: dict[str, Any] | None = None,
        force_rescan: bool = False,
    ) -> dict[str, Any]:
        hw = self._get_hw(force_rescan=force_rescan, hw_profile=hw_profile)
        rdir = get_runtime_dir()
        boot = get_bootstrap_state()
        configured_pack_id = _read_active_pack_id(rdir)
        loaded_pack_id = boot.get("active_pack_id")
        py_abi = current_python_abi()
        catalog = get_runtime_catalog(hw["os_name"], hw["arch"])
        rec_id, visible_ids = _recommend_packs_for_hw(hw, catalog)

        active_task = self.get_active_task()
        active_snap = active_task.snapshot() if active_task else None
        cur_provider = active_provider or hw.get("primary_provider") or "CPUExecutionProvider"

        packs_out: list[dict[str, Any]] = []
        total_disk_mb = 0.0
        for pid in visible_ids:
            spec = catalog.get(pid)
            if not spec:
                continue
            pdir = rdir / pid
            complete = (pdir / COMPLETE_MARKER).is_file() and (pdir / MANIFEST_FILE_NAME).is_file()
            abi_ok = True
            if complete:
                try:
                    man = json.loads((pdir / MANIFEST_FILE_NAME).read_text(encoding="utf-8"))
                    abi_ok = str(man.get("python_abi") or "") == py_abi
                except Exception:
                    complete = False
            disk_mb = _dir_size_mb(pdir) if complete else 0.0
            if complete:
                total_disk_mb += disk_mb

            is_downloading = bool(active_snap and active_snap["pack_id"] == pid and active_snap["status"] == "running")
            is_active_now = bool(loaded_pack_id == pid)
            is_pending_activation = bool(configured_pack_id == pid and loaded_pack_id != pid)
            packs_out.append(
                {
                    "id": pid,
                    "provider": spec["provider"],
                    "provider_label": provider_label(spec["provider"]),
                    "short_label": spec["short_label"],
                    "recommended": pid == rec_id,
                    "prompt_eligible": bool(spec.get("prompt_eligible")),
                    "installed": complete,
                    "abi_compatible": abi_ok,
                    "active": is_active_now,
                    "pending_activation": is_pending_activation,
                    "disk_mb": disk_mb,
                    "estimated_mb": float(spec["estimated_mb"]),
                    "downloading": is_downloading,
                    "download_state": active_snap if is_downloading else None,
                }
            )

        rec_pack = next((p for p in packs_out if p["id"] == rec_id), None)
        st = settings or {}
        already_optimal = bool(
            rec_pack and (rec_pack["active"] or rec_pack["pending_activation"] or cur_provider == rec_pack["provider"])
        )
        show_prompt = bool(
            rec_pack
            and rec_pack["prompt_eligible"]
            and not already_optimal
            and not st.get("runtime_prompt_dismissed", False)
        )

        return {
            "os_name": hw["os_name"],
            "arch": hw["arch"],
            "python_abi": py_abi,
            "physical_cores": int(hw.get("physical_cores") or hw.get("cpu_cores") or 1),
            "gpu_name": str(hw.get("active_gpu_name") or ""),
            "gpu_class": str(hw.get("gpu_class") or "unknown"),
            "active_provider": cur_provider,
            "active_label": provider_label(cur_provider),
            "active_pack_id": loaded_pack_id,
            "configured_pack_id": configured_pack_id,
            "pending_restart": bool(configured_pack_id != loaded_pack_id),
            "fallback_reason": boot.get("fallback_reason"),
            "recommended_pack_id": rec_id,
            "recommended_pack": rec_pack,
            "show_prompt": show_prompt,
            "total_disk_mb": round(total_disk_mb, 1),
            "active_download": active_snap,
            "packs": packs_out,
        }

    def start_download(self, pack_id: str, *, hw_profile: dict[str, Any] | None = None) -> dict[str, Any]:
        hw = self._get_hw(hw_profile=hw_profile)
        spec = get_runtime_catalog(hw["os_name"], hw["arch"]).get(pack_id)
        if not spec:
            raise ValueError(f"Unsupported runtime pack for {hw['os_name']} {hw['arch']}: {pack_id}")

        with self._lock:
            existing = self._tasks.get(self._active_task_id) if self._active_task_id else None
            if existing and existing.status == "running":
                return {"started": True, "already_running": True, "task": existing.snapshot()}
            task_id = f"rt_{uuid.uuid4().hex[:10]}"
            task = RuntimeDownloadTask(task_id, pack_id, float(spec["estimated_mb"]))
            self._tasks[task_id] = task
            self._active_task_id = task_id

        threading.Thread(target=self._run_download_task, args=(task, spec, hw), daemon=True).start()
        return {"started": True, "already_running": False, "task": task.snapshot()}

    def cancel_download(self, task_id: str) -> bool:
        task = self._tasks.get(task_id)
        if not task or task.status != "running":
            return False
        task.cancel_event.set()
        return True

    def _download_wheel_file(
        self,
        task: RuntimeDownloadTask,
        url: str,
        dest_tmp: Path,
        base_downloaded_bytes: int,
        total_pack_bytes: int,
    ) -> int:
        dest_tmp.parent.mkdir(parents=True, exist_ok=True)
        for attempt in range(1, 6):
            if task.cancel_event.is_set():
                raise InterruptedError("Téléchargement annulé.")
            existing = dest_tmp.stat().st_size if dest_tmp.exists() else 0
            headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
            try:
                with requests.get(url, headers=headers, stream=True, timeout=(20, 60), allow_redirects=True) as resp:
                    code = getattr(resp, "status_code", 200)
                    if code == 416 and existing > 0:
                        return existing
                    resp.raise_for_status()
                    resuming = code == 206 and existing > 0
                    if not resuming:
                        existing = 0
                    cl = int(resp.headers.get("Content-Length") or 0)
                    file_total = existing + cl if cl > 0 else 0
                    est_total = max(total_pack_bytes, base_downloaded_bytes + file_total, 1)
                    downloaded = existing
                    last_emit = downloaded
                    with dest_tmp.open("ab" if resuming else "wb") as f:
                        for chunk in resp.iter_content(chunk_size=131072):
                            if task.cancel_event.is_set():
                                raise InterruptedError("Téléchargement annulé.")
                            if not chunk:
                                continue
                            f.write(chunk)
                            downloaded += len(chunk)
                            if downloaded - last_emit >= 524288 or (file_total > 0 and downloaded >= file_total):
                                last_emit = downloaded
                                overall = base_downloaded_bytes + downloaded
                                task.update(
                                    stage="downloading",
                                    percent=min(88.0, (overall / est_total) * 88.0),
                                    downloaded_mb=overall / (1024 * 1024),
                                    total_mb=est_total / (1024 * 1024),
                                )
                return downloaded
            except (requests.RequestException, OSError):
                if attempt >= 5:
                    raise
                time.sleep(min(2.0 * attempt, 6.0))
        return 0

    def _run_download_task(self, task: RuntimeDownloadTask, spec: dict[str, Any], hw: dict[str, Any]) -> None:
        rdir = get_runtime_dir()
        pack_id = spec["id"]
        staging_root = rdir / ".staging" / pack_id
        wheels_dir = staging_root / "wheels"
        site_dir = staging_root / "site"
        py_abi = current_python_abi()
        np_major = _numpy_major()

        try:
            shutil.rmtree(staging_root, ignore_errors=True)
            wheels_dir.mkdir(parents=True, exist_ok=True)
            task.update(stage="resolving", percent=2.0)

            index_url = (
                os.environ.get(spec["index_url_env"]) or spec.get("default_index_url")
                if spec.get("index_url_env")
                else None
            )
            pkg_bounds_map = spec.get("package_bounds") or {}
            resolved: list[dict[str, Any]] = []
            for pkg in spec["packages"]:
                if task.cancel_event.is_set():
                    raise InterruptedError("Téléchargement annulé.")
                bounds = pkg_bounds_map.get(pkg) or _version_bounds_for_package(pkg, np_major)
                resolved.append(
                    resolve_pypi_package_wheel(
                        pkg,
                        py_abi=py_abi,
                        os_name=hw["os_name"],
                        arch=hw["arch"],
                        version_bounds=bounds,
                        index_url=index_url,
                    )
                )

            total_bytes = sum(int(w.get("size") or 0) for w in resolved)
            if total_bytes > 0:
                task.update(total_mb=round(total_bytes / (1024 * 1024), 1))

            downloaded_acc = 0
            wheel_paths: list[tuple[Path, dict[str, Any]]] = []
            for w in resolved:
                tmp_whl = wheels_dir / f"{w['filename']}.tmp"
                downloaded_acc += self._download_wheel_file(task, w["url"], tmp_whl, downloaded_acc, total_bytes)
                final_whl = wheels_dir / w["filename"]
                tmp_whl.replace(final_whl)
                wheel_paths.append((final_whl, w))

            task.update(stage="verifying", percent=90.0)
            for whl_path, w in wheel_paths:
                if task.cancel_event.is_set():
                    raise InterruptedError("Téléchargement annulé.")
                verify_sha256(whl_path, w.get("sha256", ""))

            task.update(stage="extracting", percent=93.0)
            top_levels: set[str] = set()
            for whl_path, _ in wheel_paths:
                if task.cancel_event.is_set():
                    raise InterruptedError("Téléchargement annulé.")
                top_levels |= extract_wheel_safe(whl_path, site_dir)

            rel_lib_dirs = [str(p.relative_to(site_dir.resolve())) for p in discover_native_lib_dirs(site_dir)]
            manifest = {
                "pack_id": pack_id,
                "provider": spec["provider"],
                "python_abi": py_abi,
                "os_name": hw["os_name"],
                "arch": hw["arch"],
                "top_level_packages": sorted(top_levels | {"onnxruntime"}),
                "dll_dirs": rel_lib_dirs,
                "wheels": [w["filename"] for _, w in wheel_paths],
                "installed_at": datetime.now(timezone.utc).isoformat(),
            }
            (site_dir / MANIFEST_FILE_NAME).write_text(json.dumps(manifest, indent=2), encoding="utf-8")

            task.update(stage="probing", percent=96.0)
            ok, probe_msg = probe_staged_pack(site_dir, spec["provider"])
            if not ok:
                logger.warning("Runtime probe failed for %s:\n%s", pack_id, probe_msg)
                raise RuntimeError(f"Hardware probe failed for {spec['short_label']}:\n{_clean_probe_error(probe_msg)}")

            final_dir = rdir / pack_id
            if final_dir.exists():
                shutil.rmtree(final_dir, ignore_errors=True)
            final_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(site_dir), str(final_dir))
            (final_dir / COMPLETE_MARKER).write_text("ok\n", encoding="utf-8")
            shutil.rmtree(staging_root, ignore_errors=True)

            self.activate_pack(pack_id)
            disk_mb = _dir_size_mb(final_dir) or float(spec["estimated_mb"])
            task.update(downloaded_mb=disk_mb, total_mb=disk_mb)
            task.finish("completed", activated=True)
        except InterruptedError:
            shutil.rmtree(staging_root, ignore_errors=True)
            final_dir = rdir / pack_id
            if final_dir.is_dir() and not (final_dir / COMPLETE_MARKER).is_file():
                shutil.rmtree(final_dir, ignore_errors=True)
            task.finish("cancelled")
        except Exception as exc:
            shutil.rmtree(staging_root, ignore_errors=True)
            final_dir = rdir / pack_id
            if final_dir.is_dir() and not (final_dir / COMPLETE_MARKER).is_file():
                shutil.rmtree(final_dir, ignore_errors=True)
            task.finish("error", error=str(exc))
        finally:
            with self._lock:
                if self._active_task_id == task.task_id:
                    self._active_task_id = None

    def activate_pack(self, pack_id: str) -> dict[str, Any]:
        rdir = get_runtime_dir()
        pack_dir = rdir / pack_id
        if not (pack_dir / COMPLETE_MARKER).is_file() or not (pack_dir / MANIFEST_FILE_NAME).is_file():
            raise FileNotFoundError(f"Runtime pack not installed: {pack_id}")
        manifest = json.loads((pack_dir / MANIFEST_FILE_NAME).read_text(encoding="utf-8"))
        if str(manifest.get("python_abi") or "") != current_python_abi():
            raise RuntimeError("Runtime pack ABI mismatch; please re-download this pack.")
        active_path = rdir / ACTIVE_FILE_NAME
        tmp = active_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {"pack_id": pack_id, "provider": manifest.get("provider", ""), "activated_at": datetime.now(timezone.utc).isoformat()},
                indent=2,
            ),
            encoding="utf-8",
        )
        tmp.replace(active_path)
        return {"activated": True, "pack_id": pack_id, "restart_required": True}

    def reset_to_builtin(self) -> dict[str, Any]:
        (get_runtime_dir() / ACTIVE_FILE_NAME).unlink(missing_ok=True)
        return {"reset": True, "restart_required": True}

    def delete_pack(self, pack_id: str) -> dict[str, Any]:
        active_task = self.get_active_task()
        if active_task and active_task.pack_id == pack_id:
            raise RuntimeError("Impossible de supprimer un pack en cours de téléchargement.")

        rdir = get_runtime_dir()
        if _read_active_pack_id(rdir) == pack_id:
            (rdir / ACTIVE_FILE_NAME).unlink(missing_ok=True)

        if get_bootstrap_state().get("active_pack_id") == pack_id:
            pending_file = rdir / PENDING_DELETE_FILE
            existing: list[str] = []
            if pending_file.is_file():
                try:
                    raw = json.loads(pending_file.read_text(encoding="utf-8"))
                    if isinstance(raw, list):
                        existing = [str(x) for x in raw]
                except Exception:
                    existing = []
            if pack_id not in existing:
                existing.append(pack_id)
            rdir.mkdir(parents=True, exist_ok=True)
            pending_file.write_text(json.dumps(existing), encoding="utf-8")
            return {"deleted": True, "pack_id": pack_id, "pending_restart": True}

        pack_dir = rdir / pack_id
        if pack_dir.exists():
            shutil.rmtree(pack_dir, ignore_errors=True)
        return {"deleted": True, "pack_id": pack_id, "pending_restart": False}


runtime_manager = RuntimePackManager()

__all__ = [
    "LINUX_CUDA12_ID",
    "LINUX_OPENVINO_ID",
    "LINUX_ROCM_ID",
    "RuntimeDownloadTask",
    "RuntimePackManager",
    "WIN_CUDA12_ID",
    "WIN_OPENVINO_ID",
    "_clean_probe_error",
    "_decode_subprocess_output",
    "_numpy_major",
    "_version_bounds_for_package",
    "extract_wheel_safe",
    "get_runtime_catalog",
    "probe_staged_pack",
    "resolve_pypi_package_wheel",
    "runtime_manager",
    "select_compatible_wheel",
    "verify_sha256",
]
