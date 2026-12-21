"""
Pre-boot On-Demand Hardware Runtime Pack Loader (Zero Third-Party Dependencies)
------------------------------------------------------------------------------
Executed at the very top of `scripts/run_server.py` BEFORE `app`, `uvicorn`,
or `onnxruntime` are imported. Guarantees:
  1. `RuntimePackFinder` takes precedence over PyInstaller's `PyiFrozenFinder`
     strictly for the pack's declared top-level packages (0 ms overhead elsewhere).
  2. Native library search paths are registered before importing ORT (`os.add_dll_directory`
     on Windows with retained handles; `RTLD_GLOBAL` preloading on Linux).
  3. Automatic ABI compatibility check & crash-loop rollback (`boot_attempt.json`)
     so a stale or broken pack can never prevent Focal from starting.
  4. Deferred deletion of Windows-locked active packs (`.pending_delete.json`).
  5. Isolated `--probe-runtime` verification runner.
"""
from __future__ import annotations

import ctypes
import importlib.abc
import importlib.machinery
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

ACTIVE_FILE_NAME = "active.json"
MANIFEST_FILE_NAME = "manifest.json"
COMPLETE_MARKER = ".complete"
BOOT_ATTEMPT_FILE = ".boot_attempt.json"
PENDING_DELETE_FILE = ".pending_delete.json"

_DLL_DIR_HANDLES: list[Any] = []
_LOADED_CDLLS: list[Any] = []
_ACTIVE_FINDER: RuntimePackFinder | None = None

_BOOTSTRAP_STATE: dict[str, Any] = {
    "active_pack_id": None,
    "active_provider": None,
    "pack_dir": None,
    "openvino_device": None,
    "fallback_reason": None,
    "boot_healthy": False,
}


def current_python_abi() -> str:
    return f"cp{sys.version_info.major}{sys.version_info.minor}"


def get_runtime_dir() -> Path:
    env_rt = os.environ.get("FOCAL_RUNTIME_DIR")
    if env_rt:
        return Path(env_rt).expanduser().resolve()
    from core import config as cfg

    return Path(cfg.RUNTIME_DIR)


def get_bootstrap_state() -> dict[str, Any]:
    return dict(_BOOTSTRAP_STATE)


def _reset_bootstrap_state(**overrides: Any) -> dict[str, Any]:
    _BOOTSTRAP_STATE.clear()
    _BOOTSTRAP_STATE.update(
        {
            "active_pack_id": None,
            "active_provider": None,
            "pack_dir": None,
            "openvino_device": None,
            "fallback_reason": None,
            "boot_healthy": False,
        }
    )
    _BOOTSTRAP_STATE.update(overrides)
    return dict(_BOOTSTRAP_STATE)


class RuntimePackFinder(importlib.abc.MetaPathFinder):
    """Shadows bundled packages in `sys.meta_path` strictly for a runtime pack's top-level names."""

    def __init__(self, pack_dir: Path, top_level_packages: set[str]) -> None:
        self.pack_dir = Path(pack_dir).resolve()
        self.top_level_packages = {p.strip() for p in top_level_packages if p and p.strip()}

    def find_spec(self, fullname: str, path: Any = None, target: Any = None):
        root = fullname.split(".", 1)[0]
        if root not in self.top_level_packages:
            return None
        search_path = [str(self.pack_dir)] if path is None else list(path)
        return importlib.machinery.PathFinder.find_spec(fullname, search_path, target)


def discover_native_lib_dirs(pack_dir: Path, rel_lib_dirs: list[str] | None = None) -> list[Path]:
    """Locate native DLL/.so directories inside an extracted runtime pack."""
    root = Path(pack_dir).resolve()
    candidates: list[Path] = []
    if rel_lib_dirs:
        for rel in rel_lib_dirs:
            p = (root / rel).resolve()
            if p.is_dir() and (p == root or root in p.parents):
                candidates.append(p)

    for rel in ("onnxruntime/capi", "openvino/libs", "rocm/lib"):
        p = root / rel
        if p.is_dir():
            candidates.append(p)

    nvidia_root = root / "nvidia"
    if nvidia_root.is_dir():
        for sub in sorted(nvidia_root.iterdir()):
            if not sub.is_dir():
                continue
            for leaf in ("bin", "lib"):
                p = sub / leaf
                if p.is_dir():
                    candidates.append(p)

    seen: set[Path] = set()
    ordered: list[Path] = []
    for c in candidates:
        rc = c.resolve()
        if rc not in seen:
            seen.add(rc)
            ordered.append(rc)
    return ordered


def register_native_lib_dirs(pack_dir: Path, rel_lib_dirs: list[str] | None = None) -> list[Path]:
    """Register OS native library paths before importing ONNX Runtime from `pack_dir`."""
    dirs = discover_native_lib_dirs(pack_dir, rel_lib_dirs)
    if not dirs:
        return []

    if sys.platform == "win32":
        add_dll_dir = getattr(os, "add_dll_directory", None)
        path_entries = [str(d) for d in dirs]
        for d in dirs:
            if callable(add_dll_dir):
                try:
                    _DLL_DIR_HANDLES.append(add_dll_dir(str(d)))
                except OSError:
                    pass
        cur_path = os.environ.get("PATH", "")
        os.environ["PATH"] = os.pathsep.join(path_entries + ([cur_path] if cur_path else []))
        # Preload core pack DLLs in dependency order so Windows LoadLibraryExW(LOAD_WITH_ALTERED_SEARCH_PATH)
        # binds to the pack's own DLLs instead of PyInstaller's _internal directory.
        root = Path(pack_dir).resolve()
        for rel_parts in (
            ("openvino", "libs", "tbb12.dll"),
            ("openvino", "libs", "tbbbind_2_5.dll"),
            ("openvino", "libs", "openvino.dll"),
            ("onnxruntime", "capi", "onnxruntime_providers_shared.dll"),
        ):
            dll_path = root.joinpath(*rel_parts)
            if dll_path.is_file():
                try:
                    _LOADED_CDLLS.append(ctypes.CDLL(str(dll_path)))
                except OSError:
                    pass
    elif sys.platform.startswith("linux"):
        rtld_global = getattr(ctypes, "RTLD_GLOBAL", 0)
        for d in dirs:
            # Skip onnxruntime/capi pybind extension; preload dependent vendor libs (tbb/openvino/cuda)
            if d.name == "capi" and d.parent.name == "onnxruntime":
                continue
            for so in sorted(d.glob("lib*.so*")):
                if not so.is_file() or "pybind11" in so.name:
                    continue
                try:
                    _LOADED_CDLLS.append(ctypes.CDLL(str(so), mode=rtld_global))
                except OSError:
                    pass
    return dirs


def activate_runtime_pack_dir(
    pack_dir: Path,
    top_level_packages: list[str] | set[str] | None = None,
    lib_dirs: list[str] | None = None,
) -> RuntimePackFinder:
    """Attach `pack_dir` ahead of PyInstaller's FrozenImporter in `sys.meta_path`."""
    global _ACTIVE_FINDER
    resolved = Path(pack_dir).resolve()

    if top_level_packages is None:
        manifest_path = resolved / MANIFEST_FILE_NAME
        if manifest_path.is_file():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                top_level_packages = manifest.get("top_level_packages") or []
                if lib_dirs is None:
                    lib_dirs = manifest.get("dll_dirs")
            except Exception:
                top_level_packages = []
    pkgs = set(top_level_packages or ("onnxruntime", "openvino", "nvidia"))
    pkgs.add("onnxruntime")

    register_native_lib_dirs(resolved, lib_dirs)

    if _ACTIVE_FINDER is not None and _ACTIVE_FINDER in sys.meta_path:
        sys.meta_path.remove(_ACTIVE_FINDER)
    finder = RuntimePackFinder(resolved, pkgs)
    sys.meta_path.insert(0, finder)
    _ACTIVE_FINDER = finder

    pack_str = str(resolved)
    if pack_str not in sys.path:
        sys.path.insert(0, pack_str)
    return finder


def _is_pid_running(pid: int) -> bool:
    if pid <= 0:
        return False
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False


def _process_pending_deletes(runtime_dir: Path) -> int:
    pending_file = runtime_dir / PENDING_DELETE_FILE
    if not pending_file.is_file():
        return 0
    removed = 0
    try:
        raw = json.loads(pending_file.read_text(encoding="utf-8"))
        pack_ids = raw if isinstance(raw, list) else []
    except Exception:
        pack_ids = []
    for pid in pack_ids:
        clean = str(pid or "").strip()
        if not clean or "/" in clean or "\\" in clean or ".." in clean or clean.startswith("."):
            continue
        target = (runtime_dir / clean).resolve()
        if target.parent == runtime_dir.resolve() and target.is_dir():
            shutil.rmtree(target, ignore_errors=True)
            removed += 1
    try:
        pending_file.unlink(missing_ok=True)
    except OSError:
        pass
    return removed


def bootstrap_active_runtime(runtime_dir: Path | None = None) -> dict[str, Any]:
    """
    Load the user-selected hardware runtime pack before `onnxruntime` is imported.
    Automatically rolls back to built-in runtime on ABI mismatch, missing files, or prior boot crash.
    """
    rdir = Path(runtime_dir).resolve() if runtime_dir is not None else get_runtime_dir()
    if not rdir.exists():
        return _reset_bootstrap_state()

    _process_pending_deletes(rdir)

    active_path = rdir / ACTIVE_FILE_NAME
    if not active_path.is_file():
        return _reset_bootstrap_state()

    try:
        active_data = json.loads(active_path.read_text(encoding="utf-8"))
        pack_id = str(active_data.get("pack_id") or "").strip()
    except Exception:
        active_path.unlink(missing_ok=True)
        return _reset_bootstrap_state(fallback_reason="missing_or_corrupt")

    if not pack_id or "/" in pack_id or "\\" in pack_id or ".." in pack_id:
        active_path.unlink(missing_ok=True)
        return _reset_bootstrap_state(fallback_reason="missing_or_corrupt")

    # Crash-loop guard: if a prior process wrote .boot_attempt.json for this pack and died before startup finished
    attempt_path = rdir / BOOT_ATTEMPT_FILE
    if attempt_path.is_file():
        try:
            prev = json.loads(attempt_path.read_text(encoding="utf-8"))
            prev_pid = int(prev.get("pid") or 0)
            prev_pack = str(prev.get("pack_id") or "")
            if prev_pack == pack_id and not _is_pid_running(prev_pid):
                active_path.unlink(missing_ok=True)
                attempt_path.unlink(missing_ok=True)
                return _reset_bootstrap_state(fallback_reason="boot_crash_rollback")
        except Exception:
            attempt_path.unlink(missing_ok=True)

    pack_dir = (rdir / pack_id).resolve()
    manifest_path = pack_dir / MANIFEST_FILE_NAME
    complete_path = pack_dir / COMPLETE_MARKER
    if not pack_dir.is_dir() or not complete_path.is_file() or not manifest_path.is_file():
        active_path.unlink(missing_ok=True)
        return _reset_bootstrap_state(fallback_reason="missing_or_corrupt")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        active_path.unlink(missing_ok=True)
        return _reset_bootstrap_state(fallback_reason="missing_or_corrupt")

    if str(manifest.get("python_abi") or "") != current_python_abi():
        # Keep files on disk so user can see ABI mismatch notice or delete/re-download; do not load
        return _reset_bootstrap_state(fallback_reason="abi_mismatch")

    try:
        attempt_tmp = attempt_path.with_suffix(".tmp")
        attempt_tmp.write_text(json.dumps({"pack_id": pack_id, "pid": os.getpid()}), encoding="utf-8")
        attempt_tmp.replace(attempt_path)
    except OSError:
        pass

    activate_runtime_pack_dir(
        pack_dir,
        top_level_packages=manifest.get("top_level_packages"),
        lib_dirs=manifest.get("dll_dirs"),
    )
    return _reset_bootstrap_state(
        active_pack_id=pack_id,
        active_provider=str(manifest.get("provider") or ""),
        pack_dir=str(pack_dir),
        openvino_device=str(manifest.get("openvino_device") or "") or None,
        fallback_reason=None,
        boot_healthy=False,
    )


def mark_boot_healthy(runtime_dir: Path | None = None) -> None:
    """Clear `.boot_attempt.json` once FastAPI has started cleanly."""
    rdir = Path(runtime_dir).resolve() if runtime_dir is not None else get_runtime_dir()
    attempt_path = rdir / BOOT_ATTEMPT_FILE
    try:
        attempt_path.unlink(missing_ok=True)
    except OSError:
        pass
    _BOOTSTRAP_STATE["boot_healthy"] = True


def run_runtime_probe(pack_dir: Path, provider: str) -> int:
    """
    Isolated subprocess probe verifying that `pack_dir` loads cleanly, exposes `provider`,
    binds an InferenceSession to `provider` (no silent CPU downgrade), and executes inference.
    """
    if sys.platform == "win32":
        try:
            # Suppress blocking Windows modal DLL/crash popups (SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX)
            ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002)  # type: ignore[attr-defined]
        except Exception:
            pass
    try:
        activate_runtime_pack_dir(pack_dir)
        import numpy as np
        import onnxruntime as ort
        from onnx import TensorProto, helper

        preload = getattr(ort, "preload_dlls", None)
        if callable(preload):
            try:
                preload()
            except Exception:
                pass

        avail = list(ort.get_available_providers())
        if provider not in avail:
            sys.stderr.write(f"Provider {provider!r} not available in pack (available={avail})\n")
            return 2

        x_info = helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, 4])
        y_info = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, 4])
        node = helper.make_node("Identity", ["X"], ["Y"])
        graph = helper.make_graph([node], "focal_runtime_probe", [x_info], [y_info])
        model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)])

        so = ort.SessionOptions()
        provs = [provider, "CPUExecutionProvider"] if provider != "CPUExecutionProvider" else ["CPUExecutionProvider"]
        with tempfile.TemporaryDirectory(prefix="focal-rt-probe-") as tmp_dir:
            if provider == "OpenVINOExecutionProvider":
                env_dev = os.environ.get("FOCAL_OPENVINO_DEVICE", "").strip()
                ov_devices = [env_dev] if env_dev else ["AUTO", "CPU"]
                last_err: str | None = None
                last_rc = 1
                for ov_dev in ov_devices:
                    try:
                        sess = ort.InferenceSession(
                            model.SerializeToString(),
                            sess_options=so,
                            providers=provs,
                            provider_options=[{"cache_dir": tmp_dir, "device_type": ov_dev}, {}],
                        )
                        bound = list(sess.get_providers())
                        if not bound or bound[0] != provider:
                            last_err = f"Provider {provider!r} silently downgraded to {bound} (device_type={ov_dev})"
                            last_rc = 3
                            continue
                        sess.run(None, {"X": np.ones((1, 4), dtype=np.float32)})
                        manifest_path = Path(pack_dir).resolve() / MANIFEST_FILE_NAME
                        if manifest_path.is_file():
                            try:
                                man = json.loads(manifest_path.read_text(encoding="utf-8"))
                                if isinstance(man, dict):
                                    man["openvino_device"] = ov_dev
                                    manifest_path.write_text(json.dumps(man, indent=2), encoding="utf-8")
                            except Exception:
                                pass
                        return 0
                    except Exception as exc:
                        last_err = f"Runtime probe error ({provider}, device_type={ov_dev}): {exc}"
                        last_rc = 1
                if last_err:
                    sys.stderr.write(last_err + "\n")
                return last_rc

            prov_opts: list[dict[str, Any]] = []
            for p in provs:
                if p == "CUDAExecutionProvider":
                    prov_opts.append({"cudnn_conv_algo_search": "HEURISTIC", "arena_extend_strategy": "kSameAsRequested"})
                elif p == "ROCMExecutionProvider":
                    prov_opts.append({"arena_extend_strategy": "kSameAsRequested"})
                else:
                    prov_opts.append({})

            sess = ort.InferenceSession(
                model.SerializeToString(),
                sess_options=so,
                providers=provs,
                provider_options=prov_opts,
            )
            bound = list(sess.get_providers())
            if provider != "CPUExecutionProvider" and (not bound or bound[0] != provider):
                sys.stderr.write(f"Provider {provider!r} silently downgraded to {bound}\n")
                return 3
            sess.run(None, {"X": np.ones((1, 4), dtype=np.float32)})
        return 0
    except Exception as exc:
        sys.stderr.write(f"Runtime probe error ({provider}): {exc}\n")
        return 1
