"""Cross-architecture hardware detection & ONNX Runtime provider configuration."""
from __future__ import annotations

import ctypes
import json
import os
import platform
import re
import shutil
import struct
import subprocess
from pathlib import Path
from typing import Any

from core import config as _cfg
from core.config import CACHE_DIR

# Provider labels & InsightFace ctx_id mapping
_PROVIDER_META: dict[str, tuple[str, int]] = {
    "TensorrtExecutionProvider": ("NVIDIA TensorRT", 0),
    "CUDAExecutionProvider": ("NVIDIA CUDA", 0),
    "CoreMLExecutionProvider": ("Apple CoreML", 0),
    "QNNExecutionProvider": ("Qualcomm QNN", 0),
    "DmlExecutionProvider": ("DirectML GPU", 0),
    "ROCMExecutionProvider": ("AMD ROCm", 0),
    "MIGraphXExecutionProvider": ("AMD MIGraphX", 0),
    "OpenVINOExecutionProvider": ("Intel OpenVINO", 0),
    "CPUExecutionProvider": ("CPU", -1),
}

_CUDA_PRELOAD_DONE = False

_VENDOR_NVIDIA = 0x10DE
_VENDOR_AMD = 0x1002
_VENDOR_INTEL = 0x8086
_VENDOR_QUALCOMM = 0x5143
_VENDOR_MICROSOFT = 0x1414
_DXGI_ADAPTER_FLAG_SOFTWARE = 2


def _normalize_os() -> str:
    sys_name = platform.system().lower()
    if sys_name == "darwin":
        return "macOS"
    if sys_name == "windows":
        return "Windows"
    return platform.system() or "Linux"


def _normalize_arch() -> str:
    machine = (platform.machine() or "").lower()
    if machine in ("arm64", "aarch64"):
        return "arm64"
    if machine in ("amd64", "x86_64", "x64"):
        return "x86_64"
    return machine or "unknown"


def _detect_windows_physical_cores() -> int | None:
    """Count exact physical CPU cores on Windows via GetLogicalProcessorInformationEx (handles hybrid P+E & non-HT)."""
    if platform.system().lower() != "windows":
        return None
    try:
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        get_info = kernel32.GetLogicalProcessorInformationEx
        get_info.argtypes = [ctypes.c_uint, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint)]
        get_info.restype = ctypes.c_int

        relation_processor_core = 0
        length = ctypes.c_uint(0)
        get_info(relation_processor_core, None, ctypes.byref(length))
        if length.value < 8:
            return None

        buf = ctypes.create_string_buffer(length.value)
        if not get_info(relation_processor_core, ctypes.byref(buf), ctypes.byref(length)):
            return None

        raw = buf.raw[: length.value]
        offset = 0
        cores = 0
        while offset + 8 <= len(raw):
            relationship, size = struct.unpack_from("<II", raw, offset)
            if size < 8:
                break
            if relationship == relation_processor_core:
                cores += 1
            offset += size
        return cores if cores >= 1 else None
    except Exception:
        return None


def _detect_linux_physical_cores(sysfs_root: Path = Path("/sys/devices/system/cpu")) -> int | None:
    """Count exact physical CPU cores on Linux via sysfs topology (handles hybrid Intel P+E CPUs)."""
    try:
        if not sysfs_root.exists():
            return None
        unique_cores: set[str] = set()
        for cpu_dir in sorted(sysfs_root.glob("cpu[0-9]*")):
            topo = cpu_dir / "topology"
            if not topo.is_dir():
                continue
            val = ""
            for fname in ("core_cpus_list", "thread_siblings_list"):
                f = topo / fname
                if f.is_file():
                    try:
                        val = f.read_text(encoding="utf-8", errors="ignore").strip()
                    except OSError:
                        val = ""
                    if val:
                        break
            if val:
                pkg_file = topo / "physical_package_id"
                pkg = ""
                if pkg_file.is_file():
                    try:
                        pkg = pkg_file.read_text(encoding="utf-8", errors="ignore").strip()
                    except OSError:
                        pkg = ""
                unique_cores.add(f"{pkg}:{val}")
        return len(unique_cores) if unique_cores else None
    except Exception:
        return None


def detect_physical_cores(logical_cores: int) -> int:
    """Return physical CPU core count to avoid thread oversubscription on CPU inference."""
    sys_name = platform.system().lower()
    if sys_name == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "hw.physicalcpu"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            ).strip()
            val = int(out)
            if val >= 1:
                return val
        except Exception:
            pass
    elif sys_name == "windows":
        win_cores = _detect_windows_physical_cores()
        if win_cores is not None and win_cores >= 1:
            return win_cores
    elif sys_name == "linux":
        sysfs_cores = _detect_linux_physical_cores()
        if sysfs_cores is not None and sysfs_cores >= 1:
            return sysfs_cores
        try:
            cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
            pairs: set[tuple[str, str]] = set()
            phys_id = ""
            core_id = ""
            for line in cpuinfo.splitlines():
                if not line.strip():
                    if phys_id or core_id:
                        pairs.add((phys_id, core_id))
                    phys_id = ""
                    core_id = ""
                elif line.startswith("physical id"):
                    phys_id = line.split(":", 1)[-1].strip()
                elif line.startswith("core id"):
                    core_id = line.split(":", 1)[-1].strip()
            if phys_id or core_id:
                pairs.add((phys_id, core_id))
            if pairs:
                return len(pairs)
        except Exception:
            pass

    if _normalize_arch() == "arm64":
        return max(1, logical_cores)
    return max(1, logical_cores // 2 if logical_cores >= 4 else logical_cores)


def preload_onnxruntime_dlls() -> None:
    """Discover pip-bundled CUDA/cuDNN libraries (ORT >= 1.21) before inspecting providers."""
    global _CUDA_PRELOAD_DONE
    if _CUDA_PRELOAD_DONE:
        return
    try:
        import onnxruntime as ort

        preload = getattr(ort, "preload_dlls", None)
        if callable(preload):
            preload()
        _CUDA_PRELOAD_DONE = True
    except Exception:
        pass


def provider_label(provider_name: str) -> str:
    return _PROVIDER_META.get(provider_name, (provider_name, -1))[0]


def provider_ctx_id(provider_name: str) -> int:
    return _PROVIDER_META.get(provider_name, (provider_name, -1))[1]


def classify_windows_adapters(adapters: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Classify Windows DXGI/winreg display adapters into discrete vs integrated profiles
    and pick the exact DXGI `dml_device_id` (fixes hybrid NVIDIA Optimus / AMD Switchable laptops).
    """
    hw_adapters: list[dict[str, Any]] = []
    for raw in adapters:
        name = str(raw.get("name") or "").strip()
        nl = name.lower()
        vendor_id = int(raw.get("vendor_id") or 0)
        is_software = bool(raw.get("is_software")) or vendor_id == _VENDOR_MICROSOFT
        if not name or is_software or "microsoft basic render" in nl or "basic display" in nl:
            continue
        hw_adapters.append(
            {
                "index": int(raw.get("index", 0)),
                "name": name,
                "vendor_id": vendor_id,
                "vram_mb": int(raw.get("vram_mb") or 0),
                "is_software": False,
            }
        )

    names = [a["name"] for a in hw_adapters]
    discrete: list[tuple[int, int, dict[str, Any]]] = []
    amd_igpus: list[dict[str, Any]] = []
    qualcomm_gpus: list[dict[str, Any]] = []
    intel_igpus: list[dict[str, Any]] = []

    amd_discrete_tokens = ("radeon rx", " rx ", "radeon pro", "firepro", "radeon vii", "radeon r9", "radeon r7")
    amd_igpu_tokens = ("vega", "radeon(tm) graphics", "radeon graphics", "660m", "680m", "740m", "760m", "780m", "880m", "890m")

    for ad in hw_adapters:
        nl = ad["name"].lower()
        vid = ad["vendor_id"]
        vram = ad["vram_mb"]

        is_nvidia = vid == _VENDOR_NVIDIA or any(tok in nl for tok in ("nvidia", "geforce", "quadro", "rtx", "gtx", "tesla"))
        is_amd = vid == _VENDOR_AMD or "amd" in nl or "radeon" in nl
        is_intel = vid == _VENDOR_INTEL or "intel" in nl
        is_qualcomm = vid == _VENDOR_QUALCOMM or "qualcomm" in nl or "adreno" in nl

        if is_nvidia:
            discrete.append((vram, 3, ad))
        elif is_amd:
            is_known_amd_igpu = any(tok in nl for tok in amd_igpu_tokens)
            # "RX Vega 3" to "RX Vega 11" are inside Ryzen CPUs, "RX Vega 56/64" are graphics cards
            is_ryzen_vega = re.search(r"\bvega (3|6|7|8|9|10|11)\b", nl) is not None
            if not is_ryzen_vega and (
                any(tok in nl for tok in amd_discrete_tokens) or (vram >= 1024 and not is_known_amd_igpu)
            ):
                discrete.append((vram, 2, ad))
            else:
                amd_igpus.append(ad)
        elif is_intel and "arc" in nl:
            discrete.append((vram, 1, ad))
        elif is_qualcomm:
            qualcomm_gpus.append(ad)
        elif is_intel:
            intel_igpus.append(ad)

    if discrete:
        _, _, best = max(discrete, key=lambda item: (item[0], item[1]))
        return {
            "adapters": names,
            "adapter_details": hw_adapters,
            "gpu_class": "discrete_gpu",
            "dml_device_id": best["index"],
            "active_gpu_name": best["name"],
            "intel_igpu_only": False,
            "has_discrete_gpu": True,
        }
    if amd_igpus:
        best = amd_igpus[0]
        return {
            "adapters": names,
            "adapter_details": hw_adapters,
            "gpu_class": "amd_igpu",
            "dml_device_id": best["index"],
            "active_gpu_name": best["name"],
            "intel_igpu_only": False,
            "has_discrete_gpu": False,
        }
    if qualcomm_gpus:
        best = qualcomm_gpus[0]
        return {
            "adapters": names,
            "adapter_details": hw_adapters,
            "gpu_class": "qualcomm_adreno",
            "dml_device_id": best["index"],
            "active_gpu_name": best["name"],
            "intel_igpu_only": False,
            "has_discrete_gpu": False,
        }
    if intel_igpus:
        best = intel_igpus[0]
        return {
            "adapters": names,
            "adapter_details": hw_adapters,
            "gpu_class": "intel_igpu_only",
            "dml_device_id": best["index"],
            "active_gpu_name": best["name"],
            "intel_igpu_only": True,
            "has_discrete_gpu": False,
        }
    return {
        "adapters": names,
        "adapter_details": hw_adapters,
        "gpu_class": "unknown",
        "dml_device_id": 0,
        "active_gpu_name": names[0] if names else "",
        "intel_igpu_only": False,
        "has_discrete_gpu": False,
    }


def _enumerate_dxgi_adapters() -> list[dict[str, Any]]:
    """Enumerate Windows DXGI adapters via dxgi.dll (pure stdlib ctypes, ~2 ms, zero extra deps)."""
    if platform.system().lower() != "windows":
        return []
    try:
        class _GUID(ctypes.Structure):
            _fields_ = [
                ("Data1", ctypes.c_uint32),
                ("Data2", ctypes.c_uint16),
                ("Data3", ctypes.c_uint16),
                ("Data4", ctypes.c_ubyte * 8),
            ]

        class _DXGI_ADAPTER_DESC1(ctypes.Structure):
            _fields_ = [
                ("Description", ctypes.c_wchar * 128),
                ("VendorId", ctypes.c_uint),
                ("DeviceId", ctypes.c_uint),
                ("SubSysId", ctypes.c_uint),
                ("Revision", ctypes.c_uint),
                ("DedicatedVideoMemory", ctypes.c_size_t),
                ("DedicatedSystemMemory", ctypes.c_size_t),
                ("SharedSystemMemory", ctypes.c_size_t),
                ("AdapterLuid", ctypes.c_uint64),
                ("Flags", ctypes.c_uint),
            ]

        iid_factory1 = _GUID(
            0x770AAE78,
            0xF26F,
            0x4DBA,
            (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
        )

        dxgi = ctypes.windll.LoadLibrary("dxgi.dll")  # type: ignore[attr-defined]
        create_factory1 = dxgi.CreateDXGIFactory1
        create_factory1.argtypes = [ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
        create_factory1.restype = ctypes.c_long

        factory_ptr = ctypes.c_void_p()
        if create_factory1(ctypes.byref(iid_factory1), ctypes.byref(factory_ptr)) < 0 or not factory_ptr.value:
            return []

        results: list[dict[str, Any]] = []
        release_proto = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)  # type: ignore[attr-defined]
        enum_proto = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))  # type: ignore[attr-defined]
        desc_proto = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_DXGI_ADAPTER_DESC1))  # type: ignore[attr-defined]

        factory_vtable = ctypes.cast(factory_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        factory_release = release_proto(factory_vtable[2])
        enum_adapters1 = enum_proto(factory_vtable[12])

        try:
            for idx in range(16):
                adapter_ptr = ctypes.c_void_p()
                hr = enum_adapters1(factory_ptr, idx, ctypes.byref(adapter_ptr))
                if hr < 0 or not adapter_ptr.value:
                    break
                adapter_vtable = ctypes.cast(adapter_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
                adapter_release = release_proto(adapter_vtable[2])
                get_desc1 = desc_proto(adapter_vtable[10])
                try:
                    desc = _DXGI_ADAPTER_DESC1()
                    if get_desc1(adapter_ptr, ctypes.byref(desc)) >= 0:
                        results.append(
                            {
                                "index": idx,
                                "name": str(desc.Description).strip(),
                                "vendor_id": int(desc.VendorId),
                                "vram_mb": int(desc.DedicatedVideoMemory // (1024 * 1024)),
                                "is_software": bool(desc.Flags & _DXGI_ADAPTER_FLAG_SOFTWARE),
                            }
                        )
                finally:
                    adapter_release(adapter_ptr)
        finally:
            factory_release(factory_ptr)
        return results
    except Exception:
        return []


def detect_windows_gpu_info() -> dict[str, Any]:
    """
    Fast (<2 ms) Windows GPU inspection via DXGI (exact DirectML device_id + VRAM)
    with automatic fallback to winreg Display Adapter class key.
    """
    if platform.system().lower() != "windows":
        return classify_windows_adapters([])

    dxgi_adapters = _enumerate_dxgi_adapters()
    if dxgi_adapters:
        return classify_windows_adapters(dxgi_adapters)

    winreg_adapters: list[dict[str, Any]] = []
    try:
        import winreg  # type: ignore[import-not-found]

        class_key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, class_key) as root:
            for i in range(16):
                try:
                    sub_name = winreg.EnumKey(root, i)
                except OSError:
                    break
                if not sub_name.isdigit():
                    continue
                try:
                    with winreg.OpenKey(root, sub_name) as sub:
                        desc, _ = winreg.QueryValueEx(sub, "DriverDesc")
                        if desc:
                            winreg_adapters.append(
                                {
                                    "index": len(winreg_adapters),
                                    "name": str(desc).strip(),
                                    "vendor_id": 0,
                                    "vram_mb": 0,
                                    "is_software": False,
                                }
                            )
                except OSError:
                    continue
    except Exception:
        return classify_windows_adapters([])

    return classify_windows_adapters(winreg_adapters)


def has_linux_rocm_libraries(root: Path = Path("/")) -> bool:
    """
    True if ROCm itself is installed. /dev/kfd only means that the kernel sees an AMD GPU: without the ROCm
    libraries, `onnxruntime-rocm` cannot load (libMIOpen.so.1 not found).
    """
    patterns = ("opt/rocm*/lib/libMIOpen.so*", "usr/lib/*/libMIOpen.so*", "usr/lib64/libMIOpen.so*", "usr/lib/libMIOpen.so*")
    return any(next(root.glob(p), None) is not None for p in patterns)


def detect_linux_gpu_info() -> dict[str, Any]:
    """Fast (<1 ms) Linux GPU vendor inspection via /dev and /sys/class/drm."""
    if platform.system().lower() != "linux":
        return {
            "adapters": [],
            "has_nvidia": False,
            "has_rocm": False,
            "has_intel": False,
            "gpu_class": "unknown",
            "active_gpu_name": "",
            "dml_device_id": 0,
            "intel_igpu_only": False,
            "has_discrete_gpu": False,
        }

    has_nvidia = Path("/dev/nvidia0").exists() or shutil.which("nvidia-smi") is not None
    has_rocm = Path("/dev/kfd").exists() or Path("/opt/rocm").exists()
    has_intel = False
    adapters: list[str] = []

    drm = Path("/sys/class/drm")
    if drm.exists():
        for vendor_file in sorted(drm.glob("card[0-9]*/device/vendor")):
            try:
                vid = vendor_file.read_text(encoding="utf-8", errors="ignore").strip().lower()
            except OSError:
                continue
            if vid == "0x10de":
                has_nvidia = True
                adapters.append("NVIDIA GPU")
            elif vid == "0x1002":
                adapters.append("AMD Radeon GPU")
            elif vid == "0x8086":
                has_intel = True
                adapters.append("Intel GPU")

    if has_nvidia and "NVIDIA GPU" not in adapters:
        adapters.insert(0, "NVIDIA GPU")
    if has_rocm and not any("AMD" in a for a in adapters):
        adapters.append("AMD ROCm GPU")

    has_discrete = has_nvidia or has_rocm
    gpu_class = "discrete_gpu" if has_discrete else ("intel_igpu_only" if has_intel else "unknown")
    return {
        "adapters": adapters,
        "has_nvidia": has_nvidia,
        "has_rocm": has_rocm,
        "has_intel": has_intel,
        "gpu_class": gpu_class,
        "active_gpu_name": adapters[0] if adapters else "",
        "dml_device_id": 0,
        "intel_igpu_only": bool(has_intel and not has_discrete),
        "has_discrete_gpu": has_discrete,
    }


def get_provider_priority(os_name: str, arch: str, *, intel_igpu_only: bool = False) -> list[str]:
    """
    Return ONNX Runtime ExecutionProvider priority tuned per OS & CPU architecture.
    - macOS arm64: Apple Silicon ANE/Metal via CoreML -> CPU
    - macOS x86_64: Intel Macs lack ANE; CPU MLAS avoids costly CoreML graph splitting
      (opt-in CoreML on Intel via FOCAL_PREFER_COREML_INTEL=1)
    - Windows arm64: Qualcomm QNN -> DirectML (Adreno) -> CPU
    - Windows x86_64 (NVIDIA / AMD / Intel Arc): CUDA -> DirectML -> OpenVINO -> CPU
    - Windows x86_64 (Intel integrated GPU only, e.g. Iris Plus / UHD): OpenVINO -> CPU (AVX-512/AVX2) -> DirectML
      (DirectML sequential per-face dispatch on 15W Intel iGPUs is 3-6x slower than batched CPU MLAS;
       opt-in override via FOCAL_PREFER_DML_INTEL=1)
    - Linux: CUDA (optional TRT) -> ROCm / MIGraphX -> OpenVINO -> CPU
    """
    enable_trt = os.environ.get("FOCAL_ENABLE_TRT") == "1"
    if os_name == "macOS":
        if arch == "x86_64" and os.environ.get("FOCAL_PREFER_COREML_INTEL") != "1":
            return ["CPUExecutionProvider"]
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]

    if os_name == "Windows":
        if arch == "arm64":
            return [
                "QNNExecutionProvider",
                "DmlExecutionProvider",
                "CPUExecutionProvider",
            ]
        if intel_igpu_only and os.environ.get("FOCAL_PREFER_DML_INTEL") != "1":
            return [
                "OpenVINOExecutionProvider",
                "CPUExecutionProvider",
                "DmlExecutionProvider",
            ]
        order = [
            "CUDAExecutionProvider",
            "DmlExecutionProvider",
            "OpenVINOExecutionProvider",
            "CPUExecutionProvider",
        ]
        if enable_trt:
            order.insert(0, "TensorrtExecutionProvider")
        return order

    # Linux & others
    order = [
        "CUDAExecutionProvider",
        "ROCMExecutionProvider",
        "MIGraphXExecutionProvider",
        "OpenVINOExecutionProvider",
        "CPUExecutionProvider",
    ]
    if enable_trt:
        order.insert(0, "TensorrtExecutionProvider")
    return order


def _resolve_concrete_openvino_device() -> str:
    """Resolve a concrete OpenVINO device ('GPU' if exposed by OpenVINO, else 'CPU'), avoiding bare 'AUTO'."""
    try:
        from openvino import Core

        avail = [str(d) for d in Core().available_devices]
        if any(d == "GPU" or d.startswith("GPU.") for d in avail):
            return "GPU"
    except Exception:
        pass
    return "CPU"


def get_provider_options(
    provider_name: str,
    cache_root: Path | None = None,
    hw_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return provider-specific ONNX Runtime options including persistent compilation caches & DXGI device_id."""
    base_cache = cache_root or (CACHE_DIR / "_ort_cache")
    if provider_name == "CoreMLExecutionProvider":
        coreml_cache = base_cache / "coreml" / "focal_v1"
        coreml_cache.mkdir(parents=True, exist_ok=True)
        return {
            "MLComputeUnits": "ALL",
            "ModelCacheDirectory": str(coreml_cache),
        }
    if provider_name == "CUDAExecutionProvider":
        return {
            "cudnn_conv_algo_search": "HEURISTIC",
            "arena_extend_strategy": "kSameAsRequested",
        }
    if provider_name == "TensorrtExecutionProvider":
        trt_cache = base_cache / "tensorrt"
        trt_cache.mkdir(parents=True, exist_ok=True)
        return {
            "trt_fp16_enable": True,
            "trt_engine_cache_enable": True,
            "trt_engine_cache_path": str(trt_cache),
        }
    if provider_name == "ROCMExecutionProvider":
        return {
            "arena_extend_strategy": "kSameAsRequested",
        }
    if provider_name == "OpenVINOExecutionProvider":
        ov_cache = base_cache / "openvino"
        ov_cache.mkdir(parents=True, exist_ok=True)
        raw_ov_dev = os.environ.get("FOCAL_OPENVINO_DEVICE", "").strip()
        if not raw_ov_dev:
            from core.runtime_bootstrap import get_bootstrap_state

            raw_ov_dev = str(get_bootstrap_state().get("openvino_device") or "").strip()
        if not raw_ov_dev or raw_ov_dev == "AUTO":
            raw_ov_dev = _resolve_concrete_openvino_device()
        return {
            "cache_dir": str(ov_cache),
            "device_type": raw_ov_dev,
        }
    if provider_name == "DmlExecutionProvider":
        dev_id = int((hw_profile or {}).get("dml_device_id", 0))
        return {"device_id": dev_id}
    return {}


def build_session_options(provider_name: str, hw_profile: dict[str, Any]) -> Any:
    """Create ONNX Runtime SessionOptions tuned for the chosen accelerator."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3  # errors only: ArcFace batches log one harmless warning per photo otherwise
    if provider_name == "OpenVINOExecutionProvider":
        # OpenVINO EP performs its own graph fusion; ORT_ENABLE_ALL injects com.microsoft
        # FusedConv/NhwcConv contrib ops & synthetic initializers that break OpenVINO compilation.
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    else:
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if provider_name == "DmlExecutionProvider":
        # DirectML requires mem_pattern disabled and sequential execution
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    elif provider_name == "CPUExecutionProvider":
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.intra_op_num_threads = int(hw_profile.get("cpu_intra_threads", 4))
        opts.inter_op_num_threads = 1
        add_cfg = getattr(opts, "add_session_config_entry", None)
        if callable(add_cfg):
            # Disable busy-spinning to prevent 15W laptop thermal throttling & decode-thread starvation
            for key, val in (
                ("session.intra_op.allow_spinning", "0"),
                ("session.set_denormal_as_zero", "1"),
            ):
                try:
                    add_cfg(key, val)
                except Exception:
                    pass
    return opts


def build_benchmark_fingerprint(hw_profile: dict[str, Any]) -> str:
    """Build a stable hardware+runtime fingerprint for caching the DirectML-vs-CPU benchmark decision."""
    try:
        import onnxruntime as ort

        ort_ver = str(getattr(ort, "__version__", "unknown"))
    except Exception:
        ort_ver = "unknown"
    parts = [
        ort_ver,
        str(hw_profile.get("os_name", "")),
        str(hw_profile.get("arch", "")),
        str(hw_profile.get("active_gpu_name", "")),
        str(hw_profile.get("dml_device_id", 0)),
        str(hw_profile.get("physical_cores", 0)),
    ]
    return "|".join(parts)


def _default_bench_cache_path() -> Path:
    return Path(_cfg.DATA_DIR) / "hw_bench.json"


def load_cached_dml_benchmark(fingerprint: str, cache_path: Path | None = None) -> str | None:
    """Return cached winning provider ('CPUExecutionProvider' or 'DmlExecutionProvider') if fingerprint matches."""
    target = cache_path or _default_bench_cache_path()
    try:
        if not target.is_file():
            return None
        data = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or data.get("fingerprint") != fingerprint:
            return None
        winner = str(data.get("winner") or "")
        if winner in ("CPUExecutionProvider", "DmlExecutionProvider"):
            return winner
    except Exception:
        return None
    return None


def save_cached_dml_benchmark(
    fingerprint: str,
    winner: str,
    dml_sec: float,
    cpu_sec: float,
    cache_path: Path | None = None,
) -> None:
    """Atomically persist the DirectML-vs-CPU benchmark decision so subsequent launches skip benchmarking."""
    if winner not in ("CPUExecutionProvider", "DmlExecutionProvider"):
        return
    target = cache_path or _default_bench_cache_path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "fingerprint": fingerprint,
            "winner": winner,
            "dml_sec": round(float(dml_sec), 4),
            "cpu_sec": round(float(cpu_sec), 4),
        }
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(target)
    except Exception:
        pass


def detect_hardware_profile() -> dict[str, Any]:
    """
    Detect OS, CPU architecture, physical/logical core counts, and best ONNX Runtime providers.
    Works across:
      - macOS Apple Silicon (CoreML ANE/Metal) & macOS Intel x86_64 (tuned CPU MLAS)
      - Windows NVIDIA (CUDA/DirectML), AMD & Intel Arc GPUs (DirectML with exact DXGI device_id),
        Intel iGPU-only (OpenVINO / tuned CPU MLAS), ARM64 (QNN/DirectML)
      - Linux NVIDIA (CUDA), AMD (ROCm/MIGraphX), Intel (OpenVINO), tuned CPU MLAS
    """
    os_name = _normalize_os()
    arch = _normalize_arch()
    cpu_cores = os.cpu_count() or 4
    physical_cores = detect_physical_cores(cpu_cores)

    preload_onnxruntime_dlls()
    try:
        import onnxruntime as ort

        available = list(ort.get_available_providers())
    except Exception:
        available = ["CPUExecutionProvider"]

    if os_name == "Windows":
        gpu_info = detect_windows_gpu_info()
    elif os_name == "Linux":
        gpu_info = detect_linux_gpu_info()
    else:
        gpu_info = {
            "adapters": [],
            "gpu_class": "unknown",
            "active_gpu_name": "",
            "dml_device_id": 0,
            "intel_igpu_only": False,
            "has_discrete_gpu": False,
        }

    priority = get_provider_priority(os_name, arch, intel_igpu_only=bool(gpu_info.get("intel_igpu_only")))
    selected_providers = [p for p in priority if p in available]
    if "CPUExecutionProvider" not in selected_providers:
        selected_providers.append("CPUExecutionProvider")

    primary_provider = selected_providers[0]
    primary_label = provider_label(primary_provider)
    ctx_id = provider_ctx_id(primary_provider)

    # Cap CPU intra-op threads at 12 (above 12 threads, small 112x112 ArcFace convs lose speed to sync overhead)
    cpu_intra_threads = max(1, min(12, physical_cores))
    if primary_provider == "CPUExecutionProvider":
        decode_workers = 1 if physical_cores <= 4 else 2
    else:
        decode_workers = max(2, min(8, physical_cores))
    download_workers = max(4, min(12, cpu_cores))
    export_workers = max(2, min(6, physical_cores))

    active_gpu_name = str(gpu_info.get("active_gpu_name") or "")
    summary_accel = (
        f"{primary_label} ({active_gpu_name})"
        if primary_provider != "CPUExecutionProvider" and active_gpu_name
        else primary_label
    )

    return {
        "os_name": os_name,
        "arch": arch,
        "cpu_cores": cpu_cores,
        "physical_cores": physical_cores,
        "cpu_intra_threads": cpu_intra_threads,
        "gpu_adapters": list(gpu_info.get("adapters") or []),
        "gpu_class": str(gpu_info.get("gpu_class") or "unknown"),
        "active_gpu_name": active_gpu_name,
        "dml_device_id": int(gpu_info.get("dml_device_id") or 0),
        "intel_igpu_only": bool(gpu_info.get("intel_igpu_only")),
        "has_discrete_gpu": bool(gpu_info.get("has_discrete_gpu")),
        "available_providers": available,
        "providers": selected_providers,
        "primary_provider": primary_provider,
        "primary_label": primary_label,
        "ctx_id": ctx_id,
        "decode_workers": decode_workers,
        "download_workers": download_workers,
        "export_workers": export_workers,
        "summary": f"{os_name} {arch} · {physical_cores}c · {summary_accel}",
    }
