"""Cross-architecture hardware detection & ONNX Runtime provider configuration."""
from __future__ import annotations

import os
import platform
import subprocess
from pathlib import Path
from typing import Any

from core.config import CACHE_DIR

# Provider labels & InsightFace ctx_id mapping
_PROVIDER_META: dict[str, tuple[str, int]] = {
    "TensorrtExecutionProvider": ("NVIDIA TensorRT", 0),
    "CUDAExecutionProvider": ("NVIDIA CUDA", 0),
    "CoreMLExecutionProvider": ("Apple CoreML", 0),
    "DmlExecutionProvider": ("DirectML GPU", 0),
    "ROCMExecutionProvider": ("AMD ROCm", 0),
    "MIGraphXExecutionProvider": ("AMD MIGraphX", 0),
    "OpenVINOExecutionProvider": ("Intel OpenVINO", 0),
    "CPUExecutionProvider": ("CPU", -1),
}

_CUDA_PRELOAD_DONE = False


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
    elif sys_name == "linux":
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


def get_provider_priority(os_name: str, arch: str) -> list[str]:
    """
    Return ONNX Runtime ExecutionProvider priority tuned per OS & CPU architecture.
    - macOS arm64: Apple Silicon ANE/Metal via CoreML -> CPU
    - macOS x86_64: Intel Macs lack ANE; CPU MLAS avoids costly CoreML graph splitting
      (opt-in CoreML on Intel via FOCAL_PREFER_COREML_INTEL=1)
    - Windows: CUDA (optional TRT via FOCAL_ENABLE_TRT=1) -> DirectML (AMD/Intel/NVIDIA) -> OpenVINO -> CPU
    - Linux: CUDA (optional TRT) -> ROCm / MIGraphX -> OpenVINO -> CPU
    """
    enable_trt = os.environ.get("FOCAL_ENABLE_TRT") == "1"
    if os_name == "macOS":
        if arch == "x86_64" and os.environ.get("FOCAL_PREFER_COREML_INTEL") != "1":
            return ["CPUExecutionProvider"]
        return ["CoreMLExecutionProvider", "CPUExecutionProvider"]

    if os_name == "Windows":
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


def get_provider_options(provider_name: str, cache_root: Path | None = None) -> dict[str, Any]:
    """Return provider-specific ONNX Runtime options including persistent compilation caches."""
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
        return {
            "cache_dir": str(ov_cache),
            "device_type": os.environ.get("FOCAL_OPENVINO_DEVICE", "AUTO:GPU,CPU"),
        }
    if provider_name == "DmlExecutionProvider":
        return {"device_id": 0}
    return {}


def build_session_options(provider_name: str, hw_profile: dict[str, Any]) -> Any:
    """Create ONNX Runtime SessionOptions tuned for the chosen accelerator."""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    if provider_name == "DmlExecutionProvider":
        # DirectML requires mem_pattern disabled and sequential execution
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    elif provider_name == "CPUExecutionProvider":
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.intra_op_num_threads = int(hw_profile.get("cpu_intra_threads", 4))
        opts.inter_op_num_threads = 1
    return opts


def detect_hardware_profile() -> dict[str, Any]:
    """
    Detect OS, CPU architecture, physical/logical core counts, and best ONNX Runtime providers.
    Works across:
      - macOS Apple Silicon (CoreML ANE/Metal) & macOS Intel x86_64 (tuned CPU MLAS)
      - Windows NVIDIA (CUDA), AMD & Intel GPUs (DirectML), OpenVINO, CPU
      - Linux NVIDIA (CUDA), AMD (ROCm/MIGraphX), Intel (OpenVINO), CPU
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

    priority = get_provider_priority(os_name, arch)
    selected_providers = [p for p in priority if p in available]
    if "CPUExecutionProvider" not in selected_providers:
        selected_providers.append("CPUExecutionProvider")

    primary_provider = selected_providers[0]
    primary_label = provider_label(primary_provider)
    ctx_id = provider_ctx_id(primary_provider)

    # Balance CPU threads: on CPU inference leave headroom for decode prefetch; on GPU/ANE feed fast
    cpu_intra_threads = max(1, min(8, physical_cores))
    if primary_provider == "CPUExecutionProvider":
        decode_workers = max(2, min(4, max(2, physical_cores // 2)))
    else:
        decode_workers = max(2, min(8, physical_cores))
    download_workers = max(4, min(12, cpu_cores))
    export_workers = max(2, min(6, physical_cores))

    return {
        "os_name": os_name,
        "arch": arch,
        "cpu_cores": cpu_cores,
        "physical_cores": physical_cores,
        "cpu_intra_threads": cpu_intra_threads,
        "available_providers": available,
        "providers": selected_providers,
        "primary_provider": primary_provider,
        "primary_label": primary_label,
        "ctx_id": ctx_id,
        "decode_workers": decode_workers,
        "download_workers": download_workers,
        "export_workers": export_workers,
        "summary": f"{os_name} {arch} · {cpu_cores} cores · {primary_label}",
    }
