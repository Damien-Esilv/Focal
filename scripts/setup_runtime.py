#!/usr/bin/env python3
"""
Focal Cross-Platform Zero-Bloat Runtime Setup
----------------------------------------------
Automatically detects OS, CPU architecture, and GPU/NPU accelerators, installs
strictly the dependencies needed for that machine (avoiding duplicate OpenCV or
conflicting ONNX Runtime packages), and runs a live inference-session probe to
confirm the chosen hardware accelerator works before finishing setup.
"""
from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REQUIREMENTS_FILE = PROJECT_ROOT / "requirements.txt"
CONSTRAINTS_FILE = PROJECT_ROOT / "constraints.txt"  # exact versions, shared by tests, installers and releases

ALL_ORT_PACKAGES = (
    "onnxruntime",
    "onnxruntime-gpu",
    "onnxruntime-directml",
    "onnxruntime-rocm",
    "onnxruntime-openvino",
)

NVIDIA_CUDA12_WHEELS = (
    "nvidia-cuda-runtime-cu12",
    "nvidia-cudnn-cu12",
    "nvidia-cublas-cu12",
    "nvidia-cufft-cu12",
    "nvidia-cuda-nvrtc-cu12",
    "nvidia-curand-cu12",
)

# InsightFace dependencies excluding `onnxruntime` and GUI `opencv-python`
# (Focal already provides `opencv-python-headless` and installs the exact ORT backend).
INSIGHTFACE_EXTRA_DEPS = (
    "onnx>=1.14.0",
    "scikit-image>=0.21.0",
    "scipy>=1.11.0",
    "tqdm>=4.66.0",
)

# Dev/test dependencies excluded when building production desktop sidecars (`--production`)
DEV_ONLY_PACKAGES = frozenset({"pytest", "httpx"})


def _norm_os(sys_name: str | None = None) -> str:
    s = (sys_name or platform.system()).lower()
    if s == "darwin":
        return "macOS"
    if s == "windows":
        return "Windows"
    return "Linux"


def _norm_arch(machine: str | None = None) -> str:
    m = (machine or platform.machine() or "").lower()
    if m in ("arm64", "aarch64"):
        return "arm64"
    if m in ("amd64", "x86_64", "x64"):
        return "x86_64"
    return m or "unknown"


def _has_nvidia_gpu() -> bool:
    if shutil.which("nvidia-smi") is not None:
        try:
            proc = subprocess.run(
                ["nvidia-smi", "-L"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode == 0 and "GPU" in proc.stdout:
                return True
        except Exception:
            return True
    if os.name == "nt":
        sys_nvsmi = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe"
        if sys_nvsmi.exists():
            return True
    return False


def _has_linux_rocm() -> bool:
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    from core.hardware import has_linux_rocm_libraries

    return has_linux_rocm_libraries()


def _has_linux_intel_accel() -> bool:
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
        if "GenuineIntel" in cpuinfo:
            return True
    except OSError:
        pass
    drm = Path("/sys/class/drm")
    if drm.exists():
        for vendor_file in drm.glob("card*/device/vendor"):
            try:
                if "0x8086" in vendor_file.read_text(encoding="utf-8", errors="ignore").lower():
                    return True
            except OSError:
                pass
    return False


def _has_windows_intel_only_gpu() -> bool:
    """Return True ONLY on Windows x64 machines with an Intel iGPU (UHD/Iris) and NO NVIDIA, AMD, or Intel Arc GPU."""
    if os.name != "nt":
        return False
    try:
        if str(PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(PROJECT_ROOT))
        from core.hardware import detect_windows_gpu_info

        return bool(detect_windows_gpu_info().get("intel_igpu_only"))
    except Exception:
        pass
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_VideoController | Select-Object -ExpandProperty Name) -join '|'",
            ],
            capture_output=True,
            text=True,
            timeout=5,
        )
        names = (proc.stdout or "").lower()
        if not names:
            return False
        has_intel_igpu = "intel" in names and "arc" not in names
        has_nvidia = "nvidia" in names
        has_amd = ("amd" in names) or ("radeon" in names)
        has_intel_arc = "intel" in names and "arc" in names
        return has_intel_igpu and not has_nvidia and not has_amd and not has_intel_arc
    except Exception:
        return False


def detect_hardware_targets() -> dict[str, Any]:
    os_name = _norm_os()
    arch = _normalize_arch_local = _norm_arch()
    has_nv = _has_nvidia_gpu() if os_name in ("Windows", "Linux") else False
    return {
        "os_name": os_name,
        "arch": _normalize_arch_local,
        "has_nvidia": has_nv,
        "has_rocm": _has_linux_rocm() if os_name == "Linux" else False,
        "has_intel": (
            _has_linux_intel_accel()
            if (os_name == "Linux" and arch == "x86_64")
            else (_has_windows_intel_only_gpu() if (os_name == "Windows" and arch == "x86_64" and not has_nv) else False)
        ),
    }


def plan_runtime_candidates(targets: dict[str, Any], *, cpu_only: bool = False) -> list[dict[str, Any]]:
    """
    Build an ordered list of minimal ONNX Runtime installation plans for the detected hardware.
    Each candidate specifies:
      - packages: pip specs to install
      - optional_cuda_wheels: extra NVIDIA pip wheels only downloaded if system CUDA fails
      - provider: expected ONNX Runtime ExecutionProvider name to probe
      - label: human-readable summary
    """
    os_name = targets["os_name"]
    arch = targets["arch"]

    if os_name == "macOS":
        if arch == "x86_64":
            return [
                {
                    "packages": ["onnxruntime>=1.19.0,<=1.23.2"],
                    "optional_extra_packages": [],
                    "provider": "CPUExecutionProvider",
                    "label": "CPU (Intel macOS x86_64)",
                }
            ]
        return [
            {
                "packages": ["onnxruntime>=1.19.0"],
                "optional_extra_packages": [],
                "provider": "CoreMLExecutionProvider",
                "label": "Apple CoreML (Apple Silicon)",
            },
            {
                "packages": ["onnxruntime>=1.19.0"],
                "optional_extra_packages": [],
                "provider": "CPUExecutionProvider",
                "label": "CPU (macOS fallback)",
            },
        ]

    if cpu_only:
        return [
            {
                "packages": ["onnxruntime>=1.19.0"],
                "optional_extra_packages": [],
                "provider": "CPUExecutionProvider",
                "label": "CPU",
            }
        ]

    candidates: list[dict[str, Any]] = []
    if os_name == "Windows":
        if arch == "arm64":
            return [
                {
                    "packages": ["onnxruntime-directml>=1.19.0"],
                    "optional_extra_packages": [],
                    "provider": "DmlExecutionProvider",
                    "label": "DirectML GPU (Windows ARM64)",
                },
                {
                    "packages": ["onnxruntime>=1.19.0"],
                    "optional_extra_packages": [],
                    "provider": "CPUExecutionProvider",
                    "label": "CPU (Windows ARM64)",
                },
            ]
        if targets.get("has_nvidia") and arch == "x86_64":
            candidates.append(
                {
                    "packages": ["onnxruntime-gpu>=1.19.0,<1.25.0"],
                    "optional_extra_packages": list(NVIDIA_CUDA12_WHEELS),
                    "provider": "CUDAExecutionProvider",
                    "label": "NVIDIA CUDA",
                }
            )
        if targets.get("has_intel") and not targets.get("has_nvidia") and arch == "x86_64":
            candidates.append(
                {
                    "packages": ["onnxruntime-openvino==1.24.1"],
                    "optional_extra_packages": ["openvino==2025.4.1", "openvino-telemetry>=2023.2.1"],
                    "provider": "OpenVINOExecutionProvider",
                    "label": "Intel OpenVINO (Windows Intel CPU/iGPU)",
                }
            )
        candidates.append(
            {
                "packages": ["onnxruntime-directml>=1.19.0"],
                "optional_extra_packages": [],
                "provider": "DmlExecutionProvider",
                "label": "DirectML GPU (AMD / Intel / NVIDIA)",
            }
        )
        candidates.append(
            {
                "packages": ["onnxruntime>=1.19.0"],
                "optional_extra_packages": [],
                "provider": "CPUExecutionProvider",
                "label": "CPU",
            }
        )
        return candidates

    # Linux
    if targets.get("has_nvidia"):
        candidates.append(
            {
                "packages": ["onnxruntime-gpu>=1.19.0,<1.25.0"],
                "optional_extra_packages": list(NVIDIA_CUDA12_WHEELS) if arch == "x86_64" else [],
                "provider": "CUDAExecutionProvider",
                "label": "NVIDIA CUDA",
            }
        )
    if targets.get("has_rocm"):
        candidates.append(
            {
                "packages": ["onnxruntime-rocm>=1.19.0"],
                "extra_pip_args": ["--find-links", "https://repo.radeon.com/rocm/manylinux/rocm-rel-7.0.2/"],
                "optional_extra_packages": [],
                "provider": "ROCMExecutionProvider",
                "label": "AMD ROCm",
            }
        )
    if targets.get("has_intel") and arch == "x86_64":
        candidates.append(
            {
                "packages": ["onnxruntime-openvino==1.24.1"],
                "optional_extra_packages": [],
                "provider": "OpenVINOExecutionProvider",
                "label": "Intel OpenVINO",
            }
        )
    candidates.append(
        {
            "packages": ["onnxruntime>=1.19.0"],
            "optional_extra_packages": [],
            "provider": "CPUExecutionProvider",
            "label": "CPU",
        }
    )
    return candidates


def _pip(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess[str]:
    if args and args[0] == "install":
        args = ["install", "--constraint", str(CONSTRAINTS_FILE), *args[1:]]
    uv_bin = shutil.which("uv")
    if uv_bin and args and args[0] in ("install", "uninstall"):
        cmd = [uv_bin, "pip", args[0], "--python", sys.executable, *args[1:]]
    else:
        extra: list[str] = []
        if args and args[0] == "install":
            extra = ["--retries", "10", "--timeout", "60"]
        cmd = [sys.executable, "-m", "pip", *args[:1], *extra, *args[1:]]
    proc = subprocess.run(cmd, check=False)
    if check and proc.returncode != 0:
        print(
            "[Focal] ERROR: pip command failed. If you are on a restricted/corporate network or see "
            "TLS/certificate errors (e.g. CRYPT_E_REVOCATION_OFFLINE on Windows), check your proxy, "
            "system clock, or try another network.",
            file=sys.stderr,
        )
        raise subprocess.CalledProcessError(proc.returncode, cmd)
    return proc


def _uninstall_conflicting_ort() -> None:
    subprocess.run(
        [sys.executable, "-m", "pip", "uninstall", "-y", *ALL_ORT_PACKAGES],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def _parse_base_requirements(req_path: Path, *, production: bool = False) -> tuple[list[str], str | None]:
    """Read requirements.txt separating base packages from `insightface` and `onnxruntime`."""
    base_pkgs: list[str] = []
    insightface_spec: str | None = None
    for raw_line in req_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        pkg_name = (
            line.split(";", 1)[0]
            .split("[", 1)[0]
            .split(">=", 1)[0]
            .split("<=", 1)[0]
            .split("==", 1)[0]
            .strip()
            .lower()
        )
        if pkg_name.startswith("onnxruntime"):
            continue
        if production and pkg_name in DEV_ONLY_PACKAGES:
            continue
        if pkg_name == "insightface":
            insightface_spec = line
            continue
        base_pkgs.append(line)
    return base_pkgs, insightface_spec


def install_base_dependencies(*, production: bool = False) -> None:
    """Install app + InsightFace base dependencies without pulling duplicate OpenCV or wrong ORT."""
    base_pkgs, insightface_spec = _parse_base_requirements(REQUIREMENTS_FILE, production=production)
    print("[Focal] Installing core application dependencies...")
    _pip(["install", "--upgrade", "pip"])
    if base_pkgs:
        _pip(["install", *base_pkgs])
    _pip(["install", *INSIGHTFACE_EXTRA_DEPS])
    if insightface_spec:
        try:
            _pip(["install", "--no-deps", insightface_spec])
        except subprocess.CalledProcessError:
            # Fallback if source build needs cython on an uncommon platform
            _pip(["install", "cython"])
            _pip(["install", "--no-deps", insightface_spec])


def probe_ort_provider(provider: str) -> bool:
    """Verify in a fresh subprocess that `provider` loads and initializes an ONNX session cleanly."""
    probe_code = (
        "import sys\n"
        "import numpy as np\n"
        "import onnx\n"
        "from onnx import helper, TensorProto\n"
        "import onnxruntime as ort\n"
        "if hasattr(ort, 'preload_dlls'):\n"
        "    try: ort.preload_dlls()\n"
        "    except Exception: pass\n"
        f"target = {provider!r}\n"
        "if target not in ort.get_available_providers():\n"
        "    sys.exit(2)\n"
        "X = helper.make_tensor_value_info('X', TensorProto.FLOAT, [1, 4])\n"
        "Y = helper.make_tensor_value_info('Y', TensorProto.FLOAT, [1, 4])\n"
        "node = helper.make_node('Identity', ['X'], ['Y'])\n"
        "graph = helper.make_graph([node], 'probe', [X], [Y])\n"
        "model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid('', 13)])\n"
        "so = ort.SessionOptions()\n"
        "if target == 'OpenVINOExecutionProvider':\n"
        "    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL\n"
        "if target == 'DmlExecutionProvider':\n"
        "    so.enable_mem_pattern = False\n"
        "    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL\n"
        "provs = [target, 'CPUExecutionProvider'] if target != 'CPUExecutionProvider' else ['CPUExecutionProvider']\n"
        "sess = ort.InferenceSession(model.SerializeToString(), sess_options=so, providers=provs)\n"
        "bound = sess.get_providers()\n"
        "if target != 'CPUExecutionProvider' and (not bound or bound[0] != target):\n"
        "    sys.exit(3)\n"
        "sess.run(None, {'X': np.ones((1, 4), dtype=np.float32)})\n"
    )
    res = subprocess.run([sys.executable, "-c", probe_code], capture_output=True, text=True, timeout=45)
    return res.returncode == 0


def install_best_runtime(*, cpu_only: bool = False) -> str:
    targets = detect_hardware_targets()
    candidates = plan_runtime_candidates(targets, cpu_only=cpu_only)
    print(f"[Focal] Detected platform: {targets['os_name']} {targets['arch']}")

    for cand in candidates:
        label = cand["label"]
        provider = cand["provider"]
        pkgs = cand["packages"]
        extra_pkgs = cand.get("optional_extra_packages") or []
        extra_pip_args = cand.get("extra_pip_args") or []

        print(f"[Focal] Configuring AI runtime: {label} ({', '.join(pkgs)})...")
        _uninstall_conflicting_ort()
        try:
            _pip(["install", *extra_pip_args, *pkgs])
        except subprocess.CalledProcessError:
            print(f"[Focal] Package install failed for {label}, trying next option...")
            continue

        if probe_ort_provider(provider):
            print(f"[Focal] Verified active accelerator: {label} ({provider})")
            return provider

        # Only download extra vendor runtime wheels if system drivers/libraries were missing
        if extra_pkgs:
            print(f"[Focal] Installing minimal runtime support for {label} ({', '.join(extra_pkgs)})...")
            try:
                _pip(["install", *extra_pkgs])
                if probe_ort_provider(provider):
                    print(f"[Focal] Verified active accelerator: {label} ({provider})")
                    return provider
            except subprocess.CalledProcessError:
                pass
            subprocess.run(
                [sys.executable, "-m", "pip", "uninstall", "-y", *extra_pkgs],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )

        print(f"[Focal] {label} runtime check failed; trying fallback...")

    # Last-resort safety install
    _uninstall_conflicting_ort()
    fallback_spec = (
        "onnxruntime>=1.19.0,<=1.23.2"
        if targets["os_name"] == "macOS" and targets["arch"] == "x86_64"
        else "onnxruntime>=1.19.0"
    )
    _pip(["install", fallback_spec])
    return "CPUExecutionProvider"


def main() -> int:
    parser = argparse.ArgumentParser(description="Focal cross-platform runtime installer")
    parser.add_argument("--install-deps", action="store_true", help="Install base requirements without bloat first")
    parser.add_argument(
        "--production",
        action="store_true",
        help="Exclude dev/test packages (pytest, httpx) for lean compiled desktop sidecars",
    )
    parser.add_argument("--cpu-only", action="store_true", help="Force CPU ONNX Runtime (e.g. CI)")
    parser.add_argument(
        "--directml",
        action="store_true",
        help="Install onnxruntime-directml for Windows GPU builds (skips live GPU probe on headless CI runners)",
    )
    args = parser.parse_args()

    if args.install_deps:
        install_base_dependencies(production=args.production)
    if args.directml:
        _uninstall_conflicting_ort()
        _pip(["install", "onnxruntime-directml>=1.19.0"])
        provider = "DmlExecutionProvider"
    else:
        provider = install_best_runtime(cpu_only=args.cpu_only)
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    print(f"[Focal] Runtime ready: Python {py_ver} · Active provider: {provider}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
