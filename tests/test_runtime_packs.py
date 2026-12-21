"""Comprehensive tests for On-Demand Hardware Runtime Packs (bootstrap, resolver, probe, API)."""
from __future__ import annotations

import hashlib
import importlib
import importlib.abc
import importlib.machinery
import json
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient


def _make_fake_wheel(dest: Path, files: dict[str, bytes]) -> tuple[Path, str]:
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in files.items():
            zf.writestr(name, content)
    digest = hashlib.sha256(dest.read_bytes()).hexdigest()
    return dest, digest


def test_runtime_catalog_os_filtering_and_prompt_eligibility(tmp_path: Path, monkeypatch):
    from core import runtime_bootstrap as rb
    from core import runtime_hub as rh

    monkeypatch.setenv("FOCAL_RUNTIME_DIR", str(tmp_path / "runtime"))
    rb._reset_bootstrap_state()

    # 1. macOS ARM64 & Intel: zero downloadable packs, zero prompt
    assert rh.get_runtime_catalog("macOS", "arm64") == {}
    assert rh.get_runtime_catalog("macOS", "x86_64") == {}
    mac_st = rh.RuntimePackManager().get_status(
        hw_profile={
            "os_name": "macOS",
            "arch": "arm64",
            "physical_cores": 11,
            "cpu_cores": 11,
            "active_gpu_name": "",
            "gpu_adapters": [],
            "gpu_class": "unknown",
            "intel_igpu_only": False,
            "primary_provider": "CoreMLExecutionProvider",
        },
        active_provider="CoreMLExecutionProvider",
        settings={"runtime_scan_completed": False, "runtime_prompt_dismissed": False},
    )
    assert mac_st["packs"] == []
    assert mac_st["show_prompt"] is False

    # 2. Windows Intel iGPU: recommends win_openvino AND shows top-bar prompt initially
    win_intel_st = rh.RuntimePackManager().get_status(
        hw_profile={
            "os_name": "Windows",
            "arch": "x86_64",
            "physical_cores": 4,
            "cpu_cores": 8,
            "active_gpu_name": "Intel(R) Iris(R) Plus Graphics",
            "gpu_adapters": ["Intel(R) Iris(R) Plus Graphics"],
            "gpu_class": "intel_igpu_only",
            "intel_igpu_only": True,
            "primary_provider": "CPUExecutionProvider",
        },
        active_provider="CPUExecutionProvider",
        settings={"runtime_scan_completed": False, "runtime_prompt_dismissed": False},
    )
    assert [p["id"] for p in win_intel_st["packs"]] == [rh.WIN_OPENVINO_ID]
    assert win_intel_st["recommended_pack_id"] == rh.WIN_OPENVINO_ID
    assert win_intel_st["show_prompt"] is True

    # 3. Windows NVIDIA: lists win_cuda12 as optional in Settings, NO top-bar prompt (Option A)
    win_nv_st = rh.RuntimePackManager().get_status(
        hw_profile={
            "os_name": "Windows",
            "arch": "x86_64",
            "physical_cores": 8,
            "cpu_cores": 16,
            "active_gpu_name": "NVIDIA GeForce RTX 4060 Laptop GPU",
            "gpu_adapters": ["Intel(R) UHD Graphics", "NVIDIA GeForce RTX 4060 Laptop GPU"],
            "gpu_class": "discrete_gpu",
            "intel_igpu_only": False,
            "primary_provider": "DmlExecutionProvider",
        },
        active_provider="DmlExecutionProvider",
        settings={"runtime_scan_completed": False, "runtime_prompt_dismissed": False},
    )
    assert [p["id"] for p in win_nv_st["packs"]] == [rh.WIN_CUDA12_ID]
    assert win_nv_st["show_prompt"] is False

    # 4. Linux NVIDIA: recommends linux_cuda12, zero Windows packs leaked
    lin_nv_st = rh.RuntimePackManager().get_status(
        hw_profile={
            "os_name": "Linux",
            "arch": "x86_64",
            "physical_cores": 8,
            "cpu_cores": 16,
            "active_gpu_name": "NVIDIA GPU",
            "gpu_adapters": ["NVIDIA GPU"],
            "gpu_class": "discrete_gpu",
            "intel_igpu_only": False,
            "primary_provider": "CPUExecutionProvider",
        },
        active_provider="CPUExecutionProvider",
        settings={"runtime_scan_completed": False, "runtime_prompt_dismissed": False},
    )
    assert [p["id"] for p in lin_nv_st["packs"]] == [rh.LINUX_CUDA12_ID]
    assert lin_nv_st["show_prompt"] is True
    assert all(not p["id"].startswith("win_") for p in lin_nv_st["packs"])


def test_pypi_wheel_resolver_sha256_and_zipslip_guard(tmp_path: Path):
    from core import runtime_hub as rh

    # Mock PyPI JSON with a newer 1.25.0 release (blocked by <1.25.0 bound) and a valid 1.24.1 release
    fake_pypi = {
        "releases": {
            "1.25.0": [
                {
                    "filename": "onnxruntime_openvino-1.25.0-cp312-cp312-win_amd64.whl",
                    "packagetype": "bdist_wheel",
                    "url": "https://files.example/ort-1.25.0.whl",
                    "digests": {"sha256": "aaa"},
                    "size": 1000,
                }
            ],
            "1.24.1": [
                {
                    "filename": "onnxruntime_openvino-1.24.1-cp312-cp312-manylinux_2_28_x86_64.whl",
                    "packagetype": "bdist_wheel",
                    "url": "https://files.example/ort-1.24.1-linux.whl",
                    "digests": {"sha256": "bbb"},
                    "size": 2000,
                },
                {
                    "filename": "onnxruntime_openvino-1.24.1-cp312-cp312-win_amd64.whl",
                    "packagetype": "bdist_wheel",
                    "url": "https://files.example/ort-1.24.1-win.whl",
                    "digests": {"sha256": "ccc"},
                    "size": 3000,
                },
            ],
        }
    }

    class FakeResp:
        def __init__(self, payload: Any, text: str = "") -> None:
            self._payload = payload
            self.text = text

        def raise_for_status(self) -> None:
            return None

        def json(self) -> Any:
            return self._payload

    bounds = rh._version_bounds_for_package("onnxruntime-openvino", numpy_major=1)
    chosen_win = rh.resolve_pypi_package_wheel(
        "onnxruntime-openvino",
        py_abi="cp312",
        os_name="Windows",
        arch="x86_64",
        version_bounds=bounds,
        http_get=lambda _u, timeout=25: FakeResp(fake_pypi),
    )
    assert chosen_win["filename"] == "onnxruntime_openvino-1.24.1-cp312-cp312-win_amd64.whl"
    assert chosen_win["sha256"] == "ccc"

    chosen_lin = rh.resolve_pypi_package_wheel(
        "onnxruntime-openvino",
        py_abi="cp312",
        os_name="Linux",
        arch="x86_64",
        version_bounds=bounds,
        http_get=lambda _u, timeout=25: FakeResp(fake_pypi),
    )
    assert chosen_lin["filename"] == "onnxruntime_openvino-1.24.1-cp312-cp312-manylinux_2_28_x86_64.whl"

    # PEP 503 simple HTML index resolution (ROCm)
    html_index = (
        '<a href="onnxruntime_rocm-1.22.0-cp312-cp312-manylinux_2_28_x86_64.whl#sha256=deadbeef">whl</a>'
    )
    chosen_rocm = rh.resolve_pypi_package_wheel(
        "onnxruntime-rocm",
        py_abi="cp312",
        os_name="Linux",
        arch="x86_64",
        version_bounds=bounds,
        index_url="https://repo.radeon.com/rocm/manylinux/rocm-rel-6.2/",
        http_get=lambda _u, timeout=25: FakeResp({}, text=html_index),
    )
    assert chosen_rocm["sha256"] == "deadbeef"
    assert chosen_rocm["filename"].startswith("onnxruntime_rocm-1.22.0-")

    # SHA256 verification + zip-slip guard
    good_whl, good_sha = _make_fake_wheel(
        tmp_path / "good.whl",
        {"dummy_pkg/__init__.py": b"VALUE = 42\n", "dummy_pkg-1.0.dist-info/METADATA": b"Name: dummy\n"},
    )
    rh.verify_sha256(good_whl, good_sha)
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        rh.verify_sha256(good_whl, "0" * 64)

    site_out = tmp_path / "site"
    tops = rh.extract_wheel_safe(good_whl, site_out)
    assert tops == {"dummy_pkg"}
    assert (site_out / "dummy_pkg" / "__init__.py").is_file()
    assert not (site_out / "dummy_pkg-1.0.dist-info").exists()

    evil_whl, _ = _make_fake_wheel(tmp_path / "evil.whl", {"../escape.txt": b"pwn"})
    with pytest.raises(RuntimeError, match="Unsafe wheel member"):
        rh.extract_wheel_safe(evil_whl, tmp_path / "site_evil")


def test_runtime_bootstrap_precedence_abi_guard_crash_rollback_and_pending_delete(tmp_path: Path):
    from core import runtime_bootstrap as rb

    rdir = tmp_path / "runtime"
    pack_dir = rdir / "test_pack"
    (pack_dir / "focal_shadow_pkg").mkdir(parents=True)
    (pack_dir / "focal_shadow_pkg" / "__init__.py").write_text("SOURCE = 'runtime_pack'\n", encoding="utf-8")
    (pack_dir / rb.COMPLETE_MARKER).write_text("ok\n", encoding="utf-8")
    (pack_dir / rb.MANIFEST_FILE_NAME).write_text(
        json.dumps(
            {
                "pack_id": "test_pack",
                "provider": "OpenVINOExecutionProvider",
                "python_abi": rb.current_python_abi(),
                "top_level_packages": ["focal_shadow_pkg"],
                "dll_dirs": [],
            }
        ),
        encoding="utf-8",
    )
    (rdir / rb.ACTIVE_FILE_NAME).write_text(json.dumps({"pack_id": "test_pack"}), encoding="utf-8")

    # Fake PyInstaller FrozenImporter sitting at index 0 before bootstrap
    class FakeFrozenLoader(importlib.abc.Loader):
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            module.SOURCE = "frozen_builtin"

    class FakeFrozenFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "focal_shadow_pkg":
                return importlib.machinery.ModuleSpec(fullname, FakeFrozenLoader())
            return None

    fake_frozen = FakeFrozenFinder()
    orig_meta = list(sys.meta_path)
    orig_path = list(sys.path)
    try:
        sys.meta_path.insert(0, fake_frozen)
        sys.modules.pop("focal_shadow_pkg", None)

        st = rb.bootstrap_active_runtime(rdir)
        assert st["active_pack_id"] == "test_pack"
        assert sys.meta_path[0] is rb._ACTIVE_FINDER
        # RuntimePackFinder must shadow FakeFrozenFinder for focal_shadow_pkg
        mod = importlib.import_module("focal_shadow_pkg")
        assert getattr(mod, "SOURCE", None) == "runtime_pack"
        # Non-pack imports return None from RuntimePackFinder (0 ms pass-through)
        assert rb._ACTIVE_FINDER.find_spec("json") is None
        assert (rdir / rb.BOOT_ATTEMPT_FILE).is_file()

        rb.mark_boot_healthy(rdir)
        assert not (rdir / rb.BOOT_ATTEMPT_FILE).is_file()

        # Simulate previous crash (stale .boot_attempt.json with dead PID) -> automatic rollback
        (rdir / rb.BOOT_ATTEMPT_FILE).write_text(json.dumps({"pack_id": "test_pack", "pid": 9999999}), encoding="utf-8")
        st_crash = rb.bootstrap_active_runtime(rdir)
        assert st_crash["active_pack_id"] is None
        assert st_crash["fallback_reason"] == "boot_crash_rollback"
        assert not (rdir / rb.ACTIVE_FILE_NAME).exists()

        # Simulate ABI mismatch after Python upgrade -> graceful skip without deleting pack
        (pack_dir / rb.MANIFEST_FILE_NAME).write_text(
            json.dumps({"pack_id": "test_pack", "provider": "OpenVINOExecutionProvider", "python_abi": "cp399"}),
            encoding="utf-8",
        )
        (rdir / rb.ACTIVE_FILE_NAME).write_text(json.dumps({"pack_id": "test_pack"}), encoding="utf-8")
        st_abi = rb.bootstrap_active_runtime(rdir)
        assert st_abi["active_pack_id"] is None
        assert st_abi["fallback_reason"] == "abi_mismatch"
        assert pack_dir.is_dir()

        # Pending delete queue cleans up locked pack on next boot
        (rdir / rb.PENDING_DELETE_FILE).write_text(json.dumps(["test_pack"]), encoding="utf-8")
        (rdir / rb.ACTIVE_FILE_NAME).unlink(missing_ok=True)
        rb.bootstrap_active_runtime(rdir)
        assert not pack_dir.exists()
        assert not (rdir / rb.PENDING_DELETE_FILE).exists()
    finally:
        sys.modules.pop("focal_shadow_pkg", None)
        sys.meta_path[:] = orig_meta
        sys.path[:] = orig_path
        rb._ACTIVE_FINDER = None
        rb._reset_bootstrap_state()


def test_runtime_api_download_probe_lifecycle_and_cleanup(tmp_path: Path, monkeypatch):
    import app as app_mod
    from core import config as cfg
    from core import runtime_bootstrap as rb
    from core import runtime_hub as rh
    from core import storage

    rdir = tmp_path / "runtime"
    monkeypatch.setenv("FOCAL_RUNTIME_DIR", str(rdir))
    monkeypatch.setattr(cfg, "RUNTIME_DIR", rdir)
    rb._reset_bootstrap_state()

    # Fake Windows Intel iGPU hardware profile
    win_intel_hw = {
        "os_name": "Windows",
        "arch": "x86_64",
        "physical_cores": 4,
        "cpu_cores": 8,
        "active_gpu_name": "Intel(R) Iris(R) Plus Graphics",
        "gpu_adapters": ["Intel(R) Iris(R) Plus Graphics"],
        "gpu_class": "intel_igpu_only",
        "intel_igpu_only": True,
        "primary_provider": "CPUExecutionProvider",
    }
    monkeypatch.setattr(rh.runtime_manager, "_cached_hw", win_intel_hw)
    monkeypatch.setattr(rh, "detect_hardware_profile", lambda: dict(win_intel_hw))

    # Startup cleanup purges .staging/ and incomplete pack dirs lacking .complete
    (rdir / ".staging" / "win_openvino").mkdir(parents=True)
    (rdir / "broken_pack").mkdir(parents=True)
    cleaned = storage.cleanup_incomplete_artifacts()
    assert cleaned["temp_files_removed"] >= 2
    assert not (rdir / ".staging").exists()
    assert not (rdir / "broken_pack").exists()

    client = TestClient(app_mod.app)

    # Initial GET /api/runtimes shows prompt on Windows Intel iGPU
    r0 = client.get("/api/runtimes")
    assert r0.status_code == 200
    d0 = r0.json()
    assert d0["show_prompt"] is True
    assert d0["recommended_pack_id"] == rh.WIN_OPENVINO_ID

    # POST /api/runtimes/scan keeps show_prompt=True while the recommended pack is NOT installed yet (persistent!)
    r_scan = client.post("/api/runtimes/scan", json={"mark_completed": True})
    assert r_scan.status_code == 200
    assert r_scan.json()["show_prompt"] is True

    # Explicitly dismissing hides the prompt until reset
    r_dis = client.post("/api/runtimes/prompt-state", json={"dismissed": True})
    assert r_dis.status_code == 200
    assert r_dis.json()["show_prompt"] is False
    r_undis = client.post("/api/runtimes/prompt-state", json={"dismissed": False})
    assert r_undis.status_code == 200
    assert r_undis.json()["show_prompt"] is True

    # Prepare a fake wheel served via mocked resolver + downloader
    whl_path, whl_sha = _make_fake_wheel(
        tmp_path / "fake_ov.whl",
        {"onnxruntime/__init__.py": b"__version__ = '1.23.2'\n", "openvino/__init__.py": b"__version__ = '2025.0'\n"},
    )
    whl_bytes = whl_path.read_bytes()

    monkeypatch.setattr(
        rh,
        "resolve_pypi_package_wheel",
        lambda pkg, **_kw: {
            "filename": f"{pkg.replace('-', '_')}-1.0-cp312-cp312-win_amd64.whl",
            "url": f"https://mock.local/{pkg}.whl",
            "sha256": whl_sha,
            "size": len(whl_bytes),
        },
    )

    class FakeStreamResp:
        status_code = 200
        headers = {"Content-Length": str(len(whl_bytes))}

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size=131072):
            yield whl_bytes

    monkeypatch.setattr(rh.requests, "get", lambda *_a, **_kw: FakeStreamResp())

    # Case 1: Probe failure rolls back cleanly without creating active.json
    monkeypatch.setattr(rh, "probe_staged_pack", lambda _dir, _prov: (False, "GPU driver error"))
    r_fail = client.post("/api/runtimes/download", json={"pack_id": rh.WIN_OPENVINO_ID})
    assert r_fail.status_code == 200
    tid_fail = r_fail.json()["task"]["task_id"]
    for _ in range(50):
        t_obj = rh.runtime_manager.get_task(tid_fail)
        if t_obj and t_obj.status != "running":
            break
        time.sleep(0.05)
    assert rh.runtime_manager.get_task(tid_fail).status == "error"
    assert not (rdir / rh.WIN_OPENVINO_ID).exists()
    assert not (rdir / rb.ACTIVE_FILE_NAME).exists()
    # Prompt MUST stay persistent after a failed download so user can retry easily
    assert client.get("/api/runtimes").json()["show_prompt"] is True

    # Case 2: Probe success installs atomically, writes .complete, and auto-activates in active.json
    monkeypatch.setattr(rh, "probe_staged_pack", lambda _dir, _prov: (True, ""))
    r_ok = client.post("/api/runtimes/download", json={"pack_id": rh.WIN_OPENVINO_ID})
    assert r_ok.status_code == 200
    tid_ok = r_ok.json()["task"]["task_id"]
    for _ in range(50):
        t_obj = rh.runtime_manager.get_task(tid_ok)
        if t_obj and t_obj.status != "running":
            break
        time.sleep(0.05)
    snap_ok = rh.runtime_manager.get_task(tid_ok).snapshot()
    assert snap_ok["status"] == "completed"
    assert snap_ok["activated"] is True
    assert (rdir / rh.WIN_OPENVINO_ID / rb.COMPLETE_MARKER).is_file()
    assert (rdir / rb.ACTIVE_FILE_NAME).is_file()
    # Once installed & activated, the top-bar prompt disappears automatically
    assert client.get("/api/runtimes").json()["show_prompt"] is False

    # Reset to built-in removes active.json
    r_reset = client.post("/api/runtimes/reset")
    assert r_reset.status_code == 200
    assert not (rdir / rb.ACTIVE_FILE_NAME).exists()

    # Re-activate writes active.json again
    r_act = client.post(f"/api/runtimes/{rh.WIN_OPENVINO_ID}/activate")
    assert r_act.status_code == 200
    assert r_act.json()["activated"] is True

    # Simulate pack currently loaded in live process -> DELETE schedules deferred deletion
    rb._reset_bootstrap_state(active_pack_id=rh.WIN_OPENVINO_ID, active_provider="OpenVINOExecutionProvider")
    r_del_active = client.delete(f"/api/runtimes/{rh.WIN_OPENVINO_ID}")
    assert r_del_active.status_code == 200
    assert r_del_active.json()["pending_restart"] is True
    assert (rdir / rb.PENDING_DELETE_FILE).is_file()

    # Non-loaded pack -> DELETE removes immediately
    rb._reset_bootstrap_state()
    r_del_now = client.delete(f"/api/runtimes/{rh.WIN_OPENVINO_ID}")
    assert r_del_now.status_code == 200
    assert r_del_now.json()["pending_restart"] is False
    assert not (rdir / rh.WIN_OPENVINO_ID).exists()


def test_runtime_probe_uses_compatible_onnx_ir_version(tmp_path: Path, monkeypatch):
    import re

    import onnx
    import onnxruntime as ort
    from onnx import helper

    from core import runtime_bootstrap as rb
    from scripts.setup_runtime import probe_ort_provider

    captured_ir: list[int | None] = []
    orig_make_model = helper.make_model

    def spy_make_model(*args, **kwargs):
        captured_ir.append(kwargs.get("ir_version"))
        return orig_make_model(*args, **kwargs)

    monkeypatch.setattr(helper, "make_model", spy_make_model)
    empty_pack = tmp_path / "empty_pack"
    empty_pack.mkdir()
    orig_meta = list(sys.meta_path)
    orig_path = list(sys.path)
    try:
        # 1. Live CPU probe executes cleanly and pins ir_version <= 9
        rc = rb.run_runtime_probe(empty_pack, "CPUExecutionProvider")
        assert rc == 0
        assert captured_ir and captured_ir[0] is not None and captured_ir[0] <= 9

        # 2. Verify serialized ONNX wire protobuf has ir_version <= 9 across ALL accelerator providers
        for provider in (
            "OpenVINOExecutionProvider",
            "CUDAExecutionProvider",
            "ROCMExecutionProvider",
            "DmlExecutionProvider",
        ):
            wire_irs: list[int] = []

            class _FakeSess:
                def __init__(self, model_bytes, **_kw):
                    parsed = onnx.load_from_string(model_bytes)
                    wire_irs.append(int(parsed.ir_version))

                def get_providers(self):
                    return [provider, "CPUExecutionProvider"]

                def run(self, _out, _feed):
                    return [None]

            monkeypatch.setattr(ort, "get_available_providers", lambda p=provider: [p, "CPUExecutionProvider"])
            monkeypatch.setattr(ort, "InferenceSession", _FakeSess)
            assert rb.run_runtime_probe(empty_pack, provider) == 0
            assert wire_irs == [8], f"Unexpected serialized IR version for {provider}: {wire_irs}"
    finally:
        sys.meta_path[:] = orig_meta
        sys.path[:] = orig_path
        rb._ACTIVE_FINDER = None
        rb._reset_bootstrap_state()

    # 3. Verify CLI installer probe (`scripts/setup_runtime.py`) also succeeds live
    assert probe_ort_provider("CPUExecutionProvider") is True

    # 4. Repo-wide static guardrail: every `make_model(...)` in core/ & scripts/ MUST explicitly set `ir_version=`
    project_root = Path(__file__).resolve().parent.parent
    checked_calls = 0
    for folder in ("core", "scripts"):
        for py_file in sorted((project_root / folder).rglob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            for match in re.finditer(r"make_model\(([^)]*)\)", src, re.S):
                checked_calls += 1
                assert "ir_version=" in match.group(1), (
                    f"{py_file.relative_to(project_root)} calls make_model(...) without explicit ir_version="
                )
    assert checked_calls >= 2


def test_runtime_abi_version_pairing_and_error_cleanup():
    from core import runtime_hub as rh

    win_cat = rh.get_runtime_catalog("Windows", "x86_64")
    win_ov = win_cat[rh.WIN_OPENVINO_ID]
    assert "onnxruntime-openvino" in win_ov["packages"]
    assert "openvino" in win_ov["packages"]
    assert "openvino-telemetry" in win_ov["packages"]

    # Verify openvino 2026.5.1 is rejected in favor of ABI-matched 2025.4.1
    fake_ov_pypi = {
        "releases": {
            "2026.5.1": [
                {
                    "filename": "openvino-2026.5.1-cp312-cp312-win_amd64.whl",
                    "packagetype": "bdist_wheel",
                    "url": "https://files.example/ov-2026.whl",
                    "digests": {"sha256": "bad"},
                    "size": 90000000,
                }
            ],
            "2025.4.1": [
                {
                    "filename": "openvino-2025.4.1-20426-cp312-cp312-win_amd64.whl",
                    "packagetype": "bdist_wheel",
                    "url": "https://files.example/ov-2025.4.1.whl",
                    "digests": {"sha256": "good"},
                    "size": 40000000,
                }
            ],
        }
    }

    class _FakeResp:
        def __init__(self, data):
            self._data = data

        def raise_for_status(self):
            return None

        def json(self):
            return self._data

    chosen_ov = rh.resolve_pypi_package_wheel(
        "openvino",
        py_abi="cp312",
        os_name="Windows",
        arch="x86_64",
        version_bounds=win_ov["package_bounds"]["openvino"],
        http_get=lambda _u, timeout=25: _FakeResp(fake_ov_pypi),
    )
    assert chosen_ov["version"] == "2025.4.1"

    # Linux OpenVINO must NOT download redundant openvino wheel (already bundled inside onnxruntime-openvino)
    lin_cat = rh.get_runtime_catalog("Linux", "x86_64")
    assert lin_cat[rh.LINUX_OPENVINO_ID]["packages"] == ["onnxruntime-openvino"]

    # CUDA 12 pack must reject CUDA 13 onnxruntime-gpu 1.32.0 and pick 1.24.4
    fake_gpu_pypi = {
        "releases": {
            "1.32.0": [
                {
                    "filename": "onnxruntime_gpu-1.32.0-cp312-cp312-win_amd64.whl",
                    "packagetype": "bdist_wheel",
                    "url": "https://files.example/ort-gpu-1.32.0.whl",
                    "digests": {"sha256": "cu13"},
                    "size": 200000000,
                }
            ],
            "1.24.4": [
                {
                    "filename": "onnxruntime_gpu-1.24.4-cp312-cp312-win_amd64.whl",
                    "packagetype": "bdist_wheel",
                    "url": "https://files.example/ort-gpu-1.24.4.whl",
                    "digests": {"sha256": "cu12"},
                    "size": 197000000,
                }
            ],
        }
    }
    chosen_gpu = rh.resolve_pypi_package_wheel(
        "onnxruntime-gpu",
        py_abi="cp312",
        os_name="Windows",
        arch="x86_64",
        version_bounds=win_cat[rh.WIN_CUDA12_ID]["package_bounds"]["onnxruntime-gpu"],
        http_get=lambda _u, timeout=25: _FakeResp(fake_gpu_pypi),
    )
    assert chosen_gpu["version"] == "1.24.4"
    assert "nvidia-cuda-nvrtc-cu12" in win_cat[rh.WIN_CUDA12_ID]["packages"]
    assert "nvidia-curand-cu12" in win_cat[rh.WIN_CUDA12_ID]["packages"]

    # Probe error sanitizer strips ANSI color codes & truncates huge stderr cleanly
    noisy = "\x1b[1;31m2026-12-21 ERROR:\x1b[0m " + ("X" * 400)
    cleaned = rh._clean_probe_error(noisy, max_len=120)
    assert "\x1b" not in cleaned
    assert len(cleaned) <= 120
    assert cleaned.endswith("…")


def test_windows_utf16le_stderr_decoding_and_clean_error_formatting():
    from core import runtime_hub as rh

    # Simulate Windows ONNX Runtime CLogSink (std::wclog -> UTF-16LE) mixed with Python UTF-8 stderr
    ort_line = (
        "\x1b[1;31m2026-12-21 20:15:11.0867784 [E:onnxruntime:Default, provider_bridge_ort.cc:2310 "
        "onnxruntime::OpenVINOProviderFactoryCreator::Create] [ERROR] [OpenVINO] Device GPU is not available\x1b[0m\r\n"
    )
    py_line = "Provider 'OpenVINOExecutionProvider' silently downgraded to ['CPUExecutionProvider']\n"
    mixed_bytes = ort_line.encode("utf-16-le") + py_line.encode("utf-8")

    decoded = rh._decode_subprocess_output(mixed_bytes)
    assert "\x00" not in decoded
    assert "Device GPU is not available" in decoded
    assert "silently downgraded" in decoded

    cleaned = rh._clean_probe_error(decoded)
    assert "\x00" not in cleaned
    assert "\x1b" not in cleaned
    assert "←" not in cleaned
    assert "2026-12-21 20:15:11.0867784" not in cleaned
    assert "Device GPU is not available" in cleaned
    assert "silently downgraded" in cleaned
    assert "\n" in cleaned


def test_windows_dll_preloading_and_openvino_auto_cpu_fallback(monkeypatch, tmp_path: Path):
    import ctypes
    import os
    import sys
    import onnxruntime as ort
    from core import hardware as hw_mod
    from core import runtime_bootstrap as rb

    # 1. Verify Windows DLL preloading loads tbb12 -> openvino -> onnxruntime_providers_shared in order
    pack_dir = tmp_path / "win_openvino"
    (pack_dir / "openvino" / "libs").mkdir(parents=True)
    (pack_dir / "onnxruntime" / "capi").mkdir(parents=True)
    for rel in (
        "openvino/libs/tbb12.dll",
        "openvino/libs/openvino.dll",
        "onnxruntime/capi/onnxruntime_providers_shared.dll",
    ):
        (pack_dir / rel).write_bytes(b"MZ")

    loaded_paths: list[str] = []
    added_dirs: list[str] = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "add_dll_directory", lambda d: added_dirs.append(d) or d, raising=False)
    monkeypatch.setattr(ctypes, "CDLL", lambda p, *a, **kw: loaded_paths.append(Path(p).name) or object())
    monkeypatch.setenv("PATH", "")

    rb.register_native_lib_dirs(pack_dir)
    assert loaded_paths == ["tbb12.dll", "openvino.dll", "onnxruntime_providers_shared.dll"]

    # 2. Verify OpenVINO probe tries concrete ["GPU", "CPU"] (never bare "AUTO" or "AUTO:GPU,CPU"),
    #    uses ORT_DISABLE_ALL, falls back to CPU, and persists manifest
    monkeypatch.delenv("FOCAL_OPENVINO_DEVICE", raising=False)
    (pack_dir / rb.MANIFEST_FILE_NAME).write_text(
        json.dumps({"pack_id": "win_openvino", "provider": "OpenVINOExecutionProvider", "python_abi": rb.current_python_abi()}),
        encoding="utf-8",
    )

    seen_devices: list[str] = []
    seen_opt_levels: list[object] = []

    class _FallbackSess:
        def __init__(self, _model_bytes, **kwargs):
            dev = kwargs["provider_options"][0]["device_type"]
            seen_devices.append(dev)
            so = kwargs.get("sess_options")
            if so is not None:
                seen_opt_levels.append(so.graph_optimization_level)
            if dev == "GPU":
                raise RuntimeError("Simulated GPU OpenCL unavailable on Gen11 Ice Lake")

        def get_providers(self):
            return ["OpenVINOExecutionProvider", "CPUExecutionProvider"]

        def run(self, _out, _feed):
            return [None]

    orig_meta = list(sys.meta_path)
    orig_path = list(sys.path)
    try:
        monkeypatch.setattr(sys, "platform", "darwin")  # skip SetErrorMode in probe
        monkeypatch.setattr(ort, "get_available_providers", lambda: ["OpenVINOExecutionProvider", "CPUExecutionProvider"])
        monkeypatch.setattr(ort, "InferenceSession", _FallbackSess)
        rc = rb.run_runtime_probe(pack_dir, "OpenVINOExecutionProvider")
        assert rc == 0
        assert seen_devices == ["GPU", "CPU"]
        assert seen_opt_levels and all(lvl == ort.GraphOptimizationLevel.ORT_DISABLE_ALL for lvl in seen_opt_levels)

        man = json.loads((pack_dir / rb.MANIFEST_FILE_NAME).read_text(encoding="utf-8"))
        assert man["openvino_device"] == "CPU"

        # 3. Verify build_session_options sets ORT_DISABLE_ALL for OpenVINO (ORT_ENABLE_ALL for CPU)
        ov_so = hw_mod.build_session_options("OpenVINOExecutionProvider", {"cpu_intra_threads": 4})
        assert ov_so.graph_optimization_level == ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        cpu_so = hw_mod.build_session_options("CPUExecutionProvider", {"cpu_intra_threads": 4})
        assert cpu_so.graph_optimization_level == ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # 4. Verify get_provider_options normalizes unset & legacy "AUTO" to concrete device (never bare "AUTO")
        rb._reset_bootstrap_state()
        default_opts = hw_mod.get_provider_options("OpenVINOExecutionProvider", cache_root=tmp_path)
        assert default_opts["device_type"] in ("CPU", "GPU")

        rb._reset_bootstrap_state(openvino_device="AUTO")
        legacy_auto_opts = hw_mod.get_provider_options("OpenVINOExecutionProvider", cache_root=tmp_path)
        assert legacy_auto_opts["device_type"] in ("CPU", "GPU")

        rb._reset_bootstrap_state(openvino_device="GPU")
        gpu_opts = hw_mod.get_provider_options("OpenVINOExecutionProvider", cache_root=tmp_path)
        assert gpu_opts["device_type"] == "GPU"
    finally:
        sys.meta_path[:] = orig_meta
        sys.path[:] = orig_path
        rb._ACTIVE_FINDER = None
        rb._reset_bootstrap_state()


def test_runtime_failed_probe_leaves_zero_staging_or_partial_files(monkeypatch, tmp_path: Path):
    import hashlib
    import zipfile
    from core import runtime_hub as rh

    rdir = tmp_path / "runtime"
    monkeypatch.setenv("FOCAL_RUNTIME_DIR", str(rdir))

    # Create a tiny valid wheel zip
    whl_src = tmp_path / "dummy.whl"
    with zipfile.ZipFile(whl_src, "w") as zf:
        zf.writestr("onnxruntime/__init__.py", "__version__ = '1.24.1'\n")
    whl_bytes = whl_src.read_bytes()
    whl_sha = hashlib.sha256(whl_bytes).hexdigest()

    monkeypatch.setattr(
        rh,
        "resolve_pypi_package_wheel",
        lambda pkg, **_kw: {
            "package": pkg,
            "version": "1.24.1",
            "filename": f"{pkg.replace('-', '_')}-1.24.1-cp312-cp312-win_amd64.whl",
            "url": f"https://files.example/{pkg}.whl",
            "sha256": whl_sha,
            "size": len(whl_bytes),
        },
    )

    def _fake_download(_self, _task, _url, dest_tmp: Path, _base: int, _total: int) -> int:
        dest_tmp.parent.mkdir(parents=True, exist_ok=True)
        dest_tmp.write_bytes(whl_bytes)
        return len(whl_bytes)

    monkeypatch.setattr(rh.RuntimePackManager, "_download_wheel_file", _fake_download)
    monkeypatch.setattr(rh, "probe_staged_pack", lambda _site, _prov: (False, "Simulated probe failure"))

    mgr = rh.RuntimePackManager()
    hw = {"os_name": "Windows", "arch": "x86_64", "physical_cores": 4, "intel_igpu_only": True}
    spec = rh.get_runtime_catalog("Windows", "x86_64")[rh.WIN_OPENVINO_ID]
    task = rh.RuntimeDownloadTask("rt_fail_test", rh.WIN_OPENVINO_ID, 55.0)
    mgr._run_download_task(task, spec, hw)

    assert task.status == "error"
    assert "Simulated probe failure" in (task.error or "")
    assert not (rdir / ".staging" / rh.WIN_OPENVINO_ID).exists()
    assert not (rdir / rh.WIN_OPENVINO_ID).exists()


def test_runtime_prompt_button_parity_and_scrollable_error_toast_css():
    project_root = Path(__file__).resolve().parent.parent
    html = (project_root / "static" / "index.html").read_text(encoding="utf-8")
    assert 'id="btn-runtime-prompt-ignore" class="btn-ghost-light btn-sm"' in html

    shell_css = (project_root / "static" / "css" / "components" / "shell.css").read_text(encoding="utf-8")
    assert ".update-runtime-actions > button" in shell_css

    results_css = (project_root / "static" / "css" / "components" / "results.css").read_text(encoding="utf-8")
    assert "white-space: pre-line;" in results_css
    assert "overflow-y: auto;" in results_css
    assert ".toast-body::-webkit-scrollbar" in results_css


def test_rocm_flat_index_post_release_cuda_linux_order_and_vendor_pack_filtering(monkeypatch, tmp_path: Path):
    import ctypes
    import os
    import sys
    from core import hardware as hw_mod
    from core import runtime_bootstrap as rb
    from core import runtime_hub as rh
    from core import wheel_resolver as wr

    # 1. PEP 440 .post3 parsing & bounds check
    assert wr._parse_ver_tuple("1.22.2.post3") == (1, 22, 2, 3)
    assert wr._parse_ver_tuple("1.22.2rc1") is None
    assert wr._within_bounds((1, 22, 2, 3), ((1, 19, 0), (1, 25, 0))) is True
    assert wr._within_bounds((1, 25, 0), ((1, 19, 0), (1, 25, 0))) is False

    # 2. Flat --find-links HTML index fallback (AMD repo.radeon.com returns 404 on /onnxruntime-rocm/)
    flat_html = '<a href="onnxruntime_rocm-1.22.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl">whl</a>'

    class _Resp:
        def __init__(self, status: int, text: str = "") -> None:
            self.status_code = status
            self.text = text

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise RuntimeError(f"HTTP {self.status_code}")

    def _fake_get(url: str, timeout: int = 25):
        if url.endswith("/onnxruntime-rocm/"):
            return _Resp(404)
        return _Resp(200, text=flat_html)

    chosen = wr.resolve_pypi_package_wheel(
        "onnxruntime-rocm",
        py_abi="cp312",
        os_name="Linux",
        arch="x86_64",
        version_bounds=((1, 19, 0), (1, 25, 0)),
        index_url="https://repo.radeon.com/rocm/manylinux/rocm-rel-7.0.2/",
        http_get=_fake_get,
    )
    assert chosen["filename"] == "onnxruntime_rocm-1.22.1-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"

    # 3. Linux CUDA 12 preloads libcublasLt.so.12 BEFORE libcublas.so.12 and skips 500MB cuDNN sub-engines
    lin_pack = tmp_path / "linux_cuda12"
    (lin_pack / "nvidia" / "cublas" / "lib").mkdir(parents=True)
    (lin_pack / "nvidia" / "cudnn" / "lib").mkdir(parents=True)
    for rel in (
        "nvidia/cublas/lib/libcublas.so.12",
        "nvidia/cublas/lib/libcublasLt.so.12",
        "nvidia/cudnn/lib/libcudnn.so.9",
        "nvidia/cudnn/lib/libcudnn_engines_precompiled.so.9",
    ):
        (lin_pack / rel).write_bytes(b"\x7fELF")

    loaded_sos: list[str] = []
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(ctypes, "CDLL", lambda p, *a, **kw: loaded_sos.append(Path(p).name) or object())
    monkeypatch.setenv("LD_LIBRARY_PATH", "")
    rb.register_native_lib_dirs(lin_pack)
    assert loaded_sos == ["libcublasLt.so.12", "libcublas.so.12", "libcudnn.so.9"]
    assert "libcudnn_engines_precompiled.so.9" not in loaded_sos

    # 4. Vendor pack filtering: Windows AMD Radeon RX/APU gets [] (never NVIDIA CUDA 12); Intel Arc gets [win_openvino]
    win_cat = rh.get_runtime_catalog("Windows", "x86_64")
    assert rh._recommend_packs_for_hw(
        {"os_name": "Windows", "gpu_adapters": ["AMD Radeon RX 7800 XT"], "active_gpu_name": "AMD Radeon RX 7800 XT", "intel_igpu_only": False},
        win_cat,
    ) == (None, [])
    assert rh._recommend_packs_for_hw(
        {"os_name": "Windows", "gpu_adapters": ["Intel(R) Arc(TM) A770 Graphics"], "active_gpu_name": "Intel(R) Arc(TM) A770 Graphics", "intel_igpu_only": False},
        win_cat,
    ) == (None, [rh.WIN_OPENVINO_ID])

    # 5. AMD Ryzen APU with 2 GB BIOS UMA classifies as amd_igpu while discrete Radeon RX classifies as discrete_gpu
    apu_info = hw_mod.classify_windows_adapters(
        [{"index": 0, "name": "AMD Radeon(TM) 780M Graphics", "vendor_id": 0x1002, "vram_mb": 2048, "is_software": False}]
    )
    assert apu_info["gpu_class"] == "amd_igpu"
    rx_info = hw_mod.classify_windows_adapters(
        [{"index": 0, "name": "AMD Radeon RX 7800 XT", "vendor_id": 0x1002, "vram_mb": 16384, "is_software": False}]
    )
    assert rx_info["gpu_class"] == "discrete_gpu"
