"""Windows/Linux system calls, simulated PCs, and faulty GPUs."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NVIDIA, AMD, INTEL, QUALCOMM, MICROSOFT = 0x10DE, 0x1002, 0x8086, 0x5143, 0x1414


# --- System calls -----------------------------------------------------------------------------------------------


def test_checking_a_process_does_not_disturb_it() -> None:
    """On Windows os.kill(pid, 0) sends Ctrl+C, and wrongly reported a running Focal as dead."""
    from core.runtime_bootstrap import is_pid_running

    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        for _ in range(3):
            assert is_pid_running(child.pid)
        time.sleep(0.3)
        assert child.poll() is None
    finally:
        child.kill()
        child.wait()
    assert not is_pid_running(child.pid)
    assert is_pid_running(os.getpid())
    assert not is_pid_running(0)


@pytest.mark.skipif(sys.platform != "win32", reason="needs PowerShell")
@pytest.mark.parametrize("text", ["C:\\Photos été\\Noël à l'école", "C:\\Users\\Zoé\\写真 😀"])
def test_windows_dialogs_return_paths_with_accents(text: str) -> None:
    from core.host_process import DIALOG_TIMEOUT, powershell_quote, run_powershell

    # The very first PowerShell of a new Windows on ARM machine can need more than a minute
    assert run_powershell(f"Write-Output {powershell_quote(text)}", timeout=DIALOG_TIMEOUT) == text
    assert run_powershell("exit 3", timeout=DIALOG_TIMEOUT) == ""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell scripts")
@pytest.mark.parametrize("program", ["zenity", "kdialog"])
def test_linux_dialogs_use_the_libraries_of_the_system(tmp_path: Path, monkeypatch, program: str) -> None:
    from core import host_process

    folder = tmp_path / "Photos été"
    folder.mkdir()
    exe = tmp_path / program
    exe.write_text(f'#!/bin/sh\nprintf "%s" "$LD_LIBRARY_PATH" > "{tmp_path}/env"\necho "{folder}"\n', encoding="utf-8")
    exe.chmod(0o755)
    monkeypatch.setattr(host_process.sys, "platform", "linux")
    monkeypatch.setattr(host_process.sys, "frozen", True, raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib/Focal/focal-server/_internal")
    monkeypatch.setenv("LD_LIBRARY_PATH_ORIG", "/opt/mine")
    assert host_process.run_linux_dialog("Choisir l'été") == str(folder)
    assert (tmp_path / "env").read_text() == "/opt/mine"
    exe.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    assert host_process.run_linux_dialog("x", zip_file=True) == ""


def test_missing_dialog_program_is_explained(tmp_path: Path, monkeypatch) -> None:
    from fastapi.testclient import TestClient

    import app as app_module
    from core import host_process
    from routes import events

    monkeypatch.setattr(events.sys, "platform", "linux")
    monkeypatch.setattr(host_process.shutil, "which", lambda _name: None)
    client = TestClient(app_module.app)
    for route in ("pick-source", "pick-folder", "pick-zip"):
        response = client.post(f"/api/{route}?prompt=Choisir")
        assert response.status_code == 501
        assert "zenity" in response.json()["detail"]


@pytest.mark.parametrize("name", ["CON", "aux", "Nul", "com1", "LPT9.photos"])
def test_reserved_windows_names_can_be_exported(tmp_path: Path, name: str) -> None:
    from core.storage import sanitize_folder_name

    folder = tmp_path / sanitize_folder_name(name)
    folder.mkdir()
    (folder / "photo.jpg").write_bytes(b"x")
    assert folder.name in os.listdir(tmp_path)
    assert sanitize_folder_name("Conrad") == "Conrad"


def test_file_names_with_dots_are_valid(tmp_path: Path) -> None:
    from fastapi import HTTPException

    from routes.shared import safe_child_path

    assert safe_child_path(tmp_path, "vacances...2024.jpg").name == "vacances...2024.jpg"
    for bad in ("..", ".", "", "../a.jpg", "a/../../b.jpg", "..\\a.jpg"):
        with pytest.raises(HTTPException):
            safe_child_path(tmp_path, bad)


def test_rocm_pack_is_only_offered_when_rocm_is_installed(tmp_path: Path, monkeypatch) -> None:
    from core import runtime_hub as rh
    from core.hardware import has_linux_rocm_libraries

    assert not has_linux_rocm_libraries(tmp_path)
    (tmp_path / "opt" / "rocm-7.0.2" / "lib").mkdir(parents=True)
    (tmp_path / "opt" / "rocm-7.0.2" / "lib" / "libMIOpen.so.1").write_bytes(b"")
    assert has_linux_rocm_libraries(tmp_path)

    hw = {"os_name": "Linux", "gpu_adapters": ["AMD Radeon GPU"], "active_gpu_name": "AMD Radeon GPU"}
    catalog = rh.get_runtime_catalog("Linux", "x86_64")
    monkeypatch.setattr(rh.Path, "exists", lambda _self: True)  # /dev/kfd is there on any recent kernel
    monkeypatch.setattr(rh, "has_linux_rocm_libraries", lambda: False)
    assert rh._recommend_packs_for_hw(hw, catalog) == (None, [])
    monkeypatch.setattr(rh, "has_linux_rocm_libraries", lambda: True)
    assert rh._recommend_packs_for_hw(hw, catalog) == (rh.LINUX_ROCM_ID, [rh.LINUX_ROCM_ID])


# --- Simulated Windows PCs --------------------------------------------------------------------------------------

BASIC = ("Microsoft Basic Render Driver", MICROSOFT, 0)
UHD, IRIS = ("Intel(R) UHD Graphics 770", INTEL, 128), ("Intel(R) Iris(R) Xe Graphics", INTEL, 128)
R780M = ("AMD Radeon(TM) 780M Graphics", AMD, 512)
PCS = {
    # name: (adapters as listed by Windows, GPU used, class, first provider, pack recommended, packs visible)
    "desktop RTX 4090": ([("NVIDIA GeForce RTX 4090", NVIDIA, 24564), BASIC], 0, "discrete_gpu", "Dml", None, ["win_cuda12"]),
    "desktop RTX + Intel UHD first": ([UHD, ("NVIDIA GeForce RTX 3060", NVIDIA, 12288), BASIC], 1, "discrete_gpu", "Dml", None, ["win_cuda12"]),
    "laptop RTX + Iris Xe": ([IRIS, ("NVIDIA GeForce RTX 4060 Laptop GPU", NVIDIA, 8188), BASIC], 1, "discrete_gpu", "Dml", None, ["win_cuda12"]),
    "laptop RTX + Radeon 780M": ([R780M, ("NVIDIA GeForce RTX 4070 Laptop GPU", NVIDIA, 8188), BASIC], 1, "discrete_gpu", "Dml", None, ["win_cuda12"]),
    "old GTX 1050": ([("NVIDIA GeForce GTX 1050", NVIDIA, 2048), BASIC], 0, "discrete_gpu", "Dml", None, ["win_cuda12"]),
    "workstation Quadro": ([("Quadro P2000", NVIDIA, 5120), BASIC], 0, "discrete_gpu", "Dml", None, ["win_cuda12"]),
    "Radeon RX 7800 XT": ([("AMD Radeon RX 7800 XT", AMD, 16368), BASIC], 0, "discrete_gpu", "Dml", None, []),
    "Radeon RX + Ryzen iGPU": ([("AMD Radeon(TM) Graphics", AMD, 512), ("AMD Radeon RX 6700 XT", AMD, 12272), BASIC], 1, "discrete_gpu", "Dml", None, []),
    "Radeon RX Vega 56": ([("Radeon RX Vega 56", AMD, 8176), BASIC], 0, "discrete_gpu", "Dml", None, []),
    "Ryzen 780M alone": ([R780M, BASIC], 0, "amd_igpu", "Dml", None, []),
    "Ryzen 2400G (RX Vega 11 inside the CPU)": ([("AMD Radeon(TM) RX Vega 11 Graphics", AMD, 2048), BASIC], 0, "amd_igpu", "Dml", None, []),
    "Intel Arc A770": ([UHD, ("Intel(R) Arc(TM) A770 Graphics", INTEL, 16256), BASIC], 1, "discrete_gpu", "Dml", None, ["win_openvino"]),
    "Intel Iris Xe alone": ([IRIS, BASIC], 0, "intel_igpu_only", "CPU", "win_openvino", ["win_openvino"]),
    "Intel UHD alone": ([UHD, BASIC], 0, "intel_igpu_only", "CPU", "win_openvino", ["win_openvino"]),
    "Snapdragon X": ([("Qualcomm(R) Adreno(TM) X1-85 GPU", QUALCOMM, 0), BASIC], 0, "qualcomm_adreno", "Dml", None, ["win_openvino"]),
    "virtual machine": ([BASIC], 0, "unknown", "Dml", None, ["win_openvino"]),
    "no adapter at all": ([], 0, "unknown", "Dml", None, ["win_openvino"]),
}


@pytest.mark.parametrize("pc", PCS)
def test_simulated_windows_pc(monkeypatch, pc: str) -> None:
    import onnxruntime as ort

    from core import hardware as hw
    from core import runtime_hub as rh

    adapters, used, gpu_class, first, recommended, visible = PCS[pc]
    raw = [
        {"index": i, "name": name, "vendor_id": vendor, "vram_mb": vram, "is_software": vendor == MICROSOFT}
        for i, (name, vendor, vram) in enumerate(adapters)
    ]
    monkeypatch.setattr(hw, "_normalize_os", lambda: "Windows")
    monkeypatch.setattr(hw, "_normalize_arch", lambda: "x86_64")
    monkeypatch.setattr(hw, "detect_windows_gpu_info", lambda: hw.classify_windows_adapters(raw))
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["DmlExecutionProvider", "CPUExecutionProvider"])
    profile = hw.detect_hardware_profile()
    assert profile["gpu_class"] == gpu_class
    assert profile["dml_device_id"] == used
    assert profile["providers"][0] == f"{first}ExecutionProvider"
    assert profile["providers"].count("CPUExecutionProvider") == 1
    assert hw.get_provider_options("DmlExecutionProvider", hw_profile=profile) == {"device_id": used}
    assert rh._recommend_packs_for_hw(profile, rh.get_runtime_catalog("Windows", "x86_64")) == (recommended, visible)


# --- Faulty GPUs ------------------------------------------------------------------------------------------------

HW = {"os_name": "Windows", "arch": "x86_64", "active_gpu_name": "Faulty GPU", "dml_device_id": 0, "physical_cores": 4}
DML = "DmlExecutionProvider"


@pytest.fixture
def data_dir(tmp_path: Path, monkeypatch) -> Path:
    from core import config

    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    return tmp_path


def _launch_and_crash(data_dir: Path) -> int:
    code = (
        "import os\nfrom core import gpu_guard\n"
        f"with gpu_guard.first_use('faces', {DML!r}, {HW!r}):\n    os._exit(77)\n"
    )
    env = {**os.environ, "FOCAL_DATA_DIR": str(data_dir)}
    return subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, env=env, capture_output=True, timeout=60).returncode


def test_gpu_that_kills_focal_is_skipped_after_two_crashes(data_dir: Path, monkeypatch) -> None:
    from core import gpu_guard

    assert _launch_and_crash(data_dir) == 77
    with gpu_guard.first_use("faces", DML, HW):  # one crash may be the user closing the window: try again
        pass
    assert _launch_and_crash(data_dir) == 77  # the success above reset the counter
    assert _launch_and_crash(data_dir) == 77
    for _ in range(2):
        with pytest.raises(gpu_guard.GpuSkipped):
            with gpu_guard.first_use("faces", DML, HW):
                raise AssertionError("must not run")
    with gpu_guard.first_use("faces", "CPUExecutionProvider", HW):  # never blocked
        pass
    with gpu_guard.first_use("faces", DML, {**HW, "active_gpu_name": "New GPU"}):
        pass
    now = time.time()
    monkeypatch.setattr(gpu_guard.time, "time", lambda: now + gpu_guard.RETRY_AFTER_SECONDS + 60)
    with gpu_guard.first_use("faces", DML, HW):  # the driver may have been updated since
        pass


def test_python_errors_do_not_count_as_crashes(data_dir: Path) -> None:
    from core import gpu_guard

    for _ in range(4):
        with pytest.raises(ValueError):
            with gpu_guard.first_use("faces", DML, HW):
                raise ValueError("driver error")


class _Session:
    def __init__(self, session, fail_at: int = 0, spoil: float = 0.0) -> None:
        self.session, self.fail_at, self.spoil, self.calls = session, fail_at, spoil, 0

    def __getattr__(self, name: str):
        return getattr(self.session, name)

    def get_providers(self) -> list[str]:
        return [DML, "CPUExecutionProvider"]

    def run(self, *args, **kwargs):
        self.calls += 1
        if self.fail_at and self.calls >= self.fail_at:
            raise RuntimeError("887A0006: The GPU will not respond to more commands (DXGI_ERROR_DEVICE_HUNG)")
        out = self.session.run(*args, **kwargs)
        return [np.asarray(o) * np.nan if np.isnan(self.spoil) else np.roll(o, 1, axis=-1) for o in out] if self.spoil else out


@pytest.mark.parametrize(
    "fault",
    [
        "refuses to load",
        "detection fails on the first photo",
        "recognition fails on the first photo",
        "fails on the third photo",
        "wrong numbers",
        "NaN",
    ],
)
def test_faulty_gpu_gives_the_same_faces_as_the_cpu(data_dir: Path, monkeypatch, fault: str) -> None:
    """Real models; the GPU is simulated by CPU sessions that fail like a real driver."""
    import cv2
    import insightface

    models = os.environ.get("FOCAL_E2E_MODELS_DIR", "")
    if not models or not (Path(models) / "insightface").is_dir():
        pytest.skip("FOCAL_E2E_MODELS_DIR is not set")
    from core import config
    from core.face_engine import FaceEngine

    monkeypatch.setattr(config, "INSIGHTFACE_ROOT", Path(models) / "insightface")
    monkeypatch.setenv("FOCAL_OFFLINE_TESTS", "0")
    monkeypatch.setattr("core.model_hub.is_model_installed", lambda _id: True)
    photo = cv2.imread(str(Path(insightface.__file__).parent / "data" / "images" / "t1.jpg"))
    photos = [photo, photo[:, ::-1].copy(), photo, photo[:600].copy()]

    def analyse(engine: FaceEngine) -> list[list[dict]]:
        return [engine._extract_faces_from_bgr(engine.ensure_loaded(), p) for p in photos]

    reference = FaceEngine()
    reference._hardware = {**reference._hardware, "providers": ["CPUExecutionProvider"]}
    want = analyse(reference)
    assert [len(faces) for faces in want][:3] == [6, 6, 6]

    engine = FaceEngine()
    engine._hardware = {**engine._hardware, **HW, "providers": [DML, "CPUExecutionProvider"], "gpu_class": "discrete_gpu"}
    build = engine._build_face_analysis
    loads: list[str] = []

    def fake_build(cls, name, providers, options, sess_options):
        loads.append(providers[0])
        if providers[0] != DML:
            return build(cls, name, providers, options, sess_options)
        if fault == "refuses to load":
            raise RuntimeError("887A0004: The specified device interface is not supported (DXGI_ERROR_UNSUPPORTED)")
        app = build(cls, name, ["CPUExecutionProvider"], [{}], None)
        det, rec = app.models["detection"], app.models["recognition"]
        # each session already runs twice while loading: warm-up, then comparison with the CPU
        det.session = _Session(det.session, fail_at={"detection fails on the first photo": 3, "fails on the third photo": 5}.get(fault, 0))
        rec.session = _Session(
            rec.session,
            fail_at=3 if fault == "recognition fails on the first photo" else 0,
            spoil={"wrong numbers": 1.0, "NaN": float("nan")}.get(fault, 0.0),
        )
        return app

    monkeypatch.setattr(engine, "_build_face_analysis", fake_build)
    got = analyse(engine)
    assert loads[0] == DML
    assert engine.active_provider == "CPUExecutionProvider"
    assert [len(faces) for faces in got] == [len(faces) for faces in want]
    for got_faces, want_faces in zip(got, want):
        for g, w in zip(got_faces, want_faces):
            assert float(g["embedding"] @ w["embedding"]) > 0.999


@pytest.mark.parametrize("fault", ["refuses to load", "fails on the first photo", "wrong numbers", "NaN", "NaN later", "healthy"])
def test_faulty_gpu_gives_the_same_pets_as_the_cpu(data_dir: Path, monkeypatch, fault: str) -> None:
    models = Path(os.environ.get("FOCAL_E2E_MODELS_DIR", ""))
    if not (models / "pet_detector").is_dir() or not (models / "pet_reid_base").is_dir():
        pytest.skip("FOCAL_E2E_MODELS_DIR is not set or has no pet model")
    data = pytest.importorskip("skimage.data")
    import onnxruntime as ort

    from core import pet_engine as pe

    specs = {
        pe.PET_DETECTOR_ID: {"required_files": [models / "pet_detector" / "mdv6-yolov9c-int8.onnx"]},
        pe.pet_reid_id_for_variant("base"): {"required_files": [models / "pet_reid_base" / "model.onnx"]},
    }
    monkeypatch.setattr(pe, "is_model_installed", lambda _id: True)
    monkeypatch.setattr(pe, "get_model_specs", lambda: specs)
    cat = data.chelsea()[:, :, ::-1].copy()

    reference = pe.PetEngine("base")
    reference._hardware = {**reference._hardware, "providers": ["CPUExecutionProvider"]}
    want = reference.extract_pets_from_bgr(cat)
    assert len(want) == 1

    build = ort.InferenceSession

    def fake_session(model, sess_options=None, providers=None, provider_options=None, **_kw):
        if not providers or providers[0] != DML:
            return build(model, sess_options=sess_options, providers=providers, provider_options=provider_options)
        if fault == "refuses to load":
            raise RuntimeError("887A0004: The specified device interface is not supported (DXGI_ERROR_UNSUPPORTED)")
        # already runs twice while loading: warm-up, then comparison with the CPU
        session = _Session(
            build(model, providers=["CPUExecutionProvider"]),
            fail_at=3 if fault == "fails on the first photo" else 0,
            spoil={"wrong numbers": 1.0, "NaN": float("nan")}.get(fault, 0.0),
        )
        if fault == "NaN later":
            run = session.run

            def later(*args, **kwargs):
                out = run(*args, **kwargs)
                return [np.asarray(o) * np.nan for o in out] if session.calls >= 3 else out

            session.run = later
        return session

    monkeypatch.setattr(ort, "InferenceSession", fake_session)
    engine = pe.PetEngine("base")
    engine._hardware = {**engine._hardware, **HW, "providers": [DML, "CPUExecutionProvider"], "gpu_class": "discrete_gpu"}
    got = engine.extract_pets_from_bgr(cat)
    assert engine.active_provider == (DML if fault == "healthy" else "CPUExecutionProvider")
    assert len(got) == 1
    assert float(got[0]["embedding"] @ want[0]["embedding"]) > 0.999


def test_photos_are_decoded_gently_while_pets_are_detected_on_the_cpu(tmp_path: Path, monkeypatch) -> None:
    import threading

    import cv2

    from core import pipeline as pl

    photos = []
    for i in range(12):
        photos.append(tmp_path / f"p{i}.jpg")
        cv2.imwrite(str(photos[-1]), np.full((64, 64, 3), 120, dtype=np.uint8))
    monkeypatch.setattr(pl.engine, "ensure_loaded", lambda: object())
    monkeypatch.setattr(pl.engine, "_active_provider", DML)
    monkeypatch.setattr(pl.engine, "_hardware", {**pl.engine._hardware, "physical_cores": 8, "decode_workers": 6})
    monkeypatch.setattr(pl.engine, "_extract_faces_from_bgr", lambda _app, _bgr: [])
    monkeypatch.setattr(pl.pet_engine, "ensure_loaded", lambda variant=None: None)
    monkeypatch.setattr(pl.pet_engine, "_active_provider", DML)
    monkeypatch.setattr(pl.pet_engine, "extract_pets_from_bgr", lambda _bgr: [])
    names: set[str] = set()
    load = pl.FaceEngine.load_image_bgr

    def spy(path: Path):
        names.add(threading.current_thread().name)
        time.sleep(0.02)
        return load(path)

    monkeypatch.setattr(pl.FaceEngine, "load_image_bgr", staticmethod(spy))
    for provider, most in (("CPUExecutionProvider", 2), (DML, 6)):
        names.clear()
        monkeypatch.setattr(pl.pet_engine, "_detector_provider", provider)
        pl.index_event_media(photos, tmp_path / f"{provider}.npz", include_humans=True, include_pets=True)
        assert 0 < len(names) <= most
    assert len(names) > 2


def test_server_stops_when_the_focal_window_is_killed() -> None:
    """Task Manager, a crash or the end of a Linux session kill Focal without closing its window."""
    server = (
        "import os, sys, time; from core.host_process import stop_with_parent; stop_with_parent(int(sys.argv[1]));"
        " print(os.getpid(), flush=True); time.sleep(60)"
    )
    window = f"import os, subprocess, sys; subprocess.Popen([sys.executable, '-c', {server!r}, str(os.getpid())]).wait()"
    app = subprocess.Popen([sys.executable, "-c", window], stdout=subprocess.PIPE, text=True, cwd=PROJECT_ROOT)
    assert app.stdout
    pid = int(app.stdout.readline())
    # the server shares this pipe: it closes when the server is gone
    closed = threading.Thread(target=app.stdout.read, daemon=True)
    closed.start()
    closed.join(1.5)
    assert closed.is_alive(), "the server must keep running while Focal is open"
    app.kill()
    app.wait()
    closed.join(8)
    if closed.is_alive():
        os.kill(pid, signal.SIGTERM)
        pytest.fail("the server is still running after Focal was killed")


def test_windows_n_editions_get_an_explanation(tmp_path: Path, monkeypatch) -> None:
    """Windows N has no Media Foundation, required by OpenCV: Focal could not start, without saying why."""
    from core import host_process
    from scripts import run_server

    system32 = tmp_path / "System32"
    system32.mkdir()
    shown: list[str] = []
    monkeypatch.setattr(host_process, "show_windows_error", shown.append)
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("SystemRoot", str(tmp_path))
    assert not host_process.has_windows_media_libraries()
    assert run_server.explain_missing_media_libraries() and "Media Feature Pack" in shown[0]
    for name in host_process.WINDOWS_MEDIA_LIBRARIES:
        (system32 / name).write_bytes(b"")
    assert host_process.has_windows_media_libraries()
    assert not run_server.explain_missing_media_libraries() and len(shown) == 1


@pytest.mark.skipif(sys.platform != "win32", reason="Windows only")
def test_this_windows_has_the_media_libraries() -> None:
    from core.host_process import has_windows_media_libraries

    assert has_windows_media_libraries()
