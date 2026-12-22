"""Regression tests for bugs found by running Focal end to end on real Linux/Windows/macOS machines."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.skipif(sys.platform == "win32", reason="install.sh is the macOS/Linux installer")
@pytest.mark.parametrize("plus", ["+", "%2B"])
def test_install_sh_finds_standalone_python_whatever_the_url_encoding(tmp_path: Path, plus: str) -> None:
    """GitHub returns `cpython-3.12.x%2B2026...` in browser_download_url: install.sh must accept both forms."""
    targets = ("x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu", "x86_64-apple-darwin", "aarch64-apple-darwin")
    base = "https://github.com/astral-sh/python-build-standalone/releases/download/20261215"
    assets = [
        {"browser_download_url": f"{base}/cpython-3.{minor}{plus}20261215-{target}-{kind}.tar.gz"}
        for minor in ("11.18", "12.16", "13.18")
        for target in targets
        for kind in ("install_only_stripped", "install_only")
    ]
    (tmp_path / "release.json").write_text(json.dumps({"assets": assets}), encoding="utf-8")

    # A tarball shaped like the real one, served by a stub `curl`
    fake_bin = tmp_path / "payload" / "python" / "bin"
    fake_bin.mkdir(parents=True)
    (fake_bin / "python3").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    (fake_bin / "python3").chmod(0o755)
    subprocess.run(["tar", "-czf", str(tmp_path / "py.tar.gz"), "-C", str(tmp_path / "payload"), "python"], check=True)
    stub_dir = tmp_path / "stub"
    stub_dir.mkdir()
    (stub_dir / "curl").write_text(
        "#!/usr/bin/env bash\n"
        'case "$*" in\n'
        f'  *api.github.com*) cat "{tmp_path}/release.json" ;;\n'
        "  *)\n"
        f'    printf "%s\\n" "$*" > "{tmp_path}/download.txt"\n'
        '    while [ "$#" -gt 0 ]; do [ "$1" = "-o" ] && out="$2"; shift; done\n'
        f'    cp "{tmp_path}/py.tar.gz" "$out" ;;\n'
        "esac\n",
        encoding="utf-8",
    )
    (stub_dir / "curl").chmod(0o755)

    focal_dir = tmp_path / "Focal"
    focal_dir.mkdir()
    functions = (PROJECT_ROOT / "install.sh").read_text(encoding="utf-8").split('\nPYTHON_BIN=""\n', 1)[0]
    (focal_dir / "functions.sh").write_text(functions + "\ninstall_isolated_python312\n", encoding="utf-8")
    bash = shutil.which("bash")
    assert bash
    proc = subprocess.run(
        [bash, str(focal_dir / "functions.sh")],
        capture_output=True,
        text=True,
        env={**os.environ, "PATH": f"{stub_dir}{os.pathsep}{os.environ['PATH']}", "LANG": "en_US.UTF-8"},
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().endswith("/.python/python/bin/python3")
    requested = (tmp_path / "download.txt").read_text(encoding="utf-8")
    assert f"cpython-3.12.16{plus}20261215-" in requested
    assert "stripped" not in requested


def test_local_photo_map_keeps_photos_sharing_a_name(tmp_path: Path) -> None:
    """Cameras restart at IMG_0001: two folders often hold different photos with the same name."""
    from core.scraper import build_local_photo_map

    for rel in ("IMG_1.jpg", "101CANON/IMG_7.jpg", "102CANON/IMG_7.JPG", "a/b/IMG_7.jpg", "a_b/IMG_7.jpg", "seule.jpg"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_bytes(rel.encode())
    photo_map = build_local_photo_map(str(tmp_path))
    assert {p.read_bytes().decode() for p in photo_map.values()} == {
        "IMG_1.jpg", "101CANON/IMG_7.jpg", "102CANON/IMG_7.JPG", "a/b/IMG_7.jpg", "a_b/IMG_7.jpg", "seule.jpg",
    }
    # Names stay unique once exported side by side on a case-insensitive disk (Windows, macOS)
    assert len({name.casefold() for name in photo_map}) == 6
    # Unambiguous photos keep their own name, and no name can escape the export folder
    assert photo_map["seule.jpg"].name == "seule.jpg" and "IMG_1.jpg" in photo_map
    assert all("/" not in n and "\\" not in n and ".." not in n for n in photo_map)
    assert photo_map["101CANON_IMG_7.jpg"].parent.name == "101CANON"


def test_index_forgets_faces_of_a_replaced_file(tmp_path: Path, monkeypatch) -> None:
    """Same name, other content (changed folder or replaced file): old faces must not survive in the cache."""
    import numpy as np

    import core.pipeline as pipe
    from tests.helpers import make_synthetic_jpeg, unit_vec

    seen: list[int] = []

    def fake_extract(_app, bgr):
        seen.append(int(bgr[0, 0, 0]))
        vec = unit_vec(1 if bgr[0, 0, 0] > 100 else 2)
        return [{"embedding": vec, "bbox": [0, 0, 9, 9], "bbox_norm": [0, 0, 0.1, 0.1], "det_score": 0.9}]

    monkeypatch.setattr(pipe.engine, "ensure_loaded", lambda: object())
    monkeypatch.setattr(pipe.engine, "_extract_faces_from_bgr", fake_extract)
    a, b, kept = tmp_path / "a" / "DSC_1.jpg", tmp_path / "b" / "DSC_1.jpg", tmp_path / "a" / "DSC_2.jpg"
    for path, blue in ((a, 200), (b, 20), (kept, 200)):
        path.parent.mkdir(exist_ok=True)
        make_synthetic_jpeg(path, size=(320, 240), color=(10, 10, blue))
    cache = tmp_path / "index.npz"

    def index(photo_map: dict[str, Path], **kw) -> dict:
        return pipe.index_event_media(photo_map, cache, include_humans=True, include_pets=False, **kw)

    index({"DSC_1.jpg": a, "DSC_2.jpg": kept})
    assert len(seen) == 2
    index({"DSC_1.jpg": a, "DSC_2.jpg": kept})
    assert len(seen) == 2, "unchanged photos must come from the cache"

    data = index({"DSC_1.jpg": b, "DSC_2.jpg": kept})
    assert len(seen) == 3, "only the replaced photo is analysed again"
    idx = data["indexed_files"].index("DSC_1.jpg")
    rows = data["face_embeddings"][data["face_file_indices"] == idx]
    assert rows.shape[0] == 1 and np.allclose(rows[0], unit_vec(2))

    # Cancelled right after a replacement: the photo must still be analysed next time
    cancelled = threading.Event()
    cancelled.set()
    index({"DSC_1.jpg": a, "DSC_2.jpg": kept}, cancel_event=cancelled)
    assert len(seen) == 3
    data = index({"DSC_1.jpg": a, "DSC_2.jpg": kept})
    rows = data["face_embeddings"][data["face_file_indices"] == data["indexed_files"].index("DSC_1.jpg")]
    assert len(seen) == 4 and np.allclose(rows[0], unit_vec(1))


def test_photo_added_during_a_people_only_search_is_searched_for_pets_later(tmp_path: Path, monkeypatch) -> None:
    import core.pipeline as pipe
    from tests.helpers import make_synthetic_jpeg

    pets_seen: list[int] = []
    monkeypatch.setattr(pipe.engine, "ensure_loaded", lambda: object())
    monkeypatch.setattr(pipe.engine, "_extract_faces_from_bgr", lambda _app, _bgr: [])
    monkeypatch.setattr(pipe.pet_engine, "ensure_loaded", lambda variant=None: None)
    monkeypatch.setattr(pipe.pet_engine, "extract_pets_from_bgr", lambda bgr: pets_seen.append(1) or [])
    photos = {}
    for name in ("a.jpg", "b.jpg"):
        make_synthetic_jpeg(tmp_path / name)
        photos[name] = tmp_path / name
    cache = tmp_path / "index.npz"
    pipe.index_event_media({"a.jpg": photos["a.jpg"]}, cache, include_humans=True, include_pets=True)
    pipe.index_event_media(photos, cache, include_humans=True, include_pets=False)
    assert len(pets_seen) == 1
    pipe.index_event_media(photos, cache, include_humans=True, include_pets=True)
    assert len(pets_seen) == 2, "b.jpg was never searched for pets"


def test_cancel_is_immediate_and_leaves_no_thread_holding_photos(tmp_path: Path, monkeypatch) -> None:
    """The decode queue was left full on cancel: 2 s wait, then a thread stuck for ever with decoded photos."""
    import core.pipeline as pipe
    from tests.helpers import make_synthetic_jpeg

    photos = {f"p{i}.jpg": tmp_path / f"p{i}.jpg" for i in range(12)}
    for path in photos.values():
        make_synthetic_jpeg(path)
    cancel = threading.Event()

    def slow_extract(_app, _bgr):
        time.sleep(0.2)  # let the producers fill the queue
        cancel.set()
        return []

    monkeypatch.setattr(pipe.engine, "ensure_loaded", lambda: object())
    monkeypatch.setattr(pipe.engine, "_extract_faces_from_bgr", slow_extract)
    t0 = time.perf_counter()
    pipe.index_event_media(photos, tmp_path / "i.npz", include_humans=True, include_pets=False, cancel_event=cancel)
    elapsed = time.perf_counter() - t0
    leftovers = [t.name for t in threading.enumerate() if t.name.startswith("focal-decode")]
    assert not leftovers, f"threads still alive: {leftovers}"
    assert elapsed < 1.5, f"cancel took {elapsed:.1f}s"


def test_every_dependency_install_uses_the_pinned_versions(monkeypatch) -> None:
    """v1.5.4 was tested with numpy 1.26.4 but shipped with 2.5.5, which the OpenVINO pack does not support."""
    import scripts.setup_runtime as setup

    commands: list[list[str]] = []

    def fake_run(cmd, **_kw):
        commands.append([str(c) for c in cmd])
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(setup.subprocess, "run", fake_run)
    monkeypatch.setattr(setup, "probe_ort_provider", lambda _p: True)
    monkeypatch.setattr(setup.sys, "argv", ["setup_runtime.py", "--install-deps", "--production", "--directml"])
    assert setup.main() == 0
    monkeypatch.setattr(setup.sys, "argv", ["setup_runtime.py", "--install-deps", "--cpu-only"])
    assert setup.main() == 0
    installs = [c for c in commands if "install" in c]
    assert len(installs) >= 8
    for cmd in installs:
        assert cmd[cmd.index("--constraint") + 1] == str(PROJECT_ROOT / "constraints.txt"), cmd


def test_pinned_versions_satisfy_the_requirements() -> None:
    from packaging.requirements import Requirement

    def parse(name: str) -> list[Requirement]:
        lines = (PROJECT_ROOT / name).read_text(encoding="utf-8").splitlines()
        return [Requirement(ln) for ln in lines if ln.strip() and not ln.startswith("#")]

    pins = parse("constraints.txt")
    checked = 0
    for py in ("3.10.18", "3.11.18", "3.12.16", "3.13.18"):
        for platform, machine in (("win32", "AMD64"), ("linux", "x86_64"), ("darwin", "arm64"), ("darwin", "x86_64")):
            env = {"python_full_version": py, "python_version": py.rsplit(".", 1)[0], "sys_platform": platform, "platform_machine": machine}
            pinned = {}
            for pin in pins:
                if pin.marker is None or pin.marker.evaluate(env):
                    assert pin.name not in pinned, f"{pin.name} pinned twice on {env}"
                    pinned[pin.name] = next(iter(pin.specifier)).version
            for req in parse("requirements.txt"):
                if req.marker is None or req.marker.evaluate(env):
                    assert req.name in pinned, f"{req.name} is not pinned"
                    assert req.specifier.contains(pinned[req.name]), f"{req} vs {pinned[req.name]} on {env}"
                    checked += 1
            assert Requirement("numpy<2.4").specifier.contains(pinned["numpy"]), "required by openvino 2025.4.1"
    assert checked > 150


def test_modules_left_out_of_the_compiled_app_are_not_needed() -> None:
    """v1.5.4 shipped without numpy.testing, which scipy imports: no photo could be analysed."""
    from scripts.build_sidecar import COMMON_EXCLUDES

    code = (
        "import sys\n"
        f"sys.modules.update(dict.fromkeys({list(COMMON_EXCLUDES)!r}))\n"  # None = import refused
        "import app, core.face_engine, core.pet_engine\n"
        "import scipy.spatial, skimage.transform\n"
        "from insightface.app import FaceAnalysis\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=120)
    assert proc.returncode == 0, proc.stderr[-1500:]


@pytest.mark.parametrize("zero_point", [None, 3])
def test_unsigned_conv_weights_give_exactly_the_same_results(tmp_path: Path, zero_point: int | None) -> None:
    """Pet detection crashed on Intel Macs: ONNX Runtime < 1.24 has no CPU kernel for signed ConvInteger weights."""
    import numpy as np
    import onnxruntime as ort
    from onnx import TensorProto, helper, numpy_helper, save

    from core.pet_engine import convert_int8_conv_weights

    rng = np.random.default_rng(7)
    weights = rng.integers(-128, 128, (4, 3, 3, 3), dtype=np.int8)
    inits = [numpy_helper.from_array(weights, "w"), numpy_helper.from_array(np.array(9, np.uint8), "xz")]
    inputs = ["x", "w", "xz"]
    if zero_point is not None:
        inits.append(numpy_helper.from_array(np.array(zero_point, np.int8), "wz"))
        inputs.append("wz")
    graph = helper.make_graph(
        [helper.make_node("ConvInteger", inputs, ["y"])],
        "g",
        [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, 3, 8, 8])],
        [helper.make_tensor_value_info("y", TensorProto.INT32, [1, 4, 6, 6])],
        inits,
    )
    path = tmp_path / "m.onnx"
    save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)], ir_version=9), str(path))
    x = rng.integers(0, 256, (1, 3, 8, 8), dtype=np.uint8)
    got = ort.InferenceSession(convert_int8_conv_weights(path), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]

    w = weights.astype(np.int32) - (zero_point or 0)
    xs = x.astype(np.int32) - 9
    want = np.array([[[(xs[0, :, i : i + 3, j : j + 3] * w[k]).sum() for j in range(6)] for i in range(6)] for k in range(4)])
    assert np.array_equal(got[0], want)


def test_real_pet_detector_loads_with_this_onnx_runtime() -> None:
    from core.pet_engine import PET_DETECTOR_ID, PetEngine

    models = os.environ.get("FOCAL_E2E_MODELS_DIR", "")
    model = Path(models) / "pet_detector" / "mdv6-yolov9c-int8.onnx"
    if not models or not model.is_file():
        pytest.skip("FOCAL_E2E_MODELS_DIR is not set")
    session, provider = PetEngine()._create_session(model, PET_DETECTOR_ID, (1, 3, 640, 640))
    assert provider == "CPUExecutionProvider"


def test_previews_do_not_list_the_whole_folder_each_time(tmp_path: Path, monkeypatch) -> None:
    from routes import shared

    for sub in ("jour 1", "jour 2"):
        (tmp_path / sub).mkdir()
        for i in range(5):
            (tmp_path / sub / f"{sub[-1]}_{i}.jpg").write_bytes(b"x")
    calls = []
    build = shared.build_local_photo_map
    monkeypatch.setattr(shared, "build_local_photo_map", lambda folder: calls.append(folder) or build(folder))
    monkeypatch.setattr(shared, "_photo_map_cache", None)
    ev = {"id": "evt_preview", "source_type": "folder", "source": str(tmp_path)}
    for i in range(5):
        assert shared.resolve_event_photo_path(ev, f"2_{i}.jpg") == (tmp_path / "jour 2" / f"2_{i}.jpg").resolve()
    assert len(calls) == 1
    # a photo added, moved or deleted since is not served from the old list
    (tmp_path / "jour 1" / "new.jpg").write_bytes(b"x")
    (tmp_path / "jour 2" / "2_0.jpg").rename(tmp_path / "jour 1" / "2_0.jpg")
    (tmp_path / "jour 2" / "2_1.jpg").unlink()
    later = time.monotonic() + 3
    monkeypatch.setattr(shared.time, "monotonic", lambda: later)
    assert shared.resolve_event_photo_path(ev, "new.jpg") is not None
    assert shared.resolve_event_photo_path(ev, "2_0.jpg") == (tmp_path / "jour 1" / "2_0.jpg").resolve()
    assert shared.resolve_event_photo_path(ev, "2_1.jpg") is None


@pytest.mark.skipif(sys.platform == "win32", reason="symbolic links")
def test_linux_libraries_are_not_installed_twice(tmp_path: Path) -> None:
    from scripts.build_sidecar import merge_linked_libraries

    libs = tmp_path / "scipy.libs"
    libs.mkdir()
    (libs / "libblas-1.so.3").write_bytes(b"12345")
    (libs / "libonly.so").write_bytes(b"1")
    (tmp_path / "libblas-1.so.3").symlink_to("scipy.libs/libblas-1.so.3")
    (tmp_path / "libssl.so.3").write_bytes(b"ssl")
    (tmp_path / "libz.so").symlink_to("libssl.so.3")
    assert merge_linked_libraries(tmp_path) == 5
    assert not (tmp_path / "libblas-1.so.3").is_symlink()
    assert (tmp_path / "libblas-1.so.3").read_bytes() == b"12345"
    assert not (libs / "libblas-1.so.3").exists()
    assert (libs / "libonly.so").exists() and (tmp_path / "libz.so").is_symlink()


def test_pet_detector_always_uses_the_fast_weights(tmp_path: Path, monkeypatch) -> None:
    """ONNX Runtime 1.24 (Windows, hardware packs) takes 4 times longer with signed INT8 weights."""
    import numpy as np
    import onnxruntime as ort

    from core import pet_engine as pe

    loaded = []

    class _Session:
        def __init__(self, model, **_kw) -> None:
            loaded.append(model)

        def get_inputs(self):
            return [type("I", (), {"name": "x"})()]

        def get_providers(self):
            return ["CPUExecutionProvider"]

        def run(self, *_a):
            return [np.ones((1, 4), dtype=np.float32)]

    monkeypatch.setattr(ort, "InferenceSession", _Session)
    monkeypatch.setattr(pe, "convert_int8_conv_weights", lambda _path: b"converted")
    path = tmp_path / "detector.onnx"
    pe.PetEngine()._create_session(path, pe.PET_DETECTOR_ID, (1, 3, 8, 8))
    assert loaded == [b"converted"]

    def broken(_path):
        raise ValueError("unknown model")

    monkeypatch.setattr(pe, "convert_int8_conv_weights", broken)
    pe.PetEngine()._create_session(path, pe.PET_DETECTOR_ID, (1, 3, 8, 8))
    assert loaded[-1] == str(path)


def test_release_needs_every_installer_and_describes_the_update(tmp_path: Path) -> None:
    from scripts.ci.release_files import INSTALLERS, MAC_UPDATES, manifest

    names = [name.format(v="9.8.7") for name in INSTALLERS]
    for name in names:
        (tmp_path / name).write_bytes(b"x")
    assert manifest(tmp_path, "v9.8.7", "me/focal", "notes") is None  # not signed

    updates = [*(n for n in names if not n.endswith(".dmg")), *MAC_UPDATES]
    for name in updates:
        (tmp_path / name).write_bytes(b"x")
        (tmp_path / f"{name}.sig").write_text(f"signature of {name}\n")
    latest = manifest(tmp_path, "v9.8.7", "me/focal", "notes")
    assert latest["version"] == "9.8.7"
    for system in ("windows-x86_64", "linux-x86_64", "linux-x86_64-rpm", "darwin-aarch64", "darwin-x86_64"):
        entry = latest["platforms"][system]
        name = entry["url"].removeprefix("https://github.com/me/focal/releases/download/v9.8.7/")
        assert entry["signature"] == f"signature of {name}" and (tmp_path / name).is_file()

    (tmp_path / "Focal_x64.app.tar.gz.sig").unlink()
    with pytest.raises(SystemExit, match="Focal_x64.app.tar.gz.sig"):
        manifest(tmp_path, "v9.8.7", "me/focal", "notes")
