"""CI only (Windows): build directml_check.cpp and run Focal's models with DirectML on the software GPU of Windows."""
from __future__ import annotations

import argparse
import io
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def nuget(name: str, version: str, dest: Path) -> Path:
    url = f"https://api.nuget.org/v3-flatcontainer/{name.lower()}/{version}/{name.lower()}.{version}.nupkg"
    with urllib.request.urlopen(url, timeout=120) as resp:
        zipfile.ZipFile(io.BytesIO(resp.read())).extractall(dest / name)
    return dest / name


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models-dir", required=True)
    models_dir = Path(parser.parse_args().models_dir).resolve()  # the check runs from another folder
    work = ROOT / "build" / "directml-check"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)

    pins = (ROOT / "constraints.txt").read_text(encoding="utf-8")
    version = re.search(r"^onnxruntime-directml==(\S+)", pins, re.M).group(1)
    ort = nuget("Microsoft.ML.OnnxRuntime.DirectML", version, work)
    nuspec = next(ort.glob("*.nuspec")).read_text(encoding="utf-8")
    dml_version = re.search(r'id="Microsoft\.AI\.DirectML" version="\[?([\d.]+)', nuspec).group(1)
    dml = nuget("Microsoft.AI.DirectML", dml_version, work)
    print(f"onnxruntime {version}, DirectML {dml_version}")

    vswhere = r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe"
    vs = subprocess.run([vswhere, "-latest", "-property", "installationPath"], capture_output=True, text=True, check=True).stdout.strip()
    lib = ort / "runtimes" / "win-x64" / "native"
    build = work / "build.bat"
    build.write_text(
        f'call "{vs}\\VC\\Auxiliary\\Build\\vcvars64.bat" || exit /b 1\n'
        f'cl /nologo /std:c++17 /EHsc /O2 /MD "{HERE / "directml_check.cpp"}" /I"{ort}\\build\\native\\include" /I"{dml}\\include" '
        f'/Fe:check.exe /link "{lib}\\onnxruntime.lib" "{dml}\\bin\\x64-win\\DirectML.lib" d3d12.lib dxgi.lib\n',
        encoding="utf-8",
    )
    subprocess.run(["cmd", "/c", str(build)], cwd=work, check=True)
    shutil.copy(lib / "onnxruntime.dll", work)
    shutil.copy(dml / "bin" / "x64-win" / "DirectML.dll", work)

    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-c", str(ROOT / "constraints.txt"), "numpy", "pillow"], check=True)
    import numpy as np
    from PIL import Image

    rng = np.random.default_rng(0)
    small = Image.fromarray(rng.integers(0, 256, (24, 24, 3), dtype=np.uint8))
    failed = []
    for pattern, shape in (("det_10g.onnx", (1, 3, 640, 640)), ("w600k_r50.onnx", (1, 3, 112, 112)), ("pet_reid_base/model.onnx", (1, 3, 224, 224))):
        model = next(models_dir.rglob(pattern), None)
        if model is None:
            print(f"{pattern}: not found in {[p.name for p in models_dir.rglob('*.onnx')]}")
            failed.append(pattern)
            continue
        pixels = np.asarray(small.resize((shape[3], shape[2]), Image.Resampling.BICUBIC), dtype=np.float32)
        ((pixels - 127.5) / 128.0).transpose(2, 0, 1)[None].astype(np.float32).tofile(work / "input.f32")
        print(model.name, flush=True)
        if subprocess.run([str(work / "check.exe"), str(model), str(work / "input.f32"), *map(str, shape)], cwd=work).returncode:
            failed.append(model.name)
    print("FAILED: " + ", ".join(failed) if failed else "DirectML gives the same results as the CPU")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
