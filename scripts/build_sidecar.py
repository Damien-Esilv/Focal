#!/usr/bin/env python3
"""
Build the standalone `focal-server` PyInstaller sidecar (--onedir) for Tauri v2.

Using --onedir inside `src-tauri/resources/focal-server/` avoids decompressing
~130 MB of native wheels to /tmp on every launch, cutting startup from ~15s to ~2s.
Enforces strict per-OS isolation and strips dev/test bloat automatically.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESOURCES_DIR = PROJECT_ROOT / "src-tauri" / "resources" / "focal-server"

COMMON_EXCLUDES = (
    "pytest",
    "_pytest",
    "pluggy",
    "httpx",
    "httpcore",
    "tkinter",
    "_tkinter",
    "matplotlib",
    "IPython",
    "jupyter",
    "notebook",
    "PyQt5",
    "PyQt6",
    "PySide2",
    "PySide6",
    "PIL.ImageQt",
    "scipy.tests",
    "skimage.data",
)

NON_WINDOWS_EXCLUDES = (
    "winreg",
    "msvcrt",
    "winsound",
)

_PRUNE_TEST_PARENTS = frozenset({"numpy", "scipy", "skimage", "PIL", "onnxruntime", "insightface"})


def prune_sidecar_bundle(resources_dir: Path) -> int:
    """Remove bundled third-party test suites and static/debug archives without touching runtime libraries."""
    removed = 0
    internal = resources_dir / "_internal"
    if not internal.is_dir():
        return 0

    for pkg_name in _PRUNE_TEST_PARENTS:
        pkg_dir = internal / pkg_name
        if not pkg_dir.is_dir():
            continue
        for sub_name in ("tests", "testing"):
            for target in list(pkg_dir.rglob(sub_name)):
                if target.is_dir():
                    shutil.rmtree(target, ignore_errors=True)
                    removed += 1

    for suffix in ("*.pdb", "*.lib"):
        for f in list(internal.rglob(suffix)):
            if f.is_file():
                try:
                    f.unlink()
                    removed += 1
                except OSError:
                    pass
    return removed


def audit_sidecar_bundle(
    resources_dir: Path,
    *,
    platform_name: str | None = None,
    expect_directml: bool | None = None,
) -> dict[str, Any]:
    """
    Fail-fast audit enforcing strict per-OS binary separation and zero dev/test leaks.
    Raises RuntimeError if cross-OS binaries or forbidden test frameworks are detected.
    """
    plat = (platform_name or sys.platform).lower()
    is_win = plat == "win32"
    exe_name = "focal-server.exe" if is_win else "focal-server"
    exe_path = resources_dir / exe_name
    if not exe_path.is_file():
        raise RuntimeError(f"Sidecar audit failed: missing executable {exe_path}")

    file_count = 0
    total_bytes = 0
    has_directml = False
    violations: list[str] = []

    for path in resources_dir.rglob("*"):
        if not path.is_file():
            continue
        file_count += 1
        try:
            total_bytes += path.stat().st_size
        except OSError:
            pass

        rel_parts = [p.lower() for p in path.relative_to(resources_dir).parts]
        name_l = path.name.lower()

        if any(part in ("pytest", "_pytest") for part in rel_parts) or name_l.startswith("pytest"):
            violations.append(f"Dev/test artifact leaked: {path.relative_to(resources_dir)}")

        if name_l == "directml.dll" or "onnxruntime_providers_dml" in name_l:
            has_directml = True

        if not is_win:
            if name_l == "directml.dll" or "onnxruntime_providers_dml" in name_l or path.suffix.lower() == ".dll":
                violations.append(f"Windows binary leaked into {plat} bundle: {path.relative_to(resources_dir)}")
        else:
            if path.suffix.lower() == ".dylib" or name_l.startswith("libonnxruntime.so"):
                violations.append(f"Non-Windows binary leaked into win32 bundle: {path.relative_to(resources_dir)}")

    if is_win and expect_directml is True and not has_directml:
        violations.append("Expected DirectML.dll in Windows GPU sidecar bundle, but none was found.")

    if violations:
        raise RuntimeError("Sidecar isolation audit failed:\n  - " + "\n  - ".join(violations[:10]))

    total_mb = round(total_bytes / (1024 * 1024), 1)
    return {
        "platform": plat,
        "file_count": file_count,
        "total_mb": total_mb,
        "has_directml": has_directml,
    }


def _should_expect_directml() -> bool:
    if sys.platform != "win32":
        return False
    try:
        import onnxruntime as ort

        return "DmlExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


# Present on every Windows 10 and 11 (mf*.dll: except the N editions, see core/host_process.py)
WINDOWS_LIBRARIES = {
    "advapi32", "bcrypt", "bcryptprimitives", "crypt32", "d3d12", "dbghelp", "dxgi", "gdi32", "iphlpapi", "kernel32",
    "mf", "mfplat", "mfreadwrite", "msvcrt", "ntdll", "ole32", "oleaut32", "propsys", "psapi", "rpcrt4", "secur32",
    "setupapi", "shell32", "shlwapi", "user32", "version", "winmm", "ws2_32", "wsock32",
}  # fmt: skip


def missing_windows_libraries(root: Path) -> dict[str, str]:
    """
    DLLs needed by the app that are neither in it nor part of Windows, with a file that needs each one. The machines
    that build and test Focal have Visual Studio, so they cannot notice a missing Visual C++ library; a new PC would.
    """
    import pefile  # installed with PyInstaller on Windows

    files = [p for p in root.rglob("*") if p.suffix.lower() in (".dll", ".pyd", ".exe")]
    known = {p.name.lower() for p in files} | {f"{name}.dll" for name in WINDOWS_LIBRARIES}
    missing: dict[str, str] = {}
    for path in files:
        pe = pefile.PE(str(path), fast_load=True)
        pe.parse_data_directories([pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_IMPORT"], pefile.DIRECTORY_ENTRY["IMAGE_DIRECTORY_ENTRY_DELAY_IMPORT"]])
        for entry in [*getattr(pe, "DIRECTORY_ENTRY_IMPORT", []), *getattr(pe, "DIRECTORY_ENTRY_DELAY_IMPORT", [])]:
            name = entry.dll.decode("ascii", "replace").lower()
            if name not in known and not name.startswith(("api-ms-win-", "ext-ms-")):
                missing[name] = path.name
        pe.close()
    return missing


def merge_linked_libraries(internal: Path) -> int:
    """
    Linux: PyInstaller links `_internal/libx.so` to `_internal/<package>.libs/libx.so`, and Tauri copies both files
    in the installers (150 MB). Keep only the first one: it is in LD_LIBRARY_PATH, so every library finds it.
    """
    freed = 0
    for link in internal.glob("*.so*"):
        if not link.is_symlink():
            continue
        target = link.resolve()
        if target.is_file() and target.parent.parent == internal.resolve() and target.parent.name.endswith(".libs"):
            freed += target.stat().st_size
            os.replace(target, link)
    return freed


def build_sidecar() -> Path:
    ext = ".exe" if sys.platform == "win32" else ""
    sep = ";" if sys.platform == "win32" else ":"
    dist_dir = PROJECT_ROOT / "build" / "sidecar-dist"
    work_dir = PROJECT_ROOT / "build" / "sidecar-work"

    # Bundle strictly runtime assets (exclude README screenshots & docs to keep app lean)
    runtime_assets = [
        ("logo.png", "assets"),
        ("grain.png", "assets"),
        ("icon.ico", "assets"),
    ]
    asset_args: list[str] = []
    for fname, dest in runtime_assets:
        src = PROJECT_ROOT / "assets" / fname
        if src.exists():
            asset_args.extend(["--add-data", f"{src}{sep}{dest}"])

    excludes = list(COMMON_EXCLUDES)
    if sys.platform != "win32":
        excludes.extend(NON_WINDOWS_EXCLUDES)
    exclude_args: list[str] = []
    for mod in excludes:
        exclude_args.extend(["--exclude-module", mod])

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name",
        "focal-server",
        "--distpath",
        str(dist_dir),
        "--workpath",
        str(work_dir),
        "--specpath",
        str(work_dir),
        "--add-data",
        f"{PROJECT_ROOT / 'static'}{sep}static",
        *asset_args,
        *exclude_args,
        "--collect-all",
        "onnxruntime",
        "--collect-all",
        "pillow_heif",
        "--hidden-import",
        "app",
        "--hidden-import",
        "core.runtime_bootstrap",
        "--hidden-import",
        "uvicorn.logging",
        "--hidden-import",
        "uvicorn.loops.auto",
        "--hidden-import",
        "uvicorn.protocols.http.auto",
        "--hidden-import",
        "uvicorn.lifespan.on",
        str(PROJECT_ROOT / "scripts" / "run_server.py"),
    ]
    print("[Focal] Building fast --onedir PyInstaller sidecar...")
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)

    built_dir = dist_dir / "focal-server"
    built_exe = built_dir / f"focal-server{ext}"
    if not built_exe.exists():
        raise FileNotFoundError(f"Expected sidecar executable not found: {built_exe}")

    if RESOURCES_DIR.exists():
        shutil.rmtree(RESOURCES_DIR)
    RESOURCES_DIR.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(built_dir, RESOURCES_DIR, symlinks=True)

    if sys.platform.startswith("linux"):
        freed = merge_linked_libraries(RESOURCES_DIR / "_internal")
        print(f"[Focal] {freed / 1e6:.0f} MB of libraries will not be installed twice.")

    pruned = prune_sidecar_bundle(RESOURCES_DIR)
    if pruned:
        print(f"[Focal] Pruned {pruned} unneeded test/debug artifacts from sidecar.")

    final_exe = RESOURCES_DIR / f"focal-server{ext}"
    if sys.platform != "win32":
        os.chmod(final_exe, 0o755)

    if sys.platform == "win32":
        missing = missing_windows_libraries(RESOURCES_DIR)
        if missing:
            raise RuntimeError(f"The app would not start on a new PC, these libraries are missing: {missing}")

    audit = audit_sidecar_bundle(RESOURCES_DIR, expect_directml=_should_expect_directml())
    print(
        f"[Focal] Sidecar audit passed ({audit['platform']}): "
        f"{audit['file_count']} files · {audit['total_mb']} MB · DirectML={audit['has_directml']}"
    )
    print(f"[Focal] Fast --onedir sidecar ready: {final_exe}")
    return final_exe


if __name__ == "__main__":
    build_sidecar()
