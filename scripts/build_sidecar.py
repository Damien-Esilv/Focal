#!/usr/bin/env python3
"""
Build the standalone `focal-server` PyInstaller sidecar (--onedir) for Tauri v2.

Using --onedir inside `src-tauri/resources/focal-server/` avoids decompressing
~130 MB of native wheels to /tmp on every launch, cutting startup from ~15s to ~2s.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESOURCES_DIR = PROJECT_ROOT / "src-tauri" / "resources" / "focal-server"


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
        "--collect-all",
        "onnxruntime",
        "--collect-all",
        "pillow_heif",
        "--hidden-import",
        "app",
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

    final_exe = RESOURCES_DIR / f"focal-server{ext}"
    if sys.platform != "win32":
        os.chmod(final_exe, 0o755)
    print(f"[Focal] Fast --onedir sidecar ready: {final_exe}")
    return final_exe


if __name__ == "__main__":
    build_sidecar()
