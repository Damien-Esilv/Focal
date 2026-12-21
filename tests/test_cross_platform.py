"""Regression tests for bugs found by running Focal end to end on real Linux/Windows/macOS machines."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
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
