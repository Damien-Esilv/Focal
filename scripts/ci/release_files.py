"""
Files of a release (CI only).

  collect FOLDER                    copy the installers that Tauri just built into FOLDER, with their public names
  manifest FOLDER TAG REPO NOTES    check that every installer is there and write latest.json, which the installed
                                    apps read to update themselves
"""
from __future__ import annotations

import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

BUNDLES = Path(__file__).resolve().parents[2] / "src-tauri" / "target" / "release" / "bundle"

# Installer -> names of the platform in latest.json. None: a first installation only, updates use another file
INSTALLERS: dict[str, tuple[str, ...] | None] = {
    "Focal_{v}_x64-setup.exe": ("windows-x86_64", "windows-x86_64-nsis"),
    "Focal_{v}_amd64.deb": ("linux-x86_64", "linux-x86_64-deb"),
    "Focal-{v}-1.x86_64.rpm": ("linux-x86_64-rpm",),
    "Focal_{v}_aarch64.dmg": None,
    "Focal_{v}_x64.dmg": None,
}
MAC_UPDATES = {
    "Focal_aarch64.app.tar.gz": ("darwin-aarch64", "darwin-aarch64-app"),
    "Focal_x64.app.tar.gz": ("darwin-x86_64", "darwin-x86_64-app"),
}


def collect(folder: Path, bundles: Path = BUNDLES) -> list[str]:
    folder.mkdir(parents=True, exist_ok=True)
    arch = "aarch64" if platform.machine() == "arm64" else "x64"
    for pattern in ("nsis/*-setup.exe*", "deb/*.deb*", "rpm/*.rpm*", "dmg/*.dmg", "macos/*.app.tar.gz*"):
        for path in bundles.glob(pattern):
            if path.is_file():
                # Both Macs build "Focal.app.tar.gz"
                shutil.copy2(path, folder / path.name.replace("Focal.app.tar.gz", f"Focal_{arch}.app.tar.gz"))
    names = sorted(p.name for p in folder.iterdir())
    if not names:
        raise SystemExit(f"No installer in {bundles}")
    return names


def manifest(folder: Path, tag: str, repo: str, notes: str) -> dict | None:
    """The content of latest.json, or None if the installers are not signed (then there are no automatic updates)."""
    version = tag.removeprefix("v")
    installers = {name.format(v=version): names for name, names in INSTALLERS.items()}
    signed = any(folder.glob("*.sig"))
    updates = {name: names for name, names in installers.items() if names} | MAC_UPDATES
    expected = [*installers, *([*MAC_UPDATES, *(f"{name}.sig" for name in updates)] if signed else [])]
    missing = [name for name in expected if not (folder / name).is_file() or not (folder / name).stat().st_size]
    if missing:
        raise SystemExit(f"Missing files: {missing}")
    unknown = sorted({p.name for p in folder.iterdir()} - {*expected, "latest.json"})
    if unknown:
        raise SystemExit(f"Unexpected files: {unknown}")
    if not signed:
        return None
    platforms = {}
    for name, keys in updates.items():
        entry = {"signature": (folder / f"{name}.sig").read_text().strip(), "url": f"https://github.com/{repo}/releases/download/{tag}/{name}"}
        platforms.update(dict.fromkeys(keys, entry))
    now = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    return {"version": version, "notes": notes, "pub_date": now, "platforms": platforms}


def main(argv: list[str]) -> None:
    if argv[0] == "collect":
        print("\n".join(collect(Path(argv[1]))))
    else:
        folder, tag, repo, notes = Path(argv[1]), argv[2], argv[3], Path(argv[4]).read_text(encoding="utf-8").strip()
        latest = manifest(folder, tag, repo, notes)
        if latest is None:
            print("::warning::the installers are not signed: installed apps will not be offered this version")
        else:
            (folder / "latest.json").write_text(json.dumps(latest, indent=2, ensure_ascii=False), encoding="utf-8")
        print("\n".join(sorted(p.name for p in folder.iterdir())))


if __name__ == "__main__":
    main(sys.argv[1:])
