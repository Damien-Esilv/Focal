"""Autonomous PyPI / PEP 503 wheel resolver, SHA256 verifier, and zip-slip-safe extractor (zero pip)."""
from __future__ import annotations

import hashlib
import re
import shutil
import urllib.parse
import zipfile
from pathlib import Path
from typing import Any, Callable

import requests


def _numpy_major() -> int:
    try:
        import numpy as np

        return int(str(getattr(np, "__version__", "1.26")).split(".", 1)[0])
    except Exception:
        return 1


def _parse_ver_tuple(ver_str: str) -> tuple[int, ...] | None:
    cleaned = str(ver_str or "").strip()
    if not cleaned:
        return None
    post_num: int | None = None
    m_post = re.search(r"\.post(\d+)$", cleaned, re.I)
    if m_post:
        post_num = int(m_post.group(1))
        cleaned = cleaned[: m_post.start()]
    if re.search(r"(a|b|rc|dev)", cleaned, re.I):
        return None
    parts = cleaned.split(".")
    nums: list[int] = []
    for p in parts[:4]:
        if not p.isdigit():
            return None
        nums.append(int(p))
    if not nums:
        return None
    if post_num is not None:
        nums.append(post_num)
    return tuple(nums)


def _within_bounds(
    vt: tuple[int, ...],
    bounds: tuple[tuple[int, ...], tuple[int, ...]] | None,
) -> bool:
    if bounds is None:
        return True
    min_v, max_v = bounds
    return min_v <= vt[: len(min_v)] and vt[: len(max_v)] < max_v


def _version_bounds_for_package(pkg_name: str, numpy_major: int) -> tuple[tuple[int, ...], tuple[int, ...]] | None:
    low = pkg_name.lower()
    if low == "onnxruntime-openvino":
        return ((1, 19, 0), (1, 25, 0))
    if low == "onnxruntime-gpu":
        # Pin to CUDA 12 series (< 1.25.0); 1.25+/1.32+ switched to CUDA 13
        return ((1, 19, 0), (1, 25, 0))
    if low.startswith("onnxruntime"):
        if numpy_major < 2:
            return ((1, 19, 0), (1, 25, 0))
        return ((1, 19, 0), (9, 0, 0))
    if low == "openvino":
        # Match onnxruntime-openvino 1.24.1 C++ ABI (OpenVINO 2025.4.x; 2026.x breaks C++ ABI)
        return ((2025, 4, 0), (2025, 5, 0))
    return None


def _wheel_compatibility_score(filename: str, *, py_abi: str, os_name: str, arch: str) -> tuple[int, int, int] | None:
    """Return a preference score tuple if wheel filename matches (py_abi, os_name, arch), else None."""
    if not filename.endswith(".whl"):
        return None
    stem = filename[:-4]
    parts = stem.split("-")
    if len(parts) < 5:
        return None
    py_tags = parts[-3].lower().split(".")
    abi_tags = parts[-2].lower().split(".")
    plat_tags = parts[-1].lower().split(".")

    py_low = py_abi.lower()
    if py_low in py_tags:
        py_rank = 3
    elif "py3" in py_tags or "cp3" in py_tags:
        py_rank = 2
    elif "py2.py3" in parts[-3].lower():
        py_rank = 1
    else:
        return None

    if py_low in abi_tags:
        abi_rank = 3
    elif "abi3" in abi_tags:
        abi_rank = 2
    elif "none" in abi_tags:
        abi_rank = 1
    else:
        return None

    if os_name == "Windows" and arch == "x86_64":
        if "win_amd64" in plat_tags:
            plat_rank = 4
        elif "any" in plat_tags:
            plat_rank = 1
        else:
            return None
    elif os_name == "Linux" and arch == "x86_64":
        if any(t.startswith("manylinux") and t.endswith("x86_64") for t in plat_tags):
            plat_rank = 4
        elif "linux_x86_64" in plat_tags:
            plat_rank = 3
        elif "any" in plat_tags:
            plat_rank = 1
        else:
            return None
    else:
        if "any" in plat_tags:
            plat_rank = 1
        else:
            return None

    return (py_rank, abi_rank, plat_rank)


def select_compatible_wheel(
    urls: list[dict[str, Any]],
    *,
    py_abi: str,
    os_name: str,
    arch: str,
) -> dict[str, Any] | None:
    """Pick the best-matching wheel metadata dict from a PyPI release file list."""
    best_score: tuple[int, int, int] | None = None
    best_item: dict[str, Any] | None = None
    for entry in urls:
        if entry.get("yanked"):
            continue
        if entry.get("packagetype") and entry.get("packagetype") != "bdist_wheel":
            continue
        fname = str(entry.get("filename") or "")
        score = _wheel_compatibility_score(fname, py_abi=py_abi, os_name=os_name, arch=arch)
        if score is None:
            continue
        if best_score is None or score > best_score:
            best_score = score
            digests = entry.get("digests") or {}
            best_item = {
                "filename": fname,
                "url": str(entry.get("url") or ""),
                "sha256": str(digests.get("sha256") or entry.get("sha256") or "").lower(),
                "size": int(entry.get("size") or 0),
            }
    return best_item


def _resolve_pep503_wheel(
    pkg_name: str,
    index_url: str,
    *,
    py_abi: str,
    os_name: str,
    arch: str,
    version_bounds: tuple[tuple[int, ...], tuple[int, ...]] | None,
    http_get: Callable[..., Any],
) -> dict[str, Any]:
    base = index_url.rstrip("/") + "/"
    pkg_url = urllib.parse.urljoin(base, f"{pkg_name}/")
    norm_pkg = pkg_name.lower().replace("-", "_")

    def _collect_from(target_url: str) -> list[tuple[tuple[int, ...], tuple[int, int, int], dict[str, Any]]]:
        resp = http_get(target_url, timeout=25)
        resp.raise_for_status()
        html = resp.text or ""
        links = re.findall(r'href=["\']([^"\']+\.whl(?:#sha256=[0-9a-fA-F]+)?)["\']', html)
        found: list[tuple[tuple[int, ...], tuple[int, int, int], dict[str, Any]]] = []
        for href in links:
            url_no_frag, _, frag = href.partition("#")
            sha256 = frag.split("=", 1)[1].lower() if frag.lower().startswith("sha256=") else ""
            fname = Path(urllib.parse.unquote(urllib.parse.urlparse(url_no_frag).path)).name
            if not fname.lower().startswith(norm_pkg + "-"):
                continue
            parts = fname[:-4].split("-")
            ver_t = _parse_ver_tuple(parts[1]) if len(parts) >= 5 else None
            if ver_t is None or not _within_bounds(ver_t, version_bounds):
                continue
            score = _wheel_compatibility_score(fname, py_abi=py_abi, os_name=os_name, arch=arch)
            if score is None:
                continue
            full_url = urllib.parse.urljoin(target_url, url_no_frag)
            found.append((ver_t, score, {"filename": fname, "url": full_url, "sha256": sha256, "size": 0}))
        return found

    candidates: list[tuple[tuple[int, ...], tuple[int, int, int], dict[str, Any]]] = []
    try:
        candidates = _collect_from(pkg_url)
    except Exception:
        candidates = []

    if not candidates and pkg_url != base:
        # Support flat --find-links HTML indexes (e.g. AMD repo.radeon.com/rocm/manylinux/rocm-rel-7.0.2/)
        candidates = _collect_from(base)

    if not candidates:
        raise RuntimeError(f"No compatible wheel found for {pkg_name} ({py_abi}/{os_name}/{arch}) at {base}")
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def resolve_pypi_package_wheel(
    pkg_name: str,
    *,
    py_abi: str,
    os_name: str,
    arch: str,
    version_bounds: tuple[tuple[int, ...], tuple[int, ...]] | None = None,
    index_url: str | None = None,
    http_get: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Resolve the newest compatible wheel URL + SHA256 for `pkg_name` without pip."""
    getter = http_get or requests.get
    if index_url:
        try:
            return _resolve_pep503_wheel(
                pkg_name,
                index_url,
                py_abi=py_abi,
                os_name=os_name,
                arch=arch,
                version_bounds=version_bounds,
                http_get=getter,
            )
        except Exception:
            if http_get is not None:
                raise

    resp = getter(f"https://pypi.org/pypi/{pkg_name}/json", timeout=25)
    resp.raise_for_status()
    payload = resp.json()
    releases = payload.get("releases") or {}

    parsed_versions: list[tuple[tuple[int, ...], str]] = []
    for ver_str in releases.keys():
        vt = _parse_ver_tuple(ver_str)
        if vt is None or not _within_bounds(vt, version_bounds):
            continue
        parsed_versions.append((vt, ver_str))
    parsed_versions.sort(key=lambda item: item[0], reverse=True)

    for _, ver_str in parsed_versions:
        files = releases.get(ver_str) or []
        chosen = select_compatible_wheel(files, py_abi=py_abi, os_name=os_name, arch=arch)
        if chosen and chosen.get("url"):
            chosen["version"] = ver_str
            return chosen

    raise RuntimeError(f"No compatible wheel found on PyPI for {pkg_name} ({py_abi}/{os_name}/{arch})")


def verify_sha256(file_path: Path, expected_sha256: str) -> None:
    expected = str(expected_sha256 or "").strip().lower()
    if not expected:
        return
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        while True:
            chunk = f.read(262144)
            if not chunk:
                break
            h.update(chunk)
    actual = h.hexdigest().lower()
    if actual != expected:
        raise RuntimeError(f"SHA256 mismatch for {file_path.name}: expected {expected[:12]}…, got {actual[:12]}…")


def extract_wheel_safe(whl_path: Path, dest_site: Path) -> set[str]:
    """Zip-slip-safe wheel extractor into `dest_site`; returns discovered top-level package names."""
    dest_root = dest_site.resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    top_levels: set[str] = set()

    with zipfile.ZipFile(whl_path, "r") as zf:
        for info in zf.infolist():
            name = info.filename
            if not name or name.endswith("/"):
                continue
            parts = [p for p in re.split(r"[\\/]+", name) if p]
            if not parts or any(p in (".", "..") for p in parts) or name.startswith(("/", "\\")) or ":" in parts[0]:
                raise RuntimeError(f"Unsafe wheel member path detected: {name}")
            if parts[0].endswith(".dist-info") or parts[0].endswith(".data"):
                continue
            target = (dest_root / Path(*parts)).resolve()
            if dest_root not in target.parents:
                raise RuntimeError(f"Zip-slip target blocked: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_f, target.open("wb") as out_f:
                shutil.copyfileobj(src_f, out_f, length=262144)
            if len(parts) >= 2:
                top_levels.add(parts[0])
            elif parts[0].endswith(".py"):
                top_levels.add(parts[0][:-3])
    return top_levels
