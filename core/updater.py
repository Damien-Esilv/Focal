"""Lightweight, cached GitHub Releases update checker for Focal."""
from __future__ import annotations

import re
import shlex
import sys
import threading
import time
from pathlib import Path
from typing import Any

import requests

from core.config import APP_VERSION, GITHUB_REPO, PROJECT_ROOT

_CACHE_TTL_SEC = 900.0  # 15 minutes — avoids hitting GitHub unauthenticated rate limits
_REQUEST_TIMEOUT_SEC = 4.0
_MAX_NOTES_CHARS = 4000

_cache_lock = threading.Lock()
_cached_result: dict[str, Any] | None = None
_cached_at: float = 0.0


def parse_version(tag: str | None) -> tuple[int, ...]:
    """Parse a semver-like tag (e.g. 'v1.2.0', '1.3.0-beta.1') into an integer tuple."""
    if not tag:
        return (0,)
    cleaned = str(tag).strip()
    if cleaned.lower().startswith("v"):
        cleaned = cleaned[1:]
    core = re.split(r"[-+]", cleaned, maxsplit=1)[0]
    parts: list[int] = []
    for piece in core.split("."):
        piece = piece.strip()
        if not piece:
            continue
        m = re.match(r"(\d+)", piece)
        if not m:
            break
        parts.append(int(m.group(1)))
    return tuple(parts) if parts else (0,)


def is_newer_version(latest: str | None, current: str | None) -> bool:
    """Return True when latest is strictly greater than current."""
    a = list(parse_version(latest))
    b = list(parse_version(current))
    width = max(len(a), len(b))
    a.extend([0] * (width - len(a)))
    b.extend([0] * (width - len(b)))
    return tuple(a) > tuple(b)


def is_git_checkout(project_root: Path | None = None) -> bool:
    root = project_root if project_root is not None else PROJECT_ROOT
    return (root / ".git").exists()


def build_update_command(
    *,
    is_git_repo: bool | None = None,
    platform: str | None = None,
    project_root: Path | None = None,
) -> str:
    """Return a copy-pasteable shell command to update Focal for the current OS & install type."""
    root = project_root if project_root is not None else PROJECT_ROOT
    plat = platform if platform is not None else sys.platform
    git_repo = is_git_checkout(root) if is_git_repo is None else is_git_repo
    root_str = str(root)

    if plat == "win32":
        if git_repo:
            return f'cd /d "{root_str}" && git pull --ff-only && install.bat'
        return f'cd /d "{root_str}" && install.bat'

    quoted_root = shlex.quote(root_str)
    if git_repo:
        return f"cd {quoted_root} && git pull --ff-only && ./install.sh"
    return f"cd {quoted_root} && ./install.sh"


def _base_payload(
    *,
    current_version: str = APP_VERSION,
    is_git_repo: bool | None = None,
    platform: str | None = None,
    project_root: Path | None = None,
) -> dict[str, Any]:
    git_repo = is_git_checkout(project_root) if is_git_repo is None else is_git_repo
    releases_url = f"https://github.com/{GITHUB_REPO}/releases/latest"
    return {
        "checked": False,
        "available": False,
        "current_version": current_version,
        "latest_version": None,
        "release_name": "",
        "release_url": releases_url,
        "published_at": "",
        "notes": "",
        "is_git_repo": git_repo,
        "update_command": build_update_command(
            is_git_repo=git_repo,
            platform=platform,
            project_root=project_root,
        ),
        "reason": None,
    }


def reset_update_cache() -> None:
    """Clear the in-memory update check cache (used by tests)."""
    global _cached_result, _cached_at
    with _cache_lock:
        _cached_result = None
        _cached_at = 0.0


def check_for_updates(force: bool = False) -> dict[str, Any]:
    """Check GitHub Releases for a newer version of Focal (cached & non-fatal)."""
    import os

    global _cached_result, _cached_at

    if os.environ.get("FOCAL_OFFLINE_TESTS") == "1":
        payload = _base_payload()
        payload["reason"] = "offline_mode"
        return payload

    now = time.monotonic()
    if not force:
        with _cache_lock:
            if _cached_result is not None and (now - _cached_at) < _CACHE_TTL_SEC:
                return dict(_cached_result)

    payload = _base_payload()
    api_url = f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest"
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": f"Focal/{APP_VERSION}",
    }

    try:
        resp = requests.get(api_url, headers=headers, timeout=_REQUEST_TIMEOUT_SEC)
    except requests.RequestException:
        payload["reason"] = "offline"
        return payload

    if resp.status_code == 404:
        payload["checked"] = True
        payload["reason"] = "no_releases"
        with _cache_lock:
            _cached_result = dict(payload)
            _cached_at = now
        return payload

    if resp.status_code != 200:
        payload["reason"] = "error"
        return payload

    try:
        data = resp.json()
    except ValueError:
        payload["reason"] = "error"
        return payload

    if not isinstance(data, dict):
        payload["reason"] = "error"
        return payload

    tag = str(data.get("tag_name") or "").strip()
    if not tag:
        payload["checked"] = True
        payload["reason"] = "no_releases"
        with _cache_lock:
            _cached_result = dict(payload)
            _cached_at = now
        return payload

    latest_clean = tag[1:] if tag.lower().startswith("v") else tag
    body = str(data.get("body") or "").strip()
    if len(body) > _MAX_NOTES_CHARS:
        body = body[:_MAX_NOTES_CHARS].rstrip() + "…"

    html_url = str(data.get("html_url") or payload["release_url"]).strip()
    available = is_newer_version(tag, APP_VERSION)

    payload.update(
        {
            "checked": True,
            "available": available,
            "latest_version": latest_clean,
            "release_name": str(data.get("name") or f"v{latest_clean}").strip(),
            "release_url": html_url,
            "published_at": str(data.get("published_at") or "").strip(),
            "notes": body,
            "reason": "update_available" if available else "up_to_date",
        }
    )

    with _cache_lock:
        _cached_result = dict(payload)
        _cached_at = now
    return payload
