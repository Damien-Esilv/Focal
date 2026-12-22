"""
Keep Focal usable on a PC whose graphics driver is faulty.

A driver can kill the whole process while a model loads: no Python exception, and the same crash at
every launch. A note is written before each first use of a GPU and removed afterwards; two notes left
behind in a row mean two crashes, and the GPU is then skipped for two weeks (or until Focal is updated).
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from core import config as _cfg
from core.hardware import build_benchmark_fingerprint
from core.runtime_bootstrap import is_pid_running

logger = logging.getLogger("focal")

MAX_CRASHES = 2  # one is not enough: closing the window while a model loads leaves a note too
RETRY_AFTER_SECONDS = 14 * 24 * 3600
_lock = threading.Lock()


class GpuSkipped(RuntimeError):
    """This GPU made Focal crash, or gave wrong results: use the next provider."""


def _state_path() -> Path:
    return Path(_cfg.DATA_DIR) / "gpu_guard.json"


def _key(tag: str, provider: str, hw_profile: dict[str, Any]) -> str:
    return "|".join([tag, provider, _cfg.APP_VERSION, build_benchmark_fingerprint(hw_profile)])


def _load() -> dict[str, Any]:
    try:
        data = json.loads(_state_path().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _update(key: str, **values: Any) -> None:
    with _lock:
        data = _load()
        data[key] = {**(data.get(key) or {}), **values}
        try:
            path = _state_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            tmp.replace(path)
        except OSError:
            pass


@contextmanager
def first_use(tag: str, provider: str, hw_profile: dict[str, Any]) -> Iterator[None]:
    """Wrap the first load and run of a model on `provider`. Raises GpuSkipped if it crashed Focal before."""
    if provider in ("CPUExecutionProvider", "CoreMLExecutionProvider"):
        yield
        return
    key = _key(tag, provider, hw_profile)
    note = _load().get(key) or {}
    crashes = int(note.get("crashes") or 0)
    pid = int(note.get("pid") or 0)
    if pid and (pid == os.getpid() or not is_pid_running(pid)):
        crashes += 1
    if crashes >= MAX_CRASHES:
        since = float(note.get("skipped_since") or time.time())
        if time.time() - since < RETRY_AFTER_SECONDS:
            _update(key, pid=0, crashes=crashes, skipped_since=since)
            raise GpuSkipped(f"{provider} made Focal crash {crashes} times on this computer")
        crashes = MAX_CRASHES - 1
    _update(key, pid=os.getpid(), crashes=crashes, skipped_since=0)
    try:
        yield
    except BaseException:
        _update(key, pid=0)
        raise
    _update(key, pid=0, crashes=0)


def results_checked(tag: str, provider: str, hw_profile: dict[str, Any]) -> bool:
    return bool((_load().get(_key(tag, provider, hw_profile)) or {}).get("results_ok"))


def mark_results_checked(tag: str, provider: str, hw_profile: dict[str, Any]) -> None:
    _update(_key(tag, provider, hw_profile), results_ok=True)
