"""Centralized runtime logging, headless stdio redirection, and crash diagnostics."""
from __future__ import annotations

import faulthandler
import logging
import os
import sys
import threading
import traceback
from pathlib import Path
from typing import TextIO

from core.config import DATA_DIR

_CONFIGURED = False
_LOG_STREAM: TextIO | None = None
_CRASH_STREAM: TextIO | None = None


def get_server_log_path() -> Path:
    return DATA_DIR / "server.log"


def get_crash_log_path() -> Path:
    return DATA_DIR / "crash.log"


def ensure_stdio_streams(log_path: Path | None = None) -> Path:
    """
    Ensure sys.stdout and sys.stderr are valid writable streams.

    Under Windows `pythonw.exe` (headless launcher), sys.stdout and sys.stderr are None,
    which causes Uvicorn's logging formatter (`stream.isatty()`) to crash immediately.
    """
    global _LOG_STREAM
    target = log_path or get_server_log_path()
    target.parent.mkdir(parents=True, exist_ok=True)

    needs_stdout = sys.stdout is None
    needs_stderr = sys.stderr is None
    if needs_stdout or needs_stderr:
        if _LOG_STREAM is None or _LOG_STREAM.closed:
            _LOG_STREAM = target.open("a", encoding="utf-8", buffering=1, errors="replace")
        if needs_stdout:
            sys.stdout = _LOG_STREAM
        if needs_stderr:
            sys.stderr = _LOG_STREAM
    return target


def configure_runtime_logging(*, force_redirect_stdio: bool = False) -> logging.Logger:
    """Configure timestamped file logging, uncaught exception hooks, and faulthandler."""
    global _CONFIGURED, _LOG_STREAM, _CRASH_STREAM

    log_path = get_server_log_path()
    crash_path = get_crash_log_path()
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if force_redirect_stdio:
        if _LOG_STREAM is None or _LOG_STREAM.closed:
            _LOG_STREAM = log_path.open("a", encoding="utf-8", buffering=1, errors="replace")
        sys.stdout = _LOG_STREAM
        sys.stderr = _LOG_STREAM
    else:
        ensure_stdio_streams(log_path)

    logger = logging.getLogger("focal")
    if _CONFIGURED:
        return logger

    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")

    # Avoid duplicate file handlers on the same path
    log_str = str(log_path.resolve())
    has_file_handler = any(
        isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", "") == log_str
        for h in logger.handlers
    )
    if not has_file_handler:
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    if os.environ.get("FOCAL_OFFLINE_TESTS") != "1":
        try:
            if _CRASH_STREAM is None or _CRASH_STREAM.closed:
                _CRASH_STREAM = crash_path.open("a", encoding="utf-8", buffering=1, errors="replace")
            faulthandler.enable(file=_CRASH_STREAM, all_threads=True)
        except Exception:
            pass

        orig_excepthook = sys.excepthook

        def _handle_uncaught(exc_type, exc_value, exc_tb) -> None:
            if issubclass(exc_type, KeyboardInterrupt):
                orig_excepthook(exc_type, exc_value, exc_tb)
                return
            formatted = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
            logger.critical("Uncaught exception:\n%s", formatted)
            orig_excepthook(exc_type, exc_value, exc_tb)

        sys.excepthook = _handle_uncaught

        def _handle_thread_exc(args: threading.ExceptHookArgs) -> None:
            if args.exc_type is SystemExit:
                return
            formatted = "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback))
            tname = args.thread.name if args.thread else "unknown"
            logger.error("Uncaught exception in thread '%s':\n%s", tname, formatted)

        threading.excepthook = _handle_thread_exc

    _CONFIGURED = True
    return logger
