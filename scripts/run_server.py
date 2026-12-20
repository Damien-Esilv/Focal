#!/usr/bin/env python3
"""
Resilient Focal Server Entry Point
----------------------------------
Safe for both console execution and headless Windows `pythonw.exe` launches:
- Ensures sys.stdout / sys.stderr are redirected to `data/server.log` before
  Uvicorn initializes (preventing `NoneType.isatty()` crashes under pythonw.exe).
- Writes `data/server.pid` and logs full startup tracebacks on failure.
"""
from __future__ import annotations

import argparse
import os
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.config import DATA_DIR, DEFAULT_PORT  # noqa: E402
from core.logging_utils import configure_runtime_logging, get_server_log_path  # noqa: E402


def run_server(host: str = "127.0.0.1", port: int = DEFAULT_PORT, *, headless: bool = False) -> int:
    redirect = headless or sys.stdout is None or sys.stderr is None
    logger = configure_runtime_logging(force_redirect_stdio=redirect)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    pid_file = DATA_DIR / "server.pid"
    try:
        pid_file.write_text(str(os.getpid()), encoding="utf-8")
    except OSError:
        pass

    logger.info("Starting Focal server on http://%s:%s (pid=%s, python=%s)", host, port, os.getpid(), sys.version.split()[0])
    try:
        import uvicorn

        uvicorn.run(
            "app:app",
            host=host,
            port=port,
            log_level="info",
            use_colors=False,
        )
        return 0
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            return 0
        tb = traceback.format_exc()
        logger.critical("Focal server crashed during startup or runtime:\n%s", tb)
        if not redirect:
            sys.stderr.write(f"\n[Focal] Server crashed. Details saved to: {get_server_log_path()}\n{tb}\n")
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Focal local FastAPI server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", str(DEFAULT_PORT))))
    parser.add_argument("--headless", action="store_true", help="Always redirect stdout/stderr to data/server.log")
    args = parser.parse_args(argv)
    return run_server(host=args.host, port=args.port, headless=args.headless)


if __name__ == "__main__":
    raise SystemExit(main())
