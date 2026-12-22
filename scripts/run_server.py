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
from core.host_process import EXIT_CANNOT_RUN  # noqa: E402
from core.logging_utils import configure_runtime_logging, get_server_log_path  # noqa: E402


def explain_missing_media_libraries() -> bool:
    """True if Focal cannot run on this Windows edition; the person is told what to install."""
    from core import host_process

    if sys.platform != "win32" or host_process.has_windows_media_libraries():
        return False
    host_process.show_windows_error(
        "Cette édition de Windows (N) n'a pas les composants multimédias nécessaires à Focal.\n"
        "Paramètres > Fonctionnalités facultatives > Ajouter : « Media Feature Pack », puis redémarrez le PC.\n\n"
        "This edition of Windows (N) lacks the media components Focal needs.\n"
        "Settings > Optional features > Add: “Media Feature Pack”, then restart the PC."
    )
    return True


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
    parent_pid = os.environ.pop("FOCAL_PARENT_PID", "")  # set by the desktop app
    if parent_pid.isdigit():
        from core.host_process import stop_with_parent

        stop_with_parent(int(parent_pid))
    if headless and explain_missing_media_libraries():
        logger.critical("Windows Media Foundation is missing (N edition): install the Media Feature Pack")
        return EXIT_CANNOT_RUN
    try:
        from core.runtime_bootstrap import bootstrap_active_runtime

        rt_state = bootstrap_active_runtime()
        if rt_state.get("active_pack_id"):
            logger.info(
                "Loaded hardware runtime pack: %s (%s)",
                rt_state.get("active_pack_id"),
                rt_state.get("active_provider"),
            )
        elif rt_state.get("fallback_reason"):
            logger.warning("Hardware runtime pack fallback: %s", rt_state.get("fallback_reason"))
    except Exception as rt_exc:
        logger.warning("Hardware runtime bootstrap skipped due to error: %s", rt_exc)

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
    parser.add_argument("--probe-runtime", default="", help="Internal: probe an extracted runtime pack directory and exit")
    parser.add_argument("--probe-provider", default="CPUExecutionProvider", help="Internal: expected ExecutionProvider for --probe-runtime")
    args = parser.parse_args(argv)
    if args.probe_runtime:
        from core.runtime_bootstrap import run_runtime_probe

        return run_runtime_probe(Path(args.probe_runtime), args.probe_provider)
    return run_server(host=args.host, port=args.port, headless=args.headless)


if __name__ == "__main__":
    raise SystemExit(main())
