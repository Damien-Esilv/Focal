"""Focal Local Server — FastAPI entry point, static mounts, lifecycle watchdog, and routers."""
from __future__ import annotations

import asyncio
import os
import re
import signal
import sys
import threading
import time
import traceback
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from core.config import APP_NAME, APP_VERSION, ASSETS_DIR, DEFAULT_OUTPUT_DIR, DEFAULT_PORT, STATIC_DIR
from core.face_engine import engine
from core.logging_utils import configure_runtime_logging, get_server_log_path
from core.model_hub import model_manager
from core.pet_engine import pet_engine
from core.pipeline import pipeline
from core.runtime_bootstrap import mark_boot_healthy
from core.runtime_hub import runtime_manager
from core.storage import cleanup_incomplete_artifacts, clear_all_caches, get_app_settings
from core.updater import check_for_updates
from routes.events import router as events_router
from routes.models import router as models_router
from routes.people import router as people_router
from routes.people import share_group_photos_with_other_people as _share_group_photos_with_other_people
from routes.results import router as results_router
from routes.runtimes import router as runtimes_router

_logger = configure_runtime_logging()
try:
    _startup_cleanup = cleanup_incomplete_artifacts()
    if any(_startup_cleanup.values()):
        _logger.info("Startup cleanup: %s", _startup_cleanup)
except Exception:
    pass

app = FastAPI(title=f"{APP_NAME} (Local)", version=APP_VERSION)
try:
    mark_boot_healthy()
except Exception:
    pass
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


@app.exception_handler(Exception)
async def _log_unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    _logger.error("Unhandled error on %s %s:\n%s", request.method, request.url.path, tb)
    return JSONResponse(
        status_code=500,
        content={
            "detail": f"Internal server error: {exc}",
            "log_file": str(get_server_log_path()),
        },
    )


@app.middleware("http")
async def _no_stale_static_cache(request: Request, call_next):
    response = await call_next(request)
    path = request.url.path
    if path == "/" or path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response


# --- Auto-shutdown watchdog when all browser tabs close and no job is running ---
_clients_lock = threading.Lock()
_clients: dict[str, float] = {}
_active_streams: set[str] = set()
_ever_had_client = False
_empty_since: float | None = None
_HEARTBEAT_TTL_SEC = 1800.0
_SHUTDOWN_GRACE_SEC = 8.0


def _cleanup_cache_if_enabled() -> bool:
    try:
        if get_app_settings().get("auto_clear_cache_on_exit", True):
            clear_all_caches(spare_kept=True)
            return True
    except Exception:
        pass
    return False


def _trigger_shutdown() -> None:
    _cleanup_cache_if_enabled()
    if os.environ.get("FOCAL_NO_AUTO_SHUTDOWN") == "1":
        # Desktop app: its window is still connected, and a normal stop would wait for it to disconnect
        os._exit(0)
    try:
        os.kill(os.getpid(), signal.SIGTERM)
    except Exception:
        os._exit(0)


def _auto_shutdown_watchdog() -> None:
    global _empty_since
    while True:
        time.sleep(2.0)
        if os.environ.get("FOCAL_NO_AUTO_SHUTDOWN") == "1" or os.environ.get("FACEFINDER_NO_AUTO_SHUTDOWN") == "1":
            continue
        now = time.monotonic()
        with _clients_lock:
            stale = [cid for cid, ts in _clients.items() if now - ts > _HEARTBEAT_TTL_SEC and cid not in _active_streams]
            for cid in stale:
                _clients.pop(cid, None)
            has_clients = bool(_clients) or bool(_active_streams)
            ever = _ever_had_client
            if has_clients:
                _empty_since = None
                continue
            if not ever:
                continue
            if pipeline.get_active_job_id() is not None:
                _empty_since = None
                continue
            if _empty_since is None:
                _empty_since = now
                continue
            elapsed = now - _empty_since
        if elapsed >= _SHUTDOWN_GRACE_SEC:
            _trigger_shutdown()
            return


if os.environ.get("FOCAL_NO_AUTO_SHUTDOWN") != "1" and os.environ.get("FACEFINDER_NO_AUTO_SHUTDOWN") != "1":
    import atexit

    atexit.register(_cleanup_cache_if_enabled)
    threading.Thread(target=_auto_shutdown_watchdog, daemon=True).start()


def _static_version_token() -> str:
    latest = 0
    for ext in ("*.css", "*.js"):
        for p in STATIC_DIR.rglob(ext):
            try:
                latest = max(latest, int(p.stat().st_mtime))
            except OSError:
                pass
    return str(latest or 1)


@app.get("/")
def serve_index() -> HTMLResponse:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    v = _static_version_token()
    html = re.sub(
        r'((?:href|src)="/static/[^"]+\.(?:css|js))(")',
        rf"\1?v={v}\2",
        html,
    )
    return HTMLResponse(content=html, headers={"Cache-Control": "no-store, must-revalidate"})


@app.get("/favicon.ico")
def serve_favicon() -> FileResponse:
    ico = ASSETS_DIR / "icon.ico"
    if not ico.exists():
        raise HTTPException(status_code=404, detail="Favicon not found.")
    return FileResponse(ico, media_type="image/x-icon", headers={"Cache-Control": "no-cache"})


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    settings = get_app_settings()
    pet_engine.set_variant(settings.get("pet_reid_variant", "base"))
    return {
        "model": engine.status,
        "pet_model": pet_engine.status,
        "models": model_manager.get_models_status(active_pet_variant=settings.get("pet_reid_variant", "base")),
        "runtime": runtime_manager.get_status(active_provider=engine.active_provider, settings=settings),
        "active_job_id": pipeline.get_active_job_id(),
        "default_output_dir": DEFAULT_OUTPUT_DIR,
        "platform": sys.platform,
        "app_version": APP_VERSION,
        "settings": settings,
    }


@app.get("/api/update-check")
def api_update_check(force: bool = Query(False)) -> dict[str, Any]:
    return check_for_updates(force=force)


@app.post("/api/heartbeat")
def api_heartbeat(client_id: str = Query("default")) -> dict[str, Any]:
    global _ever_had_client, _empty_since
    with _clients_lock:
        _clients[client_id] = time.monotonic()
        _ever_had_client = True
        _empty_since = None
        count = len(_clients)
    return {"ok": True, "clients": count}


@app.post("/api/tab-closed")
def api_tab_closed(client_id: str = Query("default")) -> dict[str, Any]:
    global _empty_since
    with _clients_lock:
        _clients.pop(client_id, None)
        _active_streams.discard(client_id)
        if not _clients and not _active_streams and _ever_had_client:
            _empty_since = time.monotonic()
        count = len(_clients)
    return {"ok": True, "clients": count}


@app.get("/api/session/stream")
async def api_session_stream(request: Request, client_id: str = Query("default")) -> StreamingResponse:
    """Lightweight SSE keep-alive: keeps the server alive as long as the browser tab stays open."""
    global _ever_had_client, _empty_since

    with _clients_lock:
        _active_streams.add(client_id)
        _clients[client_id] = time.monotonic()
        _ever_had_client = True
        _empty_since = None

    async def event_generator():
        global _empty_since
        try:
            yield "event: connected\ndata: ok\n\n"
            while True:
                if await request.is_disconnected():
                    break
                await asyncio.sleep(20.0)
                with _clients_lock:
                    _clients[client_id] = time.monotonic()
                yield ": keep-alive\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            with _clients_lock:
                _active_streams.discard(client_id)
                _clients.pop(client_id, None)
                if not _clients and not _active_streams and _ever_had_client:
                    _empty_since = time.monotonic()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/shutdown")
def api_shutdown() -> dict[str, Any]:
    threading.Timer(0.3, _trigger_shutdown).start()
    return {"stopping": True}


app.include_router(models_router)
app.include_router(runtimes_router)
app.include_router(events_router)
app.include_router(people_router)
app.include_router(results_router)

__all__ = [
    "app",
    "_cleanup_cache_if_enabled",
    "_share_group_photos_with_other_people",
]


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", str(DEFAULT_PORT)))
    _logger.info("Launching Focal directly via app.py on http://127.0.0.1:%s", port)
    try:
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="info", use_colors=False)
    except BaseException as exc:
        if not isinstance(exc, (KeyboardInterrupt, SystemExit)):
            _logger.critical("Fatal error running app.py:\n%s", traceback.format_exc())
            raise
