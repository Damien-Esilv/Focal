#!/usr/bin/env python3
"""
Focal black-box end-to-end check
--------------------------------
Drives a REAL Focal server (source checkout, compiled `focal-server`, or an installed
desktop app) through the same HTTP API as the interface, with the real AI models:

  reference photo -> gallery -> analysis -> results -> export -> ZIP -> clusters

plus the cases that break on real machines: accents, spaces, emoji, >260-char paths,
HEIC, corrupted files, same file name in two folders, web gallery with failing photos,
cancel, crash and restart, hardware runtime packs.

Nothing here is shipped in the app. Only generated images and the public sample photo
bundled in the `insightface` wheel are used.

Examples:
  python scripts/e2e_api_check.py --server "python scripts/run_server.py" --models-dir data/models
  python scripts/e2e_api_check.py --server src-tauri/resources/focal-server/focal-server --models-dir ...
  python scripts/e2e_api_check.py --app-data-dir "%APPDATA%/com.damienesilv.focal"   # installed app
  python scripts/e2e_api_check.py --server ... --pack linux_openvino --expect-pack ok
  python scripts/e2e_api_check.py --server ... --pack linux_cuda12 --expect-pack refused
"""
from __future__ import annotations

import argparse
import contextlib
import http.server
import importlib.util
import io
import json
import os
import re
import shlex
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from pillow_heif import register_heif_opener

# Relative boxes (x1, y1, x2, y2) of two people on the public sample photo `t1.jpg` (6 faces)
FACE_ALICE = (0.364, 0.303, 0.448, 0.469)
FACE_BOB = (0.706, 0.071, 0.792, 0.232)
GROUP_FACE_COUNT = 6
GPS = (48.8566, 2.3522)

register_heif_opener()
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


# --------------------------------------------------------------------------- reporting


class Report:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.metrics: dict[str, Any] = {}

    def run(self, name: str, fn: Callable[[], Any]) -> bool:
        t0 = time.perf_counter()
        try:
            detail = fn()
            ok = True
        except Exception as exc:
            ok = False
            detail = f"{type(exc).__name__}: {exc}"
            if not isinstance(exc, AssertionError):
                detail += "\n" + traceback.format_exc(limit=4)
        secs = time.perf_counter() - t0
        self.rows.append({"name": name, "ok": ok, "detail": str(detail or ""), "seconds": round(secs, 2)})
        print(f"[{'OK  ' if ok else 'FAIL'}] {name} ({secs:.1f}s){' - ' + str(detail) if detail else ''}", flush=True)
        return ok

    @property
    def failures(self) -> list[dict[str, Any]]:
        return [r for r in self.rows if not r["ok"]]


# --------------------------------------------------------------------------- HTTP client


class Api:
    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")
        # Never go through a system proxy: the server is local
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def raw(self, method: str, path: str, body: bytes | None = None, headers: dict[str, str] | None = None, timeout: float = 120) -> tuple[int, bytes, Any]:
        req = urllib.request.Request(self.base + path, data=body, method=method, headers=headers or {})
        try:
            with self.opener.open(req, timeout=timeout) as resp:
                return resp.status, resp.read(), resp.headers
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read(), exc.headers

    def call(self, method: str, path: str, payload: Any = None, *, expect: int = 200, timeout: float = 120) -> Any:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        status, data, _ = self.raw(method, path, body, {"Content-Type": "application/json"} if body else None, timeout)
        assert status == expect, f"{method} {path} -> HTTP {status} (expected {expect}): {data[:400]!r}"
        return json.loads(data) if data else None

    def upload(self, path: str, field: str, files: list[tuple[str, bytes]], *, expect: int = 200) -> Any:
        boundary = uuid.uuid4().hex
        buf = io.BytesIO()
        for name, content in files:
            buf.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="{name}"\r\n'.encode("utf-8"))
            buf.write(b"Content-Type: application/octet-stream\r\n\r\n" + content + b"\r\n")
        buf.write(f"--{boundary}--\r\n".encode())
        status, data, _ = self.raw("POST", path, buf.getvalue(), {"Content-Type": f"multipart/form-data; boundary={boundary}"})
        assert status == expect, f"POST {path} -> HTTP {status}: {data[:400]!r}"
        return json.loads(data)

    def wait_job(self, job_id: str, timeout: float) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            job = self.call("GET", f"/api/jobs/{job_id}")
            if job["status"] != "running":
                return job
            time.sleep(0.15)
        raise AssertionError(f"job still running after {timeout:.0f}s: {job}")


# --------------------------------------------------------------------------- server process


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Server:
    """Starts Focal exactly like the Tauri shell does (same arguments and environment)."""

    def __init__(self, cmd: list[str], data_dir: Path, models_dir: Path | None, extra_env: dict[str, str] | None = None) -> None:
        self.cmd = cmd
        self.data_dir = data_dir
        self.models_dir = models_dir
        self.extra_env = extra_env or {}
        self.proc: subprocess.Popen[bytes] | None = None
        self.api = Api("http://127.0.0.1:0")
        self.boot_seconds = 0.0

    def start(self, timeout: float = 240) -> Api:
        port = free_port()
        env = {
            **os.environ,
            "FOCAL_DATA_DIR": str(self.data_dir),
            "FOCAL_NO_AUTO_SHUTDOWN": "1",
            "PYTHONUTF8": "1",
            "PYTHONIOENCODING": "utf-8",
            **self.extra_env,
        }
        if self.models_dir:
            env["FOCAL_MODELS_DIR"] = str(self.models_dir)
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            [*self.cmd, "--host", "127.0.0.1", "--port", str(port), "--headless"],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.api = Api(f"http://127.0.0.1:{port}")
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise AssertionError(f"server exited with code {self.proc.returncode} during startup\n{self.log_tail()}")
            with contextlib.suppress(OSError, urllib.error.URLError):
                if self.api.raw("GET", "/api/status", timeout=30)[0] == 200:
                    self.boot_seconds = time.perf_counter() - t0
                    return self.api
            time.sleep(0.2)
        raise AssertionError(f"server not ready after {timeout:.0f}s\n{self.log_tail()}")

    def stop(self, *, kill: bool = False) -> None:
        if self.proc and self.proc.poll() is None:
            if kill or sys.platform == "win32":
                self.proc.kill()  # what the desktop shell does
            else:
                self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=20)
        self.proc = None

    def log_text(self) -> str:
        log = self.data_dir / "server.log"
        return log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""

    def log_tail(self, lines: int = 40) -> str:
        return "\n".join(self.log_text().splitlines()[-lines:])


# --------------------------------------------------------------------------- images


def locate_group_photo(explicit: str) -> Path:
    if explicit:
        return Path(explicit)
    spec = importlib.util.find_spec("insightface")
    if spec and spec.origin:
        cand = Path(spec.origin).parent / "data" / "images" / "t1.jpg"
        if cand.is_file():
            return cand
    raise SystemExit("Sample photo not found: install insightface or pass --group-photo")


def portrait(group: Image.Image, box: tuple[float, float, float, float]) -> Image.Image:
    """One clean face centred on a neutral background (a typical reference photo)."""
    w, h = group.size
    x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    mx, my = (x2 - x1) * 0.45, (y2 - y1) * 0.35
    crop = group.crop((int(max(0, x1 - mx)), int(max(0, y1 - my)), int(min(w, x2 + mx)), int(min(h, y2 + my))))
    scale = 420 / max(crop.size)
    crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (640, 640), (128, 128, 128))
    canvas.paste(crop, ((640 - crop.width) // 2, (640 - crop.height) // 2))
    return canvas


def encode(img: Image.Image, fmt: str = "JPEG", **kw: Any) -> bytes:
    buf = io.BytesIO()
    img.save(buf, fmt, **({"quality": 95} if fmt in ("JPEG", "WEBP", "HEIF") else {}), **kw)
    return buf.getvalue()


def win_long(path: Path) -> str:
    """Extended-length form so this script can itself create >260-char paths on Windows."""
    return "\\\\?\\" + str(path) if sys.platform == "win32" else str(path)


def write(path: Path, data: bytes) -> None:
    os.makedirs(win_long(path.parent), exist_ok=True)
    with open(win_long(path), "wb") as f:
        f.write(data)


class Gallery:
    """A deliberately nasty photo folder, with the exact answer expected from Focal."""

    def __init__(self, root: Path, group: Image.Image) -> None:
        self.root = root
        solo_a, solo_b = portrait(group, FACE_ALICE), portrait(group, FACE_BOB)
        empty = Image.effect_noise((1280, 720), 24).convert("RGB").filter(ImageFilter.GaussianBlur(6))
        exif = Image.Exif()
        exif[0x0112] = 6  # stored rotated, must be displayed upright
        jpg = encode(group)
        self.readable = {
            "IMG_0001.JPG": (jpg, "AB"),
            "Été à Noël/photo de groupe n°1.jpg": (encode(group.resize((1920, 1329))), "AB"),
            "日本 😀/グループ.webp": (encode(group, "WEBP"), "AB"),
            "iPhone/IMG_4242.HEIC": (encode(group, "HEIF"), "AB"),
            "tourne.jpg": (encode(group.transpose(Image.Transpose.ROTATE_90), exif=exif), "AB"),
            "portrait A.png": (encode(solo_a, "PNG"), "A"),
            "portrait B.jpeg": (encode(solo_b), "B"),
            "paysage.jpg": (encode(empty), ""),
            "vacances...suite 100% l'été #1 [copie] (2)+&.jpg": (encode(group.resize((1100, 761))), "AB"),
            # Same file name in two folders, two different photos (cameras restart at IMG_0001)
            "101CANON/IMG_7777.jpg": (encode(solo_a), "A"),
            "102CANON/IMG_7777.jpg": (encode(solo_b), "B"),
        }
        deep = "/".join(["un dossier au nom vraiment très long pour dépasser la limite"] * 4)
        self.readable[f"{deep}/profond.jpg"] = (encode(group.resize((1600, 1108))), "AB")
        self.broken = {"abimee.jpg": os.urandom(4096), "vide.jpg": b"", "coupee.jpg": jpg[: len(jpg) // 40]}
        for rel, (data, _) in self.readable.items():
            write(root / rel, data)
        for rel, data in self.broken.items():
            write(root / rel, data)
        write(root / "notes.txt", b"not a photo")

    def expected(self, who: str) -> int:
        return sum(1 for _, people in self.readable.values() if who in people)

    @property
    def total(self) -> int:
        return len(self.readable) + len(self.broken)


# --------------------------------------------------------------------------- scenarios


class Suite:
    def __init__(self, args: argparse.Namespace, work: Path, report: Report) -> None:
        self.args = args
        self.work = work
        self.r = report
        self.group_path = locate_group_photo(args.group_photo)
        self.group = Image.open(self.group_path).convert("RGB")
        self.timeout = float(args.job_timeout)
        self.server: Server | None = None
        self.api = Api(args.base_url or "http://127.0.0.1:0")
        self.people: dict[str, str] = {}
        self.event_id = ""

    # ---- helpers

    def status(self) -> dict[str, Any]:
        return self.api.call("GET", "/api/status")

    def create_event(self, name: str, source: Path | str, source_type: str = "folder", **extra: Any) -> str:
        ev = self.api.call(
            "POST",
            "/api/events",
            {
                "name": name,
                "source_type": source_type,
                "source": str(source),
                "output_dir": str(self.work / "Photos triées été"),
                "location": {"label": "Paris", "lat": GPS[0], "lon": GPS[1], "apply_if_missing": True, "gps_mode": "hybrid"},
                "selected_person_ids": list(self.people.values()),
                **extra,
            },
        )
        return ev["id"]

    def run_event(self, event_id: str) -> dict[str, Any]:
        job = self.api.call("POST", f"/api/events/{event_id}/run")
        done = self.api.wait_job(job["job_id"], self.timeout)
        assert done["status"] == "completed", f"job ended as {done['status']}: {done.get('error') or done.get('message')}"
        return self.api.call("GET", f"/api/events/{event_id}/results")["results"]

    def matches(self, results: dict[str, Any], who: str) -> list[dict[str, Any]]:
        return results["people"][self.people[who]]["matches"]

    # ---- steps

    def check_find_app(self) -> str:
        """The desktop shell picks a free port: read it from the log of the installed app."""
        log = Path(self.args.app_data_dir) / "server.log"
        t0 = time.monotonic()
        while time.monotonic() - t0 < 240:
            text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
            urls = re.findall(r"Starting Focal server on (http://[\d.]+:\d+)", text)
            if urls:
                api = Api(urls[-1])
                with contextlib.suppress(OSError, urllib.error.URLError):
                    if api.raw("GET", "/api/status", timeout=30)[0] == 200:
                        self.api = api
                        return f"{urls[-1]} after {time.monotonic() - t0:.0f}s"
            time.sleep(0.5)
        raise AssertionError(f"no server found through {log}")

    def check_boot(self) -> str:
        st = self.status()
        code, html, _ = self.api.raw("GET", "/")
        assert code == 200 and b"<html" in html.lower(), f"interface not served (HTTP {code})"
        assets = sorted(set(re.findall(r'(?:src|href)="(/static/[^"]+)"', html.decode("utf-8"))))
        assert assets, "no static file referenced by the interface"
        for asset in assets:
            code = self.api.raw("GET", asset)[0]
            assert code == 200, f"{asset} -> HTTP {code}"
        hw = st["model"]["hardware"]
        self.r.metrics["hardware"] = hw
        self.r.metrics["app_version"] = st["app_version"]
        rt = st["runtime"]
        self.r.metrics["packs"] = {"recommended": rt["recommended_pack_id"], "visible": [p["id"] for p in rt["packs"]], "prompt": rt["show_prompt"]}
        self.r.metrics["boot_seconds"] = round(self.server.boot_seconds, 2) if self.server else None
        return f"v{st['app_version']} on {st['platform']} - {hw['summary']}"

    def check_models(self) -> str:
        """First launch: models are downloaded by Focal itself, then used."""
        t0 = time.perf_counter()
        installed = {m["id"]: m["installed"] for m in self.api.call("GET", "/api/models")["models"]}
        human = next(mid for mid in installed if "buffalo" in mid)
        if installed[human]:
            return "already installed"
        self.api.call("POST", "/api/models/download", {"model_ids": [human]})
        self._wait_models([human])
        return f"downloaded by Focal in {time.perf_counter() - t0:.0f}s"

    def _wait_models(self, ids: list[str], timeout: float = 1200) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            st = self.api.call("GET", "/api/models")
            if all(m["installed"] for m in st["models"] if m["id"] in ids):
                return
            assert st["active_download"], f"download stopped before the end: {[(m['id'], m['installed'], m['download_state']) for m in st['models']]}"
            time.sleep(1)
        raise AssertionError(f"models not installed after {timeout:.0f}s")

    def check_reference(self) -> str:
        for name, box in (("Zoé Élan-Ünal", FACE_ALICE), ("Bob", FACE_BOB)):
            person = self.api.call("POST", "/api/people", {"name": name})
            self.people["A" if box is FACE_ALICE else "B"] = person["id"]
        solo = portrait(self.group, FACE_ALICE)
        res = self.api.upload(
            f"/api/people/{self.people['A']}/photos",
            "files",
            [("référence été.jpg", encode(solo)), ("iphone.HEIC", encode(solo.resize((800, 800)), "HEIF")), ("cassée.jpg", b"\xff\xd8garbage" * 40)],
        )
        assert len(res["added"]) == 2, f"expected 2 readable references, got {len(res['added'])}: {res['decode_errors']}"
        assert len(res["decode_errors"]) == 1, f"corrupted file not reported: {res['decode_errors']}"
        assert all(p["face_count"] == 1 and p["valid"] for p in res["added"]), res["added"]
        res = self.api.upload(f"/api/people/{self.people['B']}/photos", "files", [("bob.jpg", encode(portrait(self.group, FACE_BOB)))])
        assert res["added"][0]["valid"], res["added"]
        return "2 people, JPEG + HEIC references, corrupted file reported"

    def check_group_reference(self) -> str:
        """A group photo as reference must resolve to the right face by itself."""
        res = self.api.upload(f"/api/people/{self.people['A']}/photos", "files", [("groupe.jpg", encode(self.group))])
        rec = res["added"][0]
        assert rec["face_count"] == GROUP_FACE_COUNT, f"{rec['face_count']} faces on the group photo, expected {GROUP_FACE_COUNT}"
        box = rec["faces"][rec["selected_face_idx"]]["bbox_norm"] if rec["selected_face_idx"] is not None else None
        assert box and abs(box[0] - FACE_ALICE[0]) < 0.03, f"wrong face selected: {box}"
        return f"{rec['face_count']} faces, right one selected"

    def check_main(self) -> str:
        gallery = Gallery(self.work / "Galerie été 2026 – Zoé & Léo", self.group)
        probe = self.api.call("POST", "/api/probe-source", {"source_type": "folder", "source": str(gallery.root)})
        assert probe["ok"] and probe["photo_count"] == gallery.total, f"probe found {probe.get('photo_count')} photos, expected {gallery.total}"
        self.event_id = self.create_event("Fête d'été : Zoé/Léo", gallery.root)
        t0 = time.perf_counter()
        results = self.run_event(self.event_id)
        self.r.metrics["main_job_seconds"] = round(time.perf_counter() - t0, 2)
        self.r.metrics["total_faces"] = results.get("total_faces")
        self.results, self.gallery = results, gallery
        for who in "AB":
            found = sorted(m["filename"] for m in self.matches(results, who))
            assert len(found) == gallery.expected(who), (
                f"person {who}: {len(found)} photos instead of {gallery.expected(who)}: {found}"
            )
            # Same picture in other formats, one stored rotated: the face must be found at the same place
            boxes = {m["filename"]: m["bbox_norm"] for m in self.matches(results, who)}
            for name in ("tourne.jpg", "IMG_4242.HEIC"):
                gap = max(abs(a - b) for a, b in zip(boxes[name], boxes["IMG_0001.JPG"]))
                assert gap < 0.03, f"person {who}: face at {boxes[name]} in {name}, {boxes['IMG_0001.JPG']} in the same JPEG"
        st = self.status()["model"]
        self.r.metrics["provider"] = st["active_provider"]
        if self.args.expect_provider:
            assert st["active_provider"] == self.args.expect_provider, f"runs on {st['active_provider']}, expected {self.args.expect_provider}"
        return f"{results.get('total_photos')} photos, {results.get('total_faces')} faces, exact matches, {st['active_provider']}"

    def check_export(self) -> str:
        n = 0
        for who in "AB":
            entry = self.results["people"][self.people[who]]
            folder = Path(entry["folder_path"])
            assert folder.is_dir(), f"missing export folder {folder}"
            for m in entry["matches"]:
                out = folder / m["filename"]
                assert out.is_file() and out.stat().st_size > 0, f"missing export {out}"
                with Image.open(out) as im:
                    im.load()
                    if out.suffix.lower() in (".jpg", ".jpeg"):
                        gps = im.getexif().get_ifd(0x8825)
                        assert gps, f"no GPS written in {out.name}"
                        lat = float(gps[2][0]) + float(gps[2][1]) / 60 + float(gps[2][2]) / 3600
                        assert abs(lat - GPS[0]) < 0.001, f"wrong GPS in {out.name}: {lat}"
                n += 1
        for rel, (data, _) in self.gallery.readable.items():
            with open(win_long(self.gallery.root / rel), "rb") as f:
                assert f.read() == data, f"original photo modified: {rel}"
        return f"{n} files exported with GPS, originals untouched"

    def check_tags(self) -> str:
        """Names and custom tags written in the exported JPEGs, without losing GPS or touching the originals."""
        res = self.api.call("POST", f"/api/events/{self.event_id}/results/apply-tags", {"person_id": "all", "custom_tags": ["Été 2026"]})
        n = 0
        for who in "AB":
            entry = self.results["people"][self.people[who]]
            for m in entry["matches"]:
                out = Path(entry["folder_path"]) / m["filename"]
                if out.suffix.lower() not in (".jpg", ".jpeg"):
                    continue
                with Image.open(out) as im:
                    im.load()
                    exif = im.getexif()
                    raw = exif.get(0x9C9E) or b""  # XPKeywords, UTF-16
                    tags = (raw if isinstance(raw, bytes) else bytes(raw)).decode("utf-16-le").rstrip("\0").split(";")
                    assert entry["person_name"] in tags and "Été 2026" in tags, f"tags of {out.name}: {tags}"
                    assert exif.get_ifd(0x8825), f"GPS lost in {out.name}"
                n += 1
        assert n and res["tagged"], f"nothing tagged: {res['tagged']} / {n}"
        for rel, (data, _) in self.gallery.readable.items():
            with open(win_long(self.gallery.root / rel), "rb") as f:
                assert f.read() == data, f"original photo modified: {rel}"
        return f"{n} exported photos tagged, GPS kept, originals untouched"

    def check_zip_download(self) -> str:
        code, data, headers = self.api.raw("GET", f"/api/events/{self.event_id}/results/zip?person_id=all")
        assert code == 200, f"HTTP {code}"
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            assert zf.testzip() is None
            names = zf.namelist()
        expected = {m["filename"] for who in "AB" for m in self.matches(self.results, who)}
        assert set(names) == expected, f"ZIP content differs: {sorted(names)} vs {sorted(expected)}"
        return f"{len(names)} photos, {headers.get('Content-Disposition', '')[:60]}"

    def check_previews(self) -> str:
        n = 0
        for who in "AB":
            for m in self.matches(self.results, who):
                name = urllib.parse.quote(m["filename"])
                for suffix in ("", "?full=true"):
                    code, data, _ = self.api.raw("GET", f"/api/events/{self.event_id}/preview/{name}{suffix}")
                    assert code == 200, f"preview {m['filename']}{suffix} -> HTTP {code}"
                    shown = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("L")  # as browsers do
                    if m["filename"] in ("tourne.jpg", "IMG_4242.HEIC", "IMG_0001.JPG"):  # must all be shown upright
                        want = np.asarray(self.group.convert("L").resize((90, 62)), dtype=np.float32)
                        gap = float(np.abs(np.asarray(shown.resize((90, 62)), dtype=np.float32) - want).mean())
                        assert gap < 12, f"preview of {m['filename']}{suffix} looks wrong (difference {gap:.0f}, size {shown.size})"
                    n += 1
                self.api.call("GET", f"/api/events/{self.event_id}/photo-info/{name}")
        return f"{n} previews decoded, rotated photos upright"

    def check_clusters(self) -> str:
        res = self.api.call("GET", f"/api/events/{self.event_id}/clusters?mode=all", timeout=300)
        clusters = res["clusters"]
        # 6 people on the group photo, 2 are known
        assert len(clusters) == GROUP_FACE_COUNT - 2, f"{len(clusters)} unknown people instead of {GROUP_FACE_COUNT - 2}"
        return f"{len(clusters)} unknown people grouped"

    def check_rematch(self) -> str:
        job = self.api.call("POST", f"/api/events/{self.event_id}/rematch", {"force_reindex": False})
        done = self.api.wait_job(job["job_id"], self.timeout)
        assert done["status"] == "completed", done
        again = self.api.call("GET", f"/api/events/{self.event_id}/results")["results"]
        for who in "AB":
            assert len(self.matches(again, who)) == len(self.matches(self.results, who))
        return "same results from cache"

    def check_face_detail(self) -> str:
        """Wide shot: the detailed search, on the same hardware, finds the small faces the standard one misses."""
        folder = self.work / "plan large"
        folder.mkdir()
        wide = Image.new("RGB", (6000, 4000), (90, 90, 90))
        tile = self.group.resize((750, round(750 * self.group.height / self.group.width)), Image.LANCZOS)
        for i in range(8):
            wide.paste(tile, (300 + 1400 * (i % 4), 700 + 1600 * (i // 4)))
        (folder / "foule.jpg").write_bytes(encode(wide))
        present = 8 * GROUP_FACE_COUNT
        event = self.create_event("Plan large", folder)
        found = {"standard": self.run_event(event)["total_faces"]}
        try:
            for detail in ("high", "max"):
                self.api.call("PUT", "/api/settings", {"face_search_detail": detail})
                job = self.api.call("POST", f"/api/events/{event}/rematch", {"force_reindex": False})
                assert self.api.wait_job(job["job_id"], self.timeout)["status"] == "completed"
                found[detail] = self.api.call("GET", f"/api/events/{event}/results")["results"]["total_faces"]
        finally:
            self.api.call("PUT", "/api/settings", {"face_search_detail": "standard"})
        self.r.metrics["wide_shot_faces"] = found
        assert found["standard"] < present, f"this photo no longer needs the detailed search: {found}"
        assert found["high"] >= present - 1 and found["max"] >= present - 1, f"{present} faces present, found {found}"
        log = self.server.log_text() if self.server else (Path(self.args.app_data_dir) / "server.log").read_text(encoding="utf-8", errors="replace")
        assert "cannot search faces at" not in log, "the detailed search does not run on this hardware (see server.log)"
        return f"{present} faces present, found {found}"

    def check_source_change(self) -> str:
        """Same search, then another folder (or a replaced file) with the same file names: no stale faces."""
        a, b = encode(portrait(self.group, FACE_ALICE)), encode(portrait(self.group, FACE_BOB))
        first, second = self.work / "carte 1", self.work / "carte 2"
        write(first / "DSC_0001.jpg", a)
        write(second / "DSC_0001.jpg", b)
        eid = self.create_event("Changement de dossier", first)

        def found() -> str:
            res = self.run_event(eid)
            return "".join(who for who in "AB" if self.matches(res, who))

        assert (got := found()) == "A", f"first folder: found {got!r}, expected 'A'"
        self.api.call("PUT", f"/api/events/{eid}", {"source": str(second)})
        assert (got := found()) == "B", f"after changing the folder: found {got!r}, expected 'B'"
        write(second / "DSC_0001.jpg", a)
        assert (got := found()) == "A", f"after replacing the file: found {got!r}, expected 'A'"
        return "new folder and replaced file both re-analysed"

    def check_zip_source(self) -> str:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for rel, (data, _) in self.gallery.readable.items():
                zf.writestr(rel, data)
            zf.writestr("__MACOSX/._IMG_0001.JPG", b"junk")
        up = self.api.upload("/api/upload-zip", "file", [("Album été Zoé.zip", buf.getvalue())])
        assert up["photo_count"] == len(self.gallery.readable), up
        results = self.run_event(self.create_event("Archive ZIP", up["path"]))
        for who in "AB":
            assert len(self.matches(results, who)) == self.gallery.expected(who), f"person {who}: {len(self.matches(results, who))}"
        return f"{up['photo_count']} photos from ZIP, exact matches"

    def check_web_gallery(self) -> str:
        """Web gallery where one photo is missing and one connection is cut halfway the first time."""
        good = encode(self.group)
        hits: dict[str, int] = {}

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None: ...

            def do_GET(self) -> None:
                name = self.path.split("?")[0].strip("/")
                hits[name] = hits.get(name, 0) + 1
                if name == "galerie":
                    body = ("<html><head><title>Mariage</title></head><body>" + "".join(f'<a href="/{n}"><img src="/{n}"></a>' for n in ("p1.jpg", "p2.jpg", "p3.jpg", "p4.jpg")) + "</body></html>").encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                elif name == "p4.jpg":
                    self.send_error(404)
                    return
                else:
                    body = good + b"\0" * int(name[1])  # distinct files
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if name == "p2.jpg" and hits[name] == 1:
                    self.wfile.write(body[: len(body) // 2])
                    self.wfile.flush()
                    self.connection.shutdown(socket.SHUT_RDWR)
                    return
                with contextlib.suppress(OSError):
                    self.wfile.write(body)

        class LocalServer(http.server.ThreadingHTTPServer):
            def server_bind(self) -> None:
                # HTTPServer.server_bind looks up the machine's full name: 35 s on some Macs
                socketserver.TCPServer.server_bind(self)
                self.server_name, self.server_port = self.server_address[:2]

        httpd = LocalServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{httpd.server_address[1]}/galerie"
            probe = self.api.call("POST", "/api/probe-source", {"source_type": "url", "source": url})
            assert probe["ok"] and probe["photo_count"] == 4, f"probe: {probe}"
            results = self.run_event(self.create_event("Galerie web", url, "url"))
            found = sorted(m["filename"] for m in self.matches(results, "A"))
            assert len(found) == 3, f"expected 3 photos despite the cut connection, got {found}"
        finally:
            httpd.shutdown()
        return "3/4 photos analysed, cut connection retried, missing photo skipped"

    def check_unreachable(self) -> str:
        probe = self.api.call("POST", "/api/probe-source", {"source_type": "url", "source": f"http://127.0.0.1:{free_port()}/x"})
        assert not probe["ok"] and probe["error_code"], probe
        eid = self.create_event("Hors ligne", f"http://127.0.0.1:{free_port()}/x", "url")
        job = self.api.call("POST", f"/api/events/{eid}/run")
        done = self.api.wait_job(job["job_id"], 180)
        assert done["status"] == "error" and done["error"], f"expected a clean error, got {done}"
        return f"clean error: {done['error'][:70]}"

    def check_cancel(self) -> str:
        root = self.work / "grosse galerie"
        big = self.group.resize((2400, 1661))
        n = int(self.args.cancel_photos)
        for i in range(n):
            write(root / f"vue_{i:03d}.jpg", self._variant(big, i))
        eid = self.create_event("Annulation", root)
        job = self.api.call("POST", f"/api/events/{eid}/run")
        deadline = time.monotonic() + self.timeout
        while time.monotonic() < deadline:
            snap = self.api.call("GET", f"/api/jobs/{job['job_id']}")
            if snap["status"] != "running" or (snap["phase"] == "index" and snap["current"] >= 2):
                break
            time.sleep(0.02)
        assert snap["status"] == "running", f"finished before it could be cancelled: {snap}"
        t0 = time.perf_counter()
        self.api.call("POST", f"/api/jobs/{job['job_id']}/cancel")
        done = self.api.wait_job(job["job_id"], 60)
        stopped_in = time.perf_counter() - t0
        assert done["status"] == "cancelled", done
        at = snap["current"]
        t0 = time.perf_counter()
        results = self.run_event(eid)
        secs = time.perf_counter() - t0
        self.r.metrics["photos_per_second"] = round((n - at) / secs, 2)
        assert len(self.matches(results, "A")) == n, f"{len(self.matches(results, 'A'))}/{n} after resuming"
        return f"stopped in {stopped_in:.1f}s at {at}/{n}, resumed to {n}/{n} ({(n - at) / secs:.1f} photos/s)"

    @staticmethod
    def _variant(img: Image.Image, i: int) -> bytes:
        out = img.copy()
        out.paste((i * 7 % 255, i * 13 % 255, 90), (0, 0, 40, 40))
        return encode(out)

    def check_restart(self) -> str:
        """Crash (kill -9) then restart: everything must still be there."""
        assert self.server
        before = self.api.call("GET", "/api/people")
        self.server.stop(kill=True)
        self.api = self.server.start()
        after = self.api.call("GET", "/api/people")
        assert [p["id"] for p in after] == [p["id"] for p in before], "people lost after a crash"
        again = self.api.call("GET", f"/api/events/{self.event_id}/results")["results"]
        assert len(self.matches(again, "A")) == len(self.matches(self.results, "A")), "results lost after a crash"
        return f"restarted in {self.server.boot_seconds:.1f}s, data intact"

    def check_app_recovers(self) -> str:
        """The server dies while the window is open (e.g. graphics driver crash): the app must restart it."""
        before = self.api.call("GET", "/api/people")
        pid_file = Path(self.args.app_data_dir) / "server.pid"
        old_pid = int(pid_file.read_text(encoding="utf-8"))
        t0 = time.monotonic()
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/F", "/PID", str(old_pid)], check=True, capture_output=True)
        else:
            os.kill(old_pid, signal.SIGKILL)
        while time.monotonic() - t0 < 120:
            with contextlib.suppress(OSError, ValueError):
                if int(pid_file.read_text(encoding="utf-8")) != old_pid:
                    break
            time.sleep(0.2)
        else:
            raise AssertionError("the app did not restart its server")
        self.check_find_app()
        after = self.api.call("GET", "/api/people")
        assert [p["id"] for p in after] == [p["id"] for p in before], "people lost"
        return f"server restarted by the app in {time.monotonic() - t0:.1f}s, data intact"

    def check_pets(self) -> str:
        """Cat detection + re-identification (chelsea.png is a CC0 picture bundled with scikit-image)."""
        spec = importlib.util.find_spec("skimage")
        assert spec and spec.origin, "scikit-image not installed"
        cat = Image.open(Path(spec.origin).parent / "data" / "chelsea.png").convert("RGB")
        pet = self.api.call("POST", "/api/people", {"name": "Chelsea", "kind": "pet"})
        needed = self.api.call("POST", "/api/models/ensure-for-selection", {"person_ids": [pet["id"]]})
        self._wait_models(needed["missing"])
        t0 = time.monotonic()
        res = self.api.upload(f"/api/people/{pet['id']}/photos", "files", [("chat.png", encode(cat, "PNG"))])
        assert not res["models_pending"], "pet models are not installed"
        assert res["added"][0]["face_count"] == 1, f"cat not found on the reference: {res['added']}"
        root = self.work / "Animaux"
        write(root / "chat miroir.jpg", encode(cat.transpose(Image.Transpose.FLIP_LEFT_RIGHT)))
        write(root / "chat petit.jpg", encode(cat.resize((320, 213))))
        write(root / "groupe.jpg", encode(self.group))
        eid = self.create_event("Animaux", root, selected_person_ids=[pet["id"]])
        t1 = time.monotonic()
        results = self.run_event(eid)
        t2 = time.monotonic()
        found = sorted(m["filename"] for m in results["people"][pet["id"]]["matches"])
        assert found == ["chat miroir.jpg", "chat petit.jpg"], f"wrong pet matches: {found}"
        return f"cat found on {len(found)}/2 photos, none on the group photo - {self.status()['pet_model'].get('active_provider')} (reference {t1 - t0:.1f}s, search {t2 - t1:.1f}s)"

    def check_no_crash_in_log(self) -> str:
        log = Path(self.args.app_data_dir) / "server.log"
        text = self.server.log_text() if self.server else log.read_text(encoding="utf-8", errors="replace")
        assert "Traceback (most recent call last)" not in text, "traceback in server.log:\n" + text[text.index("Traceback") :][:1800]
        return f"{len(text.splitlines())} log lines, no traceback"

    # ---- embeddings, to compare hardware back ends

    def embeddings(self) -> dict[str, np.ndarray]:
        data_dir = self.server.data_dir if self.server else Path(self.args.app_data_dir)
        npz = next((data_dir / "cache" / self.event_id).rglob("*.npz"))
        with np.load(npz, allow_pickle=True) as z:
            return {k: z[k] for k in z.files if k in ("face_embeddings", "face_file_indices", "indexed_files", "face_bboxes_norm")}

    def check_compare(self) -> str:
        ref = np.load(self.args.compare_embeddings, allow_pickle=True)
        cur = self.embeddings()
        a, b = ref["face_embeddings"], cur["face_embeddings"]
        assert a.shape == b.shape, f"{b.shape[0]} faces instead of {a.shape[0]}"
        worst = 1.0
        names_a, names_b = list(ref["indexed_files"]), list(cur["indexed_files"])
        assert sorted(names_a) == sorted(names_b)
        for name in names_a:
            ea = a[ref["face_file_indices"] == names_a.index(name)]
            eb = b[cur["face_file_indices"] == names_b.index(name)]
            assert len(ea) == len(eb), f"{name}: {len(eb)} faces instead of {len(ea)}"
            if len(ea):
                worst = min(worst, float((ea @ eb.T).max(axis=1).min()))
        self.r.metrics["min_cosine_vs_reference"] = round(worst, 6)
        assert worst >= self.args.min_cosine, f"cosine {worst:.6f} < {self.args.min_cosine}"
        return f"{a.shape[0]} faces, worst cosine {worst:.6f}"

    # ---- hardware packs

    def check_pack(self) -> str:
        """Download, probe, activate, restart. `refused`: the probe must fail cleanly and keep the CPU working."""
        assert self.server
        pack, expect = self.args.pack, self.args.expect_pack
        res = self.api.call("POST", "/api/runtimes/download", {"pack_id": pack})
        task_id = res["task"]["task_id"]
        last: dict[str, Any] = {}
        req = urllib.request.Request(f"{self.api.base}/api/runtimes/stream/{task_id}")
        with self.api.opener.open(req, timeout=1800) as resp:
            for line in resp:
                if line.startswith(b"data: "):
                    last = json.loads(line[6:])
        runtime_dir = Path(self.server.extra_env.get("FOCAL_RUNTIME_DIR") or self.server.data_dir / "runtime")
        self.r.metrics["pack"] = {k: last.get(k) for k in ("status", "error", "downloaded_mb", "total_mb")}
        if expect == "refused":
            assert last["status"] == "error" and last["error"], f"expected a clean refusal, got {last}"
            assert not (runtime_dir / pack).exists(), "refused pack left on disk"
            assert not (runtime_dir / "active.json").exists(), "refused pack was activated"
            return f"clean refusal: {last['error'][:300]}"
        assert last["status"] == "completed", f"pack failed: {last}"
        self.server.stop()
        self.api = self.server.start()
        rt = self.api.call("GET", "/api/runtimes")
        assert rt["active_pack_id"] == pack, f"pack not loaded after restart: {rt.get('fallback_reason')}"
        return f"{last['downloaded_mb']:.0f} MB, active after restart"

    def check_pack_removal(self) -> str:
        assert self.server
        self.api.call("DELETE", f"/api/runtimes/{self.args.pack}")
        self.server.stop()
        self.api = self.server.start()
        rt = self.api.call("GET", "/api/runtimes")
        assert rt["active_pack_id"] is None, rt["active_pack_id"]
        runtime_dir = Path(self.server.extra_env.get("FOCAL_RUNTIME_DIR") or self.server.data_dir / "runtime")
        assert not (runtime_dir / self.args.pack).exists(), "pack files left on disk"
        return "back to the built-in runtime, files removed"

    # ---- orchestration

    def run(self) -> None:
        a, r = self.args, self.r
        if a.server:
            cmd = shlex.split(a.server, posix=sys.platform != "win32")
            data_dir = self.work / "Données Focal été"
            self.server = Server(cmd, data_dir, Path(a.models_dir).resolve() if a.models_dir else None)
            if not r.run("server starts", lambda: f"ready in {(self._start(), self.server.boot_seconds)[1]:.1f}s"):
                return
        elif a.app_data_dir:
            if not r.run("installed app starts its server", self.check_find_app):
                return
        ok = r.run("interface and status", self.check_boot)
        if a.pack:
            ok = r.run(f"hardware pack {a.pack} ({a.expect_pack})", self.check_pack) and ok
        ok = r.run("AI models", self.check_models) and ok
        ok = r.run("reference photos", self.check_reference) and ok
        if not ok:
            return
        r.run("group photo as reference", self.check_group_reference)
        if r.run("full search on a difficult folder", self.check_main):
            r.run("export and metadata", self.check_export)
            r.run("tags in the exported photos", self.check_tags)
        if self.event_id and hasattr(self, "results"):
            r.run("ZIP of the results", self.check_zip_download)
            r.run("previews", self.check_previews)
            r.run("unknown people", self.check_clusters)
            r.run("second search from cache", self.check_rematch)
            r.run("detailed face search", self.check_face_detail)
            if a.compare_embeddings:
                r.run("same embeddings as the reference", self.check_compare)
            if a.save_embeddings:
                np.savez(a.save_embeddings, **self.embeddings())
            if not a.quick:
                r.run("other folder with the same file names", self.check_source_change)
                r.run("ZIP archive as source", self.check_zip_source)
                r.run("web gallery with failures", self.check_web_gallery)
                r.run("gallery offline", self.check_unreachable)
                r.run("cancel then resume", self.check_cancel)
        if a.pets:
            r.run("pets", self.check_pets)
        if self.server:
            if hasattr(self, "results"):
                r.run("crash and restart", self.check_restart)
            if a.pack and a.expect_pack == "ok":
                r.run("pack removal", self.check_pack_removal)
        if a.app_data_dir:
            r.run("server killed while the app is open", self.check_app_recovers)
        if self.server or a.app_data_dir:
            r.run("server log", self.check_no_crash_in_log)

    def _start(self) -> None:
        assert self.server
        self.api = self.server.start()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="", help="Command starting Focal (run_server.py or the compiled focal-server)")
    p.add_argument("--base-url", default="", help="Test an already running app instead")
    p.add_argument("--app-data-dir", default="", help="Test an installed desktop app: its data folder (port read from server.log)")
    p.add_argument("--models-dir", default="", help="Folder with already downloaded models (otherwise Focal downloads them)")
    p.add_argument("--group-photo", default="", help="Path to insightface's sample t1.jpg")
    p.add_argument("--work-dir", default="", help="Keep the generated files here")
    p.add_argument("--expect-provider", default="", help="e.g. CPUExecutionProvider")
    p.add_argument("--pack", default="", help="Hardware runtime pack to install through the API")
    p.add_argument("--expect-pack", choices=("ok", "refused"), default="ok")
    p.add_argument("--pets", action="store_true", help="Also check pets (downloads the pet models)")
    p.add_argument("--quick", action="store_true", help="Skip ZIP/web/cancel scenarios")
    p.add_argument("--cancel-photos", type=int, default=40)
    p.add_argument("--job-timeout", type=float, default=900)
    p.add_argument("--save-embeddings", default="")
    p.add_argument("--compare-embeddings", default="")
    p.add_argument("--min-cosine", type=float, default=0.999)
    p.add_argument("--report", default="", help="Write a JSON report here, and the server log next to it")
    args = p.parse_args()
    if not (args.server or args.base_url or args.app_data_dir):
        p.error("--server, --base-url or --app-data-dir is required")

    report = Report()
    work = Path(args.work_dir).resolve() if args.work_dir else Path(tempfile.mkdtemp(prefix="focal e2e é ")).resolve()
    work.mkdir(parents=True, exist_ok=True)
    suite = Suite(args, work, report)
    try:
        suite.run()
    finally:
        if suite.server:
            log = suite.server.log_text()
        else:
            path = Path(args.app_data_dir) / "server.log" if args.app_data_dir else None
            log = path.read_text(encoding="utf-8", errors="replace") if path and path.is_file() else ""
        if suite.server:
            suite.server.stop()
        if not args.work_dir:
            shutil.rmtree(win_long(work), ignore_errors=True)
    if report.failures:
        print("\n--- end of server.log ---\n" + "\n".join(log.splitlines()[-40:]))
    if args.report:
        Path(args.report).with_suffix(".server.log").write_text(log, encoding="utf-8")
        Path(args.report).write_text(json.dumps({"rows": report.rows, "metrics": report.metrics}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n{len(report.rows) - len(report.failures)}/{len(report.rows)} checks passed - {json.dumps(report.metrics, ensure_ascii=False)}")
    for row in report.failures:
        print(f"  FAILED: {row['name']}")
    return 1 if report.failures or not report.rows else 0


if __name__ == "__main__":
    raise SystemExit(main())
