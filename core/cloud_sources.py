"""Public cloud drive & shared album resolvers for Focal (no API keys / OAuth required)."""
from __future__ import annotations

import base64
import hashlib
import json
import re
import threading
import zipfile
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, quote, urlencode, urlparse, urlunparse

import requests
from bs4 import BeautifulSoup

from core.config import IMAGE_EXTS

CLOUD_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

DROPBOX_ZIP_SCHEME_PREFIX = "focal-dropbox-zip::"

_GDRIVE_FOLDER_RE = re.compile(r"/drive/(?:u/\d+/)?folders/([A-Za-z0-9_-]{10,})")
_GDRIVE_FILE_RE = re.compile(r"/file/d/([A-Za-z0-9_-]{10,})")
_GDRIVE_EMBED_ENTRY_RE = re.compile(r'id="entry-([A-Za-z0-9_-]{10,})"')
_ICLOUD_TOKEN_RE = re.compile(r"sharedalbum/#([A-Za-z0-9]+)", re.I)
# Albums shared since iOS 27, and "Copy iCloud Link" shares
_ICLOUD_ALBUM_RE = re.compile(
    r"(?:photos\.icloud\.com/shared/album/|share\.icloud\.com/photos/|icloud\.com/photos/#/?)([A-Za-z0-9_-]{16,})", re.I
)
_ICLOUD_PHOTOS_API = "/database/1/com.apple.photos.cloud/production"
# Google answers short links with an empty page when the client claims to be a full Chrome
_GPHOTOS_USER_AGENT = "Mozilla/5.0 (compatible; Focal)"
_GPHOTOS_DATA_RE = re.compile(r"key: 'ds:1'.*?data:(.*?), sideChannel", re.S)
_MAX_CLOUD_PAGES = 200
_GPHOTOS_IMG_RE = re.compile(
    r'"(https://lh3\.googleusercontent\.com/(?:pw/|p/)?[A-Za-z0-9_-]{30,})"(?:,\s*(\d+),\s*(\d+))?'
)

_IMAGE_MIME_PREFIX = "image/"


def detect_cloud_provider(url: str) -> str | None:
    """Identify supported cloud drive / shared album URLs, or return None for normal websites."""
    if not url or not isinstance(url, str):
        return None
    s = url.strip()
    try:
        parsed = urlparse(s)
    except ValueError:
        return None
    host = (parsed.hostname or "").lower()
    path = parsed.path or ""

    if host in ("drive.google.com", "www.drive.google.com"):
        if _GDRIVE_FOLDER_RE.search(path) or _GDRIVE_FILE_RE.search(path) or "id=" in (parsed.query or ""):
            return "google_drive"
    if host in ("www.icloud.com", "icloud.com") and "sharedalbum" in path.lower():
        return "icloud_shared"
    if _ICLOUD_ALBUM_RE.search(s) and host in ("photos.icloud.com", "share.icloud.com", "www.icloud.com", "icloud.com"):
        return "icloud_photos"
    if host in ("1drv.ms", "onedrive.live.com", "www.onedrive.live.com") or host.endswith(".sharepoint.com"):
        return "onedrive"
    if host in ("www.dropbox.com", "dropbox.com") and any(
        seg in path for seg in ("/scl/fo/", "/sh/", "/scl/fi/", "/s/")
    ):
        return "dropbox"
    if host in ("photos.app.goo.gl", "photos.google.com"):
        return "google_photos"
    return None


def _attach_name_hint(url: str, filename: str | None) -> str:
    if not filename:
        return url
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", filename.strip()).strip("._")
    if not safe:
        return url
    base = url.split("#", 1)[0]
    return f"{base}#focal_name={quote(safe)}"


def _base_cloud_probe(
    final_url: str,
    *,
    provider: str,
    photo_count: int = 0,
    subgalleries: list[dict[str, Any]] | None = None,
    access_reason: str | None = None,
    status_code: int = 200,
    warning: str | None = None,
    suggested_title: str | None = None,
) -> dict[str, Any]:
    return {
        "final_url": final_url,
        "status_code": status_code,
        "photo_count": photo_count,
        "quality_choices": [{"id": "best", "label": "Full Resolution", "count": photo_count}] if photo_count else [],
        "subgalleries": subgalleries or [],
        "subgallery_warning": warning,
        "has_password_form": False,
        "needs_access_code": False,
        "access_reason": access_reason,
        "antibot_detected": False,
        "antibot_provider": None,
        "password_failed": False,
        "cloud_provider": provider,
        "suggested_title": suggested_title,
    }


def _extract_gdrive_folder_id(url: str) -> str | None:
    m = _GDRIVE_FOLDER_RE.search(url)
    if m:
        return m.group(1)
    qs = parse_qs(urlparse(url).query)
    if "id" in qs and qs["id"]:
        return qs["id"][0]
    return None


def _parse_gdrive_embedded_html(html: str) -> tuple[list[tuple[str, str]], list[dict[str, Any]]]:
    """Parse Google Drive embeddedfolderview HTML into (image_files, subfolders)."""
    soup = BeautifulSoup(html, "html.parser")
    images: list[tuple[str, str]] = []
    subfolders: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for entry in soup.select(".flip-entry"):
        raw_id = str(entry.get("id") or "")
        file_id = raw_id.replace("entry-", "").strip()
        if not file_id or file_id in seen_ids:
            continue
        link = entry.select_one("a[href]")
        href = str(link.get("href") or "") if link else ""
        title_el = entry.select_one(".flip-entry-title")
        title = (title_el.get_text(" ", strip=True) if title_el else "").strip()

        if "/folders/" in href:
            seen_ids.add(file_id)
            sub_url = f"https://drive.google.com/drive/folders/{file_id}"
            subfolders.append({"title": title or file_id, "url": sub_url, "count": 0})
            continue

        ext = Path(title.lower()).suffix
        if ext in IMAGE_EXTS:
            seen_ids.add(file_id)
            images.append((file_id, title))

    return images, subfolders


def _resolve_google_drive(
    url: str,
    session: requests.Session,
    *,
    timeout: int = 15,
    subgalleries: list[str] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    file_match = _GDRIVE_FILE_RE.search(url)
    if file_match and not _GDRIVE_FOLDER_RE.search(url):
        fid = file_match.group(1)
        dl = _attach_name_hint(
            f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t",
            f"gdrive_{fid}.jpg",
        )
        return [dl], _base_cloud_probe(url, provider="google_drive", photo_count=1)

    folder_id = _extract_gdrive_folder_id(url)
    if not folder_id:
        return [], _base_cloud_probe(url, provider="google_drive", access_reason="no_photos")

    target_folder_ids: list[str] = []
    if subgalleries:
        for s_url in subgalleries:
            sid = _extract_gdrive_folder_id(s_url)
            if sid and sid not in target_folder_ids:
                target_folder_ids.append(sid)
    if not target_folder_ids:
        target_folder_ids = [folder_id]

    all_urls: list[str] = []
    all_subfolders: list[dict[str, Any]] = []
    seen_file_ids: set[str] = set()
    suggested_title: str | None = None

    for fid in target_folder_ids:  # grows while nested folders are found
        embed_url = f"https://drive.google.com/embeddedfolderview?id={fid}#list"
        resp = session.get(embed_url, timeout=timeout, allow_redirects=True)
        if resp.status_code in (401, 403) or "accounts.google.com" in (resp.url or "").lower():
            return [], _base_cloud_probe(
                url,
                provider="google_drive",
                status_code=resp.status_code,
                access_reason="cloud_auth_required",
            )
        if resp.status_code >= 400:
            return [], _base_cloud_probe(url, provider="google_drive", status_code=resp.status_code, access_reason="no_photos")

        if fid == folder_id and not suggested_title:
            soup_t = BeautifulSoup(resp.text, "html.parser")
            if soup_t.title:
                t_raw = soup_t.title.get_text(" ", strip=True)
                t_clean = re.sub(r"\s*[-–—]\s*Google\s+Drive\s*$", "", t_raw, flags=re.I).strip()
                if t_clean and t_clean.lower() != "google drive":
                    suggested_title = t_clean[:80]

        imgs, subs = _parse_gdrive_embedded_html(resp.text)
        for img_id, title in imgs:
            if img_id in seen_file_ids:
                continue
            seen_file_ids.add(img_id)
            all_urls.append(
                _attach_name_hint(
                    f"https://drive.usercontent.google.com/download?id={img_id}&export=download&confirm=t",
                    title,
                )
            )
        if fid == folder_id:
            all_subfolders = subs
        elif subgalleries:
            # A chosen folder is scanned with everything it contains
            for sub in subs:
                sid = _extract_gdrive_folder_id(sub["url"])
                if sid and sid not in target_folder_ids and len(target_folder_ids) < _MAX_CLOUD_PAGES:
                    target_folder_ids.append(sid)

    # If root folder only contains subfolders and caller did not pass explicit subgalleries, include them during scrape
    reason = None if (all_urls or all_subfolders) else "no_photos"
    probe = _base_cloud_probe(
        url,
        provider="google_drive",
        photo_count=len(all_urls),
        subgalleries=all_subfolders,
        access_reason=reason,
        suggested_title=suggested_title,
    )
    return all_urls, probe


def _icloud_base_host(token: str) -> str:
    """Compute Apple iCloud sharedstreams partition host from the album token."""
    alphabet = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    first = token[0] if token else "A"
    idx = alphabet.find(first)
    partition = idx if idx >= 0 else 1
    if first == "A":
        partition = 1
    elif len(token) >= 2 and token[0] == "B":
        partition = (alphabet.find(token[1]) % 40) + 1
    else:
        partition = (partition % 40) + 1
    return f"p{partition:02d}-sharedstreams.icloud.com"


def _resolve_icloud_shared(url: str, session: requests.Session, *, timeout: int = 15) -> tuple[list[str], dict[str, Any]]:
    m = _ICLOUD_TOKEN_RE.search(url)
    if not m:
        return [], _base_cloud_probe(url, provider="icloud_shared", access_reason="no_photos")
    token = m.group(1)
    host = _icloud_base_host(token)

    stream_url = f"https://{host}/{token}/sharedstreams/webstream"
    resp = session.post(stream_url, json={"streamCtag": None}, timeout=timeout)
    if resp.status_code == 330:
        redirect_host = resp.headers.get("X-Apple-MMe-Host") or ""
        if redirect_host:
            host = redirect_host.strip()
            stream_url = f"https://{host}/{token}/sharedstreams/webstream"
            resp = session.post(stream_url, json={"streamCtag": None}, timeout=timeout)

    if resp.status_code in (401, 403):
        return [], _base_cloud_probe(url, provider="icloud_shared", status_code=resp.status_code, access_reason="cloud_auth_required")
    if resp.status_code >= 400:
        return [], _base_cloud_probe(url, provider="icloud_shared", status_code=resp.status_code, access_reason="no_photos")

    data = resp.json()
    stream_name = str(data.get("streamName") or "").strip()[:80] or None
    photos = data.get("photos") or []
    guids: list[str] = []
    best_checksum_by_guid: dict[str, str] = {}
    for ph in photos:
        if ph.get("mediaAssetType") == "video":
            continue
        guid = ph.get("photoGuid")
        derivs = ph.get("derivatives") or {}
        if not guid or not isinstance(derivs, dict):
            continue
        best_item = None
        best_area = -1
        for d in derivs.values():
            if not isinstance(d, dict) or not d.get("checksum"):
                continue
            area = int(d.get("width") or 0) * int(d.get("height") or 0)
            if area > best_area:
                best_area = area
                best_item = d
        if best_item:
            guids.append(guid)
            best_checksum_by_guid[guid] = str(best_item["checksum"])

    if not guids:
        return [], _base_cloud_probe(url, provider="icloud_shared", access_reason="no_photos")

    assets_url = f"https://{host}/{token}/sharedstreams/webasseturls"
    a_resp = session.post(assets_url, json={"photoGuids": guids}, timeout=timeout)
    if a_resp.status_code >= 400:
        return [], _base_cloud_probe(url, provider="icloud_shared", status_code=a_resp.status_code, access_reason="no_photos")
    a_data = a_resp.json()
    items = a_data.get("items") or {}

    urls: list[str] = []
    for idx, guid in enumerate(guids, 1):
        cs = best_checksum_by_guid.get(guid)
        info = items.get(cs) if cs else None
        if not isinstance(info, dict):
            continue
        loc = info.get("url_location")
        path = info.get("url_path")
        if loc and path:
            scheme = "https"
            full_url = f"{scheme}://{loc}{path}"
            urls.append(_attach_name_hint(full_url, f"icloud_{idx:04d}_{guid[:8]}.jpg"))

    probe = _base_cloud_probe(
        url,
        provider="icloud_shared",
        photo_count=len(urls),
        access_reason=None if urls else "no_photos",
        suggested_title=stream_name,
    )
    return urls, probe


def _resolve_icloud_photos(url: str, session: requests.Session, *, timeout: int = 15) -> tuple[list[str], dict[str, Any]]:
    """Public album of iCloud Photos: original files (HEIC/JPEG) with their date and GPS."""

    def failed(reason: str, status: int = 200) -> tuple[list[str], dict[str, Any]]:
        return [], _base_cloud_probe(url, provider="icloud_photos", status_code=status, access_reason=reason)

    match = _ICLOUD_ALBUM_RE.search(url)
    if not match:
        return failed("no_photos")
    resp = session.post(
        f"https://ckdatabasews.icloud.com{_ICLOUD_PHOTOS_API}/public/records/resolve",
        json={"shortGUIDs": [{"value": match.group(1)}]},
        timeout=timeout,
    )
    if resp.status_code >= 400:
        return failed("no_photos", resp.status_code)
    share = (resp.json().get("results") or [{}])[0]
    if share.get("serverErrorCode"):
        return failed("no_photos", 404)
    access = share.get("anonymousPublicAccess") or {}
    if not access.get("token") or not access.get("databasePartition") or not share.get("zoneID"):
        return failed("cloud_auth_required", 403)

    records: list[dict[str, Any]] = []
    sync_token: str | None = None
    for _ in range(_MAX_CLOUD_PAGES):
        zone: dict[str, Any] = {"zoneID": share["zoneID"], "resultsLimit": 200}
        if sync_token:
            zone["syncToken"] = sync_token
        page = session.post(
            f"{access['databasePartition'].rstrip('/')}{_ICLOUD_PHOTOS_API}/shared/changes/zone",
            params={"publicAccessAuthToken": access["token"], "remapEnums": "true"},
            json={"zones": [zone]},
            timeout=timeout,
        )
        page.raise_for_status()
        result = (page.json().get("zones") or [{}])[0]
        records += result.get("records") or []
        next_token = result.get("syncToken")
        if not result.get("moreComing") or not next_token or next_token == sync_token:
            break
        sync_token = next_token

    def value(record: dict[str, Any], field: str) -> Any:
        return ((record.get("fields") or {}).get(field) or {}).get("value")

    masters = {r.get("recordName"): r for r in records if r.get("recordType") == "CPLMaster" and not r.get("deleted")}
    photos: list[tuple[int, str]] = []
    for asset in records:
        if asset.get("recordType") != "CPLAsset" or asset.get("deleted") or value(asset, "isDeleted"):
            continue
        master = masters.get((value(asset, "masterRef") or {}).get("recordName"))
        if master is None or value(master, "dataClassType") == 2:  # 2 = video
            continue
        try:
            name = base64.b64decode(value(master, "filenameEnc") or "").decode("utf-8")
        except ValueError:
            name = ""
        stem = Path(name).stem or f"icloud_{len(photos) + 1:04d}"
        # The original first; Apple's JPEG when the original is a format Focal does not download (RAW, TIFF)
        for record, field in ((master, "resOriginal"), (asset, "resJPEGFull"), (master, "resJPEGFull"), (master, "resJPEGMed")):
            ext = {"public.jpeg": ".jpg", "public.heic": ".heic", "public.heif": ".heif", "public.png": ".png",
                   "org.webmproject.webp": ".webp", "public.avif": ".avif"}.get(value(record, f"{field}FileType") or "")
            download = (value(record, f"{field}Res") or {}).get("downloadURL")
            if ext and download:
                filename = f"{stem}{ext}"
                link = download.replace("${f}", quote(filename))
                photos.append((int(value(asset, "assetDate") or 0), _attach_name_hint(link, filename)))
                break
    photos.sort(key=lambda item: item[0])
    urls = [link for _, link in photos]
    title = value(share.get("share") or {}, "cloudkit.title")
    return urls, _base_cloud_probe(
        url,
        provider="icloud_photos",
        photo_count=len(urls),
        access_reason=None if urls else "no_photos",
        suggested_title=str(title).strip()[:80] or None if title else None,
    )


def _onedrive_share_token(url: str) -> str:
    b64 = base64.urlsafe_b64encode(url.encode("utf-8")).decode("ascii").rstrip("=")
    return f"u!{b64}"


def _resolve_onedrive(
    url: str,
    session: requests.Session,
    *,
    timeout: int = 15,
    subgalleries: list[str] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    host = (urlparse(url).hostname or "").lower()
    if host.endswith(".sharepoint.com"):
        return [], _base_cloud_probe(url, provider="onedrive", status_code=403, access_reason="cloud_auth_required")

    token = _onedrive_share_token(url)
    api_url = f"https://api.onedrive.com/v1.0/shares/{token}/root/children?top=1000"
    resp = session.get(api_url, timeout=timeout)
    if resp.status_code in (401, 403):
        # Microsoft now refuses this API without an account, even for public links
        return [], _base_cloud_probe(url, provider="onedrive", status_code=resp.status_code, access_reason="onedrive_blocked")
    if resp.status_code >= 400:
        return [], _base_cloud_probe(url, provider="onedrive", status_code=resp.status_code, access_reason="no_photos")

    payload = resp.json()
    entries = payload.get("value") or []
    urls: list[str] = []
    subfolders: list[dict[str, Any]] = []

    for item in entries:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if "folder" in item:
            web_url = str(item.get("webUrl") or "").strip()
            if web_url:
                child_count = int((item.get("folder") or {}).get("childCount") or 0)
                subfolders.append({"title": name or "Folder", "url": web_url, "count": child_count})
            continue
        dl_url = item.get("@microsoft.graph.downloadUrl") or item.get("@content.downloadUrl")
        mime = str((item.get("file") or {}).get("mimeType") or "").lower()
        ext = Path(name.lower()).suffix
        if dl_url and (mime.startswith(_IMAGE_MIME_PREFIX) or ext in IMAGE_EXTS):
            urls.append(_attach_name_hint(str(dl_url), name))

    probe = _base_cloud_probe(
        url,
        provider="onedrive",
        photo_count=len(urls),
        subgalleries=subfolders,
        access_reason=None if (urls or subfolders) else "no_photos",
    )
    return urls, probe


def _dropbox_download_url(url: str) -> str:
    parsed = urlparse(url)
    qs = parse_qs(parsed.query, keep_blank_values=True)
    qs["dl"] = ["1"]
    flat = {k: v[0] if len(v) == 1 else v for k, v in qs.items()}
    new_query = urlencode(flat, doseq=True)
    return urlunparse((parsed.scheme, parsed.netloc, parsed.path, parsed.params, new_query, ""))


def _resolve_dropbox(url: str, session: requests.Session, *, timeout: int = 15) -> tuple[list[str], dict[str, Any]]:
    dl_url = _dropbox_download_url(url)
    resp = session.head(dl_url, timeout=timeout, allow_redirects=True)
    if resp.status_code in (401, 403):
        return [], _base_cloud_probe(url, provider="dropbox", status_code=resp.status_code, access_reason="cloud_auth_required")
    if resp.status_code >= 400:
        return [], _base_cloud_probe(url, provider="dropbox", status_code=resp.status_code, access_reason="no_photos")

    ctype = (resp.headers.get("Content-Type") or "").lower()
    if ctype.startswith(_IMAGE_MIME_PREFIX):
        return [dl_url], _base_cloud_probe(url, provider="dropbox", photo_count=1)
    # Public Dropbox shared folder serves a ZIP archive on ?dl=1
    return [f"{DROPBOX_ZIP_SCHEME_PREFIX}{dl_url}"], _base_cloud_probe(
        url,
        provider="dropbox",
        photo_count=1,
        warning="Dropbox shared folder detected — photos will be extracted from the shared ZIP archive during scan.",
    )


def _google_photos_next_pages(html: str, page_url: str, session: requests.Session, *, timeout: int) -> list[str]:
    match = _GPHOTOS_DATA_RE.search(html)
    parsed = urlparse(page_url)
    album_id = parsed.path.rstrip("/").rsplit("/", 1)[-1]
    key = (parse_qs(parsed.query).get("key") or [None])[0]
    if not match or not key:
        return []
    try:
        token = json.loads(match.group(1))[2]
    except (ValueError, IndexError, TypeError):
        return []
    urls: list[str] = []
    seen_tokens: set[str] = set()
    while token and token not in seen_tokens and len(seen_tokens) < _MAX_CLOUD_PAGES:
        seen_tokens.add(token)
        call = json.dumps([[["snAcKc", json.dumps([album_id, token, None, key]), None, "generic"]]])
        resp = session.post(
            "https://photos.google.com/_/PhotosUi/data/batchexecute",
            params={"rpcids": "snAcKc"},
            data={"f.req": call},
            headers={"User-Agent": _GPHOTOS_USER_AGENT},
            timeout=timeout,
        )
        # Stopping here would present part of the album as the whole album
        resp.raise_for_status()
        line = next((ln for ln in resp.text.splitlines() if '"snAcKc"' in ln), None)
        if line is None:
            raise requests.RequestException("Google Photos: unexpected answer while listing the album")
        data = json.loads(json.loads(line)[0][2])
        urls += [item[1][0] for item in data[1] or []]
        token = data[2] if len(data) > 2 else None
    return urls


def _resolve_google_photos(url: str, session: requests.Session, *, timeout: int = 15) -> tuple[list[str], dict[str, Any]]:
    resp = session.get(url, timeout=timeout, allow_redirects=True, headers={"User-Agent": _GPHOTOS_USER_AGENT})
    if resp.status_code in (401, 403) or "accounts.google.com" in (resp.url or "").lower():
        return [], _base_cloud_probe(url, provider="google_photos", status_code=resp.status_code, access_reason="cloud_auth_required")
    if resp.status_code >= 400:
        return [], _base_cloud_probe(url, provider="google_photos", status_code=resp.status_code, access_reason="no_photos")

    seen: set[str] = set()
    urls: list[str] = []
    for m in _GPHOTOS_IMG_RE.finditer(resp.text):
        base_url = m.group(1)
        if base_url in seen:
            continue
        # Skip tiny profile avatars (usually <= 128px)
        w = int(m.group(2) or 0)
        h = int(m.group(3) or 0)
        if w and h and max(w, h) < 200:
            continue
        seen.add(base_url)
        short = hashlib.sha1(base_url.encode("utf-8")).hexdigest()[:8]
        urls.append(_attach_name_hint(f"{base_url}=d", f"gphotos_{len(urls) + 1:04d}_{short}.jpg"))

    # The page only holds the first 300 photos: ask for the rest the way it does when scrolling
    for base_url in _google_photos_next_pages(resp.text, resp.url or url, session, timeout=timeout):
        if base_url not in seen:
            seen.add(base_url)
            short = hashlib.sha1(base_url.encode("utf-8")).hexdigest()[:8]
            urls.append(_attach_name_hint(f"{base_url}=d", f"gphotos_{len(urls) + 1:04d}_{short}.jpg"))

    probe = _base_cloud_probe(
        resp.url or url,
        provider="google_photos",
        photo_count=len(urls),
        access_reason=None if urls else "no_photos",
    )
    return urls, probe


def resolve_cloud_source(
    url: str,
    *,
    session: requests.Session | None = None,
    timeout: int = 15,
    subgalleries: list[str] | None = None,
) -> tuple[list[str], dict[str, Any]] | None:
    """Resolve a public cloud drive / shared album URL, or return None if not a cloud URL."""
    provider = detect_cloud_provider(url)
    if not provider:
        return None

    own_session = session is None
    sess = session or requests.Session()
    sess.headers.setdefault("User-Agent", CLOUD_USER_AGENT)
    try:
        if provider == "google_drive":
            return _resolve_google_drive(url, sess, timeout=timeout, subgalleries=subgalleries)
        if provider == "icloud_shared":
            return _resolve_icloud_shared(url, sess, timeout=timeout)
        if provider == "icloud_photos":
            return _resolve_icloud_photos(url, sess, timeout=timeout)
        if provider == "onedrive":
            return _resolve_onedrive(url, sess, timeout=timeout, subgalleries=subgalleries)
        if provider == "dropbox":
            return _resolve_dropbox(url, sess, timeout=timeout)
        if provider == "google_photos":
            return _resolve_google_photos(url, sess, timeout=timeout)
        return None
    finally:
        if own_session:
            sess.close()


def download_dropbox_zip_images(
    zip_url: str,
    dest_dir: Path,
    *,
    session: requests.Session | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> list[Path]:
    """Download a public Dropbox shared folder ZIP and extract valid images into dest_dir."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    tmp_zip = dest_dir / "_dropbox_shared.zip.tmp"
    own_session = session is None
    sess = session or requests.Session()
    sess.headers.setdefault("User-Agent", CLOUD_USER_AGENT)

    extracted: list[Path] = []
    try:
        with sess.get(zip_url, stream=True, timeout=(20, 120), allow_redirects=True) as resp:
            resp.raise_for_status()
            with tmp_zip.open("wb") as f:
                for chunk in resp.iter_content(chunk_size=131072):
                    if cancel_event and cancel_event.is_set():
                        return []
                    if chunk:
                        f.write(chunk)

        with zipfile.ZipFile(tmp_zip, "r") as zf:
            members = [
                m
                for m in zf.infolist()
                if not m.is_dir()
                and Path(m.filename).suffix.lower() in IMAGE_EXTS
                and not any(part.startswith(".") or part == "__MACOSX" for part in Path(m.filename).parts)
            ]
            total = len(members)
            used: set[str] = set()
            for idx, member in enumerate(members, 1):
                if cancel_event and cancel_event.is_set():
                    break
                base = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(member.filename).name).strip("._") or f"dropbox_{idx}.jpg"
                if base in used:
                    stem, suf = Path(base).stem, Path(base).suffix
                    base = f"{stem}_{idx}{suf}"
                used.add(base)
                out_path = dest_dir / base
                with zf.open(member) as src, out_path.open("wb") as dst:
                    dst.write(src.read())
                extracted.append(out_path)
                if on_progress:
                    on_progress(idx, total, base)
    finally:
        tmp_zip.unlink(missing_ok=True)
        if own_session:
            sess.close()
    return extracted
