from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, quote, unquote, urlencode, urljoin, urlparse, urlunparse

import requests
from requests.adapters import HTTPAdapter
from bs4 import BeautifulSoup

from core.cloud_sources import (
    DROPBOX_ZIP_SCHEME_PREFIX,
    download_dropbox_zip_images,
    resolve_cloud_source,
)
from core.config import ALL_MEDIA_EXTS, IMAGE_EXTS

USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

EXCLUDE_PATTERNS = (
    "favicon",
    "cropped-",
    "logo",
    "emoji",
    "gravatar",
    "wp-includes",
    "avatar",
    "icon",
    "sprite",
    ".svg",
    "150x150",
    "32x32",
    "180x180",
    "192x192",
    "placeholder",
    "spinner",
    "loading.",
)

_CDN_IMAGE_QUERY_RE = re.compile(r"(?:^|[?&])(?:format|fm|ext)=(?:jpe?g|png|webp|avif)\b", re.I)
_DIM_TOKEN_RE = re.compile(r"-(\d{2,4})x(\d{2,4})(?=\.[a-z0-9]+$)", re.I)
_JSON_IMAGE_URL_RE = re.compile(
    r'"(?:original|orig|full|full_url|fullUrl|large|hd|url|src|image|highRes|downloadUrl)"\s*:\s*"(https?://[^"\\]+|/[^"\\]+\.(?:jpe?g|png|webp))"',
    re.I,
)
# "url 800w, url 2x": an address may itself contain commas (Wix, Format, Cloudinary), so only a comma that is
# followed by a space, or by another address, ends it
_SRCSET_ITEM_RE = re.compile(r"[\s,]*((?:(?!,(?:\s|$|https?://|//))\S)+)([^,]*)", re.I)
_CSS_BG_RE = re.compile(r"background-image\s*:\s*url\((['\"]?)([^)'\"]+)\1\)", re.I)

_TIER_BEST = "best"
_TIER_HIGH = "high"
_TIER_STANDARD = "standard"

_PASSWORD_TEXT_RE = re.compile(
    r"(mot\s*de\s*passe|code\s*d['’]?acc[èe]s|code\s*pin|passcode|access\s*code|enter\s*password|"
    r"gallery\s*password|protected\s*gallery|prot[ée]g[ée]e?\s*par\s*(?:un\s*)?(?:mot\s*de\s*passe|code))",
    re.I,
)


def _safe_urljoin(base_url: str, raw: str | None) -> str | None:
    """Safely join base_url + raw attribute without raising ValueError on malformed brackets/shortcodes."""
    if not raw:
        return None
    s = str(raw).strip()
    if not s or s.startswith(("#", "javascript:", "mailto:", "tel:", "data:")):
        return None
    if ("[" in s or "]" in s) and not re.match(r"^https?://\[[0-9a-fA-F:]+\](?::\d+)?(?:/|$)", s):
        return None
    try:
        full = urljoin(base_url, s)
        urlparse(full)
        return full
    except (ValueError, TypeError):
        return None


def _document_base_url(soup: BeautifulSoup, page_url: str) -> str:
    """Address that relative links start from: the page's <base href> when it has one, as in a browser."""
    base = soup.find("base", href=True)
    return (_safe_urljoin(page_url, base["href"]) if base else None) or page_url


def _safe_urlparse(url: str):
    try:
        return urlparse(url)
    except (ValueError, TypeError):
        return None


def _is_image_url(url: str, *, allow_cdn_hint: bool = False) -> bool:
    if not url or url.startswith("data:"):
        return False
    parsed = _safe_urlparse(url)
    if parsed is None or parsed.scheme not in ("http", "https"):
        return False
    ext = Path(parsed.path.lower()).suffix
    if ext in IMAGE_EXTS:
        return True
    if allow_cdn_hint:
        if _CDN_IMAGE_QUERY_RE.search(url):
            return True
        host = (parsed.hostname or "").lower()
        if any(cdn in host for cdn in ("googleusercontent.com", "cloudinary.com", "imgix.net", "pixieset.com", "smugmug.com", "px-web-images-v2.pixpa.com")):
            return True
    return False


def _is_excluded(url: str) -> bool:
    lower = url.lower()
    return any(pat in lower for pat in EXCLUDE_PATTERNS)


def _parse_srcset_candidates(srcset: str, base_url: str) -> list[tuple[int, str]]:
    items: list[tuple[int, str]] = []
    for raw, descriptor in _SRCSET_ITEM_RE.findall(srcset):
        candidate = _safe_urljoin(base_url, raw)
        if not candidate:
            continue
        width = 0
        m = re.match(r"\s*(\d+(?:\.\d+)?)(w|x)", descriptor.lower())
        if m:
            width = int(float(m.group(1)) * (1000 if m.group(2) == "x" else 1))
        if _is_image_url(candidate, allow_cdn_hint=True) and not _is_excluded(candidate):
            items.append((width, candidate))
    items.sort(key=lambda pair: pair[0])
    return items


def _pick_largest_from_srcset(srcset: str, base_url: str) -> str | None:
    items = _parse_srcset_candidates(srcset, base_url)
    return items[-1][1] if items else None


def _url_quality_rank(url: str, hint_rank: int | None = None) -> int:
    if hint_rank is not None:
        return hint_rank
    lower = url.lower()
    if any(tok in lower for tok in ("/original", "/orig/", "/full/", "/raw/", "size=original", "size=full", "-scaled.", "-orig.", "_orig.", "-full.", "_full.")):
        return 3000
    if any(tok in lower for tok in ("/hd/", "/large/", "/xl/", "size=large", "size=hd", "-hd.", "_hd.", "-large.", "_large.")):
        return 1800
    if any(tok in lower for tok in ("/medium/", "/web/", "/standard/", "size=medium", "size=web", "-web.", "_web.", "-medium.", "_medium.")):
        return 900
    if any(tok in lower for tok in ("/thumb", "/thumbs/", "/small/", "size=thumb", "size=small", "-thumb.", "_thumb.", "-small.", "_small.")):
        return 350
    m = _DIM_TOKEN_RE.search(urlparse(url).path)
    if m:
        return max(int(m.group(1)), int(m.group(2)))
    qs = parse_qs(urlparse(url).query)
    for k in ("w", "width", "maxw", "s"):
        if k in qs and qs[k] and qs[k][0].isdigit():
            return int(qs[k][0])
    return 1000


def _stem_key(url: str) -> str:
    parsed = urlparse(url)
    name = Path(parsed.path).name
    stem = _DIM_TOKEN_RE.sub("", name)
    stem = re.sub(r"-scaled(?=\.[a-z0-9]+$)", "", stem, flags=re.I)
    return f"{parsed.netloc}:{stem.lower()}"


def _pick_from_variants(variants: list[tuple[int, str]], quality: str) -> str:
    # Sort ascending by rank
    ordered = sorted(variants, key=lambda x: x[0])
    if quality == _TIER_STANDARD:
        mid = [u for r, u in ordered if 450 <= r <= 1250]
        if mid:
            return mid[-1]
        return ordered[0][1]
    if quality == _TIER_HIGH:
        high = [u for r, u in ordered if 1250 < r < 2200]
        if high:
            return high[-1]
        if len(ordered) >= 2:
            return ordered[-2][1] if ordered[-1][0] >= 2200 else ordered[-1][1]
    return ordered[-1][1]


def _classify_tier(rank: int) -> str:
    if rank >= 1900:
        return _TIER_BEST
    if rank >= 1150:
        return _TIER_HIGH
    return _TIER_STANDARD


_WIX_MEDIA_RE = re.compile(r"^https?://static\.wixstatic\.com/media/([^/?#]+)")
_WIX_GALLERY_ITEM_RE = re.compile(r'"isSecure":(true|false)(?:(?!"isSecure":).)*?"mediaUrl":"([^"/\\]+)"', re.S)
_SHOWIT_RE = re.compile(r"^(https?://static\.showit\.co)/(\d+)/(.+)$")
_PIXPA_ITEM_RE = re.compile(r'"originalpath":"(https:[^"]+)"(?:(?!"originalpath":).)*?"filename":"([^"]*)"', re.S)


def _complete_site_builder_gallery(html: str, urls: list[str]) -> list[str]:
    """
    Wix, Showit and Pixpa show few photos, or small ones, in the tags; the page's own data lists the rest.
    Also drops the same photo shown in several sizes.
    """
    if "pixpa.com" in html:
        listed = {
            raw.replace("\\/", "/"): name
            for raw, name in _PIXPA_ITEM_RE.findall(html.replace('\\"', '"'))
            if Path(name.lower()).suffix in IMAGE_EXTS
        }
        if listed:
            return [f"{url}#focal_name={quote(name)}" for url, name in listed.items()]

    if "static.wixstatic.com" in html:
        urls = urls + [
            f"https://static.wixstatic.com/media/{name}"
            for secure, name in _WIX_GALLERY_ITEM_RE.findall(html)
            if secure == "false" and Path(name.lower()).suffix in IMAGE_EXTS
        ]

    best: dict[str, tuple[int, str]] = {}
    for url in urls:
        key, width = url, 0
        if m := _WIX_MEDIA_RE.match(url):
            key = m.group(1)
        elif m := _SHOWIT_RE.match(url):
            key, width = m.group(3), int(m.group(2))
        if key not in best or width > best[key][0]:
            best[key] = (width, url)
    return [url for _, url in best.values()]


def _extract_variants_and_urls(
    html: str,
    page_url: str,
    quality: str = _TIER_BEST,
    *,
    soup: BeautifulSoup | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    if soup is None:
        soup = BeautifulSoup(html, "html.parser")
    page_url = _document_base_url(soup, page_url)
    seen: set[str] = set()
    urls: list[str] = []
    # Track per-photo variants when a site offers multiple resolutions
    photo_variants: dict[str, list[tuple[int, str]]] = {}

    def add_url(raw: str | None, *, allow_cdn_hint: bool = False) -> None:
        full = _safe_urljoin(page_url, raw)
        if full and _is_image_url(full, allow_cdn_hint=allow_cdn_hint) and not _is_excluded(full) and full not in seen:
            seen.add(full)
            urls.append(full)

    def record_variant(group_key: str, raw: str | None, rank: int, *, allow_cdn_hint: bool = False) -> None:
        full = _safe_urljoin(page_url, raw)
        if full and _is_image_url(full, allow_cdn_hint=allow_cdn_hint) and not _is_excluded(full):
            photo_variants.setdefault(group_key, []).append((rank, full))

    # Strategy 1: Envira Gallery & schema.org contentUrl links (always full-res)
    for a in soup.select("a.envira-gallery-link[href], a[itemprop='contentUrl'][href]"):
        href = a.get("href")
        add_url(href)
        if href:
            full = urljoin(page_url, href.strip())
            key = _stem_key(full)
            record_variant(key, href, _url_quality_rank(full, 2800))
            inner_img = a.find("img")
            if inner_img and inner_img.get("src"):
                record_variant(key, inner_img.get("src"), _url_quality_rank(urljoin(page_url, inner_img["src"].strip())))

    # Strategy 2: Popular gallery lightboxes & explicit download links
    if not urls:
        gallery_selectors = (
            "a[data-pswp-src], a[data-lg-src], a[data-fancybox][href], a[data-lightbox][href], "
            "a[data-src], a[data-full-src], a[data-full], a[data-orig-file], a[download][href], "
            "a.glightbox[href], a.fancybox[href], a.fg-thumb[href], a.modula-item-link[href], "
            "a.ngg-fancybox[href], .gallery a[href], .wp-block-gallery a[href], figure.wp-block-image a[href]"
        )
        for a in soup.select(gallery_selectors):
            raw_best = (
                a.get("data-orig-file")
                or a.get("data-full-src")
                or a.get("data-full")
                or a.get("data-pswp-src")
                or a.get("data-lg-src")
                or a.get("data-src")
                or a.get("href")
            )
            if not raw_best:
                continue
            full_best = urljoin(page_url, raw_best.strip())
            key = _stem_key(full_best)
            record_variant(key, raw_best, _url_quality_rank(full_best, 2600 if a.has_attr("download") else None))
            inner_img = a.find("img")
            if inner_img:
                if inner_img.get("srcset"):
                    for w, u in _parse_srcset_candidates(inner_img["srcset"], page_url):
                        record_variant(key, u, w or _url_quality_rank(u), allow_cdn_hint=True)
                if inner_img.get("src"):
                    record_variant(key, inner_img["src"], _url_quality_rank(urljoin(page_url, inner_img["src"].strip())), allow_cdn_hint=True)
            add_url(raw_best)

    # Strategy 2b: Any direct <a href> pointing to an image file
    if not urls:
        for a in soup.find_all("a", href=True):
            href = a["href"].strip()
            full = urljoin(page_url, href)
            if _is_image_url(full) and not _is_excluded(full):
                key = _stem_key(full)
                record_variant(key, href, _url_quality_rank(full))
                add_url(href)

    # Strategy 3: <picture><source> & <img> tags (preferring highest resolution attributes / largest srcset)
    if not urls:
        for idx, img in enumerate(soup.find_all("img")):
            group_key = f"img_{idx}"
            candidates: list[tuple[int, str]] = []
            for attr, fixed_rank in (
                ("data-orig-file", 3000),
                ("data-full-url", 2900),
                ("data-full-src", 2900),
                ("data-highres", 2600),
                ("data-large-file", 2000),
                ("data-lazy-src", None),
                ("data-src", None),
            ):
                val = img.get(attr)
                if val:
                    full = urljoin(page_url, val.strip())
                    if _is_image_url(full, allow_cdn_hint=True) and not _is_excluded(full):
                        candidates.append((_url_quality_rank(full, fixed_rank), full))

            # Check sibling <source srcset> inside <picture>
            parent = img.parent
            if parent and getattr(parent, "name", None) == "picture":
                for src_el in parent.find_all("source"):
                    ss = src_el.get("srcset") or src_el.get("data-srcset")
                    if ss:
                        for w, u in _parse_srcset_candidates(ss, page_url):
                            candidates.append((w or _url_quality_rank(u), u))

            for ss_attr in ("srcset", "data-srcset"):
                if img.get(ss_attr):
                    for w, u in _parse_srcset_candidates(img[ss_attr], page_url):
                        candidates.append((w or _url_quality_rank(u), u))

            if img.get("src"):
                full_src = urljoin(page_url, img["src"].strip())
                if _is_image_url(full_src, allow_cdn_hint=True) and not _is_excluded(full_src):
                    if not any(u == full_src for _, u in candidates):
                        candidates.append((_url_quality_rank(full_src), full_src))

            if candidates:
                # Deduplicate preserving highest rank per URL
                dedup: dict[str, int] = {}
                for r, u in candidates:
                    if u not in dedup or r > dedup[u]:
                        dedup[u] = r
                unique_variants = [(r, u) for u, r in dedup.items()]
                for r, u in unique_variants:
                    record_variant(group_key, u, r, allow_cdn_hint=True)
                chosen = _pick_from_variants(unique_variants, quality)
                add_url(chosen, allow_cdn_hint=True)

    # Strategy 4: Embedded JSON/JS photo payloads & CSS background-image fallback
    if not urls:
        for script in soup.find_all("script"):
            text = script.string or script.get_text() or ""
            if not text:
                continue
            for m in _JSON_IMAGE_URL_RE.finditer(text):
                raw_u = m.group(1).replace("\\/", "/")
                add_url(raw_u, allow_cdn_hint=True)

    if not urls:
        for el in soup.select("[style*='background-image']"):
            style = el.get("style") or ""
            for m in _CSS_BG_RE.finditer(style):
                add_url(m.group(2), allow_cdn_hint=True)

    # If a specific non-"best" quality tier was requested, remap from collected photo_variants
    if quality != _TIER_BEST and photo_variants:
        remapped: list[str] = []
        remapped_seen: set[str] = set()
        for group in photo_variants.values():
            dedup_v: dict[str, int] = {}
            for r, u in group:
                if u not in dedup_v or r > dedup_v[u]:
                    dedup_v[u] = r
            picked = _pick_from_variants([(r, u) for u, r in dedup_v.items()], quality)
            if picked not in remapped_seen:
                remapped_seen.add(picked)
                remapped.append(picked)
        if remapped:
            urls = remapped

    urls = _complete_site_builder_gallery(html, urls)

    # Detect whether this site genuinely offers multiple quality options
    tier_counts: dict[str, set[str]] = {_TIER_BEST: set(), _TIER_HIGH: set(), _TIER_STANDARD: set()}
    for group in photo_variants.values():
        distinct_urls = {u for _, u in group}
        if len(distinct_urls) < 2:
            continue
        tiers_here = {_classify_tier(r): u for r, u in sorted(group, key=lambda x: x[0])}
        if len(tiers_here) >= 2:
            for tier_id, u in tiers_here.items():
                tier_counts[tier_id].add(u)

    # Also detect explicit quality buttons/select options on the page (e.g. "Original / High / Web")
    quality_choices: list[dict[str, Any]] = []
    populated_tiers = [tid for tid in (_TIER_BEST, _TIER_HIGH, _TIER_STANDARD) if tier_counts[tid]]
    if len(populated_tiers) >= 2:
        tier_labels = {
            _TIER_BEST: "Original / Best available",
            _TIER_HIGH: "High (HD)",
            _TIER_STANDARD: "Standard / Web",
        }
        # Always include best first
        if _TIER_BEST not in populated_tiers:
            populated_tiers.insert(0, _TIER_BEST)
        for tid in populated_tiers:
            quality_choices.append({
                "id": tid,
                "label": tier_labels[tid],
                "count": len(tier_counts[tid]) or len(urls),
            })

    return urls, quality_choices


def extract_image_urls_from_html(html: str, page_url: str, quality: str = _TIER_BEST) -> list[str]:
    """Multi-strategy high-resolution image URL extractor."""
    urls, _ = _extract_variants_and_urls(html, page_url, quality=quality)
    return urls


def _find_password_form(soup: BeautifulSoup, page_url: str) -> dict[str, Any] | None:
    for form in soup.find_all("form"):
        pw_input = form.find("input", attrs={"type": re.compile(r"^password$", re.I)})
        code_input = pw_input
        if not code_input:
            for inp in form.find_all("input"):
                name_id = f"{inp.get('name', '')} {inp.get('id', '')} {inp.get('placeholder', '')}".lower()
                itype = (inp.get("type") or "text").lower()
                if itype in ("text", "tel", "number", "search") and any(
                    k in name_id for k in ("pass", "code", "pin", "access", "secret", "mdp")
                ):
                    code_input = inp
                    break
        if not code_input:
            continue
        field_name = code_input.get("name") or code_input.get("id") or "password"
        fields: dict[str, str] = {}
        for inp in form.find_all("input"):
            nm = inp.get("name")
            if not nm:
                continue
            itype = (inp.get("type") or "text").lower()
            if itype in ("hidden", "submit") or nm != field_name:
                fields[nm] = inp.get("value") or ""
        return {
            "action": urljoin(page_url, (form.get("action") or "").strip() or page_url),
            "method": (form.get("method") or "post").strip().lower(),
            "field_name": field_name,
            "fields": fields,
        }
    return None


_SUBGALLERY_IGNORE_RE = re.compile(
    r"(?:^|/)(?:login|logout|register|signin|signup|identification|profile|account|"
    r"contact|about|a-propos|mentions|privacy|terms|cgu|cgv|legal|cookie|cart|checkout|"
    r"feed|rss|search|comments|wp-admin|wp-login|picture\.php|slideshow|notification|favorites|"
    r"recent_pics|most_visited|best_rated|tags|calendar|random)(?:[/?#]|$)",
    re.I,
)
_PAGINATION_QUERY_RE = re.compile(r"(?:^|[?&/])(?:page|paged|start|offset)=?\d+\b", re.I)
_PHOTO_COUNT_RE = re.compile(r"(\d+)\s*(?:photos?|images?|elements?|[ée]l[ée]ments?|items?)|\b(?:nb|count)\s*[:=]\s*(\d+)|\((\d+)\)", re.I)


def _canonical_page_url(url: str) -> str:
    parsed = urlparse(url)
    path = parsed.path or "/"
    if len(path) > 1:
        path = path.rstrip("/")
    return urlunparse((parsed.scheme, parsed.netloc, path, "", parsed.query, ""))


def _is_inside_chrome(tag: Any) -> bool:
    for parent in tag.parents:
        pname = getattr(parent, "name", "")
        if pname in ("nav", "header", "footer", "aside"):
            return True
        pclasses = " ".join(parent.get("class") or []).lower()
        pid = (parent.get("id") or "").lower()
        combined = f"{pclasses} {pid}"
        if any(
            tok in combined
            for tok in (
                "navbar",
                "nav-menu",
                "main-menu",
                "site-header",
                "site-footer",
                "breadcrumb",
                "menubar",
                "social-links",
                "share-buttons",
                "pagination",
                "page-numbers",
                "post-navigation",
                "nav-links",
                "related-posts",
                "yarpp-related",
                "jp-relatedposts",
            )
        ):
            return True
    return False


def _clean_album_title(raw: str) -> str:
    txt = re.sub(r"\s+", " ", raw or "").strip()
    txt = re.sub(r"\(\s*\d+\s*(?:photos?|images?|elements?|[ée]l[ée]ments?)?\s*\)$", "", txt, flags=re.I).strip()
    txt = re.sub(r"\s*[-–·|]\s*\d+\s*(?:photos?|images?|elements?|[ée]l[ée]ments?)\s*$", "", txt, flags=re.I).strip()
    return txt[:90]


def extract_subgalleries(
    html: str,
    page_url: str,
    *,
    soup: BeautifulSoup | None = None,
) -> list[dict[str, Any]]:
    """
    Detect same-domain sub-galleries / sub-albums on an event page, filtering out
    classic pagination, navigation menus, headers/footers, auth/social/image links.
    """
    if soup is None:
        soup = BeautifulSoup(html, "html.parser")
    base_parsed = urlparse(page_url)
    base_host = (base_parsed.netloc or "").lower()
    base_canon = _canonical_page_url(page_url)
    base_path = (base_parsed.path or "/").rstrip("/") or "/"
    link_base = _document_base_url(soup, page_url)

    results: list[dict[str, Any]] = []
    seen_urls: set[str] = set()

    for a in soup.find_all("a", href=True):
        href = (a.get("href") or "").strip()
        if not href or href.startswith(("#", "javascript:", "mailto:", "tel:")):
            continue
        if a.has_attr("download") or any(rel in ("next", "prev", "nofollow") for rel in (a.get("rel") or [])):
            continue
        cls_str = " ".join(a.get("class") or []).lower()
        if any(tok in cls_str for tok in ("next", "prev", "page-numbers", "envira-gallery-link", "fancybox", "glightbox", "lightbox")):
            continue

        full = _safe_urljoin(link_base, href)
        if not full:
            continue
        parsed = _safe_urlparse(full)
        if parsed is None or parsed.scheme not in ("http", "https"):
            continue
        if (parsed.netloc or "").lower() != base_host:
            continue
        if _is_image_url(full) or _is_excluded(full):
            continue

        canon = _canonical_page_url(full)
        if canon == base_canon or canon in seen_urls:
            continue
        # Ignore site root link "/"
        if (parsed.path or "/") == "/" and not parsed.query:
            continue
        if _SUBGALLERY_IGNORE_RE.search(parsed.path + ("?" + parsed.query if parsed.query else "")):
            continue
        if _PAGINATION_QUERY_RE.search(parsed.path + ("?" + parsed.query if parsed.query else "")):
            continue
        # Skip single-photo viewer query parameters cleanly
        if "picture.php" in parsed.path.lower() or "action=download" in parsed.query.lower():
            continue
        if _is_inside_chrome(a):
            continue

        full_rel = parsed.path + ("?" + parsed.query if parsed.query else "")
        in_album_container = False
        for parent in a.parents:
            pcombined = f"{' '.join(parent.get('class') or [])} {parent.get('id') or ''}".lower()
            if any(
                k in pcombined
                for k in (
                    "thumbnailcategories",
                    "categories",
                    "album",
                    "subalbum",
                    "sub-gall",
                    "subgall",
                    "folders",
                    "collections",
                    "gallery-list",
                )
            ):
                in_album_container = True
                break

        has_album_url_hint = bool(
            re.search(r"(?:^|[/?&])(category|cat|album|albums|gallery|galerie|folder|collection|sub|set)s?(?:[/=?&]|$)", full_rel, re.I)
        )
        is_child_path = (
            base_path != "/"
            and parsed.path.rstrip("/").startswith(base_path + "/")
            and len(parsed.path.rstrip("/")) > len(base_path) + 1
        )
        has_thumb_img = bool(a.find("img"))

        if not (in_album_container or has_album_url_hint or (is_child_path and (has_thumb_img or len((a.get_text(" ", strip=True) or "")) >= 2))):
            continue

        # Look at nearby container/link text for title & optional photo count
        card_node = a
        if not a.get_text(strip=True):
            # Some themes put <a> around thumbnail and <h3>/<span> next to it
            parent = a.parent
            if parent and getattr(parent, "name", None) in ("div", "li", "figure", "article"):
                card_node = parent

        title_el = card_node.find(["h1", "h2", "h3", "h4", "figcaption"])
        raw_title = (
            (title_el.get_text(" ", strip=True) if title_el else "")
            or a.get_text(" ", strip=True)
            or (a.get("title") or "")
        )
        if not raw_title and a.find("img"):
            raw_title = a.find("img").get("alt") or ""
        title = _clean_album_title(raw_title)
        if not title or re.fullmatch(r"[\d\s→←»«›‹]+", title):
            continue

        count_text = card_node.get_text(" ", strip=True)
        photo_count: int | None = None
        m_cnt = _PHOTO_COUNT_RE.search(count_text)
        if m_cnt:
            cnt_str = next((g for g in m_cnt.groups() if g), None)
            if cnt_str:
                try:
                    photo_count = int(cnt_str)
                except ValueError:
                    photo_count = None

        seen_urls.add(canon)
        entry: dict[str, Any] = {"url": canon, "title": title}
        if photo_count is not None:
            entry["photo_count"] = photo_count
        results.append(entry)

    return results


_ANTIBOT_MARKERS = (
    ("Cloudflare", ("cf-turnstile", "/cdn-cgi/challenge-platform", "checking your browser before accessing", "enable javascript and cookies to continue", "cf-browser-verification")),
    ("CAPTCHA", ("g-recaptcha", "h-captcha", "hcaptcha.com/1/api.js", "google.com/recaptcha/api.js", "verify you are human", "complete the security check")),
    ("DataDome / WAF", ("datadome.co", "geo.captcha-delivery.com", "perimeterx", "_pxcaptcha", "incapsula", "_incapsula_resource")),
)


def detect_antibot_challenge(
    html: str,
    status_code: int = 200,
    headers: Any = None,
) -> tuple[bool, str | None]:
    """Detect non-bypassable anti-bot, WAF, or CAPTCHA challenges clearly."""
    low_headers = {str(k).lower(): str(v).lower() for k, v in (headers or {}).items()} if headers else {}
    if low_headers.get("cf-mitigated") == "challenge":
        return True, "Cloudflare"
    if status_code == 429:
        return True, "Rate limit / Anti-bot (HTTP 429)"
    low_html = (html or "").lower()
    if status_code in (403, 503) and ("just a moment" in low_html or "attention required! | cloudflare" in low_html or "cf-error-details" in low_html):
        return True, "Cloudflare"
    for provider, tokens in _ANTIBOT_MARKERS:
        if any(tok in low_html for tok in tokens):
            return True, provider
    return False, None


def analyze_html_gallery(
    html: str,
    page_url: str,
    status_code: int = 200,
    headers: Any = None,
) -> dict[str, Any]:
    soup = BeautifulSoup(html, "html.parser")
    best_urls, quality_choices = _extract_variants_and_urls(html, page_url, quality=_TIER_BEST, soup=soup)
    subgallery_warning: str | None = None
    try:
        subgalleries = extract_subgalleries(html, page_url, soup=soup)
    except Exception as exc:
        subgalleries = []
        subgallery_warning = str(exc)
    antibot_detected, antibot_provider = detect_antibot_challenge(html, status_code=status_code, headers=headers)
    pw_form = _find_password_form(soup, page_url)
    body_text = soup.get_text(" ", strip=True)[:4000]
    mentions_password = bool(_PASSWORD_TEXT_RE.search(body_text))

    needs_access_code = False
    access_reason: str | None = None
    if antibot_detected and len(best_urls) == 0 and len(subgalleries) == 0:
        needs_access_code = False
        access_reason = "antibot"
    elif status_code in (401, 403):
        needs_access_code = True
        access_reason = "http_auth"
    elif pw_form is not None and len(best_urls) < 3 and len(subgalleries) == 0:
        needs_access_code = True
        access_reason = "password_form"
    elif mentions_password and len(best_urls) < 3 and len(subgalleries) == 0:
        needs_access_code = True
        access_reason = "code_prompt"
    elif len(best_urls) == 0 and len(subgalleries) == 0:
        needs_access_code = True
        access_reason = "no_photos"

    return {
        "photo_count": len(best_urls),
        "best_urls": best_urls,
        "quality_choices": quality_choices,
        "subgalleries": subgalleries,
        "subgallery_warning": subgallery_warning,
        "has_password_form": pw_form is not None,
        "password_form": pw_form,
        "needs_access_code": needs_access_code,
        "access_reason": access_reason,
        "antibot_detected": antibot_detected and len(best_urls) == 0 and len(subgalleries) == 0,
        "antibot_provider": antibot_provider if (antibot_detected and len(best_urls) == 0 and len(subgalleries) == 0) else None,
        "password_failed": False,
        "suggested_title": _extract_suggested_title(html, soup=soup),
    }


def _fetch_with_optional_unlock(
    page_url: str,
    access_code: str | None = None,
    timeout: int = 30,
) -> tuple[requests.Session, requests.Response, dict[str, Any]]:
    session = requests.Session()
    if hasattr(session, "mount"):
        session.mount("http://", _SHARED_PROBE_ADAPTER)
        session.mount("https://", _SHARED_PROBE_ADAPTER)
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "text/html,application/xhtml+xml,*/*;q=0.8", "Accept-Language": "fr,en;q=0.9"})

    req_timeout = (min(5, timeout), timeout) if isinstance(timeout, (int, float)) else timeout
    resp = session.get(page_url, timeout=req_timeout)
    if resp.status_code == 401 and access_code:
        for auth in (("", access_code), (access_code, access_code)):
            r_auth = session.get(page_url, auth=auth, timeout=timeout)
            if r_auth.status_code < 400:
                session.auth = auth
                resp = r_auth
                break

    pre_antibot, _ = detect_antibot_challenge(getattr(resp, "text", ""), status_code=resp.status_code, headers=getattr(resp, "headers", None))
    if resp.status_code >= 400 and resp.status_code not in (401, 403) and not pre_antibot:
        resp.raise_for_status()

    info = analyze_html_gallery(resp.text, resp.url, status_code=resp.status_code, headers=getattr(resp, "headers", None))

    if access_code and info["photo_count"] < 3 and len(info["subgalleries"]) == 0 and not info["antibot_detected"]:
        pw_form = info.get("password_form")
        if pw_form:
            payload = dict(pw_form["fields"])
            payload[pw_form["field_name"]] = access_code
            if pw_form["method"] == "get":
                unlocked = session.get(pw_form["action"], params=payload, timeout=timeout)
            else:
                unlocked = session.post(pw_form["action"], data=payload, timeout=timeout, allow_redirects=True)
            unlocked_info = analyze_html_gallery(
                unlocked.text,
                unlocked.url,
                status_code=unlocked.status_code,
                headers=getattr(unlocked, "headers", None),
            )
            if unlocked.status_code >= 400 and not unlocked_info["antibot_detected"] and unlocked.status_code not in (401, 403):
                info["password_failed"] = True
            else:
                resp = unlocked
                info = unlocked_info
                if info["photo_count"] == 0 and len(info["subgalleries"]) == 0 and not info["antibot_detected"]:
                    info["password_failed"] = True
        else:
            # Query parameter fallback (?code=... / ?password=...)
            parsed = urlparse(page_url)
            base_qs = parse_qs(parsed.query)
            unlocked_any = False
            for param_key in ("code", "password", "pin"):
                qs = dict(base_qs)
                qs[param_key] = [access_code]
                cand_url = urlunparse(parsed._replace(query=urlencode(qs, doseq=True)))
                r_try = session.get(cand_url, timeout=timeout)
                if r_try.status_code < 400:
                    try_info = analyze_html_gallery(r_try.text, r_try.url, status_code=r_try.status_code, headers=getattr(r_try, "headers", None))
                    if try_info["photo_count"] > info["photo_count"] or len(try_info["subgalleries"]) > 0 or try_info["antibot_detected"]:
                        resp = r_try
                        info = try_info
                        unlocked_any = True
                        break
            if not unlocked_any and info["photo_count"] == 0 and len(info["subgalleries"]) == 0:
                info["password_failed"] = True

    return session, resp, info


def _extract_suggested_title(html: str, *, soup: BeautifulSoup | None = None) -> str | None:
    """Extract a clean human-readable event title from og:title, h1, or <title>."""
    if not html and soup is None:
        return None
    if soup is None:
        soup = BeautifulSoup(html, "html.parser")
    raw = ""
    og = soup.select_one('meta[property="og:title"][content]')
    if og and og.get("content"):
        raw = str(og["content"]).strip()
    if not raw:
        h1 = soup.select_one("h1")
        if h1:
            raw = h1.get_text(" ", strip=True)
    if not raw and soup.title:
        raw = soup.title.get_text(" ", strip=True)
    if not raw:
        return None
    # Strip trailing site suffix like " - Site Name" or " | Site Name"
    cleaned = re.split(r"\s+(?:\||—|–|-)\s+", raw, maxsplit=1)[0].strip()
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) < 2 or cleaned.lower() in ("home", "accueil", "gallery", "galerie", "photos", "index"):
        return None
    return cleaned[:80]


_PROBE_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
_PROBE_CACHE_LOCK = threading.Lock()
_PROBE_CACHE_TTL_SEC = 45.0
_SHARED_PROBE_ADAPTER = HTTPAdapter(pool_connections=12, pool_maxsize=24)


def probe_gallery_url(page_url: str, access_code: str | None = None, timeout: int = 12) -> dict[str, Any]:
    cache_key = (page_url.strip(), (access_code or "").strip())
    now = time.monotonic()
    with _PROBE_CACHE_LOCK:
        cached = _PROBE_CACHE.get(cache_key)
        if cached and (now - cached[0]) < _PROBE_CACHE_TTL_SEC:
            return dict(cached[1])

    cloud = resolve_cloud_source(page_url, timeout=timeout)
    if cloud is not None:
        _, cloud_probe = cloud
        with _PROBE_CACHE_LOCK:
            _PROBE_CACHE[cache_key] = (time.monotonic(), dict(cloud_probe))
        return cloud_probe
    session, resp, info = _fetch_with_optional_unlock(page_url, access_code=access_code, timeout=timeout)
    session.close()
    if "PixiesetClient.init(" in resp.text:
        total = re.search(r"'collectionPhotoCount':(\d+)", resp.text)
        if total and int(total.group(1)):
            info.update(photo_count=int(total.group(1)), needs_access_code=False, access_reason=None, quality_choices=[], subgalleries=[])
    result = {
        "final_url": resp.url,
        "status_code": resp.status_code,
        "photo_count": info["photo_count"],
        "quality_choices": info["quality_choices"],
        "subgalleries": info["subgalleries"],
        "subgallery_warning": info.get("subgallery_warning"),
        "has_password_form": info["has_password_form"],
        "needs_access_code": info["needs_access_code"],
        "access_reason": info["access_reason"],
        "antibot_detected": info["antibot_detected"],
        "antibot_provider": info["antibot_provider"],
        "password_failed": info["password_failed"],
        "suggested_title": info.get("suggested_title") or _extract_suggested_title(resp.text),
    }
    if not result.get("password_failed") and result.get("status_code", 200) < 500:
        with _PROBE_CACHE_LOCK:
            if len(_PROBE_CACHE) > 32:
                _PROBE_CACHE.clear()
            _PROBE_CACHE[cache_key] = (time.monotonic(), dict(result))
    return result


def _gallery_path(path: str) -> str:
    """Path without its page number: on a blog, "next" may lead to the next article, so to another event."""
    return re.sub(r"/(?:(?:page[/_-]?|start-)?\d{1,4}(?:\.\w+)?|index\d*\.\w+)/?$", "", path, flags=re.I).rstrip("/")


_PIXIESET_CONFIG_RE = re.compile(r"PixiesetClient\.init\((\{.*?\})\)", re.S)


def _pixieset_photo_urls(html: str, page_url: str, session: requests.Session, timeout: int, max_photos: int = 5000) -> list[str]:
    """Photos of a Pixieset collection: its page only holds the cover and loads the rest 8 at a time."""
    config = _PIXIESET_CONFIG_RE.search(html)
    if not config or not (urlparse(page_url).hostname or "").endswith(".pixieset.com"):
        return []

    def option(name: str) -> str:
        m = re.search(rf"'{name}':(?:'([^']*)'|(\d+))", config.group(1))
        raw = (m.group(1) or m.group(2) or "") if m else ""
        return re.sub(r"\\x([0-9A-Fa-f]{2})", lambda h: chr(int(h.group(1), 16)), raw)

    slugs = re.findall(r"'slug':'([^']+)'", config.group(1)) or [option("currentGallery")]
    urls: list[str] = []
    for slug in dict.fromkeys(re.sub(r"\\x([0-9A-Fa-f]{2})", lambda h: chr(int(h.group(1), 16)), s) for s in slugs):
        page = 1
        while slug and len(urls) < max_photos:
            resp = session.get(
                urljoin(page_url, "/client/loadphotos/"),
                params={"cuk": option("collectionUrlKey"), "cid": option("collectionId"), "gs": slug, "fk": "", "page": page},
                headers={"X-Requested-With": "XMLHttpRequest", "Referer": page_url},
                timeout=timeout,
            )
            resp.raise_for_status()
            data = resp.json()
            photos = json.loads(data.get("content") or "[]")
            for photo in photos:
                best = next((photo[k] for k in ("pathXxlarge", "pathXlarge", "pathLarge", "pathMedium") if photo.get(k)), None)
                if best:
                    name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(photo.get("name") or ""))
                    urls.append(urljoin(page_url, best) + (f"#focal_name={name}" if name else ""))
            if not photos or data.get("isLastPage"):
                break
            page += 1
    return urls


def _find_next_page_url(html: str, current_url: str, root_url: str) -> str | None:
    soup = BeautifulSoup(html, "html.parser")
    root_parsed = urlparse(root_url)
    link_base = _document_base_url(soup, current_url)
    for sel in (
        "a[rel='next'][href]",
        "a.next.page-numbers[href]",
        "a.next[href]",
        ".pagination a.next[href]",
        ".navigationBar a[rel='next'][href]",
    ):
        link = soup.select_one(sel)
        if not link or not link.get("href"):
            continue
        nxt = urljoin(link_base, link["href"].strip())
        nxt_parsed = urlparse(nxt)
        if nxt_parsed.netloc != urlparse(current_url).netloc or nxt == current_url:
            continue
        if _gallery_path(nxt_parsed.path) in (_gallery_path(root_parsed.path), _gallery_path(urlparse(current_url).path)):
            return nxt
    return None


def _paginate_single_gallery(
    session: requests.Session,
    start_url: str,
    *,
    initial_html: str | None = None,
    initial_url: str | None = None,
    quality: str = _TIER_BEST,
    timeout: int = 30,
    max_pages: int = 8,
    seen_urls: set[str],
    all_urls: list[str],
) -> None:
    if initial_html is None or initial_url is None:
        resp = session.get(start_url, timeout=timeout)
        if resp.status_code >= 400:
            return
        cur_html = resp.text
        cur_url = resp.url
    else:
        cur_html = initial_html
        cur_url = initial_url

    pixieset = _pixieset_photo_urls(cur_html, cur_url, session, timeout)
    if pixieset:
        fresh = [u for u in dict.fromkeys(pixieset) if u not in seen_urls]
        seen_urls.update(fresh)
        all_urls.extend(fresh)
        return

    seen_pages: set[str] = {cur_url}
    for _ in range(max_pages):
        page_urls = extract_image_urls_from_html(cur_html, cur_url, quality=quality)
        for u in page_urls:
            if u not in seen_urls:
                seen_urls.add(u)
                all_urls.append(u)
        if not page_urls:
            break
        next_url = _find_next_page_url(cur_html, cur_url, start_url)
        if not next_url or next_url in seen_pages:
            break
        seen_pages.add(next_url)
        nxt_resp = session.get(next_url, timeout=timeout)
        if nxt_resp.status_code >= 400:
            break
        cur_html = nxt_resp.text
        cur_url = nxt_resp.url


def extract_image_urls_with_session(
    page_url: str,
    access_code: str | None = None,
    quality: str = _TIER_BEST,
    timeout: int = 30,
    max_pages: int = 8,
    subgalleries: list[str] | None = None,
) -> tuple[list[str], requests.Session]:
    cloud_session = requests.Session()
    cloud_session.headers.update({"User-Agent": USER_AGENT})
    cloud = resolve_cloud_source(page_url, session=cloud_session, timeout=timeout, subgalleries=subgalleries)
    if cloud is not None:
        cloud_urls, cloud_probe = cloud
        # If a cloud folder only contains subfolders and no explicit subset was selected, scan those subfolders
        if not cloud_urls and not subgalleries and cloud_probe.get("subgalleries"):
            sub_urls = [sg["url"] for sg in cloud_probe["subgalleries"] if sg.get("url")]
            cloud2 = resolve_cloud_source(page_url, session=cloud_session, timeout=timeout, subgalleries=sub_urls)
            if cloud2 is not None:
                cloud_urls = cloud2[0]
        return cloud_urls, cloud_session
    cloud_session.close()

    session, resp, _ = _fetch_with_optional_unlock(page_url, access_code=access_code, timeout=timeout)
    if resp.status_code >= 400:
        resp.raise_for_status()

    seen_urls: set[str] = set()
    all_urls: list[str] = []

    cleaned_subs = [str(u).strip() for u in (subgalleries or []) if str(u).strip()]
    if cleaned_subs:
        root_canon = _canonical_page_url(resp.url)
        if len(cleaned_subs) == 1:
            sub_url = cleaned_subs[0]
            use_initial = _canonical_page_url(sub_url) == root_canon
            _paginate_single_gallery(
                session,
                sub_url,
                initial_html=resp.text if use_initial else None,
                initial_url=resp.url if use_initial else None,
                quality=quality,
                timeout=timeout,
                max_pages=max_pages,
                seen_urls=seen_urls,
                all_urls=all_urls,
            )
        else:
            def _scrape_one_sub(sub_url: str) -> list[str]:
                local_seen: set[str] = set()
                local_urls: list[str] = []
                use_initial = _canonical_page_url(sub_url) == root_canon
                _paginate_single_gallery(
                    session,
                    sub_url,
                    initial_html=resp.text if use_initial else None,
                    initial_url=resp.url if use_initial else None,
                    quality=quality,
                    timeout=timeout,
                    max_pages=max_pages,
                    seen_urls=local_seen,
                    all_urls=local_urls,
                )
                return local_urls

            ordered_sub_urls: list[list[str]] = [[] for _ in cleaned_subs]
            with ThreadPoolExecutor(max_workers=min(6, len(cleaned_subs))) as pool:
                fut_map = {pool.submit(_scrape_one_sub, su): idx for idx, su in enumerate(cleaned_subs)}
                for fut in as_completed(fut_map):
                    try:
                        ordered_sub_urls[fut_map[fut]] = fut.result()
                    except Exception:
                        pass
            for batch in ordered_sub_urls:
                for u in batch:
                    if u not in seen_urls:
                        seen_urls.add(u)
                        all_urls.append(u)
    else:
        _paginate_single_gallery(
            session,
            page_url,
            initial_html=resp.text,
            initial_url=resp.url,
            quality=quality,
            timeout=timeout,
            max_pages=max_pages,
            seen_urls=seen_urls,
            all_urls=all_urls,
        )

    return all_urls, session


def extract_image_urls(
    page_url: str,
    timeout: int = 30,
    access_code: str | None = None,
    quality: str = _TIER_BEST,
    subgalleries: list[str] | None = None,
) -> list[str]:
    urls, session = extract_image_urls_with_session(
        page_url,
        access_code=access_code,
        quality=quality,
        timeout=timeout,
        subgalleries=subgalleries,
    )
    session.close()
    return urls


def collect_local_images(folder_path: str) -> list[Path]:
    root = Path(folder_path).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Dossier introuvable : {folder_path}")
    images: list[Path] = []
    seen_resolved: set[Path] = set()
    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in ALL_MEDIA_EXTS:
            continue
        try:
            rel_parts = p.relative_to(root).parts
            resolved = p.resolve()
            if not resolved.is_relative_to(root):
                continue
        except Exception:
            continue
        if any(part.startswith(".") or part == "__MACOSX" for part in rel_parts):
            continue
        if resolved in seen_resolved:
            continue
        seen_resolved.add(resolved)
        images.append(resolved)
    images.sort(key=lambda p: p.relative_to(root).as_posix().lower())
    return images


def build_local_photo_map(folder_path: str) -> dict[str, Path]:
    """
    Map a unique display name to every photo of a local folder and its subfolders.

    Photos keep their own file name; only those sharing one (cameras restart at IMG_0001 in each
    DCIM subfolder) get their folder name as a prefix. Comparison ignores case because results are
    exported side by side, possibly on a case-insensitive disk.
    """
    root = Path(folder_path).expanduser().resolve()
    paths = collect_local_images(folder_path)
    counts = Counter(p.name.casefold() for p in paths)
    out: dict[str, Path] = {p.name: p for p in paths if counts[p.name.casefold()] == 1}
    used = {name.casefold() for name in out}
    shared = [p for p in paths if counts[p.name.casefold()] > 1]
    for p in sorted(shared, key=lambda p: p.parent != root):  # files at the root keep their name
        prefix = "" if p.parent == root else re.sub(r"\.\.+", ".", p.parent.name[:60]).strip(" .") + "_"
        name, n = f"{prefix}{p.name}", 2
        while name.casefold() in used:
            name = f"{prefix}{p.stem}_{n}{p.suffix}"
            n += 1
        used.add(name.casefold())
        out[name] = p
    return {name: p for name, p in sorted(out.items(), key=lambda kv: kv[1].relative_to(root).as_posix().lower())}


_WP_SCALED_RE = re.compile(r"-scaled(?=\.(?:jpe?g|png|webp)$)", re.I)
_WP_DIM_SUFFIX_RE = re.compile(r"-\d{2,4}x\d{2,4}(?=\.(?:jpe?g|png|webp)$)", re.I)
_SHOPIFY_SIZE_RE = re.compile(r"_(?:\d+x\d*|small|medium|large|grande|master)(?=\.(?:jpe?g|png|webp)$)", re.I)
_CLOUDINARY_TRANSFORM_RE = re.compile(
    r"(/image/upload/)(?:[a-z]{1,3}_[^/]+(?:,[a-z]{1,3}_[^/]+)*/)+(v\d+/)?",
    re.I,
)
_GDRIVE_LH3_ID_RE = re.compile(r"^https://lh3\.googleusercontent\.com/d/([A-Za-z0-9_-]{10,})(?:=.*)?$")
_GPHOTOS_SUFFIX_RE = re.compile(r"(https://lh3\.googleusercontent\.com/(?:pw/|p/)?[A-Za-z0-9_-]{20,})(?:=[^/?#]+)?$")
_STRIP_CDN_PARAMS = {"w", "h", "width", "height", "resize", "fit", "quality", "q", "strip", "auto", "dpr", "crop"}


def _safe_filename_from_url(url: str, used_names: dict[str, str]) -> str:
    parsed = urlparse(url)
    hint_name = ""
    if parsed.fragment and "focal_name=" in parsed.fragment:
        hint_name = unquote(parsed.fragment.split("focal_name=", 1)[1].split("&", 1)[0])
    raw_name = hint_name or unquote(Path(parsed.path).name) or "photo.jpg"
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_name).strip("._")
    if not cleaned:
        cleaned = "photo.jpg"
    ext = Path(cleaned).suffix.lower()
    if ext not in IMAGE_EXTS:
        cleaned += ".jpg"
    # Strip WordPress resize aliases (-scaled, -1024x768) to preserve original camera filenames
    cleaned = _WP_SCALED_RE.sub("", cleaned)
    cleaned = _WP_DIM_SUFFIX_RE.sub("", cleaned)

    if cleaned in used_names and used_names[cleaned] != url:
        short = hashlib.sha1(url.encode("utf-8")).hexdigest()[:6]
        stem = Path(cleaned).stem
        suffix = Path(cleaned).suffix
        cleaned = f"{stem}_{short}{suffix}"
    used_names[cleaned] = url
    return cleaned


def get_original_url_candidates(url: str) -> list[str]:
    """
    Return ordered download URL candidates [best_original_with_exif, ..., original_url]
    for WordPress (-scaled, Jetpack/Photon), Google Drive/Photos, Squarespace, Shopify,
    Cloudinary, and Imgix so Focal always fetches true full resolution + original EXIF
    when available, while falling back cleanly to the scraped URL on 404/403.
    """
    clean_url = url.split("#", 1)[0]
    candidates: list[str] = []

    def _add(cand: str | None) -> None:
        if cand and cand != clean_url and cand not in candidates:
            candidates.append(cand)

    parsed = _safe_urlparse(clean_url)
    if parsed is not None:
        host = (parsed.hostname or "").lower()
        path = parsed.path or ""

        # 1. WordPress -scaled.jpg -> unscaled original (keeps full 6K resolution & camera EXIF!)
        if _WP_SCALED_RE.search(path):
            unscaled_path = _WP_SCALED_RE.sub("", path)
            _add(urlunparse((parsed.scheme, parsed.netloc, unscaled_path, parsed.params, parsed.query, "")))

        # 2. WordPress -WxH.jpg thumbnail -> unscaled original
        if _WP_DIM_SUFFIX_RE.search(path) and "wp-content" in path.lower():
            orig_path = _WP_DIM_SUFFIX_RE.sub("", path)
            _add(urlunparse((parsed.scheme, parsed.netloc, orig_path, parsed.params, parsed.query, "")))

        # 3. WordPress Jetpack / Photon CDN (i0..i3.wp.com) or Imgix -> strip resize/strip query params
        if re.match(r"^i[0-3]\.wp\.com$", host) or host.endswith(".imgix.net"):
            if parsed.query:
                qs = parse_qs(parsed.query, keep_blank_values=True)
                kept = {k: v for k, v in qs.items() if k.lower() not in _STRIP_CDN_PARAMS}
                new_q = urlencode(kept, doseq=True)
                _add(urlunparse((parsed.scheme, parsed.netloc, path, parsed.params, new_q, "")))

        # 4. Squarespace CDN -> ?format=original
        if "squarespace-cdn.com" in host:
            qs = parse_qs(parsed.query, keep_blank_values=True)
            if qs.get("format") != ["original"]:
                qs["format"] = ["original"]
                _add(urlunparse((parsed.scheme, parsed.netloc, path, parsed.params, urlencode(qs, doseq=True), "")))

        # Wix -> the uploaded file, before /v1/fill/w_...,blur_2/
        if host == "static.wixstatic.com" and "/v1/" in path:
            _add(urlunparse((parsed.scheme, parsed.netloc, path.split("/v1/", 1)[0], "", "", "")))

        # Showit -> the largest size it serves
        showit = _SHOWIT_RE.match(clean_url)
        if showit and int(showit.group(2)) < 2400:
            _add(f"{showit.group(1)}/2400/{showit.group(3)}")

        # 5. Shopify CDN -> remove _800x / _large suffix
        if "cdn.shopify.com" in host and _SHOPIFY_SIZE_RE.search(path):
            orig_path = _SHOPIFY_SIZE_RE.sub("", path)
            _add(urlunparse((parsed.scheme, parsed.netloc, orig_path, parsed.params, parsed.query, "")))

        # 6. Cloudinary -> remove transformation segments (w_, q_, f_, c_)
        if "res.cloudinary.com" in host and _CLOUDINARY_TRANSFORM_RE.search(path):
            orig_path = _CLOUDINARY_TRANSFORM_RE.sub(lambda m: f"{m.group(1)}{m.group(2) or ''}", path, count=1)
            _add(urlunparse((parsed.scheme, parsed.netloc, orig_path, parsed.params, parsed.query, "")))

        # 7. Google Drive direct download (preserves 100% original EXIF) -> fallback lh3 =s0
        gd_m = _GDRIVE_LH3_ID_RE.match(clean_url)
        if gd_m:
            fid = gd_m.group(1)
            _add(f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t")
            _add(f"https://drive.google.com/uc?export=download&id={fid}")
        elif host == "drive.usercontent.google.com" and "id=" in (parsed.query or ""):
            fid_list = parse_qs(parsed.query).get("id") or []
            if fid_list:
                # Fallback to lh3 full-res if direct download hits quota/interstitial
                candidates.append(clean_url)
                _add(f"https://lh3.googleusercontent.com/d/{fid_list[0]}=s0")
                return candidates

        # 8. Google Photos -> prefer =d (original download with EXIF) then =s0
        gp_m = _GPHOTOS_SUFFIX_RE.match(clean_url)
        if gp_m and not gd_m:
            base_gp = gp_m.group(1)
            _add(f"{base_gp}=d")
            _add(f"{base_gp}=s0")

    candidates.append(clean_url)
    return candidates


def _looks_like_html_payload(chunk: bytes) -> bool:
    head = chunk.lstrip()[:64].lower()
    return head.startswith((b"<!doctype", b"<html", b"<head", b"<body", b"<script", b"<?xml"))


def download_images(
    urls: list[str],
    dest_dir: Path,
    max_workers: int = 8,
    on_progress: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    session: requests.Session | None = None,
) -> list[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    if len(urls) == 1 and urls[0].startswith(DROPBOX_ZIP_SCHEME_PREFIX):
        zip_url = urls[0][len(DROPBOX_ZIP_SCHEME_PREFIX):]
        return download_dropbox_zip_images(
            zip_url,
            dest_dir,
            session=session,
            on_progress=on_progress,
            cancel_event=cancel_event,
        )

    used_names: dict[str, str] = {}
    targets: list[tuple[str, Path]] = [
        (url.split("#", 1)[0], dest_dir / _safe_filename_from_url(url, used_names)) for url in urls
    ]
    total = len(targets)
    if total == 0:
        return []

    downloaded: list[Path] = []
    completed = 0
    lock = threading.Lock()
    own_session = session is None
    dl_session = session or requests.Session()
    dl_session.headers.setdefault("User-Agent", USER_AGENT)
    adapter = HTTPAdapter(pool_connections=max_workers, pool_maxsize=max_workers)
    dl_session.mount("https://", adapter)
    dl_session.mount("http://", adapter)

    def fetch_one(url: str, path: Path) -> Path | None:
        if cancel_event and cancel_event.is_set():
            return None
        if path.exists() and path.stat().st_size > 1024:
            return path
        tmp_path = path.with_suffix(path.suffix + ".part")
        candidates = get_original_url_candidates(url)
        for cand_url in candidates:
            max_tries = 2 if cand_url == candidates[-1] else 1
            for attempt in range(max_tries):
                if cancel_event and cancel_event.is_set():
                    return None
                try:
                    with dl_session.get(cand_url, timeout=30, stream=True, allow_redirects=True) as r:
                        if r.status_code >= 400:
                            break
                        ctype = (r.headers.get("Content-Type") or "").lower()
                        if "text/html" in ctype or "application/xhtml" in ctype:
                            break
                        first_chunk = True
                        invalid_html = False
                        with tmp_path.open("wb") as f:
                            for chunk in r.iter_content(chunk_size=65536):
                                if cancel_event and cancel_event.is_set():
                                    tmp_path.unlink(missing_ok=True)
                                    return None
                                if not chunk:
                                    continue
                                if first_chunk:
                                    first_chunk = False
                                    if _looks_like_html_payload(chunk):
                                        invalid_html = True
                                        break
                                f.write(chunk)
                        if invalid_html:
                            tmp_path.unlink(missing_ok=True)
                            break
                    if tmp_path.exists() and tmp_path.stat().st_size > 0:
                        tmp_path.replace(path)
                        return path
                except Exception:
                    tmp_path.unlink(missing_ok=True)
                    if attempt + 1 >= max_tries:
                        break
        return None

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            future_map = {pool.submit(fetch_one, url, path): path for url, path in targets}
            for fut in as_completed(future_map):
                path = future_map[fut]
                res = fut.result()
                with lock:
                    completed += 1
                    if res is not None:
                        downloaded.append(res)
                    if on_progress:
                        on_progress(completed, total, path.name)
    finally:
        if own_session:
            dl_session.close()

    # Preserve gallery order
    order_map = {p: i for i, (_, p) in enumerate(targets)}
    downloaded.sort(key=lambda p: order_map.get(p, 0))
    return downloaded
