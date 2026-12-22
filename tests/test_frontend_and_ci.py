from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

from bs4 import BeautifulSoup
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = PROJECT_ROOT / "static"


def _all_js_text() -> str:
    return "\n".join(p.read_text(encoding="utf-8") for p in sorted((STATIC_DIR / "js").rglob("*.js")))


def _all_components_css_text() -> str:
    comp_dir = STATIC_DIR / "css" / "components"
    if comp_dir.exists():
        return "\n".join(p.read_text(encoding="utf-8") for p in sorted(comp_dir.glob("*.css")))
    comp_file = STATIC_DIR / "css" / "components.css"
    return comp_file.read_text(encoding="utf-8") if comp_file.exists() else ""


def _parse_i18n_blocks() -> tuple[str, str]:
    i18n_js = (STATIC_DIR / "js" / "i18n.js").read_text(encoding="utf-8")
    fr_part, en_part = i18n_js.split("en: {", 1)
    return fr_part, en_part


def _extract_lang_keys(block: str) -> set[str]:
    keys = set(re.findall(r"^\s*([a-z0-9_]+)\s*:", block, re.M))
    keys.discard("fr")
    return keys


def test_i18n_keys_complete_in_fr_and_en():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    i18n_js = (STATIC_DIR / "js" / "i18n.js").read_text(encoding="utf-8")
    all_js = _all_js_text()

    fr_part, en_part = i18n_js.split("en: {", 1)
    html_keys = set(re.findall(r'data-i18n(?:-(?:placeholder|title))?="([^"]+)"', html))
    assert len(html_keys) > 30
    for key in html_keys:
        assert f"{key}:" in fr_part, f"Missing FR key: {key}"
        assert f"{key}:" in en_part, f"Missing EN key: {key}"

    assert "lightbox-remove" in html and "lightbox-remove" in all_js
    assert "btn_remove_match" in fr_part and "btn_remove_match" in en_part


def test_i18n_parity_zero_hardcoded_text_and_step2_copy():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    all_js = _all_js_text()
    fr_part, en_part = _parse_i18n_blocks()

    fr_keys = _extract_lang_keys(fr_part)
    en_keys = _extract_lang_keys(en_part)

    assert fr_keys == en_keys, f"Key mismatch FR vs EN: {fr_keys ^ en_keys}"

    html_keys = set(re.findall(r'data-i18n(?:-(?:placeholder|title))?="([^"]+)"', html))
    assert len(html_keys) >= 35
    assert html_keys - fr_keys == set()
    assert html_keys - en_keys == set()

    t_calls = set(re.findall(r'\bt\("([a-z0-9_]+)"', all_js))
    assert len(t_calls) >= 40
    assert t_calls - fr_keys == set()
    assert t_calls - en_keys == set()

    assert "hero_eyebrow" not in html
    assert "hero_eyebrow" not in fr_part and "hero_eyebrow" not in en_part
    assert "LOCAL PHOTO STUDIO · OFFLINE AI" not in html.upper()

    for block in (fr_part, en_part, html):
        assert "1" in block or "single" in block.lower()
    assert "add_person_desc" in fr_part and "1" in fr_part.split("add_person_desc:", 1)[1].splitlines()[0]
    assert "people_empty_desc" in fr_part and "1" in fr_part.split("people_empty_desc:", 1)[1].splitlines()[0]
    assert "3" in fr_part.split("add_person_desc:", 1)[1].splitlines()[0]
    assert "3" in en_part.split("add_person_desc:", 1)[1].splitlines()[0]
    assert "lightbox-toggle-box" in html and "lightbox-face-overlay" in html
    assert "lightbox-prev" in html and "lightbox-next" in html
    assert "people_empty_desc" in en_part and "1" in en_part.split("people_empty_desc:", 1)[1].splitlines()[0]

    soup = BeautifulSoup(html, "html.parser")
    allowed_untagged = {"EN", "FR", "×", "←", "→", "↑", "▾", "i", "Focal", "InsightFace · buffalo_l"}
    allowed_ids = {"hero-event-pill-label", "active-event-heading"}
    for tag in soup.find_all(["h1", "h2", "h3", "p", "button", "label", "option", "span"]):
        txt = "".join(t for t in tag.find_all(string=True, recursive=False)).strip()
        if not txt or tag.has_attr("data-i18n"):
            continue
        if tag.get("id") in allowed_ids or txt in allowed_untagged or re.fullmatch(r"\d+(?:\.\d+)?", txt):
            continue
        raise AssertionError(f"Hardcoded untranslated HTML text in <{tag.name} id={tag.get('id')!r}>: {txt!r}")


def test_ssot_modular_architecture_and_fullscreen_lightbox():
    tokens_css = (STATIC_DIR / "css" / "tokens.css").read_text(encoding="utf-8")
    fonts_css = (STATIC_DIR / "css" / "fonts.css").read_text(encoding="utf-8")
    components_css = _all_components_css_text()
    layout_css = (STATIC_DIR / "css" / "layout.css").read_text(encoding="utf-8")
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    # Single source of truth: no duplicate logo or unsplit root scripts
    assert not (STATIC_DIR / "logo.png").exists()
    assert not (STATIC_DIR / "styles.css").exists()
    assert not (STATIC_DIR / "app.js").exists()
    assert not (STATIC_DIR / "i18n.js").exists()

    for token in ("#031B36", "#0B2C52", "#FF2C17", "#FDFFEE", "#F2F5F2"):
        assert token in tokens_css, f"Missing color token in tokens.css: {token}"

    for font in ("Geist", "DM Sans"):
        assert font in tokens_css
        assert font in fonts_css
    all_styles = tokens_css + fonts_css + components_css + layout_css
    for forbidden in ("Bricolage Grotesque", "Instrument Serif", "Space Mono", "Geist Serif"):
        assert forbidden not in all_styles
        assert forbidden not in html

    assert "/assets/logo.png" in html
    with Image.open(PROJECT_ROOT / "assets" / "logo.png") as logo_im:
        assert logo_im.mode == "RGBA"
        assert logo_im.size[0] >= 512 and logo_im.size[1] >= 512
        assert logo_im.getpixel((0, 0))[3] == 0
    assert "/assets/grain.png" in components_css
    assert (PROJECT_ROOT / "assets" / "grain.png").exists()
    assert "/static/css/tokens.css" in html
    assert "/static/css/fonts.css" in html
    assert "/static/js/components.js" in html
    assert (PROJECT_ROOT / "scripts" / "sync_logo.py").exists()

    nebula_js = (STATIC_DIR / "js" / "nebula.js").read_text(encoding="utf-8")
    assert "nebula-canvas" in html
    assert "/static/js/nebula.js" in html
    assert '=== "1"' in nebula_js
    assert 'body[data-active-step="3"] .nebula-canvas' in components_css
    assert ".lightbox-content {" in components_css and "border: none;" in components_css
    assert "<span>Focal</span>" in html
    assert 'class="brand-logo"' not in html
    assert "background: transparent;" in layout_css
    assert "rgba(3, 27, 54, 0.78)" not in layout_css
    assert "grain-overlay" in html
    assert "ambient-cloud-tl" in html and "ambient-cloud-br" in html
    assert "step-slider" in html and "lang-slider" in html and "seg-slider" in html
    assert "results-recap" in html and "server-offline-banner" in html
    assert "dashed" not in all_styles
    assert html.index('data-lang="en"') < html.index('data-lang="fr"')
    assert 'body[data-active-step="1"] {\n  height: 100dvh;\n  overflow: hidden;' in layout_css
    assert "overflow: clip;" in layout_css
    assert "btn-wipe-red-on-light" in html
    assert "hero-constellation" not in html
    for step in ('data-step="1"', 'data-step="2"', 'data-step="3"', 'data-step="4"'):
        assert step in html
    assert "width: 95vw;" in components_css
    assert "height: 93vh;" in components_css
    assert "object-fit: contain;" in components_css
    assert "lightbox-prev" in html and "lightbox-next" in html


def test_no_hardcoded_hex_colors_outside_tokens_and_local_fonts():
    """Enforce single source of truth for CSS colors (tokens.css only) and 100% offline local fonts."""
    css_files = sorted((STATIC_DIR / "css").rglob("*.css"))
    assert len(css_files) >= 5
    for css_file in css_files:
        if css_file.name == "tokens.css":
            continue
        raw = css_file.read_text(encoding="utf-8")
        no_comments = re.sub(r"/\*.*?\*/", "", raw, flags=re.S)
        no_urls = re.sub(r"url\([^)]+\)", "", no_comments)
        hex_matches = re.findall(r"(?<![A-Za-z0-9_-])#[0-9a-fA-F]{3,8}\b", no_urls)
        assert not hex_matches, f"Hardcoded hex color(s) found in {css_file.relative_to(PROJECT_ROOT)}: {hex_matches}"

        # Typography must reference CSS variables or inherit (outside @font-face declarations)
        no_font_face = re.sub(r"@font-face\s*\{[^}]+\}", "", no_comments, flags=re.S)
        for fam in re.findall(r"font-family\s*:\s*([^;]+);", no_font_face):
            cleaned = fam.strip()
            assert cleaned in ("var(--font-display)", "var(--font-body)", "inherit"), (
                f"Unexpected non-token font-family {cleaned!r} in {css_file.relative_to(PROJECT_ROOT)}"
            )

    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert "fonts.googleapis.com" not in html
    assert "fonts.gstatic.com" not in html

    fonts_css = (STATIC_DIR / "css" / "fonts.css").read_text(encoding="utf-8")
    font_urls = re.findall(r"url\((/static/fonts/[^)]+)\)", fonts_css)
    assert len(font_urls) >= 4
    for url_path in font_urls:
        rel = url_path.lstrip("/")
        disk_path = PROJECT_ROOT / rel
        assert disk_path.exists() and disk_path.stat().st_size > 1000, f"Missing local font file: {disk_path}"


def test_css_animations_date_red_white_people_and_reduced_motion():
    tokens_css = (STATIC_DIR / "css" / "tokens.css").read_text(encoding="utf-8")
    components_css = _all_components_css_text()
    layout_css = (STATIC_DIR / "css" / "layout.css").read_text(encoding="utf-8")
    all_css = tokens_css + "\n" + components_css + "\n" + layout_css

    for kf in ("@keyframes frosted_sweep", "@keyframes photo_card_in", "@keyframes step_enter"):
        assert kf in all_css, f"Missing keyframe: {kf}"

    for cls in (".frosted-pill", ".progress-stage.is-downloading", ".progress-stage.is-scanning", ".photo-card"):
        assert cls in all_css, f"Missing CSS selector: {cls}"

    m_anim = re.search(r"\.photo-card\s*\{[^}]*animation:\s*photo_card_in\s+([0-9.]+)s[^;]*calc\(var\(--stagger-i,\s*0\)\s*\*\s*(\d+)ms\)", layout_css, re.S)
    assert m_anim is not None, "Missing photo_card_in animation with --stagger-i delay on .photo-card"
    assert float(m_anim.group(1)) >= 0.50
    assert int(m_anim.group(2)) >= 60

    assert 'input[type="date"].input-dark' in components_css
    assert "var(--color-accent" in components_css
    assert 'body[data-active-step="2"] { background: var(--color-white); }' in layout_css
    assert ".recap-panel {" in components_css and "background: var(--color-offwhite);" in components_css.split(".recap-panel {", 1)[1].split("}", 1)[0]

    assert "dashed" not in all_css
    assert "@media (prefers-reduced-motion: reduce)" in layout_css


def test_dom_ids_overnight_date_and_default_selection_wiring():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    all_js = _all_js_text()
    app_js = (STATIC_DIR / "js" / "app.js").read_text(encoding="utf-8")
    components_js = (STATIC_DIR / "js" / "components.js").read_text(encoding="utf-8")
    app_py = (PROJECT_ROOT / "app.py").read_text(encoding="utf-8")
    all_py = app_py + "\n" + "\n".join(p.read_text(encoding="utf-8") for p in sorted((PROJECT_ROOT / "routes").glob("*.py")))

    html_ids = set(re.findall(r'\bid="([^"]+)"', html))
    js_ids = set(re.findall(r'\$\("([^"]+)"\)', all_js))
    assert js_ids - html_ids == set(), f"JS references missing DOM IDs: {js_ids - html_ids}"

    assert "ed <= sd" in all_js and "addDaysIso(sd, 1)" in all_js
    assert "state.people.map((p) => p.id)" in all_js
    assert "Math.min(index, 20)" in components_js

    assert "face-picker-modal" not in html
    assert "lightbox-zoom-face" in html and "lightbox-media-frame" in html
    assert "lightbox-person-footer" in html
    assert "openFacePicker(res.person, photo.filename)" in all_js

    assert "btn-run-rematch" not in html and "btn-force-reindex" not in html
    assert 'clearBtn.classList.toggle("hidden", !hasCache)' in all_js
    assert "probe-status-box" in html and "step1-subgalleries-panel" in html and "step3-subgalleries-field" in html
    assert "btn-download-results-zip" in html and "results-sort" in html and "ALL_RESULTS_ID" in all_js
    assert '"Downloads"' in (PROJECT_ROOT / "core" / "config.py").read_text(encoding="utf-8")
    assert '"Delete"' in all_js and '"z"' in all_js and '"b"' in all_js
    assert "btn-add-results-to-db" in html and "lightbox-add-db" in html
    assert "is-error" in all_js and "formatProbeError" in all_js
    assert "_static_version_token" in app_py

    for dom_id in ("btn-open-settings", "settings-modal", "settings-models-list", "model-download-widget", "new-person-kind-group"):
        assert dom_id in html
    assert "/api/models/ensure-for-selection" in all_js

    for dom_id in ("btn-results-tags-menu", "results-tags-menu", "btn-apply-results-tags", "results-custom-tag-input"):
        assert dom_id in html
    assert "/results/apply-tags" in all_py and "/results/apply-tags" in all_js

    components_css = _all_components_css_text()
    for sel in (".probe-status-box {", ".subgalleries-panel {", ".subgallery-item {"):
        block = components_css.split(sel, 1)[1].split("}", 1)[0]
        assert "backdrop-filter: blur(" in block
        assert "linear-gradient(135deg, rgba(7, 25, 52," in block

    layout_css = (STATIC_DIR / "css" / "layout.css").read_text(encoding="utf-8")
    assert html.index("composer-drop-col") < html.index("composer-params-col")
    assert "kind-slider" in html and "btn-owners-select-all" in html
    assert "ev-pet-threshold" in html and "btn-clear-all-caches" in html and "settings-cached-events-list" in html
    assert "settings-subcategory" in all_js and "settings-subcat-grid" in components_css
    assert "flex-wrap: nowrap" in layout_css
    assert "if (isVariant && m.installed)" in all_js
    fill_block = components_css.split(".model-progress-fill {", 1)[1].split("}", 1)[0]
    assert "background: var(--color-accent);" in fill_block
    assert "linear-gradient" not in fill_block

    assert html.index("results-recap") < html.index("results-recap-actions")
    assert "tip-add-db" in html and "tip-exif-tags" in html and "tags-chevron" in html
    assert 'id="btn-apply-results-tags"' in html and 'class="btn-label" data-i18n="btn_apply_tags"' in html
    assert "model-card" not in html
    assert "settings-modal-header" in html and "settings-modal-body" in html
    assert "syncScrollLock" in all_js and "modal-scroll-locked" in components_css
    assert "justify-content: flex-start" in layout_css.split(".results-toolbar {", 1)[1].split("}", 1)[0]
    js_code_only = "\n".join(
        p.read_text(encoding="utf-8")
        for p in sorted((STATIC_DIR / "js").rglob("*.js"))
        if p.name != "i18n.js"
    )
    assert not re.search(r"\b(?:window\.)?(?:confirm|alert|prompt)\(", js_code_only), (
        "Blocking native browser dialogs (confirm/alert/prompt) are forbidden; use FA.confirmDialog / FA.promptDialog"
    )
    assert "overflow-y: auto" in layout_css.split(".ref-thumbs {", 1)[1].split("}", 1)[0]
    assert "margin-top: auto" in layout_css.split(".person-card-foot {", 1)[1].split("}", 1)[0]
    assert len(app_js.splitlines()) < 300


def test_js_syntax_valid_if_node_available():
    node = shutil.which("node")
    if not node:
        return
    for js_file in sorted((STATIC_DIR / "js").rglob("*.js")):
        res = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True)
        assert res.returncode == 0, f"JS syntax error in {js_file.relative_to(PROJECT_ROOT)}: {res.stderr}"


def test_privacy_guard_no_personal_data_or_tracked_data_files():
    """Verify .gitignore protects local user photos/data and no private files or paths exist in repo."""
    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    for required_rule in ("data/", ".venv/", ".DS_Store", ".env", "*.lnk", "Launch Focal.desktop"):
        assert required_rule in gitignore.splitlines(), f"Missing .gitignore rule: {required_rule}"

    if (PROJECT_ROOT / ".git").exists():
        res = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "ls-files"],
            capture_output=True,
            text=True,
            check=True,
        )
        tracked = [line.strip() for line in res.stdout.splitlines() if line.strip()]
        forbidden_prefixes = ("data/", ".venv/", "__pycache__/", ".pytest_cache/")
        forbidden_names = {".DS_Store", ".env", "Launch Focal.desktop"}
        for path in tracked:
            assert not path.startswith(forbidden_prefixes), f"Private/generated file tracked in Git: {path}"
            assert Path(path).name not in forbidden_names and not path.endswith(".lnk"), (
                f"Forbidden local artifact tracked in Git: {path}"
            )

    text_suffixes = {".py", ".js", ".css", ".html", ".md", ".sh", ".bat", ".vbs", ".ps1", ".yml", ".txt"}
    for f in PROJECT_ROOT.rglob("*"):
        if any(part in {"data", ".venv", ".python", ".git", "__pycache__", ".pytest_cache", "target", "node_modules", "build", "resources"} for part in f.parts):
            continue
        if not f.is_file() or f.suffix.lower() not in text_suffixes:
            continue
        content = f.read_text(encoding="utf-8", errors="ignore")
        assert not re.search(r"/Users/[A-Za-z0-9._-]+/", content), (
            f"Hardcoded macOS user path leaked in {f.relative_to(PROJECT_ROOT)}"
        )


def test_tauri_custom_commands_allowed_in_acl_and_sidecar_stopped_before_install():
    """Every #[tauri::command] must be declared in AppManifest and allowed in default capabilities."""
    import json

    lib_rs = (PROJECT_ROOT / "src-tauri" / "src" / "lib.rs").read_text(encoding="utf-8")
    build_rs = (PROJECT_ROOT / "src-tauri" / "build.rs").read_text(encoding="utf-8")
    cap_data = json.loads((PROJECT_ROOT / "src-tauri" / "capabilities" / "default.json").read_text(encoding="utf-8"))

    commands = re.findall(r"#\[tauri::command\]\s*(?:pub\s+)?(?:async\s+)?fn\s+([a-zA-Z0-9_]+)", lib_rs)
    assert commands, "Expected at least one #[tauri::command] in src-tauri/src/lib.rs"

    perms = set(cap_data.get("permissions", []))
    remote_urls = set((cap_data.get("remote") or {}).get("urls", []))
    assert "http://127.0.0.1:*/*" in remote_urls, "Loopback remote URL wildcard missing from Tauri capability"

    for cmd in commands:
        assert f'"{cmd}"' in build_rs, f"Command {cmd!r} missing from AppManifest in src-tauri/build.rs"
        allow_perm = f"allow-{cmd.replace('_', '-')}"
        assert allow_perm in perms, f"Permission {allow_perm!r} missing from src-tauri/capabilities/default.json"

    # Sidecar must be terminated inside download_and_install's on_download_finish callback before installer runs
    dl_match = re.search(r"download_and_install\((.*?)\.await", lib_rs, re.S)
    assert dl_match is not None
    assert "terminate_sidecar" in dl_match.group(1), (
        "terminate_sidecar must run in on_download_finish before Windows installer overwrites focal-server.exe"
    )


def test_pipeline_job_messages_use_valid_i18n_keys():
    """Every user-visible job.update(message=...) in core/pipeline.py must provide an i18n message_key in FR and EN."""
    import ast

    pipeline_src = (PROJECT_ROOT / "core" / "pipeline.py").read_text(encoding="utf-8")
    i18n_js = (PROJECT_ROOT / "static" / "js" / "i18n.js").read_text(encoding="utf-8")
    fr_part = i18n_js.split("fr: {", 1)[1].split("en: {", 1)[0]
    en_part = i18n_js.split("en: {", 1)[1]
    fr_keys = set(re.findall(r"^\s*([a-zA-Z0-9_]+)\s*:", fr_part, re.M))
    en_keys = set(re.findall(r"^\s*([a-zA-Z0-9_]+)\s*:", en_part, re.M))

    tree = ast.parse(pipeline_src)
    found_keys: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "update"
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "job"
        ):
            kw = {k.arg: k.value for k in node.keywords if k.arg}
            if "message" in kw:
                assert "message_key" in kw, f"job.update(message=...) at line {node.lineno} is missing message_key"
                val = kw["message_key"]
                assert isinstance(val, ast.Constant) and isinstance(val.value, str), (
                    f"job.update(message_key=...) at line {node.lineno} must be a string literal"
                )
                found_keys.add(val.value)

    assert found_keys, "Expected at least one message_key in core/pipeline.py"
    missing_fr = found_keys - fr_keys
    missing_en = found_keys - en_keys
    assert not missing_fr, f"Pipeline message_key missing in i18n.js fr: {sorted(missing_fr)}"
    assert not missing_en, f"Pipeline message_key missing in i18n.js en: {sorted(missing_en)}"




def test_cache_setting_is_only_in_the_settings_window():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    assert html.count('data-i18n="toggle_auto_clear_cache_title"') == 1
    assert "setting-auto-clear-cache" not in html + "".join(
        p.read_text(encoding="utf-8") for p in (STATIC_DIR / "js").rglob("*.js")
    )


def test_every_search_detail_has_a_progress_hint():
    """Standard offers better results; the slower profiles offer more speed. Each text names its profile."""
    from core.config import FACE_SEARCH_SIZES

    for block in _parse_i18n_blocks():
        for key in ("progress_hint_better", "progress_hint_faster", *(f"progress_hint_{d}" for d in FACE_SEARCH_SIZES)):
            assert re.search(rf"^\s*{key}: ", block, re.M), key
