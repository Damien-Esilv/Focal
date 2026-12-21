/* Focal — Automatic GitHub Releases Update Notifier & Copyable Command */
(() => {
  const FA = window.FocalApp;
  const { $, state, showToast } = FA;
  const { t } = window.I18N;
  const { request: api } = window.FFApi;

  const DISMISS_STORAGE_KEY = "focal_dismissed_update_version";
  let copyResetTimer = null;
  let tauriInstalling = false;

  function isTauriApp() {
    return Boolean(window.__TAURI__ && window.__TAURI__.core && typeof window.__TAURI__.core.invoke === "function");
  }

  function getDismissedVersion() {
    try {
      return sessionStorage.getItem(DISMISS_STORAGE_KEY) || "";
    } catch {
      return "";
    }
  }

  function setDismissedVersion(version) {
    try {
      if (version) {
        sessionStorage.setItem(DISMISS_STORAGE_KEY, version);
      } else {
        sessionStorage.removeItem(DISMISS_STORAGE_KEY);
      }
    } catch {}
  }

  function renderAppVersion() {
    const el = $("drawer-app-version");
    if (!el) return;
    el.textContent = state.appVersion ? t("update_version_label", { version: state.appVersion }) : "";
  }

  function setUpdateExpanded(expanded) {
    state.updateExpanded = Boolean(expanded);
    const widget = $("update-widget");
    const body = $("update-widget-body");
    const trigger = $("btn-update-toggle");
    if (!widget || !body || !trigger) return;
    widget.classList.toggle("is-expanded", state.updateExpanded);
    body.classList.toggle("hidden", !state.updateExpanded);
    trigger.setAttribute("aria-expanded", String(state.updateExpanded));
  }

  function renderInlineMarkdown(escapedLine) {
    return escapedLine
      .replace(/`([^`]+)`/g, '<code class="md-inline-code">$1</code>')
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>");
  }

  function renderReleaseMarkdown(rawMd) {
    const esc = window.FFComponents.escapeHtml;
    const lines = String(rawMd || "").replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let inList = false;
    let inCode = false;
    let codeBuf = [];

    const closeList = () => {
      if (inList) {
        out.push("</ul>");
        inList = false;
      }
    };

    for (const rawLine of lines) {
      const trimmed = rawLine.trim();
      if (trimmed.startsWith("```")) {
        closeList();
        if (inCode) {
          out.push(`<pre class="md-code-block"><code>${esc(codeBuf.join("\n"))}</code></pre>`);
          codeBuf = [];
          inCode = false;
        } else {
          inCode = true;
          codeBuf = [];
        }
        continue;
      }
      if (inCode) {
        codeBuf.push(rawLine);
        continue;
      }
      if (!trimmed) {
        closeList();
        continue;
      }
      const hMatch = trimmed.match(/^#{1,4}\s+(.+)$/);
      if (hMatch) {
        closeList();
        out.push(`<h4 class="md-heading">${renderInlineMarkdown(esc(hMatch[1]))}</h4>`);
        continue;
      }
      const liMatch = trimmed.match(/^[-*]\s+(.+)$/);
      if (liMatch) {
        if (!inList) {
          out.push('<ul class="md-list">');
          inList = true;
        }
        out.push(`<li>${renderInlineMarkdown(esc(liMatch[1]))}</li>`);
        continue;
      }
      const qMatch = trimmed.match(/^>\s*(.+)$/);
      if (qMatch) {
        closeList();
        out.push(`<blockquote class="md-quote">${renderInlineMarkdown(esc(qMatch[1]))}</blockquote>`);
        continue;
      }
      closeList();
      out.push(`<p class="md-para">${renderInlineMarkdown(esc(trimmed))}</p>`);
    }
    if (inCode && codeBuf.length) {
      out.push(`<pre class="md-code-block"><code>${esc(codeBuf.join("\n"))}</code></pre>`);
    }
    closeList();
    return out.join("");
  }

  function renderUpdateWidget() {
    renderAppVersion();
    const widget = $("update-widget");
    if (!widget) return;
    const info = state.updateInfo;
    const hasAppUpdate = Boolean(
      info && info.available && info.latest_version && getDismissedVersion() !== info.latest_version
    );
    const rt = state.runtimeStatus;
    const recPack = rt && rt.recommended_pack ? rt.recommended_pack : null;
    const hasRuntimePrompt = Boolean(rt && rt.show_prompt && recPack);

    if (!hasAppUpdate && !hasRuntimePrompt) {
      widget.classList.add("hidden");
      return;
    }

    const appSection = $("update-app-section");
    const rtSection = $("update-runtime-section");
    if (appSection) appSection.classList.toggle("hidden", !hasAppUpdate);
    if (rtSection) {
      rtSection.classList.toggle("hidden", !hasRuntimePrompt);
      rtSection.classList.toggle("has-divider", hasAppUpdate && hasRuntimePrompt);
    }

    const pillLabelEl = $("update-pill-label");
    const versionEl = $("update-widget-version");
    const popVersionsEl = $("update-popover-versions");
    const descEl = $("update-widget-desc");
    const notesEl = $("update-widget-notes");
    const cmdEl = $("update-command-text");
    const hintEl = $("update-cmd-hint");
    const linkEl = $("update-release-link");
    const tauriBlock = $("update-tauri-block");
    const cmdBlock = $("update-cmd-block");

    const inDesktopApp = isTauriApp();
    if (hasAppUpdate) {
      if (tauriBlock) tauriBlock.classList.toggle("hidden", !inDesktopApp);
      if (cmdBlock) cmdBlock.classList.toggle("hidden", inDesktopApp);

      if (pillLabelEl) {
        pillLabelEl.textContent = inDesktopApp ? t("btn_install_restart") : t("update_badge_title");
      }
      if (versionEl) {
        versionEl.textContent = `v${info.latest_version}`;
      }
      if (popVersionsEl) {
        popVersionsEl.textContent = `v${info.current_version} → v${info.latest_version}`;
      }
      if (descEl) {
        descEl.textContent = t("update_desc_versions", {
          latest: `v${info.latest_version}`,
          current: `v${info.current_version}`,
        });
      }
      if (notesEl) {
        const notes = String(info.notes || "").trim();
        if (notes) {
          notesEl.innerHTML = renderReleaseMarkdown(notes);
          notesEl.classList.remove("hidden");
        } else {
          notesEl.innerHTML = "";
          notesEl.classList.add("hidden");
        }
      }
      if (cmdEl) {
        cmdEl.textContent = info.update_command || "";
      }
      if (hintEl) {
        hintEl.textContent = info.is_git_repo ? t("update_hint_git") : t("update_hint_zip");
      }
      if (linkEl && info.release_url) {
        linkEl.href = info.release_url;
      }
    } else if (hasRuntimePrompt) {
      if (pillLabelEl) pillLabelEl.textContent = t("runtime_pill_label");
      if (versionEl) versionEl.textContent = recPack.short_label || "";
    }

    if (hasRuntimePrompt) {
      const rtPackEl = $("runtime-prompt-pack");
      const rtDescEl = $("runtime-prompt-desc");
      if (rtPackEl) {
        rtPackEl.textContent = `${recPack.provider_label || recPack.short_label} · ~${Number(recPack.estimated_mb || 0).toFixed(0)} ${t("unit_mb")}`;
      }
      if (rtDescEl) {
        rtDescEl.textContent = t("runtime_prompt_desc", {
          gpu: rt.gpu_name || rt.active_label || rt.os_name,
          pack: recPack.provider_label || recPack.short_label,
          mb: Number(recPack.estimated_mb || 0).toFixed(0),
        });
      }
    }

    setUpdateExpanded(state.updateExpanded);
    widget.classList.remove("hidden");
  }

  async function copyUpdateCommand() {
    const cmd = (state.updateInfo && state.updateInfo.update_command) || "";
    if (!cmd) return;
    let copied = false;
    try {
      if (navigator.clipboard && navigator.clipboard.writeText) {
        await navigator.clipboard.writeText(cmd);
        copied = true;
      }
    } catch {
      copied = false;
    }
    if (!copied) {
      try {
        const ta = document.createElement("textarea");
        ta.value = cmd;
        ta.setAttribute("readonly", "");
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        copied = document.execCommand("copy");
        document.body.removeChild(ta);
      } catch {
        copied = false;
      }
    }

    const labelEl = $("btn-copy-update-cmd-label");
    if (copied) {
      showToast(t("update_toast_copied"));
      if (labelEl) {
        labelEl.textContent = t("btn_copied");
        clearTimeout(copyResetTimer);
        copyResetTimer = setTimeout(() => {
          if (labelEl) labelEl.textContent = t("btn_copy");
        }, 1800);
      }
    } else {
      showToast(t("update_toast_copy_fail"), true);
    }
  }

  async function checkForUpdates({ manual = false } = {}) {
    const checkBtn = $("btn-check-updates");
    if (manual && checkBtn) {
      checkBtn.disabled = true;
      checkBtn.textContent = t("update_checking");
    }
    try {
      const qs = manual ? "?force=true" : "";
      const info = await api(`/api/update-check${qs}`);
      if (info && info.current_version && !state.appVersion) {
        state.appVersion = info.current_version;
      }
      state.updateInfo = info;
      if (manual) {
        setDismissedVersion("");
        if (info && info.available) {
          state.updateExpanded = true;
          FA.setDrawerOpen(false);
        } else if (info && info.checked) {
          showToast(t("update_up_to_date", { version: (info && info.current_version) || state.appVersion || "" }));
        } else {
          showToast(t("update_check_failed"), true);
        }
      }
      renderUpdateWidget();
    } catch {
      if (manual) showToast(t("update_check_failed"), true);
    } finally {
      if (manual && checkBtn) {
        checkBtn.disabled = false;
        checkBtn.textContent = t("btn_check_updates");
      }
    }
  }

  async function installTauriUpdate() {
    if (!isTauriApp() || tauriInstalling) return;
    tauriInstalling = true;
    const btn = $("btn-install-update");
    const labelEl = $("btn-install-update-label");
    const progWrap = $("update-tauri-progress");
    const progFill = $("update-tauri-progress-fill");
    if (btn) btn.disabled = true;
    if (progWrap) progWrap.classList.remove("hidden");
    if (progFill) progFill.style.width = "0%";
    if (labelEl) labelEl.textContent = t("update_installing", { pct: 0 });

    let unlisten = null;
    try {
      if (window.__TAURI__.event && typeof window.__TAURI__.event.listen === "function") {
        unlisten = await window.__TAURI__.event.listen("focal-update-progress", (ev) => {
          const pct = Math.max(0, Math.min(100, Math.round((ev && ev.payload && ev.payload.percent) || 0)));
          if (progFill) progFill.style.width = `${pct}%`;
          if (labelEl) {
            labelEl.textContent = pct >= 100 ? t("update_restarting") : t("update_installing", { pct });
          }
        });
      }
      await window.__TAURI__.core.invoke("install_app_update");
    } catch (err) {
      showToast(t("update_install_failed", { detail: (err && err.message) || String(err) }), true);
      if (btn) btn.disabled = false;
      if (labelEl) labelEl.textContent = t("btn_install_restart");
      tauriInstalling = false;
    } finally {
      if (typeof unlisten === "function") {
        try {
          unlisten();
        } catch {}
      }
    }
  }

  function bindUpdaterHandlers() {
    const toggleBtn = $("btn-update-toggle");
    const dismissBtn = $("btn-update-dismiss");
    const copyBtn = $("btn-copy-update-cmd");
    const checkBtn = $("btn-check-updates");
    const installBtn = $("btn-install-update");

    if (toggleBtn) {
      toggleBtn.addEventListener("click", () => setUpdateExpanded(!state.updateExpanded));
    }
    if (dismissBtn) {
      dismissBtn.addEventListener("click", () => {
        setUpdateExpanded(false);
      });
    }
    if (copyBtn) {
      copyBtn.addEventListener("click", copyUpdateCommand);
    }
    if (installBtn) {
      installBtn.addEventListener("click", installTauriUpdate);
    }
    if (checkBtn) {
      checkBtn.addEventListener("click", () => checkForUpdates({ manual: true }));
    }
    document.addEventListener("click", (e) => {
      if (state.updateExpanded && !e.target.closest("#update-widget")) {
        setUpdateExpanded(false);
      }
    });
  }

  FA.bindUpdaterHandlers = bindUpdaterHandlers;
  FA.checkForUpdates = checkForUpdates;
  FA.renderUpdateWidget = renderUpdateWidget;
  FA.setUpdateExpanded = setUpdateExpanded;
})();
