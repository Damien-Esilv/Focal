/* Focal — Automatic GitHub Releases Update Notifier & Copyable Command */
(() => {
  const FA = window.FocalApp;
  const { $, state, showToast } = FA;
  const { t } = window.I18N;
  const { request: api } = window.FFApi;

  const DISMISS_STORAGE_KEY = "focal_dismissed_update_version";
  let copyResetTimer = null;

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

  function renderUpdateWidget() {
    renderAppVersion();
    const widget = $("update-widget");
    if (!widget) return;
    const info = state.updateInfo;
    if (!info || !info.available || !info.latest_version) {
      widget.classList.add("hidden");
      return;
    }
    if (getDismissedVersion() === info.latest_version) {
      widget.classList.add("hidden");
      return;
    }

    const versionEl = $("update-widget-version");
    const descEl = $("update-widget-desc");
    const notesEl = $("update-widget-notes");
    const cmdEl = $("update-command-text");
    const hintEl = $("update-cmd-hint");
    const linkEl = $("update-release-link");

    if (versionEl) {
      versionEl.textContent = `v${info.current_version} → v${info.latest_version}`;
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
        notesEl.textContent = notes;
        notesEl.classList.remove("hidden");
      } else {
        notesEl.textContent = "";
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

  function bindUpdaterHandlers() {
    const toggleBtn = $("btn-update-toggle");
    const dismissBtn = $("btn-update-dismiss");
    const copyBtn = $("btn-copy-update-cmd");
    const checkBtn = $("btn-check-updates");

    if (toggleBtn) {
      toggleBtn.addEventListener("click", () => setUpdateExpanded(!state.updateExpanded));
    }
    if (dismissBtn) {
      dismissBtn.addEventListener("click", () => {
        if (state.updateInfo && state.updateInfo.latest_version) {
          setDismissedVersion(state.updateInfo.latest_version);
        }
        const widget = $("update-widget");
        if (widget) widget.classList.add("hidden");
      });
    }
    if (copyBtn) {
      copyBtn.addEventListener("click", copyUpdateCommand);
    }
    if (checkBtn) {
      checkBtn.addEventListener("click", () => checkForUpdates({ manual: true }));
    }
  }

  FA.bindUpdaterHandlers = bindUpdaterHandlers;
  FA.checkForUpdates = checkForUpdates;
  FA.renderUpdateWidget = renderUpdateWidget;
})();
