/* Focal — On-Demand Hardware Runtime Packs UI, Scanner & SSE Downloader */
(() => {
  const FA = window.FocalApp;
  const { $, state, showToast } = FA;
  const { t } = window.I18N;
  const { request: api } = window.FFApi;

  function isTauriApp() {
    return Boolean(window.__TAURI__ && window.__TAURI__.core && typeof window.__TAURI__.core.invoke === "function");
  }

  function isWorkInProgress() {
    const modelRunning = Boolean(state.activeModelDlTask && state.activeModelDlTask.status === "running");
    return Boolean(state.activeJobId || modelRunning);
  }

  function packDisplayMeta(packId) {
    if (packId === "win_openvino" || packId === "linux_openvino") {
      return { name: t("runtime_name_openvino"), desc: t("runtime_desc_openvino") };
    }
    if (packId === "win_cuda12" || packId === "linux_cuda12") {
      return { name: t("runtime_name_cuda12"), desc: t("runtime_desc_cuda12") };
    }
    if (packId === "linux_rocm") {
      return { name: t("runtime_name_rocm"), desc: t("runtime_desc_rocm") };
    }
    return { name: packId, desc: "" };
  }

  function stageLabel(stage) {
    if (stage === "resolving") return t("runtime_stage_resolving");
    if (stage === "verifying") return t("runtime_stage_verifying");
    if (stage === "extracting") return t("runtime_stage_extracting");
    if (stage === "probing") return t("runtime_stage_probing");
    return t("runtime_stage_downloading");
  }

  async function restartServerForRuntime() {
    if (!isTauriApp()) {
      showToast(t("runtime_activated_restart_browser"), false, { dismissible: true });
      return;
    }
    showToast(t("runtime_activated_restarting"));
    setTimeout(async () => {
      try {
        await window.__TAURI__.core.invoke("restart_local_server");
      } catch {
        showToast(t("runtime_activated_restart_browser"), true, { dismissible: true });
      }
    }, 600);
  }

  function notifyActivationReady() {
    if (!isTauriApp()) {
      showToast(t("runtime_activated_restart_browser"), false, { dismissible: true });
      return;
    }
    if (isWorkInProgress()) {
      showToast(t("runtime_activated_deferred_busy"), false, {
        dismissible: true,
        actionLabel: t("btn_restart_now"),
        onAction: () => restartServerForRuntime(),
      });
      return;
    }
    restartServerForRuntime();
  }

  function renderRuntimeDownloadWidget(snap) {
    state.activeRuntimeDlTask = snap;
    const widget = $("model-download-widget");
    if (!widget) return;
    if (!snap) {
      if (!state.activeModelDlTask || state.activeModelDlTask.status !== "running") {
        widget.classList.add("hidden");
      }
      return;
    }
    widget.classList.remove("hidden");
    const kickerEl = $("model-dl-kicker");
    if (kickerEl) kickerEl.textContent = t("runtime_dl_kicker");
    const titleEl = $("model-dl-title");
    const pctEl = $("model-dl-overall-text");
    const overallTrack = $("model-dl-overall-track");
    const fillEl = $("model-dl-overall-fill");
    const itemsEl = $("model-dl-items");
    const cancelBtn = $("btn-cancel-model-dl");
    const dismissBtn = $("btn-dismiss-model-dl");

    const running = snap.status === "running";
    cancelBtn.classList.toggle("hidden", !running);
    dismissBtn.classList.toggle("hidden", running);
    titleEl.textContent =
      snap.status === "completed"
        ? t("runtime_dl_done")
        : snap.status === "error"
          ? t("runtime_dl_error")
          : snap.status === "cancelled"
            ? t("runtime_dl_cancelled")
            : stageLabel(snap.stage);

    if (overallTrack) overallTrack.classList.add("hidden");
    pctEl.textContent = `${Number(snap.overall_percent || 0).toFixed(0)} %`;
    fillEl.style.width = `${Math.max(0, Math.min(100, Number(snap.overall_percent || 0)))}%`;

    const meta = packDisplayMeta(snap.pack_id);
    itemsEl.innerHTML = "";
    const row = document.createElement("div");
    row.className = "model-dl-row";
    row.innerHTML = `
      <div class="model-dl-row-top">
        <span>${window.FFComponents.escapeHtml(meta.name)}</span>
        <span>${Number(snap.downloaded_mb || 0).toFixed(1)} / ${Number(snap.total_mb || 0).toFixed(1)} ${window.FFComponents.escapeHtml(t("unit_mb"))}</span>
      </div>
      <div class="model-progress-track">
        <div class="model-progress-fill" style="width: ${Math.max(0, Math.min(100, Number(snap.overall_percent || 0)))}%"></div>
      </div>
    `;
    itemsEl.appendChild(row);
  }

  function attachRuntimeDownloadStream(taskId) {
    if (state.runtimeDownloadSource) {
      state.runtimeDownloadSource.close();
      state.runtimeDownloadSource = null;
    }
    const es = new EventSource(`/api/runtimes/stream/${encodeURIComponent(taskId)}`);
    state.runtimeDownloadSource = es;
    es.onmessage = async (event) => {
      const snap = JSON.parse(event.data);
      renderRuntimeDownloadWidget(snap);
      if (state.runtimeStatus && Array.isArray(state.runtimeStatus.packs)) {
        state.runtimeStatus.packs.forEach((p) => {
          if (p.id === snap.pack_id) {
            p.downloading = snap.status === "running";
            p.download_state = snap;
          }
        });
        if (!$("settings-modal").classList.contains("hidden")) renderRuntimeSection();
      }
      if (["completed", "cancelled", "error"].includes(snap.status)) {
        es.close();
        state.runtimeDownloadSource = null;
        await refreshRuntimeStatus();
        if (snap.status === "completed") {
          notifyActivationReady();
        } else if (snap.status === "error") {
          showToast(snap.error || t("runtime_dl_error"), true, { dismissible: true });
        } else if (snap.status === "cancelled") {
          showToast(t("runtime_dl_cancelled"));
        }
      }
    };
    es.onerror = () => {
      es.close();
      state.runtimeDownloadSource = null;
    };
  }

  function syncGuideHardwareTip() {
    const tipEl = $("guide-tip-hardware");
    if (!tipEl) return;
    const osName = state.runtimeStatus && state.runtimeStatus.os_name;
    const show = Boolean(osName && osName !== "macOS");
    tipEl.classList.toggle("hidden", !show);
  }

  async function refreshRuntimeStatus() {
    try {
      state.runtimeStatus = await api("/api/runtimes");
      syncGuideHardwareTip();
      if (!$("settings-modal").classList.contains("hidden")) renderRuntimeSection();
      if (FA.renderUpdateWidget) FA.renderUpdateWidget();
      return state.runtimeStatus;
    } catch {
      return state.runtimeStatus;
    }
  }

  async function scanHardwareRuntime({ markCompleted = true, silent = false } = {}) {
    const btn = $("btn-scan-hardware");
    if (btn) btn.disabled = true;
    try {
      state.runtimeStatus = await api("/api/runtimes/scan", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ mark_completed: Boolean(markCompleted) }),
      });
      renderRuntimeSection();
      if (FA.renderUpdateWidget) FA.renderUpdateWidget();
      if (!silent) {
        const rec = state.runtimeStatus && state.runtimeStatus.recommended_pack;
        if (rec && !rec.active) {
          showToast(t("runtime_scan_found", { pack: packDisplayMeta(rec.id).name }));
        } else {
          showToast(t("runtime_scan_optimal"));
        }
      }
    } catch (err) {
      if (!silent) showToast(err.message, true);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function dismissRuntimePrompt() {
    try {
      state.runtimeStatus = await api("/api/runtimes/prompt-state", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ dismissed: true }),
      });
      if (FA.renderUpdateWidget) FA.renderUpdateWidget();
    } catch {}
  }

  async function triggerRuntimeDownload(packId) {
    try {
      const res = await api("/api/runtimes/download", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ pack_id: packId }),
      });
      if (res && res.task && res.task.task_id) {
        renderRuntimeDownloadWidget(res.task);
        attachRuntimeDownloadStream(res.task.task_id);
      }
      await refreshRuntimeStatus();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function activateRuntimePack(packId) {
    try {
      const res = await api(`/api/runtimes/${encodeURIComponent(packId)}/activate`, { method: "POST" });
      if (res && res.runtimes) state.runtimeStatus = res.runtimes;
      renderRuntimeSection();
      notifyActivationReady();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function resetRuntimeToBuiltin() {
    try {
      const res = await api("/api/runtimes/reset", { method: "POST" });
      if (res && res.runtimes) state.runtimeStatus = res.runtimes;
      renderRuntimeSection();
      notifyActivationReady();
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function deleteRuntimePack(packId) {
    if (!(await FA.confirmDialog(t("confirm_delete_runtime")))) return;
    try {
      const res = await api(`/api/runtimes/${encodeURIComponent(packId)}`, { method: "DELETE" });
      if (res && res.runtimes) state.runtimeStatus = res.runtimes;
      renderRuntimeSection();
      if (res && res.pending_restart) {
        notifyActivationReady();
      } else {
        showToast(t("toast_runtime_deleted"));
      }
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function buildRuntimeCard(p) {
    const meta = packDisplayMeta(p.id);
    const esc = window.FFComponents.escapeHtml;
    const dl = p.download_state;
    const isDl = Boolean(p.downloading && dl);

    const statusText = isDl
      ? `${stageLabel(dl.stage)} · ${Number(dl.overall_percent || 0).toFixed(0)} %`
      : p.active
        ? t("runtime_status_active")
        : p.pending_activation
          ? t("runtime_status_pending_restart")
          : p.installed
            ? (p.abi_compatible ? t("model_status_installed", { mb: Number(p.disk_mb || p.estimated_mb).toFixed(1) }) : t("runtime_status_abi_mismatch"))
            : t("model_status_missing");

    const sizeBadge = p.installed
      ? ""
      : `<span class="model-size-badge">~${Number(p.estimated_mb).toFixed(0)} ${esc(t("unit_mb"))}</span>`;
    const recBadge = p.recommended
      ? `<span class="runtime-recommended-pill">${esc(t("runtime_badge_recommended"))}</span>`
      : "";

    const card = document.createElement("div");
    card.className = "model-item-card" + (p.active ? " is-active-variant" : "");
    card.innerHTML = `
      <div class="model-item-head">
        <div>
          <div class="model-item-title-row">
            <span class="model-item-name">${esc(meta.name)}</span>
            ${recBadge}
            ${sizeBadge}
            <span class="model-status-badge${p.installed || p.active ? " is-installed" : ""}">${esc(statusText)}</span>
          </div>
          <p class="model-item-desc">${esc(meta.desc)}</p>
        </div>
        <div class="model-item-actions"></div>
      </div>
      ${isDl ? `<div class="model-progress-track"><div class="model-progress-fill" style="width:${Number(dl.overall_percent || 0)}%"></div></div>` : ""}
    `;

    const actions = card.querySelector(".model-item-actions");
    if (!p.installed && !isDl) {
      const dlBtn = document.createElement("button");
      dlBtn.type = "button";
      dlBtn.className = "btn-wipe btn-wipe-red settings-action-btn";
      dlBtn.innerHTML = `<span class="btn-label">${esc(t("btn_download_model"))}</span>`;
      dlBtn.addEventListener("click", () => triggerRuntimeDownload(p.id));
      actions.appendChild(dlBtn);
    } else if (p.installed && !isDl) {
      if (p.active) {
        const pill = document.createElement("span");
        pill.className = "model-active-pill";
        pill.textContent = t("runtime_status_active");
        actions.appendChild(pill);
      } else if (p.pending_activation && isTauriApp()) {
        const restartBtn = document.createElement("button");
        restartBtn.type = "button";
        restartBtn.className = "btn-wipe btn-wipe-red settings-action-btn";
        restartBtn.innerHTML = `<span class="btn-label">${esc(t("btn_restart_now"))}</span>`;
        restartBtn.addEventListener("click", () => restartServerForRuntime());
        actions.appendChild(restartBtn);
      } else if (p.abi_compatible) {
        const actBtn = document.createElement("button");
        actBtn.type = "button";
        actBtn.className = "btn-outline-light settings-action-btn";
        actBtn.textContent = t("btn_activate_runtime");
        actBtn.addEventListener("click", () => activateRuntimePack(p.id));
        actions.appendChild(actBtn);
      } else {
        const redlBtn = document.createElement("button");
        redlBtn.type = "button";
        redlBtn.className = "btn-wipe btn-wipe-red settings-action-btn";
        redlBtn.innerHTML = `<span class="btn-label">${esc(t("btn_redownload_runtime"))}</span>`;
        redlBtn.addEventListener("click", () => triggerRuntimeDownload(p.id));
        actions.appendChild(redlBtn);
      }
      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn-danger-light settings-action-btn";
      delBtn.textContent = t("btn_delete_model");
      delBtn.addEventListener("click", () => deleteRuntimePack(p.id));
      actions.appendChild(delBtn);
    }
    return card;
  }

  function renderRuntimeSection() {
    syncGuideHardwareTip();
    const data = state.runtimeStatus;
    const summaryEl = $("settings-runtime-summary");
    const listEl = $("settings-runtimes-list");
    const noticeEl = $("settings-runtime-notice");
    if (!summaryEl || !listEl || !data) return;

    const esc = window.FFComponents.escapeHtml;
    const engineLabel = data.active_label || data.active_provider || "CPU";
    const gpuLine = data.gpu_name ? ` · ${data.gpu_name}` : "";
    const modeLabel = data.active_pack_id
      ? t("runtime_mode_pack", { pack: packDisplayMeta(data.active_pack_id).name })
      : t("runtime_mode_builtin");

    summaryEl.innerHTML = `
      <div class="runtime-summary-info">
        <span class="settings-cached-name">${esc(engineLabel)}</span>
        <span class="settings-cached-meta">${esc(`${data.os_name} ${data.arch} · ${data.physical_cores}c${gpuLine} · ${modeLabel}`)}</span>
      </div>
      <div class="runtime-summary-actions"></div>
    `;
    const sumActions = summaryEl.querySelector(".runtime-summary-actions");
    if (data.active_pack_id || data.configured_pack_id) {
      const resetBtn = document.createElement("button");
      resetBtn.type = "button";
      resetBtn.className = "btn-outline-light settings-action-btn";
      resetBtn.textContent = t("btn_reset_runtime");
      resetBtn.addEventListener("click", () => resetRuntimeToBuiltin());
      sumActions.appendChild(resetBtn);
    }

    if (noticeEl) {
      if (data.fallback_reason === "boot_crash_rollback") {
        noticeEl.textContent = t("runtime_fallback_crash");
        noticeEl.classList.remove("hidden");
      } else if (data.fallback_reason === "abi_mismatch") {
        noticeEl.textContent = t("runtime_fallback_abi");
        noticeEl.classList.remove("hidden");
      } else {
        noticeEl.classList.add("hidden");
      }
    }

    listEl.innerHTML = "";
    const packs = Array.isArray(data.packs) ? data.packs : [];
    if (!packs.length) {
      const nativeNote = document.createElement("p");
      nativeNote.className = "settings-cached-empty";
      nativeNote.textContent = t("runtime_native_optimal");
      listEl.appendChild(nativeNote);
      return;
    }
    for (const p of packs) {
      listEl.appendChild(buildRuntimeCard(p));
    }
  }

  function bindRuntimeHandlers() {
    const scanBtn = $("btn-scan-hardware");
    if (scanBtn) {
      scanBtn.addEventListener("click", () => scanHardwareRuntime({ markCompleted: true, silent: false }));
    }
    const promptOpen = $("btn-runtime-prompt-open");
    if (promptOpen) {
      promptOpen.addEventListener("click", async () => {
        if (FA.setUpdateExpanded) FA.setUpdateExpanded(false);
        await FA.openSettingsModal({ scrollTo: "hardware" });
        await scanHardwareRuntime({ markCompleted: true, silent: false });
      });
    }
    const promptDismiss = $("btn-runtime-prompt-dismiss");
    if (promptDismiss) {
      promptDismiss.addEventListener("click", () => {
        if (FA.setUpdateExpanded) FA.setUpdateExpanded(false);
        dismissRuntimePrompt();
      });
    }
    const promptIgnore = $("btn-runtime-prompt-ignore");
    if (promptIgnore) {
      promptIgnore.addEventListener("click", () => {
        if (FA.setUpdateExpanded) FA.setUpdateExpanded(false);
        dismissRuntimePrompt();
      });
    }
  }

  Object.assign(FA, {
    refreshRuntimeStatus,
    renderRuntimeSection,
    syncGuideHardwareTip,
    scanHardwareRuntime,
    attachRuntimeDownloadStream,
    dismissRuntimePrompt,
    bindRuntimeHandlers,
  });
})();
