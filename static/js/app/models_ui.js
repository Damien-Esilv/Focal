/* Focal — Settings & AI Model Manager Modal + Background Downloader */
(() => {
  const FA = window.FocalApp;
  const { $, state, showToast, activeEvent, syncScrollLock, setDrawerOpen } = FA;
  const { t } = window.I18N;
  const { request: api } = window.FFApi;

  function modelDisplayMeta(id) {
    if (id === "human_buffalo_l") {
      return { name: t("model_name_human"), desc: t("model_desc_human"), metrics: "" };
    }
    if (id === "pet_detector") {
      return { name: t("model_name_pet_det"), desc: t("model_desc_pet_det"), metrics: "" };
    }
    if (id === "pet_reid_base") {
      return { name: t("model_name_pet_base"), desc: t("model_desc_pet_base"), metrics: t("model_metrics_pet_base") };
    }
    return { name: t("model_name_pet_small"), desc: t("model_desc_pet_small"), metrics: t("model_metrics_pet_small") };
  }

  function renderModelDownloadWidget(snap) {
    state.activeModelDlTask = snap;
    const widget = $("model-download-widget");
    if (!snap) {
      widget.classList.add("hidden");
      return;
    }
    widget.classList.remove("hidden");
    const kickerEl = $("model-dl-kicker");
    if (kickerEl) kickerEl.textContent = t("model_dl_kicker");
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
        ? t("model_dl_done")
        : snap.status === "error"
          ? t("model_dl_error")
          : snap.status === "cancelled"
            ? t("model_dl_cancelled")
            : t("model_dl_running");

    const items = Array.isArray(snap.items) ? snap.items : [];
    const showOverallBar = items.length > 1;
    if (overallTrack) overallTrack.classList.toggle("hidden", !showOverallBar);
    pctEl.textContent = `${Number(snap.overall_percent || 0).toFixed(0)} %`;
    fillEl.style.width = `${Math.max(0, Math.min(100, Number(snap.overall_percent || 0)))}%`;

    itemsEl.innerHTML = "";
    for (const it of items) {
      const meta = modelDisplayMeta(it.id);
      const row = document.createElement("div");
      row.className = "model-dl-row";
      row.innerHTML = `
        <div class="model-dl-row-top">
          <span>${window.FFComponents.escapeHtml(meta.name)}</span>
          <span>${Number(it.downloaded_mb || 0).toFixed(1)} / ${Number(it.total_mb || 0).toFixed(1)} ${window.FFComponents.escapeHtml(t("unit_mb"))}</span>
        </div>
        <div class="model-progress-track">
          <div class="model-progress-fill" style="width: ${Math.max(0, Math.min(100, Number(it.percent || 0)))}%"></div>
        </div>
      `;
      itemsEl.appendChild(row);
    }
  }

  function attachModelDownloadStream(taskId) {
    if (state.modelDownloadSource) {
      state.modelDownloadSource.close();
      state.modelDownloadSource = null;
    }
    const es = new EventSource(`/api/models/stream/${taskId}`);
    state.modelDownloadSource = es;
    es.onmessage = async (event) => {
      const snap = JSON.parse(event.data);
      renderModelDownloadWidget(snap);
      if (state.modelsStatus && state.modelsStatus.models) {
        const itemMap = new Map((snap.items || []).map((i) => [i.id, i]));
        state.modelsStatus.models.forEach((m) => {
          if (itemMap.has(m.id)) {
            const dl = itemMap.get(m.id);
            m.downloading = dl.status === "pending" || dl.status === "downloading";
            m.download_state = dl;
            if (dl.status === "completed") {
              m.installed = true;
              m.disk_mb = dl.total_mb;
            }
          }
        });
        if (!$("settings-modal").classList.contains("hidden")) renderSettingsModal();
        if (FA.renderPetSensitivityState) FA.renderPetSensitivityState();
        if (FA.syncNewPetModelGate) FA.syncNewPetModelGate();
      }

      if (["completed", "cancelled", "error"].includes(snap.status)) {
        es.close();
        state.modelDownloadSource = null;
        if (snap.status === "completed") {
          const ev = activeEvent();
          const selIds = (ev && ev.selected_person_ids) || [];
          await api("/api/people/analyze-pending", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ person_ids: selIds }),
          }).catch(() => {});
          await Promise.all([FA.refreshPeopleOnly(), refreshModelsStatus()]);
          showToast(t("model_dl_done"));
          setTimeout(() => {
            if (state.activeModelDlTask && state.activeModelDlTask.task_id === taskId && state.activeModelDlTask.status === "completed") {
              $("model-download-widget").classList.add("hidden");
            }
          }, 3500);
        } else if (snap.status === "error") {
          showToast(snap.error || t("model_dl_error"), true);
        }
      }
    };
    es.onerror = () => {
      es.close();
      state.modelDownloadSource = null;
    };
  }

  async function refreshModelsStatus() {
    state.modelsStatus = await api("/api/models");
    if (!$("settings-modal").classList.contains("hidden")) {
      renderSettingsModal();
    }
    if (FA.renderPetSensitivityState) FA.renderPetSensitivityState();
    if (FA.syncNewPetModelGate) FA.syncNewPetModelGate();
    return state.modelsStatus;
  }

  async function downloadPetModels() {
    const data = state.modelsStatus || (await refreshModelsStatus());
    const models = (data && Array.isArray(data.models)) ? data.models : [];
    const activeVariant = (data && data.active_pet_variant) || "base";
    const reidId = activeVariant === "small" ? "pet_reid_megadescriptor_small" : "pet_reid_megadescriptor_base";
    const wanted = ["pet_detector", reidId].filter((id) => {
      const m = models.find((item) => item.id === id);
      return !m || (!m.installed && !m.downloading);
    });
    if (!wanted.length) {
      await refreshModelsStatus();
      return;
    }
    await triggerModelDownload(wanted);
  }

  async function triggerModelDownload(modelIds) {
    const res = await api("/api/models/download", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_ids: modelIds }),
    });
    if (res && res.auto_added && res.auto_added.includes("pet_detector")) {
      state.autoBundleNotice = true;
      showToast(t("toast_auto_added_detector"));
    }
    if (res && res.started && res.task && res.task.task_id) {
      renderModelDownloadWidget(res.task);
      attachModelDownloadStream(res.task.task_id);
    }
    await refreshModelsStatus();
  }

  function renderCachedEventsSection() {
    const cacheListEl = $("settings-cached-events-list");
    const cacheTotalEl = $("settings-cache-total");
    const clearAllBtn = $("btn-clear-all-caches");
    if (!cacheListEl) return;

    const cachedEvents = (state.events || []).filter((ev) => {
      const cs = ev.cache_stats || {};
      return Boolean((cs.size_mb && cs.size_mb > 0) || (cs.cached_photos && cs.cached_photos > 0) || cs.has_embeddings);
    });
    const totalCacheMb = cachedEvents.reduce((acc, ev) => acc + Number((ev.cache_stats && ev.cache_stats.size_mb) || 0), 0);
    if (cacheTotalEl) {
      cacheTotalEl.textContent = t("settings_cache_total_mb", { mb: totalCacheMb.toFixed(1) });
    }
    if (clearAllBtn) {
      clearAllBtn.disabled = cachedEvents.length === 0;
    }

    cacheListEl.innerHTML = "";
    if (!cachedEvents.length) {
      cacheListEl.innerHTML = `<p class="settings-cached-empty">${window.FFComponents.escapeHtml(t("settings_no_cached_events"))}</p>`;
      return;
    }

    for (const ev of cachedEvents) {
      const cs = ev.cache_stats || {};
      const row = document.createElement("div");
      row.className = "settings-cached-row";
      row.innerHTML = `
        <div class="settings-cached-info">
          <span class="settings-cached-name">${window.FFComponents.escapeHtml(ev.name)}</span>
          <span class="settings-cached-meta">${window.FFComponents.escapeHtml(t("settings_cached_event_meta", { photos: cs.cached_photos || 0, mb: Number(cs.size_mb || 0).toFixed(1) }))}</span>
          ${ev.keep_cache ? `<span class="settings-cached-kept">${window.FFComponents.escapeHtml(t("settings_cache_kept"))}</span>` : ""}
        </div>
        <div class="settings-cached-actions">
          <button type="button" class="btn-outline-light settings-action-btn settings-keep-btn" aria-pressed="${ev.keep_cache ? "true" : "false"}" title="${window.FFComponents.escapeHtml(t("title_keep_cache"))}">${window.FFComponents.escapeHtml(t(ev.keep_cache ? "btn_cache_kept" : "btn_keep_cache"))}</button>
          <button type="button" class="btn-danger-light settings-action-btn settings-clear-btn">${window.FFComponents.escapeHtml(t("btn_clear_one_cache"))}</button>
        </div>
      `;
      row.querySelector(".settings-keep-btn").addEventListener("click", async () => {
        try {
          await api(`/api/events/${ev.id}`, {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ keep_cache: !ev.keep_cache }),
          });
          ev.keep_cache = !ev.keep_cache;
          renderCachedEventsSection();
          showToast(t("toast_settings_saved"));
        } catch (err) {
          showToast(err.message, true);
        }
      });
      row.querySelector(".settings-clear-btn").addEventListener("click", async () => {
        if (!(await FA.confirmDialog(t("confirm_clear_cache")))) return;
        await api(`/api/events/${ev.id}/cache`, { method: "DELETE" });
        await FA.refreshAll();
        renderCachedEventsSection();
        showToast(t("toast_cache_cleared"));
      });
      cacheListEl.appendChild(row);
    }
  }

  function buildModelCard(m, activeVariant) {
    const meta = modelDisplayMeta(m.id);
    const isVariant = m.category === "pet_reid";
    const isActiveVar = isVariant && m.variant === activeVariant;
    const dl = m.download_state;
    const isDl = Boolean(m.downloading && dl);

    const statusText = isDl
      ? t("model_status_downloading", { pct: Number(dl.percent || 0).toFixed(0) })
      : m.installed
        ? t("model_status_installed", { mb: Number(m.disk_mb || m.estimated_mb).toFixed(1) })
        : t("model_status_missing");
    const sizeText = `~${Number(m.estimated_mb).toFixed(0)} ${t("unit_mb")}`;

    const card = document.createElement("div");
    card.className = "model-item-card" + (m.installed && isActiveVar ? " is-active-variant" : "");
    const sizeBadgeHtml = m.installed
      ? ""
      : `<span class="model-size-badge">${window.FFComponents.escapeHtml(sizeText)}</span>`;
    card.innerHTML = `
      <div class="model-item-head">
        <div>
          <div class="model-item-title-row">
            <span class="model-item-name">${window.FFComponents.escapeHtml(meta.name)}</span>
            ${sizeBadgeHtml}
            <span class="model-status-badge${m.installed ? " is-installed" : ""}">${window.FFComponents.escapeHtml(statusText)}</span>
          </div>
          <p class="model-item-desc">${window.FFComponents.escapeHtml(meta.desc)}</p>
          ${meta.metrics ? `<p class="model-item-metrics">${window.FFComponents.escapeHtml(meta.metrics)}</p>` : ""}
        </div>
        <div class="model-item-actions"></div>
      </div>
      ${isDl ? `<div class="model-progress-track"><div class="model-progress-fill" style="width:${Number(dl.percent || 0)}%"></div></div>` : ""}
    `;

    const actions = card.querySelector(".model-item-actions");
    if (isVariant && m.installed) {
      if (isActiveVar) {
        const badge = document.createElement("span");
        badge.className = "model-active-pill";
        badge.textContent = t("badge_active_variant");
        actions.appendChild(badge);
      } else {
        const useBtn = document.createElement("button");
        useBtn.type = "button";
        useBtn.className = "btn-outline-light settings-action-btn";
        useBtn.textContent = t("btn_use_variant");
        useBtn.addEventListener("click", async () => {
          await api("/api/settings", {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ pet_reid_variant: m.variant }),
          });
          showToast(t("toast_variant_updated", { variant: m.variant }));
          await refreshModelsStatus();
        });
        actions.appendChild(useBtn);
      }
    }

    if (!m.installed && !isDl) {
      const dlBtn = document.createElement("button");
      dlBtn.type = "button";
      dlBtn.className = "btn-wipe btn-wipe-red settings-action-btn";
      dlBtn.innerHTML = `<span class="btn-label">${window.FFComponents.escapeHtml(t("btn_download_model"))}</span>`;
      dlBtn.addEventListener("click", () => triggerModelDownload([m.id]));
      actions.appendChild(dlBtn);
    }

    if (m.installed && !isDl) {
      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "btn-danger-light settings-action-btn";
      delBtn.textContent = t("btn_delete_model");
      delBtn.addEventListener("click", async () => {
        if (!(await FA.confirmDialog(t("confirm_delete_model")))) return;
        try {
          const res = await api(`/api/models/${encodeURIComponent(m.id)}`, { method: "DELETE" });
          state.modelsStatus = res.models;
          renderSettingsModal();
          if (FA.renderPetSensitivityState) FA.renderPetSensitivityState();
          if (FA.syncNewPetModelGate) FA.syncNewPetModelGate();
          showToast(t("toast_model_deleted", { mb: Number(m.disk_mb || m.estimated_mb).toFixed(1) }));
        } catch (err) {
          showToast(err.message, true);
        }
      });
      actions.appendChild(delBtn);
    }

    return card;
  }

  function shortenGpuName(name) {
    let clean = String(name || "").trim();
    clean = clean
      .replace(/^NVIDIA\s+GeForce\s+/i, "")
      .replace(/^NVIDIA\s+/i, "")
      .replace(/^AMD\s+Radeon(?:\(TM\))?\s+/i, "Radeon ")
      .replace(/^Intel\(R\)\s+/i, "Intel ")
      .replace(/\s+Laptop\s+GPU$/i, "")
      .trim();
    if (clean.length > 26) {
      clean = `${clean.slice(0, 25).trim()}…`;
    }
    return clean;
  }

  function renderHardwareBadge() {
    const el = $("settings-hw-badge");
    const st = state.lastModelStatus;
    if (!el || !st) {
      if (el) el.classList.add("hidden");
      return;
    }
    const hw = st.hardware || {};
    const prov = st.active_provider || "";
    const label = st.active_label || hw.primary_label || "";
    if (prov === "CPUExecutionProvider") {
      el.textContent = t("settings_hw_cpu", { cores: hw.physical_cores || hw.cpu_cores || 1 });
    } else if (hw.gpu_name) {
      el.textContent = t("settings_hw_gpu", { provider: label, gpu: shortenGpuName(hw.gpu_name) });
    } else if (label) {
      el.textContent = t("settings_hw_provider", { provider: label });
    } else {
      el.classList.add("hidden");
      return;
    }
    el.title = hw.summary || label;
    el.classList.remove("hidden");
  }

  function renderSettingsModal() {
    renderCachedEventsSection();
    renderHardwareBadge();
    if (FA.renderRuntimeSection) FA.renderRuntimeSection();

    const data = state.modelsStatus;
    const container = $("settings-models-list");
    const totalEl = $("settings-models-total");
    const noteEl = $("settings-auto-bundle-note");
    if (!data || !container) return;

    totalEl.textContent = t("settings_total_mb", { mb: Number(data.total_installed_mb || 0).toFixed(1) });
    if (state.autoBundleNotice) {
      noteEl.textContent = t("toast_auto_added_detector");
      noteEl.classList.remove("hidden");
    } else {
      noteEl.classList.add("hidden");
    }

    const activeVariant = data.active_pet_variant || "base";
    const humanModels = data.models.filter((m) => m.category === "human");
    const petDetModels = data.models.filter((m) => m.category === "pet_detection");
    const petReidModels = data.models.filter((m) => m.category === "pet_reid");

    container.innerHTML = "";

    const humanGroup = document.createElement("div");
    humanGroup.className = "settings-model-group";
    humanGroup.innerHTML = `<span class="settings-group-label">${window.FFComponents.escapeHtml(t("settings_group_human"))}</span>`;
    for (const m of humanModels) {
      humanGroup.appendChild(buildModelCard(m, activeVariant));
    }
    container.appendChild(humanGroup);

    const petGroup = document.createElement("div");
    petGroup.dataset.modelGroup = "pet";
    petGroup.className = "settings-model-group";
    petGroup.innerHTML = `<span class="settings-group-label">${window.FFComponents.escapeHtml(t("settings_group_pets"))}</span>`;
    for (const m of petDetModels) {
      petGroup.appendChild(buildModelCard(m, activeVariant));
    }

    const subcat = document.createElement("div");
    subcat.className = "settings-subcategory";
    subcat.innerHTML = `
      <div class="settings-subcat-head">
        <span class="settings-subcat-label">${window.FFComponents.escapeHtml(t("settings_subcat_pet_reid"))}</span>
        <p class="settings-subcat-desc">${window.FFComponents.escapeHtml(t("settings_subcat_pet_reid_desc"))}</p>
      </div>
      <div class="settings-subcat-grid"></div>
    `;
    const subGrid = subcat.querySelector(".settings-subcat-grid");
    for (const m of petReidModels) {
      subGrid.appendChild(buildModelCard(m, activeVariant));
    }
    petGroup.appendChild(subcat);
    container.appendChild(petGroup);
  }

  function showFaceDetailSetting() {
    $("settings-face-detail-section").scrollIntoView({ block: "center" });
    $("setting-face-detail").focus({ preventScroll: true });
  }

  async function openSettingsModal(opts = {}) {
    setDrawerOpen(false);
    state.autoBundleNotice = false;
    $("settings-modal").classList.remove("hidden");
    syncScrollLock();
    // At once, then again below: the lists loaded above the setting move it
    if (opts.scrollTo === "face-detail") showFaceDetailSetting();
    const [, status] = await Promise.all([
      refreshModelsStatus(),
      api("/api/status").catch(() => null),
      FA.refreshRuntimeStatus ? FA.refreshRuntimeStatus() : Promise.resolve(null),
    ]);
    if (status && status.model && FA.updateModelStatus) {
      FA.updateModelStatus(status.model);
      renderHardwareBadge();
    }
    if (opts && opts.scrollTo === "pet") {
      requestAnimationFrame(() => {
        const petEl = document.querySelector('#settings-models-list [data-model-group="pet"]');
        if (petEl) petEl.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    } else if (opts && opts.scrollTo === "hardware") {
      requestAnimationFrame(() => {
        const hwEl = $("settings-hardware-section");
        if (hwEl) hwEl.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    } else if (opts && opts.scrollTo === "face-detail") {
      requestAnimationFrame(showFaceDetailSetting);
    }
  }

  function closeSettingsModal() {
    $("settings-modal").classList.add("hidden");
    syncScrollLock();
  }

  async function setFaceDetailSetting(detail) {
    try {
      await api("/api/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ face_search_detail: detail }),
      });
      showToast(t("toast_face_detail_saved"));
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function setAutoClearCacheSetting(enabled) {
    $("modal-auto-clear-cache").checked = enabled;
    try {
      await api("/api/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ auto_clear_cache_on_exit: enabled }),
      });
      showToast(t("toast_settings_saved"));
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function bindModelsHandlers() {
    $("btn-open-settings").addEventListener("click", openSettingsModal);
    $("settings-modal-close").addEventListener("click", closeSettingsModal);
    $("settings-modal-backdrop").addEventListener("click", closeSettingsModal);
    $("btn-clear-all-caches").addEventListener("click", async () => {
      if (!(await FA.confirmDialog(t("confirm_clear_all_caches")))) return;
      await api("/api/cache", { method: "DELETE" });
      await FA.refreshAll();
      renderCachedEventsSection();
      showToast(t("toast_all_caches_cleared"));
    });
    $("modal-auto-clear-cache").addEventListener("change", () => setAutoClearCacheSetting($("modal-auto-clear-cache").checked));
    $("setting-face-detail").addEventListener("change", () => setFaceDetailSetting($("setting-face-detail").value));
    $("btn-progress-hint").addEventListener("click", () => {
      const closed = $("progress-hint-body").classList.toggle("hidden");
      $("btn-progress-hint").setAttribute("aria-expanded", String(!closed));
    });
    $("btn-progress-detail").addEventListener("click", () => openSettingsModal({ scrollTo: "face-detail" }));
    $("btn-cancel-model-dl").addEventListener("click", async () => {
      if (state.activeRuntimeDlTask && state.activeRuntimeDlTask.status === "running" && state.activeRuntimeDlTask.task_id) {
        await api(`/api/runtimes/download/${state.activeRuntimeDlTask.task_id}/cancel`, { method: "POST" }).catch(() => {});
        return;
      }
      if (state.activeModelDlTask && state.activeModelDlTask.task_id) {
        await api(`/api/models/download/${state.activeModelDlTask.task_id}/cancel`, { method: "POST" }).catch(() => {});
      }
    });
    $("btn-dismiss-model-dl").addEventListener("click", () => {
      $("model-download-widget").classList.add("hidden");
    });
  }

  Object.assign(FA, {
    renderModelDownloadWidget,
    attachModelDownloadStream,
    refreshModelsStatus,
    downloadPetModels,
    openSettingsModal,
    renderSettingsModal,
    closeSettingsModal,
    bindModelsHandlers,
  });
})();
