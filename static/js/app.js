/* Focal — Wizard Bootstrapper & Global Shortcuts */
(() => {
  const FA = window.FocalApp;
  const { $, state, showToast, updateAllSliders, setServerOnline, goToStep, setDrawerOpen, updateModelStatus } = FA;
  const { t, setLang, applyStaticTranslations } = window.I18N;
  const { request: api, initHeartbeat } = window.FFApi;

  async function refreshAll() {
    const [events, people, settings] = await Promise.all([
      api("/api/events"),
      api("/api/people"),
      api("/api/settings").catch(() => ({ auto_clear_cache_on_exit: true })),
    ]);
    state.events = events;
    state.people = people;
    const autoClearEl = $("setting-auto-clear-cache");
    const modalAutoClearEl = $("modal-auto-clear-cache");
    if (settings) {
      const autoOn = settings.auto_clear_cache_on_exit !== false;
      if (autoClearEl) autoClearEl.checked = autoOn;
      if (modalAutoClearEl) modalAutoClearEl.checked = autoOn;
      $("setting-face-detail").value = settings.face_search_detail || "standard";
    }
    if (!state.activeEventId || !state.events.some((e) => e.id === state.activeEventId)) {
      state.activeEventId = state.events[0] ? state.events[0].id : null;
    }
    FA.renderEventList();
    FA.renderActiveEventForm();
    FA.renderPeople();
    if (FA.renderPetSensitivityState) FA.renderPetSensitivityState();
    if (FA.syncNewPetModelGate) FA.syncNewPetModelGate();
    await FA.loadResultsForActiveEvent();
  }

  function rerenderForLanguage() {
    applyStaticTranslations();
    setServerOnline(state.serverOnline);
    updateModelStatus(state.lastModelStatus);
    FA.renderEventList();
    FA.renderActiveEventForm();
    FA.renderPeople();
    FA.renderCacheStats();
    if (FA.renderPetSensitivityState) FA.renderPetSensitivityState();
    if (FA.syncNewPetModelGate) FA.syncNewPetModelGate();
    FA.renderResults();
    FA.updateDropLabel();
    FA.renderNewPetOwners();
    if (!$("settings-modal").classList.contains("hidden")) FA.renderSettingsModal();
    if (state.activeModelDlTask) FA.renderModelDownloadWidget(state.activeModelDlTask);
    if (FA.renderUpdateWidget) FA.renderUpdateWidget();
    requestAnimationFrame(updateAllSliders);
  }

  async function handleRestartServer() {
    const btn = $("btn-restart-server");
    const lbl = $("btn-restart-server-label");
    if (btn) btn.disabled = true;
    if (lbl) lbl.textContent = t("restarting_server");
    try {
      if (window.__TAURI__ && window.__TAURI__.core && typeof window.__TAURI__.core.invoke === "function") {
        await window.__TAURI__.core.invoke("restart_local_server");
        showToast(t("restarting_server"));
        return;
      }
      // Browser mode: check if the user relaunched Focal locally and reconnect
      const st = await api("/api/status");
      if (st) {
        setServerOnline(true);
        await refreshAll();
        showToast(t("server_reconnected"));
      }
    } catch {
      showToast(t("server_restart_manual_hint"), true);
    } finally {
      if (btn) btn.disabled = false;
      if (lbl) lbl.textContent = t("btn_restart_server");
    }
  }

  function bindGlobalHandlers() {
    document.querySelectorAll("[data-goto-step]").forEach((btn) => {
      btn.addEventListener("click", () => goToStep(btn.dataset.gotoStep));
    });
    $("btn-brand-home").addEventListener("click", () => goToStep(1));

    document.querySelectorAll(".lang-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        setLang(btn.dataset.lang);
        rerenderForLanguage();
      });
    });

    const closeGuideModal = () => {
      const m = $("guide-modal");
      if (m) m.classList.add("hidden");
      FA.syncScrollLock();
    };
    const openGuideModal = () => {
      setDrawerOpen(false);
      const m = $("guide-modal");
      if (m) m.classList.remove("hidden");
      FA.syncScrollLock();
    };
    if ($("btn-open-guide")) $("btn-open-guide").addEventListener("click", openGuideModal);
    if ($("guide-modal-close")) $("guide-modal-close").addEventListener("click", closeGuideModal);
    if ($("guide-modal-backdrop")) $("guide-modal-backdrop").addEventListener("click", closeGuideModal);

    $("btn-drawer-toggle").addEventListener("click", () => setDrawerOpen(!state.drawerOpen));
    $("btn-hero-switch-event").addEventListener("click", () => {
      if (FA.createNewEventDirect) FA.createNewEventDirect();
    });
    $("drawer-backdrop").addEventListener("click", () => setDrawerOpen(false));
    const restartBtn = $("btn-restart-server");
    if (restartBtn) restartBtn.addEventListener("click", handleRestartServer);

    document.querySelectorAll(".info-tip-btn").forEach((tipBtn) => {
      tipBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const wrap = tipBtn.closest(".info-tip-wrap");
        if (!wrap) return;
        const willOpen = !wrap.classList.contains("is-open");
        document.querySelectorAll(".info-tip-wrap.is-open").forEach((w) => w.classList.remove("is-open"));
        wrap.classList.toggle("is-open", willOpen);
      });
    });

    document.addEventListener("click", (e) => {
      if (!e.target.closest(".event-menu-wrap")) FA.closeAllEventMenus();
      if (!e.target.closest("#results-tags-wrap")) FA.closeResultsTagsMenu();
      if (!e.target.closest(".info-tip-wrap")) {
        document.querySelectorAll(".info-tip-wrap.is-open").forEach((w) => w.classList.remove("is-open"));
      }
    });

    document.addEventListener("keydown", (e) => {
      const tag = e.target && e.target.tagName ? e.target.tagName.toUpperCase() : "";
      const isTyping = tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || (e.target && e.target.isContentEditable);
      const lightboxOpen = !$("lightbox").classList.contains("hidden");

      if (e.key === "Escape") {
        FA.closeAllEventMenus();
        FA.closeResultsTagsMenu();
        document.querySelectorAll(".info-tip-wrap.is-open").forEach((w) => w.classList.remove("is-open"));
        FA.closeSettingsModal();
        FA.closeAccessModal();
        if (FA.closeBurstModal) FA.closeBurstModal();
        const gm = $("guide-modal");
        if (gm && !gm.classList.contains("hidden")) {
          gm.classList.add("hidden");
          FA.syncScrollLock();
        }
        FA.closeLightbox();
        if (state.drawerOpen) setDrawerOpen(false);
        return;
      }
      if (!lightboxOpen || isTyping) return;

      if (e.key === "ArrowLeft") {
        FA.stepLightbox(-1);
      } else if (e.key === "ArrowRight") {
        FA.stepLightbox(1);
      } else if ((e.key === "f" || e.key === "F") && !e.metaKey && !e.ctrlKey && !e.altKey) {
        e.preventDefault();
        FA.closeLightbox();
      } else if ((e.key === "i" || e.key === "I") && !e.metaKey && !e.ctrlKey && !e.altKey) {
        if (FA.toggleLightboxInfo) FA.toggleLightboxInfo();
      } else if (e.key === "z" || e.key === "Z") {
        if (!$("lightbox-zoom-face").classList.contains("hidden")) $("lightbox-zoom-face").click();
      } else if (e.key === "b" || e.key === "B") {
        if (!$("lightbox-toggle-box").classList.contains("hidden")) $("lightbox-toggle-box").click();
      } else if (e.key === "0" || e.key === "r" || e.key === "R") {
        state.lightboxPanX = 0;
        state.lightboxPanY = 0;
        if (state.zoomLightboxFace && !$("lightbox-zoom-face").classList.contains("hidden")) {
          $("lightbox-zoom-face").click();
        }
      } else if (e.key === "Delete" || e.key === "Backspace") {
        e.preventDefault();
        if (!$("lightbox-remove").classList.contains("hidden")) {
          FA.handleLightboxRemove();
        }
      }
    });
  }

  async function init() {
    initHeartbeat((online) => setServerOnline(online));
    applyStaticTranslations();
    setServerOnline(true);
    if (FA.bindDialogHandlers) FA.bindDialogHandlers();
    FA.bindEventsHandlers();
    FA.bindPeopleLightboxHandlers();
    FA.bindResultsHandlers();
    FA.bindModelsHandlers();
    if (FA.bindRuntimeHandlers) FA.bindRuntimeHandlers();
    if (FA.bindUpdaterHandlers) FA.bindUpdaterHandlers();
    bindGlobalHandlers();
    window.addEventListener("resize", updateAllSliders);
    const [, status] = await Promise.all([refreshAll(), api("/api/status")]);
    if (status && status.app_version) {
      state.appVersion = status.app_version;
      if (FA.renderUpdateWidget) FA.renderUpdateWidget();
    }
    if (status && status.default_output_dir) {
      state.defaultOutputDir = status.default_output_dir;
      $("ev-output-dir").placeholder = state.defaultOutputDir;
      FA.renderActiveEventForm();
    }
    updateModelStatus(status.model);
    if (status && status.runtime) {
      state.runtimeStatus = status.runtime;
      if (FA.syncGuideHardwareTip) FA.syncGuideHardwareTip();
      if (FA.renderUpdateWidget) FA.renderUpdateWidget();
      if (status.runtime.active_download && status.runtime.active_download.task_id && FA.attachRuntimeDownloadStream) {
        FA.attachRuntimeDownloadStream(status.runtime.active_download.task_id);
      }
    }
    if (status.models) {
      state.modelsStatus = status.models;
      if (FA.renderPetSensitivityState) FA.renderPetSensitivityState();
      if (FA.syncNewPetModelGate) FA.syncNewPetModelGate();
      if (status.models.active_download && status.models.active_download.task_id) {
        FA.attachModelDownloadStream(status.models.active_download.task_id);
      } else {
        const humanModel = (status.models.models || []).find((m) => m.id === "human_buffalo_l");
        if (humanModel && !humanModel.installed && !humanModel.downloading) {
          api("/api/models/download", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ model_ids: ["human_buffalo_l"] }),
          })
            .then((dl) => {
              if (dl && dl.task && dl.task.task_id) {
                FA.renderModelDownloadWidget(dl.task);
                FA.attachModelDownloadStream(dl.task.task_id);
              }
            })
            .catch(() => {});
        }
      }
    }
    if (status.active_job_id) {
      goToStep(4);
      FA.attachJobStream(status.active_job_id);
    }
    if (FA.checkForUpdates) {
      FA.checkForUpdates({ manual: false });
    }
    requestAnimationFrame(updateAllSliders);
  }

  FA.refreshAll = refreshAll;

  init().catch((err) => showToast(err.message, true));
})();
