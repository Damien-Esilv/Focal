/* Focal — Shared App State, DOM Helpers & Navigation */
(() => {
  const { t } = window.I18N;

  const ALL_RESULTS_ID = "__all__";

  const state = {
    events: [],
    people: [],
    activeEventId: null,
    activeStep: 1,
    activeResultsPersonId: null,
    resultsSort: "score_desc",
    resultsCooccurIds: [],
    defaultOutputDir: "~/Downloads/Focal",
    results: null,
    cacheStats: null,
    activeJobId: null,
    eventSource: null,
    pendingFiles: [],
    pendingPreviewMode: "grid",
    lastModelStatus: null,
    drawerOpen: false,
    lightboxMatches: [],
    lightboxIndex: -1,
    lightboxEventId: null,
    lightboxPersonId: null,
    lightboxPersonName: "",
    showLightboxFaceBox: true,
    zoomLightboxFace: false,
    lightboxPanX: 0,
    lightboxPanY: 0,
    lightboxMode: "results",
    facePicker: null,
    serverOnline: true,
    newPersonKind: "person",
    newPetOwnerIds: [],
    newPetOwnersTouched: false,
    modelsStatus: null,
    activeModelDlTask: null,
    modelDownloadSource: null,
    autoBundleNotice: false,
    appVersion: "",
    updateInfo: null,
    updateExpanded: false,
  };

  const $ = (id) => document.getElementById(id);

  let toastTimer = null;
  function showToast(msg, isError = false, opts = {}) {
    const el = $("toast");
    const persistent = Boolean(opts && opts.persistent);
    const loading = Boolean(opts && opts.loading);
    el.innerHTML = "";
    if (loading) {
      const spin = document.createElement("span");
      spin.className = "toast-spinner";
      spin.setAttribute("aria-hidden", "true");
      const text = document.createElement("span");
      text.textContent = msg;
      el.append(spin, text);
    } else {
      el.textContent = msg;
    }
    el.className = "toast" + (isError ? " error" : "") + (loading ? " is-loading" : "");
    clearTimeout(toastTimer);
    if (!persistent) {
      toastTimer = setTimeout(() => el.classList.add("hidden"), 3800);
    }
  }

  function activeEvent() {
    return state.events.find((e) => e.id === state.activeEventId) || null;
  }

  function sanitizeDisplayName(name, fallback) {
    const s = (name || "").trim().replace(/[\/\\:*?"<>|]+/g, " ").replace(/\s+/g, " ").trim();
    return s || fallback;
  }

  function addDaysIso(isoDate, days) {
    if (!isoDate) return "";
    const parts = isoDate.split("-").map(Number);
    if (parts.length !== 3 || parts.some(Number.isNaN)) return "";
    const d = new Date(Date.UTC(parts[0], parts[1] - 1, parts[2] + days));
    return d.toISOString().slice(0, 10);
  }

  function moveSlider(sliderEl, activeBtn) {
    if (!sliderEl || !activeBtn) return;
    sliderEl.style.width = `${activeBtn.offsetWidth}px`;
    sliderEl.style.transform = `translateX(${activeBtn.offsetLeft}px)`;
  }

  function updateAllSliders() {
    moveSlider($("step-slider"), document.querySelector(".step-pill.active"));
    moveSlider($("lang-slider"), document.querySelector(".lang-btn.active"));
    moveSlider($("seg-slider"), document.querySelector("#source-segmented .seg-btn.active"));
    moveSlider($("kind-slider"), document.querySelector("#new-person-kind-group .kind-btn.active"));
  }

  function setServerOnline(online) {
    state.serverOnline = online;
    const banner = $("server-offline-banner");
    if (banner) banner.classList.toggle("hidden", online);
  }

  function goToStep(stepNum) {
    const n = Math.max(1, Math.min(4, Number(stepNum) || 1));
    state.activeStep = n;
    document.body.dataset.activeStep = String(n);
    document.querySelectorAll(".wizard-step").forEach((el) => {
      el.classList.toggle("active", Number(el.dataset.step) === n);
    });
    document.querySelectorAll(".step-pill").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.gotoStep) === n);
    });
    requestAnimationFrame(updateAllSliders);
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  function syncScrollLock() {
    const settingsOpen = !$("settings-modal").classList.contains("hidden");
    const accessOpen = !$("access-code-modal").classList.contains("hidden");
    const lightboxOpen = !$("lightbox").classList.contains("hidden");
    const dialogEl = $("app-dialog-modal");
    const dialogOpen = Boolean(dialogEl && !dialogEl.classList.contains("hidden"));
    const locked = Boolean(state.drawerOpen || settingsOpen || accessOpen || lightboxOpen || dialogOpen);
    document.documentElement.classList.toggle("modal-scroll-locked", locked);
    document.body.classList.toggle("modal-scroll-locked", locked);
  }

  function setDrawerOpen(open) {
    state.drawerOpen = open;
    const drawer = $("events-drawer");
    const backdrop = $("drawer-backdrop");
    const btn = $("btn-drawer-toggle");
    btn.setAttribute("aria-expanded", String(open));
    drawer.setAttribute("aria-hidden", String(!open));
    syncScrollLock();
    if (open) {
      backdrop.classList.remove("hidden");
      requestAnimationFrame(() => {
        backdrop.classList.add("open");
        drawer.classList.add("open");
      });
    } else {
      backdrop.classList.remove("open");
      drawer.classList.remove("open");
      setTimeout(() => {
        if (!state.drawerOpen) backdrop.classList.add("hidden");
      }, 360);
    }
  }

  function updateModelStatus(model) {
    state.lastModelStatus = model;
  }

  window.FocalApp = {
    ALL_RESULTS_ID,
    state,
    $,
    showToast,
    activeEvent,
    sanitizeDisplayName,
    addDaysIso,
    moveSlider,
    updateAllSliders,
    setServerOnline,
    goToStep,
    syncScrollLock,
    setDrawerOpen,
    updateModelStatus,
  };
})();
