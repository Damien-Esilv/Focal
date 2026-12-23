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
    resultsView: "all", // "all" | "new" | "removed"
    resultsViewEventId: null,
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
    lightboxView: null, // { scale, x, y } once zoomed or moved by hand; null = whole photo or face zoom
    lightboxFaceIdx: 0, // which face of a group photo is zoomed
    lightboxMode: "results",
    facePicker: null,
    activeClusterLightbox: null,
    lightboxInfoOpen: false,
    serverOnline: true,
    newPersonKind: "person",
    newPersonGroups: [],
    peopleQuery: "",
    peopleFilters: [], // "favorite", "ungrouped" or "group:<name>"
    newPetOwnerIds: [],
    newPetOwnersTouched: false,
    modelsStatus: null,
    activeModelDlTask: null,
    modelDownloadSource: null,
    runtimeStatus: null,
    activeRuntimeDlTask: null,
    runtimeDownloadSource: null,
    autoBundleNotice: false,
    appVersion: "",
    updateInfo: null,
    updateExpanded: false,
  };

  const $ = (id) => document.getElementById(id);

  let toastTimer = null;
  function hideToast() {
    clearTimeout(toastTimer);
    const el = $("toast");
    if (el) el.classList.add("hidden");
  }

  function populateToastEl(el, msg, isError, opts, dismissFn) {
    const dismissible = Boolean(opts && opts.dismissible);
    const loading = Boolean(opts && opts.loading);
    const actionLabel = opts && opts.actionLabel ? String(opts.actionLabel) : "";
    const onAction = opts && typeof opts.onAction === "function" ? opts.onAction : null;
    el.innerHTML = "";
    if (loading) {
      const spin = document.createElement("span");
      spin.className = "toast-spinner";
      spin.setAttribute("aria-hidden", "true");
      el.appendChild(spin);
    }
    const text = document.createElement("span");
    text.className = "toast-body";
    text.textContent = msg;
    el.appendChild(text);

    if (actionLabel && onAction) {
      const actBtn = document.createElement("button");
      actBtn.type = "button";
      actBtn.className = "btn-wipe btn-wipe-red btn-sm toast-action-btn";
      const lbl = document.createElement("span");
      lbl.className = "btn-label";
      lbl.textContent = actionLabel;
      actBtn.appendChild(lbl);
      actBtn.addEventListener("click", () => {
        dismissFn();
        onAction();
      });
      el.appendChild(actBtn);
    }

    if (dismissible) {
      const closeBtn = document.createElement("button");
      closeBtn.type = "button";
      closeBtn.className = "toast-close-btn";
      closeBtn.setAttribute("aria-label", "Close");
      const xSpan = document.createElement("span");
      xSpan.className = "toast-close-x";
      xSpan.textContent = "×";
      closeBtn.appendChild(xSpan);
      closeBtn.addEventListener("click", dismissFn);
      el.appendChild(closeBtn);
    }

    el.className =
      "toast" +
      (isError ? " error" : "") +
      (loading ? " is-loading" : "") +
      (dismissible ? " is-dismissible" : "");
  }

  function showToast(msg, isError = false, opts = {}) {
    if (opts && opts.stack) {
      const stack = $("toast-stack");
      if (stack) {
        const node = document.createElement("div");
        node.setAttribute("role", "status");
        let itemTimer = null;
        const dismiss = () => {
          clearTimeout(itemTimer);
          node.remove();
        };
        populateToastEl(node, msg, isError, opts, dismiss);
        stack.appendChild(node);
        if (!opts.persistent) {
          const dur = Number(opts.duration) > 0 ? Number(opts.duration) : 5000;
          itemTimer = setTimeout(dismiss, dur);
        }
        return;
      }
    }

    const el = $("toast");
    const dismissible = Boolean(opts && opts.dismissible);
    const hasExplicitDuration = Number(opts && opts.duration) > 0;
    const persistent = Boolean((opts && opts.persistent) || (dismissible && !hasExplicitDuration));
    populateToastEl(el, msg, isError, opts, hideToast);
    clearTimeout(toastTimer);
    if (!persistent) {
      const dur = hasExplicitDuration ? Number(opts.duration) : 3800;
      toastTimer = setTimeout(() => el.classList.add("hidden"), dur);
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
    requestAnimationFrame(() => {
      updateAllSliders();
      if (n === 3 && window.FocalApp && typeof window.FocalApp.resizeSettingsMap === "function") {
        window.FocalApp.resizeSettingsMap();
      }
    });
    window.scrollTo({ top: 0, behavior: "instant" });
  }

  function syncScrollLock() {
    const settingsOpen = !$("settings-modal").classList.contains("hidden");
    const accessOpen = !$("access-code-modal").classList.contains("hidden");
    const lightboxOpen = !$("lightbox").classList.contains("hidden");
    const burstEl = $("burst-picker-modal");
    const burstOpen = Boolean(burstEl && !burstEl.classList.contains("hidden"));
    const guideEl = $("guide-modal");
    const guideOpen = Boolean(guideEl && !guideEl.classList.contains("hidden"));
    const dialogEl = $("app-dialog-modal");
    const dialogOpen = Boolean(dialogEl && !dialogEl.classList.contains("hidden"));
    const locked = Boolean(state.drawerOpen || settingsOpen || accessOpen || lightboxOpen || burstOpen || guideOpen || dialogOpen);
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
