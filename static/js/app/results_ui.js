/* Focal — Step 4 (Job Progress, Cache Stats, Results Grid, EXIF Tags & ZIP) */
(() => {
  const FA = window.FocalApp;
  const { ALL_RESULTS_ID, $, state, showToast, activeEvent, updateAllSliders, goToStep, updateModelStatus } = FA;
  const { t, getLocale } = window.I18N;
  const { request: api } = window.FFApi;
  const { createResultPhotoCard, refreshCheckPanel, toggleCheckPanel } = window.FFComponents;

  const PHASE_ORDER = ["scrape", "download", "index", "match", "export", "done"];

  function updateRunSummary() {
    // Selection summary banner removed from Step 1 hero for a cleaner home view.
  }

  function updatePresetPills(val) {
    document.querySelectorAll(".pill-btn-dark[data-threshold]").forEach((b) => {
      b.classList.toggle("active", Math.abs(Number(b.dataset.threshold) - val) < 0.005);
    });
  }

  function updatePetPresetPills(val) {
    document.querySelectorAll(".pill-btn-dark[data-pet-threshold]").forEach((b) => {
      b.classList.toggle("active", Math.abs(Number(b.dataset.petThreshold) - val) < 0.005);
    });
  }

  function formatCacheSize(sizeMb) {
    const mb = Number(sizeMb) || 0;
    if (mb >= 1024) {
      return `${(mb / 1024).toFixed(mb >= 10240 ? 1 : 2)} ${t("unit_gb")}`;
    }
    if (mb >= 100) {
      return `${Math.round(mb)} ${t("unit_mb")}`;
    }
    if (mb > 0) {
      return `${mb.toFixed(1)} ${t("unit_mb")}`;
    }
    return `0 ${t("unit_mb")}`;
  }

  function renderPetSensitivityState() {
    const controlsEl = $("pet-sensitivity-controls");
    const calloutEl = $("pet-sensitivity-callout");
    const textEl = $("pet-sensitivity-callout-text");
    const btnEl = $("btn-pet-sensitivity-action");
    if (!controlsEl || !calloutEl || !textEl || !btnEl) return;

    const models = (state.modelsStatus && Array.isArray(state.modelsStatus.models)) ? state.modelsStatus.models : [];
    const hasDetector = models.some((m) => m.category === "pet_detection" && m.installed);
    const hasReid = models.some((m) => m.category === "pet_reid" && m.installed);
    const petModelsReady = hasDetector && hasReid;
    const petModelsDownloading = models.some(
      (m) => (m.category === "pet_detection" || m.category === "pet_reid") && m.downloading
    );
    const hasPetRefs = (state.people || []).some(
      (p) => p.kind === "pet" && Array.isArray(p.photos) && p.photos.length > 0
    );

    if (!petModelsReady) {
      controlsEl.classList.add("hidden");
      calloutEl.classList.remove("hidden");
      textEl.textContent = petModelsDownloading ? t("pet_sens_downloading") : t("pet_sens_missing_model");
      btnEl.textContent = t("btn_open_pet_models");
      btnEl.disabled = false;
      btnEl.dataset.action = "download-pet-model";
    } else if (!hasPetRefs) {
      controlsEl.classList.add("hidden");
      calloutEl.classList.remove("hidden");
      textEl.textContent = t("pet_sens_missing_refs");
      btnEl.textContent = t("btn_add_pet_refs");
      btnEl.disabled = false;
      btnEl.dataset.action = "add-pet-refs";
    } else {
      controlsEl.classList.remove("hidden");
      calloutEl.classList.add("hidden");
    }
  }

  function renderCacheStats() {
    const ev = activeEvent();
    const cs = state.cacheStats || { cached_photos: 0, has_embeddings: false, size_mb: 0 };
    const hasCache = Boolean(ev && (cs.cached_photos > 0 || cs.has_embeddings || (cs.size_mb || 0) > 0));
    if (!hasCache) {
      $("cache-stats-text").textContent = "";
    } else {
      const key = cs.cached_photos === 1 ? "cache_stats_one" : "cache_stats_many";
      $("cache-stats-text").textContent = t(key, {
        photos: cs.cached_photos,
        mb: cs.size_mb,
        emb: cs.has_embeddings ? t("cache_emb_ready") : "",
      });
    }

    const clearBtn = $("btn-clear-cache");
    if (clearBtn) {
      clearBtn.classList.toggle("hidden", !hasCache);
      clearBtn.disabled = Boolean(state.activeJobId);
      if (hasCache) {
        clearBtn.textContent = t("btn_clear_cache_size", { size: formatCacheSize(cs.size_mb || 0) });
      }
      const row = clearBtn.closest(".cache-actions-row");
      if (row) row.classList.toggle("hidden", !hasCache);
    }

    const resBtn = $("btn-results-rematch");
    if (resBtn) {
      resBtn.disabled = Boolean(state.activeJobId);
      resBtn.textContent = cs.has_embeddings ? t("btn_run_rematch") : t("btn_run_redownload");
      resBtn.title = cs.has_embeddings ? t("title_rematch") : t("title_redownload");
    }
    if (ev && ev.last_run_at) {
      const d = new Date(ev.last_run_at);
      $("last-run-text").textContent = t("last_run", { date: d.toLocaleString(getLocale()) });
    } else {
      $("last-run-text").textContent = "";
    }
  }

  async function loadResultsForActiveEvent() {
    lastRenderedClustersKey = "";
    const ev = activeEvent();
    if (!ev) {
      state.results = null;
      state.cacheStats = { cached_photos: 0, has_embeddings: false, size_mb: 0 };
      renderCacheStats();
      renderResults();
      return;
    }
    const data = await api(`/api/events/${ev.id}/results`);
    state.results = data.results;
    state.cacheStats = data.cache_stats;
    renderCacheStats();
    renderResults();
  }

  function computeFallbackSummary(res) {
    const uniq = new Map();
    let totalCopies = 0;
    for (const p of Object.values(res.people || {})) {
      for (const m of p.matches || []) {
        totalCopies += 1;
        if (!uniq.has(m.filename)) {
          uniq.set(m.filename, {
            gps_status: m.gps_status || "skipped",
            date_status: m.date_status || "skipped",
            shared: Boolean(m.shared_with && m.shared_with.length),
          });
        }
      }
    }
    const gps = { injected: 0, overwritten: 0, kept_existing: 0, skipped: 0 };
    const date = { kept_existing: 0, fixed_time_kept: 0, interpolated: 0, skipped: 0 };
    let shared = 0;
    for (const u of uniq.values()) {
      if (u.gps_status in gps) gps[u.gps_status] += 1;
      if (u.date_status === "date_fixed_time_kept") date.fixed_time_kept += 1;
      else if (u.date_status === "date_interpolated") date.interpolated += 1;
      else if (u.date_status === "kept_existing") date.kept_existing += 1;
      else date.skipped += 1;
      if (u.shared) shared += 1;
    }
    const ev = activeEvent();
    const gpsApplied = gps.injected + gps.overwritten;
    const gpsOutcome =
      gpsApplied > 0 && gps.kept_existing > 0
        ? "hybrid"
        : gpsApplied > 0
          ? "from_settings"
          : gps.kept_existing > 0
            ? "from_photos"
            : "disabled";
    const dateApplied = date.fixed_time_kept + date.interpolated;
    const dateOutcome =
      dateApplied > 0 && date.kept_existing > 0
        ? "hybrid"
        : dateApplied > 0
          ? "from_settings"
          : date.kept_existing > 0
            ? "from_photos"
            : "disabled";
    const dc = ev && ev.date_config;
    let configuredWindow = "";
    if (dc && dc.enabled && dc.start_date) {
      const sd = dc.start_date.slice(5).split("-").reverse().join("/");
      const ed = (dc.end_date || dc.start_date).slice(5).split("-").reverse().join("/");
      const st = dc.start_time || "20:00";
      const et = dc.end_time || st;
      configuredWindow = `${sd} ${st} → ${ed} ${et}`;
    }
    return {
      unique_matched_photos: uniq.size,
      total_exported_copies: totalCopies,
      shared_photos: shared,
      gps: {
        ...gps,
        configured_label: (ev && ev.location && ev.location.label) || "",
        outcome: gpsOutcome,
      },
      date: {
        ...date,
        configured_window: configuredWindow,
        outcome: dateOutcome,
      },
    };
  }

  function renderMetadataRecap(res) {
    const panel = $("results-recap");
    if (!panel) return;
    const s = res.metadata_summary || computeFallbackSummary(res);
    const gps = s.gps || {};
    const dt = s.date || {};

    const pillClass = (outcome) =>
      outcome === "hybrid" ? "recap-mode-pill is-hybrid" : outcome === "disabled" ? "recap-mode-pill is-off" : "recap-mode-pill";
    const outcomeLabel = (outcome) => t(`outcome_${outcome || "disabled"}`);

    const gpsApplied = (gps.injected || 0) + (gps.overwritten || 0);
    const place = gps.configured_label || t("custom_place");
    let gpsDetail = t("recap_gps_detail_off");
    if (gps.outcome === "hybrid") gpsDetail = t("recap_gps_detail_hybrid", { applied: gpsApplied, kept: gps.kept_existing || 0, place });
    else if (gps.outcome === "from_settings") gpsDetail = t("recap_gps_detail_settings", { applied: gpsApplied, place });
    else if (gps.outcome === "from_photos") gpsDetail = t("recap_gps_detail_photos", { kept: gps.kept_existing || 0 });

    const windowStr = dt.configured_window || "";
    const dateParts = [];
    if (dt.kept_existing > 0) dateParts.push(t("recap_date_part_kept", { n: dt.kept_existing }));
    if (dt.fixed_time_kept > 0) dateParts.push(t("recap_date_part_fixed", { n: dt.fixed_time_kept }));
    if (dt.interpolated > 0) dateParts.push(t("recap_date_part_interp", { n: dt.interpolated }));
    const dateDetail = dateParts.length ? dateParts.join(" · ") : t("recap_date_detail_off");
    const dateHeadline = dt.outcome === "disabled" ? "—" : (windowStr || outcomeLabel(dt.outcome));

    panel.innerHTML = `
      <div class="recap-card">
        <div class="recap-card-head">
          <span class="recap-label">${t("recap_matches_label")}</span>
        </div>
        <div class="recap-value">${t("recap_matches_val", { unique: s.unique_matched_photos || 0 })}</div>
        <div class="recap-detail">${t("recap_matches_detail", { copies: s.total_exported_copies || 0, shared: s.shared_photos || 0 })}</div>
      </div>
      <div class="recap-card">
        <div class="recap-card-head">
          <span class="recap-label">${t("recap_gps_label")}</span>
          <span class="${pillClass(gps.outcome)}">${outcomeLabel(gps.outcome)}</span>
        </div>
        <div class="recap-value">${gps.outcome === "disabled" ? "—" : place}</div>
        <div class="recap-detail">${gpsDetail}</div>
      </div>
      <div class="recap-card">
        <div class="recap-card-head">
          <span class="recap-label">${t("recap_date_label")}</span>
          <span class="${pillClass(dt.outcome)}">${outcomeLabel(dt.outcome)}</span>
        </div>
        <div class="recap-value">${dateHeadline}</div>
        <div class="recap-detail">${dateDetail}</div>
      </div>
      <div class="recap-card">
        <div class="recap-card-head">
          <span class="recap-label">${t("recap_scan_label")}</span>
        </div>
        <div class="recap-value">${t("recap_scan_val", { photos: res.total_photos || 0 })}</div>
        <div class="recap-detail">${t("recap_scan_detail", { faces: res.total_faces || 0, threshold: Number(res.threshold || 0.42).toFixed(2) })}</div>
      </div>
    `;
  }

  function buildDeduplicatedAllMatches(peopleEntries) {
    const byFile = new Map();
    for (const entry of peopleEntries) {
      for (const m of entry.matches || []) {
        const fname = m.filename;
        if (!fname) continue;
        let agg = byFile.get(fname);
        if (!agg) {
          agg = { ...m, people_ids: [], people_names: [], all_faces: [] };
          byFile.set(fname, agg);
        }
        if (!agg.people_ids.includes(entry.person_id)) {
          agg.people_ids.push(entry.person_id);
          agg.people_names.push(entry.person_name);
        }
        if ((m.score || 0) > (agg.score || 0)) {
          agg.score = m.score;
          if (m.bbox_norm) agg.bbox_norm = m.bbox_norm;
        }
        if (m.is_new) agg.is_new = true;
        if (!agg.exif_datetime && m.exif_datetime) {
          agg.exif_datetime = m.exif_datetime;
          agg.date_status = m.date_status;
        }
        if (Array.isArray(m.applied_tags) && m.applied_tags.length) {
          agg.applied_tags = m.applied_tags;
        }
        if (Array.isArray(m.bbox_norm) && m.bbox_norm.length === 4) {
          agg.all_faces.push({
            person_id: entry.person_id,
            person_name: entry.person_name,
            score: m.score || 0,
            bbox_norm: m.bbox_norm,
          });
        }
      }
    }
    return Array.from(byFile.values()).map((item) => ({
      ...item,
      all_faces: [...item.all_faces].sort((a, b) => (b.score || 0) - (a.score || 0)),
    }));
  }

  function sortAndFilterMatches(list) {
    let out = [...list];
    const reqIds = (state.resultsCooccurIds || []).filter(Boolean);
    if (reqIds.length > 0) {
      out = out.filter((m) => {
        const ids = m.people_ids || [];
        return reqIds.every((pid) => ids.includes(pid));
      });
    }
    const mode = state.resultsSort || "score_desc";
    if (mode === "sharpness_desc") {
      out.sort((a, b) => {
        const sa = Number(a.sharpness || 0);
        const sb = Number(b.sharpness || 0);
        if (sb !== sa) return sb - sa;
        return (b.score || 0) - (a.score || 0);
      });
    } else if (mode === "date_asc" || mode === "date_desc") {
      const dir = mode === "date_asc" ? 1 : -1;
      out.sort((a, b) => {
        const da = a.exif_datetime || "";
        const db = b.exif_datetime || "";
        if (!da && !db) return (b.score || 0) - (a.score || 0);
        if (!da) return 1;
        if (!db) return -1;
        return da < db ? -dir : da > db ? dir : (b.score || 0) - (a.score || 0);
      });
    } else if (mode === "people_desc") {
      out.sort((a, b) => {
        const pa = (a.people_ids || []).length;
        const pb = (b.people_ids || []).length;
        if (pb !== pa) return pb - pa;
        return (b.score || 0) - (a.score || 0);
      });
    } else {
      out.sort((a, b) => (b.score || 0) - (a.score || 0));
    }
    return out;
  }

  // The "new" and "removed" views list one card per photo AND person: that is what gets sorted.
  function rowsForView(res, entry, view) {
    const removed = ((res.review || {}).removed || {})[entry.person_id] || [];
    const list = view === "removed" ? removed : (entry.matches || []).filter((m) => view !== "new" || m.is_new);
    return list.map((m) => ({ ...m, person_id: entry.person_id, person_name: entry.person_name, view }));
  }

  function renderResultsViewPicker(counts) {
    const wrap = $("results-view-wrap");
    wrap.innerHTML = "";
    const views = ["all", "new", "removed"].filter((v) => v === "all" || counts[v] > 0);
    wrap.classList.toggle("hidden", views.length < 2);
    const addButton = (label, className, onClick) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = className;
      btn.textContent = label;
      btn.addEventListener("click", onClick);
      wrap.appendChild(btn);
      return btn;
    };
    for (const view of views) {
      const active = view === state.resultsView;
      const btn = addButton(
        t(`results_view_${view}`, { count: counts[view] }),
        "cooccur-pill" + (active ? " active" : "") + (view === "new" ? " is-new" : ""),
        () => showResultsView(view)
      );
      btn.setAttribute("aria-pressed", String(active));
    }
    if (state.resultsView === "new") {
      const mark = addButton(t("btn_mark_seen"), "results-mark-seen", async () => {
        mark.disabled = true;
        try {
          const out = await api(`/api/events/${state.results.event_id}/results/seen`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              person_id: state.activeResultsPersonId === ALL_RESULTS_ID ? "all" : state.activeResultsPersonId,
            }),
          });
          state.results = out.results;
          renderResults();
        } catch (err) {
          mark.disabled = false;
          showToast(err.message, true);
        }
      });
    }
  }

  function showResultsView(view, personId = null) {
    state.resultsView = view;
    if (personId) state.activeResultsPersonId = personId;
    renderResults();
  }

  function renderResults() {
    const section = $("results-section");
    const notRun = $("results-not-run");
    const ctaWrap = $("results-cta-wrap");
    const res = state.results;
    if (!res || !res.people) {
      section.classList.add("hidden");
      ctaWrap.classList.add("hidden");
      notRun.classList.toggle("hidden", Boolean(state.activeJobId));
      requestAnimationFrame(updateAllSliders);
      return;
    }

    notRun.classList.add("hidden");
    section.classList.remove("hidden");
    ctaWrap.classList.remove("hidden");
    renderMetadataRecap(res);

    const peopleEntries = Object.values(res.people);
    const nameToId = new Map(peopleEntries.map((p) => [p.person_name, p.person_id]));
    const allAggregated = buildDeduplicatedAllMatches(peopleEntries);

    const validPersonIds = new Set(peopleEntries.map((p) => p.person_id));
    state.resultsCooccurIds = (state.resultsCooccurIds || []).filter((id) => validPersonIds.has(id));

    if (
      !state.activeResultsPersonId ||
      (state.activeResultsPersonId !== ALL_RESULTS_ID && !res.people[state.activeResultsPersonId])
    ) {
      state.activeResultsPersonId = peopleEntries.length > 1 ? ALL_RESULTS_ID : (peopleEntries[0] ? peopleEntries[0].person_id : ALL_RESULTS_ID);
    }

    const viewRows = (view) => peopleEntries.flatMap((entry) => rowsForView(res, entry, view));
    const viewCounts = { all: allAggregated.length, new: viewRows("new").length, removed: viewRows("removed").length };
    if (state.resultsViewEventId !== res.event_id || !viewCounts[state.resultsView]) state.resultsView = "all";
    state.resultsViewEventId = res.event_id;
    const view = state.resultsView;
    renderResultsViewPicker(viewCounts);

    const tabsEl = $("results-person-tabs");
    tabsEl.innerHTML = "";
    const allTab = document.createElement("button");
    allTab.type = "button";
    allTab.className = "filter-tab" + (state.activeResultsPersonId === ALL_RESULTS_ID ? " active" : "");
    allTab.textContent = t("results_tab_all", { count: viewCounts[view] });
    allTab.addEventListener("click", () => {
      state.activeResultsPersonId = ALL_RESULTS_ID;
      renderResults();
    });
    tabsEl.appendChild(allTab);

    for (const entry of peopleEntries) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "filter-tab" + (entry.person_id === state.activeResultsPersonId ? " active" : "");
      btn.textContent = `${entry.person_name} (${rowsForView(res, entry, view).length})`;
      btn.addEventListener("click", () => {
        state.activeResultsPersonId = entry.person_id;
        renderResults();
      });
      tabsEl.appendChild(btn);
    }

    $("results-sort").value = state.resultsSort || "score_desc";

    const isAllMode = state.activeResultsPersonId === ALL_RESULTS_ID;
    const activeEntry = !isAllMode && state.activeResultsPersonId ? res.people[state.activeResultsPersonId] : null;
    const grid = $("results-grid");
    const empty = $("results-empty");
    const meta = $("results-meta");

    const rawList = isAllMode && view === "all"
      ? allAggregated
      : (isAllMode ? viewRows(view) : rowsForView(res, activeEntry, view)).map((m) => {
          const ids = [m.person_id];
          const names = [m.person_name];
          for (const sw of m.shared_with || []) {
            names.push(sw);
            const cid = nameToId.get(sw);
            if (cid && !ids.includes(cid)) ids.push(cid);
          }
          return { ...m, people_ids: ids, people_names: names.length > 1 ? names : [] };
        });

    // Only show "With" badges for people actually found in the current view
    // (excludes 0-match profiles and excludes the currently selected person tab).
    const presentIds = new Set();
    for (const item of rawList) {
      for (const pid of item.people_ids || []) {
        if (isAllMode || pid !== state.activeResultsPersonId) {
          presentIds.add(pid);
        }
      }
    }
    const cooccurEntries = peopleEntries.filter(
      (entry) => presentIds.has(entry.person_id) && (entry.matches || []).length > 0
    );
    const visibleCooccurIds = new Set(cooccurEntries.map((e) => e.person_id));
    state.resultsCooccurIds = (state.resultsCooccurIds || []).filter((id) => visibleCooccurIds.has(id));

    const coWrap = $("results-cooccur-wrap");
    coWrap.innerHTML = "";
    const showCooccur = isAllMode ? cooccurEntries.length >= 2 : cooccurEntries.length >= 1;
    if (showCooccur) {
      coWrap.classList.remove("hidden");
      const coLbl = document.createElement("span");
      coLbl.className = "results-control-label";
      coLbl.textContent = t("label_filter_cooccur");
      coWrap.appendChild(coLbl);
      for (const entry of cooccurEntries) {
        const isOn = state.resultsCooccurIds.includes(entry.person_id);
        const pill = document.createElement("button");
        pill.type = "button";
        pill.className = "cooccur-pill" + (isOn ? " active" : "");
        pill.textContent = entry.person_name;
        pill.addEventListener("click", () => {
          if (state.resultsCooccurIds.includes(entry.person_id)) {
            state.resultsCooccurIds = state.resultsCooccurIds.filter((id) => id !== entry.person_id);
          } else {
            state.resultsCooccurIds = [...state.resultsCooccurIds, entry.person_id];
          }
          renderResults();
        });
        coWrap.appendChild(pill);
      }
    } else {
      coWrap.classList.add("hidden");
    }

    const matches = sortAndFilterMatches(rawList);
    const folderLabel = isAllMode ? res.event_folder : (activeEntry ? activeEntry.folder_path : res.event_folder);
    meta.textContent = t("results_meta", {
      photos: res.total_photos,
      faces: res.total_faces,
      threshold: Number(res.threshold).toFixed(2),
      folder: folderLabel,
    });

    if (!matches.length) {
      grid.innerHTML = "";
      empty.classList.remove("hidden");
      $("results-empty-title").textContent = t(view === "all" ? "results_empty_title" : `results_empty_${view}`);
      $("results-empty-desc").classList.toggle("hidden", view !== "all");
      return;
    }
    empty.classList.add("hidden");
    grid.innerHTML = "";

    const evId = res.event_id;
    matches.forEach((m, index) => {
      grid.appendChild(
        createResultPhotoCard(m, index, {
          eventId: evId,
          t,
          onOpenLightbox: (idx) =>
            FA.openLightboxList(
              evId,
              matches,
              idx,
              isAllMode ? null : activeEntry.person_id,
              isAllMode ? "" : activeEntry.person_name
            ),
          onOpenBurst:
            !isAllMode && activeEntry && activeEntry.burst_groups
              ? (burstId) => openBurstModal(evId, activeEntry.person_id, burstId)
              : null,
          onRemove: view === "removed" ? null : (btn) => askRemoval(btn, evId, m),
          onRestore:
            view === "removed" ? () => restoreMatchedPhoto(evId, [{ id: m.person_id, name: m.person_name }], m.filename) : null,
          showPerson: isAllMode,
        })
      );
    });

    scheduleClustersAfterMatchedPhotos(evId, allAggregated.length);
  }

  let activeBurstCtx = null;

  function closeBurstModal() {
    const modal = $("burst-picker-modal");
    if (modal) modal.classList.add("hidden");
    activeBurstCtx = null;
    if (FA.syncScrollLock) FA.syncScrollLock();
  }

  function openBurstModal(eventId, personId, burstId) {
    const res = state.results;
    const pEntry = res && res.people && res.people[personId];
    const group = pEntry && pEntry.burst_groups && pEntry.burst_groups[burstId];
    if (!group || !group.members || !group.members.length) return;
    activeBurstCtx = { eventId, personId, burstId };
    const grid = $("burst-modal-grid");
    grid.innerHTML = "";
    for (const m of group.members) {
      const card = document.createElement("label");
      card.className = "burst-item" + (m.kept ? " is-selected" : "");
      const imgUrl = `/api/events/${eventId}/preview/${encodeURIComponent(m.filename)}`;
      const bestPill = m.is_best ? `<span class="burst-best-pill">${t("burst_badge_best")}</span>` : "";
      card.innerHTML = `
        <img src="${imgUrl}" alt="" loading="lazy" />
        <div class="burst-item-foot">
          <span class="burst-item-check">
            <input type="checkbox" value="${m.filename.replace(/"/g, "&quot;")}" ${m.kept ? "checked" : ""} />
            <span>${Math.round((m.score || 0) * 100)} % · ${t("burst_sharpness_label", { val: Math.round(m.sharpness || 0) })}</span>
          </span>
          ${bestPill}
        </div>
      `;
      const cb = card.querySelector("input");
      cb.addEventListener("change", () => card.classList.toggle("is-selected", cb.checked));
      grid.appendChild(card);
    }
    $("burst-picker-modal").classList.remove("hidden");
    if (FA.syncScrollLock) FA.syncScrollLock();
  }

  async function applyBurstSelection() {
    if (!activeBurstCtx) return;
    const { eventId, personId, burstId } = activeBurstCtx;
    const keepFilenames = Array.from(
      document.querySelectorAll('#burst-modal-grid input[type="checkbox"]:checked')
    ).map((el) => el.value);
    const btn = $("btn-burst-apply");
    btn.disabled = true;
    try {
      const out = await api(`/api/events/${eventId}/bursts/${encodeURIComponent(burstId)}/select`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ person_id: personId, keep_filenames: keepFilenames }),
      });
      if (out && out.results) {
        state.results = out.results;
        lastRenderedClustersKey = "";
        renderResults();
      }
      closeBurstModal();
      showToast(t("toast_burst_updated", { kept: (out.kept || []).length, deleted: out.deleted || 0 }));
    } catch (err) {
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
    }
  }

  let clusterThumbQueue = [];
  let clusterThumbInFlight = 0;
  const CLUSTER_THUMB_CONCURRENCY = 2;
  let clusterThumbPaused = false;
  let clusterThumbObserver = null;
  let clusterScheduleSeq = 0;
  let lastRenderedClustersKey = "";
  let clusterStreamSource = null;

  function closeClusterStream() {
    if (clusterStreamSource) {
      clusterStreamSource.close();
      clusterStreamSource = null;
    }
  }

  function setClusterHeaderProgress(visible, pct = 0, etaHtml = "") {
    const wrap = $("results-clusters-progress");
    const fill = $("results-clusters-progress-fill");
    const etaEl = $("results-clusters-eta");
    if (!wrap) return;
    wrap.classList.toggle("hidden", !visible);
    if (fill) fill.style.width = `${Math.max(0, Math.min(100, Math.round(pct)))}%`;
    if (etaEl) etaEl.innerHTML = etaHtml || "";
  }

  function resetClusterThumbLoader() {
    clusterThumbQueue = [];
    if (clusterThumbObserver) {
      clusterThumbObserver.disconnect();
      clusterThumbObserver = null;
    }
  }

  function pumpClusterThumbQueue() {
    while (!clusterThumbPaused && clusterThumbInFlight < CLUSTER_THUMB_CONCURRENCY && clusterThumbQueue.length > 0) {
      const item = clusterThumbQueue.shift();
      if (!item || !item.img || !item.img.isConnected) continue;
      if (item.img.getAttribute("src")) continue;
      clusterThumbInFlight += 1;
      const done = () => {
        item.img.onload = null;
        item.img.onerror = null;
        clusterThumbInFlight = Math.max(0, clusterThumbInFlight - 1);
        pumpClusterThumbQueue();
      };
      item.img.onload = done;
      item.img.onerror = done;
      item.img.src = item.url;
    }
  }

  function enqueueClusterThumb(img, url) {
    if (!img || !url || img.getAttribute("src") || img.dataset.thumbQueued === "1") return;
    img.dataset.thumbQueued = "1";
    clusterThumbQueue.push({ img, url });
    pumpClusterThumbQueue();
  }

  function setClusterThumbQueuePaused(paused) {
    clusterThumbPaused = Boolean(paused);
    if (!clusterThumbPaused) {
      pumpClusterThumbQueue();
    }
  }

  let gridLoadSeq = 0;

  function trackMatchedGridLoading() {
    const seq = ++gridLoadSeq;
    const bar = $("results-photos-progress");
    const lbl = $("results-photos-progress-label");
    const fill = $("results-photos-progress-fill");
    if (!bar) return;
    bar.classList.add("hidden");

    const imgs = Array.from(document.querySelectorAll("#results-grid img")).slice(0, 24);
    const total = imgs.length;
    if (!total) return;

    let done = imgs.filter((im) => im.complete).length;
    if (done >= total) return;

    let shown = false;
    const renderBar = () => {
      if (seq !== gridLoadSeq) return;
      if (done >= total) {
        bar.classList.add("hidden");
        return;
      }
      if (!shown) return;
      const padCur = String(done).padStart(String(total).length, "\u2007");
      if (lbl) lbl.innerHTML = formatFixedDigitsHtml(t("results_loading_previews", { cur: padCur, tot: total }));
      if (fill) fill.style.width = `${Math.max(8, Math.round((done / total) * 100))}%`;
      bar.classList.remove("hidden");
    };

    const showTimer = setTimeout(() => {
      if (seq !== gridLoadSeq || done >= total) return;
      shown = true;
      renderBar();
    }, 180);

    const onOne = () => {
      done += 1;
      if (done >= total) clearTimeout(showTimer);
      renderBar();
    };
    imgs.forEach((im) => {
      if (!im.complete) {
        im.addEventListener("load", onOne, { once: true });
        im.addEventListener("error", onOne, { once: true });
      }
    });
  }

  function scheduleClustersAfterMatchedPhotos(eventId, totalMatches) {
    trackMatchedGridLoading();
    const ev = activeEvent();
    const mode = (ev && ev.cluster_mode) || "cooccurring";
    const key = `${eventId || ""}|${mode}|${totalMatches}|${state.people.length}`;
    const grid = $("results-clusters-grid");
    if (mode !== "off" && key === lastRenderedClustersKey && grid && grid.children.length > 0) {
      return;
    }
    const seq = ++clusterScheduleSeq;
    // Brief 80ms head-start so high-priority matched grid images claim connections 1-5 first,
    // while the single /clusters/stream SSE request runs immediately in parallel on connection 6.
    setTimeout(() => {
      if (seq !== clusterScheduleSeq) return;
      loadAndRenderClusters(eventId, key, seq);
    }, 80);
  }

  function renderClusterCards(eventId, activeMode, clusters, renderKey = "") {
    const section = $("results-clusters-section");
    const grid = $("results-clusters-grid");
    const countEl = $("results-clusters-count");
    const descEl = $("results-clusters-desc");
    if (!section || !grid) return;
    setClusterHeaderProgress(false);
    if (!clusters || !clusters.length) {
      resetClusterThumbLoader();
      lastRenderedClustersKey = renderKey;
      section.classList.add("hidden");
      grid.innerHTML = "";
      return;
    }
    resetClusterThumbLoader();
    lastRenderedClustersKey = renderKey;
    countEl.textContent = t(
      clusters.length === 1 ? "clusters_drawer_count_one" : "clusters_drawer_count_many",
      { count: clusters.length }
    );
    descEl.textContent =
      activeMode === "cooccurring" ? t("clusters_drawer_desc_cooccurring") : t("clusters_drawer_desc_all");
    grid.innerHTML = "";

    const canObserve = typeof IntersectionObserver === "function";
    if (canObserve) {
      clusterThumbObserver = new IntersectionObserver(
        (entries) => {
          for (const entry of entries) {
            if (!entry.isIntersecting) continue;
            const img = entry.target;
            if (clusterThumbObserver) clusterThumbObserver.unobserve(img);
            enqueueClusterThumb(img, img.dataset.thumbSrc || "");
          }
        },
        { rootMargin: "160px" }
      );
    }

    for (const cl of clusters) {
      const card = document.createElement("div");
      card.className = "cluster-card";
      const thumbUrl = `/api/events/${eventId}/clusters/${encodeURIComponent(cl.cluster_id)}/thumb?mode=${encodeURIComponent(activeMode)}`;
      const countLabel = t(
        cl.photo_count === 1 ? "clusters_photo_count_one" : "clusters_photo_count_many",
        { count: cl.photo_count }
      );
      card.innerHTML = `
        <button type="button" class="cluster-thumb-btn is-loading" title="${t("cluster_card_inspect_title")}">
          <img class="cluster-thumb" alt="" decoding="async" fetchpriority="low" />
        </button>
        <span class="cluster-meta">${countLabel}</span>
        <button type="button" class="btn-outline-navy cluster-add-btn">${t("btn_add_cluster_person")}</button>
      `;
      const thumbBtn = card.querySelector(".cluster-thumb-btn");
      const imgEl = card.querySelector(".cluster-thumb");
      if (imgEl && thumbBtn) {
        const clearClusterLoad = () => thumbBtn.classList.remove("is-loading");
        imgEl.addEventListener("load", clearClusterLoad, { once: true });
        imgEl.addEventListener("error", clearClusterLoad, { once: true });
        if (cl.thumb_data_url) {
          imgEl.src = cl.thumb_data_url;
          if (imgEl.complete && imgEl.naturalWidth > 0) clearClusterLoad();
        } else {
          imgEl.dataset.thumbSrc = thumbUrl;
          if (clusterThumbObserver) {
            clusterThumbObserver.observe(imgEl);
          } else {
            enqueueClusterThumb(imgEl, thumbUrl);
          }
        }
      }
      let promoting = false;
      const doPromote = async () => {
        if (promoting) return;
        const name = await FA.promptDialog(t("prompt_name_cluster_person"), "");
        if (!name || !name.trim()) return;
        promoting = true;
        try {
          const promoted = await api(`/api/events/${eventId}/clusters/${encodeURIComponent(cl.cluster_id)}/promote`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ name: name.trim(), mode: activeMode }),
          });
          FA.closeLightbox();
          lastRenderedClustersKey = "";
          if (promoted && promoted.results) {
            state.results = promoted.results;
          }
          await FA.refreshAll();
          showToast(
            t("toast_cluster_promoted", {
              name: (promoted.person && promoted.person.name) || name.trim(),
              count: promoted.added_photos || 0,
            }),
            false,
            {
              dismissible: true,
              actionLabel: t("btn_run_rematch"),
              onAction: () => startJob("rematch"),
            }
          );
        } catch (err) {
          showToast(err.message, true, { dismissible: true });
        } finally {
          promoting = false;
        }
      };
      card.querySelector(".cluster-thumb-btn").addEventListener("click", () => {
        if (FA.openClusterLightbox) {
          FA.openClusterLightbox(eventId, cl, activeMode, doPromote);
        }
      });
      card.querySelector(".cluster-add-btn").addEventListener("click", doPromote);
      grid.appendChild(card);
    }
    section.classList.remove("hidden");
  }

  async function loadAndRenderClusters(eventId, renderKey = "", seq = null) {
    const section = $("results-clusters-section");
    const grid = $("results-clusters-grid");
    const countEl = $("results-clusters-count");
    const descEl = $("results-clusters-desc");
    if (!section || !grid) return;
    closeClusterStream();
    const ev = activeEvent();
    const mode = (ev && ev.cluster_mode) || "cooccurring";
    if (!eventId || mode === "off") {
      resetClusterThumbLoader();
      setClusterHeaderProgress(false);
      lastRenderedClustersKey = "";
      section.classList.add("hidden");
      grid.innerHTML = "";
      return;
    }
    section.classList.remove("hidden");
    countEl.textContent = "…";
    descEl.textContent =
      mode === "cooccurring" ? t("clusters_drawer_desc_cooccurring") : t("clusters_drawer_desc_all");
    grid.innerHTML = `<div class="clusters-loading"><span class="toast-spinner" aria-hidden="true"></span><span>${t("clusters_loading")}</span></div>`;
    setClusterHeaderProgress(true, 10, formatFixedDigitsHtml("10 %"));

    const fallbackFetch = async () => {
      try {
        const data = await api(`/api/events/${eventId}/clusters`);
        if (seq !== null && seq !== clusterScheduleSeq) return;
        renderClusterCards(eventId, (data && data.mode) || mode, (data && data.clusters) || [], renderKey);
      } catch {
        setClusterHeaderProgress(false);
        section.classList.add("hidden");
      }
    };

    if (typeof EventSource !== "function") {
      await fallbackFetch();
      return;
    }

    const startTs = Date.now();
    let avatarStartTs = 0;
    const es = new EventSource(`/api/events/${eventId}/clusters/stream`);
    clusterStreamSource = es;

    es.onmessage = (event) => {
      if (seq !== null && seq !== clusterScheduleSeq) {
        es.close();
        return;
      }
      try {
        const msg = JSON.parse(event.data);
        if (msg.cluster_count > 0) {
          countEl.textContent = t(
            msg.cluster_count === 1 ? "clusters_drawer_count_one" : "clusters_drawer_count_many",
            { count: msg.cluster_count }
          );
        }
        if (msg.stage === "done") {
          closeClusterStream();
          renderClusterCards(eventId, msg.mode || mode, msg.clusters || [], renderKey);
          return;
        }
        const pct = Number(msg.percent || 10);
        let etaHtml = formatFixedDigitsHtml(`${pct} %`);
        if (msg.stage === "avatars") {
          if (!avatarStartTs) avatarStartTs = Date.now();
          if (msg.current > 0 && msg.total > 0 && msg.current < msg.total) {
            const elapsedSec = Math.max(0.15, (Date.now() - avatarStartTs) / 1000);
            const rate = msg.current / elapsedSec;
            if (rate > 0) {
              const remSec = Math.max(1, (msg.total - msg.current) / rate);
              etaHtml = formatFixedDigitsHtml(t("eta_remaining", { time: formatEtaDuration(remSec) }));
            }
          } else if (Date.now() - startTs > 600) {
            etaHtml = formatFixedDigitsHtml(`${pct} %`);
          }
        }
        setClusterHeaderProgress(true, pct, etaHtml);
      } catch {
        closeClusterStream();
        fallbackFetch();
      }
    };

    es.onerror = () => {
      closeClusterStream();
      if (seq !== null && seq !== clusterScheduleSeq) return;
      fallbackFetch();
    };
  }

  // Take a photo out of one or several people's folders, with a single "Undo" for all of them
  async function removeMatchedPhoto(eventId, people, filename, { onRemoved, onUndone } = {}) {
    const url = (p) => `/api/events/${eventId}/matches/${p.id}/${encodeURIComponent(filename)}`;
    const showLatest = (results) => {
      if (!results || !state.results || state.results.event_id !== eventId) return;
      state.results = results;
      lastRenderedClustersKey = "";
      renderResults();
    };
    const names = people.map((p) => p.name).join(", ");
    const removed = [];
    let results = null;
    try {
      for (const p of people) {
        results = (await api(url(p), { method: "DELETE" })).results;
        removed.push(p);
      }
    } catch (err) {
      showToast(err.message, true);
    }
    showLatest(results);
    if (!removed.length) return;
    if (onRemoved) onRemoved(removed.map((p) => p.id));
    if (removed.length < people.length) return;
    showToast(t("toast_match_removed", { name: names }), false, {
      duration: 6000,
      actionLabel: t("btn_undo"),
      onAction: () => restoreMatchedPhoto(eventId, people, filename, onUndone),
    });
  }

  async function restoreMatchedPhoto(eventId, people, filename, onUndone) {
    let out = null;
    let complete = true;
    try {
      for (const p of people) {
        out = await api(`/api/events/${eventId}/matches/${p.id}/${encodeURIComponent(filename)}/restore`, { method: "POST" });
        complete = complete && out.restored;
      }
      const name = people.map((p) => p.name).join(", ");
      showToast(t(complete ? "toast_match_restored" : "toast_match_restored_later", { name }));
      if (complete && onUndone) onUndone();
    } catch (err) {
      showToast(err.message, true);
    }
    if (out && state.results && state.results.event_id === eventId) {
      state.results = out.results;
      lastRenderedClustersKey = "";
      renderResults();
    }
  }

  // One person: removed at once. A group photo: ask whose folder it leaves, everyone by default.
  function askRemoval(anchor, eventId, match, { preselect = null, ...callbacks } = {}) {
    const people = match.person_id
      ? [{ id: match.person_id, name: match.person_name }]
      : (match.people_ids || []).map((id, i) => ({ id, name: match.people_names[i] }));
    if (people.length < 2) {
      if (people.length) removeMatchedPhoto(eventId, people, match.filename, callbacks);
      return;
    }
    const chosen = new Set(preselect || people.map((p) => p.id));
    toggleCheckPanel(anchor, {
      t,
      title: t("remove_from_title"),
      getContent: () => ({
        rows: [
          { heading: t("remove_from_title") },
          ...people.map((p) => ({ id: p.id, label: p.name, checked: chosen.has(p.id) })),
        ],
        onToggle: (id, checked) => {
          if (checked) chosen.add(id);
          else chosen.delete(id);
          refreshCheckPanel();
        },
        footer: {
          label: chosen.size === people.length ? t("btn_remove_all", { n: people.length }) : t("btn_remove_some", { n: chosen.size }),
          primary: true,
          disabled: !chosen.size,
          onClick: (close) => {
            close();
            removeMatchedPhoto(eventId, people.filter((p) => chosen.has(p.id)), match.filename, callbacks);
          },
        },
      }),
    });
  }

  // After a new search: say how many photos were never shown before, and lead straight to them.
  function announceNewPhotos(snap, hadResults) {
    const res = state.results;
    if (!hadResults || !res || res.event_id !== snap.event_id) return;
    const count = Object.values(res.people || {}).reduce((n, p) => n + (p.matches || []).filter((m) => m.is_new).length, 0);
    if (!count) {
      showToast(t("toast_no_new_photos"));
      return;
    }
    showToast(t("toast_new_photos", { count }), false, {
      dismissible: true,
      actionLabel: t("btn_see_new_photos"),
      onAction: () => {
        goToStep(4);
        showResultsView("new", ALL_RESULTS_ID);
      },
    });
  }

  async function addResultsToDb(eventId, personId, filenames = null, triggerBtn = null) {
    const prevText = triggerBtn ? triggerBtn.textContent : "";
    if (triggerBtn) {
      triggerBtn.disabled = true;
      triggerBtn.textContent = t("btn_adding_to_db");
    }
    try {
      const res = await api(`/api/events/${eventId}/results/add-to-db`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ person_id: personId || "all", filenames }),
      });
      if (res && Array.isArray(res.people)) {
        state.people = res.people;
        FA.renderPeople();
        updateRunSummary();
      }
      if ((res.added || 0) > 0) {
        showToast(t("toast_added_to_db_tip", { added: res.added || 0 }), false, {
          dismissible: true,
          actionLabel: t("btn_run_rematch"),
          onAction: () => startJob("rematch"),
        });
      } else {
        showToast(t("toast_added_to_db", { added: res.added || 0, skipped: res.skipped || 0 }));
      }
    } catch (err) {
      showToast(err.message, true);
    } finally {
      if (triggerBtn) {
        triggerBtn.disabled = false;
        triggerBtn.textContent = prevText;
      }
    }
  }

  let progressEtaState = {
    phase: null,
    startTs: 0,
    startCur: 0,
    lastCur: 0,
    lastTs: 0,
    emaRate: 0,
    lastRenderTs: 0,
  };
  let startingJob = false;

  function resetProgressEta() {
    progressEtaState = {
      phase: null,
      startTs: 0,
      startCur: 0,
      lastCur: 0,
      lastTs: 0,
      emaRate: 0,
      lastRenderTs: 0,
    };
    const etaEl = $("progress-eta");
    if (etaEl) {
      etaEl.textContent = "";
      etaEl.classList.add("hidden");
    }
  }

  function formatEtaDuration(seconds) {
    const s = Math.max(1, Math.round(seconds));
    const FSP = "\u2007";
    if (s < 60) {
      return `${String(s).padStart(2, FSP)}s`;
    }
    if (s < 3600) {
      const m = Math.floor(s / 60);
      const rem = s % 60;
      return `${String(m).padStart(2, FSP)}m ${String(rem).padStart(2, "0")}s`;
    }
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    return `${h}h ${String(m).padStart(2, "0")}m`;
  }

  function formatFixedDigitsHtml(text) {
    const escaped = window.FFComponents.escapeHtml(String(text || ""));
    return escaped
      .replace(/\u2007/g, '<span class="tnum-digit">&nbsp;</span>')
      .replace(/[0-9]/g, '<span class="tnum-digit">$&</span>');
  }

  function updateProgressEta(snap, isActive) {
    const etaEl = $("progress-eta");
    if (!etaEl) return;
    const trackable = isActive && (snap.phase === "download" || snap.phase === "index");
    if (!trackable || !snap.total || snap.total <= 0 || snap.current <= 0 || snap.current >= snap.total) {
      if (!trackable || !isActive || snap.current >= snap.total) {
        etaEl.textContent = "";
        etaEl.classList.add("hidden");
      }
      if (snap.phase !== progressEtaState.phase) {
        progressEtaState.phase = snap.phase;
        progressEtaState.startTs = Date.now();
        progressEtaState.startCur = snap.current || 0;
        progressEtaState.lastCur = snap.current || 0;
        progressEtaState.lastTs = progressEtaState.startTs;
        progressEtaState.emaRate = 0;
        progressEtaState.lastRenderTs = 0;
      }
      return;
    }

    const now = Date.now();
    if (progressEtaState.phase !== snap.phase || snap.current < progressEtaState.lastCur) {
      progressEtaState.phase = snap.phase;
      progressEtaState.startTs = now;
      progressEtaState.startCur = snap.current;
      progressEtaState.lastCur = snap.current;
      progressEtaState.lastTs = now;
      progressEtaState.emaRate = 0;
      progressEtaState.lastRenderTs = 0;
      return;
    }

    const deltaItems = snap.current - progressEtaState.lastCur;
    const deltaSec = (now - progressEtaState.lastTs) / 1000;
    if (deltaItems > 0 && deltaSec >= 0.15) {
      const instRate = deltaItems / deltaSec;
      progressEtaState.emaRate =
        progressEtaState.emaRate > 0 ? progressEtaState.emaRate * 0.72 + instRate * 0.28 : instRate;
      progressEtaState.lastCur = snap.current;
      progressEtaState.lastTs = now;
    }

    const elapsedSec = (now - progressEtaState.startTs) / 1000;
    const doneSinceStart = snap.current - progressEtaState.startCur;
    const avgRate = elapsedSec >= 0.4 && doneSinceStart > 0 ? doneSinceStart / elapsedSec : 0;
    const blendedRate =
      avgRate > 0 && progressEtaState.emaRate > 0
        ? avgRate * 0.6 + progressEtaState.emaRate * 0.4
        : avgRate || progressEtaState.emaRate;

    if (blendedRate <= 0) return;
    if (progressEtaState.lastRenderTs && now - progressEtaState.lastRenderTs < 400) return;

    const remSec = (snap.total - snap.current) / blendedRate;
    etaEl.innerHTML = formatFixedDigitsHtml(t("eta_remaining", { time: formatEtaDuration(remSec) }));
    etaEl.classList.remove("hidden");
    progressEtaState.lastRenderTs = now;
  }

  function formatJobMessage(snap) {
    if (!snap) return "";
    if (snap.message_key) {
      const params = Object.assign({}, snap.message_params || {});
      if (params.cur != null && params.tot != null) {
        const width = String(params.tot).length;
        params.cur = String(params.cur).padStart(width, "\u2007");
      }
      return t(snap.message_key, params);
    }
    return snap.message || "";
  }

  /** Profile of the running face search: how to find more people, or how to go faster. Empty = no hint. */
  function renderProgressHint(detail) {
    $("progress-hint").classList.toggle("hidden", !detail);
    if (!detail) return;
    const texts = {
      "progress-hint-title": detail === "standard" ? "progress_hint_better" : "progress_hint_faster",
      "progress-hint-text": `progress_hint_${detail}`,
    };
    for (const [id, key] of Object.entries(texts)) {
      $(id).dataset.i18n = key; // also follows a change of language
      $(id).textContent = t(key);
    }
  }

  function updateProgressUI(snap) {
    $("progress-message").innerHTML = formatFixedDigitsHtml(formatJobMessage(snap));
    const isActive = snap.status !== "completed" && snap.status !== "cancelled" && snap.status !== "error";
    const isIndeterminate = isActive && !(snap.total > 0);
    const fill = $("progress-bar-fill");
    fill.classList.toggle("is-indeterminate", isIndeterminate);
    if (!isIndeterminate) {
      const pct = snap.total > 0 ? Math.min(100, Math.round((snap.current / snap.total) * 100)) : snap.status === "completed" ? 100 : 12;
      fill.style.width = `${pct}%`;
    }

    const isDownloading = isActive && (snap.phase === "scrape" || snap.phase === "download" || snap.phase === "init" || !snap.phase);
    const isScanning = isActive && (snap.phase === "index" || snap.phase === "match");
    $("progress-box").classList.toggle("is-downloading", isDownloading);
    $("progress-box").classList.toggle("is-scanning", isScanning);
    updateProgressEta(snap, isActive);
    renderProgressHint(isActive ? snap.face_detail : "");

    const curIdx = PHASE_ORDER.indexOf(snap.phase);
    document.querySelectorAll(".phase-chip").forEach((chip) => {
      const idx = PHASE_ORDER.indexOf(chip.dataset.phase);
      chip.classList.remove("active", "done");
      if (snap.status === "completed" || (curIdx > idx && idx !== -1)) {
        chip.classList.add("done");
      } else if (idx === curIdx) {
        chip.classList.add("active");
      }
    });
  }

  function showProgressBarInitializing() {
    resetProgressEta();
    $("progress-message").textContent = t("progress_init");
    const fill = $("progress-bar-fill");
    fill.style.width = "34%";
    fill.classList.add("is-indeterminate");
    document.querySelectorAll(".phase-chip").forEach((chip) => chip.classList.remove("active", "done"));
    $("progress-box").classList.remove("hidden", "is-scanning");
    $("progress-box").classList.add("is-downloading");
    renderProgressHint("");
    $("results-not-run").classList.add("hidden");
  }

  function attachJobStream(jobId) {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
    showProgressBarInitializing();
    state.activeJobId = jobId;
    $("btn-run-full").disabled = true;
    if ($("btn-results-rematch")) $("btn-results-rematch").disabled = true;

    const es = new EventSource(`/api/jobs/${jobId}/stream`);
    state.eventSource = es;

    es.onmessage = async (event) => {
      const snap = JSON.parse(event.data);
      updateProgressUI(snap);
      if (snap.status === "completed" || snap.status === "cancelled" || snap.status === "error") {
        es.close();
        state.eventSource = null;
        state.activeJobId = null;
        resetProgressEta();
        $("btn-run-full").disabled = false;
        if (snap.status === "error") {
          showToast(snap.error || t("toast_job_error"), true);
        } else if (snap.status === "completed") {
          $("progress-box").classList.add("hidden");
          $("progress-box").classList.remove("is-downloading", "is-scanning");
          showToast(formatJobMessage(snap));
        } else {
          showToast(t("toast_job_cancelled"));
        }
        const hadResults = Boolean(state.results && state.results.event_id === snap.event_id);
        await FA.refreshAll();
        if (snap.status === "completed") announceNewPhotos(snap, hadResults);
        const st = await api("/api/status");
        updateModelStatus(st.model);
      }
    };

    es.onerror = () => {
      es.close();
      state.eventSource = null;
      state.activeJobId = null;
      resetProgressEta();
      $("progress-box").classList.remove("is-downloading", "is-scanning");
      $("btn-run-full").disabled = false;
      renderCacheStats();
    };
  }

  async function startJob(mode, forceReindex = false) {
    if (state.activeJobId || startingJob) return;
    startingJob = true;
    const resRematchBtn = $("btn-results-rematch");
    const prevResultsRematchDisabled = resRematchBtn ? resRematchBtn.disabled : false;
    $("btn-run-full").disabled = true;
    if (resRematchBtn) resRematchBtn.disabled = true;

    let attached = false;
    try {
      let ev = activeEvent();
      if (!ev) ev = await FA.ensureActiveEvent();

      // Warn before launching analysis if any selected person has 0 validated faces
      // (e.g. only unconfirmed group photos) so the user knows they will be skipped.
      const selIds = new Set(
        Array.isArray(ev.selected_person_ids)
          ? ev.selected_person_ids
          : state.people.map((p) => p.id)
      );
      const unreadySelected = state.people.filter((p) => {
        if (!selIds.has(p.id)) return false;
        const photos = p.photos || [];
        const validCount = photos.filter((ph) => ph.valid).length;
        return validCount === 0;
      });
      if (unreadySelected.length > 0) {
        const names = unreadySelected.map((p) => p.name).join(", ");
        const proceed = await FA.confirmDialog(t("confirm_unvalidated_people", { names }));
        if (!proceed) {
          goToStep(2);
          showToast(t("toast_select_face_first", { names }), true);
          return;
        }
      }

      // Immediately show Step 4 top progress bar so clicking Start search always gives instant feedback
      goToStep(4);
      showProgressBarInitializing();

      await FA.saveActiveEvent(true);
      const endpoint = mode === "rematch" ? `/api/events/${ev.id}/rematch` : `/api/events/${ev.id}/run`;
      const opts = mode === "rematch"
        ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ force_reindex: forceReindex }) }
        : { method: "POST" };
      const job = await api(endpoint, opts);
      attachJobStream(job.job_id);
      attached = true;
    } catch (err) {
      $("progress-box").classList.add("hidden");
      showToast(err.message, true);
    } finally {
      startingJob = false;
      if (!attached) {
        $("btn-run-full").disabled = false;
        if (resRematchBtn) resRematchBtn.disabled = prevResultsRematchDisabled;
      }
    }
  }

  function closeResultsTagsMenu() {
    $("results-tags-menu").classList.add("hidden");
    $("btn-results-tags-menu").setAttribute("aria-expanded", "false");
  }

  function bindResultsHandlers() {
    $("ev-threshold").addEventListener("input", () => {
      const val = Number($("ev-threshold").value);
      $("threshold-value").textContent = val.toFixed(2);
      FA.syncThresholdSliderFill(val);
      updatePresetPills(val);
    });
    document.querySelectorAll(".pill-btn-dark[data-threshold]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const val = Number(btn.dataset.threshold);
        $("ev-threshold").value = val.toFixed(2);
        $("threshold-value").textContent = val.toFixed(2);
        FA.syncThresholdSliderFill(val);
        updatePresetPills(val);
      });
    });

    $("ev-pet-threshold").addEventListener("input", () => {
      const val = Number($("ev-pet-threshold").value);
      $("pet-threshold-value").textContent = val.toFixed(2);
      FA.syncPetThresholdSliderFill(val);
      updatePetPresetPills(val);
    });
    document.querySelectorAll(".pill-btn-dark[data-pet-threshold]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const val = Number(btn.dataset.petThreshold);
        $("ev-pet-threshold").value = val.toFixed(2);
        $("pet-threshold-value").textContent = val.toFixed(2);
        FA.syncPetThresholdSliderFill(val);
        updatePetPresetPills(val);
      });
    });

    $("btn-run-full").addEventListener("click", () => startJob("full"));
    if ($("btn-results-rematch")) {
      $("btn-results-rematch").addEventListener("click", () => {
        const hasEmb = Boolean(state.cacheStats && state.cacheStats.has_embeddings);
        startJob(hasEmb ? "rematch" : "full");
      });
    }
    if ($("btn-pet-sensitivity-action")) {
      $("btn-pet-sensitivity-action").addEventListener("click", async () => {
        const action = $("btn-pet-sensitivity-action").dataset.action;
        if (action === "download-pet-model") {
          if (FA.openSettingsModal) await FA.openSettingsModal({ scrollTo: "pet" });
        } else if (action === "add-pet-refs") {
          goToStep(2);
          const petBtn = document.querySelector('#new-person-kind-group .kind-btn[data-kind="pet"]');
          if (petBtn) petBtn.click();
          const nameInp = $("new-person-name");
          if (nameInp) nameInp.focus();
        }
      });
    }
    $("btn-cancel-job").addEventListener("click", async () => {
      if (state.activeJobId) await api(`/api/jobs/${state.activeJobId}/cancel`, { method: "POST" });
    });

    $("btn-clear-cache").addEventListener("click", async () => {
      const ev = activeEvent();
      if (!ev) return;
      if (!(await FA.confirmDialog(t("confirm_clear_cache")))) return;
      await api(`/api/events/${ev.id}/cache`, { method: "DELETE" });
      await FA.refreshAll();
      showToast(t("toast_cache_cleared"));
    });

    $("results-sort").addEventListener("change", () => {
      state.resultsSort = $("results-sort").value || "score_desc";
      renderResults();
    });

    $("btn-download-results-zip").addEventListener("click", () => {
      const res = state.results;
      if (!res || !res.event_id) return;
      const personParam =
        !state.activeResultsPersonId || state.activeResultsPersonId === ALL_RESULTS_ID
          ? "all"
          : state.activeResultsPersonId;
      const url = `/api/events/${res.event_id}/results/zip?person_id=${encodeURIComponent(personParam)}`;
      const a = document.createElement("a");
      a.href = url;
      a.download = "";
      document.body.appendChild(a);
      a.click();
      a.remove();
    });

    $("btn-add-results-to-db").addEventListener("click", async () => {
      const res = state.results;
      if (!res || !res.event_id) return;
      const personParam =
        !state.activeResultsPersonId || state.activeResultsPersonId === ALL_RESULTS_ID
          ? "all"
          : state.activeResultsPersonId;
      await addResultsToDb(res.event_id, personParam, null, $("btn-add-results-to-db"));
    });

    $("btn-results-tags-menu").addEventListener("click", (e) => {
      e.stopPropagation();
      const menu = $("results-tags-menu");
      const willOpen = menu.classList.contains("hidden");
      menu.classList.toggle("hidden", !willOpen);
      $("btn-results-tags-menu").setAttribute("aria-expanded", String(willOpen));
    });

    $("btn-apply-results-tags").addEventListener("click", async () => {
      const res = state.results;
      if (!res || !res.event_id) return;
      const btn = $("btn-apply-results-tags");
      const labelSpan = btn.querySelector("[data-i18n]") || btn;
      const prev = labelSpan.textContent;
      btn.disabled = true;
      labelSpan.textContent = t("btn_applying_tags");
      const personParam =
        !state.activeResultsPersonId || state.activeResultsPersonId === ALL_RESULTS_ID
          ? "all"
          : state.activeResultsPersonId;
      const customRaw = ($("results-custom-tag-input").value || "").trim();
      try {
        const out = await api(`/api/events/${res.event_id}/results/apply-tags`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            person_id: personParam,
            include_person: $("tag-opt-person").checked,
            include_event: $("tag-opt-event").checked,
            include_location: $("tag-opt-location").checked,
            include_date: $("tag-opt-date").checked,
            include_category: $("tag-opt-category").checked,
            custom_tags: customRaw ? [customRaw] : [],
          }),
        });
        if (out && out.results) {
          state.results = out.results;
          renderResults();
        }
        closeResultsTagsMenu();
        showToast(t("toast_tags_applied", { tagged: out.tagged || 0 }));
      } catch (err) {
        showToast(err.message, true);
      } finally {
        btn.disabled = false;
        labelSpan.textContent = prev;
      }
    });

    $("lightbox-add-db").addEventListener("click", async () => {
      if ($("lightbox").classList.contains("hidden")) return;
      if (state.lightboxMode === "cluster") {
        if (state.activeClusterLightbox && typeof state.activeClusterLightbox.onPromote === "function") {
          await state.activeClusterLightbox.onPromote();
        }
        return;
      }
      if (state.lightboxMode !== "results") return;
      const m = state.lightboxMatches[state.lightboxIndex];
      if (!m || !state.lightboxEventId) return;
      const pid = state.lightboxPersonId || m.person_id || "all";
      await addResultsToDb(state.lightboxEventId, pid, [m.filename], $("lightbox-add-db"));
    });

    $("btn-open-results-folder").addEventListener("click", async () => {
      const res = state.results;
      if (!res) return;
      const ev = activeEvent();
      const isAllMode = !state.activeResultsPersonId || state.activeResultsPersonId === ALL_RESULTS_ID;
      const entry = !isAllMode && state.activeResultsPersonId ? res.people[state.activeResultsPersonId] : null;
      const target = isAllMode
        ? (res.event_folder || (ev && ev.output_dir) || "")
        : ((entry && entry.folder_path) || res.event_folder || (ev && ev.output_dir) || "");
      const fallbackPath = (ev && ev.output_dir) || res.event_folder || "";
      try {
        const isTauri = Boolean(
          window.__TAURI__ && window.__TAURI__.core && typeof window.__TAURI__.core.invoke === "function"
        );
        if (isTauri) {
          const resolved = await api("/api/open-folder", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ path: target, fallback_path: fallbackPath, resolve_only: true }),
          });
          if (resolved && resolved.opened) {
            await window.__TAURI__.core.invoke("open_folder_native", { path: resolved.opened });
          }
        } else {
          await api("/api/open-folder", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ path: target, fallback_path: fallbackPath }),
          });
        }
      } catch (err) {
        showToast(err.message, true);
      }
    });
    if ($("burst-modal-close")) $("burst-modal-close").addEventListener("click", closeBurstModal);
    if ($("burst-modal-backdrop")) $("burst-modal-backdrop").addEventListener("click", closeBurstModal);
    if ($("btn-burst-apply")) $("btn-burst-apply").addEventListener("click", applyBurstSelection);
  }

  Object.assign(FA, {
    updateRunSummary,
    updatePresetPills,
    updatePetPresetPills,
    renderCacheStats,
    renderPetSensitivityState,
    loadResultsForActiveEvent,
    renderResults,
    askRemoval,
    attachJobStream,
    closeResultsTagsMenu,
    closeBurstModal,
    setClusterThumbQueuePaused,
    bindResultsHandlers,
  });
})();
