/* Focal — Step 4 (Job Progress, Cache Stats, Results Grid, EXIF Tags & ZIP) */
(() => {
  const FA = window.FocalApp;
  const { ALL_RESULTS_ID, $, state, showToast, activeEvent, updateAllSliders, goToStep, updateModelStatus } = FA;
  const { t, getLocale } = window.I18N;
  const { request: api } = window.FFApi;
  const { createResultPhotoCard } = window.FFComponents;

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

  function renderCacheStats() {
    const cs = state.cacheStats || { cached_photos: 0, has_embeddings: false, size_mb: 0 };
    $("cache-stats-text").textContent = t("cache_stats", {
      photos: cs.cached_photos,
      mb: cs.size_mb,
      emb: cs.has_embeddings ? t("cache_emb_ready") : "",
    });
    const rematchBtn = $("btn-run-rematch");
    rematchBtn.classList.toggle("hidden", !cs.has_embeddings);
    rematchBtn.disabled = !cs.has_embeddings || Boolean(state.activeJobId);

    const forceBtn = $("btn-force-reindex");
    forceBtn.classList.toggle("hidden", !cs.cached_photos || cs.cached_photos <= 0);
    forceBtn.disabled = Boolean(state.activeJobId);

    const resBtn = $("btn-results-rematch");
    resBtn.disabled = Boolean(state.activeJobId);
    resBtn.textContent = cs.has_embeddings ? t("btn_run_rematch") : t("btn_run_redownload");
    resBtn.title = cs.has_embeddings ? t("title_rematch") : t("title_redownload");
    const ev = activeEvent();
    if (ev && ev.last_run_at) {
      const d = new Date(ev.last_run_at);
      $("last-run-text").textContent = t("last_run", { date: d.toLocaleString(getLocale()) });
    } else {
      $("last-run-text").textContent = "";
    }
  }

  async function loadResultsForActiveEvent() {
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
    if (mode === "date_asc" || mode === "date_desc") {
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

  function renderResults() {
    const section = $("results-section");
    const notRun = $("results-not-run");
    const ctaWrap = $("results-cta-wrap");
    const res = state.results;
    if (!res || !res.people) {
      section.classList.add("hidden");
      ctaWrap.classList.add("hidden");
      notRun.classList.toggle("hidden", Boolean(state.activeJobId));
      $("tab-matches-count").textContent = "0";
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
    $("tab-matches-count").textContent = String(allAggregated.length);

    const validPersonIds = new Set(peopleEntries.map((p) => p.person_id));
    state.resultsCooccurIds = (state.resultsCooccurIds || []).filter((id) => validPersonIds.has(id));

    if (
      !state.activeResultsPersonId ||
      (state.activeResultsPersonId !== ALL_RESULTS_ID && !res.people[state.activeResultsPersonId])
    ) {
      state.activeResultsPersonId = peopleEntries.length > 1 ? ALL_RESULTS_ID : (peopleEntries[0] ? peopleEntries[0].person_id : ALL_RESULTS_ID);
    }

    const tabsEl = $("results-person-tabs");
    tabsEl.innerHTML = "";
    const allTab = document.createElement("button");
    allTab.type = "button";
    allTab.className = "filter-tab" + (state.activeResultsPersonId === ALL_RESULTS_ID ? " active" : "");
    allTab.textContent = t("results_tab_all", { count: allAggregated.length });
    allTab.addEventListener("click", () => {
      state.activeResultsPersonId = ALL_RESULTS_ID;
      renderResults();
    });
    tabsEl.appendChild(allTab);

    for (const entry of peopleEntries) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "filter-tab" + (entry.person_id === state.activeResultsPersonId ? " active" : "");
      btn.textContent = `${entry.person_name} (${(entry.matches || []).length})`;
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

    const rawList = isAllMode
      ? allAggregated
      : ((activeEntry && activeEntry.matches) || []).map((m) => {
          const ids = [activeEntry.person_id];
          const names = [activeEntry.person_name];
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
          onRemove: isAllMode
            ? null
            : async (fname) => {
                try {
                  await removeMatchedPhoto(evId, activeEntry.person_id, activeEntry.person_name, fname);
                } catch (err) {
                  showToast(err.message, true);
                }
              },
        })
      );
    });
  }

  async function removeMatchedPhoto(eventId, personId, personName, filename) {
    const out = await api(`/api/events/${eventId}/matches/${personId}/${encodeURIComponent(filename)}`, {
      method: "DELETE",
    });
    state.results = out.results;
    renderResults();
    showToast(t("toast_match_removed", { name: personName }));
    return out.results;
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
      showToast(t("toast_added_to_db", { added: res.added || 0, skipped: res.skipped || 0 }));
    } catch (err) {
      showToast(err.message, true);
    } finally {
      if (triggerBtn) {
        triggerBtn.disabled = false;
        triggerBtn.textContent = prevText;
      }
    }
  }

  function formatJobMessage(snap) {
    if (!snap) return "";
    if (snap.message_key) {
      return t(snap.message_key, snap.message_params || {});
    }
    return snap.message || "";
  }

  function updateProgressUI(snap) {
    $("progress-message").textContent = formatJobMessage(snap);
    const pct = snap.total > 0 ? Math.min(100, Math.round((snap.current / snap.total) * 100)) : snap.status === "completed" ? 100 : 12;
    $("progress-bar-fill").style.width = `${pct}%`;

    const isActive = snap.status !== "completed" && snap.status !== "cancelled" && snap.status !== "error";
    const isDownloading = isActive && (snap.phase === "scrape" || snap.phase === "download");
    const isScanning = isActive && (snap.phase === "index" || snap.phase === "match");
    $("progress-box").classList.toggle("is-downloading", isDownloading);
    $("progress-box").classList.toggle("is-scanning", isScanning);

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

  function attachJobStream(jobId) {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
    state.activeJobId = jobId;
    $("progress-box").classList.remove("hidden", "is-downloading", "is-scanning");
    $("results-not-run").classList.add("hidden");
    $("btn-run-full").disabled = true;
    $("btn-run-rematch").disabled = true;
    $("btn-results-rematch").disabled = true;

    const es = new EventSource(`/api/jobs/${jobId}/stream`);
    state.eventSource = es;

    es.onmessage = async (event) => {
      const snap = JSON.parse(event.data);
      updateProgressUI(snap);
      if (snap.status === "completed" || snap.status === "cancelled" || snap.status === "error") {
        es.close();
        state.eventSource = null;
        state.activeJobId = null;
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
        await FA.refreshAll();
        const st = await api("/api/status");
        updateModelStatus(st.model);
      }
    };

    es.onerror = () => {
      es.close();
      state.eventSource = null;
      state.activeJobId = null;
      $("progress-box").classList.remove("is-downloading", "is-scanning");
      $("btn-run-full").disabled = false;
      renderCacheStats();
    };
  }

  async function startJob(mode, forceReindex = false) {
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

    await FA.saveActiveEvent(true);
    try {
      const endpoint = mode === "rematch" ? `/api/events/${ev.id}/rematch` : `/api/events/${ev.id}/run`;
      const opts = mode === "rematch"
        ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ force_reindex: forceReindex }) }
        : { method: "POST" };
      const job = await api(endpoint, opts);
      goToStep(4);
      attachJobStream(job.job_id);
    } catch (err) {
      showToast(err.message, true);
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
    $("btn-run-rematch").addEventListener("click", () => startJob("rematch"));
    $("btn-force-reindex").addEventListener("click", () => startJob("rematch", true));
    $("btn-results-rematch").addEventListener("click", () => {
      const hasEmb = Boolean(state.cacheStats && state.cacheStats.has_embeddings);
      startJob(hasEmb ? "rematch" : "full");
    });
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
      if ($("lightbox").classList.contains("hidden") || state.lightboxMode !== "results") return;
      const m = state.lightboxMatches[state.lightboxIndex];
      if (!m || !state.lightboxEventId) return;
      const pid = state.lightboxPersonId || "all";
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
        await api("/api/open-folder", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ path: target, fallback_path: fallbackPath }),
        });
      } catch (err) {
        showToast(err.message, true);
      }
    });
  }

  Object.assign(FA, {
    updateRunSummary,
    updatePresetPills,
    updatePetPresetPills,
    renderCacheStats,
    loadResultsForActiveEvent,
    renderResults,
    removeMatchedPhoto,
    attachJobStream,
    closeResultsTagsMenu,
    bindResultsHandlers,
  });
})();
