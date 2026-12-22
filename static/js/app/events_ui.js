/* Focal — Step 1 (Source & Probe), Drawer & Step 3 (Event Config) */
(() => {
  const FA = window.FocalApp;
  const { $, state, showToast, activeEvent, sanitizeDisplayName, addDaysIso, updateAllSliders, syncScrollLock, setDrawerOpen, goToStep } = FA;
  const { t } = window.I18N;
  const { request: api } = window.FFApi;
  const { createEventListItem, createGeoOption, renderSubgalleryChecklist } = window.FFComponents;

  let pendingProbeContext = null;

  async function deleteEventById(ev) {
    if (!ev) return;
    if (!(await FA.confirmDialog(t("confirm_delete_event", { name: ev.name })))) return;
    await api(`/api/events/${ev.id}`, { method: "DELETE" });
    if (state.activeEventId === ev.id) {
      state.activeEventId = null;
      goToStep(1);
    }
    await FA.refreshAll();
    showToast(t("toast_event_deleted"));
  }

  async function renameEventById(ev) {
    if (!ev) return;
    const next = await FA.promptDialog(t("prompt_rename_event"), ev.name || "");
    if (!next || !next.trim() || next.trim() === ev.name) return;
    const updated = await api(`/api/events/${ev.id}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: next.trim() }),
    });
    await FA.refreshAll();
    showToast(t("toast_event_renamed", { name: updated.name }));
  }

  function closeAllEventMenus() {
    document.querySelectorAll(".event-menu-wrap.is-open").forEach((w) => {
      w.classList.remove("is-open");
      const d = w.querySelector(".event-dropdown");
      const b = w.querySelector(".event-menu-btn");
      if (d) d.classList.add("hidden");
      if (b) b.setAttribute("aria-expanded", "false");
    });
  }

  function renderEventList() {
    const list = $("event-list");
    list.innerHTML = "";
    const total = state.events.length;
    if (!total) {
      const emptyLi = document.createElement("li");
      emptyLi.className = "event-list-empty";
      emptyLi.textContent = t("events_empty");
      list.appendChild(emptyLi);
      return;
    }
    state.events.forEach((ev, idx) => {
      const cs = ev.cache_stats || {};
      const mbVal = cs.size_mb != null ? cs.size_mb : 0;
      const cacheLabel = mbVal > 0 ? t("drawer_cache_mb", { mb: mbVal }) : "";
      const clearCacheLabel = t("btn_clear_cache_mb", { mb: mbVal });
      list.appendChild(
        createEventListItem(ev, {
          isActive: ev.id === state.activeEventId,
          canDelete: true,
          openUp: total > 2 && idx >= total - 2,
          noLocationLabel: t("no_location"),
          cacheLabel,
          clearCacheLabel,
          renameLabel: t("btn_rename_event"),
          deleteLabel: t("btn_delete"),
          optionsLabel: t("title_event_actions"),
          onSelect: async (chosen) => {
            closeAllEventMenus();
            state.activeEventId = chosen.id;
            state.activeResultsPersonId = null;
            renderEventList();
            renderActiveEventForm();
            FA.renderPeople();
            await FA.loadResultsForActiveEvent();
            setDrawerOpen(false);
          },
          onRename: async (chosen) => {
            try {
              await renameEventById(chosen);
            } catch (err) {
              showToast(err.message, true);
            }
          },
          onClearCache: async (chosen) => {
            try {
              if (!(await FA.confirmDialog(t("confirm_clear_cache")))) return;
              await api(`/api/events/${chosen.id}/cache`, { method: "DELETE" });
              await FA.refreshAll();
              showToast(t("toast_cache_cleared"));
            } catch (err) {
              showToast(err.message, true);
            }
          },
          onDelete: async (chosen) => {
            try {
              await deleteEventById(chosen);
            } catch (err) {
              showToast(err.message, true);
            }
          },
        })
      );
    });
  }

  function renderQualityOptions(ev) {
    const field = $("quality-select-field");
    const select = $("ev-quality");
    const choices = (ev && Array.isArray(ev.quality_choices) ? ev.quality_choices : []) || [];
    if (choices.length < 2) {
      field.classList.add("hidden");
      select.innerHTML = "";
      return;
    }
    const labelMap = {
      best: t("quality_best"),
      high: t("quality_high"),
      standard: t("quality_standard"),
    };
    select.innerHTML = "";
    for (const ch of choices) {
      const opt = document.createElement("option");
      opt.value = ch.id;
      opt.textContent = labelMap[ch.id] || ch.label || ch.id;
      select.appendChild(opt);
    }
    select.value = (ev && ev.selected_quality) || choices[0].id || "best";
    field.classList.remove("hidden");
  }

  function currentSourceType() {
    const active = document.querySelector(".seg-btn.active");
    return active ? active.dataset.sourceType : "url";
  }

  function renderSubgalleriesUI(ev) {
    const subs = ev && Array.isArray(ev.subgalleries) ? ev.subgalleries : [];
    const selected = ev && Array.isArray(ev.selected_subgalleries) ? ev.selected_subgalleries : subs.map((s) => s.url);
    const stype = currentSourceType();
    const hasSubs = subs.length > 0 && stype === "url";

    const warnBanner = $("step3-probe-warning");
    const warnDetail = ev && ev.probe_warning ? String(ev.probe_warning).trim() : "";
    if (warnDetail && stype === "url") {
      warnBanner.textContent = t("probe_subgallery_warning", { detail: warnDetail });
      warnBanner.classList.remove("hidden");
    } else {
      warnBanner.classList.add("hidden");
      warnBanner.textContent = "";
    }

    const step3Field = $("step3-subgalleries-field");
    const step3List = $("step3-subgalleries-list");
    const step1Panel = $("step1-subgalleries-panel");
    const step1List = $("step1-subgalleries-list");

    const onSubChange = async (nextSelected) => {
      const targetEv = activeEvent();
      if (!targetEv) return;
      targetEv.selected_subgalleries = nextSelected;
      renderSubgalleriesUI(targetEv);
      try {
        await saveActiveEvent(true);
      } catch {}
    };

    if (!hasSubs) {
      step3Field.classList.add("hidden");
      step3List.innerHTML = "";
      step1Panel.classList.add("hidden");
      step1List.innerHTML = "";
      return;
    }

    step3Field.classList.remove("hidden");
    renderSubgalleryChecklist(step3List, subs, selected, { t, onChange: onSubChange });
    renderSubgalleryChecklist(step1List, subs, selected, { t, onChange: onSubChange });
  }

  function syncRangeFill(input, val) {
    if (!input) return;
    const min = Number(input.min || 0.25);
    const max = Number(input.max || 0.65);
    const pct = Math.max(0, Math.min(100, ((val - min) / (max - min)) * 100));
    input.style.setProperty("--range-pct", `${pct.toFixed(1)}%`);
  }

  function syncThresholdSliderFill(val) {
    syncRangeFill($("ev-threshold"), val);
  }

  function syncPetThresholdSliderFill(val) {
    syncRangeFill($("ev-pet-threshold"), val);
  }

  let settingsMap = null;

  function ensureSettingsGpsMap() {
    if (settingsMap || !window.FocalMap) return settingsMap;
    const el = $("settings-gps-map");
    if (!el) return null;
    settingsMap = window.FocalMap.createMap(el, {
      lat: null,
      lon: null,
      defaultLat: 48.8566,
      defaultLon: 2.3522,
      defaultZoom: 11,
      zoom: 11,
      interactivePin: true,
      onPinChange: (lat, lon) => {
        $("ev-loc-lat").value = lat.toFixed(6);
        $("ev-loc-lon").value = lon.toFixed(6);
        updateGpsSummary({ skipMapSync: true });
      },
    });
    return settingsMap;
  }

  function resizeSettingsMap() {
    if (settingsMap) settingsMap.resize();
  }

  function syncStep1PrimaryButton() {
    const stype = currentSourceType();
    const raw = ($("hero-source-input") && $("hero-source-input").value.trim()) || "";
    const lbl = $("btn-step1-next-label");
    const arrow = $("btn-step1-next-arrow");
    const isBrowseMode = stype === "folder" && !raw;
    if (lbl) lbl.textContent = isBrowseMode ? t("btn_browse") : t("btn_continue");
    if (arrow) arrow.classList.toggle("hidden", isBrowseMode);
  }

  function setSourceTypeUI(sourceType) {
    document.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.sourceType === sourceType);
    });
    $("source-url-field").classList.toggle("hidden", sourceType !== "url");
    $("access-code-field").classList.toggle("hidden", sourceType !== "url");
    $("source-folder-field").classList.toggle("hidden", sourceType !== "folder");
    const dropCue = $("hero-drop-cue");
    if (dropCue) dropCue.classList.toggle("hidden", sourceType !== "folder");
    const heroInput = $("hero-source-input");
    if (heroInput) {
      heroInput.placeholder = sourceType === "folder" ? t("ph_hero_source_folder") : t("ph_hero_source_url");
    }
    syncStep1PrimaryButton();
    renderSubgalleriesUI(activeEvent());
    requestAnimationFrame(updateAllSliders);
  }

  function updateOutputTreePreview() {
    const base = ($("ev-output-dir").value || state.defaultOutputDir || "~/Downloads/Focal").replace(/[/\\]+$/, "");
    const evName = sanitizeDisplayName($("ev-name").value, "Event");
    const ev = activeEvent();
    const selIds = ev ? ev.selected_person_ids || [] : [];
    const names = state.people
      .filter((p) => selIds.includes(p.id))
      .map((p) => sanitizeDisplayName(p.name, "Person"));
    const samplePeople = names.length ? names.slice(0, 3) : ["Person A", "Person B"];
    const lines = [`${base}/`, `└── ${evName}/`];
    samplePeople.forEach((n, idx) => {
      const branch = idx === samplePeople.length - 1 && names.length <= 3 ? "└──" : "├──";
      lines.push(`    ${branch} ${n}/`);
    });
    if (names.length > 3) {
      lines.push(`    └── … (+${names.length - 3})`);
    }
    $("output-tree-preview").textContent = lines.join("\n");
  }

  function updateGpsSummary({ skipMapSync = false } = {}) {
    const enabled = $("ev-gps-toggle").checked;
    $("gps-fields-wrap").style.opacity = enabled ? "1" : "0.4";
    const lat = $("ev-loc-lat").value;
    const lon = $("ev-loc-lon").value;
    const label = $("geo-search-input").value.trim();
    const strip = $("gps-summary");
    if (!skipMapSync) {
      const m = ensureSettingsGpsMap();
      if (m) {
        if (lat !== "" && lon !== "") m.setView(Number(lat), Number(lon), 14);
        else m.setView(null, null);
      }
    }
    if (enabled && lat !== "" && lon !== "") {
      strip.classList.remove("hidden");
      strip.textContent = t("gps_ready", {
        label: label || t("custom_place"),
        lat: Number(lat).toFixed(5),
        lon: Number(lon).toFixed(5),
      });
    } else {
      strip.classList.add("hidden");
    }
  }

  async function loadCameraOffsetsForEvent(ev) {
    const wrap = $("camera-offsets-wrap");
    const listEl = $("camera-offsets-list");
    if (!wrap || !listEl) return;
    const enabled = $("ev-date-toggle").checked;
    if (!ev || !ev.id || !enabled) {
      wrap.classList.add("hidden");
      return;
    }
    try {
      const res = await api(`/api/events/${ev.id}/cameras`);
      const cams = (res && Array.isArray(res.cameras)) ? res.cameras : [];
      if (!cams.length) {
        wrap.classList.add("hidden");
        listEl.innerHTML = "";
        return;
      }
      const savedOffsets = (ev.date_config && ev.date_config.camera_offsets) || {};
      listEl.innerHTML = "";
      for (const cam of cams) {
        const row = document.createElement("div");
        row.className = "camera-offset-row";
        const info = document.createElement("div");
        info.className = "camera-offset-info";
        const nameEl = document.createElement("span");
        nameEl.className = "camera-offset-name";
        nameEl.textContent = cam.model;
        const metaEl = document.createElement("span");
        metaEl.className = "camera-offset-meta";
        metaEl.textContent = t("camera_offset_meta", { count: cam.count, first: cam.first_time || "—" });
        info.appendChild(nameEl);
        info.appendChild(metaEl);

        const inp = document.createElement("input");
        inp.type = "number";
        inp.step = "1";
        inp.min = "-1440";
        inp.max = "1440";
        inp.className = "input-dark camera-offset-input";
        inp.dataset.cameraModel = cam.model;
        inp.placeholder = "0";
        inp.value = savedOffsets[cam.model] != null ? String(savedOffsets[cam.model]) : "0";
        row.appendChild(info);
        row.appendChild(inp);
        listEl.appendChild(row);
      }
      wrap.classList.remove("hidden");
    } catch {
      wrap.classList.add("hidden");
    }
  }

  function collectCameraOffsetsFromUI() {
    const out = {};
    document.querySelectorAll("#camera-offsets-list .camera-offset-input").forEach((inp) => {
      const model = inp.dataset.cameraModel;
      const val = parseInt(inp.value, 10);
      if (model && Number.isFinite(val) && val !== 0) {
        out[model] = Math.max(-1440, Math.min(1440, val));
      }
    });
    return out;
  }

  function updateDateSummary() {
    const enabled = $("ev-date-toggle").checked;
    $("date-fields-wrap").style.opacity = enabled ? "1" : "0.4";
    if (!enabled && $("camera-offsets-wrap")) {
      $("camera-offsets-wrap").classList.add("hidden");
    } else if (enabled) {
      loadCameraOffsetsForEvent(activeEvent());
    }
    const strip = $("date-summary");
    const sd = $("ev-start-date").value;
    const st = $("ev-start-time").value || "20:00";
    let ed = $("ev-end-date").value || sd;
    const et = $("ev-end-time").value || st;

    if (!enabled || !sd) {
      strip.classList.add("hidden");
      return;
    }

    const startMs = Date.parse(`${sd}T${st}:00`);
    let endMs = Date.parse(`${ed}T${et}:00`);
    if (endMs < startMs) {
      ed = addDaysIso(sd, 1);
      endMs = Date.parse(`${ed}T${et}:00`);
    }

    const startDay = sd.slice(5).split("-").reverse().join("/");
    const endDay = ed.slice(5).split("-").reverse().join("/");
    const dayDiff = Math.max(1, Math.round((Date.parse(`${ed}T00:00:00Z`) - Date.parse(`${sd}T00:00:00Z`)) / 86400000) + 1);

    strip.classList.remove("hidden");
    if (dayDiff > 1) {
      strip.textContent = t("date_summary_multi", {
        days: dayDiff,
        start: `${startDay} ${st}`,
        end: `${endDay} ${et}`,
      });
    } else {
      strip.textContent = t("date_summary_single", {
        start: `${startDay} ${st}`,
        end: et,
      });
    }
  }

  function autoAdjustOvernightEndDate() {
    const sd = $("ev-start-date").value;
    const st = $("ev-start-time").value;
    const ed = $("ev-end-date").value;
    const et = $("ev-end-time").value;
    if (sd && st && et && et < st && (!ed || ed <= sd)) {
      $("ev-end-date").value = addDaysIso(sd, 1);
    } else if (sd && (!ed || ed < sd)) {
      $("ev-end-date").value = sd;
    }
    updateDateSummary();
  }

  function renderActiveEventForm() {
    const ev = activeEvent();
    const heroTitle = ev ? ev.name : t("default_hero_title");
    $("active-event-heading").textContent = heroTitle;
    $("people-section-desc").textContent = t("people_section_desc", { event: ev ? ev.name : t("default_hero_title") });
    $("btn-delete-event").disabled = !ev;
    if (!ev) {
      $("ev-name").value = "";
      $("ev-source-url").value = "";
      $("ev-source-folder").value = "";
      $("hero-source-input").value = "";
      $("ev-output-dir").value = state.defaultOutputDir || "";
      $("ev-access-code").value = "";
      $("access-code-field").classList.toggle("hidden", currentSourceType() !== "url");
      $("ev-filter-blurry").checked = false;
      $("ev-filter-duplicates").checked = false;
      if ($("ev-cluster-mode")) $("ev-cluster-mode").value = "cooccurring";
      renderQualityOptions(null);
      renderSubgalleriesUI(null);
      $("geo-search-input").value = "";
      $("ev-loc-lat").value = "";
      $("ev-loc-lon").value = "";
      $("geo-results").classList.add("hidden");
      syncStep1PrimaryButton();
      updateGpsSummary();
      updateDateSummary();
      updateOutputTreePreview();
      FA.updateRunSummary();
      return;
    }

    $("ev-name").value = ev.name || "";
    setSourceTypeUI(ev.source_type || "url");
    if (ev.source_type === "folder") {
      $("ev-source-folder").value = ev.source || "";
      $("ev-source-url").value = "";
    } else {
      $("ev-source-url").value = ev.source || "";
      $("ev-source-folder").value = "";
    }
    $("hero-source-input").value = ev.source || "";
    $("ev-output-dir").value = ev.output_dir || state.defaultOutputDir || "";
    $("ev-access-code").value = ev.access_code || "";
    $("access-code-field").classList.toggle("hidden", (ev.source_type || "url") !== "url");
    $("ev-filter-blurry").checked = Boolean(ev.filter_blurry);
    $("ev-filter-duplicates").checked = Boolean(ev.filter_duplicates);
    if ($("ev-cluster-mode")) $("ev-cluster-mode").value = ev.cluster_mode || "cooccurring";
    renderQualityOptions(ev);
    renderSubgalleriesUI(ev);

    const loc = ev.location || {};
    $("ev-gps-toggle").checked = loc.apply_if_missing !== false;
    $("ev-gps-mode").value = loc.gps_mode === "overwrite" ? "overwrite" : "hybrid";
    $("geo-search-input").value = loc.label || "";
    $("ev-loc-lat").value = loc.lat != null ? loc.lat : "";
    $("ev-loc-lon").value = loc.lon != null ? loc.lon : "";
    $("geo-results").classList.add("hidden");
    syncStep1PrimaryButton();
    updateGpsSummary();

    const dc = ev.date_config || {};
    $("ev-date-toggle").checked = Boolean(dc.enabled);
    $("ev-start-date").value = dc.start_date || "";
    $("ev-start-time").value = dc.start_time || "20:00";
    $("ev-end-date").value = dc.end_date || "";
    $("ev-end-time").value = dc.end_time || "05:00";
    $("ev-date-mode").value = dc.mode || "fix_missing_or_suspect";
    autoAdjustOvernightEndDate();

    const thr = Number(ev.threshold ?? 0.42).toFixed(2);
    $("ev-threshold").value = thr;
    $("threshold-value").textContent = thr;
    syncThresholdSliderFill(Number(thr));
    FA.updatePresetPills(Number(thr));

    const petThr = Number(ev.pet_threshold ?? 0.45).toFixed(2);
    $("ev-pet-threshold").value = petThr;
    $("pet-threshold-value").textContent = petThr;
    syncPetThresholdSliderFill(Number(petThr));
    FA.updatePetPresetPills(Number(petThr));

    updateOutputTreePreview();
    FA.updateRunSummary();
  }

  async function ensureActiveEvent() {
    let ev = activeEvent();
    if (ev) return ev;
    const stype = currentSourceType();
    const source = stype === "folder" ? $("ev-source-folder").value.trim() : $("ev-source-url").value.trim();
    const typedName = $("ev-name").value.trim();
    const created = await api("/api/events", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: typedName || t("default_hero_title"),
        source_type: stype,
        source,
      }),
    });
    state.events.push(created);
    state.activeEventId = created.id;
    renderEventList();
    return created;
  }

  async function saveActiveEvent(silent = false) {
    let ev = activeEvent();
    if (!ev) {
      const stype = currentSourceType();
      const source = stype === "folder" ? $("ev-source-folder").value.trim() : $("ev-source-url").value.trim();
      const typedName = $("ev-name").value.trim();
      if (silent && !source && !typedName) return;
      ev = await ensureActiveEvent();
    }
    const stype = currentSourceType();
    const source = stype === "folder" ? $("ev-source-folder").value.trim() : $("ev-source-url").value.trim();
    const latRaw = $("ev-loc-lat").value.trim();
    const lonRaw = $("ev-loc-lon").value.trim();
    const sdVal = $("ev-start-date").value;
    const stVal = $("ev-start-time").value || "20:00";
    let edVal = $("ev-end-date").value || sdVal;
    const etVal = $("ev-end-time").value || "05:00";
    if (sdVal && stVal && etVal && etVal < stVal && (!edVal || edVal <= sdVal)) {
      edVal = addDaysIso(sdVal, 1);
      $("ev-end-date").value = edVal;
    }
    const payload = {
      name: $("ev-name").value.trim() || t("default_hero_title"),
      source_type: stype,
      source,
      output_dir: $("ev-output-dir").value.trim(),
      location: {
        label: $("geo-search-input").value.trim(),
        lat: latRaw !== "" ? Number(latRaw) : null,
        lon: lonRaw !== "" ? Number(lonRaw) : null,
        apply_if_missing: $("ev-gps-toggle").checked,
        gps_mode: $("ev-gps-mode").value || "hybrid",
      },
      date_config: {
        enabled: $("ev-date-toggle").checked,
        start_date: sdVal,
        start_time: stVal,
        end_date: edVal,
        end_time: etVal,
        mode: $("ev-date-mode").value || "fix_missing_or_suspect",
        camera_offsets: collectCameraOffsetsFromUI(),
      },
      threshold: Number($("ev-threshold").value),
      pet_threshold: Number($("ev-pet-threshold").value),
      selected_quality: ($("ev-quality") && $("ev-quality").value) || ev.selected_quality || "best",
      subgalleries: ev.subgalleries || [],
      selected_subgalleries: ev.selected_subgalleries || [],
      filter_blurry: Boolean($("ev-filter-blurry") && $("ev-filter-blurry").checked),
      filter_duplicates: Boolean($("ev-filter-duplicates") && $("ev-filter-duplicates").checked),
      cluster_mode: ($("ev-cluster-mode") && $("ev-cluster-mode").value) || "cooccurring",
      access_code: $("ev-access-code").value,
      selected_person_ids: ev.selected_person_ids || [],
    };
    const updated = await api(`/api/events/${ev.id}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const idx = state.events.findIndex((e) => e.id === ev.id);
    if (idx !== -1) state.events[idx] = updated;
    renderEventList();
    $("active-event-heading").textContent = updated.name;
    $("people-section-desc").textContent = t("people_section_desc", { event: updated.name });
    updateOutputTreePreview();
    if (!silent) {
      $("save-indicator").textContent = t("saved_short");
      setTimeout(() => { $("save-indicator").textContent = ""; }, 2000);
      showToast(t("toast_event_saved"));
    }
  }

  function closeAccessModal() {
    $("access-code-modal").classList.add("hidden");
    $("access-modal-error").classList.add("hidden");
    pendingProbeContext = null;
    syncScrollLock();
  }

  function openAccessModal(ev, url, probeRes) {
    pendingProbeContext = { eventId: ev ? ev.id : null, url };
    $("access-code-input").value = (ev && ev.access_code) || "";
    const isPasswordReason =
      probeRes && (probeRes.access_reason === "password_form" || probeRes.access_reason === "http_auth" || probeRes.access_reason === "code_prompt");
    $("access-modal-desc").textContent = isPasswordReason ? t("access_modal_desc_locked") : t("access_modal_desc_empty");
    $("access-modal-error").classList.add("hidden");
    $("access-code-modal").classList.remove("hidden");
    syncScrollLock();
    setTimeout(() => $("access-code-input").focus(), 40);
  }

  function setProbeStatus(message, variant = "hidden", { showLocalFallback = false } = {}) {
    const box = $("probe-status-box");
    const text = $("probe-status-text");
    const switchBtn = $("btn-probe-switch-local");
    box.classList.remove("hidden", "is-error", "is-warn", "is-ok", "is-probing");
    if (switchBtn) switchBtn.classList.add("hidden");
    if (variant === "hidden" || !message) {
      box.classList.add("hidden");
      text.textContent = "";
      return;
    }
    const showFallback = showLocalFallback || (variant === "error" && currentSourceType() === "url");
    text.textContent = showFallback ? `${message} ${t("probe_fallback_local_hint")}` : message;
    if (switchBtn && showFallback) switchBtn.classList.remove("hidden");
    box.classList.add(
      variant === "error" ? "is-error" : variant === "warn" ? "is-warn" : variant === "ok" ? "is-ok" : "is-probing"
    );
  }

  function formatProbeError(probe) {
    if (!probe) return t("probe_err_unreachable", { detail: "" });
    const code = probe.error_code || (probe.antibot_detected ? "antibot" : probe.password_failed ? "wrong_password" : "");
    if (code === "empty_source") return t("probe_err_empty_source");
    if (code === "folder_not_found") return t("probe_err_folder_not_found");
    if (code === "folder_empty") return t("probe_err_folder_empty");
    if (code === "antibot") return t("probe_err_antibot", { provider: probe.antibot_provider || "Anti-bot / CAPTCHA" });
    if (code === "wrong_password") return t("probe_err_wrong_password");
    if (code === "timeout") return t("probe_err_timeout");
    if (code === "http_error") return t("probe_err_http", { status: probe.status_code || probe.error || "?" });
    if (code === "cloud_auth_required") return t("probe_err_cloud_auth");
    if (code === "onedrive_blocked") return t("probe_err_onedrive");
    if (code === "no_photos") return t("probe_err_no_photos");
    return t("probe_err_unreachable", { detail: probe.error || "" }).trim();
  }

  async function commitDraftEventFromProbe(stype, rawSource, probe, accessCode = "") {
    const typedName = $("ev-name").value.trim();
    const suggested = (probe && probe.suggested_title ? String(probe.suggested_title) : "").trim();
    const finalName = !isGenericEventName(typedName) ? typedName : suggested || t("default_hero_title");
    const detectedSubs = (probe && Array.isArray(probe.subgalleries)) ? probe.subgalleries : [];
    const selectedSubs = detectedSubs.map((s) => s.url).filter(Boolean);
    const created = await api("/api/events", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        name: finalName,
        source_type: stype,
        source: (probe && probe.resolved_path) || rawSource,
        quality_choices: (probe && Array.isArray(probe.quality_choices)) ? probe.quality_choices : [],
        subgalleries: detectedSubs,
        selected_subgalleries: selectedSubs,
        probe_warning: (probe && probe.subgallery_warning) || "",
        access_code: accessCode || "",
      }),
    });
    state.events.push(created);
    state.activeEventId = created.id;
    state.activeResultsPersonId = null;
    renderEventList();
    renderActiveEventForm();
    FA.renderPeople();
    return created;
  }

  async function proceedFromStep1() {
    const stype = currentSourceType();
    const rawSource = $("hero-source-input").value.trim();
    setProbeStatus("", "hidden");

    if (!rawSource) {
      setProbeStatus(t("probe_err_empty_source"), "error");
      return;
    }

    const existingEv = activeEvent();
    const btn = $("btn-step1-next");
    const labelSpan = btn.querySelector('[data-i18n="btn_continue"]');

    if (stype === "folder") {
      btn.disabled = true;
      if (labelSpan) labelSpan.textContent = t("btn_checking_source");
      try {
        const probe = await api("/api/probe-source", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ source_type: "folder", source: rawSource }),
        });
        if (!probe || !probe.ok) {
          setProbeStatus(formatProbeError(probe), "error");
          return;
        }
        const resolved = probe.resolved_path || rawSource;
        $("ev-source-folder").value = resolved;
        $("hero-source-input").value = resolved;
        if (existingEv) {
          if (probe.suggested_title && isGenericEventName($("ev-name").value)) {
            $("ev-name").value = probe.suggested_title;
          }
          await saveActiveEvent(true);
        } else {
          await commitDraftEventFromProbe("folder", resolved, probe);
        }
        goToStep(2);
      } catch (err) {
        setProbeStatus(t("probe_err_unreachable", { detail: (err && err.message) || "" }).trim(), "error");
      } finally {
        btn.disabled = false;
        if (labelSpan) labelSpan.textContent = t("btn_continue");
      }
      return;
    }

    if (!/^https?:\/\//i.test(rawSource)) {
      setProbeStatus(t("probe_err_invalid_url"), "error");
      return;
    }

    if (existingEv) {
      await saveActiveEvent(true);
    }

    btn.disabled = true;
    if (labelSpan) labelSpan.textContent = t("btn_checking_source");
    setProbeStatus(t("probe_status_images"), "probing");
    let finished = false;
    const phaseTimer = setTimeout(() => {
      if (!finished) setProbeStatus(t("probe_status_subgalleries"), "probing");
    }, 900);

    try {
      const probe = existingEv
        ? await api(`/api/events/${existingEv.id}/probe`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ url: rawSource }),
          })
        : await api("/api/probe-source", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ source_type: "url", source: rawSource }),
          });
      finished = true;
      if (existingEv && probe && probe.event) {
        const idx = state.events.findIndex((e) => e.id === existingEv.id);
        if (idx !== -1) state.events[idx] = probe.event;
        renderQualityOptions(probe.event);
        renderSubgalleriesUI(probe.event);
      }
      if (probe && (probe.antibot_detected || probe.error_code === "antibot")) {
        setProbeStatus(formatProbeError(probe), "error");
        return;
      }
      if (!probe || !probe.ok) {
        if (probe && probe.needs_access_code && probe.error_code !== "wrong_password") {
          setProbeStatus(t("probe_status_locked"), "error");
          openAccessModal((probe && probe.event) || existingEv || null, rawSource, probe);
          return;
        }
        setProbeStatus(formatProbeError(probe), "error");
        return;
      }
      if (probe.needs_access_code && (probe.photo_count || 0) < 3) {
        setProbeStatus(t("probe_status_locked"), "error");
        openAccessModal((probe && probe.event) || existingEv || null, rawSource, probe);
        return;
      }
      if (Array.isArray(probe.subgalleries) && probe.subgalleries.length > 0) {
        if (!existingEv) {
          await commitDraftEventFromProbe("url", rawSource, probe);
        }
        $("step1-subgalleries-panel").classList.remove("hidden");
        setProbeStatus(t("probe_status_ok_subgalleries", { count: probe.subgalleries.length }), "ok");
        return;
      }
      if ((probe.photo_count || 0) > 0) {
        if (!existingEv) {
          await commitDraftEventFromProbe("url", rawSource, probe);
        }
        if (probe.subgallery_warning) {
          setProbeStatus(t("probe_subgallery_warning", { detail: probe.subgallery_warning }), "warn");
        } else {
          setProbeStatus("", "hidden");
        }
        goToStep(2);
        return;
      }
      setProbeStatus(t("probe_err_no_photos"), "error");
    } catch (err) {
      finished = true;
      setProbeStatus(t("probe_err_unreachable", { detail: (err && err.message) || "" }).trim(), "error");
    } finally {
      finished = true;
      clearTimeout(phaseTimer);
      btn.disabled = false;
      if (labelSpan) labelSpan.textContent = t("btn_continue");
    }
  }

  async function setAllSubgalleriesSelected(checked) {
    const ev = activeEvent();
    if (!ev || !Array.isArray(ev.subgalleries)) return;
    ev.selected_subgalleries = checked ? ev.subgalleries.map((s) => s.url) : [];
    renderSubgalleriesUI(ev);
    try {
      await saveActiveEvent(true);
    } catch {}
  }

  function isGenericEventName(name) {
    const n = String(name || "").trim().toLowerCase();
    return !n || n === "nouvel événement" || n === "new event" || n === "your project" || n === "votre projet" || n === "mon projet";
  }

  function createNewEventDirect() {
    state.activeEventId = null;
    state.activeResultsPersonId = null;
    setProbeStatus("", "hidden");
    renderEventList();
    renderActiveEventForm();
    FA.renderPeople();
    setDrawerOpen(false);
    goToStep(1);
    const input = $("hero-source-input");
    if (input) input.focus();
  }

  async function pickSourceFolder() {
    try {
      const promptText = encodeURIComponent(t("prompt_pick_source"));
      const res = await api(`/api/pick-source?prompt=${promptText}`, { method: "POST" });
      if (!res.cancelled && res.path) {
        setSourceTypeUI("folder");
        $("ev-source-folder").value = res.path;
        $("hero-source-input").value = res.path;
        setProbeStatus("", "hidden");
        const baseName = (res.path.replace(/[/\\]+$/, "").split(/[/\\]/).pop() || "").replace(/\.zip$/i, "");
        if (baseName && isGenericEventName($("ev-name").value)) {
          $("ev-name").value = baseName.replace(/[_-]+/g, " ").trim();
        }
        if (activeEvent()) {
          await saveActiveEvent(true);
        }
      }
    } catch (err) {
      showToast(err.message, true);
    }
  }

  let geoSearchSeq = 0;
  let geoDebounceTimer = null;

  async function doGeoSearch({ silent = false } = {}) {
    const q = $("geo-search-input").value.trim();
    const box = $("geo-results");
    if (q.length < 2) {
      if (!silent) showToast(t("geo_min_chars"), true);
      else box.classList.add("hidden");
      return;
    }
    const seq = ++geoSearchSeq;
    const btn = $("btn-geo-search");
    if (!silent) {
      btn.disabled = true;
      btn.textContent = t("btn_searching");
    }
    try {
      const items = await api(`/api/geocode?q=${encodeURIComponent(q)}`);
      if (seq !== geoSearchSeq) return;
      box.innerHTML = "";
      if (!items.length) {
        box.innerHTML = `<div class="geo-option"><span>${t("geo_no_results")}</span></div>`;
      } else {
        for (const item of items) {
          box.appendChild(
            createGeoOption(item, (picked) => {
              $("geo-search-input").value = picked.short_name;
              $("ev-loc-lat").value = picked.lat;
              $("ev-loc-lon").value = picked.lon;
              box.classList.add("hidden");
              updateGpsSummary();
            })
          );
        }
      }
      box.classList.remove("hidden");
    } catch (err) {
      if (!silent && seq === geoSearchSeq) showToast(err.message, true);
    } finally {
      if (!silent) {
        btn.disabled = false;
        btn.textContent = t("btn_search");
      }
    }
  }

  function bindEventsHandlers() {
    $("btn-step1-subgalleries-all").addEventListener("click", () => setAllSubgalleriesSelected(true));
    $("btn-step1-subgalleries-none").addEventListener("click", () => setAllSubgalleriesSelected(false));
    $("btn-step3-subgalleries-all").addEventListener("click", () => setAllSubgalleriesSelected(true));
    $("btn-step3-subgalleries-none").addEventListener("click", () => setAllSubgalleriesSelected(false));
    $("btn-step1-subgalleries-confirm").addEventListener("click", async () => {
      await saveActiveEvent(true);
      goToStep(2);
    });
    $("btn-step1-next").addEventListener("click", () => {
      if (currentSourceType() === "folder" && !$("hero-source-input").value.trim()) {
        pickSourceFolder();
        return;
      }
      proceedFromStep1();
    });
    $("btn-step2-next").addEventListener("click", async () => {
      await saveActiveEvent(true);
      const ev = activeEvent();
      const selectedIds = (ev && ev.selected_person_ids) || [];
      if (selectedIds.length) {
        try {
          const res = await api("/api/models/ensure-for-selection", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ person_ids: selectedIds }),
          });
          if (res && res.started && res.task && res.task.task_id) {
            FA.attachModelDownloadStream(res.task.task_id);
          }
        } catch {}
      }
      goToStep(3);
    });

    $("hero-source-input").addEventListener("input", () => {
      const val = $("hero-source-input").value.trim();
      setProbeStatus("", "hidden");
      if (currentSourceType() === "folder") $("ev-source-folder").value = val;
      else $("ev-source-url").value = val;
      syncStep1PrimaryButton();
    });
    $("hero-source-input").addEventListener("keydown", async (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        if (currentSourceType() === "folder" && !$("hero-source-input").value.trim()) {
          await pickSourceFolder();
        } else {
          await proceedFromStep1();
        }
      }
    });
    $("ev-source-url").addEventListener("input", () => { $("hero-source-input").value = $("ev-source-url").value; syncStep1PrimaryButton(); });
    $("ev-source-folder").addEventListener("input", () => { $("hero-source-input").value = $("ev-source-folder").value; syncStep1PrimaryButton(); });

    const heroPill = $("hero-source-pill");
    if (heroPill) {
      let pillDragDepth = 0;
      heroPill.addEventListener("dragenter", (e) => {
        e.preventDefault();
        pillDragDepth += 1;
        heroPill.classList.add("is-dragover");
      });
      heroPill.addEventListener("dragover", (e) => {
        e.preventDefault();
        if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
        heroPill.classList.add("is-dragover");
      });
      heroPill.addEventListener("dragleave", () => {
        pillDragDepth = Math.max(0, pillDragDepth - 1);
        if (pillDragDepth === 0) heroPill.classList.remove("is-dragover");
      });
      heroPill.addEventListener("drop", async (e) => {
        e.preventDefault();
        pillDragDepth = 0;
        heroPill.classList.remove("is-dragover");
        const dt = e.dataTransfer;
        if (!dt) return;
        const files = dt.files ? Array.from(dt.files) : [];
        const zipFile = files.find((f) => /\.zip$/i.test(f.name || ""));
        if (zipFile) {
          setSourceTypeUI("folder");
          if (zipFile.path) {
            $("ev-source-folder").value = zipFile.path;
            $("hero-source-input").value = zipFile.path;
            syncStep1PrimaryButton();
            return;
          }
          showToast(t("toast_zip_uploading"), false, { persistent: true, loading: true });
          try {
            const fd = new FormData();
            fd.append("file", zipFile);
            const up = await api("/api/upload-zip", { method: "POST", body: fd });
            if (up && up.path) {
              $("ev-source-folder").value = up.path;
              $("hero-source-input").value = up.path;
              if (up.suggested_title && isGenericEventName($("ev-name").value)) {
                $("ev-name").value = up.suggested_title;
              }
              syncStep1PrimaryButton();
              showToast(t("toast_zip_dropped_ok", { count: up.photo_count || 0 }));
            }
          } catch (err) {
            showToast(err.message, true, { dismissible: true });
          }
          return;
        }
        const rawUri = (dt.getData("text/uri-list") || dt.getData("text/plain") || "").trim();
        if (rawUri && !/^https?:\/\//i.test(rawUri)) {
          const cleanPath = rawUri.replace(/^file:\/\//i, "").split("\n")[0].trim();
          const decodedPath = decodeURIComponent(cleanPath);
          setSourceTypeUI("folder");
          $("ev-source-folder").value = decodedPath;
          $("hero-source-input").value = decodedPath;
          syncStep1PrimaryButton();
          return;
        }
        if (files.length > 0) {
          setSourceTypeUI("folder");
          const first = files[0];
          if (first.path) {
            $("ev-source-folder").value = first.path;
            $("hero-source-input").value = first.path;
            syncStep1PrimaryButton();
          } else {
            showToast(t("toast_drop_folder_hint"), false, { dismissible: true });
          }
        }
      });
    }

    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const mode = btn.dataset.sourceType;
        setSourceTypeUI(mode);
        $("hero-source-input").value = mode === "folder" ? $("ev-source-folder").value : $("ev-source-url").value;
        syncStep1PrimaryButton();
      });
    });

    $("btn-pick-source-folder").addEventListener("click", pickSourceFolder);
    if ($("btn-probe-switch-local")) {
      $("btn-probe-switch-local").addEventListener("click", () => {
        setSourceTypeUI("folder");
        setProbeStatus("", "hidden");
        $("hero-source-input").value = $("ev-source-folder").value || "";
        $("hero-source-input").focus();
      });
    }
    $("geo-search-input").addEventListener("input", () => {
      clearTimeout(geoDebounceTimer);
      const q = $("geo-search-input").value.trim();
      if (q.length < 3) {
        $("geo-results").classList.add("hidden");
        return;
      }
      geoDebounceTimer = setTimeout(() => doGeoSearch({ silent: true }), 350);
    });

    $("btn-new-event").addEventListener("click", createNewEventDirect);
    $("btn-delete-event").addEventListener("click", async () => {
      try {
        await deleteEventById(activeEvent());
      } catch (err) {
        showToast(err.message, true);
      }
    });

    $("ev-name").addEventListener("input", () => {
      updateOutputTreePreview();
      const liveTitle = $("ev-name").value.trim() || t("default_hero_title");
      $("active-event-heading").textContent = liveTitle;
    });
    $("ev-output-dir").addEventListener("input", updateOutputTreePreview);
    $("btn-pick-output").addEventListener("click", async () => {
      try {
        const promptText = encodeURIComponent(t("prompt_pick_output"));
        const res = await api(`/api/pick-folder?prompt=${promptText}`, { method: "POST" });
        if (!res.cancelled && res.path) {
          $("ev-output-dir").value = res.path;
          updateOutputTreePreview();
          await saveActiveEvent(true);
          showToast(t("toast_output_updated"));
        }
      } catch (err) {
        showToast(err.message, true);
      }
    });

    $("ev-gps-toggle").addEventListener("change", () => updateGpsSummary());
    $("geo-search-input").addEventListener("input", () => updateGpsSummary({ skipMapSync: true }));
    $("ev-loc-lat").addEventListener("input", () => updateGpsSummary());
    $("ev-loc-lon").addEventListener("input", () => updateGpsSummary());

    $("ev-date-toggle").addEventListener("change", () => {
      if ($("ev-date-toggle").checked && !$("ev-start-date").value) {
        const now = new Date();
        const todayIso = `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}-${String(now.getDate()).padStart(2, "0")}`;
        $("ev-start-date").value = todayIso;
        autoAdjustOvernightEndDate();
      } else {
        updateDateSummary();
      }
    });
    $("ev-start-date").addEventListener("input", autoAdjustOvernightEndDate);
    $("ev-start-date").addEventListener("change", autoAdjustOvernightEndDate);
    $("ev-start-time").addEventListener("input", autoAdjustOvernightEndDate);
    $("ev-start-time").addEventListener("change", autoAdjustOvernightEndDate);
    $("ev-end-date").addEventListener("change", updateDateSummary);
    $("ev-end-time").addEventListener("input", autoAdjustOvernightEndDate);
    $("ev-end-time").addEventListener("change", autoAdjustOvernightEndDate);
    $("ev-date-mode").addEventListener("change", updateDateSummary);

    $("btn-geo-search").addEventListener("click", doGeoSearch);
    $("geo-search-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        doGeoSearch();
      }
    });
    $("btn-save-event").addEventListener("click", () => saveActiveEvent(false));

    $("access-modal-close").addEventListener("click", closeAccessModal);
    $("access-modal-backdrop").addEventListener("click", closeAccessModal);
    $("btn-access-skip").addEventListener("click", () => {
      closeAccessModal();
      goToStep(2);
    });
    $("btn-access-verify").addEventListener("click", async () => {
      if (!pendingProbeContext) return;
      const code = $("access-code-input").value.trim();
      const btn = $("btn-access-verify");
      const labelEl = btn.querySelector(".btn-label");
      btn.disabled = true;
      if (labelEl) labelEl.textContent = t("btn_access_verifying");
      $("access-modal-error").classList.add("hidden");
      try {
        const res = pendingProbeContext.eventId
          ? await api(`/api/events/${pendingProbeContext.eventId}/probe`, {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ url: pendingProbeContext.url, access_code: code }),
            })
          : await api("/api/probe-source", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ source_type: "url", source: pendingProbeContext.url, access_code: code }),
            });
        if (pendingProbeContext.eventId && res && res.event) {
          const idx = state.events.findIndex((e) => e.id === res.event.id);
          if (idx !== -1) state.events[idx] = res.event;
          $("ev-access-code").value = res.event.access_code || "";
          $("access-code-field").classList.toggle("hidden", currentSourceType() !== "url");
          renderQualityOptions(res.event);
          renderSubgalleriesUI(res.event);
        }
        if (res && res.antibot_detected) {
          const msg = formatProbeError(res);
          $("access-modal-error").textContent = msg;
          $("access-modal-error").classList.remove("hidden");
          setProbeStatus(msg, "error");
          return;
        }
        if (res && res.ok && ((res.photo_count || 0) > 0 || (res.subgalleries && res.subgalleries.length) || !res.needs_access_code)) {
          if (!pendingProbeContext.eventId) {
            await commitDraftEventFromProbe("url", pendingProbeContext.url, res, code);
          }
          closeAccessModal();
          showToast(t("toast_source_unlocked", { count: res.photo_count || 0 }));
          if (res.subgalleries && res.subgalleries.length > 0) {
            $("step1-subgalleries-panel").classList.remove("hidden");
            setProbeStatus(t("probe_status_ok_subgalleries", { count: res.subgalleries.length }), "ok");
          } else {
            setProbeStatus("", "hidden");
            goToStep(2);
          }
        } else {
          const msg = res && res.password_failed ? t("probe_err_wrong_password") : formatProbeError(res) || t("access_still_locked");
          $("access-modal-error").textContent = msg;
          $("access-modal-error").classList.remove("hidden");
          setProbeStatus(msg, "error");
        }
      } catch (err) {
        const msg = (err && err.message) || t("access_still_locked");
        $("access-modal-error").textContent = msg;
        $("access-modal-error").classList.remove("hidden");
        setProbeStatus(msg, "error");
      } finally {
        btn.disabled = false;
        if (labelEl) labelEl.textContent = t("btn_access_verify");
      }
    });
    $("access-code-input").addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        e.preventDefault();
        $("btn-access-verify").click();
      }
    });
  }

  Object.assign(FA, {
    closeAllEventMenus,
    renderEventList,
    renderActiveEventForm,
    updateOutputTreePreview,
    syncThresholdSliderFill,
    syncPetThresholdSliderFill,
    ensureActiveEvent,
    createNewEventDirect,
    saveActiveEvent,
    closeAccessModal,
    resizeSettingsMap,
    bindEventsHandlers,
  });
})();
