/* Focal — Step 2 (People & Pets Composer), Face Picker & Unified Lightbox */
(() => {
  const FA = window.FocalApp;
  const { $, state, showToast, activeEvent, updateAllSliders, syncScrollLock, updateModelStatus } = FA;
  const { t } = window.I18N;
  const { request: api } = window.FFApi;
  const { arrangePeople, createPersonCard, refreshCheckPanel, toggleCheckPanel } = window.FFComponents;

  function humanProfiles() {
    return state.people.filter((p) => (p.kind || "person") === "person");
  }

  function renderNewPetOwners() {
    const box = $("new-pet-owners-list");
    const allBtn = $("btn-owners-select-all");
    if (!box) return;
    const humans = humanProfiles();
    box.innerHTML = "";
    if (!humans.length) {
      if (allBtn) allBtn.classList.add("hidden");
      const hint = document.createElement("span");
      hint.className = "body-muted";
      hint.textContent = t("no_owners_available");
      box.appendChild(hint);
      return;
    }
    const sel = new Set(state.newPetOwnerIds);
    if (allBtn) {
      allBtn.classList.toggle("hidden", humans.length < 1);
      allBtn.classList.toggle("active", humans.length > 0 && humans.every((h) => sel.has(h.id)));
    }
    for (const h of humans) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "owner-chip" + (sel.has(h.id) ? " active" : "");
      chip.textContent = h.name;
      chip.addEventListener("click", () => {
        state.newPetOwnersTouched = true;
        if (sel.has(h.id)) sel.delete(h.id);
        else sel.add(h.id);
        state.newPetOwnerIds = Array.from(sel);
        renderNewPetOwners();
      });
      box.appendChild(chip);
    }
  }

  let creatingPerson = false;

  function syncNewPetModelGate() {
    const banner = $("new-pet-model-banner");
    const textEl = $("new-pet-model-banner-text");
    const openBtn = $("btn-new-pet-open-models");
    const addBtn = $("btn-create-person");
    if (!addBtn) return;

    if (state.newPersonKind !== "pet") {
      if (banner) banner.classList.add("hidden");
      addBtn.disabled = creatingPerson;
      return;
    }

    const models = (state.modelsStatus && Array.isArray(state.modelsStatus.models)) ? state.modelsStatus.models : [];
    const hasDetector = models.some((m) => m.category === "pet_detection" && m.installed);
    const hasReid = models.some((m) => m.category === "pet_reid" && m.installed);
    const petModelsReady = hasDetector && hasReid;
    const activeDl = state.activeModelDlTask;
    const activeDlPet = Boolean(
      activeDl &&
      activeDl.status === "running" &&
      Array.isArray(activeDl.items) &&
      activeDl.items.some((it) => String(it.id || "").startsWith("pet_"))
    );
    const petModelsDownloading = activeDlPet || models.some(
      (m) => (m.category === "pet_detection" || m.category === "pet_reid") && m.downloading
    );

    if (petModelsReady) {
      if (banner) banner.classList.add("hidden");
      addBtn.disabled = creatingPerson;
    } else if (petModelsDownloading) {
      if (banner) {
        banner.classList.remove("hidden");
        banner.classList.add("is-downloading");
      }
      if (textEl) textEl.textContent = t("pet_gate_downloading_ready");
      if (openBtn) openBtn.classList.remove("hidden");
      addBtn.disabled = creatingPerson;
    } else {
      if (banner) {
        banner.classList.remove("hidden");
        banner.classList.remove("is-downloading");
      }
      if (textEl) textEl.textContent = t("pet_gate_missing_model");
      if (openBtn) openBtn.classList.remove("hidden");
      addBtn.disabled = true;
    }
  }

  function setNewPersonKind(kind) {
    state.newPersonKind = kind === "pet" ? "pet" : "person";
    document.querySelectorAll("#new-person-kind-group .kind-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.kind === state.newPersonKind);
    });
    $("new-pet-options").classList.toggle("hidden", state.newPersonKind !== "pet");
    if (state.newPersonKind === "pet") {
      if (!state.newPetOwnersTouched) {
        state.newPetOwnerIds = humanProfiles().map((h) => h.id);
      }
      renderNewPetOwners();
    }
    syncNewPetModelGate();
    requestAnimationFrame(updateAllSliders);
  }

  let pendingPreviewUrls = [];

  function revokePendingPreviewUrls() {
    for (const u of pendingPreviewUrls) {
      try {
        URL.revokeObjectURL(u);
      } catch {}
    }
    pendingPreviewUrls = [];
  }

  function formatFileSize(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "0 KB";
    if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
    return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  }

  function appendPendingFiles(incomingFiles) {
    const existingKeys = new Set(state.pendingFiles.map((f) => `${f.name}|${f.size}|${f.lastModified}`));
    for (const f of incomingFiles || []) {
      const key = `${f.name}|${f.size}|${f.lastModified}`;
      if (!existingKeys.has(key)) {
        existingKeys.add(key);
        state.pendingFiles.push(f);
      }
    }
    updateDropLabel();
  }

  function updateDropLabel() {
    const n = state.pendingFiles.length;
    $("new-person-files-label").textContent = n ? t("dropzone_ready", { n }) : t("dropzone_idle");

    const dropzone = $("new-person-dropzone");
    const emptyState = $("dropzone-empty-state");
    const panel = $("pending-files-panel");
    const countEl = $("pending-files-count");
    const listEl = $("pending-files-preview");
    const gridBtn = $("btn-pending-view-grid");
    const listBtn = $("btn-pending-view-list");
    if (!panel || !listEl) return;

    revokePendingPreviewUrls();
    listEl.innerHTML = "";
    if (dropzone) dropzone.classList.toggle("has-files", n > 0);
    if (emptyState) emptyState.classList.toggle("hidden", n > 0);
    if (!n) {
      panel.classList.add("hidden");
      return;
    }

    const mode = state.pendingPreviewMode === "list" ? "list" : "grid";
    panel.classList.remove("hidden");
    if (countEl) countEl.textContent = t("pending_files_count", { n });
    if (gridBtn) gridBtn.classList.toggle("active", mode === "grid");
    if (listBtn) listBtn.classList.toggle("active", mode === "list");
    listEl.classList.toggle("is-grid", mode === "grid");
    listEl.classList.toggle("is-list", mode === "list");

    state.pendingFiles.forEach((file, idx) => {
      const objUrl = URL.createObjectURL(file);
      pendingPreviewUrls.push(objUrl);

      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = mode === "list" ? "pending-thumb-remove pending-list-remove" : "pending-thumb-remove";
      removeBtn.title = t("btn_remove_pending");
      removeBtn.textContent = "×";
      removeBtn.addEventListener("click", (e) => {
        e.preventDefault();
        e.stopPropagation();
        state.pendingFiles.splice(idx, 1);
        updateDropLabel();
      });

      if (mode === "list") {
        const row = document.createElement("div");
        row.className = "pending-list-row";
        const img = document.createElement("img");
        img.className = "pending-list-thumb";
        img.src = objUrl;
        img.alt = file.name;
        const info = document.createElement("div");
        info.className = "pending-list-info";
        const nameEl = document.createElement("span");
        nameEl.className = "pending-list-name";
        nameEl.textContent = file.name;
        const sizeEl = document.createElement("span");
        sizeEl.className = "pending-list-size";
        sizeEl.textContent = formatFileSize(file.size);
        info.append(nameEl, sizeEl);
        row.append(img, info, removeBtn);
        listEl.appendChild(row);
      } else {
        const card = document.createElement("div");
        card.className = "pending-thumb-card";
        card.title = file.name;
        const img = document.createElement("img");
        img.src = objUrl;
        img.alt = file.name;
        card.append(img, removeBtn);
        listEl.appendChild(card);
      }
    });
  }

  async function refreshPeopleOnly() {
    state.people = await api("/api/people");
    renderPeople();
  }

  async function uploadPersonPhotos(personId, fileList) {
    const fd = new FormData();
    const fileCount = fileList ? fileList.length : 0;
    for (const f of fileList) fd.append("files", f);
    const startedAt = Date.now();
    showToast(t("toast_analyzing_refs_count", { count: Math.max(1, fileCount) }), false, {
      persistent: true,
      loading: true,
    });
    const progressTimer = setInterval(() => {
      const sec = Math.max(1, Math.round((Date.now() - startedAt) / 1000));
      if (sec >= 3) {
        showToast(
          t("toast_analyzing_refs_elapsed", { count: Math.max(1, fileCount), sec }),
          false,
          { persistent: true, loading: true }
        );
      }
    }, 1000);
    try {
      const res = await api(`/api/people/${personId}/photos`, { method: "POST", body: fd });
      clearInterval(progressTimer);
      const added = res.added || [];
      const validAdded = added.filter((r) => r.valid).length;
      const needsConfirmAdded = added.filter((r) => r.needs_confirmation).length;
      const noFaceAdded = added.filter((r) => !r.valid && !r.needs_confirmation && r.face_count === 0).length;
      await refreshPeopleOnly();
      const status = await api("/api/status");
      updateModelStatus(status.model);

      const personObj = state.people.find((p) => p.id === personId);
      const personName = (personObj && personObj.name) || "";
      let showedWarning = false;

      const decodeErrors = Array.isArray(res.decode_errors) ? res.decode_errors : [];
      if (decodeErrors.length) {
        const firstErr = decodeErrors[0];
        const errMsg =
          firstErr.code === "heif_unavailable"
            ? t("toast_heif_unavailable", { name: firstErr.filename || "" })
            : t("toast_media_decode_failed", { name: firstErr.filename || "", detail: firstErr.detail || firstErr.code });
        showToast(errMsg, true, { dismissible: true });
        showedWarning = true;
      } else if (res.models_pending) {
        showToast(t("toast_refs_pending_model", { added: added.length }));
      } else if (needsConfirmAdded > 0) {
        showToast(
          t("toast_refs_need_face_pick", { name: personName, count: needsConfirmAdded }),
          true,
          { dismissible: true }
        );
        showedWarning = true;
      } else if (validAdded === 0 && noFaceAdded > 0) {
        showToast(
          t("toast_refs_no_face_detected", { name: personName, count: noFaceAdded }),
          true,
          { dismissible: true }
        );
        showedWarning = true;
      } else {
        showToast(t("toast_refs_uploaded", { added: added.length, valid: validAdded }));
      }
      if (res.shared_to && res.shared_to.length) {
        setTimeout(() => {
          showToast(t("toast_shared_to_people", { names: res.shared_to.join(", ") }));
        }, showedWarning ? 2800 : 1200);
      }
      return { showedWarning, validAdded, needsConfirmAdded };
    } catch (err) {
      clearInterval(progressTimer);
      showToast(err.message, true);
      return { showedWarning: true, validAdded: 0, needsConfirmAdded: 0 };
    } finally {
      clearInterval(progressTimer);
    }
  }

  function allGroups() {
    return [...new Set(state.people.flatMap((p) => p.groups || []))].sort((a, b) => a.localeCompare(b));
  }

  /** Ids selected in the open event (everyone, as long as no event exists). */
  function selectedPersonIds() {
    const ev = activeEvent();
    return new Set(ev && Array.isArray(ev.selected_person_ids) ? ev.selected_person_ids : state.people.map((p) => p.id));
  }

  /** People currently shown by the search and the filters, in display order. */
  function shownPeople() {
    return arrangePeople(state.people, {
      selectedIds: selectedPersonIds(),
      query: state.peopleQuery,
      filters: state.peopleFilters,
    });
  }

  async function saveSelection(update) {
    const ev = await FA.ensureActiveEvent();
    ev.selected_person_ids = [...update(selectedPersonIds())];
    await FA.saveActiveEvent(true);
    renderPeople();
  }

  async function updatePerson(pid, patch) {
    try {
      await api(`/api/people/${pid}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      await refreshPeopleOnly();
      return true;
    } catch (err) {
      // fetch throws a TypeError when the server does not answer
      showToast(err instanceof TypeError ? t("toast_not_saved_no_server") : err.message, true);
      return false;
    }
  }

  function clearPeopleFilters() {
    state.peopleQuery = "";
    state.peopleFilters = [];
    $("people-search").value = "";
  }

  /** Panel content to choose groups; save receives the new list. */
  function groupChoices(selected, save) {
    const names = [...new Set([...allGroups(), ...selected])];
    return {
      rows: names.map((g) => ({ id: g, label: g, checked: selected.includes(g) })),
      onToggle: (g, on) => save(on ? [...selected, g] : selected.filter((x) => x !== g)),
      onCreate: (typed) => {
        const name = names.find((g) => g.toLowerCase() === typed.toLowerCase()) || typed;
        if (!selected.includes(name)) save([...selected, name]);
      },
    };
  }

  /** The pencil of a card: name and groups together, saved when the panel closes (Escape cancels). */
  function editPerson(person, button) {
    let name = person.name;
    let groups = person.groups;
    const save = async () => {
      const patch = {};
      const newName = name.trim();
      if (newName && newName !== person.name) patch.name = newName;
      if (groups.join("\n") !== person.groups.join("\n")) patch.groups = groups;
      if (!Object.keys(patch).length) return true;
      if (!(await updatePerson(person.id, patch))) return false;
      showToast(patch.name ? t("toast_person_renamed", { name: newName }) : t("toast_person_saved", { name: person.name }));
      return true;
    };
    let saved = false;
    let saving = false;
    toggleCheckPanel(button, {
      t,
      title: t("btn_edit_person"),
      field: { label: t("label_edit_name"), value: name, onInput: (v) => { name = v; } },
      getContent: () => {
        const choices = groupChoices(groups, (next) => {
          groups = next;
          refreshCheckPanel();
        });
        return {
          ...choices,
          rows: [{ heading: t("filter_groups") }, ...choices.rows],
          footer: {
            label: t("btn_save"),
            primary: true,
            onClick: async (close) => {
              if (saving) return;
              saving = true;
              saved = await save(); // on failure the panel stays open with what was typed
              saving = false;
              if (saved) close();
            },
          },
        };
      },
      onClose: (cancelled) => {
        if (!cancelled && !saved && !saving) save();
      },
    });
  }

  function renderNewPersonGroups() {
    $("new-person-groups-label").textContent = state.newPersonGroups.join(", ") || t("ph_pick_groups");
    $("btn-new-person-groups").classList.toggle("is-empty", !state.newPersonGroups.length);
  }

  function filterChoices() {
    const count = (test) => state.people.filter(test).length;
    const groups = allGroups();
    const row = (id, label, n) => ({ id, label, count: n, checked: state.peopleFilters.includes(id) });
    const rows = [row("favorite", t("filter_favorites"), count((p) => p.favorite))];
    if (groups.length) {
      rows.push({ heading: t("filter_groups") });
      for (const g of groups) {
        rows.push({
          ...row(`group:${g}`, g, count((p) => p.groups.includes(g))),
          onMenu: (x, y, opener) => openGroupMenu(g, x, y, opener),
        });
      }
      rows.push(row("ungrouped", t("filter_ungrouped"), count((p) => !p.groups.length)));
    }
    return {
      rows,
      onToggle: (id, on) => {
        state.peopleFilters = on ? [...state.peopleFilters, id] : state.peopleFilters.filter((f) => f !== id);
        renderPeople();
      },
      footer: {
        label: t("btn_clear_filters"),
        disabled: !state.peopleFilters.length,
        onClick: () => {
          state.peopleFilters = [];
          renderPeople();
        },
      },
    };
  }

  function renderPeopleToolbar(shown, selectedIds) {
    // The button names the active filters: they stay readable once the panel is closed
    const names = { favorite: t("filter_favorites"), ungrouped: t("filter_ungrouped") };
    const active = state.peopleFilters.map((f) => names[f] || f.slice("group:".length));
    $("people-filter-label").textContent = active.join(", ") || t("btn_people_filter");
    $("btn-people-filter").classList.toggle("is-active", active.length > 0);

    const narrowed = shown.length < state.people.length;
    const known = state.people.filter((p) => selectedIds.has(p.id));
    const hidden = known.filter((p) => !shown.includes(p)).length;
    $("btn-select-only-people").classList.toggle("hidden", !narrowed || !shown.length);
    $("btn-select-all-people").disabled = !shown.length;
    $("btn-deselect-all-people").disabled = !shown.length;
    $("people-count").textContent = [
      narrowed ? t("people_shown", { shown: shown.length, total: state.people.length }) : "",
      t(narrowed ? "people_selected" : "people_selected_of", { n: known.length, total: state.people.length }),
      hidden ? t("people_selected_hidden", { n: hidden }) : "",
    ].filter(Boolean).join(" · ");
  }

  let closeGroupMenu = () => {};

  function openGroupMenu(name, x, y, opener) {
    closeGroupMenu();
    const menu = document.createElement("div");
    menu.className = "event-dropdown group-menu";
    menu.setAttribute("role", "menu");
    const events = new AbortController();
    closeGroupMenu = () => {
      events.abort();
      menu.remove();
      closeGroupMenu = () => {};
    };
    for (const [label, action, danger] of [
      [t("btn_rename_group"), renameGroup, false],
      [t("btn_delete_group"), deleteGroup, true],
    ]) {
      const item = document.createElement("button");
      item.type = "button";
      item.className = "event-dropdown-item" + (danger ? " is-danger" : "");
      item.setAttribute("role", "menuitem");
      item.textContent = label;
      item.addEventListener("click", () => {
        closeGroupMenu();
        action(name);
      });
      menu.appendChild(item);
    }
    document.body.appendChild(menu);
    menu.style.left = `${Math.max(8, Math.min(x, innerWidth - menu.offsetWidth - 8))}px`;
    menu.style.top = `${Math.max(8, Math.min(y, innerHeight - menu.offsetHeight - 8))}px`;
    menu.firstChild.focus({ preventScroll: true });

    const { signal } = events;
    document.addEventListener("pointerdown", (e) => { if (!menu.contains(e.target)) closeGroupMenu(); }, { signal });
    window.addEventListener("scroll", () => closeGroupMenu(), { signal, capture: true });
    window.addEventListener("resize", () => closeGroupMenu(), { signal });
    menu.addEventListener("keydown", (e) => {
      if (e.key === "Escape" || e.key === "Tab") {
        e.preventDefault();
        e.stopPropagation();
        closeGroupMenu();
        opener.focus({ preventScroll: true });
      } else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        (document.activeElement === menu.firstChild ? menu.lastChild : menu.firstChild).focus();
      }
    });
  }

  async function renameGroup(name) {
    const next = ((await FA.promptDialog(t("prompt_rename_group"), name)) || "").trim();
    if (!next || next === name || !(await changeGroup("rename", { name, new_name: next }))) return;
    const saved = allGroups().find((g) => g.toLowerCase() === next.toLowerCase()) || next;
    // The filter follows the new name; a merge must not leave it twice
    state.peopleFilters = [...new Set(state.peopleFilters.map((f) => (f === `group:${name}` ? `group:${saved}` : f)))];
    renderPeople();
    showToast(t("toast_group_renamed", { name: saved }));
  }

  async function deleteGroup(name) {
    if (!(await FA.confirmDialog(t("confirm_delete_group", { name }), { okLabel: t("btn_delete_group") }))) return;
    if (!(await changeGroup("delete", { name }))) return;
    renderPeople();
    showToast(t("toast_group_deleted", { name }));
  }

  async function changeGroup(action, body) {
    try {
      state.people = (await api(`/api/people-groups/${action}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      })).people;
      return true;
    } catch (err) {
      showToast(err.message, true);
      return false;
    }
  }

  /** Slide the cards that changed place, so that a card moving to the top is not lost from sight. */
  function animateMoves(grid, before) {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    for (const card of grid.children) {
      const old = before.get(card.dataset.personId);
      if (!old) continue;
      const now = card.getBoundingClientRect();
      const dx = old.left - now.left;
      const dy = old.top - now.top;
      if (dx || dy) {
        card.animate([{ transform: `translate(${dx}px, ${dy}px)` }, { transform: "none" }], {
          duration: 320,
          easing: "cubic-bezier(0.16, 1, 0.3, 1)",
        });
      }
    }
  }

  function renderPeople() {
    const grid = $("people-grid");
    const empty = $("people-empty");
    const selectedIds = selectedPersonIds();
    const groups = allGroups();
    // A group that nobody has any more cannot stay filtered
    state.peopleFilters = state.peopleFilters.filter((f) => !f.startsWith("group:") || groups.includes(f.slice("group:".length)));

    FA.updateRunSummary();
    renderNewPetOwners();
    renderNewPersonGroups();

    $("people-toolbar").classList.toggle("hidden", !state.people.length);
    empty.classList.toggle("hidden", state.people.length > 0);
    const shown = shownPeople();
    renderPeopleToolbar(shown, selectedIds);
    $("people-no-match").classList.toggle("hidden", !state.people.length || shown.length > 0);

    const before = new Map([...grid.children].map((c) => [c.dataset.personId, c.getBoundingClientRect()]));
    grid.innerHTML = "";

    const allHumans = humanProfiles();
    for (const person of shown) {
      grid.appendChild(
        createPersonCard(person, {
          isSelected: selectedIds.has(person.id),
          allHumans,
          t,
          onToggle: (pid, checked) =>
            saveSelection((ids) => {
              if (checked) ids.add(pid);
              else ids.delete(pid);
              return ids;
            }),
          onFavorite: (p) => updatePerson(p.id, { favorite: !p.favorite }),
          onEdit: editPerson,
          onAddPhotos: (pid, files) => uploadPersonPhotos(pid, files),
          onDeletePhoto: async (pid, fname) => {
            await api(`/api/people/${pid}/photos/${encodeURIComponent(fname)}`, { method: "DELETE" });
            await refreshPeopleOnly();
            showToast(t("toast_ref_removed"));
          },
          onDeletePerson: async (pid) => {
            if (!(await FA.confirmDialog(t("confirm_del_person")))) return;
            const target = state.people.find((p) => p.id === pid);
            const res = await api(`/api/people/${pid}`, { method: "DELETE" });
            const deletedName = (target && target.name) || (res && res.name) || "";
            await FA.refreshAll();
            showToast(t("toast_person_deleted_named", { name: deletedName }), false, {
              stack: true,
              duration: 5000,
              dismissible: true,
              actionLabel: t("btn_undo"),
              onAction: async () => {
                try {
                  await api(`/api/people/${pid}/restore`, { method: "POST" });
                  await FA.refreshAll();
                  showToast(t("toast_person_restored", { name: deletedName }));
                } catch (err) {
                  showToast(err.message, true);
                }
              },
            });
          },
          onInspectPhoto: (prs, fname) => openFacePicker(prs, fname),
          onUpdatePetSettings: async (pid, patch) => {
            if (await updatePerson(pid, patch)) showToast(t("toast_pet_updated"));
          },
        })
      );
    }
    animateMoves(grid, before);
    refreshCheckPanel();
    if (FA.renderPetSensitivityState) FA.renderPetSensitivityState();
  }

  function getActiveLightboxBbox() {
    if (state.lightboxMode === "person") {
      const fp = state.facePicker;
      const faces = (fp && fp.photo && fp.photo.faces) || [];
      if (!faces.length) return null;
      const targetIdx = fp.photo.selected_face_idx != null
        ? fp.photo.selected_face_idx
        : fp.photo.suggested_face_idx != null
          ? fp.photo.suggested_face_idx
          : faces[0].idx;
      const found = faces.find((f) => f.idx === targetIdx) || faces[0];
      return found && Array.isArray(found.bbox_norm) && found.bbox_norm.length === 4 ? found.bbox_norm : null;
    }
    const faces = lightboxFaces();
    if (faces.length) return (faces[state.lightboxFaceIdx] || faces[0]).bbox_norm;
    const m = state.lightboxMatches[state.lightboxIndex];
    return m && Array.isArray(m.bbox_norm) && m.bbox_norm.length === 4 ? m.bbox_norm : null;
  }

  // Everyone found in the photo, when it is shown for the whole group rather than for one person
  function lightboxFaces() {
    const m = state.lightboxMatches[state.lightboxIndex];
    if (state.lightboxMode !== "results" || state.lightboxPersonId || !m || m.person_id) return [];
    return m.all_faces || [];
  }

  function isLightboxZoomed() {
    return Boolean(state.lightboxView || (state.zoomLightboxFace && getActiveLightboxBbox()));
  }

  let zoomAnimation = null;
  function setLightboxZoom(onFace) {
    state.zoomLightboxFace = onFace;
    state.lightboxView = null;
    const frame = $("lightbox-media-frame");
    frame.classList.add("is-animating");
    clearTimeout(zoomAnimation);
    zoomAnimation = setTimeout(() => frame.classList.remove("is-animating"), 380);
    syncLightboxActionButtons();
    positionLightboxMediaAndOverlay();
  }

  function zoomOnFace(idx) {
    state.lightboxFaceIdx = idx;
    setLightboxZoom(true);
  }

  function stepLightboxFace(delta) {
    const count = lightboxFaces().length;
    if (!count) return;
    const onFace = state.zoomLightboxFace && !state.lightboxView;
    zoomOnFace(onFace ? (state.lightboxFaceIdx + delta + count) % count : state.lightboxFaceIdx);
  }

  function renderLightboxFaces() {
    const strip = $("lightbox-faces");
    const faces = lightboxFaces();
    strip.innerHTML = "";
    strip.classList.toggle("hidden", faces.length < 2);
    if (faces.length < 2) return;
    const onFace = state.zoomLightboxFace && !state.lightboxView;
    faces.forEach((f, idx) => {
      const active = onFace && idx === state.lightboxFaceIdx;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "lightbox-face-chip" + (active ? " active" : "");
      btn.setAttribute("aria-pressed", String(active));
      btn.textContent = `${f.person_name} · ${((f.score || 0) * 100).toFixed(0)} %`;
      btn.title = t("shortcut_face_hint");
      btn.addEventListener("click", () => (active ? setLightboxZoom(false) : zoomOnFace(idx)));
      strip.appendChild(btn);
    });
  }

  function setBtnLabelWithKbd(btn, labelText, kbdText) {
    btn.innerHTML = "";
    const span = document.createElement("span");
    span.textContent = labelText;
    const kbd = document.createElement("kbd");
    kbd.className = "kbd-hint";
    kbd.textContent = kbdText;
    btn.append(span, kbd);
  }

  function syncLightboxActionButtons() {
    const bbox = getActiveLightboxBbox();
    const hasBbox = Boolean(bbox);
    const zoomBtn = $("lightbox-zoom-face");
    const zoomed = isLightboxZoomed();
    zoomBtn.classList.toggle("hidden", !hasBbox && !zoomed);
    setBtnLabelWithKbd(zoomBtn, zoomed ? t("btn_unzoom_face") : t("btn_zoom_face"), "Z");
    zoomBtn.title = t("shortcut_zoom_hint");
    zoomBtn.classList.toggle("is-active", zoomed);
    renderLightboxFaces();

    const boxBtn = $("lightbox-toggle-box");
    const hasBoxes =
      state.lightboxMode === "results" || state.lightboxMode === "cluster"
        ? hasBbox
        : Boolean(state.facePicker && (state.facePicker.photo.faces || []).length > 0);
    boxBtn.classList.toggle("hidden", !hasBoxes);
    setBtnLabelWithKbd(boxBtn, state.showLightboxFaceBox ? t("btn_hide_face_box") : t("btn_show_face_box"), "B");
    boxBtn.title = t("shortcut_box_hint");
    boxBtn.classList.toggle("is-active", state.showLightboxFaceBox);
    $("lightbox-remove").title = t("shortcut_remove_hint");
    $("lightbox-prev").title = t("shortcut_prev_hint");
    $("lightbox-next").title = t("shortcut_next_hint");
    const infoBtn = $("lightbox-info-btn");
    if (infoBtn) {
      const canShowInfo = state.lightboxMode === "results" || state.lightboxMode === "cluster";
      infoBtn.classList.toggle("hidden", !canShowInfo);
      infoBtn.classList.toggle("is-active", canShowInfo && state.lightboxInfoOpen);
    }
  }

  let lightboxMap = null;
  let infoFetchSeq = 0;

  async function refreshLightboxInfoPanel() {
    const panel = $("lightbox-info-panel");
    const body = $("lightbox-info-body");
    const mapWrap = $("lightbox-info-map-wrap");
    const mapEl = $("lightbox-info-map");
    if (!panel || !body) return;

    const canShow = (state.lightboxMode === "results" || state.lightboxMode === "cluster") && state.lightboxInfoOpen;
    panel.classList.toggle("hidden", !canShow);
    syncLightboxActionButtons();
    requestAnimationFrame(() => positionLightboxMediaAndOverlay());
    if (!canShow) return;

    const m = state.lightboxMatches[state.lightboxIndex];
    const evId = state.lightboxEventId;
    if (!m || !evId) return;

    const seq = ++infoFetchSeq;
    try {
      const info = await api(`/api/events/${evId}/photo-info/${encodeURIComponent(m.filename)}`);
      if (seq !== infoFetchSeq || !state.lightboxInfoOpen) return;
      const rows = [];
      const addRow = (lblKey, valText) => {
        if (!valText) return;
        rows.push(
          `<div class="lb-info-row"><span class="lb-info-label">${t(lblKey)}</span><span class="lb-info-val">${valText}</span></div>`
        );
      };
      addRow("info_label_file", info.filename);
      if (info.exif_datetime) addRow("info_label_date", info.exif_datetime);
      if (info.camera_model) addRow("info_label_camera", info.camera_model);
      if (info.width && info.height) {
        addRow("info_label_dims", `${info.width} × ${info.height} px · ${info.size_mb} MB`);
      }
      if (info.matched_people && info.matched_people.length) {
        const chips = info.matched_people
          .map((p) => `<span class="lb-info-chip">${p.person_name}</span>`)
          .join("");
        rows.push(`<div class="lb-info-row"><span class="lb-info-label">${t("info_label_people")}</span><div class="lb-info-chips">${chips}</div></div>`);
      }
      if (info.applied_tags && info.applied_tags.length) {
        const chips = info.applied_tags
          .map((tg) => `<span class="lb-info-chip">${tg}</span>`)
          .join("");
        rows.push(`<div class="lb-info-row"><span class="lb-info-label">${t("info_label_tags")}</span><div class="lb-info-chips">${chips}</div></div>`);
      }
      if (info.gps && info.gps.lat != null && info.gps.lon != null) {
        const locTxt = info.gps.label
          ? `${info.gps.label} (${Number(info.gps.lat).toFixed(5)}, ${Number(info.gps.lon).toFixed(5)})`
          : `${Number(info.gps.lat).toFixed(5)}, ${Number(info.gps.lon).toFixed(5)}`;
        addRow("info_label_location", locTxt);
        mapWrap.classList.remove("hidden");
        if (!lightboxMap && window.FocalMap) {
          lightboxMap = window.FocalMap.createMap(mapEl, {
            lat: info.gps.lat,
            lon: info.gps.lon,
            zoom: 14,
            interactivePin: false,
          });
        } else if (lightboxMap) {
          lightboxMap.setView(info.gps.lat, info.gps.lon, 14);
        }
      } else {
        addRow("info_label_location", t("info_no_gps"));
        mapWrap.classList.add("hidden");
      }
      body.innerHTML = rows.join("");
      if (lightboxMap) requestAnimationFrame(() => lightboxMap.resize());
    } catch {
      body.innerHTML = `<div class="lb-info-row"><span class="lb-info-val">${m.filename}</span></div>`;
      mapWrap.classList.add("hidden");
    }
  }

  function toggleLightboxInfo() {
    if (state.lightboxMode !== "results" && state.lightboxMode !== "cluster") return;
    state.lightboxInfoOpen = !state.lightboxInfoOpen;
    refreshLightboxInfoPanel();
  }

  let shownView = { scale: 1, x: 0, y: 0 };

  function moveLightboxView(dx, dy) {
    state.lightboxView = { scale: shownView.scale, x: shownView.x + dx, y: shownView.y + dy };
    positionLightboxMediaAndOverlay();
  }

  // Zoom by a factor while the point under the pointer stays in place
  function zoomLightboxAt(factor, clientX, clientY) {
    const scale = Math.max(1, Math.min(8, shownView.scale * factor));
    const wasZoomed = isLightboxZoomed();
    if (scale <= 1.01) {
      state.zoomLightboxFace = false;
      state.lightboxView = null;
    } else {
      const r = $("lightbox-stage").getBoundingClientRect();
      const px = clientX - (r.left + r.width / 2);
      const py = clientY - (r.top + r.height / 2);
      const ratio = scale / shownView.scale;
      state.lightboxView = { scale, x: px - (px - shownView.x) * ratio, y: py - (py - shownView.y) * ratio };
    }
    $("lightbox-media-frame").classList.remove("is-animating");
    positionLightboxMediaAndOverlay();
    if (wasZoomed !== isLightboxZoomed() || $("lightbox-faces").querySelector(".active")) syncLightboxActionButtons();
  }

  function positionLightboxMediaAndOverlay() {
    const lightbox = $("lightbox");
    const frame = $("lightbox-media-frame");
    const overlay = $("lightbox-face-overlay");
    if (lightbox.classList.contains("hidden")) {
      overlay.classList.add("hidden");
      return;
    }

    const img = $("lightbox-img");
    const stage = $("lightbox-stage");
    const nw = img.naturalWidth;
    const nh = img.naturalHeight;
    const sw = stage.clientWidth;
    const sh = stage.clientHeight;
    if (!nw || !nh || !sw || !sh) {
      overlay.classList.add("hidden");
      return;
    }

    const scale = Math.min(sw / nw, sh / nh);
    const rw = nw * scale;
    const rh = nh * scale;

    const bbox = getActiveLightboxBbox();
    let view = { scale: 1, x: 0, y: 0 };
    if (state.lightboxView) {
      view = state.lightboxView;
    } else if (state.zoomLightboxFace && bbox) {
      const [x1, y1, x2, y2] = bbox;
      const boxSpan = Math.max(0.08, Math.max(x2 - x1, y2 - y1));
      const zoom = Math.min(4.2, Math.max(2.0, 0.36 / boxSpan));
      view = { scale: zoom, x: (0.5 - (x1 + x2) / 2) * rw * zoom, y: (0.5 - (y1 + y2) / 2) * rh * zoom };
    }
    // How far the photo may be moved: none at full view, up to its edges being centered from 2x on
    const slack = Math.min(1, view.scale - 1);
    const maxX = (slack * rw * (view.scale - 0.2)) / 2;
    const maxY = (slack * rh * (view.scale - 0.2)) / 2;
    shownView = {
      scale: view.scale,
      x: Math.max(-maxX, Math.min(maxX, view.x)),
      y: Math.max(-maxY, Math.min(maxY, view.y)),
    };
    if (state.lightboxView) state.lightboxView = shownView;
    // Real size instead of a CSS scale, which would blow up the face boxes and names as pixels
    frame.style.width = `${(rw * shownView.scale).toFixed(1)}px`;
    frame.style.height = `${(rh * shownView.scale).toFixed(1)}px`;
    frame.style.transform = `translate(${shownView.x.toFixed(1)}px, ${shownView.y.toFixed(1)}px)`;
    frame.classList.toggle("is-zoomed", shownView.scale > 1);

    if (state.lightboxMode === "person") {
      const faces = (state.facePicker && state.facePicker.photo && state.facePicker.photo.faces) || [];
      $("lightbox-face-boxes").classList.toggle("hidden", !faces.length || !state.showLightboxFaceBox);
      overlay.classList.add("hidden");
      return;
    }

    if ((state.lightboxMode !== "results" && state.lightboxMode !== "cluster") || !bbox || !state.showLightboxFaceBox) {
      overlay.classList.add("hidden");
      return;
    }

    const m = state.lightboxMatches[state.lightboxIndex];
    const box = $("lightbox-face-box");
    const label = $("lightbox-face-label");
    overlay.querySelectorAll(".lightbox-extra-face-box").forEach((el) => el.remove());

    const multiFaces = lightboxFaces();
    if (multiFaces.length) {
      const primary = multiFaces[0];
      const [x1, y1, x2, y2] = primary.bbox_norm;
      box.style.left = `${x1 * 100}%`;
      box.style.top = `${y1 * 100}%`;
      box.style.width = `${Math.max(2, (x2 - x1) * 100)}%`;
      box.style.height = `${Math.max(2, (y2 - y1) * 100)}%`;
      label.textContent = `${primary.person_name} · ${((primary.score || 0) * 100).toFixed(0)} %`;
      for (let i = 1; i < multiFaces.length; i++) {
        const f = multiFaces[i];
        const [fx1, fy1, fx2, fy2] = f.bbox_norm;
        const extra = document.createElement("div");
        extra.className = "lightbox-face-box lightbox-extra-face-box";
        extra.style.left = `${fx1 * 100}%`;
        extra.style.top = `${fy1 * 100}%`;
        extra.style.width = `${Math.max(2, (fx2 - fx1) * 100)}%`;
        extra.style.height = `${Math.max(2, (fy2 - fy1) * 100)}%`;
        const lbl = document.createElement("span");
        lbl.className = "face-box-label";
        lbl.textContent = `${f.person_name} · ${((f.score || 0) * 100).toFixed(0)} %`;
        extra.appendChild(lbl);
        overlay.appendChild(extra);
      }
      overlay.classList.remove("hidden");
      return;
    }

    const [x1, y1, x2, y2] = bbox;
    box.style.left = `${x1 * 100}%`;
    box.style.top = `${y1 * 100}%`;
    box.style.width = `${Math.max(2, (x2 - x1) * 100)}%`;
    box.style.height = `${Math.max(2, (y2 - y1) * 100)}%`;
    const scorePct = m ? `${(m.score * 100).toFixed(0)} %` : "";
    const who = state.lightboxPersonName || (m && m.person_name);
    label.textContent = who ? `${who} · ${scorePct}` : scorePct;
    overlay.classList.remove("hidden");
  }

  async function openFacePicker(person, filename) {
    try {
      const data = await api(`/api/people/${person.id}/photos/${encodeURIComponent(filename)}/faces`);
      const photo = data.photo;
      const updatedPerson = data.person;
      const idx = state.people.findIndex((p) => p.id === person.id);
      if (idx !== -1) state.people[idx] = updatedPerson;
      renderPeople();

      const faces = photo.faces || [];
      state.lightboxMode = "person";
      state.lightboxView = null;
      state.facePicker = { person: updatedPerson, photo, photos: updatedPerson.photos || [], filename };

      const fpPhotos = state.facePicker.photos;
      const fpIdx = fpPhotos.findIndex((p) => p.filename === filename);
      const kickerEl = $("lightbox-kicker");
      kickerEl.textContent = t("face_picker_kicker", { count: faces.length });
      kickerEl.classList.remove("hidden");

      $("lightbox-caption").textContent = t("face_picker_title", { name: updatedPerson.name });
      $("lightbox-counter").textContent = fpPhotos.length && fpIdx !== -1 ? `${fpIdx + 1} / ${fpPhotos.length}` : "";

      const hintEl = $("lightbox-hint");
      const mode = photo.selection_mode;
      if (!faces.length) hintEl.textContent = t("face_picker_hint_none");
      else if (mode === "auto_common") hintEl.textContent = t("face_picker_hint_common");
      else if (mode === "ambiguous") hintEl.textContent = t("face_picker_hint_confirm");
      else hintEl.textContent = t("face_picker_hint_ok");
      hintEl.classList.remove("hidden");

      $("lightbox-prev").classList.toggle("hidden", fpPhotos.length <= 1);
      $("lightbox-next").classList.toggle("hidden", fpPhotos.length <= 1);
      $("lightbox-add-db").classList.add("hidden");
      $("lightbox-face-overlay").classList.add("hidden");

      const removeBtn = $("lightbox-remove");
      removeBtn.textContent = t("btn_ignore_ref");
      removeBtn.classList.remove("hidden");

      $("lightbox-person-footer").classList.remove("hidden");

      const boxesEl = $("lightbox-face-boxes");
      const stripEl = $("face-picker-strip");
      boxesEl.innerHTML = "";
      stripEl.innerHTML = "";
      boxesEl.classList.toggle("hidden", !faces.length || !state.showLightboxFaceBox);

      faces.forEach((f) => {
        const [x1, y1, x2, y2] = f.bbox_norm;
        const isSelected = photo.selected_face_idx === f.idx;
        const isSuggested = !isSelected && photo.suggested_face_idx === f.idx;

        const box = document.createElement("button");
        box.type = "button";
        box.className = "face-box" + (isSelected ? " selected" : isSuggested ? " suggested" : "");
        box.style.left = `${x1 * 100}%`;
        box.style.top = `${y1 * 100}%`;
        box.style.width = `${Math.max(2, (x2 - x1) * 100)}%`;
        box.style.height = `${Math.max(2, (y2 - y1) * 100)}%`;

        const labelText = isSelected
          ? t("face_box_selected")
          : isSuggested
            ? t("face_box_suggested")
            : t("face_label_n", { n: f.idx + 1 });
        box.innerHTML = `<span class="face-box-label">${labelText}</span>`;
        box.addEventListener("click", (e) => {
          e.stopPropagation();
          selectFaceInPicker(f.idx);
        });
        boxesEl.appendChild(box);

        const stripBtn = document.createElement("button");
        stripBtn.type = "button";
        stripBtn.className = "face-strip-btn" + (isSelected ? " selected" : isSuggested ? " suggested" : "");
        stripBtn.innerHTML = `
          <img src="/api/people/${updatedPerson.id}/photos/${encodeURIComponent(filename)}/face-crop?face_idx=${f.idx}" alt="" />
          <span>${labelText}</span>
        `;
        stripBtn.addEventListener("click", () => selectFaceInPicker(f.idx));
        stripEl.appendChild(stripBtn);
      });

      syncLightboxActionButtons();
      if (FA.setClusterThumbQueuePaused) FA.setClusterThumbQueuePaused(true);
      const seq = ++lightboxLoadSeq;
      const img = $("lightbox-img");
      const frame = $("lightbox-media-frame");
      const loadingEl = $("lightbox-loading");
      const errorEl = $("lightbox-error");
      const refUrl = `/api/people/${updatedPerson.id}/photos/${encodeURIComponent(filename)}?full=true`;
      if (errorEl) errorEl.classList.add("hidden");
      if (frame) frame.classList.add("is-swapping");
      if (loadingEl) loadingEl.classList.remove("hidden");
      img.removeAttribute("src");
      $("lightbox").classList.remove("hidden");
      syncScrollLock();

      const loader = new Image();
      loader.decoding = "async";
      loader.onload = () => {
        if (seq !== lightboxLoadSeq) return;
        img.onload = () => {
          if (seq !== lightboxLoadSeq) return;
          positionLightboxMediaAndOverlay();
        };
        img.src = refUrl;
        if (frame) frame.classList.remove("is-swapping");
        if (loadingEl) loadingEl.classList.add("hidden");
        if (img.complete && img.naturalWidth) positionLightboxMediaAndOverlay();
      };
      loader.onerror = () => {
        if (seq !== lightboxLoadSeq) return;
        if (frame) frame.classList.remove("is-swapping");
        if (loadingEl) loadingEl.classList.add("hidden");
        if (errorEl) errorEl.classList.remove("hidden");
      };
      loader.src = refUrl;
    } catch (err) {
      showToast(err.message, true);
    }
  }

  async function selectFaceInPicker(faceIdx) {
    if (!state.facePicker) return;
    const { person, photo } = state.facePicker;
    try {
      const res = await api(`/api/people/${person.id}/photos/${encodeURIComponent(photo.filename)}/face`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ face_idx: faceIdx }),
      });
      const idx = state.people.findIndex((p) => p.id === person.id);
      if (idx !== -1) state.people[idx] = res.person;
      renderPeople();
      if (faceIdx === null) showToast(t("toast_ref_ignored"), false, { dismissible: true });
      else if (res.auto_resolved > 0) showToast(t("toast_face_confirmed_cascade", { n: res.auto_resolved }), false, { dismissible: true });
      else showToast(t("toast_face_confirmed", { name: person.name }), false, { dismissible: true });
      await openFacePicker(res.person, photo.filename);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function stepFacePicker(delta) {
    if (state.lightboxMode !== "person" || !state.facePicker || $("lightbox").classList.contains("hidden")) return;
    const photos = state.facePicker.photos || [];
    if (photos.length <= 1) return;
    const curIdx = photos.findIndex((p) => p.filename === state.facePicker.filename);
    const startIdx = curIdx === -1 ? 0 : curIdx;
    const nextIdx = (startIdx + delta + photos.length) % photos.length;
    openFacePicker(state.facePicker.person, photos[nextIdx].filename);
  }

  let lightboxLoadSeq = 0;
  const preloadedLightboxUrls = new Set();

  function preloadAdjacentLightboxFrames() {
    const matches = state.lightboxMatches || [];
    const evId = state.lightboxEventId;
    if (!evId || matches.length <= 1 || state.lightboxIndex < 0) return;
    const len = matches.length;
    const indices = [(state.lightboxIndex + 1) % len, (state.lightboxIndex - 1 + len) % len];
    for (const idx of indices) {
      const m = matches[idx];
      if (!m || !m.filename) continue;
      const url = `/api/events/${evId}/preview/${encodeURIComponent(m.filename)}?full=true`;
      if (preloadedLightboxUrls.has(url)) continue;
      const pre = new Image();
      pre.decoding = "async";
      pre.onload = () => preloadedLightboxUrls.add(url);
      pre.src = url;
    }
  }

  function hasLoadedGridThumb(thumbUrl) {
    const grid = $("results-grid");
    if (!grid) return false;
    const imgs = grid.querySelectorAll("img");
    for (const im of imgs) {
      if (im.getAttribute("src") === thumbUrl && im.complete && im.naturalWidth > 0) {
        return true;
      }
    }
    return false;
  }

  function openLightboxList(eventId, matches, index, personId = null, personName = "") {
    if (FA.setClusterThumbQueuePaused) FA.setClusterThumbQueuePaused(true);
    state.lightboxMode = "results";
    state.facePicker = null;
    state.activeClusterLightbox = null;
    state.lightboxEventId = eventId;
    state.lightboxMatches = matches;
    state.lightboxIndex = index;
    state.lightboxPersonId = personId;
    state.lightboxPersonName = personName;

    $("lightbox-kicker").classList.add("hidden");
    $("lightbox-hint").classList.add("hidden");
    $("lightbox-person-footer").classList.add("hidden");
    const addDbBtn = $("lightbox-add-db");
    addDbBtn.textContent = t("btn_lightbox_add_db");
    const row = matches[index] || {};
    addDbBtn.classList.toggle("hidden", row.view === "removed");
    $("lightbox-face-boxes").classList.add("hidden");
    $("lightbox-face-boxes").innerHTML = "";

    const removeBtn = $("lightbox-remove");
    removeBtn.textContent = t("btn_remove_match");
    removeBtn.classList.toggle("hidden", row.view === "removed");

    $("lightbox").classList.remove("hidden");
    syncScrollLock();
    renderLightboxFrame();
  }

  function openClusterLightbox(eventId, cluster, mode, onPromote) {
    const faces = (cluster && Array.isArray(cluster.faces)) ? cluster.faces : [];
    if (!faces.length) return;
    if (FA.setClusterThumbQueuePaused) FA.setClusterThumbQueuePaused(true);
    state.lightboxMode = "cluster";
    state.showLightboxFaceBox = true;
    state.facePicker = null;
    state.activeClusterLightbox = { eventId, cluster, mode, onPromote };
    state.lightboxEventId = eventId;
    state.lightboxMatches = faces.map((f) => ({
      filename: f.filename,
      bbox_norm: f.bbox_norm,
      score: f.det_score || 0,
      sharpness: f.sharpness || 0,
    }));
    state.lightboxIndex = 0;
    state.lightboxPersonId = "__cluster__";
    state.lightboxPersonName = "";

    const kickerEl = $("lightbox-kicker");
    kickerEl.textContent = t("cluster_lightbox_kicker", { count: faces.length });
    kickerEl.classList.remove("hidden");
    $("lightbox-hint").classList.add("hidden");
    $("lightbox-person-footer").classList.add("hidden");
    $("lightbox-face-boxes").classList.add("hidden");
    $("lightbox-face-boxes").innerHTML = "";
    $("lightbox-remove").classList.add("hidden");

    const addDbBtn = $("lightbox-add-db");
    addDbBtn.textContent = t("btn_add_cluster_person");
    addDbBtn.classList.remove("hidden");

    $("lightbox").classList.remove("hidden");
    syncScrollLock();
    renderLightboxFrame();
  }

  function renderLightboxFrame() {
    const matches = state.lightboxMatches;
    if (!matches.length || state.lightboxIndex < 0) return;
    const seq = ++lightboxLoadSeq;
    state.lightboxView = null;
    state.lightboxFaceIdx = 0;
    const m = matches[state.lightboxIndex];
    const thumbUrl = `/api/events/${state.lightboxEventId}/preview/${encodeURIComponent(m.filename)}`;
    const fullUrl = `${thumbUrl}?full=true`;
    const img = $("lightbox-img");
    const frame = $("lightbox-media-frame");
    const loadingEl = $("lightbox-loading");
    const errorEl = $("lightbox-error");

    $("lightbox-face-overlay").classList.add("hidden");
    if (errorEl) errorEl.classList.add("hidden");
    $("lightbox-caption").textContent =
      state.lightboxMode === "cluster"
        ? `${t("cluster_lightbox_title")} · ${m.filename}`
        : t("lightbox_caption", {
            filename: m.filename,
            score: (m.score * 100).toFixed(0),
          });
    $("lightbox-counter").textContent = `${state.lightboxIndex + 1} / ${matches.length}`;
    syncLightboxActionButtons();
    const showArrows = matches.length > 1;
    $("lightbox-prev").classList.toggle("hidden", !showArrows);
    $("lightbox-next").classList.toggle("hidden", !showArrows);
    if (state.lightboxInfoOpen) refreshLightboxInfoPanel();

    const applyLoadedUrl = (url, triggerPreload = true) => {
      if (seq !== lightboxLoadSeq) return;
      img.onload = () => {
        if (seq !== lightboxLoadSeq) return;
        positionLightboxMediaAndOverlay();
      };
      img.src = url;
      if (frame) frame.classList.remove("is-swapping");
      if (loadingEl) loadingEl.classList.add("hidden");
      if (errorEl) errorEl.classList.add("hidden");
      if (img.complete && img.naturalWidth) positionLightboxMediaAndOverlay();
      if (triggerPreload) preloadAdjacentLightboxFrames();
    };

    if (preloadedLightboxUrls.has(fullUrl)) {
      applyLoadedUrl(fullUrl, true);
      return;
    }

    const usedThumbPreview = state.lightboxMode === "results" && hasLoadedGridThumb(thumbUrl);
    if (usedThumbPreview) {
      applyLoadedUrl(thumbUrl, false);
    } else {
      if (frame) frame.classList.add("is-swapping");
      if (loadingEl) loadingEl.classList.remove("hidden");
      img.removeAttribute("src");
    }

    const fullLoader = new Image();
    fullLoader.decoding = "async";
    fullLoader.onload = () => {
      preloadedLightboxUrls.add(fullUrl);
      applyLoadedUrl(fullUrl, true);
    };
    fullLoader.onerror = () => {
      if (seq !== lightboxLoadSeq) return;
      if (usedThumbPreview) {
        preloadAdjacentLightboxFrames();
        return;
      }
      const fallback = new Image();
      fallback.decoding = "async";
      fallback.onload = () => applyLoadedUrl(thumbUrl, true);
      fallback.onerror = () => {
        if (seq !== lightboxLoadSeq) return;
        if (frame) frame.classList.remove("is-swapping");
        if (loadingEl) loadingEl.classList.add("hidden");
        if (errorEl) errorEl.classList.remove("hidden");
      };
      fallback.src = thumbUrl;
    };
    fullLoader.src = fullUrl;
  }

  async function handleLightboxRemove() {
    if ($("lightbox").classList.contains("hidden")) return;
    if (state.lightboxMode === "person") {
      await selectFaceInPicker(null);
      return;
    }
    const evId = state.lightboxEventId;
    const currentMatch = state.lightboxMatches[state.lightboxIndex];
    if (!evId || !currentMatch || state.lightboxMode !== "results") return;
    // Zoomed on one face of a group photo: that is the person meant
    const face = state.zoomLightboxFace && !state.lightboxView ? lightboxFaces()[state.lightboxFaceIdx] : null;
    const before = { list: state.lightboxMatches, index: state.lightboxIndex };
    let after = null;
    const show = (list, index) => {
      state.lightboxMatches = list;
      state.lightboxIndex = index;
      renderLightboxFrame();
    };
    FA.askRemoval($("lightbox-remove"), evId, currentMatch, {
      preselect: face ? [face.person_id] : null,
      onRemoved: (ids) => {
        if ($("lightbox").classList.contains("hidden") || state.lightboxMatches !== before.list) return;
        const left = (currentMatch.people_ids || []).filter((id) => !ids.includes(id));
        const names = (currentMatch.people_names || []).filter((_, i) => left.includes(currentMatch.people_ids[i]));
        const rest = (currentMatch.all_faces || []).filter((f) => left.includes(f.person_id));
        const gone = Boolean(currentMatch.person_id) || !left.length;
        // Keep going through the same list, in the order and with the filters on screen
        after = before.list.flatMap((m) =>
          m !== currentMatch ? [m] : gone ? [] : [{ ...m, people_ids: left, people_names: names, all_faces: rest, ...(rest[0] ? { score: rest[0].score, bbox_norm: rest[0].bbox_norm } : {}) }]
        );
        if (after.length) show(after, Math.min(before.index, after.length - 1));
        else closeLightbox();
      },
      onUndone: () => {
        if (!$("lightbox").classList.contains("hidden") && state.lightboxMatches === after) show(before.list, before.index);
      },
    });
  }

  function stepLightbox(delta) {
    if ($("lightbox").classList.contains("hidden")) return;
    if (state.lightboxMode === "person") {
      stepFacePicker(delta);
      return;
    }
    if (!state.lightboxMatches.length) return;
    const len = state.lightboxMatches.length;
    state.lightboxIndex = (state.lightboxIndex + delta + len) % len;
    renderLightboxFrame();
  }

  function closeLightbox() {
    lightboxLoadSeq += 1;
    $("lightbox").classList.add("hidden");
    $("lightbox-img").removeAttribute("src");
    const loadingEl = $("lightbox-loading");
    const errorEl = $("lightbox-error");
    if (loadingEl) loadingEl.classList.add("hidden");
    if (errorEl) errorEl.classList.add("hidden");
    const frame = $("lightbox-media-frame");
    frame.style.transform = "";
    frame.classList.remove("is-zoomed", "is-dragging", "is-swapping", "is-animating");
    state.lightboxView = null;
    $("lightbox-faces").classList.add("hidden");
    $("lightbox-face-boxes").innerHTML = "";
    $("lightbox-face-boxes").classList.add("hidden");
    $("lightbox-person-footer").classList.add("hidden");
    state.lightboxInfoOpen = false;
    if ($("lightbox-info-panel")) $("lightbox-info-panel").classList.add("hidden");
    state.lightboxMode = "results";
    state.facePicker = null;
    state.activeClusterLightbox = null;
    if (FA.setClusterThumbQueuePaused) FA.setClusterThumbQueuePaused(false);
    state.lightboxEventId = null;
    state.lightboxMatches = [];
    state.lightboxIndex = -1;
    state.lightboxPersonId = null;
    state.lightboxPersonName = "";
    syncScrollLock();
  }

  function bindPeopleLightboxHandlers() {
    $("btn-owners-select-all").addEventListener("click", () => {
      const humans = humanProfiles();
      if (!humans.length) return;
      state.newPetOwnersTouched = true;
      const sel = new Set(state.newPetOwnerIds);
      const allSelected = humans.every((h) => sel.has(h.id));
      state.newPetOwnerIds = allSelected ? [] : humans.map((h) => h.id);
      renderNewPetOwners();
    });
    document.querySelectorAll("#new-person-kind-group .kind-btn").forEach((btn) => {
      btn.addEventListener("click", () => setNewPersonKind(btn.dataset.kind));
    });
    if ($("btn-new-pet-open-models")) {
      $("btn-new-pet-open-models").addEventListener("click", () => {
        if (FA.openSettingsModal) FA.openSettingsModal({ scrollTo: "pet" });
      });
    }

    const fileInput = $("new-person-files");
    const dropzone = $("new-person-dropzone");
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files.length) {
        appendPendingFiles(Array.from(fileInput.files));
        fileInput.value = "";
      }
    });
    const allowedDropExts = /\.(jpe?g|png|webp|heic|heif|avif)$/i;
    let dropDragDepth = 0;
    dropzone.addEventListener("dragenter", (e) => {
      e.preventDefault();
      dropDragDepth += 1;
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragover", (e) => {
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
      dropzone.classList.add("dragover");
    });
    dropzone.addEventListener("dragleave", () => {
      dropDragDepth = Math.max(0, dropDragDepth - 1);
      if (dropDragDepth === 0) dropzone.classList.remove("dragover");
    });
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropDragDepth = 0;
      dropzone.classList.remove("dragover");
      const rawFiles = e.dataTransfer && e.dataTransfer.files ? Array.from(e.dataTransfer.files) : [];
      if (!rawFiles.length) return;
      const validFiles = rawFiles.filter((f) => allowedDropExts.test(f.name || "") || (f.type && f.type.startsWith("image/")));
      const skipped = rawFiles.length - validFiles.length;
      if (validFiles.length) appendPendingFiles(validFiles);
      if (skipped > 0) showToast(t("toast_unsupported_files_skipped", { count: skipped }), true);
    });

    const gridViewBtn = $("btn-pending-view-grid");
    const listViewBtn = $("btn-pending-view-list");
    const addPendingBtn = $("btn-pending-add");
    const clearPendingBtn = $("btn-pending-clear");
    if (gridViewBtn) {
      gridViewBtn.addEventListener("click", () => {
        state.pendingPreviewMode = "grid";
        updateDropLabel();
      });
    }
    if (listViewBtn) {
      listViewBtn.addEventListener("click", () => {
        state.pendingPreviewMode = "list";
        updateDropLabel();
      });
    }
    if (addPendingBtn) {
      addPendingBtn.addEventListener("click", () => {
        fileInput.click();
      });
    }
    if (clearPendingBtn) {
      clearPendingBtn.addEventListener("click", () => {
        state.pendingFiles = [];
        fileInput.value = "";
        updateDropLabel();
      });
    }

    $("btn-create-person").addEventListener("click", async () => {
      const name = $("new-person-name").value.trim();
      if (!name) {
        showToast(t("toast_name_required"), true);
        return;
      }
      const btn = $("btn-create-person");
      creatingPerson = true;
      btn.disabled = true;
      try {
        const person = await api("/api/people", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            name,
            kind: state.newPersonKind,
            owner_person_ids: state.newPersonKind === "pet" ? state.newPetOwnerIds : [],
            use_collar_cue: state.newPersonKind === "pet" ? Boolean($("new-pet-collar-cue").checked) : true,
            groups: state.newPersonGroups,
            event_id: state.activeEventId,
          }),
        });
        const filesToUpload = state.pendingFiles.slice();
        $("new-person-name").value = "";
        fileInput.value = "";
        state.pendingFiles = [];
        state.newPetOwnerIds = [];
        state.newPetOwnersTouched = false;
        state.newPersonGroups = [];
        clearPeopleFilters(); // the new card must be visible
        setNewPersonKind("person");
        updateDropLabel();
        let uploadResult = null;
        if (filesToUpload.length) {
          uploadResult = await uploadPersonPhotos(person.id, filesToUpload);
        }
        await FA.refreshAll();
        if (!uploadResult || !uploadResult.showedWarning) {
          showToast(t("toast_person_added", { name: person.name }));
        }
      } catch (err) {
        showToast(err.message, true);
      } finally {
        creatingPerson = false;
        syncNewPetModelGate();
      }
    });

    // These act on the people shown: with a filter, on that group only
    const shownIds = () => shownPeople().map((p) => p.id);
    $("btn-select-all-people").addEventListener("click", () => saveSelection((ids) => new Set([...ids, ...shownIds()])));
    $("btn-deselect-all-people").addEventListener("click", () => {
      const shown = new Set(shownIds());
      return saveSelection((ids) => [...ids].filter((id) => !shown.has(id)));
    });
    $("btn-select-only-people").addEventListener("click", () => saveSelection(() => shownIds()));

    $("people-search").addEventListener("input", (e) => {
      state.peopleQuery = e.target.value;
      renderPeople();
    });
    $("btn-people-filter").addEventListener("click", (e) => {
      // Fewer cards would shorten the page and move the panel away from the pointer
      const grid = $("people-grid");
      grid.style.minHeight = `${grid.offsetHeight}px`;
      toggleCheckPanel(e.currentTarget, { t, getContent: filterChoices, onClose: () => { grid.style.minHeight = ""; } });
    });
    $("btn-new-person-groups").addEventListener("click", (e) =>
      toggleCheckPanel(e.currentTarget, {
        t,
        getContent: () =>
          groupChoices(state.newPersonGroups, (next) => {
            state.newPersonGroups = next;
            renderNewPersonGroups();
            refreshCheckPanel();
          }),
      })
    );
    $("btn-clear-people-filters").addEventListener("click", () => {
      clearPeopleFilters();
      renderPeople();
    });
    $("lightbox-zoom-face").addEventListener("click", () => setLightboxZoom(!isLightboxZoomed()));

    // Trackpad: pinch to zoom (sent as Ctrl + wheel, or as gesture events by Safari and the Mac app),
    // two fingers to move around. Mouse: Ctrl or Cmd + wheel.
    const stage = $("lightbox-stage");
    stage.addEventListener("wheel", (e) => {
      e.preventDefault();
      const unit = e.deltaMode === 1 ? 16 : 1;
      if (e.ctrlKey || e.metaKey) {
        const delta = Math.max(-30, Math.min(30, e.deltaY * unit));
        zoomLightboxAt(Math.exp(-delta * 0.01), e.clientX, e.clientY);
      } else if (isLightboxZoomed()) {
        $("lightbox-media-frame").classList.remove("is-animating");
        moveLightboxView(-e.deltaX * unit, -e.deltaY * unit);
      }
    }, { passive: false });
    let pinchScale = 1;
    stage.addEventListener("gesturestart", (e) => {
      e.preventDefault();
      pinchScale = 1;
    });
    stage.addEventListener("gesturechange", (e) => {
      e.preventDefault();
      zoomLightboxAt(e.scale / pinchScale, e.clientX, e.clientY);
      pinchScale = e.scale;
    });
    stage.addEventListener("gestureend", (e) => e.preventDefault());

    const mediaFrame = $("lightbox-media-frame");
    let panDrag = null;
    mediaFrame.addEventListener("pointerdown", (e) => {
      if (!isLightboxZoomed() || e.button !== 0) return;
      if (e.target && e.target.closest && e.target.closest(".face-box")) return;
      e.preventDefault();
      panDrag = {
        pointerId: e.pointerId,
        x: e.clientX,
        y: e.clientY,
      };
      mediaFrame.classList.add("is-dragging");
      if (mediaFrame.setPointerCapture) mediaFrame.setPointerCapture(e.pointerId);
    });
    mediaFrame.addEventListener("pointermove", (e) => {
      if (!panDrag || e.pointerId !== panDrag.pointerId) return;
      const dx = e.clientX - panDrag.x;
      const dy = e.clientY - panDrag.y;
      if (!dx && !dy) return;
      panDrag.x = e.clientX;
      panDrag.y = e.clientY;
      moveLightboxView(dx, dy);
    });
    const endPanDrag = (e) => {
      if (!panDrag || e.pointerId !== panDrag.pointerId) return;
      panDrag = null;
      mediaFrame.classList.remove("is-dragging");
      if (mediaFrame.releasePointerCapture && mediaFrame.hasPointerCapture && mediaFrame.hasPointerCapture(e.pointerId)) {
        mediaFrame.releasePointerCapture(e.pointerId);
      }
    };
    mediaFrame.addEventListener("pointerup", endPanDrag);
    mediaFrame.addEventListener("pointercancel", endPanDrag);
    mediaFrame.addEventListener("dblclick", (e) => {
      if (e.target && e.target.closest && e.target.closest(".face-box")) return;
      if (isLightboxZoomed()) setLightboxZoom(false);
      else if (getActiveLightboxBbox()) setLightboxZoom(true);
    });
    $("lightbox-toggle-box").addEventListener("click", () => {
      state.showLightboxFaceBox = !state.showLightboxFaceBox;
      syncLightboxActionButtons();
      positionLightboxMediaAndOverlay();
    });
    if ($("lightbox-info-btn")) {
      $("lightbox-info-btn").addEventListener("click", toggleLightboxInfo);
    }
    $("lightbox-remove").addEventListener("click", handleLightboxRemove);
    $("lightbox-close").addEventListener("click", closeLightbox);
    $("lightbox-prev").addEventListener("click", () => stepLightbox(-1));
    $("lightbox-next").addEventListener("click", () => stepLightbox(1));
    document.querySelector("#lightbox .lightbox-backdrop").addEventListener("click", closeLightbox);
    window.addEventListener("resize", positionLightboxMediaAndOverlay);
  }

  Object.assign(FA, {
    renderNewPetOwners,
    syncNewPetModelGate,
    updateDropLabel,
    refreshPeopleOnly,
    renderPeople,
    openLightboxList,
    openClusterLightbox,
    toggleLightboxInfo,
    handleLightboxRemove,
    stepLightbox,
    stepLightboxFace,
    setLightboxZoom,
    closeLightbox,
    bindPeopleLightboxHandlers,
  });
})();
