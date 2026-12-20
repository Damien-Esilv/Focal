/* Focal — Step 2 (People & Pets Composer), Face Picker & Unified Lightbox */
(() => {
  const FA = window.FocalApp;
  const { $, state, showToast, activeEvent, updateAllSliders, syncScrollLock, updateModelStatus } = FA;
  const { t } = window.I18N;
  const { request: api } = window.FFApi;
  const { createPersonCard } = window.FFComponents;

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

      if (res.models_pending) {
        showToast(t("toast_refs_pending_model", { added: added.length }));
      } else if (needsConfirmAdded > 0) {
        showToast(
          t("toast_refs_need_face_pick", { name: personName, count: needsConfirmAdded }),
          true
        );
        showedWarning = true;
      } else if (validAdded === 0 && noFaceAdded > 0) {
        showToast(
          t("toast_refs_no_face_detected", { name: personName, count: noFaceAdded }),
          true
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

  function renderPeople() {
    const grid = $("people-grid");
    const empty = $("people-empty");
    const ev = activeEvent();
    const selectedIds = new Set(
      ev && Array.isArray(ev.selected_person_ids)
        ? ev.selected_person_ids
        : state.people.map((p) => p.id)
    );

    $("tab-people-count").textContent = String(state.people.length);
    FA.updateRunSummary();
    renderNewPetOwners();

    if (!state.people.length) {
      grid.innerHTML = "";
      empty.classList.remove("hidden");
      return;
    }
    empty.classList.add("hidden");
    grid.innerHTML = "";

    const allHumans = humanProfiles();
    for (const person of state.people) {
      grid.appendChild(
        createPersonCard(person, {
          isSelected: selectedIds.has(person.id),
          allHumans,
          t,
          onToggle: async (pid, checked) => {
            const evCur = await FA.ensureActiveEvent();
            const set = new Set(evCur.selected_person_ids || []);
            if (checked) set.add(pid);
            else set.delete(pid);
            evCur.selected_person_ids = Array.from(set);
            await FA.saveActiveEvent(true);
            renderPeople();
          },
          onAddPhotos: (pid, files) => uploadPersonPhotos(pid, files),
          onDeletePhoto: async (pid, fname) => {
            await api(`/api/people/${pid}/photos/${encodeURIComponent(fname)}`, { method: "DELETE" });
            await refreshPeopleOnly();
            showToast(t("toast_ref_removed"));
          },
          onDeletePerson: async (pid) => {
            if (!(await FA.confirmDialog(t("confirm_del_person")))) return;
            await api(`/api/people/${pid}`, { method: "DELETE" });
            await FA.refreshAll();
            showToast(t("toast_person_deleted"));
          },
          onInspectPhoto: (prs, fname) => openFacePicker(prs, fname),
          onUpdatePetSettings: async (pid, patch) => {
            try {
              await api(`/api/people/${pid}`, {
                method: "PUT",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify(patch),
              });
              await refreshPeopleOnly();
              showToast(t("toast_pet_updated"));
            } catch (err) {
              showToast(err.message, true);
            }
          },
        })
      );
    }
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
    const m = state.lightboxMatches[state.lightboxIndex];
    return m && Array.isArray(m.bbox_norm) && m.bbox_norm.length === 4 ? m.bbox_norm : null;
  }

  function syncLightboxActionButtons() {
    const bbox = getActiveLightboxBbox();
    const hasBbox = Boolean(bbox);
    const zoomBtn = $("lightbox-zoom-face");
    zoomBtn.classList.toggle("hidden", !hasBbox);
    zoomBtn.textContent = state.zoomLightboxFace ? t("btn_unzoom_face") : t("btn_zoom_face");
    zoomBtn.classList.toggle("is-active", state.zoomLightboxFace);

    const boxBtn = $("lightbox-toggle-box");
    const hasBoxes = state.lightboxMode === "results"
      ? hasBbox
      : Boolean(state.facePicker && (state.facePicker.photo.faces || []).length > 0);
    boxBtn.classList.toggle("hidden", !hasBoxes);
    boxBtn.textContent = state.showLightboxFaceBox ? t("btn_hide_face_box") : t("btn_show_face_box");
    boxBtn.classList.toggle("is-active", state.showLightboxFaceBox);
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
    frame.style.width = `${rw}px`;
    frame.style.height = `${rh}px`;

    const bbox = getActiveLightboxBbox();
    if (state.zoomLightboxFace && bbox) {
      const [x1, y1, x2, y2] = bbox;
      const cx = (x1 + x2) / 2;
      const cy = (y1 + y2) / 2;
      const boxSpan = Math.max(0.08, Math.max(x2 - x1, y2 - y1));
      const zoomScale = Math.min(4.2, Math.max(2.0, 0.36 / boxSpan));
      const baseTx = (0.5 - cx) * rw * zoomScale;
      const baseTy = (0.5 - cy) * rh * zoomScale;
      const maxOffX = Math.max(0, (rw * zoomScale - rw * 0.2) / 2);
      const maxOffY = Math.max(0, (rh * zoomScale - rh * 0.2) / 2);
      const tx = Math.max(-maxOffX, Math.min(maxOffX, baseTx + (state.lightboxPanX || 0)));
      const ty = Math.max(-maxOffY, Math.min(maxOffY, baseTy + (state.lightboxPanY || 0)));
      state.lightboxPanX = tx - baseTx;
      state.lightboxPanY = ty - baseTy;
      frame.style.transform = `translate(${tx.toFixed(1)}px, ${ty.toFixed(1)}px) scale(${zoomScale.toFixed(3)})`;
      frame.style.setProperty("--lb-inv-scale", (1 / zoomScale).toFixed(3));
      frame.classList.add("is-zoomed");
    } else {
      frame.style.transform = "";
      frame.style.setProperty("--lb-inv-scale", "1");
      frame.classList.remove("is-zoomed", "is-dragging");
    }

    if (state.lightboxMode === "person") {
      const faces = (state.facePicker && state.facePicker.photo && state.facePicker.photo.faces) || [];
      $("lightbox-face-boxes").classList.toggle("hidden", !faces.length || !state.showLightboxFaceBox);
      overlay.classList.add("hidden");
      return;
    }

    if (state.lightboxMode !== "results" || !bbox || !state.showLightboxFaceBox) {
      overlay.classList.add("hidden");
      return;
    }

    const m = state.lightboxMatches[state.lightboxIndex];
    const box = $("lightbox-face-box");
    const label = $("lightbox-face-label");
    overlay.querySelectorAll(".lightbox-extra-face-box").forEach((el) => el.remove());

    const multiFaces = !state.lightboxPersonId && m && Array.isArray(m.all_faces) && m.all_faces.length ? m.all_faces : null;
    if (multiFaces) {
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
    label.textContent = state.lightboxPersonName ? `${state.lightboxPersonName} · ${scorePct}` : scorePct;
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
      state.lightboxPanX = 0;
      state.lightboxPanY = 0;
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
      const img = $("lightbox-img");
      img.onload = () => positionLightboxMediaAndOverlay();
      img.src = `/api/people/${updatedPerson.id}/photos/${encodeURIComponent(filename)}?full=true`;
      $("lightbox").classList.remove("hidden");
      syncScrollLock();
      if (img.complete && img.naturalWidth) positionLightboxMediaAndOverlay();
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
      if (faceIdx === null) showToast(t("toast_ref_ignored"));
      else if (res.auto_resolved > 0) showToast(t("toast_face_confirmed_cascade", { n: res.auto_resolved }));
      else showToast(t("toast_face_confirmed", { name: person.name }));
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

  function openLightboxList(eventId, matches, index, personId = null, personName = "") {
    state.lightboxMode = "results";
    state.facePicker = null;
    state.lightboxEventId = eventId;
    state.lightboxMatches = matches;
    state.lightboxIndex = index;
    state.lightboxPersonId = personId;
    state.lightboxPersonName = personName;

    $("lightbox-kicker").classList.add("hidden");
    $("lightbox-hint").classList.add("hidden");
    $("lightbox-person-footer").classList.add("hidden");
    $("lightbox-add-db").classList.remove("hidden");
    $("lightbox-face-boxes").classList.add("hidden");
    $("lightbox-face-boxes").innerHTML = "";

    const removeBtn = $("lightbox-remove");
    removeBtn.textContent = t("btn_remove_match");
    removeBtn.classList.toggle("hidden", !personId);

    renderLightboxFrame();
    $("lightbox").classList.remove("hidden");
    syncScrollLock();
    positionLightboxMediaAndOverlay();
  }

  function renderLightboxFrame() {
    const matches = state.lightboxMatches;
    if (!matches.length || state.lightboxIndex < 0) return;
    state.lightboxPanX = 0;
    state.lightboxPanY = 0;
    const m = matches[state.lightboxIndex];
    const fullUrl = `/api/events/${state.lightboxEventId}/preview/${encodeURIComponent(m.filename)}?full=true`;
    const img = $("lightbox-img");
    $("lightbox-face-overlay").classList.add("hidden");
    img.onload = () => positionLightboxMediaAndOverlay();
    img.src = fullUrl;
    $("lightbox-caption").textContent = t("lightbox_caption", {
      filename: m.filename,
      score: (m.score * 100).toFixed(0),
    });
    $("lightbox-counter").textContent = `${state.lightboxIndex + 1} / ${matches.length}`;
    syncLightboxActionButtons();
    const showArrows = matches.length > 1;
    $("lightbox-prev").classList.toggle("hidden", !showArrows);
    $("lightbox-next").classList.toggle("hidden", !showArrows);
    if (img.complete && img.naturalWidth) positionLightboxMediaAndOverlay();
  }

  async function handleLightboxRemove() {
    if ($("lightbox").classList.contains("hidden")) return;
    if (state.lightboxMode === "person") {
      await selectFaceInPicker(null);
      return;
    }
    const evId = state.lightboxEventId;
    const personId = state.lightboxPersonId;
    const personName = state.lightboxPersonName;
    const currentMatch = state.lightboxMatches[state.lightboxIndex];
    if (!evId || !personId || !currentMatch) return;

    const btn = $("lightbox-remove");
    btn.disabled = true;
    try {
      const updatedResults = await FA.removeMatchedPhoto(evId, personId, personName, currentMatch.filename);
      const updatedMatches = (updatedResults && updatedResults.people && updatedResults.people[personId] && updatedResults.people[personId].matches) || [];
      if (!updatedMatches.length) {
        closeLightbox();
      } else {
        state.lightboxMatches = updatedMatches;
        state.lightboxIndex = Math.min(state.lightboxIndex, updatedMatches.length - 1);
        renderLightboxFrame();
      }
    } catch (err) {
      showToast(err.message, true);
    } finally {
      btn.disabled = false;
    }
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
    $("lightbox").classList.add("hidden");
    $("lightbox-img").src = "";
    const frame = $("lightbox-media-frame");
    frame.style.transform = "";
    frame.style.removeProperty("--lb-inv-scale");
    frame.classList.remove("is-zoomed", "is-dragging");
    state.lightboxPanX = 0;
    state.lightboxPanY = 0;
    $("lightbox-face-boxes").innerHTML = "";
    $("lightbox-face-boxes").classList.add("hidden");
    $("lightbox-person-footer").classList.add("hidden");
    state.lightboxMode = "results";
    state.facePicker = null;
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

    const fileInput = $("new-person-files");
    const dropzone = $("new-person-dropzone");
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files.length) {
        appendPendingFiles(Array.from(fileInput.files));
        fileInput.value = "";
      }
    });
    dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer && e.dataTransfer.files.length) {
        appendPendingFiles(Array.from(e.dataTransfer.files));
      }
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
          }),
        });
        const filesToUpload = state.pendingFiles.slice();
        $("new-person-name").value = "";
        fileInput.value = "";
        state.pendingFiles = [];
        state.newPetOwnerIds = [];
        state.newPetOwnersTouched = false;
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
        btn.disabled = false;
      }
    });

    $("btn-select-all-people").addEventListener("click", async () => {
      const ev = await FA.ensureActiveEvent();
      ev.selected_person_ids = state.people.map((p) => p.id);
      await FA.saveActiveEvent(true);
      renderPeople();
    });
    $("btn-deselect-all-people").addEventListener("click", async () => {
      const ev = activeEvent();
      if (!ev) return;
      ev.selected_person_ids = [];
      await FA.saveActiveEvent(true);
      renderPeople();
    });

    $("lightbox-zoom-face").addEventListener("click", () => {
      state.zoomLightboxFace = !state.zoomLightboxFace;
      state.lightboxPanX = 0;
      state.lightboxPanY = 0;
      syncLightboxActionButtons();
      positionLightboxMediaAndOverlay();
    });

    const mediaFrame = $("lightbox-media-frame");
    let panDrag = null;
    mediaFrame.addEventListener("pointerdown", (e) => {
      if (!state.zoomLightboxFace || e.button !== 0) return;
      if (e.target && e.target.closest && e.target.closest(".face-box")) return;
      e.preventDefault();
      panDrag = {
        pointerId: e.pointerId,
        startX: e.clientX,
        startY: e.clientY,
        origPanX: state.lightboxPanX || 0,
        origPanY: state.lightboxPanY || 0,
      };
      mediaFrame.classList.add("is-dragging");
      if (mediaFrame.setPointerCapture) mediaFrame.setPointerCapture(e.pointerId);
    });
    mediaFrame.addEventListener("pointermove", (e) => {
      if (!panDrag || e.pointerId !== panDrag.pointerId) return;
      state.lightboxPanX = panDrag.origPanX + (e.clientX - panDrag.startX);
      state.lightboxPanY = panDrag.origPanY + (e.clientY - panDrag.startY);
      positionLightboxMediaAndOverlay();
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
      if (!getActiveLightboxBbox()) return;
      state.zoomLightboxFace = !state.zoomLightboxFace;
      state.lightboxPanX = 0;
      state.lightboxPanY = 0;
      syncLightboxActionButtons();
      positionLightboxMediaAndOverlay();
    });
    $("lightbox-toggle-box").addEventListener("click", () => {
      state.showLightboxFaceBox = !state.showLightboxFaceBox;
      syncLightboxActionButtons();
      positionLightboxMediaAndOverlay();
    });
    $("lightbox-remove").addEventListener("click", handleLightboxRemove);
    $("lightbox-close").addEventListener("click", closeLightbox);
    $("lightbox-prev").addEventListener("click", () => stepLightbox(-1));
    $("lightbox-next").addEventListener("click", () => stepLightbox(1));
    document.querySelector("#lightbox .lightbox-backdrop").addEventListener("click", closeLightbox);
    window.addEventListener("resize", positionLightboxMediaAndOverlay);
  }

  Object.assign(FA, {
    renderNewPetOwners,
    updateDropLabel,
    refreshPeopleOnly,
    renderPeople,
    openLightboxList,
    handleLightboxRemove,
    stepLightbox,
    closeLightbox,
    bindPeopleLightboxHandlers,
  });
})();
