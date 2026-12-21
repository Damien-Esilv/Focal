/* Single source of truth for reusable DOM components. */
(() => {
  function escapeHtml(str) {
    return String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function createEventListItem(
    ev,
    { isActive, canDelete, openUp, noLocationLabel, cacheLabel, clearCacheLabel, renameLabel, deleteLabel, optionsLabel, onSelect, onRename, onClearCache, onDelete }
  ) {
    const li = document.createElement("li");
    li.className = "event-list-row" + (isActive ? " active" : "");

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "event-item" + (isActive ? " active" : "");
    const locText = ev.location && ev.location.label ? ev.location.label : noLocationLabel;
    const cs = ev.cache_stats || {};
    const hasCache = Boolean((cs.size_mb && cs.size_mb > 0) || (cs.cached_photos && cs.cached_photos > 0) || cs.has_embeddings);
    const cacheHtml = hasCache && cacheLabel ? ` · <span class="event-item-cache">${escapeHtml(cacheLabel)}</span>` : "";
    btn.innerHTML = `
      <span class="event-item-body">
        <span class="event-item-name">${escapeHtml(ev.name)}</span>
        <span class="event-item-meta">${escapeHtml(locText)}${cacheHtml}</span>
      </span>
    `;
    btn.addEventListener("click", () => onSelect(ev));
    li.appendChild(btn);

    const menuWrap = document.createElement("div");
    menuWrap.className = "event-menu-wrap" + (openUp ? " open-up" : "");

    const menuBtn = document.createElement("button");
    menuBtn.type = "button";
    menuBtn.className = "event-menu-btn";
    menuBtn.title = optionsLabel || "Options";
    menuBtn.setAttribute("aria-label", `${optionsLabel || "Options"} ${ev.name}`);
    menuBtn.setAttribute("aria-haspopup", "menu");
    menuBtn.setAttribute("aria-expanded", "false");
    menuBtn.innerHTML = `<span aria-hidden="true">•••</span>`;

    const dropdown = document.createElement("div");
    dropdown.className = "event-dropdown hidden";
    dropdown.setAttribute("role", "menu");

    const renameBtn = document.createElement("button");
    renameBtn.type = "button";
    renameBtn.className = "event-dropdown-item";
    renameBtn.setAttribute("role", "menuitem");
    renameBtn.textContent = renameLabel || "Rename";
    renameBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      menuWrap.classList.remove("is-open");
      dropdown.classList.add("hidden");
      menuBtn.setAttribute("aria-expanded", "false");
      if (onRename) onRename(ev);
    });
    dropdown.appendChild(renameBtn);

    if (hasCache && onClearCache) {
      const clearBtn = document.createElement("button");
      clearBtn.type = "button";
      clearBtn.className = "event-dropdown-item";
      clearBtn.setAttribute("role", "menuitem");
      clearBtn.textContent = clearCacheLabel || "Clear cache";
      clearBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        menuWrap.classList.remove("is-open");
        dropdown.classList.add("hidden");
        menuBtn.setAttribute("aria-expanded", "false");
        onClearCache(ev);
      });
      dropdown.appendChild(clearBtn);
    }

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "event-dropdown-item is-danger";
    delBtn.setAttribute("role", "menuitem");
    delBtn.textContent = deleteLabel || "Delete";
    delBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      menuWrap.classList.remove("is-open");
      dropdown.classList.add("hidden");
      menuBtn.setAttribute("aria-expanded", "false");
      if (onDelete) onDelete(ev);
    });
    dropdown.appendChild(delBtn);

    menuBtn.addEventListener("click", (e) => {
      e.stopPropagation();
      const willOpen = dropdown.classList.contains("hidden");
      document.querySelectorAll(".event-menu-wrap.is-open").forEach((w) => {
        w.classList.remove("is-open");
        const d = w.querySelector(".event-dropdown");
        const b = w.querySelector(".event-menu-btn");
        if (d) d.classList.add("hidden");
        if (b) b.setAttribute("aria-expanded", "false");
      });
      if (willOpen) {
        menuWrap.classList.add("is-open");
        dropdown.classList.remove("hidden");
        menuBtn.setAttribute("aria-expanded", "true");
      }
    });

    menuWrap.appendChild(menuBtn);
    menuWrap.appendChild(dropdown);
    li.appendChild(menuWrap);
    return li;
  }

  function createPersonCard(
    person,
    { isSelected, allHumans = [], t, onToggle, onAddPhotos, onDeletePhoto, onDeletePerson, onInspectPhoto, onUpdatePetSettings }
  ) {
    const photos = person.photos || [];
    const validCount = photos.filter((p) => p.valid).length;
    const confirmCount = photos.filter((p) => p.needs_confirmation).length;
    const isPet = person.kind === "pet";
    const card = document.createElement("div");
    card.className = "person-card" + (isSelected ? " selected" : "");

    const thumbsHtml = photos
      .map((ph) => {
        const mode = ph.selection_mode || (ph.valid ? "auto_solo" : "no_face");
        let badgeClass = "ref-status-warn";
        let badgeText = t("badge_face_none");
        if (mode === "pending_model" || ph.pending_analysis) {
          badgeClass = "ref-status-pending";
          badgeText = t("badge_ref_pending_model");
        } else if (mode === "auto_solo") {
          badgeClass = "ref-status-ok";
          badgeText = t("badge_face_ok");
        } else if (mode === "auto_anchor") {
          badgeClass = "ref-status-ok";
          badgeText = t("badge_face_auto");
        } else if (mode === "manual") {
          badgeClass = "ref-status-ok";
          badgeText = t("badge_face_manual");
        } else if (mode === "auto_common" || mode === "ambiguous") {
          badgeClass = "ref-status-warn";
          badgeText = t("badge_face_confirm");
        } else if (mode === "ignored") {
          badgeClass = "ref-status-muted";
          badgeText = t("badge_face_ignored");
        }

        const cropIdx = ph.selected_face_idx != null ? ph.selected_face_idx : ph.suggested_face_idx;
        const hasCrop = cropIdx != null && (ph.faces && ph.faces.length > 0);
        const cropIsSuggested = ph.selected_face_idx == null && ph.suggested_face_idx != null;
        const cropHtml = hasCrop
          ? `<span class="ref-face-crop ${cropIsSuggested ? "suggested" : ""}"><img src="/api/people/${person.id}/photos/${encodeURIComponent(ph.filename)}/face-crop?face_idx=${cropIdx}&m=${escapeHtml(mode)}" alt="" loading="lazy" /></span>`
          : "";

        const wrapClasses = ["ref-thumb-wrap"];
        if (ph.needs_confirmation) wrapClasses.push("needs-confirm");
        if (mode === "ignored") wrapClasses.push("is-ignored");

        return `
          <div class="${wrapClasses.join(" ")}" data-filename="${escapeHtml(ph.filename)}" title="${escapeHtml(t("title_click_to_pick"))}">
            <img src="/api/people/${person.id}/photos/${encodeURIComponent(ph.filename)}" alt="" loading="lazy" />
            ${cropHtml}
            <span class="ref-status-dot ${badgeClass}">${escapeHtml(badgeText)}</span>
            <button class="ref-del-btn" data-filename="${escapeHtml(ph.filename)}" type="button" title="${escapeHtml(t("title_del_ref"))}">×</button>
          </div>
        `;
      })
      .join("");

    const confirmPill = confirmCount > 0
      ? `<span class="micro-tag micro-tag-warn">${escapeHtml(t("confirm_needed_tag", { n: confirmCount }))}</span>`
      : "";
    const kindPill = isPet
      ? `<span class="person-kind-pill">${escapeHtml(t("badge_kind_pet"))}</span>`
      : "";

    let petMetaHtml = "";
    if (isPet) {
      const ownerSet = new Set(person.owner_person_ids || []);
      const allOwnersOn = allHumans.length > 0 && allHumans.every((h) => ownerSet.has(h.id));
      const allBtn = allHumans.length >= 2
        ? `<button type="button" class="owner-chip owner-chip-all${allOwnersOn ? " active" : ""}" data-owner-all="1">${escapeHtml(t("btn_owners_everyone"))}</button>`
        : "";
      const ownersChips = allHumans.length
        ? allBtn +
          allHumans
            .map((h) => {
              const active = ownerSet.has(h.id);
              return `<button type="button" class="owner-chip${active ? " active" : ""}" data-owner-id="${escapeHtml(h.id)}">${escapeHtml(h.name)}</button>`;
            })
            .join("")
        : `<span class="body-muted">${escapeHtml(t("no_owners_available"))}</span>`;
      petMetaHtml = `
        <div class="pet-card-meta">
          <div class="owners-chip-list">${ownersChips}</div>
          <label class="toggle-row-light">
            <input type="checkbox" class="pet-collar-toggle" ${person.use_collar_cue !== false ? "checked" : ""} />
            <span>${escapeHtml(t("toggle_collar_cue"))}</span>
          </label>
        </div>
      `;
    }

    card.innerHTML = `
      <div class="person-card-top">
        <label class="person-select-label">
          <input type="checkbox" class="person-toggle" ${isSelected ? "checked" : ""} />
          <span>${escapeHtml(person.name)}</span>
          ${kindPill}
        </label>
        <div class="person-tags-row">
          ${confirmPill}
          <span class="micro-tag">${escapeHtml(t("valid_count", { valid: validCount, total: photos.length }))}</span>
        </div>
      </div>
      <div class="ref-thumbs">${thumbsHtml || `<span class="body-muted">${escapeHtml(t("no_photos_yet"))}</span>`}</div>
      ${petMetaHtml}
      <div class="person-card-foot">
        <label class="btn-outline-navy" style="cursor:pointer;">
          ${escapeHtml(t("btn_add_photos"))}
          <input type="file" class="add-more-photos" accept=".jpg,.jpeg,.png,.webp" multiple hidden />
        </label>
        <button type="button" class="btn-danger-ghost del-person-btn">${escapeHtml(t("btn_delete"))}</button>
      </div>
    `;

    card.querySelector(".person-toggle").addEventListener("change", (e) => onToggle(person.id, e.target.checked));
    card.querySelector(".add-more-photos").addEventListener("change", (e) => {
      if (e.target.files && e.target.files.length) onAddPhotos(person.id, e.target.files);
    });
    card.querySelectorAll(".ref-del-btn").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        onDeletePhoto(person.id, btn.dataset.filename);
      });
    });
    card.querySelectorAll(".ref-thumb-wrap").forEach((wrap) => {
      wrap.addEventListener("click", () => {
        if (onInspectPhoto) onInspectPhoto(person, wrap.dataset.filename);
      });
    });
    if (isPet && onUpdatePetSettings) {
      const allChip = card.querySelector("[data-owner-all]");
      if (allChip) {
        allChip.addEventListener("click", () => {
          const allSelected = allHumans.length > 0 && allHumans.every((h) => (person.owner_person_ids || []).includes(h.id));
          onUpdatePetSettings(person.id, {
            owner_person_ids: allSelected ? [] : allHumans.map((h) => h.id),
          });
        });
      }
      card.querySelectorAll(".owner-chip[data-owner-id]").forEach((chip) => {
        chip.addEventListener("click", () => {
          const oid = chip.dataset.ownerId;
          const next = new Set(person.owner_person_ids || []);
          if (next.has(oid)) next.delete(oid);
          else next.add(oid);
          onUpdatePetSettings(person.id, { owner_person_ids: Array.from(next) });
        });
      });
      const collarCb = card.querySelector(".pet-collar-toggle");
      if (collarCb) {
        collarCb.addEventListener("change", (e) => {
          onUpdatePetSettings(person.id, { use_collar_cue: e.target.checked });
        });
      }
    }
    card.querySelector(".del-person-btn").addEventListener("click", () => onDeletePerson(person.id));
    return card;
  }

  function createResultPhotoCard(match, index, { eventId, t, onOpenLightbox, onRemove, onOpenBurst }) {
    const card = document.createElement("article");
    card.className = "photo-card";
    card.style.setProperty("--stagger-i", String(Math.min(index, 20)));
    const previewUrl = `/api/events/${eventId}/preview/${encodeURIComponent(match.filename)}`;
    const gpsLabel =
      match.gps_status === "injected"
        ? t("badge_gps_injected")
        : match.gps_status === "kept_existing"
          ? t("badge_gps_kept")
          : null;

    let dateTag = "";
    if (match.exif_datetime && match.date_status && match.date_status !== "skipped") {
      const shortDt = match.exif_datetime.slice(5, 16).replace("-", "/");
      const statusTitle =
        match.date_status === "date_fixed_time_kept"
          ? t("badge_date_fixed")
          : match.date_status === "date_interpolated"
            ? t("badge_date_interp")
            : t("badge_date_kept");
      dateTag = `<span class="card-tag card-tag-date" title="${escapeHtml(statusTitle)}">${escapeHtml(shortDt)}</span>`;
    }

    const peopleNames = Array.isArray(match.people_names) ? match.people_names : [];
    const sharedHtml =
      peopleNames.length > 0
        ? `<span class="card-tag-shared">${escapeHtml(peopleNames.join(", "))}</span>`
        : match.shared_with && match.shared_with.length
          ? `<span class="card-tag-shared">${escapeHtml(t("badge_shared", { names: match.shared_with.join(", ") }))}</span>`
          : "";

    const removeBtnHtml = onRemove
      ? `<button type="button" class="remove-match-btn">${escapeHtml(t("btn_remove_match"))}</button>`
      : "";

    let reasonTag = "";
    if (match.match_reason === "owner_assisted" && Array.isArray(match.matched_owners) && match.matched_owners.length) {
      reasonTag = `<span class="card-tag card-tag-reason">${escapeHtml(t("badge_reason_owner", { names: match.matched_owners.join(", ") }))}</span>`;
    } else if (match.match_reason === "collar_assisted") {
      reasonTag = `<span class="card-tag card-tag-reason">${escapeHtml(t("badge_reason_collar"))}</span>`;
    }

    const appliedTags = Array.isArray(match.applied_tags) ? match.applied_tags : [];
    const tagsPill = appliedTags.length
      ? `<span class="card-tag card-tag-tags" title="${escapeHtml(appliedTags.join(", "))}">${escapeHtml(appliedTags.slice(0, 2).join(" · ") + (appliedTags.length > 2 ? ` +${appliedTags.length - 2}` : ""))}</span>`
      : "";
    const burstBtnHtml =
      onOpenBurst && match.burst_group_id && match.burst_size >= 2
        ? `<button type="button" class="card-tag card-tag-burst" data-burst-id="${escapeHtml(match.burst_group_id)}">${escapeHtml(t("badge_burst", { n: match.burst_size }))}</button>`
        : "";

    const imgLoading = index < 8 ? "eager" : "lazy";
    const imgPriority = index < 8 ? "high" : "auto";
    card.innerHTML = `
      <button class="photo-thumb-btn is-loading" type="button">
        <img src="${previewUrl}" alt="${escapeHtml(match.filename)}" loading="${imgLoading}" decoding="async" fetchpriority="${imgPriority}" />
      </button>
      <div class="photo-top-tags">
        <span class="card-tag">${(match.score * 100).toFixed(0)} %</span>
        ${burstBtnHtml}
        ${reasonTag}
        ${tagsPill}
        ${gpsLabel ? `<span class="card-tag card-tag-gps">${escapeHtml(gpsLabel)}</span>` : ""}
        ${dateTag}
      </div>
      <div class="photo-overlay">
        <div class="photo-overlay-title" title="${escapeHtml(match.filename)}">${escapeHtml(match.filename)}</div>
        <div class="photo-reveal">
          <div class="photo-reveal-inner">
            <div class="photo-reveal-content">
              ${sharedHtml || "<span></span>"}
              ${removeBtnHtml}
            </div>
          </div>
        </div>
      </div>
    `;

    const thumbBtn = card.querySelector(".photo-thumb-btn");
    const thumbImg = thumbBtn && thumbBtn.querySelector("img");
    if (thumbBtn && thumbImg) {
      const clearLoad = () => thumbBtn.classList.remove("is-loading");
      if (thumbImg.complete && thumbImg.naturalWidth > 0) {
        clearLoad();
      } else {
        thumbImg.addEventListener("load", clearLoad, { once: true });
        thumbImg.addEventListener("error", clearLoad, { once: true });
      }
      thumbBtn.addEventListener("click", () => onOpenLightbox(index));
    }
    const burstBtn = card.querySelector(".card-tag-burst");
    if (burstBtn && onOpenBurst) {
      burstBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        onOpenBurst(match.burst_group_id);
      });
    }
    const remBtn = card.querySelector(".remove-match-btn");
    if (remBtn && onRemove) {
      remBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        onRemove(match.filename);
      });
    }
    return card;
  }

  function renderSubgalleryChecklist(containerEl, subgalleries, selectedUrls, { t, onChange }) {
    containerEl.innerHTML = "";
    const selectedSet = new Set(selectedUrls || []);
    for (const sg of subgalleries || []) {
      if (!sg || !sg.url) continue;
      const row = document.createElement("label");
      row.className = "subgallery-item";
      const checked = selectedSet.has(sg.url);
      const countHtml =
        sg.photo_count != null
          ? `<span class="subgallery-count">${escapeHtml(t("subgallery_photo_count", { count: sg.photo_count }))}</span>`
          : "";
      row.innerHTML = `
        <input type="checkbox" value="${escapeHtml(sg.url)}" ${checked ? "checked" : ""} />
        <span class="subgallery-title">${escapeHtml(sg.title || sg.url)}</span>
        ${countHtml}
      `;
      row.querySelector("input").addEventListener("change", () => {
        const next = Array.from(containerEl.querySelectorAll('input[type="checkbox"]:checked')).map((i) => i.value);
        if (onChange) onChange(next);
      });
      containerEl.appendChild(row);
    }
  }

  function createGeoOption(item, onPick) {
    const opt = document.createElement("button");
    opt.type = "button";
    opt.className = "geo-option";
    opt.innerHTML = `
      <strong>${escapeHtml(item.short_name)}</strong>
      <span>${escapeHtml(item.label)} · ${item.lat.toFixed(5)}, ${item.lon.toFixed(5)}</span>
    `;
    opt.addEventListener("click", () => onPick(item));
    return opt;
  }

  window.FFComponents = {
    escapeHtml,
    createEventListItem,
    createPersonCard,
    createResultPhotoCard,
    createGeoOption,
    renderSubgalleryChecklist,
  };
})();
