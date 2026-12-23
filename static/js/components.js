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

  const plainText = (s) => String(s || "").normalize("NFD").replace(/\p{M}/gu, "").toLowerCase().trim();

  /**
   * People to show, in order: selected in this event, then favourites, then by name.
   * filters: "favorite", "ungrouped" or "group:<name>"; a person matching any of them is shown.
   */
  function arrangePeople(people, { selectedIds, query = "", filters = [] }) {
    const wanted = plainText(query);
    const matches = (p) => {
      const groups = p.groups || [];
      if (!plainText(p.name).includes(wanted)) return false;
      if (!filters.length) return true;
      return filters.some((f) =>
        f === "favorite" ? p.favorite : f === "ungrouped" ? !groups.length : groups.includes(f.slice("group:".length))
      );
    };
    const rank = (p) => (selectedIds.has(p.id) ? 0 : 2) + (p.favorite ? 0 : 1);
    return people
      .filter(matches)
      .sort((a, b) => rank(a) - rank(b) || a.name.localeCompare(b.name, undefined, { sensitivity: "base", numeric: true }));
  }

  let openPanel = null;

  /**
   * Small panel of checkboxes under a button: filters, groups of a new person, edition of a person.
   * The button carries data-panel=key; a second click closes the panel.
   * field: { label, value, onInput } adds a text field on top; Enter there presses the footer button.
   * onClose(cancelled): cancelled is true after Escape.
   * getContent() returns { rows, empty, onToggle, onCreate, footer }, read again by refreshCheckPanel():
   *   rows: { id, label, count, checked, onMenu } or { heading }
   *   onCreate(name): adds a field to create an entry; footer: { label, primary, disabled, onClick(close) }
   */
  function toggleCheckPanel(anchor, { t, title, field, getContent, onClose }) {
    const key = anchor.dataset.panel;
    const wasOpen = openPanel && openPanel.key === key;
    if (openPanel) openPanel.close();
    if (wasOpen) return;

    const panel = document.createElement("div");
    panel.className = "check-panel" + (anchor.closest(".lightbox") ? " is-over-lightbox" : "");
    panel.setAttribute("role", "dialog");
    panel.setAttribute("aria-label", title || anchor.textContent.trim());
    const list = document.createElement("div");
    list.className = "check-list";
    let text = null;
    if (field) {
      const label = document.createElement("label");
      label.className = "check-field";
      label.textContent = field.label;
      text = document.createElement("input");
      text.type = "text";
      text.value = field.value;
      text.addEventListener("input", () => field.onInput(text.value));
      text.addEventListener("keydown", (e) => {
        if (e.key !== "Enter") return;
        e.preventDefault();
        foot.click();
      });
      label.appendChild(text);
      panel.appendChild(label);
    }
    panel.appendChild(list);
    const events = new AbortController();
    const { signal } = events;
    const button = () => document.querySelector(`[data-panel="${key}"]`);

    let input = null;
    const create = () => {
      const name = input ? input.value.trim() : "";
      if (!name) return;
      input.value = "";
      getContent().onCreate(name);
    };
    if (getContent().onCreate) {
      input = document.createElement("input");
      input.type = "text";
      input.maxLength = 40;
      input.className = "check-new";
      input.placeholder = t("ph_new_group");
      input.setAttribute("aria-label", t("ph_new_group"));
      input.addEventListener("keydown", (e) => {
        if (e.key !== "Enter") return;
        e.preventDefault();
        create();
      });
      panel.appendChild(input);
    }
    const foot = document.createElement("button");
    foot.type = "button";
    foot.className = "check-foot";
    foot.addEventListener("click", () => {
      create();
      getContent().footer.onClick(close);
    });
    if (getContent().footer) panel.appendChild(foot);

    const refresh = () => {
      const { rows, empty, onToggle, footer } = getContent();
      const focused = list.contains(document.activeElement) ? document.activeElement.value : null;
      const scrolled = list.scrollTop;
      list.innerHTML = "";
      for (const row of rows) {
        if (row.heading) {
          const h = document.createElement("p");
          h.className = "check-heading";
          h.textContent = row.heading;
          list.appendChild(h);
          continue;
        }
        const line = document.createElement("div");
        line.className = "check-row";
        const label = document.createElement("label");
        const box = document.createElement("input");
        box.type = "checkbox";
        box.value = row.id;
        box.checked = row.checked;
        box.addEventListener("change", () => onToggle(row.id, box.checked));
        const name = document.createElement("span");
        name.className = "check-name";
        name.textContent = row.label;
        label.append(box, name);
        if (row.count !== undefined) {
          const n = document.createElement("span");
          n.className = "check-count";
          n.textContent = row.count;
          label.appendChild(n);
        }
        line.appendChild(label);
        if (row.onMenu) {
          const more = document.createElement("button");
          more.type = "button";
          more.className = "check-more";
          more.textContent = "⋯";
          more.title = t("btn_group_options", { name: row.label });
          more.setAttribute("aria-label", more.title);
          more.setAttribute("aria-haspopup", "menu");
          more.addEventListener("click", () => {
            const r = more.getBoundingClientRect();
            row.onMenu(r.left, r.bottom + 4, more);
          });
          line.appendChild(more);
          line.addEventListener("contextmenu", (e) => {
            e.preventDefault();
            const r = line.getBoundingClientRect();
            // The keyboard's menu key gives no position
            row.onMenu(e.clientX || r.left, e.clientY || r.bottom, box);
          });
        }
        list.appendChild(line);
      }
      if (!rows.length && empty) list.textContent = empty;
      list.classList.toggle("hidden", !rows.length && !empty);
      list.scrollTop = scrolled;
      if (focused !== null) [...list.querySelectorAll("input")].find((b) => b.value === focused)?.focus({ preventScroll: true });
      if (footer) {
        foot.textContent = footer.label;
        foot.classList.toggle("is-primary", Boolean(footer.primary));
        foot.disabled = footer.disabled;
      }
    };

    const close = (cancelled = false) => {
      if (!panel.isConnected) return;
      openPanel = null;
      events.abort();
      panel.remove();
      button()?.setAttribute("aria-expanded", "false");
      if (!cancelled) create(); // a name typed without pressing Enter is not lost
      if (onClose) onClose(cancelled);
    };
    openPanel = { key, refresh, close };
    refresh();
    document.body.appendChild(panel);
    anchor.setAttribute("aria-expanded", "true");

    const r = anchor.getBoundingClientRect();
    const above = r.bottom + panel.offsetHeight + 14 > innerHeight && r.top > panel.offsetHeight + 90;
    panel.style.left = `${Math.max(12, Math.min(r.left, document.documentElement.clientWidth - panel.offsetWidth - 12)) + scrollX}px`;
    panel.style.top = `${(above ? r.top - panel.offsetHeight - 6 : r.bottom + 6) + scrollY}px`;
    (text || list.querySelector("input") || input)?.focus({ preventScroll: true });
    if (text) text.select();

    document.addEventListener("pointerdown", (e) => {
      if (!panel.contains(e.target) && !e.target.closest(`[data-panel="${key}"], .group-menu, #app-dialog-modal`)) close();
    }, { signal });
    window.addEventListener("resize", () => close(), { signal });
    panel.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && e.target.type === "checkbox" && foot.classList.contains("is-primary")) {
        e.preventDefault();
        foot.click();
      }
      if (e.key !== "Escape") return;
      e.preventDefault();
      e.stopPropagation();
      close(true);
      button()?.focus({ preventScroll: true });
    });
  }

  function refreshCheckPanel() {
    if (openPanel) openPanel.refresh();
  }

  function createPersonCard(
    person,
    { isSelected, allHumans = [], t, onToggle, onFavorite, onEdit, onAddPhotos, onDeletePhoto, onDeletePerson, onInspectPhoto, onUpdatePetSettings }
  ) {
    const photos = person.photos || [];
    const validCount = photos.filter((p) => p.valid).length;
    const confirmCount = photos.filter((p) => p.needs_confirmation).length;
    const isPet = person.kind === "pet";
    const card = document.createElement("div");
    card.className = "person-card" + (isSelected ? " selected" : "");
    card.dataset.personId = person.id;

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
    const groupsHtml = confirmPill + (person.groups || [])
      .map((g) => `<span class="person-group-tag">${escapeHtml(g)}</span>`)
      .join("");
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
          <span class="person-name" title="${escapeHtml(person.name)}">${escapeHtml(person.name)}</span>
          ${kindPill}
        </label>
        <button type="button" class="person-icon-btn edit-person-btn" data-panel="person-${escapeHtml(person.id)}" aria-haspopup="dialog" aria-expanded="false" title="${escapeHtml(t("btn_edit_person"))}" aria-label="${escapeHtml(t("btn_edit_person"))}">
          <svg viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" aria-hidden="true"><path d="m4 20 1-4.5L16.5 4 20 7.5 8.5 19 4 20Z" /></svg>
        </button>
        <div class="person-tags-row">
          <span class="micro-tag">${escapeHtml(t("valid_count", { valid: validCount, total: photos.length }))}</span>
          <button type="button" class="person-icon-btn favorite-btn${person.favorite ? " is-on" : ""}" aria-pressed="${Boolean(person.favorite)}" title="${escapeHtml(t(person.favorite ? "btn_unfavorite" : "btn_favorite"))}" aria-label="${escapeHtml(t("btn_favorite"))}">
            <svg viewBox="0 0 24 24" width="19" height="19" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" aria-hidden="true"><path d="m12 3.5 2.65 5.37 5.93.86-4.290 4.180 1.01 5.9L12 17.020l-5.3 2.79 1.01-5.9-4.290-4.180 5.93-.86L12 3.5Z" /></svg>
          </button>
        </div>
      </div>
      ${groupsHtml ? `<div class="person-groups">${groupsHtml}</div>` : ""}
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
    card.querySelector(".favorite-btn").addEventListener("click", () => onFavorite(person));
    card.querySelector(".edit-person-btn").addEventListener("click", (e) => onEdit(person, e.currentTarget));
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

  function createResultPhotoCard(match, index, { eventId, t, onOpenLightbox, onRemove, onRestore, onOpenBurst, showPerson }) {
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

    const sortAction = onRemove || onRestore;
    const removeBtnHtml = sortAction
      ? `<button type="button" class="remove-match-btn" data-panel="remove-${index}">${escapeHtml(t(onRemove ? "btn_remove_match" : "btn_restore_match"))}</button>`
      : "";
    const reviewLabel = onRestore ? t("badge_removed") : match.is_new ? t("badge_new") : "";
    const reviewTag = reviewLabel
      ? `<span class="card-tag${onRestore ? "" : " card-tag-new"}">${escapeHtml(showPerson && match.person_name ? `${reviewLabel} · ${match.person_name}` : reviewLabel)}</span>`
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
        ${reviewTag}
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
    if (remBtn && sortAction) {
      remBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        sortAction(remBtn);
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
    arrangePeople,
    toggleCheckPanel,
    refreshCheckPanel,
    createPersonCard,
    createResultPhotoCard,
    createGeoOption,
    renderSubgalleryChecklist,
  };
})();
