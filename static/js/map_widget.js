/* Focal — Zero-Dependency Interactive OpenStreetMap Slippy Map Widget (Draggable Pin + Zoom/Pan) */
(() => {
  const TILE_SIZE = 256;
  const MIN_ZOOM = 2;
  const MAX_ZOOM = 18;

  function clampLat(lat) {
    return Math.max(-85.0511, Math.min(85.0511, Number(lat) || 0));
  }

  function wrapLon(lon) {
    let x = Number(lon) || 0;
    while (x < -180) x += 360;
    while (x > 180) x -= 360;
    return x;
  }

  function latLonToWorldPx(lat, lon, zoom) {
    const scale = TILE_SIZE * Math.pow(2, zoom);
    const x = ((wrapLon(lon) + 180) / 360) * scale;
    const sinLat = Math.sin((clampLat(lat) * Math.PI) / 180);
    const y = (0.5 - Math.log((1 + sinLat) / (1 - sinLat)) / (4 * Math.PI)) * scale;
    return { x, y };
  }

  function worldPxToLatLon(wx, wy, zoom) {
    const scale = TILE_SIZE * Math.pow(2, zoom);
    const lon = (wx / scale) * 360 - 180;
    const n = Math.PI - (2 * Math.PI * wy) / scale;
    const lat = (180 / Math.PI) * Math.atan(0.5 * (Math.exp(n) - Math.exp(-n)));
    return { lat: clampLat(lat), lon: wrapLon(lon) };
  }

  function createMap(container, opts = {}) {
    if (!container) return null;
    const defaultLat = clampLat(opts.defaultLat != null ? opts.defaultLat : 48.8566);
    const defaultLon = wrapLon(opts.defaultLon != null ? opts.defaultLon : 2.3522);
    const defaultZoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, Number(opts.defaultZoom != null ? opts.defaultZoom : 11)));
    let centerLat = clampLat(opts.lat != null ? opts.lat : defaultLat);
    let centerLon = wrapLon(opts.lon != null ? opts.lon : defaultLon);
    let pinLat = opts.lat != null ? clampLat(opts.lat) : null;
    let pinLon = opts.lon != null ? wrapLon(opts.lon) : null;
    let zoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, Number(opts.zoom != null ? opts.zoom : defaultZoom)));
    const interactivePin = Boolean(opts.interactivePin);
    const onPinChange = typeof opts.onPinChange === "function" ? opts.onPinChange : null;

    container.innerHTML = "";
    container.classList.add("focal-map-root");

    const tilesLayer = document.createElement("div");
    tilesLayer.className = "focal-map-tiles";
    container.appendChild(tilesLayer);

    const pinEl = document.createElement("div");
    pinEl.className = "focal-map-pin" + (interactivePin ? " is-draggable" : "") + (pinLat == null ? " hidden" : "");
    pinEl.innerHTML = `<span class="focal-map-pin-head"></span><span class="focal-map-pin-tip"></span>`;
    container.appendChild(pinEl);

    const controls = document.createElement("div");
    controls.className = "focal-map-controls";
    controls.innerHTML = `
      <button type="button" class="focal-map-ctrl" data-map-zoom="1" aria-label="Zoom in">+</button>
      <button type="button" class="focal-map-ctrl" data-map-zoom="-1" aria-label="Zoom out">−</button>
    `;
    container.appendChild(controls);

    const attr = document.createElement("span");
    attr.className = "focal-map-attr";
    attr.textContent = "© OpenStreetMap";
    container.appendChild(attr);

    const tileNodes = new Map();
    let lastW = 0;
    let lastH = 0;

    function render() {
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w <= 0 || h <= 0) return;
      lastW = w;
      lastH = h;
      const centerWorld = latLonToWorldPx(centerLat, centerLon, zoom);
      const topLeftX = centerWorld.x - w / 2;
      const topLeftY = centerWorld.y - h / 2;

      const minTx = Math.floor(topLeftX / TILE_SIZE);
      const maxTx = Math.floor((topLeftX + w) / TILE_SIZE);
      const minTy = Math.floor(topLeftY / TILE_SIZE);
      const maxTy = Math.floor((topLeftY + h) / TILE_SIZE);
      const maxTileIdx = Math.pow(2, zoom);

      const needed = new Set();
      for (let tx = minTx; tx <= maxTx; tx++) {
        for (let ty = minTy; ty <= maxTy; ty++) {
          if (ty < 0 || ty >= maxTileIdx) continue;
          const wrappedTx = ((tx % maxTileIdx) + maxTileIdx) % maxTileIdx;
          const key = `${zoom}/${wrappedTx}/${ty}/${tx}`;
          needed.add(key);
          let img = tileNodes.get(key);
          if (!img) {
            img = document.createElement("img");
            img.className = "focal-map-tile";
            img.draggable = false;
            img.alt = "";
            img.decoding = "async";
            img.src = `https://tile.openstreetmap.org/${zoom}/${wrappedTx}/${ty}.png`;
            tilesLayer.appendChild(img);
            tileNodes.set(key, img);
          }
          img.style.left = `${Math.round(tx * TILE_SIZE - topLeftX)}px`;
          img.style.top = `${Math.round(ty * TILE_SIZE - topLeftY)}px`;
        }
      }
      for (const [key, node] of tileNodes.entries()) {
        if (!needed.has(key)) {
          node.remove();
          tileNodes.delete(key);
        }
      }

      if (pinLat != null && pinLon != null) {
        const pinWorld = latLonToWorldPx(pinLat, pinLon, zoom);
        pinEl.style.left = `${(pinWorld.x - topLeftX).toFixed(1)}px`;
        pinEl.style.top = `${(pinWorld.y - topLeftY).toFixed(1)}px`;
        pinEl.classList.remove("hidden");
      } else {
        pinEl.classList.add("hidden");
      }
    }

    function setZoom(nextZoom) {
      const clamped = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, Math.round(nextZoom)));
      if (clamped !== zoom) {
        zoom = clamped;
        render();
      }
    }

    controls.querySelectorAll("[data-map-zoom]").forEach((btn) => {
      btn.addEventListener("click", (e) => {
        e.stopPropagation();
        setZoom(zoom + Number(btn.dataset.mapZoom));
      });
    });

    let wheelAccum = 0;
    let lastWheelTs = 0;
    let lastZoomTs = 0;
    const ZOOM_COOLDOWN_MS = 240;

    container.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const now = Date.now();
        if (now - lastWheelTs > 350) wheelAccum = 0;
        lastWheelTs = now;
        const dy = e.deltaMode === 1 ? e.deltaY * 16 : e.deltaMode === 2 ? e.deltaY * 100 : e.deltaY;
        wheelAccum += dy;
        const threshold = e.ctrlKey ? 45 : 120;
        if (Math.abs(wheelAccum) >= threshold && now - lastZoomTs >= ZOOM_COOLDOWN_MS) {
          setZoom(zoom + (wheelAccum < 0 ? 1 : -1));
          wheelAccum = 0;
          lastZoomTs = now;
        }
      },
      { passive: false }
    );

    let gestureBaseScale = 1;
    container.addEventListener(
      "gesturestart",
      (e) => {
        e.preventDefault();
        gestureBaseScale = e.scale || 1;
      },
      { passive: false }
    );
    container.addEventListener(
      "gesturechange",
      (e) => {
        e.preventDefault();
        const now = Date.now();
        const ratio = (e.scale || 1) / (gestureBaseScale || 1);
        if (now - lastZoomTs < ZOOM_COOLDOWN_MS) return;
        if (ratio > 1.28) {
          setZoom(zoom + 1);
          gestureBaseScale = e.scale || 1;
          lastZoomTs = now;
        } else if (ratio < 0.78) {
          setZoom(zoom - 1);
          gestureBaseScale = e.scale || 1;
          lastZoomTs = now;
        }
      },
      { passive: false }
    );

    let dragMode = null; // "pan" | "pin"
    let startX = 0;
    let startY = 0;
    let moved = false;
    let origWorld = null;

    pinEl.addEventListener("pointerdown", (e) => {
      if (!interactivePin || e.button !== 0) return;
      e.preventDefault();
      e.stopPropagation();
      dragMode = "pin";
      startX = e.clientX;
      startY = e.clientY;
      moved = false;
      pinEl.classList.add("is-dragging");
      if (pinEl.setPointerCapture) pinEl.setPointerCapture(e.pointerId);
    });

    container.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || dragMode === "pin") return;
      if (e.target && e.target.closest && e.target.closest(".focal-map-controls")) return;
      e.preventDefault();
      dragMode = "pan";
      startX = e.clientX;
      startY = e.clientY;
      moved = false;
      origWorld = latLonToWorldPx(centerLat, centerLon, zoom);
      container.classList.add("is-panning");
      if (container.setPointerCapture) container.setPointerCapture(e.pointerId);
    });

    const handleMove = (e) => {
      if (!dragMode) return;
      const dx = e.clientX - startX;
      const dy = e.clientY - startY;
      if (Math.abs(dx) > 3 || Math.abs(dy) > 3) moved = true;
      if (dragMode === "pan" && origWorld) {
        const next = worldPxToLatLon(origWorld.x - dx, origWorld.y - dy, zoom);
        centerLat = next.lat;
        centerLon = next.lon;
        render();
      } else if (dragMode === "pin") {
        const rect = container.getBoundingClientRect();
        const px = e.clientX - rect.left;
        const py = e.clientY - rect.top;
        const cWorld = latLonToWorldPx(centerLat, centerLon, zoom);
        const topLeftX = cWorld.x - rect.width / 2;
        const topLeftY = cWorld.y - rect.height / 2;
        const nextPin = worldPxToLatLon(topLeftX + px, topLeftY + py, zoom);
        pinLat = Number(nextPin.lat.toFixed(6));
        pinLon = Number(nextPin.lon.toFixed(6));
        render();
        if (onPinChange) onPinChange(pinLat, pinLon);
      }
    };

    const handleUp = (e) => {
      if (!dragMode) return;
      const wasPan = dragMode === "pan";
      dragMode = null;
      container.classList.remove("is-panning");
      pinEl.classList.remove("is-dragging");
      if (wasPan && !moved && interactivePin) {
        const rect = container.getBoundingClientRect();
        const px = e.clientX - rect.left;
        const py = e.clientY - rect.top;
        const cWorld = latLonToWorldPx(centerLat, centerLon, zoom);
        const nextPin = worldPxToLatLon(cWorld.x - rect.width / 2 + px, cWorld.y - rect.height / 2 + py, zoom);
        pinLat = Number(nextPin.lat.toFixed(6));
        pinLon = Number(nextPin.lon.toFixed(6));
        render();
        if (onPinChange) onPinChange(pinLat, pinLon);
      }
    };

    window.addEventListener("pointermove", handleMove);
    window.addEventListener("pointerup", handleUp);

    if (typeof ResizeObserver === "function") {
      const ro = new ResizeObserver(() => {
        const w = container.clientWidth;
        const h = container.clientHeight;
        if (w > 0 && h > 0 && (w !== lastW || h !== lastH)) {
          render();
        }
      });
      ro.observe(container);
    }

    render();

    return {
      setView(lat, lon, nextZoom = null) {
        if (lat == null || lon == null || Number.isNaN(Number(lat)) || Number.isNaN(Number(lon))) {
          centerLat = defaultLat;
          centerLon = defaultLon;
          zoom = defaultZoom;
          pinLat = null;
          pinLon = null;
          render();
          return;
        }
        centerLat = clampLat(lat);
        centerLon = wrapLon(lon);
        pinLat = centerLat;
        pinLon = centerLon;
        if (nextZoom != null) zoom = Math.max(MIN_ZOOM, Math.min(MAX_ZOOM, Number(nextZoom)));
        render();
      },
      resize() {
        render();
      },
    };
  }

  window.FocalMap = { createMap };
})();
