/* Single source of truth for API calls and auto-shutdown heartbeat. */
(() => {
  const CLIENT_ID = `tab_${Math.random().toString(36).slice(2, 10)}`;

  async function request(path, options = {}) {
    const resp = await fetch(path, options);
    let data = null;
    try {
      data = await resp.json();
    } catch {
      data = null;
    }
    if (!resp.ok) {
      const msg = (data && data.detail) || `HTTP ${resp.status}`;
      throw new Error(msg);
    }
    return data;
  }

  function initHeartbeat(onStatusChange) {
    let failStreak = 0;
    const ping = () => {
      fetch(`/api/heartbeat?client_id=${encodeURIComponent(CLIENT_ID)}`, {
        method: "POST",
      })
        .then((r) => {
          if (r.ok) {
            failStreak = 0;
            if (onStatusChange) onStatusChange(true);
          } else {
            failStreak += 1;
            if (failStreak >= 2 && onStatusChange) onStatusChange(false);
          }
        })
        .catch(() => {
          failStreak += 1;
          if (failStreak >= 2 && onStatusChange) onStatusChange(false);
        });
    };
    ping();
    const timer = setInterval(ping, 5000);

    let sessionStream = null;
    if (typeof EventSource !== "undefined") {
      try {
        sessionStream = new EventSource(`/api/session/stream?client_id=${encodeURIComponent(CLIENT_ID)}`);
        sessionStream.onopen = () => {
          failStreak = 0;
          if (onStatusChange) onStatusChange(true);
        };
      } catch {
        sessionStream = null;
      }
    }

    const onReturn = () => {
      if (document.visibilityState === "visible") ping();
    };
    document.addEventListener("visibilitychange", onReturn);
    window.addEventListener("focus", ping);
    window.addEventListener("pageshow", ping);

    const notifyClosed = () => {
      if (sessionStream) {
        try {
          sessionStream.close();
        } catch {}
        sessionStream = null;
      }
      const url = `/api/tab-closed?client_id=${encodeURIComponent(CLIENT_ID)}`;
      if (navigator.sendBeacon) {
        navigator.sendBeacon(url, "");
      } else {
        fetch(url, { method: "POST", keepalive: true }).catch(() => {});
      }
    };
    window.addEventListener("pagehide", notifyClosed);
    window.addEventListener("beforeunload", notifyClosed);

    return () => {
      clearInterval(timer);
      if (sessionStream) {
        try {
          sessionStream.close();
        } catch {}
      }
      document.removeEventListener("visibilitychange", onReturn);
      window.removeEventListener("focus", ping);
      window.removeEventListener("pageshow", ping);
    };
  }

  window.FFApi = { request, initHeartbeat };
})();
