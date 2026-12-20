/* Focal — Accessible Custom Confirm & Prompt Dialog (replaces blocking native dialogs) */
(() => {
  const FA = window.FocalApp;
  const { $, syncScrollLock } = FA;
  const { t } = window.I18N;

  let activeResolver = null;
  let activeMode = "confirm";

  function closeDialog(result) {
    const modal = $("app-dialog-modal");
    if (!modal || modal.classList.contains("hidden")) return;
    modal.classList.add("hidden");
    modal.setAttribute("aria-hidden", "true");
    syncScrollLock();
    const resolve = activeResolver;
    activeResolver = null;
    if (typeof resolve === "function") resolve(result);
  }

  function openDialog({ mode, message, defaultValue = "", okLabel = null }) {
    if (activeResolver) {
      closeDialog(activeMode === "prompt" ? null : false);
    }
    activeMode = mode;
    const modal = $("app-dialog-modal");
    const msgEl = $("app-dialog-message");
    const inputEl = $("app-dialog-input");
    const okBtn = $("btn-app-dialog-ok");
    const okLbl = $("btn-app-dialog-ok-label");
    if (!modal || !msgEl || !inputEl || !okBtn) {
      return Promise.resolve(mode === "prompt" ? null : false);
    }

    msgEl.textContent = String(message || "");
    if (okLbl) okLbl.textContent = okLabel || t("btn_confirm_ok");

    if (mode === "prompt") {
      inputEl.classList.remove("hidden");
      inputEl.value = String(defaultValue || "");
    } else {
      inputEl.classList.add("hidden");
      inputEl.value = "";
    }

    modal.classList.remove("hidden");
    modal.setAttribute("aria-hidden", "false");
    syncScrollLock();

    requestAnimationFrame(() => {
      if (mode === "prompt") {
        inputEl.focus();
        inputEl.select();
      } else {
        okBtn.focus();
      }
    });

    return new Promise((resolve) => {
      activeResolver = resolve;
    });
  }

  function confirmDialog(message, options = {}) {
    return openDialog({ mode: "confirm", message, okLabel: options.okLabel || null });
  }

  function promptDialog(message, defaultValue = "", options = {}) {
    return openDialog({ mode: "prompt", message, defaultValue, okLabel: options.okLabel || null });
  }

  function bindDialogHandlers() {
    const modal = $("app-dialog-modal");
    const backdrop = $("app-dialog-backdrop");
    const cancelBtn = $("btn-app-dialog-cancel");
    const okBtn = $("btn-app-dialog-ok");
    const inputEl = $("app-dialog-input");
    if (!modal) return;

    const handleConfirm = () => {
      if (activeMode === "prompt") {
        closeDialog(inputEl ? inputEl.value : "");
      } else {
        closeDialog(true);
      }
    };
    const handleCancel = () => {
      closeDialog(activeMode === "prompt" ? null : false);
    };

    if (okBtn) okBtn.addEventListener("click", handleConfirm);
    if (cancelBtn) cancelBtn.addEventListener("click", handleCancel);
    if (backdrop) backdrop.addEventListener("click", handleCancel);
    if (inputEl) {
      inputEl.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          e.preventDefault();
          handleConfirm();
        }
      });
    }
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && activeResolver) {
        e.preventDefault();
        e.stopPropagation();
        handleCancel();
      }
    }, true);
  }

  FA.confirmDialog = confirmDialog;
  FA.promptDialog = promptDialog;
  FA.bindDialogHandlers = bindDialogHandlers;
})();
