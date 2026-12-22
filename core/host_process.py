"""Run programs of the operating system (dialogs, file manager) from the packaged app."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

DIALOG_TIMEOUT = 600  # seconds: people browse their disks


def host_env() -> dict[str, str]:
    """
    Environment without the libraries bundled with Focal. PyInstaller and the hardware packs extend
    LD_LIBRARY_PATH; a system program started with it may load our libraries and crash.
    """
    env = dict(os.environ)
    if not sys.platform.startswith("linux"):
        return env
    original = env.pop("LD_LIBRARY_PATH_ORIG", None)
    if getattr(sys, "frozen", False):
        entries = (original or "").split(os.pathsep)
    else:
        from core.runtime_bootstrap import get_bootstrap_state

        pack_dir = get_bootstrap_state().get("pack_dir")
        entries = [
            e for e in env.get("LD_LIBRARY_PATH", "").split(os.pathsep) if not (pack_dir and Path(e).is_relative_to(pack_dir))
        ]
    entries = [e for e in entries if e]
    if entries:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(entries)
    else:
        env.pop("LD_LIBRARY_PATH", None)
    return env


def powershell_quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def run_powershell(script: str, *, timeout: float = DIALOG_TIMEOUT) -> str:
    """
    Output of a PowerShell script, whatever characters it contains. By default PowerShell writes in
    the console code page (cp850 in France), so a path such as `C:\\Photos été` came back broken.
    """
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-STA", "-Command", "[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false); " + script],
        capture_output=True,
        timeout=timeout,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return proc.stdout.decode("utf-8", errors="replace").lstrip("\ufeff").strip() if proc.returncode == 0 else ""


class NoDialogProgram(RuntimeError):
    pass


def run_linux_dialog(title: str, *, zip_file: bool = False) -> str:
    """Ask for a folder (or a .zip) with the dialog program of the desktop: zenity (GNOME) or kdialog (KDE)."""
    home = str(Path.home())
    commands = {
        "zenity": ["--file-selection", f"--title={title}", *(["--file-filter=ZIP | *.zip"] if zip_file else ["--directory"])],
        "kdialog": ["--title", title, *(["--getopenfilename", home, "*.zip"] if zip_file else ["--getexistingdirectory", home])],
    }
    order = ["kdialog", "zenity"] if "KDE" in os.environ.get("XDG_CURRENT_DESKTOP", "").upper() else ["zenity", "kdialog"]
    for name in order:
        exe = shutil.which(name)
        if exe:
            proc = subprocess.run([exe, *commands[name]], capture_output=True, timeout=DIALOG_TIMEOUT, env=host_env())
            return os.fsdecode(proc.stdout).rstrip("\n") if proc.returncode == 0 else ""
    raise NoDialogProgram("No file dialog found. Install “zenity” (or “kdialog”), or paste the folder path in the field.")


def stop_with_parent(parent_pid: int) -> None:
    """
    Stop this server when the process of the Focal window disappears without closing it (Task Manager,
    crash, end of a Linux session). Left alone, it kept its memory and, on Windows, blocked updates.
    """
    from core.runtime_bootstrap import is_pid_running

    if sys.platform == "win32":
        import ctypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        handle = kernel32.OpenProcess(0x00100000, False, parent_pid)  # SYNCHRONIZE; also keeps the pid from being reused

        def wait() -> None:
            if handle:
                kernel32.WaitForSingleObject(ctypes.c_void_p(handle), 0xFFFFFFFF)  # INFINITE
            else:
                while is_pid_running(parent_pid):
                    time.sleep(1.0)
    else:
        is_child = os.getppid() == parent_pid

        def wait() -> None:
            while os.getppid() == parent_pid if is_child else is_pid_running(parent_pid):
                time.sleep(1.0)

    def watch() -> None:
        wait()
        os._exit(0)

    threading.Thread(target=watch, name="stop-with-parent", daemon=True).start()
